r"""
Turning rays of the direct wave in layers with velocity gradients.

A ray of the direct wave with the ray parameter :math:`p` turns where the
velocity reaches :math:`u = 1/p`.  It can turn below the deeper endpoint, in a
layer with a positive gradient, or above the shallower endpoint, in a layer
with a negative gradient.  Each such layer gives one *branch* of rays.  The arc
of :func:`~laytracer.solver.solve` covers the rays that turn in the layer of
both endpoints, so that layer gives no branch.

On a branch, the turning point lies at the distance :math:`w \ge 0` from its
position at the start of the branch, and :math:`u = u_0 + |g|\,w`, where
:math:`g` is the gradient of the turning layer.  The branch variable is
:math:`s = \sqrt{w}`: the offset is a smooth function of :math:`s` at the start
of the branch.  Each vertical slowness :math:`\sqrt{(u - v)(u + v)}/u` is
evaluated from :math:`u - v = |g|\,w + (u_0 - v)`, which keeps full precision
there.

With the legs between the endpoints, crossed once, the legs between the nearer
endpoint and the edge :math:`z_e` of the turning layer, crossed twice, and the
cosine :math:`c_e = \sqrt{1 - v(z_e)^2/u^2}` at the edge,

.. math::

   X = \sum_k m_k X_k(p) + \frac{2 u c_e}{|g|}, \qquad
   T = \sum_k m_k T_k(p) + \frac{2 \operatorname{atanh} c_e}{|g|},

where :math:`m_k` is 1 or 2 and :math:`X_k, T_k` are the legs of
:func:`~laytracer.solver.solve`.  The last terms are the two halves of the leg
in the turning layer, whose lower end moves with :math:`p`.

The offset is monotonic on each *piece* of a branch.  A ray on a piece where
the offset decreases as the turning point moves away, so that
:math:`\partial X/\partial p > 0`, has touched one caustic: its KMAH index is
1.  The *edges* of the direct wave, where ray theory fails, are the folds
between the pieces and the ends of the branches where the ray grazes an
interface.  Two branches that meet at an interface without a jump in the
velocity or its gradient continue each other, as does a branch that starts
at the endpoint where the ray without a turning point is horizontal, unless
this ray is horizontal at a second point.

Between the branches and beyond them, the first arrival can run along an
interface (:func:`interface_waves`): as a head wave, along an interface without
a velocity jump, or along the largest velocity of a gradient layer next to a
slower layer.  A ray with more than one turning point exists only in a
low-velocity channel (:func:`direct_channel`); it is not traced.
"""

from __future__ import annotations

import math
import threading
from typing import NamedTuple, Sequence

import numpy as np
import scipy.optimize as opt

from .model import (
    ModelArrays,
    _layer_index,
    _layer_with_thickness,
    _lone_leg_layer,
    _segment_between,
    normalize_phase,
    velocity_key,
)
from .solver import (
    _JUNCTION_RTOL,
    RayResult,
    SolveDiagnostics,
    _Needs,
    _arc_points,
    _can_cross,
    _gradient_coefficients,
    _gradient_leg_times,
    _normalize_transcoef_method,
    _tstar_factors,
    _validate_dynamic_inputs,
)

_FLOAT_EPS = np.finfo(float).eps

# Samples of a branch in s / s_end: geometric near the start of the branch,
# where the offset changes fastest, and uniform elsewhere.
_SAMPLES = np.unique(np.concatenate((
    np.geomspace(1e-9, 1e-2, 64), np.linspace(0.0, 1.0, 513)[1:],
)))

# Largest memory of a cache on the model arrays (bytes).  The branches of one pair
# of depths take about 5.2 kB for each layer and 80 bytes for each pair of layers.
_CACHE_BYTES = 256 * 2**20
_CACHE_LOCK = threading.Lock()

_LEG_KEYS = ("h", "v", "v_bottom", "g", "vp", "vs", "vp_bottom", "vs_bottom", "rho", "qp", "qs")


class TurningBranch:
    r"""Rays of the direct wave that turn in one layer with a velocity gradient.

    Built by :func:`direct_branches`.  See the module docstring for the branch
    variable *s*.

    Attributes
    ----------
    layer : int
        Row of the turning layer in the model.
    below : bool
        True for rays that turn below the deeper endpoint, in a layer with a
        positive gradient, and False for rays that turn above the shallower
        endpoint, in a layer with a negative gradient.
    z_start : float
        Turning depth at the start of the branch (m).
    s_end : float
        End of the sampled range of *s*.  A bounded branch ends there, where
        its turning point reaches the far boundary of the layer.  Beyond the
        end of an unbounded branch, the offset increases monotonically.
    bounded : bool
        Whether the branch ends at *s_end*.
    start_smooth : bool
        Whether the branch continues another ray family at its start without
        an edge: the ray without a turning point at :math:`X_\infty`, or the
        rays that turn on the other side of an interface without a jump in
        the velocity or its gradient.
    end_smooth : bool
        Whether a bounded branch ends at such an interface, where the branch
        of the next layer continues it.
    index : int
        Position of the branch in the list of :func:`direct_branches`.
    continues : int, str or None
        The family of rays that ends at the start of the branch without an
        edge: the index of another branch, or ``"own"`` for the ray without a
        turning point, or the arc, between the two endpoints.
    two_horizontal : bool
        Whether the ray at the start of the branch is horizontal on more than
        one of its legs: at both endpoints, or at an endpoint and at an
        interface.  This ray is an edge, also if the branch *continues*
        another family.
    """

    def __init__(self, ma, phase, layer, below, once, twice, far, z_edge, z_end):
        p_wave = velocity_key(phase) == "Vp"
        top = float(ma.depths[layer])
        bottom = float(ma.depths[layer + 1]) if layer + 1 < len(ma.depths) else math.inf
        velocity = float((ma.vp if p_wave else ma.vs)[layer])
        self.layer = layer
        self.below = below
        self.phase = phase
        self.g_signed = float(ma.gradient(phase)[layer])
        self.g = abs(self.g_signed)
        self.z_edge = z_edge
        self.v_edge = velocity + self.g_signed * (z_edge - top)
        self.twice = twice
        self.far = far
        # The leg in the turning layer that is adjacent to the edge in the
        # segment to the farther endpoint, if the edge lies inside the layer.
        self.edge_inside = (z_edge - top if below else bottom - z_edge) > _DEPTH_TOL
        self._layer_values = {
            "depth": top,
            "vp": float(ma.vp[layer]),
            "vs": float(ma.vs[layer]),
            "gp": float(ma.gp[layer]) if ma.gp is not None else 0.0,
            "gs": float(ma.gs[layer]) if ma.gs is not None else 0.0,
            "rho": None if ma.rho is None else float(ma.rho[layer]),
            "qp": None if ma.qp is None else float(ma.qp[layer]),
            "qs": None if ma.qs is None else float(ma.qs[layer]),
        }

        parts = [(seg, mult) for seg, mult in ((once, 1.0), (twice, 2.0)) if seg is not None]

        def _stack(key):
            return np.concatenate([np.asarray(seg[key], dtype=np.float64) for seg, _ in parts]
                                  + [np.zeros(0)])

        self.h, self.va, self.vb, self.gl = (_stack(key) for key in ("h", "v", "v_bottom", "g"))
        self.mult = np.concatenate([np.full(len(seg["h"]), mult) for seg, mult in parts]
                                   + [np.zeros(0)])
        ends = np.concatenate((self.va, self.vb, [self.v_edge]))
        if np.any(ends <= 0.0):
            raise ValueError(
                "A velocity gradient makes the velocity zero or negative on the path of the ray."
            )
        v_max = float(np.max(ends))
        if self.v_edge < v_max <= self.v_edge * (1.0 + 1e-12):
            # No faster leg, only rounding, as in _smooth_interface.
            self.va, self.vb = np.minimum(self.va, self.v_edge), np.minimum(self.vb, self.v_edge)
            v_max = self.v_edge
        if v_max > self.v_edge:
            self.u0, self.d_edge = v_max, v_max - self.v_edge
            self.z_start = z_edge + self.d_edge / self.g_signed
        else:
            self.u0, self.d_edge, self.z_start = self.v_edge, 0.0, z_edge
        self.da, self.db = self.u0 - self.va, self.u0 - self.vb
        horizontal = np.maximum(self.va, self.vb) >= self.u0 * (1.0 - 64.0 * _FLOAT_EPS)
        self.two_horizontal = np.count_nonzero(horizontal) > 1
        self._lam = self.mult * self.h * (self.va + self.vb)
        w_end = z_end - self.z_start if below else self.z_start - z_end
        self.bounded = math.isfinite(w_end)
        self.empty = not w_end > 0.0
        if self.empty:
            self.s_end = 0.0
        else:
            self.s_end = math.sqrt(w_end) if self.bounded else self._tail_start()
        # Rows of the interfaces at the edge and at the far end of the layer.
        edge_row, end_row = (layer, layer + 1) if below else (layer + 1, layer)
        self.start_smooth = self.d_edge == 0.0 and (
            self.edge_inside or _smooth_interface(ma, phase, edge_row)
        )
        self.end_smooth = self.bounded and _smooth_interface(ma, phase, end_row)
        self.index = -1
        self.continues = None
        self._pieces = None

    # -- Offset and time along the branch ------------------------------------

    def _legs(self, s):
        """Turning velocity, leg radicands and edge radicand at *s*."""
        s = np.asarray(s, dtype=np.float64)
        gw = self.g * s * s
        u = self.u0 + gw
        ra = np.sqrt((self.da + gw[..., None]) * (u[..., None] + self.va))
        rb = np.sqrt((self.db + gw[..., None]) * (u[..., None] + self.vb))
        r_edge = np.sqrt((self.d_edge + gw) * (u + self.v_edge))
        return s, u, ra, rb, r_edge

    def offset(self, s):
        """Offset X(s) (m), vectorized over *s*."""
        _, _, ra, rb, r_edge = self._legs(s)
        with np.errstate(divide="ignore"):
            legs = np.sum(self._lam / (ra + rb), axis=-1)
        return legs + 2.0 * r_edge / self.g

    def slope(self, s):
        r"""Derivative :math:`\mathrm{d}X/\mathrm{d}s` (m), vectorized over *s* > 0.

        With :math:`u\,c_e = R_e` and :math:`u\,c_k = R_k`,
        :math:`\mathrm{d}X/\mathrm{d}w = u\,(2/R_e - |g| \sum_k m_k h_k (v_a + v_b)
        / (R_a R_b (R_a + R_b)))`.
        """
        s, u, ra, rb, r_edge = self._legs(s)
        with np.errstate(divide="ignore", invalid="ignore"):
            legs = np.sum(self._lam / (ra * rb * (ra + rb)), axis=-1)
            return 2.0 * s * u * (2.0 / r_edge - self.g * legs)

    def time(self, s: float) -> float:
        """Travel time T(s) (s) of the ray at *s*."""
        _, u, ra, rb, r_edge = self._legs(s)
        dt, _ = _gradient_leg_times(self.h, self.va, self.vb, self.gl, ra / u, rb / u)
        turn = math.log1p((self.d_edge + self.g * s * s + float(r_edge)) / self.v_edge)
        return float(np.sum(self.mult * dt)) + 2.0 * turn / self.g

    def _tail_start(self) -> float:
        r"""Value of *s* beyond which the offset of an unbounded branch increases.

        :math:`\mathrm{d}X/\mathrm{d}w = u\,(2/R_e - |g| L)`, where
        :math:`2u/R_e > 2` and :math:`u L` decreases as :math:`u` grows.  Once
        :math:`|g|\,u L < 2`, the offset therefore increases for all larger
        :math:`u`.
        """
        w = 1.0
        for _ in range(1100):
            u = self.u0 + self.g * w
            ra = np.sqrt((self.da + self.g * w) * (u + self.va))
            rb = np.sqrt((self.db + self.g * w) * (u + self.vb))
            if self.g * u * float(np.sum(self._lam / (ra * rb * (ra + rb)))) < 2.0:
                return math.sqrt(w)
            w *= 2.0
        raise RuntimeError("Could not bound the turning branch.")

    def pieces(self) -> list[tuple[float, float, float, float]]:
        """Pieces ``(s_a, s_b, X_a, X_b)`` of the branch on which X is monotonic.

        The folds between the pieces are the zeros of dX/ds.  They are found
        between samples of dX/ds where its sign changes, and where a local
        minimum of its magnitude hides two close zeros.  The last piece of an
        unbounded branch has ``s_b = X_b = inf``.
        """
        if self._pieces is not None:
            return self._pieces
        if self.empty:
            self._pieces = []
            return self._pieces
        s = self.s_end * _SAMPLES
        slope = self.slope(s)
        sign = np.where(slope >= 0.0, 1.0, -1.0)
        xtol = 4.0 * _FLOAT_EPS * self.s_end

        def _slope(x):
            return float(self.slope(x))

        folds = [
            opt.brentq(_slope, s[i], s[i + 1], xtol=xtol, rtol=4.0 * _FLOAT_EPS)
            for i in np.flatnonzero(sign[:-1] != sign[1:])
        ]
        magnitude = np.abs(slope)
        dips = np.flatnonzero(
            (magnitude[1:-1] < magnitude[:-2]) & (magnitude[1:-1] < magnitude[2:])
            & (sign[:-2] == sign[1:-1]) & (sign[1:-1] == sign[2:])
        ) + 1
        for i in dips:
            direction = sign[i]
            dip = opt.minimize_scalar(
                lambda x: direction * _slope(x), bounds=(s[i - 1], s[i + 1]),
                method="bounded", options={"xatol": xtol},
            )
            if dip.fun < 0.0:
                folds.append(opt.brentq(_slope, s[i - 1], dip.x, xtol=xtol, rtol=4.0 * _FLOAT_EPS))
                folds.append(opt.brentq(_slope, dip.x, s[i + 1], xtol=xtol, rtol=4.0 * _FLOAT_EPS))
        bounds = [0.0, *sorted(folds), self.s_end]
        offsets = [float(self.offset(b)) for b in bounds]
        pieces = [
            (bounds[k], bounds[k + 1], offsets[k], offsets[k + 1])
            for k in range(len(bounds) - 1)
            if bounds[k + 1] > bounds[k]
        ]
        if not self.bounded:
            pieces.append((self.s_end, math.inf, offsets[-1], math.inf))
        self._pieces = pieces
        return pieces

    def roots(self, X: float) -> list[tuple[float, int, float, int]]:
        """Rays of the branch that reach the offset *X*.

        Returns ``(s, iterations, initial s, piece)`` for each ray, where
        *piece* is the index of its piece in :meth:`pieces`.  An offset within
        rounding of a smooth start or end of the branch gives the ray there.
        The ray at the start of the branch gets a tiny positive *s*, for which
        the factors of its outputs that are zero or infinite at the start
        have a finite product.
        """
        found = []
        pieces = self.pieces()
        tol = _JUNCTION_RTOL * X
        for piece, (s_a, s_b, x_a, x_b) in enumerate(pieces):
            x = X
            if piece == 0 and self.start_smooth and abs(X - x_a) <= tol:
                x = x_a
            elif piece == len(pieces) - 1 and self.end_smooth and abs(X - x_b) <= tol:
                x = x_b
            if x_a == x_b or not min(x_a, x_b) <= x <= max(x_a, x_b):
                continue
            s, iterations, s_initial = self._solve(s_a, s_b, x_a, x_b, x)
            s = max(s, 1e-16 * self.s_end)
            if all(abs(s - other[0]) > 1e-12 * self.s_end for other in found):
                found.append((s, iterations, s_initial, piece))
        return found

    def kmah(self, piece: int) -> int:
        """KMAH index of the rays on *piece*: 1 where X decreases along it, else 0."""
        _, _, x_a, x_b = self.pieces()[piece]
        return 1 if x_b < x_a else 0

    def _offset_and_slope(self, s: float) -> tuple[float, float]:
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(self.offset(s)), float(self.slope(s))

    def _solve(self, s_a, s_b, x_a, x_b, X):
        """Safeguarded Newton solve of X(s) = *X* on a monotonic piece."""
        if math.isinf(s_b):
            s_b = 2.0 * max(s_a, 1.0)
            x_b = float(self.offset(s_b))
            while x_b < X:
                s_a, x_a = s_b, x_b
                s_b *= 2.0
                x_b = float(self.offset(s_b))
        increasing = x_b > x_a
        lo, hi = s_a, s_b
        if math.isfinite(x_a) and math.isfinite(x_b):
            s = s_a + (s_b - s_a) * (X - x_a) / (x_b - x_a)
            s = min(max(s, lo), hi)
        else:
            s = 0.5 * (lo + hi)
        s_initial = s
        tol = 16.0 * _FLOAT_EPS * max(X, 1.0)
        step = step_old = hi - lo
        for iteration in range(1, 201):
            x, slope = self._offset_and_slope(s)
            f = x - X
            if abs(f) <= tol:
                return s, iteration, s_initial
            if (f > 0.0) == increasing:
                hi = s
            else:
                lo = s
            if hi - lo <= 4.0 * _FLOAT_EPS * hi:
                return s, iteration, s_initial
            newton = s - f / slope if math.isfinite(slope) and slope != 0.0 else math.nan
            step_old, step = step, None
            if lo < newton < hi and abs(2.0 * f) <= abs(step_old * slope):
                step = abs(s - newton)
                s = newton
            else:
                step = 0.5 * (hi - lo)
                s = lo + step
        raise RuntimeError(f"The turning-ray solve did not converge at the offset {X:.9g} m.")

    # -- Outputs of one ray ----------------------------------------------------

    def _turning_leg(self, z_t: float, u: float) -> dict:
        """The leg between the edge of the turning layer and the turning point."""
        z_top, z_bot = (self.z_edge, z_t) if self.below else (z_t, self.z_edge)
        values = self._layer_values

        def _at(name, z):
            return values[f"v{name}"] + values[f"g{name}"] * (z - values["depth"])

        def _one(value):
            return None if value is None else np.array([value])

        return {
            "h": np.array([z_bot - z_top]),
            "v": np.array([self.v_edge if self.below else u]),
            "v_bottom": np.array([u if self.below else self.v_edge]),
            "g": np.array([self.g_signed]),
            "vp": np.array([_at("p", z_top)]),
            "vs": np.array([_at("s", z_top)]),
            "vp_bottom": np.array([_at("p", z_bot)]),
            "vs_bottom": np.array([_at("s", z_bot)]),
            "rho": _one(values["rho"]),
            "qp": _one(values["qp"]),
            "qs": _one(values["qs"]),
        }

    def ray(
        self,
        s: float,
        X: float,
        z_src: float,
        z_rcv: float,
        needs: _Needs,
        transcoef_method: str,
        iterations: int = 0,
        s_initial: float | None = None,
    ) -> RayResult:
        """All outputs of the ray of the branch at *s*, which reaches the offset *X*.

        The ray is stored as two segments that meet at the turning point, from
        the source to the turning point and from there to the receiver.  The
        leg of the turning layer ends there with a cosine of zero; its offset,
        time and the derivative of the offset are those of the two halves
        together (see the module docstring).
        """
        w = s * s
        gw = self.g * w
        u = self.u0 + gw
        p = 1.0 / u
        z_t = self.z_start + w if self.below else self.z_start - w
        r_edge = math.sqrt((self.d_edge + gw) * (u + self.v_edge))
        c_edge = r_edge / u
        turn = self._turning_leg(z_t, u)
        near = [self.twice, turn] if self.below else [turn, self.twice]
        far = [self.far, turn] if self.below else [turn, self.far]
        src_near = z_src >= z_rcv if self.below else z_src <= z_rcv
        segments, turning = zip(
            _join(near if src_near else far, turn, self.phase, z_src, z_t),
            _join(far if src_near else near, turn, self.phase, z_t, z_rcv),
        )
        segments = list(segments)
        is_turn = np.concatenate(turning)
        if needs.tstar or needs.trans_product or needs.complex_product:
            _validate_dynamic_inputs(
                segments, [], need_tstar=needs.tstar,
                need_coefficients=needs.trans_product or needs.complex_product,
            )

        def _cat(key):
            return np.concatenate([seg[key] for seg in segments])

        h, v_top, v_bot, g = _cat("h"), _cat("v"), _cat("v_bottom"), _cat("g")
        with np.errstate(divide="ignore", invalid="ignore"):
            ca = np.sqrt((np.maximum(self.u0 - v_top, 0.0) + gw) * (u + v_top)) / u
            cb = np.sqrt((np.maximum(self.u0 - v_bot, 0.0) + gw) * (u + v_bot)) / u
            if self.below:
                ca[is_turn], cb[is_turn] = c_edge, 0.0
            else:
                ca[is_turn], cb[is_turn] = 0.0, c_edge
            dx = p * h * (v_top + v_bot) / (ca + cb)
            dt, _ = _gradient_leg_times(h, v_top, v_bot, g, ca, cb)
            xp_legs = h * (v_top + v_bot) / (ca * cb * (ca + cb))
        dx[is_turn] = r_edge / self.g
        dt[is_turn] = math.log1p((self.d_edge + gw + r_edge) / self.v_edge) / self.g
        xp_legs[is_turn] = 0.0
        xp = float(np.sum(xp_legs)) - 2.0 * u * u / (self.g * c_edge)
        # The segments can leave out a leg that is too thin, and the offset X is that of the search.
        tt = self.time(s)

        sizes = [len(seg["h"]) for seg in segments]
        # The turning point can round to the depth of the edge, so the side of
        # the branch gives the direction, not the depths.
        first_down, last_down = self.below, not self.below
        i_src = 0 if first_down else sizes[0] - 1
        i_rcv = len(h) - 1 if last_down else len(h) - sizes[-1]
        v_src = v_top[i_src] if first_down else v_bot[i_src]
        v_rcv = v_bot[i_rcv] if last_down else v_top[i_rcv]
        c_src = ca[i_src] if first_down else cb[i_src]
        c_rcv = cb[i_rcv] if last_down else ca[i_rcv]

        pts = None
        if needs.ray_path:
            pts_list = [[0.0, z_src]]
            x_cum, k0 = 0.0, 0
            for seg, going_down in zip(segments, (first_down, last_down)):
                n_lay = len(seg["h"])
                sign = 1.0 if going_down else -1.0
                z_cum = seg["start_z"]
                for k in (range(n_lay) if going_down else range(n_lay - 1, -1, -1)):
                    i = k0 + k
                    if g[i] != 0.0:
                        c_in, v_in = (ca[i], v_top[i]) if going_down else (cb[i], v_bot[i])
                        c_out, v_out = (cb[i], v_bot[i]) if going_down else (ca[i], v_top[i])
                        pts_list.extend(_arc_points(
                            x_cum, z_cum,
                            math.atan2(p * v_in, sign * c_in), math.atan2(p * v_out, sign * c_out),
                            p, g[i], at_start=i == i_src, at_end=i == i_rcv,
                        ))
                    x_cum += dx[i]
                    z_cum += sign * h[i]
                    pts_list.append([x_cum, z_cum])
                k0 += n_lay
            pts_list[-1] = [X, z_rcv]
            pts = np.array(pts_list)

        tstar_val = float(np.sum(dt / _tstar_factors(segments))) if needs.tstar else None
        if needs.trans_product or needs.complex_product:
            transcoef_method = _normalize_transcoef_method(transcoef_method)
        trans_val, complex_val = _gradient_coefficients(
            p, segments, [], transcoef_method, needs, None, None
        )
        spreading_val = (
            float(np.sqrt(X * abs(xp) * c_src * c_rcv / p)) if needs.spreading else None
        )

        curvatures_val = None
        if needs.curvatures:
            rows = []
            for i, at_top, v_e in ((i_src, first_down, v_src), (i_rcv, not last_down, v_rcv)):
                if is_turn[i]:
                    in_plane = self._edge_curvature(
                        u, p, c_edge, xp_legs, ca, cb, is_turn, sizes, src_near
                    )
                else:
                    v_f, c_f, c_e = (v_bot[i], cb[i], ca[i]) if at_top else (v_top[i], ca[i], cb[i])
                    slope = (v_e - v_f) / h[i]
                    rest = xp - xp_legs[i]
                    in_plane = (
                        v_e * (c_f + c_e) * (1.0 - p * p * slope * rest * c_f)
                        / (h[i] * (v_f + v_e) + rest * c_f * c_e * (c_f + c_e))
                    )
                rows.append([in_plane, p * v_e / X])
            curvatures_val = np.array(rows, dtype=np.float64)

        residual = float(np.sum(dx)) - X
        diagnostics = SolveDiagnostics(
            converged=True,
            method="turning",
            iterations=iterations,
            initial_q=math.inf,
            final_q=math.inf,
            initial_ray_parameter=(
                p if s_initial is None else 1.0 / (self.u0 + self.g * s_initial * s_initial)
            ),
            ray_parameter=p,
            signed_offset_residual=residual,
            absolute_offset_residual=abs(residual),
            conditioning=0.0,
            criticality_margin=0.0,
        ) if needs.diagnostics else None
        return RayResult(
            travel_time=tt,
            ray_path=pts,
            ray_parameter=p if needs.ray_parameter else None,
            tstar=tstar_val,
            spreading=spreading_val,
            trans_product=trans_val,
            complex_coefficient_product=complex_val,
            diagnostics=diagnostics,
            q=math.inf,
            doffset_dray_parameter=xp if needs.doffset else None,
            endpoint_cosines=np.array([c_src, c_rcv]) if needs.cosines else None,
            wavefront_curvatures=curvatures_val,
            endpoint_directions=(
                np.array([1.0 if first_down else -1.0, 1.0 if last_down else -1.0])
                if needs.directions else None
            ),
            turning_depth=z_t,
        )

    def _edge_curvature(self, u, p, c_e, xp_legs, ca, cb, is_turn, sizes, src_near):
        r"""In-plane curvature at an endpoint that the wave reaches from the turning point.

        Such an endpoint lies at the edge :math:`z_e` of the turning layer,
        with the cosine :math:`c_e`.  With the sum :math:`R_0` of
        :math:`X_p` over all legs except the two halves in the turning layer
        and the leg *a* of the turning layer next to the endpoint, whose far
        end has the cosine :math:`c_f`,

        .. math::

           \kappa_{\mathrm{in}} = v_e\,\frac{p^2 g^2 c_f R_0 - |g|}
           {|g|\,c_e c_f R_0 - u^2 (c_f + c_e)}.

        This is :math:`v_e/(c_e^2 X_p) + p^2 v_e |g|/c_e` without the
        cancellation of its two terms as :math:`c_e \to 0`.  A leg that
        continues the velocity line of the turning layer across a smooth
        interface also counts as leg *a*.  Without a leg *a*,
        :math:`c_f = c_e` and :math:`R_0` includes all legs.  Only the nearer
        endpoint can be such an endpoint, so leg *a* lies in the segment to
        the farther endpoint.
        """
        others, c_f = xp_legs, c_e
        if self.far is not None and (self.edge_inside or self.start_smooth):
            start = sizes[0] if src_near else 0
            stop = start + (sizes[1] if src_near else sizes[0])
            turn_index = start + int(np.flatnonzero(is_turn[start:stop])[0])
            a = turn_index - 1 if self.below else turn_index + 1
            c_f = float(ca[a] if self.below else cb[a])
            others = np.delete(xp_legs, a)
        r_0 = float(np.sum(others))
        v_e = self.v_edge
        g = self.g
        return v_e * (p * p * g * g * c_f * r_0 - g) / (g * c_e * c_f * r_0 - u * u * (c_f + c_e))


def _join(parts, turn, phase, start_z, end_z):
    """Join leg dicts into one solver segment; also return the mask of the turning leg."""
    parts = [part for part in parts if part is not None]
    seg = {"phase": phase, "start_z": start_z, "end_z": end_z}
    for key in _LEG_KEYS:
        values = [part[key] for part in parts]
        seg[key] = None if any(value is None for value in values) else np.concatenate(values)
    mask = np.concatenate([np.full(len(part["h"]), part is turn) for part in parts])
    return seg, mask


def _cached(ma: ModelArrays, name: str, key: tuple, build):
    """Return the entry *key* of the cache *name* on *ma*, made by *build* if it is missing.

    The key starts with the two depths.  A full cache drops one entry for each
    new one.  Other threads can use the same cache.
    """
    cache = ma.__dict__.setdefault(name, {})
    value = cache.get(key)
    if value is None:
        value = build()
        n = len(ma.depths)
        with _CACHE_LOCK:
            if len(cache) >= max(64, _CACHE_BYTES // (n * (5200 + 80 * n))):
                # Not the oldest: receivers that are visited in turn would then all
                # be dropped before their next use.
                del cache[list(cache)[hash(key[:2]) % len(cache)]]
            cache[key] = value
    return value


def direct_branches(
    ma: ModelArrays,
    z_src: float,
    z_rcv: float,
    phase: str,
) -> list[TurningBranch]:
    """Branches of the turning rays of the direct wave between two depths.

    Empty for a phase without velocity gradients.  S waves have no branch
    beyond a fluid layer.  The branches of each pair of depths and phase are
    cached on *ma*.
    """
    gradients = ma.gradient(phase)
    if gradients is None:
        return []
    phase = normalize_phase(phase)
    z_s, z_d = (float(z_src), float(z_rcv)) if z_src <= z_rcv else (float(z_rcv), float(z_src))
    return _cached(
        ma, "_turning_branches", (z_s, z_d, phase),
        lambda: _build_branches(ma, z_s, z_d, phase, gradients),
    )


def _crosses_fluid(segment: dict | None) -> bool:
    """Whether a leg of *segment* has zero velocity, as S waves have in a fluid."""
    return segment is not None and bool(
        np.any((segment["v"] == 0.0) & (segment["v_bottom"] == 0.0))
    )


def _build_branches(ma, z_s, z_d, phase, gradients):
    depths = ma.depths
    n = len(depths)
    l_s, l_d = _layer_index(z_s, depths), _layer_index(z_d, depths)
    once = _segment_between(ma, z_s, z_d, phase)
    if _crosses_fluid(once):
        return []
    # The arc between two endpoints in one layer covers the rays that turn there.
    own = _lone_leg_layer(depths, z_s, z_d) if once is None or len(once["h"]) == 1 else None
    branches = []
    for m in range(l_d, n):
        if gradients[m] > 0.0 and m != own:
            z_edge = max(float(depths[m]), z_d)
            z_end = float(depths[m + 1]) if m + 1 < n else math.inf
            twice = _segment_between(ma, z_d, z_edge, phase)
            if _crosses_fluid(twice):
                break
            branches.append(TurningBranch(
                ma, phase, m, True, once, twice,
                _segment_between(ma, z_s, z_edge, phase),
                z_edge, z_end,
            ))
    for m in range(l_s, -1, -1):
        if gradients[m] < 0.0 and m != own:
            z_end = float(depths[m]) if m > 0 else -math.inf
            z_edge = min(float(depths[m + 1]) if m + 1 < n else math.inf, z_s)
            twice = _segment_between(ma, z_edge, z_s, phase)
            if _crosses_fluid(twice):
                break
            branches.append(TurningBranch(
                ma, phase, m, False, once, twice,
                _segment_between(ma, z_edge, z_d, phase),
                z_edge, z_end,
            ))
    branches = [branch for branch in branches if not branch.empty]
    by_layer = {(branch.layer, branch.below): index for index, branch in enumerate(branches)}
    for index, branch in enumerate(branches):
        branch.index = index
        if branch.start_smooth:
            step = -1 if branch.below else 1
            inner = _layer_with_thickness(depths, branch.layer + step, step)
            if branch.z_edge == (z_d if branch.below else z_s) or inner == own:
                branch.continues = "own"
            else:
                branch.continues = by_layer.get((inner, branch.below))
    return branches


def _smooth_interface(ma: ModelArrays, phase: str, row: int) -> bool:
    """Whether the velocity of *phase* and its gradient are continuous at the top of layer *row*.

    The relative tolerance is 1e-12, so that a layer split into two with the
    same velocity line counts as one.
    """
    if row <= 0 or row >= len(ma.depths):
        return False
    velocity = ma.vp if velocity_key(phase) == "Vp" else ma.vs
    gradient = ma.gradient(phase)
    upper = _layer_with_thickness(ma.depths, row - 1, -1)
    lower = _layer_with_thickness(ma.depths, row, 1)
    above = float(velocity[upper] + gradient[upper] * (ma.depths[row] - ma.depths[upper]))
    below = float(velocity[lower])
    g_above, g_below = float(gradient[upper]), float(gradient[lower])
    return (
        abs(above - below) <= 1e-12 * max(abs(above), abs(below))
        and abs(g_above - g_below) <= 1e-12 * max(abs(g_above), abs(g_below))
    )


class DirectRuns:
    """Edges of the monotonic runs of the direct wave between two depths.

    A *run* is a stretch of the family of rays of the direct wave on which
    the offset changes monotonically: the ray without a turning point, the
    pieces of the branches, and the smooth continuations between them.  Its
    ends are edges, where ray theory fails, unless the run has no end there.
    Built by :func:`direct_runs`.
    """

    def __init__(self, own: tuple, pieces: dict):
        self._own = own
        self._pieces = pieces

    @staticmethod
    def _distance(X: float, left, right) -> float:
        distance = math.inf
        if left is not None:
            distance = min(distance, abs(X - left))
        if right is not None:
            distance = min(distance, abs(right - X))
        return distance

    def own(self, X: float, end_distance: float) -> float:
        """Distance from the ray without a turning point at *X* to its nearest edge.

        *end_distance* is the distance to the largest offset of that ray, as
        the solver reports it; it applies where no branch continues the ray.
        """
        left, right = self._own
        if right == "end":
            return end_distance
        return self._distance(X, left, right)

    def turning(self, branch: TurningBranch, piece: int, X: float) -> float:
        """Distance from the ray on *piece* of *branch* at *X* to its nearest edge."""
        left, right = self._pieces[(branch.index, piece)]
        return self._distance(X, left, right)


def direct_runs(ma: ModelArrays, z_src: float, z_rcv: float, phase: str) -> DirectRuns:
    """Runs of the direct wave between two depths, cached on *ma*; see :class:`DirectRuns`."""
    branches = direct_branches(ma, z_src, z_rcv, phase)
    phase = normalize_phase(phase)
    z_s, z_d = (float(z_src), float(z_rcv)) if z_src <= z_rcv else (float(z_rcv), float(z_src))
    return _cached(ma, "_turning_runs", (z_s, z_d, phase), lambda: _build_runs(branches))


def _build_runs(branches) -> DirectRuns:
    successor = {}
    for branch in sorted(branches, key=lambda branch: branch.two_horizontal):
        if branch.continues is not None:
            successor.setdefault(branch.continues, branch.index)

    runs = {}
    continued = set(successor.values())
    for start in ["own"] + [b.index for b in branches if b.index not in continued]:
        # Chain of [key, X at its start, X at its end, increasing, edge at its start].
        chain, key, end = [], start, None
        while key is not None:
            if key == "own":
                chain.append(["own", 0.0, None, True, False])
                end, key = "end", successor.get("own")
                continue
            branch = branches[key]
            pieces = branch.pieces()
            rounding = math.sqrt(8.0 * _JUNCTION_RTOL) * branch.u0 / branch.g
            if len(pieces) > 1 and abs(pieces[0][3] - pieces[0][2]) <= rounding:
                # Velocities that differ from u0 only by rounding give a false fold here.
                pieces = [(0.0, pieces[1][1], pieces[0][2], pieces[1][3])] * 2 + pieces[2:]
            for j, (s_a, s_b, x_a, x_b) in enumerate(pieces):
                # A fold starts every piece but the first and the tail beyond s_end.
                edge = s_a > 0.0 and math.isfinite(s_b)
                if j == 0:
                    edge = not chain or branch.two_horizontal
                chain.append([(key, j), x_a, x_b, x_b > x_a, edge])
            end = chain[-1][2] if branch.bounded else None
            key = successor.get(key) if branch.end_smooth else None
        first = 0
        for i in range(1, len(chain) + 1):
            if i < len(chain) and not chain[i][4] and chain[i][3] == chain[i - 1][3]:
                continue
            head = chain[first]
            left = head[1] if (first > 0 or head[4]) and head[0] != "own" else None
            right = end if i == len(chain) else chain[i][1]
            for entry in chain[first:i]:
                runs[entry[0]] = (left, right)
            first = i
    return DirectRuns(runs.pop("own"), runs)


def direct_turning_rays(
    ma: ModelArrays,
    z_src: float,
    z_rcv: float,
    phase: str,
    X: float,
    own: bool = False,
) -> list[tuple[float, TurningBranch, float, int, float, int]]:
    """Turning rays of the direct wave that reach the offset *X*.

    *own* tells whether the ray without a turning point, or the arc, between
    the two endpoints also reaches *X*.  Returns ``(travel time, branch, s,
    iterations, initial s, piece)`` for each ray.
    """
    rays = []
    ended = {"own"} if own else set()
    for branch in direct_branches(ma, z_src, z_rcv, phase):
        roots, pieces = branch.roots(X), branch.pieces()
        if any(piece == len(pieces) - 1 for *_, piece in roots):
            ended.add(branch.index)
        if branch.continues in ended and abs(X - pieces[0][2]) <= 2.0 * _JUNCTION_RTOL * X:
            # The ray at the start of the branch is the last ray of the
            # family that the branch continues.
            roots = [root for root in roots if root[3] > 0]
        rays.extend((branch.time(root[0]), branch, *root) for root in roots)
    return rays


# -- Waves along interfaces and channels -------------------------------------

_DEPTH_TOL = 1e-9


class InterfaceWave(NamedTuple):
    """A wave along an interface of a model with velocity gradients.

    Attributes
    ----------
    time : float
        Travel time (s).
    row : int
        Row of the interface in the model.
    glide_layer : int
        Row of the layer that carries the wave along the interface.
    velocity : float
        Velocity :math:`v_i` of the wave along the interface (m/s).
    above : bool
        Whether the endpoints lie above the interface.
    between : bool
        Whether the interface lies between the endpoints; *above* is then
        True and has no meaning.
    """

    time: float
    row: int
    glide_layer: int
    velocity: float
    above: bool
    between: bool = False


def _velocity_line(ma: ModelArrays, phase: str) -> tuple[np.ndarray, np.ndarray]:
    """Velocities at the layer tops and gradients of *phase*; zero gradients if it has none."""
    velocity = ma.vp if velocity_key(phase) == "Vp" else ma.vs
    gradient = ma.gradient(phase)
    return velocity, np.zeros(len(velocity)) if gradient is None else gradient


def interface_glide(ma: ModelArrays, phase: str, row: int, above: bool) -> tuple[int, float] | None:
    r"""Layer and velocity of the wave along the interface in *row*.

    Let :math:`v_i` be the larger of the two velocities of *phase* at the
    interface.  The wave runs on the side that has :math:`v_i`: in the layer
    beyond the interface, as seen from the endpoints (above it if *above*),
    or in the layer on the side of the endpoints, which then reaches its
    largest velocity at the interface.  Without a velocity jump (relative
    tolerance 1e-12), it runs in the layer beyond the interface.  Returns
    ``(layer, v_i)``, or *None* if the velocity on that side increases away
    from the interface: a path a little farther from it is always faster.
    Layers without thickness, from a repeated depth, are passed over.
    """
    velocity, gradient = _velocity_line(ma, phase)
    depth = ma.depths[row]
    upper = _layer_with_thickness(ma.depths, row - 1, -1)
    lower = _layer_with_thickness(ma.depths, row, 1)
    near, far, sign = (upper, lower, 1.0) if above else (lower, upper, -1.0)
    v_near = float(velocity[near] + gradient[near] * (depth - ma.depths[near]))
    v_far = float(velocity[far] + gradient[far] * (depth - ma.depths[far]))
    v_i = max(v_near, v_far)
    if v_far > v_near or abs(v_far - v_near) <= 1e-12 * v_i:
        return (far, v_i) if sign * gradient[far] <= 0.0 else None
    return (near, v_i) if sign * gradient[near] >= 0.0 else None


def interface_side(ma: ModelArrays, phase: str, row: int, above: bool) -> tuple[float, float]:
    """Velocity of *phase* at the interface in *row* and its gradient, on one side.

    The side is the layer above the interface if *above*, and the layer below
    it otherwise.  Layers without thickness, from a repeated depth, are
    passed over.
    """
    velocity, gradient = _velocity_line(ma, phase)
    layer = (
        _layer_with_thickness(ma.depths, row - 1, -1) if above
        else _layer_with_thickness(ma.depths, row, 1)
    )
    height = ma.depths[row] - ma.depths[layer]
    return float(velocity[layer] + gradient[layer] * height), float(gradient[layer])


def _leg_pieces(velocity, gradient, depths, z, above):
    """Layers between depth *z* and the interfaces below it (*above*) or above it.

    Returns the layer rows, thicknesses, velocities at the top and the bottom
    and the gradients of the pieces that the legs from *z* can cross.
    """
    n = len(depths)
    layer = _layer_index(z, depths)
    if above:
        k = np.arange(layer, n - 1)
        # The leg starts at z, also above the first row, where the first layer continues.
        top, bottom = np.append(z, depths[k[1:]])[:len(k)], depths[k + 1]
    else:
        k = np.arange(1, layer + 1)
        top, bottom = depths[k], np.minimum(z, np.append(depths, np.inf)[k + 1])
    keep = bottom - top > _DEPTH_TOL
    k, top, bottom = k[keep], top[keep], bottom[keep]
    g = gradient[k]
    return (k, bottom - top, velocity[k] + g * (top - depths[k]),
            velocity[k] + g * (bottom - depths[k]), g)


def interface_waves(
    ma: ModelArrays,
    z_src: float,
    z_rcv: float,
    phase: str,
    X: float,
    rows: Sequence[int] | None = None,
) -> list[InterfaceWave]:
    r"""Waves along the interfaces of a model with velocity gradients.

    A wave runs along an interface on the side and at the velocity
    :math:`v_i` of :func:`interface_glide`, if both endpoints lie on one
    side of the interface, or if the interface lies between them and
    :math:`v_i` is the largest velocity on the way.  The latter wave
    continues the ray without a turning point beyond its largest offset,
    where that ray is horizontal at the interface.  The legs from the
    endpoints to the interface must not be faster than :math:`v_i`, and they
    can reach :math:`v_i` only at single depths, for example at another
    interface.  With the legs of
    :func:`~laytracer.solver._gradient_leg_times` at :math:`p = 1/v_i`,

    .. math::

       T = \frac{X}{v_i} + \sum_k \left(T_k - \frac{X_k}{v_i}\right),
       \qquad X \ge X_{\mathrm{crit}} = \sum_k X_k.

    This covers the head wave in a layer of constant velocity or with a
    velocity that decreases away from the interface, the wave along an
    interface without a velocity jump, and the wave along the largest
    velocity of a gradient layer next to a slower layer.  Returns the waves
    that exist for the endpoints, for every interface or only for *rows*,
    sorted by row.  Two endpoints on an interface can see it from both
    sides; they take the slower one, from which the wave runs beyond the
    interface, unless no wave of *phase* runs there (S waves in a fluid).
    Of the rows at a repeated depth, the wave gets the one next to the layer
    beyond the interface.
    """
    velocity, gradient = _velocity_line(ma, phase)
    depths = ma.depths
    ends = (float(z_src), float(z_rcv))
    rows = range(1, len(depths)) if rows is None else rows
    roundoff = 64.0 * _FLOAT_EPS * max(X, 1.0)
    waves: dict[int, InterfaceWave] = {}
    for above, between in ((True, False), (False, False), (True, True)):
        # Whether each endpoint lies above the interface.
        sides = (ends[0] < ends[1], ends[0] > ends[1]) if between else (above, above)
        if between and ends[0] == ends[1]:
            continue
        legs = [_leg_pieces(velocity, gradient, depths, z, side) for z, side in zip(ends, sides)]
        for j in rows:
            depth = depths[j]
            if between:
                if not min(ends) < depth - _DEPTH_TOL or not max(ends) > depth + _DEPTH_TOL:
                    continue
            elif (max(ends) > depth + _DEPTH_TOL) if above else (min(ends) < depth - _DEPTH_TOL):
                continue
            step = 1 if above else -1
            far = j if above else j - 1
            if _layer_with_thickness(depths, far, step) != far:
                continue
            glide = interface_glide(ma, phase, j, above)
            if glide is None:
                continue
            layer, v_i = glide
            if v_i <= 0.0:
                continue
            if (
                layer != far and max(abs(z - depth) for z in ends) <= _DEPTH_TOL
                and interface_side(ma, phase, j, not above)[0] > 0.0
            ):
                continue
            x_crit = tau = 0.0
            for (k, h, va, vb, g), side in zip(legs, sides):
                on_leg = k < j if side else k >= j
                if not np.any(on_leg):
                    continue
                h, va, vb, g = h[on_leg], va[on_leg], vb[on_leg], g[on_leg]
                if not np.all(_can_cross(va, vb, v_i)):
                    break
                ca = np.sqrt(np.maximum((v_i - va) * (v_i + va), 0.0)) / v_i
                cb = np.sqrt(np.maximum((v_i - vb) * (v_i + vb), 0.0)) / v_i
                x_crit += float(np.sum(h * (va + vb) / (v_i * (ca + cb))))
                tau += float(np.sum(_gradient_leg_times(h, va, vb, g, ca, cb)[1]))
            else:
                if X >= x_crit - roundoff:
                    wave = InterfaceWave(X / v_i + tau, j, layer, v_i, above, between)
                    if j not in waves or wave.time < waves[j].time:
                        waves[j] = wave
    return [waves[j] for j in sorted(waves)]


def direct_channel(ma: ModelArrays, z_src: float, z_rcv: float, phase: str) -> bool:
    r"""Whether the direct wave between two depths lies in a low-velocity channel.

    A ray with the turning velocity :math:`u = 1/p` turns below the deeper
    endpoint in a layer with a positive gradient, and above the shallower
    endpoint in a layer with a negative gradient, if the velocity between
    the turning point and the endpoints stays below :math:`u`.  Where one
    :math:`u` turns a ray both above and below, a ray with more than one
    turning point connects the endpoints at some offsets.  The result is
    cached on *ma*.
    """
    gradient = ma.gradient(phase)
    if gradient is None or not (np.any(gradient < 0.0) and np.any(gradient > 0.0)):
        return False
    z_s, z_d = (float(z_src), float(z_rcv)) if z_src <= z_rcv else (float(z_rcv), float(z_src))
    return _cached(
        ma, "_channels", (z_s, z_d, normalize_phase(phase)), lambda: _channel(ma, z_s, z_d, phase)
    )


def _channel(ma, z_s, z_d, phase) -> bool:
    velocity, gradient = _velocity_line(ma, phase)
    depths = ma.depths
    n = len(depths)
    l_s, l_d = _layer_index(z_s, depths), _layer_index(z_d, depths)

    def v(k, z):
        return float(velocity[k] + gradient[k] * (z - depths[k]))

    # Largest velocity between the endpoints.  Parts of a layer that are too
    # thin for the solver do not count, here and below.
    parts = [(k, max(z_s, depths[k]), min(z_d, depths[k + 1]) if k + 1 < n else z_d)
             for k in range(l_s, l_d + 1)]
    between = max(
        (max(v(k, top), v(k, bottom)) for k, top, bottom in parts if bottom - top > _DEPTH_TOL),
        default=v(_lone_leg_layer(depths, z_s, z_d), z_s),
    )
    # Ranges of the turning velocity below the deeper endpoint ...
    fluid = (velocity == 0.0) & (gradient == 0.0)
    below, fastest = [], between
    for m in range(l_d, n):
        top, bottom = max(depths[m], z_d), depths[m + 1] if m + 1 < n else math.inf
        if bottom - top <= _DEPTH_TOL:
            continue
        if fluid[m]:
            break
        fastest = max(fastest, v(m, top))
        end = v(m, bottom) if math.isfinite(bottom) else math.inf
        if gradient[m] > 0.0 and fastest < end:
            below.append((fastest, end))
        fastest = max(fastest, end)
    # ... and above the shallower endpoint.
    above, fastest = [], between
    for m in range(l_s, -1, -1):
        bottom = min(depths[m + 1], z_s) if m + 1 < n else z_s
        if m > 0 and bottom - depths[m] <= _DEPTH_TOL:
            continue
        if fluid[m]:
            break
        fastest = max(fastest, v(m, bottom))
        end = v(m, depths[m]) if m > 0 else math.inf
        if gradient[m] < 0.0 and fastest < end:
            above.append((fastest, end))
        fastest = max(fastest, end)
    return any(max(a0, b0) < min(a1, b1) for a0, a1 in below for b0, b1 in above)
