r"""
Batch solver for layers with velocity gradients.

The functions here trace many rays at once, as :mod:`laytracer.batch` does in
layers of constant velocity.  Their formulas are those of the code that traces
one ray: :func:`~laytracer.solve` for legs with a linear velocity,
:mod:`laytracer.turning` for turning rays and waves along interfaces, and
:mod:`laytracer.sensitivity` for the derivatives.

Only the search for the turning rays is different.  On a branch, the turning
velocity is :math:`u = u_0 + g w`, where :math:`w` is the distance of the
turning point from its position at the start of the branch.  With the legs
:math:`k` between the endpoints and the edge :math:`e` of the turning layer,
crossed :math:`m_k` times, and :math:`R = \sqrt{u^2 - v^2}`,

.. math::

   X = \sum_k \frac{m_k h_k (v_a + v_b)}{R_a + R_b} + \frac{2 R_e}{g}, \qquad
   \frac{1}{u} \frac{\mathrm{d}X}{\mathrm{d}w} = \frac{2}{R_e}
   - g \sum_k \frac{m_k h_k (v_a + v_b)}{R_a R_b (R_a + R_b)}.

Both sums and :math:`2/R_e` decrease with :math:`w`, and :math:`2 R_e/g`
increases.  The values at the two ends of an interval of :math:`w` therefore
give strict limits for the offset and for the sign of its slope inside it.  An
interval whose limits exclude the offset of a pair has no ray.  An interval on
which the offset is monotonic has at most one, which a Newton iteration finds.
Any other interval is divided into two.  This finds all rays of a branch, also
near a caustic, and needs no samples of it.  A search of the same kind finds
the folds of the branches, which the diagnostics need (see ``_find_folds``).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import repeat

import numpy as np

from . import batch
from .batch import (
    _THIN,
    _VERTICAL,
    _coefficient_product,
    _end_layers,
    _Layers,
    _leg_points,
    _parts,
    _paths,
    _store,
    _store_diagnostics,
    _store_no_ray,
    _store_paths,
    _store_records,
    _sum,
)
from .model import velocity_key
from .sensitivity import _asinh_remainder, _empty_sensitivity, _leg_integrals
from .solver import (
    _FLOAT_EPS,
    _JUNCTION_RTOL,
    _TIE_RTOL,
    _atanh_remainder,
    _gradient_leg_times,
)

# An offset within this relative distance of the first or the last ray of a
# family stays for the code that traces one ray.
_EDGE_RTOL = 1e-11


@dataclass(frozen=True)
class _Lines:
    """Velocity of one phase in the layers of :class:`~laytracer.batch._Layers`.

    In layer ``k`` it is ``v[k] + g[k] * (z - depths[k])``.  The velocity of S
    waves in a fluid is infinite, so that no ray and no wave passes it.
    """

    tops: np.ndarray
    bottoms: np.ndarray
    depths: np.ndarray
    v: np.ndarray
    g: np.ndarray

    @classmethod
    def of(cls, layers: _Layers, key: str) -> "_Lines":
        return cls(layers.tops, layers.bottoms, layers.depths, layers.v[key], layers.g[key])

    def upside_down(self) -> "_Lines":
        """The model turned upside down, where a point at the depth z has the depth -z."""
        return _Lines(
            -self.bottoms[::-1], -self.tops[::-1], -self.depths[::-1], self.v[::-1], -self.g[::-1]
        )

    def layer(self, z: np.ndarray) -> np.ndarray:
        """Layer of each depth; an interface belongs to the layer below it."""
        return np.searchsorted(self.tops[1:], z, side="right")

    def at(self, layer: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Velocity in each *layer* at the depths *z*."""
        return self.v[layer] + self.g[layer] * (z - self.depths[layer])

    def continued(self) -> np.ndarray:
        """Whether each layer continues the velocity line of the layer above it.

        The tolerance is that of ``_smooth_interface``.
        """
        k, same = np.arange(1, len(self.v)), np.ones(len(self.v), dtype=bool)
        same[0] = False
        above, below = self.at(k - 1, self.tops[1:]), self.at(k, self.tops[1:])
        for a, b in ((above, below), (self.g[:-1], self.g[1:])):
            same[1:] &= np.abs(a - b) <= 1e-12 * np.maximum(np.abs(a), np.abs(b))
        return same

    def legs(self, z_a, z_b, rows: slice = slice(None)) -> tuple[np.ndarray, ...]:
        """Legs between two depths of each ray in the layers *rows*.

        Returns the thickness of each layer on the way and the velocities at
        the top and the bottom of this part of it, each with the shape
        ``(L, n)``; 0 where a ray does not cross the layer.
        """
        depths, v, g = (x[rows, None] for x in (self.depths, self.v, self.g))
        upper = np.maximum(np.minimum(z_a, z_b), self.tops[rows, None])
        lower = np.minimum(np.maximum(z_a, z_b), self.bottoms[rows, None])
        h = lower - upper
        return tuple(
            np.where(h > _THIN, x, 0.0)
            for x in (h, v + g * (upper - depths), v + g * (lower - depths))
        )


def _own_layers(lines: _Lines, z_a: np.ndarray, z_b: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Layer of each ray that runs in one layer, as ``_lone_leg_layer`` gives it, else -1.

    *h* has the thickness of the layers between the endpoints.
    """
    return np.where(np.count_nonzero(h, axis=0) > 1, -1, lines.layer(0.5 * (z_a + z_b)))


def _leg_times(h, va, vb, g, ca, cb) -> list[np.ndarray]:
    """Times and intercept times of ``_gradient_leg_times``; 0 for legs without thickness."""
    return [np.where(h > 0.0, t, 0.0) for t in _gradient_leg_times(h, va, vb, g, ca, cb)]


# =======================================================================
#  Rays without a turning point, and arcs in one layer
# =======================================================================

def _solve_curved_offsets(
    h: np.ndarray, va: np.ndarray, vb: np.ndarray, X: np.ndarray, tol: float, max_iter: int,
) -> tuple[np.ndarray, ...]:
    r"""Solve :math:`X(q) = X_R` for many rays with the iteration of ``_solve_gradient``.

    Parameters
    ----------
    h, va, vb : numpy.ndarray
        Thickness of each leg of each ray (m) and velocities at its top and
        bottom (m/s), shape ``(N, n)``; 0 where a ray does not have the leg.
    X : numpy.ndarray
        Epicentral distances :math:`X_R` (m), shape ``(n,)``; 0 for a vertical
        ray, which has the solution :math:`q = 0`.
    tol, max_iter
        As in :func:`~laytracer.solve`.

    Returns
    -------
    q, vmax : numpy.ndarray
        Dimensionless ray parameter and largest velocity of each ray (m/s).
    ca, cb : numpy.ndarray
        Cosines at the top and the bottom of each leg, shape ``(N, n)``.
    reached : numpy.ndarray of bool
        The rays that exist.
    largest : numpy.ndarray
        Largest offset of each ray (m): infinite if a layer of constant
        velocity is the fastest one.
    solved : numpy.ndarray of bool
        The rays that meet the tolerance or do not exist.
    iterations, q_initial, residual : numpy.ndarray
        Number of iterations of each ray, its initial *q* and its final
        :math:`X(q) - X_R` (m).
    """
    vmax = np.maximum(va, vb).max(axis=0)
    la, lb = va / vmax, vb / vmax
    sa, sb = (1.0 - la) * (1.0 + la), (1.0 - lb) * (1.0 + lb)
    lam = h * (la + lb)

    # The largest offset, or the intercept of the asymptote if a flat leg has none
    flat = (sa == 0.0) & (sb == 0.0)
    limit = _sum(np.where(flat, 0.0, lam / np.where(flat, 1.0, np.sqrt(sa) + np.sqrt(sb))))
    bounded = ~flat.any(axis=0)
    reached = ~bounded | (X < limit)
    solved = ~(bounded & (np.abs(X - limit) <= _EDGE_RTOL * X))

    def terms(q):
        ra, rb = np.sqrt(1.0 + sa * (q * q)), np.sqrt(1.0 + sb * (q * q))
        slope = lam / (ra + rb)
        return ra, rb, slope, q * _sum(slope) - X

    # The initial estimate of _solve_gradient: the better one of the near and the far field
    near = X / _sum(0.5 * lam)
    ends = (sa == 0.0) | (sb == 0.0)
    other_s, other_l = np.where(sa == 0.0, sb, sa), np.where(sa == 0.0, lb, la)
    far = np.where(
        bounded,
        _sum(np.where(ends, h * (other_l + 1.0) / other_s, 0.0)) / (limit - X),
        np.where(X > limit, (X - limit) / _sum(np.where(flat, h, 0.0)), near),
    )
    q = q_initial = np.where(np.abs(terms(far)[3]) < np.abs(terms(near)[3]), far, near)

    ra, rb, slope, C = terms(q)
    done = ~(reached & solved) | (X == 0.0)
    iterations = np.zeros(X.shape, dtype=np.int64)
    for _ in range(max_iter):
        iterations += ~done
        # The smaller root of the quadratic equation, or the linear step
        slope = slope / (ra * rb)
        B = _sum(slope)
        A = -0.5 * q * _sum(
            slope * (sa / (ra * ra) + sb / (rb * rb) + (sa / ra + sb / rb) / (ra + rb))
        )
        disc = B * B - 4.0 * A * C
        q_new = q - 2.0 * C / (B + np.sqrt(np.where(disc < 0.0, B * B, disc)))
        q = np.where(done, q, np.where(q_new > 0.0, q_new, 0.5 * q))
        ra, rb, slope, C = terms(q)
        done |= np.abs(C) < tol
        if done.all():
            break
    root_q = np.sqrt(1.0 + q * q)
    return (
        q, vmax, ra / root_q, rb / root_q, reached, np.where(bounded, limit, np.inf),
        solved & (done | ~reached), iterations, q_initial, C,
    )


def _at_endpoint(
    row: np.ndarray, at_top: np.ndarray, h: np.ndarray, va: np.ndarray, vb: np.ndarray,
    ca: np.ndarray, cb: np.ndarray, xp: np.ndarray, turn, p: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Velocity, cosine and curvature in the ray plane at one endpoint of each ray.

    The endpoint is the top (*at_top*) or the bottom of the leg in *row*, and
    the wave comes from the other end of this leg.  *xp* has the
    derivatives of the offset of the legs, and *turn* that of the part in the
    turning layer.
    """
    ray = np.arange(len(row))
    tops, bottoms = (va[row, ray], ca[row, ray]), (vb[row, ray], cb[row, ray])
    v_e, c_e = (np.where(at_top, a, b) for a, b in zip(tops, bottoms))
    v_f, c_f = (np.where(at_top, b, a) for a, b in zip(tops, bottoms))
    h = h[row, ray]
    rest = _sum(np.where(np.arange(len(xp))[:, None] == row, 0.0, xp)) + turn
    curvature = (
        v_e * (c_f + c_e) * (1.0 - p * p * ((v_e - v_f) / h) * rest * c_f)
        / (h * (v_f + v_e) + rest * c_f * c_e * (c_f + c_e))
    )
    return v_e, c_e, curvature


def _wavefront(
    ends: list[tuple[np.ndarray, ...]], xp: np.ndarray, p: np.ndarray, X: np.ndarray,
) -> dict:
    """Outputs that follow from the velocity, cosine and curvature at both endpoints."""
    (v_s, c_s, k_s), (v_r, c_r, k_r) = ends
    vertical = X == 0.0
    across = (np.where(vertical, v / xp, p * v / X) for v in (v_s, v_r))
    return {
        "dxdp": xp,
        "spread": np.where(vertical, xp, np.sqrt(X * np.abs(xp) * c_s * c_r / p)),
        "cosines": np.array([c_s, c_r]).T,
        "curvatures": np.moveaxis(np.array([*zip((k_s, k_r), across)]), -1, 0),
    }


@np.errstate(divide="ignore", invalid="ignore")
def trace_curved_block(
    pairs: np.ndarray, src: np.ndarray, rcv: np.ndarray, phases: list[str], interactions: tuple,
    layers: _Layers, kw: dict, columns: dict, solved: np.ndarray,
) -> None:
    """Trace *pairs* whose legs can cross layers with a velocity gradient.

    The arguments are those of ``_trace_block`` in :mod:`laytracer.batch`,
    which gets the pairs without such a layer on their path.  A direct wave
    is here the ray without a turning point, or the arc in one layer; see
    :func:`trace_turning_rays`.  A pair that no ray connects gets an empty
    path and the reason, and its other outputs keep their NaN.
    """
    start, end, X, depths, down, rows, legs, exists = _paths(
        pairs, src, rcv, phases, interactions, layers
    )
    X = np.where(X < _VERTICAL, 0.0, X)
    keys = [velocity_key(phase) for phase in phases]
    g = [layers.g[key][rows] for key in keys]
    curved = np.any([leg[slope != 0.0].any(axis=0) for leg, slope in zip(legs, g)], axis=0)
    arc = np.zeros(len(pairs), dtype=bool)
    if not interactions:
        lines = _Lines.of(layers, keys[0])
        own = _own_layers(lines, depths[0], depths[1], legs[0])
        # Also between endpoints at one depth; a vertical ray is straight
        arc = (own >= 0) & (lines.g[own] != 0.0) & (X > 0.0)
        if arc.any():
            _trace_arcs(pairs[arc], start[arc], end[arc], X[arc], own[arc], keys[0], layers,
                        columns, solved)
    straight, exists = ~(curved | arc), exists & curved & ~arc
    if straight.any():
        batch._trace_block(
            pairs[straight], src, rcv, phases, interactions, layers, kw, columns, solved
        )
    if not exists.all():
        if exists.any():
            trace_curved_block(
                pairs[exists], src, rcv, phases, interactions, layers, kw, columns, solved
            )
        return

    h, va, vb = (np.concatenate(parts) for parts in zip(*(
        _Lines.of(layers, key).legs(z_a, z_b, rows)
        for key, z_a, z_b in zip(keys, depths, depths[1:])
    )))
    q, vmax, ca, cb, reached, largest, done, *iteration = _solve_curved_offsets(
        h, va, vb, X, kw["tol"], kw["max_iter"]
    )
    # A velocity that is not positive raises an error in the code for one ray.
    done &= ((np.minimum(va, vb) > 0.0) | (h == 0.0)).all(axis=0)
    solved[pairs[done]] = True
    beyond, done = done & ~reached, done & reached
    _store_no_ray(columns, pairs[beyond], (
        f"No ray of this itinerary reaches the offset {x:.9g} m: without a turning point, its "
        f"largest offset is {limit:.9g} m." for x, limit in zip(X[beyond], largest[beyond])
    ))
    if not done.any():
        return
    pairs, start, end, X, q, vmax, largest, iterations, q_initial, residual = (
        x[done] for x in (pairs, start, end, X, q, vmax, largest, *iteration)
    )
    h, va, vb, ca, cb = (x.compress(done, axis=1) for x in (h, va, vb, ca, cb))
    depths, down = [z[done] for z in depths], [going_down[done] for going_down in down]

    p = q / (vmax * np.sqrt(1.0 + q * q))
    dt = _leg_times(h, va, vb, np.concatenate(g)[:, None], ca, cb)[0]
    values = {"tt": _sum(dt), "p": p}
    if columns["tstar"] is not None:
        quality = np.concatenate([layers.quality[key][rows] for key in keys])
        values["tstar"] = _sum(dt / quality[:, None])
    legs = np.split(h, len(keys))
    if any(columns[name] is not None for name in (
        "spread", "dxdp", "cosines", "curvatures", "diagnostics", "sensitivities"
    )):
        xp = h * (va + vb) / (ca * cb * (ca + cb))
        last = len(h) - len(legs[-1])
        ends = [
            _at_endpoint(row, at_top, h, va, vb, ca, cb, xp, 0.0, p) for row, at_top in (
                (_end_layers(legs[0], down[0]), down[0]),
                (last + _end_layers(legs[-1], ~down[-1]), ~down[-1]),
            )
        ]
        values.update(_wavefront(ends, _sum(xp), p, X))
    if columns["directions"] is not None:
        values["directions"] = np.where([down[0], down[-1]], 1.0, -1.0).T
    if columns["trans"] is not None or columns["complex"] is not None:
        coefficients = _coefficient_product(
            legs, phases, down, interactions, rows.start, layers.tops, layers.material,
            p, q, vmax, kw["transcoef_method"],
        )
        values["complex"], values["trans"] = coefficients, np.abs(coefficients)
    _store(columns, pairs, values)
    if columns["diagnostics"] is not None:
        root_q, edge = np.sqrt(1.0 + q * q), largest - X
        if not interactions:
            edge = _own_edge_distances(lines, depths, own[done], X, vmax, largest)
        _store_diagnostics(
            columns["diagnostics"], pairs, "q_newton",
            q_initial / (vmax * np.sqrt(1.0 + q_initial * q_initial)), p, iterations, q_initial,
            q, residual,
            np.where(X == 0.0, 1.0, q * values["dxdp"] / (vmax * (root_q * root_q * root_q) * X)),
            1.0 / (root_q * (root_q + q)), edge,
        )
    path = depths, keys, down, [h, va, vb, ca, cb], layers, rows, p
    if columns["rays"] is not None:
        _store_paths(
            pairs, start, end, np.where(X == 0.0, 1.0, X), _leg_paths(*path), columns["rays"]
        )
    if columns["sensitivities"] is not None:
        _store_curved_sensitivities(
            columns["sensitivities"], pairs, start, end, *path, values["dxdp"]
        )


def _leg_paths(
    depths: list, keys: list, down: list, legs: list, layers: _Layers, rows: slice, p: np.ndarray,
) -> list[list[np.ndarray]]:
    """Points of the ray paths on each leg, as ``_store_paths`` gets them.

    The arguments are those of :func:`_store_curved_sensitivities`.
    """
    h, va, vb, ca, cb = legs
    dx = p * h * (va + vb) / (ca + cb)
    bend = p * np.concatenate([layers.g[key][rows] for key in keys])[:, None]
    return [
        _leg_points(layers.tops[rows], layers.bottoms[rows], *leg, bend=curve)
        for *leg, curve in zip(
            np.split(h, len(keys)), np.split(dx, len(keys)), depths, depths[1:], down,
            np.split(bend, len(keys)),
        )
    ]


def _store_curved_sensitivities(
    column: list, pairs: np.ndarray, start: np.ndarray, end: np.ndarray, depths: list, keys: list,
    down: list, legs: list, layers: _Layers, rows: slice, p: np.ndarray, dXdp: np.ndarray,
    arc: tuple | None = None, glide: tuple | None = None,
) -> None:
    """Write one record per pair, with the formulas of ``_path_sensitivity``.

    *depths*, *keys* and *down* are those of the legs in
    :func:`trace_curved_block`, and *legs* has their thicknesses, velocities
    and cosines, with one row for each leg and each layer of *rows*.

    A turning ray has two legs, and gives in *arc* its turning layer, the
    turning velocity, the velocity and the cosine at the edge of this layer,
    its gradient, and whether the edge is the depth of an endpoint inside it.
    A wave along an interface gives in *glide* the key of its velocity, its
    layer, the length of its path there, the row of the interface, whether it
    runs below it, and the index of the leg to the interface.
    """
    n, everyone, layer_rows = len(pairs), np.arange(len(pairs)), layers.rows[rows]
    size, tops = len(layer_rows), layer_rows - layer_rows[0]
    families = list(dict.fromkeys([*keys, *(glide or ())[:1]]))
    h, va, vb, ca, cb = legs
    g = np.concatenate([layers.g[key][rows] for key in keys])[:, None]
    lever = np.concatenate([
        np.maximum(np.minimum(z_a, z_b), layers.tops[rows, None]) - layers.depths[rows, None]
        for z_a, z_b in zip(depths, depths[1:])
    ])
    J0, M0, J1, M1 = _leg_integrals(h, va, vb, g, p, ca, cb)
    of_legs = np.array([-J0, -M0 / dXdp, -(lever * J0 + J1), -(lever * M0 + p * M1) / dXdp])
    # Derivatives with respect to the depth of the top and of the bottom of each leg
    of_ends = np.array([
        [-ca / va, p * va / (ca * dXdp)], [cb / vb, -p * vb / (cb * dXdp)],
    ])
    if glide is not None:
        of_legs[[1, 3]] = of_ends[:, 1] = 0.0
    at_interface = np.array([h > 0.0, h > 0.0])

    def take_end(leg, top, where=True):
        """Derivatives for the *top* of a leg or its bottom, which then counts at no interface."""
        row = leg * size + _end_layers(h[leg * size:(leg + 1) * size], top)
        side = np.where(top, 0, 1)
        at_interface[side, row, everyone] &= ~np.asarray(where)
        return of_ends[side, :, row, everyone].T

    # The ends of the path move with the source and the receiver, not with an interface.
    ends = [take_end(0, down[0]), take_end(len(keys) - 1, ~down[-1])]
    if arc is not None:
        for leg, top in ((0, ~down[0]), (1, down[1])):
            take_end(leg, top, arc[-1])
    if glide is not None:
        leg = glide[-1]
        meeting = take_end(leg, ~down[leg]) + take_end(leg + 1, down[leg + 1])

    velocities = np.zeros((4, len(families), size, n))
    crossed = np.zeros((len(families), size, n), dtype=bool)
    interfaces = np.zeros((2, tops[-1] + 2, n))
    moved = np.zeros(interfaces.shape[1:], dtype=bool)
    for leg, key in enumerate(keys):
        part, k = slice(leg * size, (leg + 1) * size), families.index(key)
        velocities[:, k] += np.where(h[part] > 0.0, of_legs[:, part], 0.0)
        crossed[k] |= h[part] > 0.0
        for side in (0, 1):
            at = at_interface[side, part]
            interfaces[:, tops + side] += np.where(at, of_ends[side][:, part], 0.0)
            moved[tops + side] |= at
    if arc is not None:
        layer, u, v_e, c_e, g, inside = arc
        size_g, below = np.abs(g), g > 0.0
        lever = depths[1] - layers.depths[layer]
        J0, M0 = 2.0 * c_e / (size_g * v_e), -2.0 * p * v_e / (size_g * c_e)
        J1 = 2.0 * c_e**3 * _atanh_remainder(c_e) / (size_g * g)
        M1 = -2.0 * u * u * c_e / (size_g * g)
        velocities[:, 0, layer, everyone] += [
            -J0, -M0 / dXdp, -(lever * J0 + J1), -(lever * M0 + p * M1) / dXdp
        ]
        crossed[0, layer, everyone] = True
        edge = np.where(below, 1.0, -1.0) * [-c_e / v_e, p * v_e / (c_e * dXdp)]
        row = tops[layer] + ~below
        for k in (0, 1):
            leg = h[k * size:(k + 1) * size].any(axis=0)
            ends[k] = np.where(leg, ends[k], edge)
            leg &= ~inside
            interfaces[:, row[leg], everyone[leg]] += edge[:, leg]
            moved[row[leg], everyone[leg]] = True
    # An interface also moves the velocity line of the layer below it.
    for k, key in enumerate(families):
        slope = layers.g[key][rows]
        lines = np.flatnonzero((slope != 0.0) & (layer_rows >= 1))
        interfaces[:, tops[lines]] -= slope[lines, None] * velocities[:2, k, lines]
        moved[tops[lines]] |= crossed[k, lines]
    if glide is not None:
        key, layer, length, row, below, leg = glide
        k, at, row = families.index(key), layer - rows.start, row - layer_rows[0]
        of_wave = -p * p * np.array([length, np.ones(n)])
        lever = depths[leg + 1] - layers.depths[layer]
        velocities[:, k, at, everyone] += np.concatenate([of_wave, lever * of_wave])
        crossed[k, at, everyone] = True
        # The velocity of a wave above the interface also changes with the depth of the interface.
        g = np.where(below, 0.0, layers.g[key][layer])
        interfaces[:, row, everyone] += meeting + g * of_wave
        moved[row, everyone] = True
        line = (g != 0.0) & (layers.rows[layer] >= 1)
        interfaces[:, tops[at[line]], everyone[line]] -= (g * of_wave)[:, line]
        moved[tops[at[line]], everyone[line]] = True
    _store_records(
        column, pairs, start, end, families, layer_rows, crossed, velocities, moved, interfaces,
        *np.array(ends).transpose(1, 0, 2), p, dXdp,
    )


def _store_arc_sensitivities(
    column: list, pairs: np.ndarray, start: np.ndarray, end: np.ndarray, r: np.ndarray,
    v1: np.ndarray, v2: np.ndarray, c1: np.ndarray, c2: np.ndarray, g: np.ndarray,
    layer: np.ndarray, p: np.ndarray, dXdp: np.ndarray, key: str, layers: _Layers,
) -> None:
    """Write one record per pair, with the formulas of ``_arc_sensitivity``."""
    n, everyone, dz = len(pairs), np.arange(len(pairs)), end[:, 2] - start[:, 2]
    W2, root12 = v1 * v2 + 0.25 * (g * r) ** 2, np.sqrt(v1 * v2)
    dt_dv1, dt_dv2 = (-r / (2.0 * v * np.sqrt(W2)) for v in (v1, v2))
    s = np.abs(g) * r / (2.0 * root12)
    dt_dg = (r / root12) * _asinh_remainder(s) * g * r * r / (4.0 * v1 * v2)
    dp_dv1, dp_dv2 = -p * v2 / (2.0 * W2), -p * v1 / (2.0 * W2)
    dp_dg = -p * g * r * r / (4.0 * W2)
    lever1, lever2 = (point[:, 2] - layers.depths[layer] for point in (start, end))
    velocities = np.zeros((4, 1, len(layers.rows), n))
    velocities[:, 0, layer, everyone] = [
        dt_dv1 + dt_dv2, dp_dv1 + dp_dv2, dt_dg + dt_dv1 * lever1 + dt_dv2 * lever2,
        dp_dg + dp_dv1 * lever1 + dp_dv2 * lever2,
    ]
    crossed = np.zeros(velocities.shape[1:], dtype=bool)
    crossed[0, layer, everyone] = True
    # The top of the layer moves its velocity line; the first row is no interface.
    row = layers.rows[layer]
    interfaces = np.zeros((2, layers.rows[-1] + 2, n))
    interfaces[:, row, everyone] = -g * velocities[:2, 0, layer, everyone]
    moved = np.zeros(interfaces.shape[1:], dtype=bool)
    moved[row, everyone] = row >= 1
    dp_ddz = -p * dz * (1.0 / (r * r) + g * g / (4.0 * W2))
    _store_records(
        column, pairs, start, end, [key], layers.rows, crossed, velocities, moved, interfaces,
        np.array([-c1 / v1, c2 / v2]), np.array([-dp_ddz + g * dp_dv1, dp_ddz + g * dp_dv2]),
        p, dXdp,
    )


def _largest_arcs(
    lines: _Lines, layer: np.ndarray, v1: np.ndarray, v2: np.ndarray,
) -> np.ndarray:
    """Largest offset (m) of the arcs in each *layer*, as ``_arc_largest_offset`` gives it.

    This arc turns at the boundary of the layer.  *v1* and *v2* are the
    velocities at the endpoints.
    """
    g = lines.g[layer]
    limit = lines.at(layer, np.where(g > 0.0, lines.bottoms[layer], lines.tops[layer]))
    return (
        np.sqrt((limit - v1) * (limit + v1)) + np.sqrt((limit - v2) * (limit + v2))
    ) / np.abs(g)


def _trace_arcs(
    pairs: np.ndarray, start: np.ndarray, end: np.ndarray, X: np.ndarray, layer: np.ndarray,
    key: str, layers: _Layers, columns: dict, solved: np.ndarray,
) -> None:
    """Trace the rays that run in one *layer* with a gradient.

    The formulas are those of ``_solve_arc``.
    """
    lines = _Lines.of(layers, key)
    g, dz = lines.g[layer], end[:, 2] - start[:, 2]
    v1, v2 = (
        lines.at(layer, np.clip(point[:, 2], lines.tops[layer], lines.bottoms[layer]))
        for point in (start, end)
    )
    r = np.hypot(X, dz)
    root12 = np.sqrt(v1 * v2)
    W = np.sqrt(v1 * v2 + 0.25 * (g * r) ** 2)
    c1 = (g * r * r + 2.0 * v1 * dz) / (2.0 * r * W)
    c2 = (2.0 * v2 * dz - g * r * r) / (2.0 * r * W)
    turns = c1 * c2 < 0.0
    largest = _largest_arcs(lines, layer, v1, v2)
    done = (v1 > 0.0) & (v2 > 0.0) & ~layers.unusable[key][layer]
    done &= ~turns | (np.abs(X - largest) > _EDGE_RTOL * X)
    solved[pairs[done]] = True
    beyond = done & turns & (X > largest)
    _store_no_ray(columns, pairs[beyond], repeat(
        "No ray in the layer: the arc between the endpoints turns outside it."
    ))
    done &= ~beyond
    if not done.any():
        return
    pairs, start, end, X, layer, g, v1, v2, r, root12, W, c1, c2, turns, largest = (
        x[done] for x in (
            pairs, start, end, X, layer, g, v1, v2, r, root12, W, c1, c2, turns, largest
        )
    )

    s = np.abs(g) * r / (2.0 * root12)
    time, p = r / root12 * (np.arcsinh(s) / s), X / (r * W)
    dXdp = np.where(c1 * c2 != 0.0, r * W / (c1 * c2), np.inf)
    _store(columns, pairs, {
        "tt": time, "p": p, "tstar": time / layers.quality[key][layer], "spread": r * W,
        "dxdp": dXdp, "cosines": np.abs([c1, c2]).T, "directions": np.sign([c1, c2]).T,
        "curvatures": (p / X * np.array([[v1, v1], [v2, v2]])).transpose(2, 0, 1),
        "turning": np.where(turns, layers.rows[layer], -1), "trans": 1.0, "complex": 1.0,
    })
    if columns["diagnostics"] is not None:
        # q of the fastest point: the turning point, or the faster endpoint
        q = np.where(turns, np.inf, p * np.maximum(v1, v2) / np.abs(np.where(v1 >= v2, c1, c2)))
        root_q = np.sqrt(1.0 + q * q)
        _store_diagnostics(
            columns["diagnostics"], pairs, "arc", p, p, 0, q, q, 0.0,
            np.where(q < np.inf, p * np.abs(dXdp) / (X * (root_q * root_q)), 0.0),
            1.0 / (root_q * (root_q + q)), np.maximum(largest - X, 0.0),
        )
    if columns["rays"] is not None:
        everyone = np.ones((1, len(pairs)), dtype=bool)
        _store_paths(pairs, start, end, X, [
            [X[None], end[:, 2][None], everyone, (p * g)[None]]
        ], columns["rays"])
    if columns["sensitivities"] is not None:
        _store_arc_sensitivities(
            columns["sensitivities"], pairs, start, end, r, v1, v2, c1, c2, g, layer, p, dXdp,
            key, layers,
        )


# =======================================================================
#  Turning rays
# =======================================================================

@np.errstate(divide="ignore", invalid="ignore")
def trace_turning_rays(
    pairs: np.ndarray, src: np.ndarray, rcv: np.ndarray, phases: list[str], interactions: tuple,
    layers: _Layers, kw: dict, columns: dict, solved: np.ndarray,
) -> None:
    """Replace the ray of the *solved* pairs by a turning ray that arrives before it.

    The *pairs* are those of :func:`trace_curved_block` without *interactions*.
    """
    diagnostics, lines = columns["diagnostics"], _Lines.of(layers, velocity_key(phases[0]))
    if diagnostics is not None and np.any(lines.continued() & (lines.g != 0.0)):
        # The edges of a family of rays that continues across an interface are left to the code
        # that traces one ray.
        solved[pairs] = False
        return
    i, j = np.divmod(pairs, len(rcv))
    X = np.sqrt((rcv[j, 0] - src[i, 0]) ** 2 + (rcv[j, 1] - src[i, 1]) ** 2)
    keep = solved[pairs]
    if diagnostics is None:
        # A vertical ray does not turn.  Only its diagnostics depend on the turning rays.
        keep &= X >= _VERTICAL
    pairs, i, j, X = (x[keep] for x in (pairs, i, j, X))
    z_s, z_r = src[i, 2], rcv[j, 2]
    z_1, z_2 = np.minimum(z_s, z_r), np.maximum(z_s, z_r)
    own = _own_layers(lines, z_1, z_2, lines.legs(z_1, z_2)[0])

    # Rays that turn above both endpoints: the same in the model turned upside down
    above = lines.upside_down()
    own_above = np.where(own < 0, -1, len(lines.v) - 1 - own)
    found_below, undecided, has_branch, (low, high) = _find_turning_rays(lines, z_1, z_2, X, own)
    found_above, undecided_above, has_branch_above, (low_above, high_above) = _find_turning_rays(
        above, -z_2, -z_1, X, own_above
    )
    solved[pairs[undecided | undecided_above]] = False

    # The earliest ray of each pair; on a tie, the one of the block, then the first one in the lists
    # that touches no caustic, and then the first of the others
    rays = [np.concatenate(both) for both in zip(found_below, found_above)]
    ray, falling, time = rays[0], rays[4], rays[-1]
    own_time = columns["tt"][pairs]
    n_rays = np.isfinite(own_time) + np.bincount(ray, minlength=len(pairs))
    latest = own_time.copy()
    np.fmin.at(latest, ray, time)
    latest *= 1.0 + _TIE_RTOL
    order = np.lexsort((falling, ray))
    early = order[time[order] <= latest[ray[order]]]
    first = early[np.diff(ray[early], prepend=-1) != 0]
    first = first[~(own_time[ray[first]] <= latest[ray[first]])]
    for part, model, below in (
        (first[first < len(found_below[0])], lines, True),
        (first[first >= len(found_below[0])], above, False),
    ):
        if len(part):
            k, *values = (x[part] for x in rays)
            _store_turning_rays(
                pairs[k], src[i[k]], rcv[j[k]], X[k], model, below, *values, phases[0], layers, kw,
                columns, solved,
            )
    if diagnostics is None:
        return
    diagnostics["n_rays"][pairs] = n_rays
    for pair in pairs[(n_rays == 0) & (has_branch | has_branch_above)].tolist():
        reason = f"{diagnostics['failure_reason'][pair]} No turning ray reaches it either."
        diagnostics["failure_reason"][pair] = reason
        if columns["sensitivities"] is not None:
            columns["sensitivities"][pair] = _empty_sensitivity(False, reason)
    # In a channel, one velocity turns a ray both above and below the endpoints, as in _channel().
    both = np.maximum(low[:, None], low_above) < np.minimum(high[:, None], high_above)
    diagnostics["channel"][pairs] = both.any(axis=(0, 1))


def _find_turning_rays(
    lines: _Lines, z_1: np.ndarray, z_2: np.ndarray, X: np.ndarray, own: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Find all rays that turn below both endpoints.

    Parameters
    ----------
    lines : _Lines
        Velocities of the phase.
    z_1, z_2 : numpy.ndarray
        Depths of the shallower and of the deeper endpoint of each pair (m).
    X : numpy.ndarray
        Epicentral distances (m).
    own : numpy.ndarray of int
        The layer whose turning rays are the arcs between the endpoints, or -1.

    Returns
    -------
    rays : list of numpy.ndarray
        One entry for each ray, from the nearest turning point to the
        farthest: its pair, its turning layer, the velocity :math:`u_0`, the
        product :math:`g w`, whether the offset decreases along the branch
        there, the number of iterations, the initial ray parameter (s/m), and
        the travel time (s).
    undecided : numpy.ndarray of bool
        The pairs that stay for the code that traces one ray.
    has_branch : numpy.ndarray of bool
        The pairs with a branch of turning rays, whatever offsets these reach.
    speeds : tuple of numpy.ndarray
        Smallest and largest turning velocity in each layer with a positive
        gradient, *own* included (m/s), with one row for each layer; the
        smallest one is infinite where no ray turns in the layer.
    """
    undecided = np.zeros(len(X), dtype=bool)
    layer = np.flatnonzero(lines.g > 0.0)
    found = [(
        layer[:0], layer[:0], *np.empty((2, 0)), layer[:0] > 0, layer[:0], *np.empty((2, 0))
    )]
    if not len(layer):
        return found[0], undecided, undecided, (np.empty((0, len(X))), np.empty((0, 1)))

    # The layers between the endpoints, and those below them, which a ray crosses twice
    n = len(lines.v)
    once, twice = lines.legs(z_1, z_2), lines.legs(z_2, np.maximum(z_2, lines.tops[-1]))
    # Largest velocity between the shallower endpoint and the top of each layer
    fastest = np.maximum.accumulate(np.maximum(twice[1], twice[2]), axis=0)
    fastest = np.maximum(
        np.maximum(once[1], once[2]).max(axis=0), np.vstack([np.zeros(len(X)), fastest[:-1]])
    )[layer]
    edge = np.maximum(z_2, lines.tops[layer, None])
    v_edge = lines.at(layer[:, None], edge)
    u_0 = _smallest_turning_velocity(lines, z_1, fastest, v_edge)
    bottom, possible = lines.bottoms[layer, None], layer[:, None] >= lines.layer(z_2)
    speeds = (
        np.where(possible & (bottom - edge > _THIN), np.maximum(fastest, v_edge), np.inf),
        lines.at(layer[:, None], bottom),
    )
    w_end = bottom - (edge + (u_0 - v_edge) / lines.g[layer, None])
    possible &= (layer[:, None] != own) & (w_end > 0.0)
    has_branch = possible.any(axis=0)
    possible &= X >= _VERTICAL
    if n > 1:
        possible &= ~_out_of_reach(lines, layer, z_1, z_2, X, u_0, v_edge)

    # One column for each branch of a pair, and one row for each leg
    branches, pairs = np.nonzero(possible)
    number, slopes = np.repeat([[1.0], [2.0]], n, axis=0), np.tile(lines.g, 2)[:, None]
    size = max(1, batch._BLOCK // (2 * n))
    for start in range(0, len(pairs), size):
        k, pair = branches[start:start + size], pairs[start:start + size]
        above = np.arange(n)[:, None] < layer[k]
        legs = [
            np.concatenate([a.take(pair, axis=1), np.where(above, b.take(pair, axis=1), 0.0)])
            for a, b in zip(once, twice)
        ]
        used = legs[0].any(axis=1)
        used[0] = True      # also if both endpoints are at the edge
        (b, *ray), failed = _search_branches(
            *(x.compress(used, axis=0) for x in (*legs, number, slopes)),
            u_0[k, pair], v_edge[k, pair], w_end[k, pair], lines.g[layer[k]], X[pair],
        )
        undecided[pair[failed]] = True
        found.append((pair[b], layer[k[b]], u_0[k, pair][b], *ray))
    return [np.concatenate(parts) for parts in zip(*found)], undecided, has_branch, speeds


def _smallest_turning_velocity(
    lines: _Lines, z_1: np.ndarray, fastest: np.ndarray, v_edge: np.ndarray,
) -> np.ndarray:
    """Smallest turning velocity of each branch, the :math:`u_0` of ``TurningBranch``.

    *fastest* is the largest velocity between the shallower endpoint, at the
    depth *z_1*, and the edge of the turning layer.  At an interface, it can
    exceed *v_edge* by a rounding error.  The velocity at the endpoint is exact.
    """
    v_1 = lines.at(lines.layer(z_1), z_1)
    return np.where(fastest <= v_edge * (1.0 + _JUNCTION_RTOL), np.maximum(v_1, v_edge), fastest)


def _search_branches(
    h: np.ndarray, va: np.ndarray, vb: np.ndarray, number: np.ndarray, slopes: np.ndarray,
    u_0: np.ndarray, v_edge: np.ndarray, w_end: np.ndarray, g: np.ndarray, X: np.ndarray,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Find the rays of many branches with the search in the docstring of the module.

    Parameters
    ----------
    h, va, vb : numpy.ndarray
        Thickness of the legs of each branch (m) and velocities at their top
        and bottom (m/s), shape ``(N, n)``.
    number, slopes : numpy.ndarray
        Number of times that a ray crosses each leg, and the velocity gradient
        of the leg (1/s), shape ``(N, 1)``.
    u_0, v_edge : numpy.ndarray
        Smallest turning velocity of each branch and velocity at the edge of
        its turning layer (m/s), shape ``(n,)``.
    w_end : numpy.ndarray
        Largest value of :math:`w` (m); infinite in a layer without a bottom.
    g : numpy.ndarray
        Velocity gradient of the turning layer (1/s).
    X : numpy.ndarray
        Epicentral distance of the pair (m).

    Returns
    -------
    rays : tuple of numpy.ndarray
        One entry for each ray, in the order of the branches and along each of
        them: its branch, the product :math:`g w`, whether the offset
        decreases along the branch there, the number of iterations, the
        initial ray parameter (s/m), and the travel time (s).
    undecided : numpy.ndarray of bool
        The branches with a ray that this search does not find.
    """
    lam, da, db = number * h * (va + vb), np.maximum(u_0 - va, 0.0), np.maximum(u_0 - vb, 0.0)

    def roots(b, w):
        """The product g w, the turning velocity, and R at the ends of the legs and at the edge."""
        gw = g[b] * w
        u = u_0[b] + gw
        ra = np.sqrt((da.take(b, axis=1) + gw) * (u + va.take(b, axis=1)))
        rb = np.sqrt((db.take(b, axis=1) + gw) * (u + vb.take(b, axis=1)))
        return gw, u, ra, rb, np.sqrt((u_0[b] - v_edge[b] + gw) * (u + v_edge[b]))

    def evaluate(b, w):
        """The two parts of the offset, the two parts of its slope, and the turning velocity."""
        _, u, ra, rb, re = roots(b, w)
        x_legs = lam.take(b, axis=1) / (ra + rb)
        return np.array([
            _sum(x_legs), 2.0 * re / g[b], g[b] * _sum(x_legs / (ra * rb)), 2.0 / re, u
        ])

    # The variable s = sqrt(w).  X >= 2 sqrt(u**2 - u_0**2)/g, so no ray turns beyond w_far.
    half = 0.5 * g * X
    w_far = half * half / (np.sqrt(u_0 * u_0 + half * half) + u_0) / g * (1.0 + 1e-6)
    s_end = np.sqrt(np.minimum(w_end, w_far))
    b, s_lo, s_hi = np.arange(len(X)), np.zeros(len(X)), s_end
    lo, hi = evaluate(b, s_lo), evaluate(b, s_hi * s_hi)
    undecided = np.abs(lo[0] + lo[1] - X) <= _EDGE_RTOL * X
    undecided |= (w_end <= w_far) & (np.abs(hi[0] + hi[1] - X) <= _EDGE_RTOL * X)

    found = [(b[:0], s_lo[:0], s_lo[:0], s_lo[:0], s_lo[:0], b[:0] > 0)]
    while len(b):
        possible = (hi[0] + lo[1] <= X[b]) & (X[b] <= lo[0] + hi[1]) & ~undecided[b]
        falling = lo[3] < hi[2]
        monotonic = falling | (hi[3] > lo[2])
        x_lo, x_hi = lo[0] + lo[1], hi[0] + hi[1]
        root = possible & monotonic & (
            ((x_lo < X[b]) & (X[b] <= x_hi)) | ((x_hi <= X[b]) & (X[b] < x_lo))
        )
        found.append(tuple(a[root] for a in (b, s_lo, s_hi, x_lo, x_hi, falling)))
        narrow = s_hi - s_lo <= 1e-12 * s_end[b]
        undecided[b[possible & ~monotonic & narrow]] = True
        split = possible & ~monotonic & ~narrow
        b, s_lo, s_hi, lo, hi = b[split], s_lo[split], s_hi[split], lo[:, split], hi[:, split]
        middle = 0.5 * (s_lo + s_hi)
        half_way = evaluate(b, middle * middle)
        b = np.concatenate([b, b])
        s_lo, s_hi = np.concatenate([s_lo, middle]), np.concatenate([middle, s_hi])
        lo, hi = np.hstack([lo, half_way]), np.hstack([half_way, hi])
    b, *ends = (np.concatenate(parts) for parts in zip(*found))
    order = np.lexsort((ends[0], b))
    b, s_lo, s_hi, x_lo, x_hi, falling = (a[order] for a in (b, *ends))

    # A Newton iteration for s that never leaves the interval of its ray
    target = X[b]
    part = (target - x_lo) / (x_hi - x_lo)
    s = s_lo + (s_hi - s_lo) * np.where(np.isfinite(x_lo) & np.isfinite(x_hi), part, 0.5)
    active, s_initial, iterations = np.arange(len(b)), s, np.zeros(len(b), dtype=np.int64)
    s = s.copy()
    for _ in range(200):
        iterations[active] += 1
        s_a = s[active]
        x_legs, x_turn, slope_legs, slope_turn, u = evaluate(b[active], s_a * s_a)
        miss = x_legs + x_turn - target[active]
        done = np.abs(miss) <= 16.0 * _FLOAT_EPS * np.maximum(target[active], 1.0)
        done |= s_hi[active] - s_lo[active] <= 4.0 * _FLOAT_EPS * s_hi[active]
        beyond = (miss > 0.0) != falling[active]
        s_hi[active] = np.where(beyond, s_a, s_hi[active])
        s_lo[active] = np.where(beyond, s_lo[active], s_a)
        s_new = s_a - miss / (2.0 * s_a * u * (slope_turn - slope_legs))
        inside = (s_new > s_lo[active]) & (s_new < s_hi[active])
        s_new = np.where(inside, s_new, 0.5 * (s_lo[active] + s_hi[active]))
        s[active] = np.where(done, s_a, s_new)
        active = active[~done]
        if not len(active):
            break
    undecided[b[active]] = True

    gw, u, ra, rb, re = roots(b, s * s)
    dt = _leg_times(*(a.take(b, axis=1) for a in (h, va, vb)), slopes, ra / u, rb / u)[0]
    turn = 2.0 * np.log1p((u_0[b] - v_edge[b] + gw + re) / v_edge[b]) / g[b]
    return (
        b, gw, falling, iterations, 1.0 / (u_0[b] + g[b] * s_initial * s_initial),
        _sum(number * dt) + turn,
    ), undecided


def _find_folds(
    h: np.ndarray, va: np.ndarray, vb: np.ndarray, number: np.ndarray, u_0: np.ndarray,
    v_edge: np.ndarray, w_end: np.ndarray, g: np.ndarray,
) -> tuple[np.ndarray, ...]:
    r"""Find the folds of many branches, where the offset has a minimum or a maximum.

    With the faster and the slower end *f* and *s* of each leg, the slope of
    the offset is zero where

    .. math::

       F = g \sum_k \frac{m_k h_k (v_a + v_b)}{R_s (R_f + R_s)}\,\frac{R_e}{R_f} = 2.

    The first factor decreases with :math:`w`, and the second one changes in
    one direction only.  Their values at the two ends of an interval of
    :math:`w` therefore give strict limits for F inside it.  If these exclude
    2, the offset increases (F < 2) or decreases on the whole interval.  Any
    other interval is divided into two, until it is narrow or until only a
    rounding error separates its limits.  A fold lies between an interval with
    an increasing and one with a decreasing offset.

    The arguments are those of :func:`_search_branches`.  Returns the branch,
    :math:`\sqrt w` and the offset (m) of each fold, in the order of the
    branches and along each of them; the offsets at the start and at the end
    of each branch, infinite without an end; and whether the offset increases
    at the start.
    """
    lam = number * h * (va + vb) * g
    fast, slow = np.maximum(va, vb), np.minimum(va, vb)
    d_f, d_s, d_e = np.maximum(u_0 - fast, 0.0), np.maximum(u_0 - slow, 0.0), u_0 - v_edge
    # Beyond u**2 - u_0**2 = far, F is smaller than 2.
    total = _sum(lam)
    far = np.maximum((0.5 * total * u_0) ** (2.0 / 3.0), 0.5 * total)
    bounded = w_end < np.inf
    s_end = np.sqrt(np.minimum(w_end, far / (g * (np.sqrt(u_0 * u_0 + far) + u_0))))

    def roots(b, s):
        gw = g[b] * s * s
        u = u_0[b] + gw
        return (
            np.sqrt((d_f.take(b, axis=1) + gw) * (u + fast.take(b, axis=1))),
            np.sqrt((d_s.take(b, axis=1) + gw) * (u + slow.take(b, axis=1))),
            np.sqrt((d_e[b] + gw) * (u + v_edge[b])),
        )

    def offsets(b, s):
        r_f, r_s, r_e = roots(b, s)
        return (_sum(np.where(h.take(b, axis=1) > 0.0, lam.take(b, axis=1) / (r_f + r_s), 0.0))
                + 2.0 * r_e) / g[b]

    def factors(b, s):
        r_f, r_s, r_e = roots(b, s)
        used = h.take(b, axis=1) > 0.0
        same = fast.take(b, axis=1) == v_edge[b]
        return np.array([
            np.where(used, lam.take(b, axis=1) / (r_s * (r_f + r_s)), 0.0),
            np.where(used, np.where(same, 1.0, r_e / r_f), 0.0),
        ])

    every = b = np.arange(len(u_0))
    lo, hi = np.zeros(len(b)), s_end
    at_lo, at_hi = factors(b, lo), factors(b, hi)
    found = []
    while len(b):
        smallest = _sum(at_hi[0] * np.minimum(at_lo[1], at_hi[1]))
        largest = _sum(at_lo[0] * np.maximum(at_lo[1], at_hi[1]))
        rises, falls = largest < 2.0, smallest > 2.0
        found.append(tuple(x[rises | falls] for x in (b, lo, hi, rises)))
        narrow = (hi - lo <= 1e-8 * hi) | (hi <= 1e-9 * s_end[b])
        split = ~(rises | falls | narrow | (largest - smallest <= 1e-13))
        b, lo, hi, at_lo, at_hi = (x[..., split] for x in (b, lo, hi, at_lo, at_hi))
        middle = 0.5 * (lo + hi)
        at_middle = factors(b, middle)
        b = np.concatenate([b, b])
        lo, hi = np.concatenate([lo, middle]), np.concatenate([middle, hi])
        at_lo, at_hi = (
            np.concatenate(both, axis=-1) for both in ((at_lo, at_middle), (at_middle, at_hi))
        )
    b, lo, hi, rises = (np.concatenate(parts) for parts in zip(*found))
    order = np.lexsort((lo, b))
    b, lo, hi, rises = (x[order] for x in (b, lo, hi, rises))
    x_start = offsets(every, np.zeros(len(u_0)))
    x_end = offsets(every, np.sqrt(np.where(bounded, w_end, 0.0)))
    x_end = np.where(bounded, x_end, np.inf)
    rising, first = x_end >= x_start, np.diff(b, prepend=-1) > 0
    rising[b[first]] = rises[first]
    fold = np.flatnonzero(~first[1:] & (rises[1:] != rises[:-1]))
    b, s = b[fold], 0.5 * (hi[fold] + lo[fold + 1])
    return b, s, offsets(b, s), x_start, x_end, rising


def _own_edge_distances(
    lines: _Lines, depths: list[np.ndarray], own: np.ndarray, X: np.ndarray, vmax: np.ndarray,
    largest: np.ndarray,
) -> np.ndarray:
    """Distance (m) of each ray without a turning point to the nearest edge of its family.

    The edge is the *largest* offset of such a ray, unless a branch continues
    the family: the largest velocity on the path *vmax* is that at an endpoint
    inside a layer, and the velocity increases from there to the boundary of
    the layer.  A vertical ray in one layer, *own*, belongs to the arcs there.
    """
    inside = (np.clip(z, lines.tops[own], lines.bottoms[own]) for z in depths)
    arcs = _largest_arcs(lines, own, *(lines.at(own, z) for z in inside))
    distance = np.where(own < 0, largest, arcs) - X
    z_1, z_2 = np.minimum(*depths), np.maximum(*depths)
    single = own < 0        # no branch found yet; that below the endpoints comes first
    for model, y_1, y_2 in ((lines, z_1, z_2), (lines.upside_down(), -z_2, -z_1)):
        layer = model.layer(y_2)
        k = np.flatnonzero(
            single & (model.g[layer] > 0.0) & (y_2 - model.tops[layer] > _THIN)
            & (vmax <= model.at(layer, y_2))
        )
        if len(k):
            distance[k] = _edge_distances(model, y_1[k], y_2[k], X[k], layer[k])
            single[k] = False
    return distance


def _edge_distances(
    lines: _Lines, z_1: np.ndarray, z_2: np.ndarray, X: np.ndarray, layer: np.ndarray,
    gw: np.ndarray | None = None,
) -> np.ndarray:
    """Distance (m) of each ray to the nearest edge of its family, as ``DirectRuns`` gives it.

    The rays turn in *layer* below both endpoints, with the products *gw* of
    :func:`_find_turning_rays`.  Without *gw*, they are the rays without a
    turning point that the branch of this layer continues.
    """
    # The edges depend only on the depths and on the layer.
    branches, of = np.unique(np.array([z_1, z_2, layer]), axis=1, return_inverse=True)
    of, (y_1, y_2), m = of.reshape(-1), branches[:2], branches[2].astype(np.int64)
    edge = np.maximum(y_2, lines.tops[m])
    legs = [np.concatenate(both) for both in zip(lines.legs(y_1, y_2), lines.legs(y_2, edge))]
    v_edge, fastest = lines.at(m, edge), np.maximum(legs[1], legs[2]).max(axis=0)
    u_0 = _smallest_turning_velocity(lines, y_1, fastest, v_edge)
    w_end = lines.bottoms[m] - (edge + (u_0 - v_edge) / lines.g[m])
    number = np.repeat([[1.0], [2.0]], len(lines.v), axis=0)
    b, s, x, x_start, x_end, rising = _find_folds(*legs, number, u_0, v_edge, w_end, lines.g[m])

    # One column for each branch: the offsets of its start, its folds and its end
    place = np.arange(len(b)) - np.searchsorted(b, b) + 1
    count = np.bincount(b, minlength=len(m))
    edges = np.full((count.max() + 2, len(m)), np.inf)
    positions = np.full(edges.shape, np.inf)
    edges[0], positions[0], edges[place, b], positions[place, b] = x_start, 0.0, x, s
    edges[count + 1, np.arange(len(m))] = x_end
    # A branch that starts inside the layer continues the rays without a turning point, unless the
    # ray at its start is horizontal on more than one leg.
    horizontal = np.maximum(legs[1], legs[2]) >= u_0 * (1.0 - 64.0 * _FLOAT_EPS)
    joined = rising & (np.count_nonzero(horizontal, axis=0) <= 1)
    if gw is None:
        return np.where(joined, edges[1], x_start)[of] - X
    joined &= (u_0 == v_edge) & (edge - lines.tops[m] > _THIN)
    before = np.sum(positions[:, of] <= np.sqrt(gw / lines.g[layer]), axis=0) - 1
    left = np.where((before == 0) & joined[of], np.inf, np.abs(X - edges[before, of]))
    return np.minimum(left, np.abs(edges[before + 1, of] - X))


def _out_of_reach(
    lines: _Lines, layer: np.ndarray, z_1: np.ndarray, z_2: np.ndarray, X: np.ndarray,
    u_0: np.ndarray, v_edge: np.ndarray,
) -> np.ndarray:
    """Whether no ray that turns in a *layer* below both endpoints has the offset of a pair.

    The turning velocities of such a branch are between *u_0* and the velocity
    at the bottom of the layer.  A table of the offsets of whole layers at
    these velocities gives the limits of the offset for all pairs, without a
    sum over the layers for each branch.  It has two values of *u_0* for each
    layer: the velocity at its top, and the largest one above it.  With
    another *u_0*, the branch has only the lower limit.  The limits are a
    little too wide, so that a rounding error excludes no ray.  Returns an
    array with one row for each *layer*.
    """
    # Neither the first nor the last layer lies as a whole between an endpoint and a turning layer.
    top = np.append(lines.tops[1], lines.tops[1:])
    bottom = np.append(lines.tops[1:], lines.tops[-1])
    every = np.arange(len(lines.v))
    va, vb = lines.at(every, top), lines.at(every, bottom)
    v_top, v_bottom = va[layer], lines.at(layer, lines.bottoms[layer])
    v_above = np.maximum.accumulate(np.maximum(va, vb))[layer - 1]

    def offsets(speed, h, va, vb):
        """Offsets of parts of layers; on such a branch, only a rounding error makes them faster."""
        ra, rb = (np.sqrt(np.maximum(speed - v, 0.0) * (speed + v)) for v in (va, vb))
        return np.where(h > _THIN, h * (va + vb) / (ra + rb), 0.0)

    def of_legs(speed):
        """Offset of the legs of each branch at one turning velocity for each layer."""
        speed = speed[:, None]
        table = np.where(every < layer[:, None], offsets(speed, bottom - top, va, vb), 0.0)
        table = np.hstack([np.cumsum(table[:, ::-1], axis=1)[:, ::-1], np.zeros((len(layer), 1))])
        return sum(
            table[:, k + 1] + offsets(speed, bottom[k] - z, lines.at(k, z), vb[k])
            for z, k in ((z_1, lines.layer(z_1)), (z_2, lines.layer(z_2)))
        )

    def of_turn(u):
        return 2.0 * np.sqrt((u - v_edge) * (u + v_edge)) / lines.g[layer, None]

    largest = np.where(u_0 == v_edge, of_legs(v_top), np.inf)
    if np.any(v_above > v_top):
        largest = np.where(u_0 == v_above[:, None], of_legs(v_above), largest)
    largest = largest + of_turn(v_bottom[:, None])
    smallest = of_legs(v_bottom) + of_turn(u_0)
    return (layer[:, None] > lines.layer(z_2)) & (
        (X < smallest * (1.0 - 1e-9)) | (X > largest * (1.0 + 1e-9))
    )


def _store_turning_rays(
    pairs: np.ndarray, start: np.ndarray, end: np.ndarray, X: np.ndarray, lines: _Lines,
    below: bool, layer: np.ndarray, u_0: np.ndarray, gw: np.ndarray, falling: np.ndarray,
    iterations: np.ndarray, p_initial: np.ndarray, time: np.ndarray, phase: str, layers: _Layers,
    kw: dict, columns: dict, solved: np.ndarray,
) -> None:
    """Write the turning rays of *pairs*, with the formulas of ``TurningBranch.ray``.

    For rays that turn above both endpoints (not *below*), *lines* is that of
    the model turned upside down.
    """
    key, order = velocity_key(phase), slice(None) if below else slice(None, None, -1)
    sign = 1.0 if below else -1.0
    z = [sign * point[:, 2] for point in (start, end)]
    quality, unusable = layers.quality[key][order], layers.unusable[key][order]
    g, edge = lines.g[layer], np.maximum(np.maximum(*z), lines.tops[layer])
    v_edge, u = lines.at(layer, edge), u_0 + gw
    turning = np.arange(len(lines.v))[:, None] == layer
    parts = [lines.legs(point, edge) for point in z]        # from each endpoint to the edge
    h, va, vb = (np.concatenate(both) for both in zip(*parts))
    crossed = [(part[0] > 0.0) | turning for part in parts]
    solved[pairs[((crossed[0] | crossed[1]) & unusable[:, None]).any(axis=0)]] = False

    def cosine(v):
        return np.sqrt((np.maximum(u_0 - v, 0.0) + gw) * (u + v)) / u

    p, ca, cb, c_edge = 1.0 / u, cosine(va), cosine(vb), cosine(v_edge)
    values = {
        "tt": time, "p": p, "turning": layers.rows[order][layer], "kmah": falling,
        "directions": [1.0, -1.0] if below else [-1.0, 1.0],
    }
    if columns["tstar"] is not None:
        dt = _leg_times(h, va, vb, np.tile(lines.g, 2)[:, None], ca, cb)[0]
        turn = 2.0 * np.log1p((u - v_edge + u * c_edge) / v_edge) / g
        values["tstar"] = _sum(dt / np.tile(quality, 2)[:, None]) + turn / quality[layer]
    if any(columns[name] is not None for name in (
        "spread", "dxdp", "cosines", "curvatures", "sensitivities"
    )):
        xp, turn = h * (va + vb) / (ca * cb * (ca + cb)), -2.0 * u * u / (g * c_edge)
        ends = []
        for first, (one, other) in enumerate((parts, parts[::-1])):
            row = _end_layers(one[0], True) + first * len(one[0])
            at_edge = ~one[0].any(axis=0)
            ends.append([
                np.where(at_edge, *both) for both in zip(
                    _at_edge(lines, layer, u_0 == v_edge, other[0], u, v_edge, c_edge,
                             *(np.split(x, 2)[1 - first] for x in (ca, xp))),
                    _at_endpoint(row, True, h, va, vb, ca, cb, xp, turn, p),
                )
            ])
        values.update(_wavefront(ends, _sum(xp) + turn, p, X))
    down = [np.full(len(pairs), below), np.full(len(pairs), not below)]
    if columns["trans"] is not None or columns["complex"] is not None:
        coefficients = _coefficient_product(
            [part[order] for part in crossed], [phase, phase], down, (), 0, layers.tops,
            layers.material, p, None, None, kw["transcoef_method"],
        )
        values["complex"], values["trans"] = coefficients, np.abs(coefficients)
    _store(columns, pairs, values)
    if columns["diagnostics"] is not None:
        offset = _sum(p * h * (va + vb) / (ca + cb)) + 2.0 * u * c_edge / g
        _store_diagnostics(
            columns["diagnostics"], pairs, "turning", p_initial, p, iterations,
            residual=offset - X,
            edge=_edge_distances(lines, np.minimum(*z), np.maximum(*z), X, layer, gw),
        )
    if columns["rays"] is None and columns["sensitivities"] is None:
        return
    # The legs in the model as it is: from the source to the edge, and from there to the receiver
    depths, legs = [start[:, 2], sign * edge, end[:, 2]], [
        np.concatenate([x[order] for x in np.split(part, 2)])
        for part in ((h, va, vb, ca, cb) if below else (h, vb, va, cb, ca))
    ]
    path = depths, [key, key], down, legs, layers, slice(0, None), p
    if columns["rays"] is not None:
        first, last = _leg_paths(*path)
        half, bend = (u * c_edge / g)[None], (sign * p * g)[None]
        everyone = np.ones((1, len(pairs)), dtype=bool)
        arc = [
            [half, sign * depth[None], everyone, bend] for depth in (edge + (u - v_edge) / g, edge)
        ]
        _store_paths(pairs, start, end, X, [first, *arc, last], columns["rays"])
    if columns["sensitivities"] is not None:
        xp = values["dxdp"]
        # The record of a ray at a fold of its branch is invalid.
        solved[pairs[~(np.abs(xp) > 1e-6 * np.abs(turn))]] = False
        _store_curved_sensitivities(
            columns["sensitivities"], pairs, start, end, *path, xp,
            arc=(layer if below else len(turning) - 1 - layer, u, v_edge, c_edge, sign * g,
                 edge - lines.tops[layer] > 1e-8),
        )


def _at_edge(
    lines: _Lines, layer: np.ndarray, no_faster_leg: np.ndarray, h: np.ndarray, u: np.ndarray,
    v_edge: np.ndarray, c_edge: np.ndarray, ca: np.ndarray, xp: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Velocity, cosine and curvature as in :func:`_at_endpoint`, at the edge of the turning layer.

    The formula is that of ``TurningBranch._edge_curvature``.  *h*, *ca* and
    *xp* are the thicknesses, the cosines at the top and the derivatives of
    the offset of the legs to the other endpoint.  The last one of these legs
    continues the velocity line of the turning layer, or lies in this layer.
    """
    smooth = no_faster_leg & lines.continued()[layer]
    last = _end_layers(h, False)
    joined = h.any(axis=0) & ((last == layer) | smooth)
    c_f = np.where(joined, ca[last, np.arange(len(last))], c_edge)
    rest = _sum(np.where(joined & (np.arange(len(h))[:, None] == last), 0.0, xp))
    g = lines.g[layer]
    curvature = (
        v_edge * (g * g * c_f * rest / (u * u) - g)
        / (g * c_edge * c_f * rest - u * u * (c_f + c_edge))
    )
    return v_edge, c_edge, curvature


# =======================================================================
#  Waves along interfaces, for first arrivals
# =======================================================================

def _glides(lines: _Lines) -> tuple[np.ndarray, np.ndarray]:
    """Waves along each interface for endpoints above it, as ``interface_glide`` gives them.

    Returns the velocity of the wave, NaN where no wave exists, and whether it
    runs below the interface.
    """
    k = np.arange(len(lines.v) - 1)
    near, far = (lines.at(layer, lines.tops[1:]) for layer in (k, k + 1))
    # An S wave can run along the boundary of a fluid, on the other side of it.
    near, far = (np.where(v < np.inf, v, 0.0) for v in (near, far))
    speed = np.maximum(near, far)
    beyond = (far > near) | (np.abs(far - near) <= 1e-12 * speed)
    exists = np.where(beyond, lines.g[1:] <= 0.0, lines.g[:-1] >= 0.0) & (speed > 0.0)
    return np.where(exists, speed, np.nan), beyond


def _to_interfaces(lines: _Lines, z: np.ndarray, speeds: np.ndarray) -> np.ndarray:
    """Offsets (m) and intercept times (s) of the legs from the depths *z* down to each interface.

    The wave along interface ``k`` has the velocity ``speeds[k]``, and no
    layer of a leg is faster (see ``_can_cross``).  Returns an array with the
    shape ``(2, len(speeds), len(z))``.  The offset is infinite where there is
    no such leg, and in a layer with the constant velocity ``speeds[k]``.
    """
    n = len(speeds)
    h, va, vb = (x[:n] for x in lines.legs(z, np.maximum(z, lines.tops[-1])))
    fastest = np.maximum.accumulate(np.maximum(va, vb), axis=0)
    possible = (z <= lines.tops[1:, None] + _THIN) & (
        fastest <= speeds[:, None] * (1.0 + _TIE_RTOL)
    )
    legs = np.full((2, n, len(z)), np.inf)
    interfaces = np.flatnonzero(possible.any(axis=1))
    size = max(1, batch._BLOCK // max(h.size, 1))
    for k in range(0, len(interfaces), size):
        m = interfaces[k:k + size]
        rows = slice(0, m[-1] + 1)
        v_i = speeds[m][:, None]
        # Arrays with one row per layer, one column per interface and one entry per endpoint
        on_leg = np.arange(m[-1] + 1)[:, None, None] <= m[:, None]
        thickness = np.where(on_leg, h[rows, None], 0.0)
        a, b = va[rows, None], vb[rows, None]
        ca, cb = (np.sqrt(np.maximum((v_i - v) * (v_i + v), 0.0)) / v_i for v in (a, b))
        dx = np.where(thickness > 0.0, thickness * (a + b) / (v_i * (ca + cb)), 0.0)
        tau = _leg_times(thickness, a, b, lines.g[rows, None, None], ca, cb)[1]
        for total, terms in zip(legs, (dx, tau)):
            sums = _sum(terms.reshape(len(terms), -1)).reshape(len(m), -1)
            total[m] = np.where(possible[m], sums, np.inf)
    return legs


@np.errstate(divide="ignore", invalid="ignore")
def trace_interface_waves(
    src: np.ndarray, rcv: np.ndarray, key: str, layers: _Layers, columns: dict,
    solved: np.ndarray,
) -> None:
    """Replace the direct wave of the *solved* pairs by a wave along an interface that is earlier.

    The waves are those of :func:`~laytracer.turning.interface_waves`.  Pairs
    with both endpoints on one interface stay for the code that traces one ray.
    """
    lines = _Lines.of(layers, key)
    upward = lines.upside_down()
    n = len(lines.v) - 1
    if n == 0:
        return
    (from_above, beyond), (from_below, beyond_below) = _glides(lines), _glides(upward)
    from_below, beyond_below = from_below[::-1], beyond_below[::-1]
    # Four waves for each interface: both endpoints above it or both below it, and the source or
    # the receiver above it and the other endpoint below it
    speed = np.array([from_above, from_below, from_above, from_above]).T.ravel()
    side = np.array([beyond, ~beyond_below, beyond, beyond]).T.ravel()  # the wave runs below it

    size = max(1, batch._BLOCK // len(lines.v))
    for pairs, a, b, X in _parts(src, rcv, size):
        z = np.concatenate([a[:, 2], b[:, 2]])
        above = _to_interfaces(lines, z, from_above)
        below = _to_interfaces(upward, -z, from_below[::-1])[:, ::-1]
        # A wave between the endpoints has the largest velocity on the way, so the waves above and
        # below its interface have the same velocity as this wave.
        over, under = z < lines.tops[1:, None] - _THIN, z > lines.tops[1:, None] + _THIN
        over_leg, under_leg = np.where(over, above, np.inf), np.where(under, below, np.inf)
        x_s, t_s = np.stack([above, below, over_leg, under_leg], axis=2)[..., :len(a)].reshape(
            2, 4 * n, len(a)
        )
        x_r, t_r = np.stack([above, below, under_leg, over_leg], axis=2)[..., len(a):].reshape(
            2, 4 * n, len(b)
        )
        # From the deepest interface upward, since a deeper one comes first on a tie
        waves = np.flatnonzero(
            np.isfinite(x_s).any(axis=1) & np.isfinite(x_r).any(axis=1)
        )[::-1]
        reached = X + 64.0 * _FLOAT_EPS * np.maximum(X, 1.0)
        best, wave = np.full(X.shape, np.inf), np.zeros(X.shape, dtype=np.int64)
        for k in range(0, len(waves), max(1, batch._BLOCK // X.size)):
            w = waves[k:k + max(1, batch._BLOCK // X.size)]
            time = X / speed[w, None, None] + (t_s[w][:, :, None] + t_r[w][:, None])
            time = np.where(x_s[w][:, :, None] + x_r[w][:, None] <= reached, time, np.inf)
            first = (time <= time.min(axis=0) * (1.0 + _TIE_RTOL)).argmax(axis=0)
            time = np.take_along_axis(time, first[None], axis=0)[0]
            earlier = time * (1.0 + _TIE_RTOL) < best
            best, wave = np.where(earlier, time, best), np.where(earlier, w[first], wave)

        on = ~(over | under)
        interface = np.where(on.any(axis=0), on.argmax(axis=0), -1)
        both_on = (interface[:len(a), None] == interface[len(a):]) & (interface[len(a):] >= 0)
        solved[pairs[both_on]] = False
        # The direct time is NaN where no direct ray exists.
        latest = best * (1.0 + _TIE_RTOL)
        earlier = solved[pairs] & (best < np.inf) & ~(columns["tt"][pairs] <= latest)
        pairs, X, best, wave = (x[earlier] for x in (pairs, X, best, wave))
        for k in range(0, len(pairs), size):
            part = slice(k, k + size)
            _store_interface_waves(
                pairs[part], src, rcv, X[part], best[part], *np.divmod(wave[part], 4),
                speed[wave[part]], side[wave[part]], key, layers, columns, solved,
            )


def _store_interface_waves(
    pairs: np.ndarray, src: np.ndarray, rcv: np.ndarray, X: np.ndarray, time: np.ndarray,
    interface: np.ndarray, kind: np.ndarray, v_i: np.ndarray, runs_below: np.ndarray, key: str,
    layers: _Layers, columns: dict, solved: np.ndarray,
) -> None:
    """Write the waves of *pairs* along their *interface* with the formulas of ``_solve_head_wave``.

    An endpoint on the interface stays for the code that traces one ray,
    unless the outputs do not depend on it.
    """
    p, glide = 1.0 / v_i, interface + runs_below
    values = {
        "tt": time, "p": p, "dxdp": np.inf, "spread": np.nan, "trans": np.nan,
        "complex": complex(np.nan, 0.0), "turning": -1, "kmah": 0,
        # Of the rows at a repeated depth, that next to the layer beyond the interface
        "branch": np.where(kind == 1, layers.rows[interface] + 1, layers.rows[interface + 1]),
    }
    if any(columns[name] is not None for name in (
        "tstar", "cosines", "curvatures", "directions", "rays", "diagnostics", "sensitivities"
    )):
        lines = _Lines.of(layers, key)
        start, end = src[pairs // len(rcv)], rcv[pairs % len(rcv)]
        z, depth = [start[:, 2], end[:, 2]], lines.tops[interface + 1]
        parts = [lines.legs(point, depth) for point in z]
        crossed = parts[0][0] + parts[1][0] > 0.0
        crossed |= np.arange(len(crossed))[:, None] == glide
        keep = ~(crossed & layers.unusable[key][:, None]).any(axis=0)
        keep &= parts[0][0].any(axis=0) & parts[1][0].any(axis=0)
        if not keep.all():
            solved[pairs[~keep]] = False
            if keep.any():
                _store_interface_waves(
                    pairs[keep], src, rcv, X[keep], time[keep], interface[keep], kind[keep],
                    v_i[keep], runs_below[keep], key, layers, columns, solved,
                )
            return
        above = [point < depth for point in z]
        quality, x_legs, t_star, ends = layers.quality[key], 0.0, 0.0, []
        for (h, va, vb), at_top in zip(parts, above):
            ca, cb = (np.sqrt(np.maximum((v_i - v) * (v_i + v), 0.0)) / v_i for v in (va, vb))
            x_legs = x_legs + _sum(np.where(h > 0.0, h * (va + vb) / (v_i * (ca + cb)), 0.0))
            dt = _leg_times(h, va, vb, lines.g[:, None], ca, cb)[0]
            t_star = t_star + _sum(dt / quality[:, None])
            row = _end_layers(h, at_top)
            v_e, g_e = lines.at(row, z[len(ends)]), lines.g[row]
            c_e = np.sqrt(np.maximum((v_i - v_e) * (v_i + v_e), 0.0)) / v_i
            in_plane = np.where(at_top, 1.0, -1.0) * p * p * v_e * g_e / c_e
            ends.append((c_e, np.where(g_e == 0.0, 0.0, in_plane), p * v_e / X))
        length = np.maximum(X - x_legs, 0.0)
        values["tstar"] = t_star + length / (v_i * quality[glide])
        values["cosines"] = np.array([end[0] for end in ends]).T
        values["curvatures"] = np.array([end[1:] for end in ends]).transpose(2, 0, 1)
        values["directions"] = np.where([above[0], ~above[1]], 1.0, -1.0).T
        if columns["diagnostics"] is not None:
            _store_diagnostics(columns["diagnostics"], pairs, "head_wave", p, p)
        _store_curved_waves(
            pairs, start, end, X, v_i, [z[0], depth, z[1]], [key, key], [above[0], ~above[1]],
            layers, slice(0, None), (key, glide, length, values["branch"], runs_below, 0), columns,
        )
    _store(columns, pairs, values)


def _store_curved_waves(
    pairs: np.ndarray, start: np.ndarray, end: np.ndarray, X: np.ndarray, v_i: np.ndarray,
    depths: list, keys: list, down: list, layers: _Layers, rows: slice, glide: tuple,
    columns: dict,
) -> None:
    """Write the ray paths and sensitivities of waves along interfaces.

    *v_i* has the velocities of the waves there.  The other arguments are
    those of :func:`_store_curved_sensitivities`.
    """
    if columns["rays"] is None and columns["sensitivities"] is None:
        return
    h, va, vb = (np.concatenate(parts) for parts in zip(*(
        _Lines.of(layers, key).legs(z_a, z_b, rows)
        for key, z_a, z_b in zip(keys, depths, depths[1:])
    )))
    ca, cb = (np.sqrt(np.maximum((v_i - v) * (v_i + v), 0.0)) / v_i for v in (va, vb))
    path = depths, keys, down, [h, va, vb, ca, cb], layers, rows, 1.0 / v_i
    if columns["rays"] is not None:
        _, _, length, *_, leg = glide
        straight, legs = np.zeros((1, len(pairs))), _leg_paths(*path)
        legs.insert(leg + 1, [length[None], depths[leg + 1][None], straight == 0.0, straight])
        _store_paths(pairs, start, end, X, legs, columns["rays"], near_ends=False)
    if columns["sensitivities"] is not None:
        _store_curved_sensitivities(
            columns["sensitivities"], pairs, start, end, *path, np.full(len(pairs), np.inf),
            glide=glide,
        )
