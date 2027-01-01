r"""
Batch solver: many source-receiver pairs in one calculation.

:func:`~laytracer.solve` traces one ray.  Its arrays hold the layers of this
ray only, so the fixed cost of each NumPy call dominates its run time.  The
functions here run the same iteration and the same output formulas for many
rays at once, with arrays of one row per layer and one column per ray.

They trace direct waves, reflections, transmissions and conversions in layers
of constant velocity, and the head waves of first arrivals.  Rays in layers
with a velocity gradient go to :mod:`laytracer.batch_gradient`, and itineraries
with a head wave to :mod:`laytracer.batch_head_waves`.  A ray that the three
modules do not solve, for example one that needs the bracketed root, stays for
the code that traces one ray.  The result of a ray never depends on the other
rays in the arrays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product, repeat

import numpy as np

from .amplitude import (
    _cosine_from_q,
    _psv_rt_welded,
    _sh_rt_welded,
    normalize_rt_coefficient,
    psv_rt_coefficients,
    sh_rt_coefficients,
)
from .model import ModelArrays, velocity_key
from .sensitivity import RaySensitivity, _empty_sensitivity, _horizontal_path_sensitivity
from .solver import (
    _ARC_ANGLE_STEP,
    _ARC_END_ANGLE,
    _FLOAT_EPS,
    _TIE_RTOL,
    SolveDiagnostics,
    _psv_key_phase,
)

# A leg part of this thickness (m) or less does not count, as for one ray.
_THIN = 1e-9

# A ray with a smaller epicentral distance (m) is vertical, as for one ray.
_VERTICAL = 1e-10

# Numbers in one work array (rows times rays), so that the arrays of a
# calculation stay in the cache of the processor.
_BLOCK = 20_000


def can_trace(source_phase: str, kw: dict) -> bool:
    """Return whether the batch solver can trace a call.

    *kw* has the arguments of the functions that trace one ray.  The batch
    solver leaves a model without valid densities, or with a gradient that
    makes a velocity zero or negative in a layer, to the checks of the code
    that traces one ray.
    """
    interactions = kw["ordered_interactions"] or ()
    phases = {source_phase, *(item.outgoing_phase for item in interactions)}
    phases.update(item.interface_phase for item in interactions if item.interface_phase)
    phases.update(phase for _, phase in kw["refl_list"] + kw["refr_list"])
    ma, valid_density = kw["ma"], True
    head = any(item.kind == "head" for item in interactions)
    if not head and (kw["need_trans_product"] or kw["need_complex_coefficient_product"]):
        valid_density = ma.rho is not None and np.all(np.isfinite(ma.rho) & (ma.rho > 0.0))
        if source_phase != "SH":
            phases.update(("P", "SV"))  # their coefficients depend on both velocities
    curved = [phase for phase in phases if ma.gradient(phase) is not None]
    for phase in curved:
        v, g = ma.vp if phase == "P" else ma.vs, ma.gradient(phase)
        end = v + g * np.diff(ma.depths, append=ma.depths[-1])
        if not np.all((g == 0.0) | ((v > 0.0) & (end > 0.0))):
            return False
    return bool(valid_density)


def trace_tile(
    src: np.ndarray,
    rcv: np.ndarray,
    source_phases: list[str],
    groups: list[tuple[np.ndarray, tuple]],
    kw: dict,
    columns: dict[str, dict],
    first_arrival: bool = False,
) -> dict[str, np.ndarray]:
    """Trace the pairs of one tile, as far as the batch solver can.

    Parameters
    ----------
    src, rcv : numpy.ndarray
        Coordinates of the sources and receivers, shapes ``(n_src, 3)`` and
        ``(n_rcv, 3)``.  Pair ``k`` has source ``k // n_rcv`` and receiver
        ``k % n_rcv``.
    source_phases : list of str
        Canonical phases at the source.
    groups : list of tuple
        Pairs whose paths have the same interactions, and these interactions.
    kw : dict
        Arguments of the functions that trace one ray.
    columns : dict of dict
        Result columns of the tile for each phase, which receive the values
        of the pairs.
    first_arrival : bool
        Replace the direct wave of a pair by its earliest head wave where
        that arrives before it.

    Returns
    -------
    dict of numpy.ndarray of bool
        The pairs that are traced for each phase.  The others have no such
        path, or are special cases of the functions that trace one ray.
    """
    from .batch_gradient import trace_curved_block, trace_interface_waves, trace_turning_rays
    from .batch_head_waves import trace_head_waves

    layers = _thick_layers(kw["ma"], kw["need_tstar"])
    solved = {}
    for source_phase in source_phases:
        out, done = columns[source_phase], np.zeros(len(src) * len(rcv), dtype=bool)
        records = out["diagnostics"]
        if records is not None:
            out = {**out, "diagnostics": np.zeros(len(done), dtype=_DIAGNOSTICS)}
        for pairs, interactions in groups:
            phases = [source_phase, *(item.outgoing_phase for item in interactions)]
            if any(item.kind == "head" for item in interactions):
                trace_head_waves(src, rcv, phases, interactions, layers, out, done)
                continue
            families = {velocity_key(phase) for phase in phases}
            curved = any(layers.g[key].any() for key in families)
            n_rows = len(layers.tops) * len(phases if curved else families)
            size = max(1, _BLOCK // n_rows)
            for k in range(0, len(pairs), size):
                call = pairs[k:k + size], src, rcv, phases, interactions, layers, kw, out, done
                if not curved:
                    _trace_block(*call)
                    continue
                trace_curved_block(*call)
                if not interactions:
                    trace_turning_rays(*call)
        if first_arrival:
            key = velocity_key(source_phase)
            curved = layers.g[key].any()
            (trace_interface_waves if curved else _trace_first_arrivals)(
                src, rcv, key, layers, out, done
            )
        # The code that traces one ray writes no turning layer and KMAH index for a head wave.
        _store(out, np.flatnonzero(~done), {"turning": -1, "kmah": 0})
        if records is not None:
            found = np.flatnonzero(done)
            for pair, values in zip(found.tolist(), out["diagnostics"][found].tolist()):
                if values[1]:       # the method; a head wave that does not exist has no record
                    records[pair] = SolveDiagnostics(*values)
        solved[source_phase] = done
    return solved


# =======================================================================
#  Model and geometry
# =======================================================================

@dataclass(frozen=True)
class _Layers:
    """The layers of a model that have a thickness.

    Attributes
    ----------
    rows : numpy.ndarray of int
        Row of each layer in the model, shape ``(L,)``.
    depths : numpy.ndarray
        ``Depth`` value of its row (m), shape ``(L,)``.
    tops, bottoms : numpy.ndarray
        Depths of its boundaries (m), shape ``(L,)``.  The first layer has no
        top and the last one no bottom, so these are infinite.
    v, quality : dict of numpy.ndarray
        Velocities (m/s) and quality factors under the keys ``"Vp"`` and
        ``"Vs"``, shape ``(L,)``; infinite where they are not positive.  A
        velocity with a gradient is that at the ``Depth`` of its row.
    g : dict of numpy.ndarray
        Velocity gradients (1/s) under the same keys, shape ``(L,)``.
    unusable : dict of numpy.ndarray of bool
        Under the same keys, the layers without a positive velocity, or
        without a quality factor that the outputs need.
    material : numpy.ndarray
        P velocity, S velocity and density, shape ``(3, 2, L)``: at the top
        of each layer and at its bottom.
    """

    rows: np.ndarray
    depths: np.ndarray
    tops: np.ndarray
    bottoms: np.ndarray
    v: dict[str, np.ndarray]
    quality: dict[str, np.ndarray]
    g: dict[str, np.ndarray]
    unusable: dict[str, np.ndarray]
    material: np.ndarray


def _thick_layers(ma: ModelArrays, need_tstar: bool) -> _Layers:
    """Return the layers of *ma* that have a thickness."""
    keep = np.ones(len(ma.depths), dtype=bool)
    keep[1:-1] = np.diff(ma.depths[1:]) > _THIN
    depths = ma.depths[keep]
    tops, bottoms = np.append(-np.inf, depths[1:]), np.append(depths[1:], np.inf)

    def positive(values):
        """The values, infinite where they are missing, or not finite and positive."""
        if values is None:
            return np.full(len(tops), np.inf)
        values = values[keep]
        return np.where(np.isfinite(values) & (values > 0.0), values, np.inf)

    v = {"Vp": positive(ma.vp), "Vs": positive(ma.vs)}
    quality = {"Vp": positive(ma.qp), "Vs": positive(ma.qs)}
    g = {
        key: np.zeros(len(tops)) if gradient is None else gradient[keep]
        for key, gradient in (("Vp", ma.gp), ("Vs", ma.gs))
    }
    unusable = {key: np.isinf(v[key]) | (need_tstar & np.isinf(quality[key])) for key in v}
    vp, vs, rho = ma.vp[keep], ma.vs[keep], positive(ma.rho)
    height = np.append(depths[1:], depths[-1]) - depths
    material = np.array([[vp, vp + g["Vp"] * height], [vs, vs + g["Vs"] * height], [rho, rho]])
    return _Layers(
        np.flatnonzero(keep), depths, tops, bottoms, v, quality, g, unusable, material
    )


def _layers_between(layers: _Layers, depths: list[np.ndarray]) -> slice:
    """Return the layers from the shallowest to the deepest of the *depths*."""
    interfaces, z = layers.tops[1:], np.concatenate(depths)
    first = np.searchsorted(interfaces, z.min(), side="right")
    last = np.searchsorted(interfaces, z.max(), side="left")
    return slice(int(first), int(last) + 1)


def _thickness(tops: np.ndarray, bottoms: np.ndarray, z_a, z_b) -> np.ndarray:
    """Thickness of each layer between two depths of each ray, shape ``(L, n)``."""
    h = (
        np.minimum(np.maximum(z_a, z_b), bottoms[:, None])
        - np.maximum(np.minimum(z_a, z_b), tops[:, None])
    )
    return np.where(h > _THIN, h, 0.0)


def _end_layers(h: np.ndarray, at_top) -> np.ndarray:
    """Uppermost layer of each leg (*at_top*), or its lowermost one."""
    crossed = h > 0.0
    return np.where(at_top, crossed.argmax(axis=0), len(h) - 1 - crossed[::-1].argmax(axis=0))


def _sum(terms: np.ndarray) -> np.ndarray:
    """Sum over the layers, always one row after the other.

    NumPy uses this order for two or more columns.  It adds a single column
    in another order, so the last digit of a sum would depend on the number
    of rays in the array.
    """
    if terms.shape[1] > 1:
        return np.add.reduce(terms, axis=0)
    return np.add.accumulate(terms, axis=0)[-1]


def _paths(
    pairs: np.ndarray, src: np.ndarray, rcv: np.ndarray, phases: list[str], interactions: tuple,
    layers: _Layers,
) -> tuple:
    """Geometry of the paths of *pairs* with the same *interactions*.

    Returns the sources and receivers, their epicentral distances (m), the
    depths of the ends of the legs, the rays that go down in each leg, the
    layers between all these depths, the thickness of each of them in each
    leg, and whether the path exists.
    """
    i, j = np.divmod(pairs, len(rcv))
    start, end = src[i], rcv[j]
    X = np.sqrt((end[:, 0] - start[:, 0]) ** 2 + (end[:, 1] - start[:, 1]) ** 2)
    depths = [start[:, 2], *(np.full(len(pairs), item.depth) for item in interactions), end[:, 2]]
    # The first leg goes down or up, and only a reflection changes the direction.
    down = [depths[1] > depths[0]]
    for item in interactions:
        down.append(~down[-1] if item.kind == "reflect" else down[-1])

    rows = _layers_between(layers, depths)
    tops, bottoms = layers.tops[rows], layers.bottoms[rows]
    legs = [_thickness(tops, bottoms, z_a, z_b) for z_a, z_b in zip(depths, depths[1:])]
    exists = np.ones(len(pairs), dtype=bool)
    for h, phase, z_a, z_b, going_down in zip(legs, phases, depths, depths[1:], down):
        exists &= h.any(axis=0) & ((z_b > z_a) == going_down)
        exists &= ~h[layers.unusable[velocity_key(phase)][rows]].any(axis=0)
    return start, end, X, depths, down, rows, legs, exists


# =======================================================================
#  Rays without a head wave
# =======================================================================

def _solve_offsets(
    h: np.ndarray, v: np.ndarray, X: np.ndarray, tol: float, max_iter: int,
) -> tuple[np.ndarray, ...]:
    r"""Solve :math:`X(q) = X_R` for many rays with the iteration of :func:`~laytracer.solve`.

    Parameters
    ----------
    h : numpy.ndarray
        Thickness that each ray crosses with each velocity (m), shape
        ``(N, n)``; 0 where a ray does not have the velocity.
    v : numpy.ndarray
        Velocities (m/s), shape ``(N,)``.
    X : numpy.ndarray
        Epicentral distances :math:`X_R` (m), shape ``(n,)``; 0 for a vertical
        ray, which has the solution :math:`q = 0`.
    tol, max_iter
        As in :func:`~laytracer.solve`.

    Returns
    -------
    q, vmax : numpy.ndarray
        Dimensionless ray parameter and largest velocity of each ray (m/s).
    lmd, root : numpy.ndarray
        :math:`\lambda_k` and :math:`[1 + (1 - \lambda_k^2)\,q^2]^{-1/2}`,
        shape ``(N, n)``.
    converged : numpy.ndarray of bool
        The rays that meet the tolerance.  A ray keeps the first *q* that
        does, while the others iterate.
    iterations, q_initial, residual : numpy.ndarray
        Number of iterations of each ray, its initial *q* and its final
        :math:`X(q) - X_R` (m).
    """
    v_ray = np.where(h > 0.0, v[:, None], 0.0)
    vmax = v_ray.max(axis=0)
    lmd = v_ray / vmax
    s = 1.0 - lmd * lmd
    lh = lmd * h

    # The initial estimate of initial_q(), with its limit for the fastest layers
    fastest = np.abs(lmd - 1.0) <= 1e-12 + 1e-5
    m0 = _sum(lh)
    m_inf = _sum(np.where(fastest, h, 0.0))
    b_inf = _sum(np.where(fastest, 0.0, lh / np.sqrt(np.where(fastest, 1.0, s))))
    q = np.where(X * (m0 - m_inf) > m0 * b_inf, (X - b_inf) / m_inf, X / m0)
    q = q_initial = np.where(X > 0.0, np.maximum(q, 1e-10), 0.0)

    def terms(q):
        w = 1.0 / (1.0 + s * (q * q))
        root = np.sqrt(w)
        slope = lh * root
        return w, root, slope, q * _sum(slope) - X

    w, root, slope, C = terms(q)
    converged = X == 0.0
    iterations = np.zeros(X.shape, dtype=np.int64)
    for _ in range(max_iter):
        iterations += ~converged
        # The smaller root of the quadratic equation of newton_step(), or its linear step
        slope = slope * w
        B = _sum(slope)
        A = -1.5 * q * _sum(s * slope * w)
        disc = B * B - 4.0 * A * C
        q_new = q - 2.0 * C / (B + np.sqrt(np.where(disc < 0.0, B * B, disc)))
        q = np.where(converged, q, np.where(q_new > 0.0, q_new, 0.5 * q))
        w, root, slope, C = terms(q)
        converged |= np.abs(C) < tol
        if converged.all():
            break
    return q, vmax, lmd, root, converged, iterations, q_initial, C


def _trace_block(
    pairs: np.ndarray,
    src: np.ndarray,
    rcv: np.ndarray,
    phases: list[str],
    interactions: tuple,
    layers: _Layers,
    kw: dict,
    columns: dict,
    solved: np.ndarray,
) -> None:
    """Trace *pairs* whose paths have the same *interactions*, and mark them in *solved*.

    *phases* has the phase of each leg.  The outputs follow from *q* with the
    formulas of :func:`~laytracer.solve`.  For a vertical ray, those with the
    epicentral distance *X* in the denominator have a limit for *p* = 0.
    """
    start, end, X, depths, down, rows, legs, exists = _paths(
        pairs, src, rcv, phases, interactions, layers
    )
    tops, bottoms = layers.tops[rows], layers.bottoms[rows]
    keys = [velocity_key(phase) for phase in phases]
    vertical = X < _VERTICAL

    # Legs with the same velocities share their rows of the offset equation.
    families = list(dict.fromkeys(keys))
    if exists.all():
        h = np.concatenate([
            sum(leg for leg, key in zip(legs, keys) if key == family) for family in families
        ])
        v = np.concatenate([layers.v[family][rows] for family in families])
        q, vmax, lmd, root, exists, iterations, q_initial, residual = _solve_offsets(
            h, v, np.where(vertical, 0.0, X), kw["tol"], kw["max_iter"]
        )
    if not exists.all():
        if not interactions:
            _trace_horizontal(pairs[~exists], src, rcv, phases[0], kw["ma"], columns, solved)
        if exists.any():
            # Once more without the pairs that stay for the code that traces one ray
            _trace_block(
                pairs[exists], src, rcv, phases, interactions, layers, kw, columns, solved
            )
        return

    distance = np.where(vertical, 1.0, X)   # so that no term of a vertical ray is 0/0
    root_q = np.sqrt(1.0 + q * q)
    p = q / (vmax * root_q)
    dt = h * root_q * root / v[:, None]
    values = {"tt": _sum(dt), "p": p}
    if columns["tstar"] is not None:
        quality = np.concatenate([layers.quality[family][rows] for family in families])
        values["tstar"] = _sum(dt / quality[:, None])
    if any(columns[name] is not None for name in (
        "spread", "dxdp", "cosines", "curvatures", "diagnostics", "sensitivities"
    )):
        dXdq = _sum(lmd * h * (root * root * root))
        dXdp = vmax * (root_q * root_q * root_q) * dXdq
        v_ends = np.array([
            layers.v[keys[0]][rows][_end_layers(legs[0], down[0])],
            layers.v[keys[-1]][rows][_end_layers(legs[-1], ~down[-1])],
        ])
        cosines = np.sqrt(1.0 + (1.0 - (v_ends / vmax) ** 2) * (q * q)) / root_q
        values["dxdp"] = dXdp
        values["spread"] = np.where(
            p > 1e-15,
            np.sqrt(X * dXdp * cosines[0] * cosines[1] / np.maximum(p, 1e-15)),
            dXdp,
        )
        values["cosines"] = cosines.T
        values["curvatures"] = np.array([
            v_ends / (cosines**2 * dXdp),
            np.where(vertical, v_ends / dXdp, p * v_ends / distance),
        ]).T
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
        if not interactions:  # a ray within one layer needs no iteration
            iterations[np.count_nonzero(h, axis=0) == 1] = 0
        _store_diagnostics(
            columns["diagnostics"], pairs, "q_newton",
            q_initial / (vmax * np.sqrt(1.0 + q_initial * q_initial)), p, iterations, q_initial,
            q, residual, np.where(vertical, 1.0, q * dXdq / distance),
            1.0 / (root_q * (root_q + q)),
        )
    if columns["sensitivities"] is not None:
        _store_sensitivities(
            columns["sensitivities"], pairs, start, end, depths, legs, keys, down, layers, rows,
            root_q * root, q * lmd * root, p, dXdp,
        )
    if columns["rays"] is not None:
        slopes = dict(zip(families, np.split(q * lmd * root, len(families))))
        _store_paths(pairs, start, end, distance, [
            _leg_points(tops, bottoms, h, h * slopes[key], z_a, z_b, going_down, vertical)
            for h, key, z_a, z_b, going_down in zip(legs, keys, depths, depths[1:], down)
        ], columns["rays"])
    solved[pairs] = True


def _trace_horizontal(
    pairs: np.ndarray, src: np.ndarray, rcv: np.ndarray, phase: str, ma: ModelArrays,
    columns: dict, solved: np.ndarray,
) -> None:
    """Trace the direct waves of the *pairs* with both endpoints at one depth, or at one point."""
    i, j = np.divmod(pairs, len(rcv))
    level = np.abs(src[i, 2] - rcv[j, 2]) <= _THIN
    if not level.any():
        return
    X = np.sqrt((rcv[j, 0] - src[i, 0]) ** 2 + (rcv[j, 1] - src[i, 1]) ** 2)
    layer = np.searchsorted(ma.depths, np.minimum(src[i, 2], rcv[j, 2]), side="right") - 1
    layer = np.maximum(layer, 0)
    v = (ma.vp if phase == "P" else ma.vs)[layer]
    point = level & (X < _VERTICAL)
    level &= ~point & (v > 0.0)
    values = {}
    if columns["tstar"] is not None:
        quality = ma.qp if phase == "P" else ma.qs
        quality = np.zeros(len(pairs)) if quality is None else quality[layer]
        level &= np.isfinite(quality) & (quality > 0.0)
        values["tstar"] = X[level] / (v[level] * quality[level])
    X, v = X[level], v[level]
    _store(columns, pairs[level], {
        **values, "tt": X / v, "p": 1.0 / v, "spread": X * v, "trans": 1.0, "complex": 1.0,
        "dxdp": np.inf, "cosines": 0.0, "curvatures": 1.0 / X[:, None, None], "directions": 0.0,
    })
    # At one point, the ray has no direction, and the outputs that depend on it stay NaN.
    _store(columns, pairs[point], {
        "tt": 0.0, "p": 0.0, "tstar": 0.0, "spread": 0.0, "trans": 1.0, "complex": 1.0,
    })
    if columns["diagnostics"] is not None:
        _store_diagnostics(columns["diagnostics"], pairs[level], "q_newton", 1.0 / v, 1.0 / v)
        _store_diagnostics(
            columns["diagnostics"], pairs[point], "q_newton", 0.0, 0.0, q_initial=0.0, q=0.0,
            conditioning=1.0, margin=1.0,
        )
    pairs, i, j = (x[level | point] for x in (pairs, i, j))
    if columns["rays"] is not None:
        for pair, one, other in zip(pairs, i, j):
            columns["rays"][pair] = np.array([src[one], rcv[other]])
    if columns["sensitivities"] is not None:
        for pair, one, other in zip(pairs, i, j):
            columns["sensitivities"][pair] = _horizontal_path_sensitivity(
                ma, src[one], rcv[other], phase
            )
    solved[pairs] = True


# =======================================================================
#  Head waves of first arrivals
# =======================================================================

def _earliest_head_waves(
    tops: np.ndarray, bottoms: np.ndarray, v: np.ndarray, z_s: np.ndarray, z_r: np.ndarray,
    X: np.ndarray, step: int,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Earliest head wave of each pair along an interface below both endpoints.

    The closed forms of ``_head_wave_times`` in :mod:`laytracer.solver` split
    into one part of the source and one of the receiver:

    .. math::

       T = \frac{X}{v_n} + \tau_n(z_s) + \tau_n(z_r), \qquad
       X_{\mathrm{crit}} = \xi_n(z_s) + \xi_n(z_r).

    Parameters
    ----------
    tops, bottoms, v : numpy.ndarray
        Depths of the boundaries of the layers (m) and velocities (m/s),
        shape ``(L,)``.
    z_s, z_r : numpy.ndarray
        Depths of the sources and receivers (m).
    X : numpy.ndarray
        Epicentral distances (m), shape ``(n_src, n_rcv)``.
    step : int
        Order of the interfaces, 1 from the first or -1 from the last.  Of
        waves with the same time (see ``_TIE_RTOL``), the first is returned.

    Returns
    -------
    time : numpy.ndarray
        Time of the wave (s), infinite where no head wave exists, with the
        shape of *X*.
    layer : numpy.ndarray of int
        Index of the layer that carries it.
    """
    earliest, layer = np.full(X.shape, np.inf), np.zeros(X.shape, dtype=np.int64)
    z, n_src = np.concatenate([z_s, z_r]), len(z_s)
    v_n = v[1:, None]
    h = bottoms[:-1, None] - np.maximum(z, tops[:-1, None])
    h = np.where(h > _THIN, h, 0.0)
    # The endpoint is above the interface, and the wave is faster than all layers of the leg.
    fastest = np.maximum.accumulate(np.where(h > 0.0, v[:-1, None], 0.0), axis=0)
    possible = (z <= tops[1:, None] + _THIN) & (fastest < v_n) & (v_n < np.inf)
    interfaces = np.flatnonzero(
        possible[:, :n_src].any(axis=1) & possible[:, n_src:].any(axis=1)
    )[::step]
    reached = X + 64.0 * _FLOAT_EPS * np.maximum(X, 1.0)

    size = max(1, _BLOCK // max(h.size, X.size, 1))
    for k in range(0, len(interfaces), size):
        m = interfaces[k:k + size]
        n_rows = m.max() + 1
        v_k, v_c = v[:n_rows, None], v[m + 1]
        on_leg = (np.arange(n_rows)[:, None] <= m) & (v_k < v_c)
        root = np.sqrt(np.where(on_leg, (v_c - v_k) * (v_c + v_k), 1.0))
        x, t = (
            _sum((h[:n_rows, None] * factor[:, :, None]).reshape(n_rows, -1)).reshape(len(m), -1)
            for factor in (
                np.where(on_leg, v_k / root, 0.0), np.where(on_leg, root / (v_k * v_c), 0.0)
            )
        )
        exists = (
            possible[m, :n_src, None] & possible[m, None, n_src:]
            & (x[:, :n_src, None] + x[:, None, n_src:] <= reached)
        )
        time = X / v_c[:, None, None] + (t[:, :n_src, None] + t[:, None, n_src:])
        time = np.where(exists, time, np.inf)
        first = (time <= time.min(axis=0) * (1.0 + _TIE_RTOL)).argmax(axis=0)
        time = np.take_along_axis(time, first[None], axis=0)[0]
        earlier = time * (1.0 + _TIE_RTOL) < earliest
        earliest, layer = np.where(earlier, time, earliest), np.where(earlier, m[first] + 1, layer)
    return earliest, layer


def _parts(src: np.ndarray, rcv: np.ndarray, size: int):
    """Yield parts of a tile with up to ``_BLOCK`` pairs, and up to *size* sources and receivers.

    Each part has the pairs, sources, receivers and epicentral distances (m).
    """
    n_src = max(1, min(len(src), size, max(math.isqrt(_BLOCK), _BLOCK // max(1, len(rcv)))))
    n_rcv = min(size, _BLOCK // n_src)
    for i, j in product(range(0, len(src), n_src), range(0, len(rcv), n_rcv)):
        a, b = src[i:i + n_src], rcv[j:j + n_rcv]
        X = np.sqrt((b[:, 0] - a[:, None, 0]) ** 2 + (b[:, 1] - a[:, None, 1]) ** 2)
        yield np.arange(i, i + len(a))[:, None] * len(rcv) + np.arange(j, j + len(b)), a, b, X


def _trace_first_arrivals(
    src: np.ndarray, rcv: np.ndarray, key: str, layers: _Layers, columns: dict,
    solved: np.ndarray,
) -> None:
    """Replace the direct wave of the *solved* pairs by a head wave that arrives before it."""
    v = layers.v[key]
    size = max(1, _BLOCK // len(v))     # up to _BLOCK numbers for the endpoints of a part
    for pairs, a, b, X in _parts(src, rcv, size):
        # Both from the deepest interface upward, since a deeper one comes first on a tie
        time, layer = _earliest_head_waves(
            layers.tops, layers.bottoms, v, a[:, 2], b[:, 2], X, -1
        )
        # Endpoints below the interface: the same in the model turned upside down
        time_above, layer_above = _earliest_head_waves(
            -layers.bottoms[::-1], -layers.tops[::-1], v[::-1], -a[:, 2], -b[:, 2], X, 1
        )
        down = time <= time_above * (1.0 + _TIE_RTOL)
        layer = np.where(down, layer, len(v) - 1 - layer_above)
        time = np.where(down, time, time_above)
        earlier = solved[pairs] & (time * (1.0 + _TIE_RTOL) < columns["tt"][pairs])
        pairs, X, time, layer, down = (x[earlier] for x in (pairs, X, time, layer, down))
        for k in range(0, len(pairs), size):
            part = slice(k, k + size)
            _trace_head_waves(
                pairs[part], src, rcv, X[part], time[part], layer[part], down[part], key, layers,
                columns, solved,
            )


def _trace_head_waves(
    pairs: np.ndarray, src: np.ndarray, rcv: np.ndarray, X: np.ndarray, time: np.ndarray,
    layer: np.ndarray, down: np.ndarray, key: str, layers: _Layers, columns: dict,
    solved: np.ndarray,
) -> None:
    """Write the head waves of *pairs*, with the formulas of ``_solve_head_wave``.

    Each wave runs in its *layer*, below the interface if *down* and above it
    otherwise.  An endpoint on the interface stays for the code that traces
    one ray, unless the outputs do not depend on it.
    """
    v_n = layers.v[key][layer]
    values = {
        "tt": time, "branch": layers.rows[layer] + ~down, "p": 1.0 / v_n, "dxdp": np.inf,
        "spread": np.nan, "trans": np.nan, "complex": complex(np.nan, 0.0),
    }
    if any(columns[name] is not None for name in (
        "tstar", "cosines", "curvatures", "directions", "rays", "sensitivities"
    )):
        start, end = src[pairs // len(rcv)], rcv[pairs % len(rcv)]
        z = np.where(down, layers.tops[layer], layers.bottoms[layer])
        rows = _layers_between(
            layers, [start[:, 2], layers.tops[layer], layers.bottoms[layer], end[:, 2]]
        )
        tops, bottoms = layers.tops[rows], layers.bottoms[rows]
        legs = [_thickness(tops, bottoms, z, point[:, 2]) for point in (start, end)]
        h = legs[0] + legs[1]
        keep = ~(h[layers.unusable[key][rows]].any(axis=0) | layers.unusable[key][layer])
        keep &= legs[0].any(axis=0) & legs[1].any(axis=0)
        if not keep.all():
            solved[pairs[~keep]] = False
            if keep.any():
                _trace_head_waves(
                    pairs[keep], src, rcv, X[keep], time[keep], layer[keep], down[keep], key,
                    layers, columns, solved,
                )
            return
        v = layers.v[key][rows, None]
        crossed = h > 0.0
        root = np.sqrt(np.where(crossed, (v_n - v) * (v_n + v), 1.0))
        slope = np.where(crossed, v / root, 0.0)
        glide = np.maximum(X - _sum(h * slope), 0.0)
        quality = layers.quality[key]
        v_ends = np.array([layers.v[key][rows][_end_layers(leg, down)] for leg in legs])
        values["tstar"] = (
            _sum(np.where(crossed, h * v_n / (v * root * quality[rows, None]), 0.0))
            + glide / (v_n * quality[layer])
        )
        values["cosines"] = (np.sqrt((v_n - v_ends) * (v_n + v_ends)) / v_n).T
        values["curvatures"] = np.array([np.zeros(v_ends.shape), v_ends / (v_n * X)]).T
        values["directions"] = np.where([down, ~down], 1.0, -1.0).T
        if columns["sensitivities"] is not None:
            _store_sensitivities(
                columns["sensitivities"], pairs, start, end, [start[:, 2], z, end[:, 2]], legs,
                [key, key], [down, ~down], layers, rows, v_n / root, slope, 1.0 / v_n,
                np.full(len(pairs), np.inf), (key, layer, glide, layer + ~down),
            )
        if columns["rays"] is not None:
            _store_paths(pairs, start, end, X, [
                _leg_points(tops, bottoms, legs[0], legs[0] * slope, start[:, 2], z, down),
                [glide[None], z[None], np.ones((1, len(pairs)), dtype=bool)],
                _leg_points(tops, bottoms, legs[1], legs[1] * slope, z, end[:, 2], ~down),
            ], columns["rays"])
    if columns["diagnostics"] is not None:
        _store_diagnostics(columns["diagnostics"], pairs, "head_wave", 1.0 / v_n, 1.0 / v_n)
    _store(columns, pairs, values)


# =======================================================================
#  Coefficients
# =======================================================================

def _coefficient_product(
    legs: list[np.ndarray], phases: list[str], down: list[np.ndarray], interactions: tuple,
    first_layer: int, tops: np.ndarray, material: np.ndarray,
    p: np.ndarray, q: np.ndarray | None, vmax: np.ndarray | None, method: str,
) -> np.ndarray:
    """Complex product of the interface coefficients along each ray.

    *legs* has the thicknesses of each leg in the layers from *first_layer*
    on, and *down* the rays that go down in it.  A turning ray has no *q* and
    *vmax*.  The products are not in place: NumPy rounds a complex product in
    place in another way if the array has only one number.
    """
    total = np.ones(len(p), dtype=complex)
    for leg, (h, phase, going_down) in enumerate(zip(legs, phases, down)):
        crossed = h > 0.0
        # One entry for each interface that a ray crosses, ray by ray
        ray, upper = np.nonzero((crossed[:-1] & crossed[1:]).T)
        if len(ray):
            upper = upper + first_layer
            incident = np.where(going_down[ray], upper, upper + 1)
            values = _coefficients(
                "T", phase, phase, incident, 2 * upper + 1 - incident, material,
                *(None if x is None else x[ray] for x in (p, q, vmax)), method,
            )
            starts = np.flatnonzero(np.diff(ray, prepend=-1))
            total[ray[starts]] = total[ray[starts]] * np.multiply.reduceat(values, starts)
        if leg < len(interactions):
            item = interactions[leg]
            below = int(np.argmin(np.abs(tops - item.depth)))
            incident = np.where(going_down, below - 1, below)
            total = total * _coefficients(
                "R" if item.kind == "reflect" else "T", phase, item.outgoing_phase,
                incident, 2 * below - 1 - incident, material, p, q, vmax, method,
            )
    return total


def _coefficients(
    kind: str, incoming: str, outgoing: str, a: np.ndarray, b: np.ndarray, material: np.ndarray,
    p: np.ndarray, q: np.ndarray | None, vmax: np.ndarray | None, method: str,
) -> np.ndarray:
    """Reflection (*kind* ``"R"``) or transmission (``"T"``) coefficient of each entry.

    The wave of an entry goes from layer *a* to its neighbour *b*.  All
    boundaries of two solids are in one calculation, and each boundary of a
    fluid has its own.
    """
    if incoming == "SH":
        key = f"{kind}shsh"
    else:
        key = f"{kind}{_psv_key_phase(incoming)}{_psv_key_phase(outgoing)}"
    values = np.empty(len(p), dtype=complex)
    if q is None:
        p = p.astype(complex)   # so that all roots are complex, also if no wave is evanescent
    # A wave that goes down leaves its layer at the bottom and enters the next one at the top.
    side = (a < b).astype(np.int64)
    medium, beyond = material[:, side, a], material[:, 1 - side, b]
    solids = (medium[1] > 0.0) & (beyond[1] > 0.0)
    if solids.any():
        (vp1, vs1, rho1), (vp2, vs2, rho2) = medium[:, solids], beyond[:, solids]

        def eta(v):
            if q is None:
                return np.sqrt(1.0 / (v * v) - p[solids] * p[solids])
            return _cosine_from_q(v, q[solids], vmax[solids]) / v

        if incoming == "SH":
            values[solids] = _sh_rt_welded(eta(vs1), eta(vs2), vs1, rho1, vs2, rho2)[key]
        else:
            values[solids] = _psv_rt_welded(p[solids], eta, vp1, vs1, rho1, vp2, vs2, rho2)[key]
    for one, other in {*zip(a[~solids].tolist(), b[~solids].tolist())}:
        entry = np.flatnonzero((a == one) & (b == other))
        coefficients = sh_rt_coefficients if incoming == "SH" else psv_rt_coefficients
        first = 1 if incoming == "SH" else 0
        values[entry] = coefficients(
            p[entry], *medium[first:, entry[0]], *beyond[first:, entry[0]],
            **({} if q is None else {"q": q[entry], "vmax": vmax[entry]}),
        )[key]
    if method == "normalized":
        after = medium if kind == "R" else beyond
        values = normalize_rt_coefficient(
            values, p, medium[0 if incoming == "P" else 1], medium[2],
            after[0 if outgoing == "P" else 1], after[2], q=q, vmax=vmax,
        )
    return values


# =======================================================================
#  Diagnostics and sensitivities
# =======================================================================

# The fields of SolveDiagnostics, for an array with the values of many rays
_DIAGNOSTICS = np.dtype([
    ("converged", bool), ("method", object), ("iterations", np.int64), ("initial_q", float),
    ("final_q", float), ("initial_ray_parameter", float), ("ray_parameter", float),
    ("signed_offset_residual", float), ("absolute_offset_residual", float),
    ("conditioning", float), ("criticality_margin", float), ("fallback_iterations", np.int64),
    ("failure_reason", object), ("n_rays", np.int64), ("branch_edge_distance", float),
    ("channel", bool),
])


def _store_diagnostics(
    column: np.ndarray, pairs: np.ndarray, method: str, p_initial: np.ndarray, p: np.ndarray,
    iterations=0, q_initial=np.inf, q=np.inf, residual=0.0, conditioning=0.0, margin=0.0,
    edge=np.inf,
) -> None:
    """Write the diagnostics of *pairs*; the defaults are those of a ray without iterations."""
    values = (
        True, method, iterations, q_initial, q, p_initial, p, residual, np.abs(residual),
        conditioning, margin, 0, None, 1, edge,
    )
    for name, value in zip(column.dtype.names, values):
        column[name][pairs] = value


def _store_sensitivities(
    column: list, pairs: np.ndarray, start: np.ndarray, end: np.ndarray, depths: list,
    legs: list, keys: list, down: list, layers: _Layers, rows: slice, secant: np.ndarray,
    tangent: np.ndarray, p: np.ndarray, dXdp: np.ndarray, glide: tuple | None = None,
) -> None:
    """Write one record per pair, with the formulas of ``compute_ray_sensitivity``.

    *depths*, *legs*, *keys* and *down* are those of the legs in
    :func:`_trace_block`.  *secant* and *tangent* belong to the angle between
    the ray and the vertical, with one row for each layer of *rows* and each
    of the different *keys*.  A head wave gives in *glide* the key of its
    velocity along the interface, the layer that carries it, the length of its
    path there, and the layer below the interface.  Its *p* depends only on
    the velocity of this layer, so its *dXdp* is infinite.

    The arrays of the records are views of arrays with the values of all pairs.
    """
    n = len(pairs)
    everyone = np.arange(n)
    families = list(dict.fromkeys([*keys, *(glide or ())[:1]]))
    v = np.array([layers.v[key][rows] for key in families])[:, :, None]
    secant, tangent = (x.reshape(len(families), -1, n) for x in (secant, tangent))
    # Derivatives with respect to the thickness of a layer, and to its velocity for each
    # metre of thickness
    dtime_dh, dp_dh = 1.0 / (v * secant), -tangent / dXdp
    dtime_dv, dp_dv = -secant / (v * v), -p * (secant * secant * secant) / dXdp

    # Thickness of the legs in each layer, their moment about the depth of the layer, and
    # the numbers of legs that an interface at its top and at its bottom changes
    h, moment, at_top, at_bottom = np.zeros((4, *secant.shape))
    for leg, key, z_a, z_b in zip(legs, keys, depths, depths[1:]):
        k = families.index(key)
        upper = np.maximum(np.minimum(z_a, z_b), layers.tops[rows, None])
        lower = np.minimum(np.maximum(z_a, z_b), layers.bottoms[rows, None])
        h[k] += leg
        moment[k] += leg * (0.5 * (upper + lower) - layers.depths[rows, None])
        at_top[k] += leg > 0.0
        at_bottom[k] += leg > 0.0
    # The ends of the path move with the source and the receiver, not with an interface.
    source = families.index(keys[0]), _end_layers(legs[0], down[0]), everyone
    receiver = families.index(keys[-1]), _end_layers(legs[-1], ~down[-1]), everyone
    at_top[source] -= down[0]
    at_bottom[source] -= ~down[0]
    at_top[receiver] -= ~down[-1]
    at_bottom[receiver] -= down[-1]

    crossed = h > 0.0
    velocities = np.array([h * dtime_dv, h * dp_dv, moment * dtime_dv, moment * dp_dv])
    # A deeper interface makes the legs above it longer and those below it shorter.
    layer_rows = layers.rows[rows]
    interface_rows = np.arange(layer_rows[0], layer_rows[-1] + 2)
    moved = np.zeros((len(interface_rows), n), dtype=bool)
    interfaces = np.zeros((2, *moved.shape))
    tops = layer_rows - layer_rows[0]
    for row, number, sign in ((tops, at_top, -1.0), (tops + 1, at_bottom, 1.0)):
        moved[row] |= number.any(axis=0)
        interfaces[:, row] += sign * np.sum([number * dtime_dh, number * dp_dh], axis=1)

    if glide is not None:
        key, layer, length, below = glide
        k = families.index(key)
        lever = layers.tops[below] - layers.depths[layer]
        crossed[k, layer - rows.start, everyone] = True
        velocities[:, k, layer - rows.start, everyone] = -p * p * np.array(
            [length, np.ones(n), lever * length, lever]
        )
        # A repeated depth gives the interface several rows: the last one for a wave with an
        # endpoint above it, else the first one.
        first = layers.rows[below - 1] + 1 - layer_rows[0]
        last = layers.rows[below] - layer_rows[0]
        total = interfaces[:, first, everyone] + np.where(
            first == last, 0.0, interfaces[:, last, everyone]
        )
        moved[first, everyone] = moved[last, everyone] = False
        row = np.where(down[0] | ~down[-1], last, first)
        moved[row, everyone] = True
        interfaces[:, row, everyone] = total

    # A deeper endpoint makes its leg shorter if the ray is below it.
    signs = np.where([down[0], ~down[-1]], -1.0, 1.0)
    _store_records(
        column, pairs, start, end, families, layer_rows, crossed, velocities, moved, interfaces,
        signs * np.array([dtime_dh[source], dtime_dh[receiver]]),
        signs * np.array([dp_dh[source], dp_dh[receiver]]), p, dXdp,
    )


def _store_records(
    column: list, pairs: np.ndarray, start: np.ndarray, end: np.ndarray, families: list,
    layer_rows: np.ndarray, crossed: np.ndarray, velocities: np.ndarray, moved: np.ndarray,
    interfaces: np.ndarray, dtime_dz: np.ndarray, dp_dz: np.ndarray, p: np.ndarray,
    dXdp: np.ndarray,
) -> None:
    """Write one sensitivity record per pair.

    The layers *crossed* of each velocity of *families* have four derivatives
    in *velocities*: those of the time and of the ray parameter with respect
    to the velocity, and the same with respect to its gradient.  The
    interfaces *moved* have two in *interfaces*.  *dtime_dz* and *dp_dz* are
    the derivatives with respect to the depths of the source and the receiver.
    """
    interface_rows = np.arange(layer_rows[0], layer_rows[0] + len(moved))
    (time_s, time_r), (p_s, p_r) = dtime_dz, dp_dz
    X = np.sqrt((end[:, 0] - start[:, 0]) ** 2 + (end[:, 1] - start[:, 1]) ** 2)
    ux, uy = (end[:, :2] - start[:, :2]).T / np.where(X > 1e-12, X, np.inf)
    endpoints = np.array([
        [-p * ux, -p * uy, time_s], [p * ux, p * uy, time_r],
        [-ux / dXdp, -uy / dXdp, p_s], [ux / dXdp, uy / dXdp, p_r],
    ])

    parts = {
        key: _by_ray(crossed[k], layer_rows, velocities[:, k]) for k, key in enumerate(families)
    }
    nothing = repeat((np.empty(0, dtype=np.int64), *np.empty((4, 0))))
    for pair, vp, vs, interface, gradients, *scalars in zip(
        pairs.tolist(), parts.get("Vp", nothing), parts.get("Vs", nothing),
        _by_ray(moved, interface_rows, interfaces), np.moveaxis(endpoints, -1, 0).copy(),
        p.tolist(), dXdp.tolist(),
    ):
        column[pair] = RaySensitivity(  # in the order of its fields
            *vp[:3], *vs[:3], *interface, *gradients, *scalars, True, None, *vp[3:], *vs[3:]
        )


def _by_ray(chosen: np.ndarray, rows: np.ndarray, values: np.ndarray):
    """Yield for each ray the *rows* that are *chosen* for it, and its *values* there."""
    ray, entry = np.nonzero(chosen.T)
    rows, values = rows[entry], values[:, entry, ray]
    stops = np.cumsum(np.count_nonzero(chosen, axis=0)).tolist()
    for a, b in zip([0, *stops], stops):
        yield rows[a:b], *values[:, a:b]


# =======================================================================
#  Result columns
# =======================================================================

def _store(columns: dict, pairs: np.ndarray, values: dict) -> None:
    """Write the requested *values* of the *pairs* into their columns."""
    for name, value in values.items():
        if columns[name] is not None:
            columns[name][pairs] = value


def _store_no_ray(columns: dict, pairs: np.ndarray, reasons) -> None:
    """Write an empty path and the reason for each of the *pairs* that no ray connects."""
    if all(columns[name] is None for name in ("rays", "sensitivities", "diagnostics")):
        return
    reasons = [reason for _, reason in zip(pairs, reasons)]
    if columns["diagnostics"] is not None:
        nan, column = np.nan, columns["diagnostics"]
        _store_diagnostics(column, pairs, "none", nan, nan, 0, nan, nan, nan, nan, nan, nan)
        column["converged"][pairs], column["n_rays"][pairs] = False, 0
        column["failure_reason"][pairs] = reasons
    for pair, reason in zip(pairs.tolist(), reasons):
        if columns["rays"] is not None:
            columns["rays"][pair] = np.empty((0, 3))
        if columns["sensitivities"] is not None:
            columns["sensitivities"][pair] = _empty_sensitivity(False, reason)


def _leg_points(
    tops: np.ndarray, bottoms: np.ndarray, h: np.ndarray, dx: np.ndarray, z_a, z_b, down,
    vertical=False, bend: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Points where each ray leaves the layers of a leg from *z_a* to *z_b*.

    Returns one row per layer, in the order of the ray: the offset *dx* in
    the layer, the depth of the point, and whether the path has the point.  A
    *vertical* ray has only the last point of the leg.  For layers with a
    gradient, *bend* adds the change of the ray angle for each metre of the
    path, which is 0 on a straight part.
    """
    on_path = h > 0.0
    if np.any(vertical):
        on_path &= ~vertical | (np.arange(len(h))[:, None] == _end_layers(h, ~down))
    z = np.where(
        down,
        np.minimum(bottoms[:, None], np.maximum(z_a, z_b)),
        np.maximum(tops[:, None], np.minimum(z_a, z_b)),
    )
    return [
        np.where(down, rows, rows[::-1]) for rows in (dx, z, on_path, bend) if rows is not None
    ]


def _store_paths(
    pairs: np.ndarray, start: np.ndarray, end: np.ndarray, X: np.ndarray,
    parts: list[list[np.ndarray]], column: list, near_ends: bool = True,
) -> None:
    """Write the ray paths from *start* to *end*, each with the shape ``(M, 3)``.

    *parts* has the rows of :func:`_leg_points` for each part of the paths.
    With *near_ends*, an arc at the source or the receiver gets a point near it.
    """
    first = np.zeros((1, len(pairs)))
    dx, z, crossed, *bend = (np.concatenate(rows) for rows in zip(
        [first, start[:, 2][None], first == 0.0, first][:len(parts[0])], *parts
    ))
    on_ray = crossed.T
    x, z = np.cumsum(dx, axis=0).T[on_ray], z.T[on_ray]
    counts = on_ray.sum(axis=1)
    if bend:
        x, z, counts = _add_arc_points(x, z, counts, bend[0].T[on_ray], near_ends)
    direction = (end[:, :2] - start[:, :2]) / X[:, None]
    points = np.column_stack([
        start[:, :2].repeat(counts, axis=0) + x[:, None] * direction.repeat(counts, axis=0), z,
    ])
    stops = np.cumsum(counts).tolist()
    for pair, a, b in zip(pairs.tolist(), [0, *stops], stops):
        column[pair] = points[a:b].copy()


def _add_arc_points(
    x: np.ndarray, z: np.ndarray, counts: np.ndarray, bend: np.ndarray, near_ends: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Put the points of ``_arc_points`` between the ends of each arc of many paths.

    *x* and *z* have the points of all paths, one path after the other, and
    *counts* their numbers.  The part of a path that ends at a point is an arc
    if its *bend* :math:`\mathrm{d}\psi/\mathrm{d}s = p\,g` is not 0.  The chord
    of an arc has the mean :math:`\bar\psi` of the angles at its ends, and the
    length :math:`2 \sin(\Delta\psi/2)/(p\,g)`.
    """
    arc = np.flatnonzero(bend)
    dx, dz, bend = x[arc] - x[arc - 1], z[arc] - z[arc - 1], bend[arc]
    half = np.arcsin(0.5 * bend * np.sqrt(dx * dx + dz * dz))
    psi, span = np.arctan2(dx, dz) - half, 2.0 * half   # at the start of the arc, and its change
    steps = np.maximum(np.ceil(np.abs(span) / _ARC_ANGLE_STEP), 1.0).astype(np.int64)
    stops = np.cumsum(counts)
    near = np.zeros((2, len(x)), dtype=bool)
    if near_ends:
        near[0, stops - counts + 1] = near[1, stops - 1] = True
    near = near[:, arc] & (np.abs(span) > 4.0 * _ARC_END_ANGLE)

    # Points inside each arc, and their numbers on it: 0 and the last one are near its ends
    inside = steps - 1 + near[0] + near[1]
    of = np.repeat(np.arange(len(arc)), inside)
    place = np.arange(len(of)) - (np.cumsum(inside) - inside)[of]
    number, span, steps = place + 1 - near[0][of], span[of], steps[of]
    turned = span * number / steps
    end = np.copysign(_ARC_END_ANGLE, span)
    turned = np.where(number == 0, end, np.where(number == steps, span - end, turned))
    chord = 2.0 * np.sin(0.5 * turned) / bend[of]
    mean = psi[of] + 0.5 * turned

    points = np.ones(len(x), dtype=np.int64)
    points[arc] += inside
    last = np.cumsum(points) - 1
    place += (last[arc] - inside)[of]
    path = np.empty((2, last[-1] + 1))
    path[:, last] = x, z
    path[:, place] = x[arc - 1][of] + chord * np.sin(mean), z[arc - 1][of] + chord * np.cos(mean)
    return *path, np.add.reduceat(points, stops - counts)
