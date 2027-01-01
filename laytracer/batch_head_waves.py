r"""
Batch solver for itineraries with a head wave.

A head wave has the ray parameter :math:`p = 1/v_n` of the wave along the
interface, so there is no offset equation to solve.  Its outputs are closed
forms with one term for the source and one for the receiver:

.. math::

   T = \frac{X}{v_n} + \tau_s + \tau_r, \qquad
   X_{\mathrm{crit}} = X_s + X_r, \qquad
   t^* = t^*_s + t^*_r + \frac{X - X_{\mathrm{crit}}}{v_n Q_n}.

The functions here calculate the terms once for each different depth of the
endpoints and add them for each pair.  The formulas are those of
``_solve_head_wave`` in :mod:`laytracer.solver`.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import batch
from .batch import (
    _end_layers,
    _Layers,
    _layers_between,
    _leg_points,
    _store,
    _store_diagnostics,
    _store_paths,
    _store_sensitivities,
    _sum,
    _thickness,
)
from .batch_gradient import _glides, _leg_times, _Lines, _store_curved_waves
from .model import velocity_key
from .sensitivity import _empty_sensitivity
from .solver import _FLOAT_EPS


class _Legs(NamedTuple):
    """Legs from the endpoints to the interface; the last axis has one entry per endpoint.

    Attributes
    ----------
    usable : numpy.ndarray of bool
        The legs lead to the interface.  Other endpoints stay for the code
        that traces one ray.
    above : numpy.ndarray of bool
        The endpoint lies above the interface.
    offset, time, tstar : numpy.ndarray
        Offset (m), intercept time (s) and t* (s) of the legs.  The offset is
        infinite if a leg is not slower than the wave along the interface.
    velocity, cosine, in_plane : numpy.ndarray
        Velocity (m/s), cosine and curvature in the ray plane (1/m) at the
        endpoint.
    """

    usable: np.ndarray
    above: np.ndarray
    offset: np.ndarray
    time: np.ndarray
    tstar: np.ndarray
    velocity: np.ndarray
    cosine: np.ndarray
    in_plane: np.ndarray


def _legs_to_interface(
    z: np.ndarray, keys: list[str], stops: list[float], v_n: float, layers: _Layers,
) -> _Legs:
    """Return the legs from the endpoints at the depths *z* to the interface of the head wave.

    *keys* and *stops* have the velocity of each leg and the depth where it
    ends, from the endpoint to the interface.  The wave along the interface
    has the velocity *v_n*.
    """
    size = max(1, batch._BLOCK // (len(keys) * len(layers.tops)))
    if len(z) > size:
        parts = [
            _legs_to_interface(z[k:k + size], keys, stops, v_n, layers)
            for k in range(0, len(z), size)
        ]
        return _Legs(*(np.concatenate(values) for values in zip(*parts)))

    ray, above, usable = np.arange(len(z)), z < stops[-1], np.ones(len(z), dtype=bool)
    legs, z_a = [], z
    for key, stop in zip(keys, stops):
        z_b = np.full(len(z), stop)
        legs.append(_Lines.of(layers, key).legs(z_a, z_b))
        crossed = legs[-1][0] > 0.0
        usable &= crossed.any(axis=0) & ((z_b > z_a) == above)
        usable &= ~crossed[layers.unusable[key]].any(axis=0)
        z_a = z_b
    h, va, vb = (np.concatenate(parts) for parts in zip(*legs))
    g, quality = (
        np.concatenate([values[key] for key in keys])[:, None]
        for values in (layers.g, layers.quality)
    )

    # Only the end of the last leg, at the interface, can reach the velocity of the wave along it.
    slower = (np.maximum(va, vb) < v_n) | (h == 0.0)
    last = len(h) - len(layers.tops) + _end_layers(legs[-1][0], ~above)
    at_top, at_bottom = va[last, ray], vb[last, ray]
    slower[last, ray] = np.where(
        above, (at_top < v_n) & (at_bottom <= v_n), (at_top <= v_n) & (at_bottom < v_n)
    )
    # A gradient can make the velocity at an endpoint zero or negative.
    slower &= (np.minimum(va, vb) > 0.0) | (h == 0.0)

    ca, cb = (np.sqrt(np.maximum((v_n - v) * (v_n + v), 0.0)) / v_n for v in (va, vb))
    dx = np.where(h > 0.0, h * (va + vb) / (v_n * (ca + cb)), 0.0)
    dt, tau = _leg_times(h, va, vb, g, ca, cb)
    first = _end_layers(legs[0][0], above)
    v_e, c_e = (np.where(above, a[first, ray], b[first, ray]) for a, b in ((va, vb), (ca, cb)))
    g_e = np.where(above, 1.0, -1.0) * g[first, 0]
    return _Legs(
        usable, above, np.where(slower.all(axis=0), _sum(dx), np.inf), _sum(tau),
        _sum(dt / quality), v_e, c_e, np.where(g_e == 0.0, 0.0, v_e * g_e / (v_n * v_n * c_e)),
    )


@np.errstate(divide="ignore", invalid="ignore")
def trace_head_waves(
    src: np.ndarray, rcv: np.ndarray, phases: list[str], interactions: tuple, layers: _Layers,
    columns: dict, solved: np.ndarray,
) -> None:
    """Trace all pairs of a tile along an itinerary with a head wave.

    *phases* has the phase of each leg.  The outputs of a pair without such a
    wave keep their NaN.  Pairs with an endpoint on the interface, and pairs
    that the itinerary cannot connect, stay for the code that traces one ray.
    """
    head = next(k for k, item in enumerate(interactions) if item.kind == "head")
    phase = interactions[head].interface_phase or phases[head]
    converted = len(interactions) > 1 or len({phase, *phases}) > 1
    keys, key = [velocity_key(name) for name in phases], velocity_key(phase)
    stops = [item.depth for item in interactions]
    below = int(np.argmin(np.abs(layers.tops - stops[head])))

    # The wave has one velocity, but without a velocity jump, it runs in the layer beyond the
    # interface.  The first layer is for an endpoint above it, the second one for two endpoints
    # below it.  The same holds for the rows that a repeated depth gives to the interface.
    lines = _Lines.of(layers, key)
    (speed, beyond), (speed_up, beyond_up) = _glides(lines), _glides(lines.upside_down())
    v_n = float(np.fmax(speed[below - 1], speed_up[-below]))
    carriers = below - 1 + beyond[below - 1], below - beyond_up[-below]
    rows = layers.rows[below], layers.rows[below - 1] + 1

    # Endpoints at the same depth have the same legs.
    (z_s, at_s), (z_r, at_r) = (np.unique(x[:, 2], return_inverse=True) for x in (src, rcv))
    source = _legs_to_interface(z_s, keys[:head + 1], stops[:head + 1], v_n, layers)
    receiver = _legs_to_interface(z_r, keys[:head:-1], stops[head:][::-1], v_n, layers)
    for k in range(0, len(solved), batch._BLOCK):
        pairs = np.arange(k, min(k + batch._BLOCK, len(solved)))
        start, end = src[pairs // len(rcv)], rcv[pairs % len(rcv)]
        i, j = at_s[pairs // len(rcv)], at_r[pairs % len(rcv)]
        above = source.above[i] | receiver.above[j]
        layer = np.where(above, *carriers)
        usable = source.usable[i] & receiver.usable[j] & ~layers.unusable[key][layer]
        X = np.sqrt((end[:, 0] - start[:, 0]) ** 2 + (end[:, 1] - start[:, 1]) ** 2)
        critical = source.offset[i] + receiver.offset[j]
        exists = critical <= X + 64.0 * _FLOAT_EPS * np.maximum(X, 1.0)
        solved[pairs[usable]] = True
        _store(columns, pairs[usable], {
            "branch": np.where(above & (exists | converted), *rows)[usable]
        })
        if columns["rays"] is not None or columns["sensitivities"] is not None:
            for pair in pairs[usable & ~exists].tolist():
                if columns["rays"] is not None:
                    columns["rays"][pair] = np.empty((0, 3))
                if columns["sensitivities"] is not None:
                    columns["sensitivities"][pair] = _empty_sensitivity(
                        False, "No head wave exists for these endpoints."
                    )

        found = usable & exists
        pairs, start, end, i, j, layer, X, critical = (
            x[found] for x in (pairs, start, end, i, j, layer, X, critical)
        )
        glide = np.maximum(X - critical, 0.0)
        values = {
            "tt": X / v_n + (source.time[i] + receiver.time[j]), "p": 1.0 / v_n, "dxdp": np.inf,
        }
        if columns["tstar"] is not None:
            values["tstar"] = source.tstar[i] + receiver.tstar[j] + glide / (
                v_n * layers.quality[key][layer]
            )
        if columns["cosines"] is not None:
            values["cosines"] = np.array([source.cosine[i], receiver.cosine[j]]).T
        if columns["curvatures"] is not None:
            values["curvatures"] = np.array([
                [source.in_plane[i], receiver.in_plane[j]],
                [source.velocity[i] / (v_n * X), receiver.velocity[j] / (v_n * X)],
            ]).T
        if columns["directions"] is not None:
            values["directions"] = np.where([source.above[i], ~receiver.above[j]], 1.0, -1.0).T
        _store(columns, pairs, values)
        if columns["diagnostics"] is not None:
            _store_diagnostics(columns["diagnostics"], pairs, "head_wave", 1.0 / v_n, 1.0 / v_n)
        if columns["rays"] is None and columns["sensitivities"] is None:
            continue
        down = [source.above[i]] * (head + 1) + [~receiver.above[j]] * (len(keys) - head - 1)
        row = np.where(above[found], *rows)
        size = max(1, batch._BLOCK // (len(keys) * len(layers.tops)))
        for m in range(0, len(pairs), size):
            part = slice(m, m + size)
            _store_paths_and_sensitivities(
                pairs[part], start[part], end[part], X[part], glide[part], layer[part], row[part],
                [going_down[part] for going_down in down], keys, key, stops, head, below, v_n,
                layers, columns,
            )


def _store_paths_and_sensitivities(
    pairs: np.ndarray, start: np.ndarray, end: np.ndarray, X: np.ndarray, glide: np.ndarray,
    layer: np.ndarray, row: np.ndarray, down: list[np.ndarray], keys: list[str], key: str,
    stops: list[float], head: int, below: int, v_n: float, layers: _Layers, columns: dict,
) -> None:
    """Write the ray paths and sensitivities of the head waves of *pairs*.

    The wave runs the length *glide* along the interface, which has the *row*
    in the model, in *layer* with the velocity *key*.
    """
    n = len(pairs)
    depths = [start[:, 2], *(np.full(n, stop) for stop in stops), end[:, 2]]
    rows = _layers_between(layers, [
        *depths, layers.tops[below - 1:below], layers.bottoms[below:below + 1]
    ])
    tops, bottoms = layers.tops[rows], layers.bottoms[rows]
    families = list(dict.fromkeys([*keys, key]))
    if any(layers.g[family].any() for family in families):
        _store_curved_waves(
            pairs, start, end, X, np.full(n, v_n), depths, keys, down, layers, rows,
            (key, layer, glide, row, layer >= below, head), columns,
        )
        return
    legs = [_thickness(tops, bottoms, z_a, z_b) for z_a, z_b in zip(depths, depths[1:])]
    v = np.array([layers.v[family][rows] for family in families])[:, :, None]
    slower = v < v_n
    root = np.sqrt(np.where(slower, (v_n - v) * (v_n + v), 1.0))
    slope = np.where(slower, v / root, 0.0)
    if columns["sensitivities"] is not None:
        _store_sensitivities(
            columns["sensitivities"], pairs, start, end, depths, legs, keys, down, layers, rows,
            np.broadcast_to(v_n / root, (*v.shape[:2], n)),
            np.broadcast_to(slope, (*v.shape[:2], n)),
            np.full(n, 1.0 / v_n), np.full(n, np.inf), (key, layer, glide, below),
        )
    if columns["rays"] is not None:
        parts = [
            _leg_points(
                tops, bottoms, h, h * slope[families.index(family)], z_a, z_b, going_down
            )
            for h, family, z_a, z_b, going_down in zip(legs, keys, depths, depths[1:], down)
        ]
        parts.insert(head + 1, [glide[None], depths[head + 1][None], np.ones((1, n), dtype=bool)])
        _store_paths(pairs, start, end, X, parts, columns["rays"])
