"""Batch solver in layers with velocity gradients: the results of the code that traces one ray.

Issues #46, #47 and #49.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq, minimize_scalar
from test_batch import (
    ARRAYS,
    KINDS,
    RECORDS,
    _assert_agree,
    _assert_same,
    _bits,
    _call,
    _endpoints,
    _one_by_one,
    _trace,
    _wells,
)

import laytracer
from laytracer.api import TRACE_OUTPUTS

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


def _frame(depths, vp, gradients, ratio=1.75):
    """A model with the density and the quality factors that all outputs need."""
    depths, vp, gradients = (np.array(x, dtype=float) for x in (depths, vp, gradients))
    return pd.DataFrame({
        "Depth": depths, "Vp": vp, "Vs": vp / ratio, "Rho": 310.0 * vp**0.25, "Qp": vp / 40.0,
        "Qs": vp / 80.0, "dVp_dz": gradients, "dVs_dz": gradients / ratio,
    })


def _model(n_layers=12, seed=3, steps=True):
    """Random layers down to about 5 km, one in four without a gradient.

    The third row has no thickness.  Without *steps*, the velocities at an
    interface are equal, except for a rounding error.
    """
    rng = np.random.default_rng(seed)
    thickness = rng.uniform(0.5, 1.5, n_layers)
    thickness[2] = 0.0
    thickness *= 5000.0 / thickness.sum()
    gradients = rng.choice([0.0, -0.3, 0.6, 1.5], n_layers)
    vp = 2500.0 + np.concatenate(([0.0], np.cumsum(gradients * thickness)[:-1]))
    ratio = 1.7
    if steps:
        vp = vp * rng.uniform(0.85, 1.15, n_layers)
        ratio = rng.uniform(1.6, 2.1, n_layers)
    return _frame(np.concatenate(([0.0], np.cumsum(thickness)[:-1])), vp, gradients, ratio)


def _case(kind, seed=3):
    """Endpoints, model and arguments of a kind of call."""
    model = _model(seed=seed)
    if kind == "dip":       # the endpoints reach far above the first interface and below the last
        model.loc[[0, 11], ["dVp_dz", "dVs_dz"]] = 0.0
    return *_endpoints(model), model, _call(kind, model)


def _without_search(results):
    """The results without the numbers of the search for a turning ray.

    The batch solver and the code for one ray find these rays in different ways.
    """
    for result in results.values():
        result.diagnostics = result.diagnostics and [
            replace(record, iterations=0, initial_ray_parameter=np.nan)
            if record.method == "turning" else record for record in result.diagnostics
        ]
    return results


def _assert_agrees_with_one_ray(sources, receivers, model, rtol=1e-9, **kw):
    """Compare a call with the code that traces one ray, and return its results.

    Without a list of outputs, a second call has no ray paths and no records.
    """
    call, kw = (sources, receivers, model), {"tol": 1e-9, **kw}
    names = sorted(set(ARRAYS) & set(kw.get("requested", ARRAYS)))
    results, expected = (_without_search(trace(*call, **kw)) for trace in (_trace, _one_by_one))
    _assert_agree(results, expected, names, rtol)
    if "requested" not in kw:
        for result in expected.values():
            result.rays = result.diagnostics = result.sensitivities = None
        _assert_agree(_trace(*call, requested=ARRAYS, **kw), expected, rtol=rtol)
    return results


@pytest.mark.parametrize("kind", KINDS)
def test_results_agree_with_the_code_for_one_ray(kind):
    turning = 0
    for seed, method in ((3, "standard"), (4, "normalized")):
        *call, kw = _case(kind, seed)
        results = _assert_agrees_with_one_ray(*call, transcoef_method=method, **kw)
        turning += sum(np.count_nonzero(r.turning_layers >= 0) for r in results.values())
    assert turning > 10 or kind not in {"direct", "dip", "first arrivals"}


@pytest.mark.parametrize("kind", KINDS)
def test_vertical_rays_agree_with_the_code_for_one_ray(kind):
    for seed, method in ((3, "standard"), (4, "normalized")):
        *_, model, kw = _case(kind, seed)
        sources, receivers = _wells(model, kw.get("dip"))
        results = _assert_agrees_with_one_ray(
            sources, receivers, model, transcoef_method=method, **kw
        )
        for result in results.values():
            vertical = result.ray_parameters == 0.0
            assert np.count_nonzero(vertical) == 36
            assert np.nanmin(result.endpoint_cosines[vertical]) == 1.0


@pytest.mark.parametrize("thin", [0.0, 5e-10])
def test_vertical_rays_that_end_next_to_an_interface(thin):
    """The edge of their family is the arc that turns at the boundary of their layer.

    The thickness *thin* (m) of the next layer is so small that the layer does not count.
    """
    model = _frame(
        [0.0, 1000.0, 1000.0 + thin, 2500.0], [2000.0, 2600.0, 2600.0, 3000.0],
        [0.5, 0.0, -0.4, 0.0],
    )
    receivers = [[0.0, 0.0, 1000.0 + error] for error in (-1e-4, -5e-10, 0.0, 5e-10)]
    result = _assert_agrees_with_one_ray([0.0, 0.0, 300.0], receivers, model)["P"]
    edges = np.array([record.branch_edge_distance for record in result.diagnostics])
    largest = np.sqrt((2500.0 - 2150.0) * (2500.0 + 2150.0)) / 0.5
    np.testing.assert_allclose(edges, largest, atol=1.0)


@pytest.mark.parametrize("column", ["dVp_dz", "dVs_dz"])
@pytest.mark.parametrize("kind", ["direct", "PS", "first arrivals"])
def test_gradient_of_one_velocity(kind, column):
    """The coefficients of P and SV waves depend on both velocities, also on their gradients."""
    model = _model()
    model[column] = 0.0
    _assert_agrees_with_one_ray(*_endpoints(model), model, **_call(kind, model))


@pytest.mark.parametrize("kind", ["direct", "first arrivals"])
def test_velocities_without_steps_at_the_interfaces(kind):
    """The S velocities on both sides of an interface can differ by a rounding error.

    With diagnostics, the code for one ray would trace the models where a gradient continues.
    """
    for seed in range(4):
        model = _model(seed=seed, steps=False)
        _assert_agrees_with_one_ray(*_endpoints(model), model, **_call(kind, model),
                                    requested=TRACE_OUTPUTS - {"diagnostics"})


@pytest.mark.parametrize("depths, vp, gradients", [
    ([0.0, 500.0, 1500.0], [2500.0, 3000.0, 3000.0], [0.0, 0.0, 0.5]),
    ([0.0, 800.0, 2000.0], [2000.0, 2600.0, 2500.0], [0.5, 0.0, 0.8]),
    ([0.0, 800.0, 2000.0], [2000.0, 3000.0, 2600.0], [-0.1, -0.5, -0.2]),
    ([0.0, 1000.0, 2500.0], [3100.0, 2600.0, 3200.0], [-0.5, 0.4, 0.4]),
], ids=["constant layer as fast as the next top", "first layer", "above", "channel"])
@pytest.mark.parametrize("kind", ["direct", "first arrivals"])
def test_turning_rays_of_simple_models(kind, depths, vp, gradients):
    """Endpoints in all layers and at the interfaces."""
    model = _frame(depths, vp, gradients)
    z = np.array([0.0, 100.0, *depths[1:], depths[1] + 300.0, depths[2] + 700.0])
    sources = np.column_stack([np.zeros((6, 2)), z])
    x = np.array([300.0, 2000.0, 7000.0, 30000.0])
    receivers = np.column_stack([np.tile(x, 6), np.zeros(24), np.repeat(z, 4)])
    results = _assert_agrees_with_one_ray(
        sources, receivers, model, source_phase=["P", "SV"], first_arrival=kind != "direct"
    )
    assert np.count_nonzero(results["P"].turning_layers >= 0) > 10


def _caustic():
    """A model and the smallest offset of the rays that turn in its lower layer."""
    def offset(u):
        r = [np.sqrt((u - v) * (u + v)) for v in (2000.0, 2500.0, 2200.0)]
        return 2.0 * (r[0] - r[1]) / 0.5 + 2.0 * r[2] / 0.8

    caustic = minimize_scalar(offset, bounds=(2500.0, 4000.0), method="bounded",
                              options={"xatol": 1e-9}).fun
    return _frame([0.0, 1000.0], [2000.0, 2200.0], [0.5, 0.8]), caustic


def test_no_ray_is_missed_next_to_a_caustic():
    """Two rays appear at the smallest offset of the lower layer, beyond a shadow zone."""
    model, caustic = _caustic()
    distance = np.array([-1e-3, -1e-6, -1e-9, 1e-9, 1e-6, 1e-3])
    receivers = np.column_stack([caustic * (1.0 + distance), np.zeros((6, 2))])
    names = ["travel_times", "ray_parameters", "turning_layers", "kmah_indices", "diagnostics"]
    results = _assert_agrees_with_one_ray([0.0, 0.0, 0.0], receivers, model, requested=names)
    assert np.isfinite(results["P"].travel_times).tolist() == [False] * 3 + [True] * 3
    assert results["P"].turning_layers.tolist() == [-1] * 3 + [1] * 3
    edges = [record.branch_edge_distance for record in results["P"].diagnostics[3:]]
    np.testing.assert_allclose(edges, caustic * distance[3:], atol=1e-8)


@pytest.mark.parametrize("height", [2e-9, 1e-7])
def test_a_branch_whose_offsets_are_all_equal(height):
    """Its turning layer ends at this *height* (m) below the receiver.

    The source has the velocity of the receiver.  The slope of the offset is zero within rounding
    on this branch, so a search for the sign of the slope has no result.
    """
    model = _frame([0.0, 1000.0, 2000.0], [3000.0, 2500.0, 2800.0], [-0.5, 0.5, 0.0])
    x = np.array([10.0, 3000.0, 6000.0, 20000.0])
    receivers = np.column_stack([x, np.zeros(4), np.full(4, 2000.0 - height)])
    result = _trace([0.0, 0.0, height], receivers, model)["P"]
    grazing = 2.0 * np.sqrt(3000.0**2 - 2500.0**2) / 0.5
    edges = [record.branch_edge_distance for record in result.diagnostics]
    np.testing.assert_allclose(edges, np.abs(grazing - x), atol=1e-3)
    assert result.turning_layers.tolist() == [-1, -1, -1, 0]


@pytest.mark.parametrize("depths, vp, gradients, z_s, height, earliest", [
    ([0.0, 1000.0], [3000.0, 2500.0], [-0.5, 0.5], 200.0, 800.0, True),
    ([0.0, 1000.0], [3000.1, 2500.2], [-0.7, 0.7], 200.0, (359.9 + 1e-12) / 0.7, True),
    ([0.0, 1000.0], [3000.1, 2500.2], [-0.3, 0.7], 200.0, (439.9 - 1e-12) / 0.7, False),
    ([0.0, 500.0, 1000.0], [2000.0, 3000.0, 2750.0], [0.0, -0.5, 0.5], 100.0, 500.0, True),
], ids=["endpoints", "slower source", "slower receiver", "endpoint and interface"])
def test_a_ray_that_is_horizontal_at_two_points_is_an_edge(
    depths, vp, gradients, z_s, height, earliest
):
    """The rays without a turning point and the branches end there, and the spreading has a jump.

    The receiver has a *height* in the last layer, and the velocity *v_0* at the source, exactly or
    with a rounding error of 1e-12 m/s, or at an interface.  The rays next to this edge are the
    *earliest* ones, or another ray is.
    """
    model, z_r, source = _frame(depths, vp, gradients), depths[-1] + height, [0.0, 0.0, z_s]
    v_0, offset = vp[-1] + gradients[-1] * height, 0.0
    for z_a, z_b, v, g, top in zip([z_s, *depths[1:]], [*depths[1:], z_r], vp, gradients, depths):
        ends = v + g * (z_a - top), v + g * (z_b - top)
        roots = [np.sqrt(max((v_0 - v_e) * (v_0 + v_e), 0.0)) for v_e in ends]
        offset += (z_b - z_a) * sum(ends) / sum(roots)
    for distance in (-10.0, -1.0, -0.1, 0.1, 1.0, 10.0):
        receiver = [offset + distance, 0.0, z_r]
        results = [laytracer.trace_all_direct_rays(source, receiver, model, tol=1e-9, requested=[
            "travel_times", "ray_parameters", "diagnostics"
        ])]
        results += [trace(source, [receiver], model, tol=1e-9)["P"]
                    for trace in (_trace, _one_by_one)][:2 * earliest]
        for result in results:
            near = np.flatnonzero(np.abs(result.ray_parameters * v_0 - 1.0) < 2e-3)
            edges = [result.diagnostics[k].branch_edge_distance for k in near]
            np.testing.assert_allclose(edges, abs(distance), atol=1e-3)
            assert len(edges)


@pytest.mark.parametrize("error, faster", [(-1e-9, 0), (1e-9, 1)])
def test_the_rays_turn_at_the_faster_endpoint_without_an_edge(error, faster):
    """Without equal velocities, the first turning ray is horizontal at only one endpoint."""
    model, source = _frame([0.0, 1000.0], [3000.0, 2500.0], [-0.5, 0.5]), [0.0, 0.0, 200.0]
    offset = 2.0 * np.sqrt(2900.0**2 - 2500.0**2) / 0.5
    before, after = ([offset + distance, 0.0, 1800.0 + error] for distance in (-100.0, 100.0))
    for trace in (_trace, _one_by_one):
        assert trace(source, [before], model)["P"].diagnostics[0].branch_edge_distance == np.inf
    rays = laytracer.trace_all_direct_rays(
        source, after, model, requested=["travel_times", "diagnostics", "turning_layers"])
    edges = dict(zip(rays.turning_layers, (d.branch_edge_distance for d in rays.diagnostics)))
    assert edges == {faster: np.inf, 1 - faster: pytest.approx(100.0, abs=1e-2)}


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
def test_two_rays_with_the_same_time(trace):
    """In a symmetric channel, the ray that turns below the endpoints comes before its twin.

    An endpoint on the axis belongs to the lower layer, also with a rounding error of its depth.
    """
    model = _frame([0.0, 1000.0], [3000.0, 2600.0], [-0.4, 0.4])
    x, names = np.linspace(3000.0, 8000.0, 300), ["travel_times", "turning_layers"]
    errors = np.resize([-1e-12, 0.0, 1e-12], 300)
    for half in (0.0, 150.0):
        receivers = np.column_stack([x, np.zeros(300), 1000.0 + half + errors])
        for error in errors[:3]:
            source = [0.0, 0.0, 1000.0 - half + error]
            result = trace(source, receivers, model, requested=names)["P"]
            assert result.turning_layers.tolist() == [1] * 300
            for receiver in receivers[::50]:
                rays = laytracer.trace_all_direct_rays(source, receiver, model, requested=names)
                assert rays.turning_layers.tolist() == [1, 0]


def _root(a, b):
    return np.sqrt((a - b) * (a + b))


_THIN_LAYER = [0.0, 1000.0, 1001.0], [3000.0, 3001.0, 2500.0], [0.001, 0.5, 0.0]


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
@pytest.mark.parametrize("upside_down", [False, True], ids=["below", "above"])
@pytest.mark.parametrize("model, depths, x, layers", [
    (([0.0, 1000.0, 1200.0], [3000.0, 3000.0, 2500.0], [0.0, 0.5, 0.0]),
     [1000.0 - 1e-5] * 2, np.linspace(5e3, 5e4, 100), [-1, 1]),
    (_THIN_LAYER, [990.0, 1000.0],
     _root(3001.0, 3000.99) / 0.001 - np.linspace(0.1, 20.0, 100), [-1, 1]),
    (_THIN_LAYER, [990.0, 1000.0 - 1e-6],
     (_root(3001.0, 3000.99) + _root(3001.0, 3001.0 - 1e-9)) / 0.001 - np.linspace(0.05, 2.0, 100),
     [0, 1]),
    (([0.0, 900.0, 1000.0, 1001.0], [2900.0, 3000.9, 3001.0, 2500.0], [0.0, 0.001, 0.5, 0.0]),
     [500.0, 1000.0 - 1e-6],
     400.0 * 2900.0 / _root(3001.0, 2900.0)
     + (_root(3001.0, 3000.9) + _root(3001.0, 3001.0 - 1e-9)) / 0.001 - np.linspace(0.05, 2.0, 100),
     [1, 2]),
    (([0.0, 1000.0], [3001.0, 3000.0], [-0.001, 0.001]),
     [1000.0 - 2e-9] * 2, np.linspace(1e2, 5e3, 100), [0, 1]),
], ids=["constant layer", "receiver on an interface", "arc", "turning rays", "channel"])
def test_the_ray_that_stays_nearest_to_the_endpoints_comes_first(
    model, depths, x, layers, upside_down, trace,
):
    """The other ray turns just beyond the next interface; the times differ only by rounding."""
    tops, vp, g = (np.array(values) for values in model)
    z, layers = np.array(depths), np.array(layers)
    if upside_down:
        bottoms = np.append(tops[1:], 2000.0)
        tops, vp, g = 2000.0 - bottoms[::-1], (vp + g * (bottoms - tops))[::-1], -g[::-1]
        z, layers = 2000.0 - z, np.where(layers < 0, -1, len(g) - 1 - layers)
    model, source = _frame(tops, vp, g), [0.0, 0.0, z[0]]
    receivers = np.column_stack([x, np.zeros(100), np.full(100, z[1])])
    result = trace(source, receivers, model,
                   requested=["travel_times", "turning_layers", "diagnostics"])["P"]
    assert [record.n_rays for record in result.diagnostics] == [2] * 100
    assert result.turning_layers.tolist() == [layers[0]] * 100
    for receiver in receivers[::20]:
        rays = laytracer.trace_all_direct_rays(
            source, receiver, model, requested=["travel_times", "turning_layers"])
        assert rays.turning_layers.tolist() == layers.tolist()
        np.testing.assert_allclose(*rays.travel_times, rtol=1e-12)


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
@pytest.mark.parametrize("edge", ["fold", "interface"])
def test_the_ray_that_touches_no_caustic_comes_first_next_to_the_smallest_offset(trace, edge):
    """The offset of the rays that turn in the third layer decreases to a fold or an interface."""
    def offset(t):
        """Offset of the ray with the turning velocity sqrt(3050^2 + t^2)."""
        return 4.0 * (np.sqrt(550.0**2 + t * t) - t) + 600.0 * 3050.0 / t + 8.0 * t

    depths, vp, g = [0.0, 100.0, 400.0], [3000.0, 3050.0, 3050.0], [0.5, 0.0, 0.25]
    if edge == "fold":
        smallest = minimize_scalar(offset, bounds=(1e2, 2e3), method="bounded").fun
        x = smallest + np.linspace(1e-7, 2e-6, 20)
    else:
        depths, vp, g = depths + [450.0], vp + [3062.5], g + [0.01]
        x = offset(_root(3062.5, 3050.0)) + np.linspace(1e-3, 5e-2, 20)
    model = _frame(depths, vp, g)
    receivers = np.column_stack([x, np.zeros((20, 2))])
    result = trace(
        [0.0, 0.0, 0.0], receivers, model,
        requested=["travel_times", "turning_layers", "kmah_indices", "diagnostics"])["P"]
    assert [record.n_rays for record in result.diagnostics] == [2] * 20
    assert result.turning_layers.tolist() == [len(depths) - 1] * 20
    assert result.kmah_indices.tolist() == [0] * 20
    for receiver in receivers[::4]:
        rays = laytracer.trace_all_direct_rays([0.0, 0.0, 0.0], receiver, model,
                                               requested=["travel_times", "kmah_indices"])
        assert rays.kmah_indices.tolist() == [0, 1]
        np.testing.assert_allclose(*rays.travel_times, rtol=1e-12)


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
@pytest.mark.parametrize("model, limits", [
    (([0.0, 10.0, 250.0], [1500.0, 2990.0, 3000.0], [0.0, 0.0, 0.25]), (6120.0, 6230.0)),
    (([0.0, 10.0, 500.0], [1500.0, 3000.0, 3300.0], [0.0, 0.25, 0.25]), (4000.0, 5200.0)),
], ids=["one layer", "two layers"])
def test_the_nearest_turning_point_comes_first_where_two_travel_time_curves_cross(
    model, limits, trace,
):
    """Two rays that touch no caustic have the same time at one offset of a triplication."""
    model = _frame(*model)

    def both(x):
        """Times and ray parameters of these two rays, the nearer turning point last."""
        rays = laytracer.trace_all_direct_rays(
            [0.0, 0.0, 0.0], [x, 0.0, 0.0], model,
            requested=["travel_times", "ray_parameters", "turning_layers", "kmah_indices"])
        keep = np.flatnonzero((rays.turning_layers > 0) & (rays.kmah_indices == 0))
        keep = keep[np.argsort(rays.ray_parameters[keep])]
        return rays.travel_times[keep], rays.ray_parameters[keep]

    x = brentq(lambda x: np.diff(both(x)[0])[0], *limits, xtol=1e-10)
    receivers = np.column_stack([x + np.linspace(-1e-8, 1e-8, 21), np.zeros((21, 2))])
    result = trace([0.0, 0.0, 0.0], receivers, model,
                   requested=["travel_times", "ray_parameters"])["P"]
    np.testing.assert_allclose(result.ray_parameters, both(x)[1][1], rtol=1e-9)


@pytest.mark.parametrize("g", [0.001, 0.05])
@pytest.mark.parametrize("trace", [_trace, _one_by_one])
def test_no_ray_beyond_the_largest_offset_of_a_channel(trace, g):
    """One ray turns above the points and one below them, or no ray connects them.

    The boundaries of the channel are 20 m from its axis at 100.1 m.  The points are on the axis or
    up to 1.5e-6 m from it, the error of this depth in single precision.  Their velocities are
    almost equal to the velocity at the axis there, but no ray is horizontal between them.
    """
    model = _frame(
        [0.0, 80.1, 100.1, 120.1], [1500.0, 3000.0 + 20.0 * g, 3000.0, 1500.0], [0.0, -g, g, 0.0]
    )
    largest = 2.0 / g * np.sqrt((3000.0 + 20.0 * g) ** 2 - 3000.0**2)
    depths = 100.1 + np.array([-1.5e-6, -1e-7, -2e-9, 0.0, 2e-9, 1e-7, 1.5e-6])
    x = np.repeat([0.4 * largest, 0.8 * largest, 1.1 * largest], 7)
    receivers = np.column_stack([x, np.zeros(21), np.tile(depths, 3)])
    times = np.where(x < largest, 2.0 / g * np.arcsinh(g * x / 6000.0), np.nan)
    for depth in depths:
        source = [0.0, 0.0, depth]
        result = trace(source, receivers, model, requested=["travel_times", "diagnostics"])["P"]
        assert [record.n_rays for record in result.diagnostics] == [2] * 14 + [0] * 7
        np.testing.assert_allclose(result.travel_times, times, rtol=0.0, atol=1e-8)
        for receiver, layers in zip(receivers[3::7], ([1, 2], [1, 2], [])):
            rays = laytracer.trace_all_direct_rays(
                source, receiver, model, requested=["travel_times", "turning_layers"])
            assert sorted(rays.turning_layers) == layers


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
@pytest.mark.parametrize("side", [-1, 1], ids=["above", "below"])
@pytest.mark.parametrize("legs", [1, 2], ids=["receiver on the axis", "points at one depth"])
def test_edge_of_rays_between_points_next_to_the_axis_of_a_channel(legs, side, trace):
    """The first ray turns on the other side of the axis, where the gradient is larger.

    With the gradient a on the *side* of the source and b on the other side, its offset is
    legs (A - t) / a + 2 A / b, where A^2 = t^2 + v^2 - v_0^2 and v is the velocity at the source.
    The minimum of this offset is the edge, and not the value at the start, t = 0.
    """
    a, b, v_0, x = 0.03, 0.06, 3000.0, np.array([100.0, 1000.0, 10000.0])
    above, below = (a, b) if side < 0 else (b, a)
    model = _frame([0.0, 1000.0], [v_0 + 1000.0 * above, v_0], [-above, below])
    for height in (2e-9, 1e-7, 1.5e-6, 1e-4):
        step, depth = a * height, 1000.0 + side * height
        edge = np.sqrt(step * (2.0 * v_0 + step) * ((legs / a + 2.0 / b) ** 2 - (legs / a) ** 2))
        receivers = np.column_stack([x, np.zeros(3), np.full(3, depth if legs == 2 else 1000.0)])
        result = trace([0.0, 0.0, depth], receivers, model)["P"]
        assert result.turning_layers.tolist() == [int(side < 0)] * 3
        distances = [record.branch_edge_distance for record in result.diagnostics]
        np.testing.assert_allclose(distances, x - edge, rtol=0.0, atol=2e-3)


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
def test_a_small_step_of_the_velocity_is_no_rounding_error(trace):
    """The offset of the rays that turn below a relative step of 1e-9 has a minimum, their edge."""
    g, v_s, v_1 = 0.5, 2000.0, 2500.0       # at the endpoints, and above the interface at 1000 m
    v_2 = v_1 * (1.0 - 1e-9)

    def offset(t):
        """Offset of the ray with the turning velocity sqrt(v_1^2 + t^2)."""
        roots = [np.sqrt((v_1 - v) * (v_1 + v) + t * t) for v in (v_s, v_1, v_2)]
        return 2.0 * (roots[0] - roots[1] + roots[2]) / g

    edge = minimize_scalar(offset, bounds=(0.0, 100.0), method="bounded").fun
    receivers = [[edge + distance, 0.0, 0.0] for distance in (1.0, 1000.0)]
    model = _frame([0.0, 1000.0], [v_s, v_2], [g, g])
    result = trace([0.0, 0.0, 0.0], receivers, model)["P"]
    assert result.turning_layers.tolist() == [1, 1]
    distances = [record.branch_edge_distance for record in result.diagnostics]
    np.testing.assert_allclose(distances, [1.0, 1000.0], rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("trace", [_trace, _one_by_one])
def test_the_order_of_rays_does_not_change_their_time(trace):
    """A ray that turns above the endpoints has the time of its mirror image below them."""
    x, rays = np.linspace(8000.0, 15000.0, 50), []
    for vp, gradients, z in (([3000.0, 2600.0], [-0.4, 0.0], 1200.0),
                             ([2600.0, 2600.0], [0.0, 0.4], 800.0)):
        receivers = np.column_stack([x, np.zeros(50), np.full(50, z)])
        rays.append(trace([0.0, 0.0, z], receivers, _frame([0.0, 1000.0], vp, gradients),
                          requested=["travel_times", "turning_layers"])["P"])
    assert [ray.turning_layers.tolist() for ray in rays] == [[0] * 50, [1] * 50]
    np.testing.assert_allclose(*(ray.travel_times for ray in rays), rtol=1e-14)


@pytest.mark.parametrize("trace, numbers", [
    (_trace, 20_000), (_trace, 400), (_one_by_one, 20_000)
], ids=["batch", "small parts", "one ray"])
def test_two_waves_along_interfaces_with_the_same_time(trace, numbers, monkeypatch):
    """The first arrival runs along the deeper one of them, and a direct wave comes before both."""
    monkeypatch.setattr(laytracer.batch, "_BLOCK", numbers)
    x, kw = np.arange(20.0), dict(first_arrival=True, requested=["travel_times", "branches"])
    h, v = np.array([180.1, 250.2, 310.3]), np.array([3100.3, 2900.4, 2700.7])
    g = np.array([-0.7, -0.3, -0.9])
    channel = _frame(
        np.cumsum([0.0, 500.0, *h, *h[::-1]]), [5000.0, *v, *(v + g * h)[::-1], 5000.0],
        [0.0, *g, *-g[::-1], 0.0],
    )
    # Both endpoints are just above an interface where the velocity has a rounding error.
    models = [_frame([0.0, 1000.0], [2600.1, 2600.1 + 1e-11], [0.0, g]) for g in (0.0, -0.5)]
    depth = 1000.0 - 2e-9
    for model, z_s, z_r, branch in [
        *((channel, 1240.6 - half, 1240.6 + half, 7) for half in (0.0, 30.0, 300.0)),
        *((model, depth, depth, -1) for model in models),
    ]:
        sources = np.column_stack([-10.0 * x, np.zeros(20), np.full(20, z_s)])
        receivers = np.column_stack([3000.0 + 371.0 * x, np.zeros(20), np.full(20, z_r)])
        result = trace(sources, receivers, model, **kw)["P"]
        assert result.branches.tolist() == [branch] * 400


@pytest.mark.parametrize("gradient", [0.0, 0.1], ids=["constant layers", "gradient"])
@pytest.mark.parametrize("trace, numbers", [
    (_trace, 20_000), (_trace, 1), (_one_by_one, 20_000)
], ids=["batch", "small parts", "one ray"])
def test_waves_that_have_the_same_time_at_one_offset(trace, numbers, gradient, monkeypatch):
    """The direct wave comes before a head wave, and the deeper head wave before the other one."""
    monkeypatch.setattr(laytracer.batch, "_BLOCK", numbers)
    p, h = 1.0 / np.array([2000.0, 3000.0, 5000.0]), np.array([500.0, 1000.0])
    tau = [2.0 * h[:n] @ np.sqrt(p[:n] ** 2 - p[n] ** 2) for n in range(3)]
    below = _frame([0.0, 500.0, 1500.0, 9500.0], [*(1.0 / p), 5500.0], [0.0, 0.0, 0.0, gradient])
    above = _frame(
        [0.0, 100.0, 8100.0, 9100.0], [5500.0 + 100.0 * gradient, *(1.0 / p[::-1])],
        [-gradient, 0.0, 0.0, 0.0],
    )
    for model, z, deeper in ((below, 0.0, 2), (above, 9600.0, 3)):
        for n, branch in ((0, -1), (1, deeper)):
            x = (tau[n + 1] - tau[n]) / (p[n] - p[n + 1]) + 1e-10 * np.arange(-4.0, 5.0)
            receivers = np.column_stack([x, np.zeros(9), np.full(9, z)])
            result = trace([0.0, 0.0, z], receivers, model, first_arrival=True,
                           requested=["travel_times", "branches"])["P"]
            np.testing.assert_allclose(result.travel_times, x * p[n] + tau[n], rtol=1e-12)
            assert result.branches.tolist() == [branch] * 9


def test_a_branch_whose_offsets_decrease_from_its_start():
    """The largest offset of a ray without a turning point is then an edge of its family.

    The velocity at the receivers is that at the top of the layer in the middle.
    """
    model = _frame([0.0, 1000.0, 2000.0], [2000.0, 3000.0, 2500.0], [0.0, -0.5, 1.0])
    x = np.array([10.0, 2000.0, 4000.0, 7000.0])
    receivers = np.column_stack([x, np.zeros(4), np.full(4, 2500.0)])
    result = _assert_agrees_with_one_ray([0.0, 0.0, 0.0], receivers, model)["P"]
    assert result.turning_layers.tolist() == [-1, -1, -1, 2]
    largest = 1000.0 * 2000.0 / np.sqrt(3000.0**2 - 2000.0**2)
    largest += (1.0 / 0.5 + 1.0 / 1.0) * np.sqrt(3000.0**2 - 2500.0**2)
    edges = [record.branch_edge_distance for record in result.diagnostics[:3]]
    np.testing.assert_allclose(edges, largest - x[:3])


@pytest.mark.parametrize("v_0, g", [(1800.0, 0.7), (6500.0, -0.7)], ids=["below", "above"])
@pytest.mark.parametrize("first_arrival", [False, True])
def test_divided_layer_gives_the_closed_form(first_arrival, v_0, g):
    """The rays turn in different parts of one layer that is divided at random depths."""
    rng = np.random.default_rng(1)
    depths = np.concatenate(([0.0], np.sort(rng.uniform(50.0, 6000.0, 25))))
    model = _frame(depths, v_0 + g * depths, np.full(26, g)).assign(Rho=2500.0, Qp=80.0)
    sources = np.column_stack([rng.uniform(-3e3, 3e3, (12, 2)), rng.uniform(0.0, 5e3, 12)])
    receivers = np.column_stack([rng.uniform(-8e3, 8e3, (20, 2)), rng.uniform(0.0, 5e3, 20)])
    kw = dict(requested=ARRAYS, tol=1e-9, first_arrival=first_arrival)
    result = _trace(sources, receivers, model, **kw)["P"]

    delta = (receivers - sources[:, None]).reshape(-1, 3)
    X, r = np.hypot(delta[:, 0], delta[:, 1]), np.linalg.norm(delta, axis=1)
    v_1, v_2 = np.repeat(v_0 + g * sources[:, 2], 20), np.tile(v_0 + g * receivers[:, 2], 12)
    W = np.sqrt(v_1 * v_2 + (0.5 * g * r) ** 2)
    time = np.arccosh(1.0 + (g * r) ** 2 / (2.0 * v_1 * v_2)) / abs(g)
    for name, values in (("travel_times", time), ("ray_parameters", X / (r * W)),
                         ("tstar", time / 80.0), ("spreading", r * W), ("trans_product", 1.0)):
        np.testing.assert_allclose(getattr(result, name), values, rtol=1e-9, err_msg=name)
    assert len(np.unique(result.turning_layers)) > 10


@pytest.mark.parametrize("depth", [1000.1, 1500.0], ids=["at an interface", "in a layer"])
def test_rays_that_are_almost_horizontal_at_an_endpoint(depth):
    """The curvature of the wavefront stays finite there, but dX/dp does not.

    The interface has the same velocity on both sides, except for a rounding error.
    """
    bottom = 2000.0 + 0.7 * 1000.1
    model = _frame([0.0, 1000.1], [2000.0, np.nextafter(bottom, 0.0)], [0.7, 0.7])
    v_1, v_2 = 2000.0 + 0.7 * 300.0, 2000.0 + 0.7 * depth
    x = np.sqrt((v_2 - v_1) * (v_2 + v_1)) / 0.7 * (1.0 + np.array([1e-10, 1e-8, 1e-6]))
    receivers = np.column_stack([x, np.zeros(3), np.full(3, depth)])
    result = _trace([0.0, 0.0, 300.0], receivers, model, requested=ARRAYS)["P"]
    assert result.turning_layers.tolist() == [1, 1, 1]
    expected = np.outer(result.ray_parameters / x, [v_1, v_1, v_2, v_2])
    np.testing.assert_allclose(result.wavefront_curvatures.reshape(3, 4), expected, rtol=1e-12)


def test_turning_ray_between_two_points_on_an_interface():
    """It turns in the layer above them, and has no leg between the endpoints."""
    model = _frame([0.0, 800.0], [3000.0, 3500.0], [-0.6, 0.0])
    call = [0.0, 0.0, 800.0], [20000.0, 0.0, 800.0], model
    result = _assert_agrees_with_one_ray(*call)["P"]
    assert result.turning_layers.tolist() == [0]
    np.testing.assert_allclose(result.travel_times, np.arcsinh(0.3 * 20000.0 / 2520.0) / 0.3)


@pytest.mark.parametrize("kind", KINDS)
def test_batch_solver_traces_the_ordinary_pairs(kind, monkeypatch):
    """Vertical rays too."""
    sources, receivers, model, kw = _case(kind)
    well = [points[::2] for points in _wells(model, kw.get("dip"))]

    def refuse(*args, **kwargs):
        raise AssertionError("traced one by one")

    monkeypatch.setattr(laytracer.api, "_trace_pair", refuse)
    monkeypatch.setattr(laytracer.api, "_trace_first_arrival", refuse)
    results = _trace(sources[4:], receivers[5:], model, **kw)
    assert all(np.isfinite(result.travel_times).any() for result in results.values())
    for result in _trace(*well, model, **kw).values():
        assert np.isfinite(result.travel_times).all()


def test_pairs_that_stay_for_the_code_for_one_ray(monkeypatch):
    """Diagnostics if a velocity line continues across an interface, and the record of a fold."""
    traced, trace = [], laytracer.api._trace_one
    monkeypatch.setattr(laytracer.api, "_trace_one",
                        lambda **kw: traced.append(kw["rcv"][0]) or trace(**kw))

    def left(model, x, *names):
        traced.clear()
        receivers = np.column_stack([x, np.zeros((len(x), 2))])
        result = _trace([0.0, 0.0, 0.0], receivers, model, requested={"travel_times", *names})
        return traced, result["P"]

    x = np.array([1000.0, 9000.0])
    continued = _frame([0.0, 1000.0, 2000.0], [2000.0, 2500.0, 2800.0], [0.5, 0.5, 0.0])
    assert left(continued, x, "rays", "sensitivities")[0] == []
    assert left(continued, x, "diagnostics")[0] == x.tolist()

    model, caustic = _caustic()
    x = caustic * (1.0 + np.array([1e-14, 1e-6]))
    pairs, result = left(model, x, "sensitivities")
    assert pairs == x[:1].tolist()
    assert [record.valid for record in result.sensitivities] == [False, True]


@pytest.mark.parametrize("kind", KINDS)
def test_each_output_alone(kind):
    """Ray paths and records do not depend on the other outputs of a call.

    Only the reason why no ray exists says more with the diagnostics.
    """
    *call, kw = _case(kind)
    expected = _trace(*call, **kw)
    for name in ("rays", *RECORDS):
        for phase, result in _trace(*call, requested={"travel_times", name}, **kw).items():
            found = np.flatnonzero(np.isfinite(result.travel_times))
            assert len(found) > 5
            values, wanted = getattr(result, name), getattr(expected[phase], name)
            for k in found:
                if name == "rays":
                    np.testing.assert_array_equal(values[k], wanted[k])
                else:
                    assert _bits(values[k]) == _bits(wanted[k])


@pytest.mark.parametrize("kind", KINDS)
def test_results_do_not_depend_on_the_division_of_a_call(kind, monkeypatch):
    *call, kw = _case(kind)
    expected = _trace(*call, **kw)
    for size in (1, 7):
        _assert_same(_trace(*call, rays_per_chunk=size, **kw), expected)
    for numbers in (1, 60, 10**7):
        monkeypatch.setattr(laytracer.batch, "_BLOCK", numbers)
        _assert_same(_trace(*call, **kw), expected)


@pytest.mark.parametrize("n_layers", [40, 120])
def test_many_layers_with_steps_to_lower_velocities(n_layers):
    """The velocity increases in each layer and decreases at each interface, or the reverse."""
    depths = np.linspace(0.0, 6000.0, n_layers, endpoint=False)
    names = ["travel_times", "ray_parameters", "turning_layers", "kmah_indices"]
    for steps in (-1.0, 1.0):
        gradients = np.full(n_layers, 0.6 - 0.5 * steps)
        model = _frame(depths, 2000.0 + 0.6 * depths, gradients)
        _assert_agrees_with_one_ray(
            [[0.0, 0.0, 700.0], [0.0, 0.0, 2510.0]],
            [[x, 0.0, z] for x in (900.0, 4000.0, 9000.0) for z in (0.0, 1900.0)], model,
            requested=names,
        )


@pytest.mark.parametrize("kind", ["direct", "PP", "first arrivals"])
def test_results_agree_with_a_fluid_layer(kind):
    """The S waves that cross the fluid have NaN outputs."""
    sources, receivers, model, kw = _case(kind)
    model.loc[5, ["Vs", "Qs", "dVs_dz"]] = 0.0
    results = _assert_agrees_with_one_ray(sources, receivers, model, **kw)
    if "SV" in results:
        reached = np.isfinite(results["SV"].travel_times)
        assert reached.any() and not reached.all()


def test_s_waves_along_the_boundary_of_a_fluid():
    """They run in the solid, where the velocity increases towards the fluid."""
    model = _frame([0.0, 1000.0], [2000.0, 1500.0], [0.8, 0.0])
    model.loc[1, "Vs"] = 0.0
    receivers = [[x, 0.0, z] for x in (3000.0, 9000.0, 20000.0) for z in (0.0, 400.0)]
    results = _assert_agrees_with_one_ray([0.0, 0.0, 100.0], receivers, model,
                                          source_phase="SV", first_arrival=True)
    assert results["SV"].branches.tolist() == [-1, -1, 1, 1, 1, 1]


@pytest.mark.parametrize("vp, z, row", [
    ([2000.0, 3000.0, 4000.0, 3500.0], 100.0, 2),       # endpoints above the interface
    ([4000.0, 3000.0, 2000.0, 2500.0], 900.0, 1),       # and below it
    ([2000.0, 3000.0, 4000.0, 2500.0], 900.0, 1),       # the wave too
])
def test_waves_along_a_repeated_depth(vp, z, row):
    """The branch is the row of the interface next to the layer on its other side."""
    model = _frame([0.0, 500.0, 500.0, 1000.0], vp, [0.1, 0.0, -0.4, 0.0])
    results = _assert_agrees_with_one_ray([0.0, 0.0, z], [[6000.0, 0.0, z], [-9000.0, 0.0, z]],
                                          model, first_arrival=True)
    assert results["P"].branches.tolist() == [row, row]


def test_a_wave_from_an_endpoint_on_its_interface_has_no_turning_layer():
    """This pair goes back to the code for one ray, after its direct wave was a turning ray."""
    model = _frame([0.0, 500.0, 1500.0], [2000.0, 3500.0, 3000.0], [0.5, 0.0, 0.8])
    call = [0.0, 0.0, 500.0], [[12000.0, 0.0, 0.0]], model
    assert _trace(*call, requested=ARRAYS)["P"].turning_layers.tolist() == [2]
    result = _assert_agrees_with_one_ray(*call, first_arrival=True)["P"]
    assert result.branches.tolist() == [1] and result.turning_layers.tolist() == [-1]


@pytest.mark.parametrize("value", [None, np.nan, 0.0])
@pytest.mark.parametrize("kind, column, row, output", [
    ("direct", "Qp", 2, "tstar"),                   # of the turning layer
    ("direct", "Rho", 1, "trans_product"),
    ("PP", "Qp", 1, "tstar"),
    ("first arrivals", "Qp", 3, "tstar"),           # along the interface
])
def test_missing_and_invalid_values_of_a_layer(kind, column, row, output, value):
    """The errors are those of the code that traces one ray."""
    model = _frame([0.0, 500.0, 1500.0, 3000.0], [2000.0, 2300.0, 3000.0, 6000.0],
                   [0.5, 0.6, 0.8, 0.0])
    if value is None:
        del model[column]
    else:
        model.loc[row, column] = value
    kw = {"direct": {}, "first arrivals": dict(first_arrival=True),
          "PP": dict(reflection=[(3000.0, "P")])}[kind]
    call = [0.0, 0.0, 0.0], [20000.0 if kind == "first arrivals" else 8000.0, 0.0, 0.0], model
    with pytest.raises(ValueError) as expected:
        _one_by_one(*call, requested={"travel_times", output}, **kw)
    with pytest.raises(ValueError) as actual:
        _trace(*call, requested={"travel_times", output}, **kw)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("gradients, depth", [([0.5, -0.5], 6000.0), ([-2.5, 0.0], 1500.0)],
                         ids=["below the last interface", "inside a layer"])
def test_velocities_must_stay_positive(gradients, depth):
    """The errors are those of the code that traces one ray."""
    model = _frame([0.0, 1000.0], [2000.0, 2500.0], gradients)
    call = [0.0, 0.0, 100.0], [500.0, 0.0, depth], model
    with pytest.raises(ValueError, match="zero or negative") as expected:
        _one_by_one(*call, requested=["travel_times"])
    with pytest.raises(ValueError) as actual:
        _trace(*call, requested=["travel_times"])
    assert str(actual.value) == str(expected.value)
