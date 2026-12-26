r"""Tests of head waves and of the first-arrival mode against closed-form solutions."""

import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest

import laytracer

ALL_OUTPUTS = set(laytracer.api.TRACE_OUTPUTS)


def _two_layer(v1=2000.0, v2=4000.0, depth=500.0):
    """A slow layer over a fast half-space."""
    return pd.DataFrame({
        "Depth": [0.0, depth],
        "Vp": [v1, v2],
        "Vs": [v1 / 1.8, v2 / 1.8],
        "Rho": [2000.0, 2400.0],
        "Qp": [80.0, 300.0],
        "Qs": [40.0, 150.0],
    })


def _fast_layer():
    """A 2370 m/s half-space with a 4740 m/s layer between 900 and 1050 m."""
    return pd.DataFrame({
        "Depth": [0.0, 900.0, 1050.0],
        "Vp": [2370.0, 4740.0, 2370.0],
        "Vs": [1185.0, 2370.0, 1185.0],
        "Rho": [2200.0, 2600.0, 2200.0],
        "Qp": [100.0, 200.0, 100.0],
        "Qs": [50.0, 100.0, 50.0],
    })


def _head(depth, phase="P"):
    return laytracer.RayItinerary(phase, [laytracer.Interaction(depth, "head", phase)])


def _trace(source, receiver, model, **kw):
    kw.setdefault("verbose", False)
    return laytracer.trace_rays(source, receiver, model, **kw)


def _closed_form_head_times(model, z_s, z_r, x, phase):
    """Independent closed form: {interface row: head-wave time} for the head waves that exist."""
    depths = model["Depth"].to_numpy(float)
    vel = model["Vp" if phase == "P" else "Vs"].to_numpy(float)
    bounds = np.append(depths, np.inf)
    bounds[0] = -np.inf

    def legs(z, d):
        h = np.minimum(max(z, d), bounds[1:]) - np.maximum(min(z, d), bounds[:-1])
        return h[h > 1e-9], vel[h > 1e-9]

    times = {}
    for row in range(1, len(depths)):
        d = depths[row]
        if max(z_s, z_r) <= d:
            v_n = vel[row]
        elif min(z_s, z_r) >= d:
            v_n = vel[row - 1]
        else:
            continue
        h1, v1 = legs(z_s, d)
        h2, v2 = legs(z_r, d)
        h, v = np.concatenate([h1, h2]), np.concatenate([v1, v2])
        if np.any(v >= v_n):
            continue
        cos_v_n = np.sqrt((v_n - v) * (v_n + v))  # v_n cos(theta), without cancellation
        if x >= np.sum(h * v / cos_v_n):
            times[row] = x / v_n + np.sum(h * cos_v_n / (v * v_n))
    return times


@pytest.mark.parametrize("z_s, z_r, side", [(100.0, 350.0, "below"), (900.0, 1300.0, "above")])
def test_head_wave_itinerary_matches_closed_form(z_s, z_r, side):
    """Time, ray parameter, 3-D path and t* follow the closed form, below and above."""
    if side == "below":
        # Endpoints above the interface; the head wave runs in the fast half-space.
        model, v1, v_n, q1, q_n = _two_layer(), 2000.0, 4000.0, 80.0, 300.0
    else:
        # Endpoints below the interface; the head wave runs at the base of a fast top layer.
        model = pd.DataFrame({"Depth": [0.0, 500.0], "Vp": [4000.0, 2000.0],
                              "Vs": [2200.0, 1100.0], "Qp": [300.0, 80.0], "Qs": [150.0, 40.0]})
        v1, v_n, q1, q_n = 2000.0, 4000.0, 80.0, 300.0
    d = 500.0
    h_s, h_r = abs(d - z_s), abs(d - z_r)
    sin_c = v1 / v_n
    cos_c = np.sqrt(1.0 - sin_c**2)
    tan_c = sin_c / cos_c
    x = 2500.0
    glide = x - (h_s + h_r) * tan_c
    azimuth = np.deg2rad(35.0)
    source = np.array([100.0, -200.0, z_s])
    receiver = source + [x * np.cos(azimuth), x * np.sin(azimuth), z_r - z_s]

    result = _trace(source, receiver, model, itinerary=_head(d), requested=ALL_OUTPUTS)

    expected_time = x / v_n + (h_s + h_r) * np.sqrt(1.0 / v1**2 - 1.0 / v_n**2)
    expected_tstar = (h_s + h_r) / (v1 * cos_c * q1) + glide / (v_n * q_n)
    np.testing.assert_allclose(result.travel_times[0], expected_time, rtol=1e-14)
    np.testing.assert_allclose(result.ray_parameters[0], 1.0 / v_n, rtol=1e-15)
    np.testing.assert_allclose(result.tstar[0], expected_tstar, rtol=1e-13)
    assert result.branches[0] == 1
    assert result.diagnostics[0].method == "head_wave"
    assert result.diagnostics[0].iterations == 0
    assert result.diagnostics[0].absolute_offset_residual == 0.0

    # The path: down (or up) at the critical angle, along the interface, and back.
    offsets = [0.0, h_s * tan_c, x - h_r * tan_c, x]
    depths = [z_s, d, d, z_r]
    expected_path = np.column_stack([
        source[0] + np.multiply(offsets, np.cos(azimuth)),
        source[1] + np.multiply(offsets, np.sin(azimuth)),
        depths,
    ])
    np.testing.assert_allclose(result.rays[0], expected_path, rtol=0.0, atol=1e-9)
    np.testing.assert_allclose(result.rays[0][-1], receiver, rtol=0.0, atol=1e-9)


def test_head_wave_amplitude_outputs_are_nan():
    """A head wave is not a zero-order ray, so its amplitude outputs are NaN."""
    result = _trace([0.0, 0.0, 100.0], [3000.0, 0.0, 200.0], _two_layer(),
                    itinerary=_head(500.0), requested=ALL_OUTPUTS)

    assert np.isfinite(result.travel_times[0])
    assert np.isnan(result.spreading[0])
    assert np.isnan(result.trans_product[0])
    assert np.isnan(result.complex_coefficient_product[0])


def test_head_wave_exists_only_beyond_the_critical_distance():
    """Just before X_crit no head wave exists; at X_crit it equals the critical reflection."""
    model = _two_layer()
    z_s, z_r, d, v1, v2 = 150.0, 320.0, 500.0, 2000.0, 4000.0
    x_crit = ((d - z_s) + (d - z_r)) * v1 / np.sqrt(v2**2 - v1**2)

    before = _trace([0.0, 0.0, z_s], [x_crit * (1.0 - 1e-9), 0.0, z_r], model,
                    itinerary=_head(d), requested=ALL_OUTPUTS)
    assert np.isnan(before.travel_times[0])
    assert np.isnan(before.ray_parameters[0])
    assert np.isnan(before.tstar[0])
    assert before.rays[0].shape == (0, 3)
    assert before.diagnostics[0] is None
    assert not before.sensitivities[0].valid

    at = _trace([0.0, 0.0, z_s], [x_crit, 0.0, z_r], model, itinerary=_head(d))
    reflection = laytracer.RayItinerary("P", [laytracer.Interaction(d, "reflect", "P")])
    reflected = _trace([0.0, 0.0, z_s], [x_crit, 0.0, z_r], model, itinerary=reflection,
                       tol=1e-12, max_iter=50)
    np.testing.assert_allclose(reflected.ray_parameters[0] * v2, 1.0, rtol=1e-12)
    assert abs(at.travel_times[0] - reflected.travel_times[0]) < 1e-12


def test_no_head_wave_for_endpoints_on_both_sides_or_a_fast_leg():
    """Endpoints on both sides of the interface, or a leg as fast as v_n, give NaN."""
    model = _fast_layer()
    across = _trace([0.0, 0.0, 950.0], [2000.0, 0.0, 400.0], model, itinerary=_head(900.0))
    fast_leg = _trace([0.0, 0.0, 1500.0], [2000.0, 0.0, 1000.0], model, itinerary=_head(1050.0))

    assert np.isnan(across.travel_times[0])
    assert np.isnan(fast_leg.travel_times[0])


def test_endpoints_on_the_interface():
    """A leg of zero length is handled; with both endpoints on it, the faster side carries it."""
    model = _two_layer()
    d, v1, v2, x = 500.0, 2000.0, 4000.0, 1800.0
    one = _trace([0.0, 0.0, d], [x, 0.0, 200.0], model, itinerary=_head(d),
                 requested={"travel_times", "rays", "sensitivities"})
    expected = x / v2 + (d - 200.0) * np.sqrt(1.0 / v1**2 - 1.0 / v2**2)
    np.testing.assert_allclose(one.travel_times[0], expected, rtol=1e-14)
    np.testing.assert_allclose(one.rays[0][-1], [x, 0.0, 200.0], rtol=0.0, atol=1e-9)
    assert one.sensitivities[0].valid

    both = _trace([0.0, 0.0, d], [x, 0.0, d], model, itinerary=_head(d))
    np.testing.assert_allclose(both.travel_times[0], x / v2, rtol=1e-15)

    # A fast layer above a slow one: two endpoints on the interface glide in the upper layer.
    inverted = pd.DataFrame({"Depth": [0.0, d], "Vp": [v2, v1], "Vs": [v2 / 2, v1 / 2]})
    first = _trace([0.0, 0.0, d], [x, 0.0, d], inverted, first_arrival=True,
                   requested={"travel_times", "branches"})
    np.testing.assert_allclose(first.travel_times[0], x / v2, rtol=1e-15)
    assert first.branches[0] == 1


def test_first_arrival_crossover_in_a_two_layer_model():
    """Direct wave before the crossover distance, head wave beyond it, exact times."""
    d, v1, v2 = 500.0, 2000.0, 4000.0
    model = _two_layer(v1, v2, d)
    crossover = 2.0 * d * np.sqrt((v2 + v1) / (v2 - v1))
    receivers = np.column_stack([
        crossover * np.array([0.5, 0.9, 0.999, 1.001, 1.1, 3.0]), np.zeros(6), np.zeros(6)
    ])

    result = _trace([0.0, 0.0, 0.0], receivers, model, first_arrival=True,
                    requested={"travel_times", "branches", "ray_parameters"})

    x = receivers[:, 0]
    direct = x / v1
    head = x / v2 + 2.0 * d * np.sqrt(1.0 / v1**2 - 1.0 / v2**2)
    np.testing.assert_allclose(result.travel_times, np.minimum(direct, head), rtol=1e-14)
    np.testing.assert_array_equal(result.branches, [-1, -1, -1, 1, 1, 1])
    np.testing.assert_allclose(result.ray_parameters[3:], 1.0 / v2, rtol=1e-15)
    np.testing.assert_allclose(head[3] - direct[3], (x[3] - crossover) * (1 / v2 - 1 / v1),
                               rtol=1e-6)


def test_first_arrival_in_a_half_space_with_a_fast_layer():
    """Above the fast layer the head wave runs along its top, below it along its base."""
    model = _fast_layer()
    pairs = [((800.0, 800.0, 1500.0), 1), ((1200.0, 1100.0, 1500.0), 2),
             ((850.0, 600.0, 800.0), 1), ((500.0, 300.0, 1500.0), -1),
             ((950.0, 400.0, 1500.0), -1), ((1500.0, 1000.0, 1500.0), -1)]
    for (z_s, z_r, x), branch in pairs:
        result = _trace([0.0, 0.0, z_s], [x, 0.0, z_r], model, first_arrival=True,
                        requested={"travel_times", "branches"})
        direct = _trace([0.0, 0.0, z_s], [x, 0.0, z_r], model, requested={"travel_times"})
        heads = _closed_form_head_times(model, z_s, z_r, x, "P")
        expected = min([direct.travel_times[0], *heads.values()])
        np.testing.assert_allclose(result.travel_times[0], expected, rtol=1e-14)
        assert result.branches[0] == branch


def test_first_arrival_on_random_models():
    """The first arrival is the earliest of the direct wave and the exact head waves."""
    rng = np.random.default_rng(2026)
    phases = ["P", "SV", "SH"]
    n_head_first = 0
    for _ in range(40):
        n = int(rng.integers(2, 8))
        tops = np.concatenate([[0.0], np.cumsum(rng.uniform(50.0, 500.0, n))[:-1]])
        vp = rng.uniform(1500.0, 6000.0, n)
        model = pd.DataFrame({"Depth": tops, "Vp": vp, "Vs": vp / rng.uniform(1.6, 2.0, n)})
        sources = np.column_stack([rng.uniform(-300, 300, 3), rng.uniform(-300, 300, 3),
                                   rng.uniform(0.0, tops[-1] + 300.0, 3)])
        receivers = np.column_stack([rng.uniform(-2000, 2000, 4), rng.uniform(-2000, 2000, 4),
                                     rng.uniform(0.0, tops[-1] + 300.0, 4)])
        first = _trace(sources, receivers, model, source_phase=phases, first_arrival=True,
                       requested={"travel_times", "branches"})
        direct = _trace(sources, receivers, model, source_phase=phases,
                        requested={"travel_times"})
        for phase in phases:
            k = 0
            for source in sources:
                for receiver in receivers:
                    x = np.hypot(*(receiver[:2] - source[:2]))
                    heads = _closed_form_head_times(model, source[2], receiver[2], x, phase)
                    t_direct = direct[phase].travel_times[k]
                    best_row = min(heads, key=heads.get) if heads else -1
                    t_head = heads.get(best_row, np.inf)
                    np.testing.assert_allclose(first[phase].travel_times[k],
                                               min(t_direct, t_head), rtol=1e-12)
                    if abs(t_direct - t_head) > 1e-9:
                        assert first[phase].branches[k] == (best_row if t_head < t_direct else -1)
                    n_head_first += int(t_head < t_direct)
                    k += 1
    assert n_head_first > 50


def test_first_arrival_is_reciprocal():
    """Swapping source and receiver gives the same time and branch."""
    model = _fast_layer()
    rng = np.random.default_rng(3)
    points = np.column_stack([rng.uniform(-1500, 1500, 12), rng.uniform(-1500, 1500, 12),
                              rng.uniform(0.0, 1600.0, 12)])
    kw = dict(first_arrival=True, requested={"travel_times", "branches"})
    forward = _trace(points[:6], points[6:], model, **kw)
    backward = _trace(points[6:], points[:6], model, **kw)

    np.testing.assert_allclose(forward.travel_times,
                               backward.travel_times.reshape(6, 6).T.ravel(), rtol=1e-13)
    np.testing.assert_array_equal(forward.branches, backward.branches.reshape(6, 6).T.ravel())
    assert np.any(forward.branches >= 0)


def test_first_arrival_parallel_matches_sequential():
    """Tiles of the parallel path reproduce the sequential first arrivals exactly."""
    model = _fast_layer()
    rng = np.random.default_rng(5)
    sources = np.column_stack([rng.uniform(-500, 500, 4), np.zeros(4), rng.uniform(0, 1600, 4)])
    receivers = np.column_stack([rng.uniform(-3000, 3000, 7), rng.uniform(-300, 300, 7),
                                 rng.uniform(0, 1600, 7)])
    kw = dict(source_phase=["P", "SV"], first_arrival=True, requested=ALL_OUTPUTS)
    expected = _trace(sources, receivers, model, **kw)
    actual = _trace(sources, receivers, model, n_jobs=2, backend="threading",
                    sequential_limit=0, rays_per_chunk=5, **kw)

    for phase in expected:
        for name in ("travel_times", "ray_parameters", "tstar", "branches",
                     "doffset_dray_parameter", "endpoint_cosines", "wavefront_curvatures"):
            np.testing.assert_array_equal(getattr(actual[phase], name),
                                          getattr(expected[phase], name))
        for ray, expected_ray in zip(actual[phase].rays, expected[phase].rays):
            np.testing.assert_array_equal(ray, expected_ray)
        assert np.any(expected[phase].branches >= 0)


@pytest.mark.parametrize("mode", [{"first_arrival": True}, {"itinerary": _head(1000.0)}])
@pytest.mark.parametrize("v_above, v_below, z_src, z_rcv, row", [
    (2000.0, 3000.0, 200.0, 0.0, 2),        # endpoints above the interface
    (5000.0, 3000.0, 1200.0, 1100.0, 1),    # endpoints below it
    (2000.0, 3000.0, 1000.0, 0.0, 2),       # source on it
])
def test_layer_without_thickness_carries_no_head_wave(v_above, v_below, z_src, z_rcv, row, mode):
    """A repeated depth row changes no output, however fast its layer is."""
    def model(depths, vp):
        vp = np.array(vp)
        return pd.DataFrame({"Depth": depths, "Vp": vp, "Vs": vp / 1.8, "Rho": vp / 2.0,
                             "Qp": vp / 20.0, "Qs": vp / 40.0})

    def trace(depths, vp):
        return _trace([0.0, 0.0, z_src], [9000.0, 0.0, z_rcv], model(depths, vp),
                      requested=ALL_OUTPUTS, **mode)

    expected = trace([0.0, 1000.0], [v_above, v_below])
    result = trace([0.0, 1000.0, 1000.0], [v_above, 6000.0, v_below])

    assert expected.branches[0] == 1
    assert result.branches[0] == row
    for name in ("travel_times", "ray_parameters", "tstar", "endpoint_cosines",
                 "wavefront_curvatures"):
        np.testing.assert_allclose(
            getattr(result, name), getattr(expected, name), rtol=1e-14, err_msg=name
        )
    np.testing.assert_allclose(result.rays[0], expected.rays[0], rtol=0.0, atol=1e-9)
    actual, reference = result.sensitivities[0], expected.sensitivities[0]
    for name in ("dtravel_time_dvp", "dray_parameter_dvp", "dtravel_time_dsource",
                 "dtravel_time_dreceiver"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(reference, name), rtol=1e-13, atol=1e-18, err_msg=name
        )
    np.testing.assert_allclose(
        actual.dtravel_time_dinterface_depths[actual.interface_indices == row],
        reference.dtravel_time_dinterface_depths, rtol=1e-13,
    )


@pytest.mark.parametrize("vs, z_src, z_rcv, row", [
    ([0.0, 1200.0, 2900.0], 500.0, 300.0, 2),      # fluid layer above the endpoints
    ([800.0, 0.0, 2900.0], 50.0, 30.0, -1),        # between them and the fast layer
])
def test_first_arrival_of_s_waves_with_a_fluid_layer(vs, z_src, z_rcv, row):
    """No S head wave runs in or crosses a fluid layer, and no warning is raised."""
    model = pd.DataFrame({"Depth": [0.0, 100.0, 1000.0], "Vp": [1500.0, 2500.0, 5000.0],
                          "Vs": vs})
    x = 9000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _trace([0.0, 0.0, z_src], [x, 0.0, z_rcv], model, source_phase="S",
                        first_arrival=True, requested={"travel_times", "branches"})
    expected = (
        np.hypot(x, z_src - z_rcv) / vs[0] if row < 0
        else _closed_form_head_times(model, z_src, z_rcv, x, "SV")[row]
    )
    assert result.branches[0] == row
    assert result.travel_times[0] == pytest.approx(expected, rel=1e-12)


def test_head_waves_in_a_model_with_thousands_of_layers():
    """The candidate interfaces are summed in blocks, which keeps the memory small."""
    n_layers = 3000
    vp = np.sort(np.random.default_rng(24).uniform(1500.0, 6000.0, n_layers))
    model = pd.DataFrame({"Depth": 2.0 * np.arange(n_layers), "Vp": vp, "Vs": vp / 1.8})
    tracemalloc.start()
    times, _ = laytracer.solver._head_wave_times(model["Depth"], vp, 1.0, 0.0, 20000.0)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    expected = _closed_form_head_times(model, 1.0, 0.0, 20000.0, "P")
    assert len(expected) > 1000
    np.testing.assert_array_equal(1 + np.flatnonzero(np.isfinite(times)), list(expected))
    np.testing.assert_allclose(times[np.isfinite(times)], list(expected.values()), rtol=1e-12)
    assert peak < 50e6


def test_branches_without_first_arrival():
    """A ray that is not a head wave has branch -1."""
    result = _trace([0.0, 0.0, 100.0], [[3000.0, 0.0, 0.0], [10.0, 0.0, 50.0]], _two_layer(),
                    requested={"travel_times", "branches"})
    np.testing.assert_array_equal(result.branches, [-1, -1])


def _model_with_layers():
    return pd.DataFrame({
        "Depth": [0.0, 200.0, 450.0, 700.0],
        "Vp": [1800.0, 2400.0, 3000.0, 5200.0],
        "Vs": [900.0, 1300.0, 1700.0, 2900.0],
    })


@pytest.mark.parametrize("phase", ["P", "SV"])
def test_head_wave_sensitivities_match_central_differences(phase):
    """Velocity, interface-depth and endpoint derivatives agree with central differences."""
    model = _model_with_layers()
    source = np.array([20.0, -30.0, 120.0])
    receiver = np.array([2600.0, 900.0, 520.0])
    column = "Vp" if phase == "P" else "Vs"
    prefix = "vp" if phase == "P" else "vs"

    def trace(m=model, s=source, r=receiver):
        # The head wave runs along the deepest interface, wherever it is moved to.
        itinerary = _head(float(m["Depth"].iloc[3]), phase)
        return _trace(s, r, m, itinerary=itinerary, requested={"travel_times", "ray_parameters"})

    sensitivity = _trace(source, receiver, model, itinerary=_head(700.0, phase),
                         requested={"travel_times", "sensitivities"}).sensitivities[0]
    assert sensitivity.valid
    assert sensitivity.doffset_dray_parameter == np.inf

    def central(perturb, step):
        plus, minus = trace(**perturb(step)), trace(**perturb(-step))
        return ((plus.travel_times[0] - minus.travel_times[0]) / (2 * step),
                (plus.ray_parameters[0] - minus.ray_parameters[0]) / (2 * step))

    indices = getattr(sensitivity, f"{prefix}_layer_indices")
    np.testing.assert_array_equal(indices, [0, 1, 2, 3])
    for index, dtime, dparameter in zip(indices,
                                        getattr(sensitivity, f"dtravel_time_d{prefix}"),
                                        getattr(sensitivity, f"dray_parameter_d{prefix}")):
        def perturb(step, index=index):
            changed = model.copy()
            changed.loc[index, column] += step
            return {"m": changed}

        fd_time, fd_parameter = central(perturb, 1e-2)
        np.testing.assert_allclose(dtime, fd_time, rtol=1e-6)
        np.testing.assert_allclose(dparameter, fd_parameter, rtol=1e-6, atol=1e-18)

    np.testing.assert_array_equal(sensitivity.interface_indices, [1, 2, 3])
    for row, dtime in zip(sensitivity.interface_indices,
                          sensitivity.dtravel_time_dinterface_depths):
        def perturb(step, row=row):
            changed = model.copy()
            changed.loc[row, "Depth"] += step
            return {"m": changed}

        fd_time, _ = central(perturb, 1e-2)
        np.testing.assert_allclose(dtime, fd_time, rtol=1e-6)
    np.testing.assert_array_equal(sensitivity.dray_parameter_dinterface_depths, 0.0)

    for name, point in (("source", source), ("receiver", receiver)):
        for axis in range(3):
            def perturb(step, name=name, point=point, axis=axis):
                moved = point.copy()
                moved[axis] += step
                return {"s": moved} if name == "source" else {"r": moved}

            fd_time, _ = central(perturb, 1e-2)
            np.testing.assert_allclose(
                getattr(sensitivity, f"dtravel_time_d{name}")[axis], fd_time, rtol=1e-6,
                atol=1e-12,
            )
        np.testing.assert_array_equal(getattr(sensitivity, f"dray_parameter_d{name}"), 0.0)


def test_head_wave_validation():
    """An itinerary has one head wave, on an interior interface, and no reflection."""
    model = _two_layer()
    head = laytracer.Interaction(500.0, "head", "P")
    for other in (head, laytracer.Interaction(500.0, "reflect", "P")):
        with pytest.raises(ValueError, match="one head wave and no reflections"):
            laytracer.RayItinerary("P", [head, other])
    for kind in ("reflect", "transmit"):
        with pytest.raises(ValueError, match="applies only to a head wave"):
            laytracer.Interaction(500.0, kind, "P", interface_phase="P")
    for source_phase, phase, interface_phase in (
        ("P", "P", "SH"), ("P", "SH", None), ("SH", "SH", "SV"), ("SH", "P", "SH"),
    ):
        itinerary = laytracer.RayItinerary(source_phase, [
            laytracer.Interaction(500.0, "head", phase, interface_phase=interface_phase),
        ])
        with pytest.raises(ValueError, match="SH"):
            _trace([0.0, 0.0, 100.0], [3000.0, 0.0, 100.0], model, itinerary=itinerary)
    with pytest.raises(ValueError, match="Invalid head-wave depth"):
        _trace([0.0, 0.0, 100.0], [3000.0, 0.0, 100.0], model, itinerary=_head(0.0))
    with pytest.raises(ValueError, match="Invalid head-wave depth"):
        _trace([0.0, 0.0, 100.0], [3000.0, 0.0, 100.0], model, itinerary=_head(600.0))
    for extra in ({"itinerary": _head(500.0)}, {"reflection": [(500.0, "P")]},
                  {"refraction": [(500.0, "P")]}):
        with pytest.raises(ValueError, match="first_arrival cannot be combined"):
            _trace([0.0, 0.0, 100.0], [3000.0, 0.0, 100.0], model, first_arrival=True, **extra)
    with pytest.raises(ValueError, match="head-wave itineraries"):
        laytracer.TravelTimeApproximator.fit(
            [[0.0, 0.0, 100.0]], [[3000.0, 0.0, 100.0]], model, source_max_distance=None,
            receiver_max_distance=None, itinerary=_head(500.0), verbose=False,
        )


@pytest.mark.parametrize("end", ["source", "receiver"])
def test_head_wave_with_an_endpoint_on_another_interface(end):
    """That interface moves the leg of the other endpoint only."""
    model = _model_with_layers()
    row = 1
    depth = model["Depth"][row]
    points = {"source": [0.0, 0.0, 0.0], "receiver": [9000.0, 0.0, 0.0]}
    points[end][2] = depth
    itinerary = _head(model["Depth"].iloc[-1])

    def trace(m):
        return _trace(points["source"], points["receiver"], m, itinerary=itinerary,
                      requested={"travel_times", "sensitivities"})

    result = trace(model)
    record = result.sensitivities[0]
    moved = model.copy()
    moved.loc[row, "Depth"] -= 0.01          # the endpoint stays below the interface
    expected = (result.travel_times[0] - trace(moved).travel_times[0]) / 0.01
    derivative = dict(zip(record.interface_indices, record.dtravel_time_dinterface_depths))[row]
    assert derivative == pytest.approx(expected, rel=1e-6)


def test_first_s_arrival_is_a_head_wave_above_a_fluid():
    """Endpoints on the bottom of the solid have no direct S wave in the fluid below."""
    model = pd.DataFrame({
        "Depth": [0.0, 500.0], "Vp": [2500.0, 1500.0], "Vs": [1200.0, 0.0],
    })
    with np.errstate(all="raise"):
        result = _trace([0.0, 0.0, 500.0], [1200.0, 0.0, 500.0], model, source_phase="SV",
                        first_arrival=True, requested={"travel_times", "branches"})
    assert result.travel_times[0] == pytest.approx(1.0)
    assert result.branches[0] == 1
