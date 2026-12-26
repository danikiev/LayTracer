r"""Tests of dX/dp, the endpoint cosines and the wavefront curvatures against exact answers.

The references are closed forms, the homogeneous model, and central differences of
LayTracer's own travel times: along the offset, d2T/dX2 = c_e^2 kappa_in / v_e, and
across the ray plane, d2T/dy2 = kappa_out / v_e, at either endpoint e.
"""

import numpy as np
import pandas as pd
import pytest

import laytracer

WAVEFRONT = {"doffset_dray_parameter", "endpoint_cosines", "wavefront_curvatures"}
ALL_OUTPUTS = set(laytracer.api.TRACE_OUTPUTS)
EXACT = dict(tol=1e-12, max_iter=50)


def _trace(source, receiver, model, **kw):
    kw.setdefault("verbose", False)
    kw.setdefault("requested", {"travel_times"} | WAVEFRONT)
    return laytracer.trace_rays(source, receiver, model, **kw)


def _layered():
    """Three layers over a half-space."""
    return pd.DataFrame({
        "Depth": [0.0, 400.0, 1000.0, 1600.0],
        "Vp": [2000.0, 3000.0, 4500.0, 5200.0],
        "Vs": [1100.0, 1700.0, 2600.0, 3000.0],
        "Rho": [2000.0, 2200.0, 2500.0, 2700.0],
        "Qp": [100.0, 200.0, 400.0, 500.0],
        "Qs": [50.0, 100.0, 200.0, 250.0],
    })


def _homogeneous(n_layers):
    """3000 m/s everywhere, as one layer or as layers of equal velocity."""
    depths = [0.0, 200.0, 450.0, 900.0][:n_layers]
    return pd.DataFrame({"Depth": depths, "Vp": [3000.0] * n_layers, "Vs": [1700.0] * n_layers})


@pytest.mark.parametrize("n_layers", [1, 4])
@pytest.mark.parametrize("dz", [-900.0, 700.0, 0.0])
def test_homogeneous_curvatures_equal_one_over_distance(n_layers, dz):
    """Both curvatures equal 1/R at both endpoints, from p = 0 to grazing incidence."""
    source = np.array([0.0, 0.0, 1000.0])
    offsets = np.array([0.0, 1e-3, 10.0, 1000.0, 2e4, 1e6, 1e8])
    if dz == 0.0:
        offsets = offsets[1:]  # coincident endpoints have no wavefront
    receivers = np.column_stack([offsets, np.zeros_like(offsets),
                                 np.full_like(offsets, 1000.0 + dz)])

    result = _trace(source, receivers, _homogeneous(n_layers), **EXACT)

    # The distance from the coordinates as stored, so that 1000 + dz is not rounded away.
    distance = np.hypot(offsets, receivers[:, 2] - source[2])
    expected = np.broadcast_to((1.0 / distance)[:, None, None], (len(offsets), 2, 2))
    np.testing.assert_allclose(result.wavefront_curvatures, expected, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(result.endpoint_cosines[:, 0], result.endpoint_cosines[:, 1],
                               rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(result.endpoint_cosines[:, 0], np.abs(dz) / distance,
                               rtol=1e-12, atol=0.0)
    if dz == 0.0:
        # A horizontal ray within one layer: X_p is infinite and the cosines are zero.
        assert np.all(np.isinf(result.doffset_dray_parameter))
        assert np.all(result.endpoint_cosines == 0.0)
    else:
        # A straight ray: X_p = v R / c^2.
        np.testing.assert_allclose(result.doffset_dray_parameter,
                                   3000.0 * distance**3 / dz**2, rtol=1e-12, atol=0.0)


def test_vertical_ray_limits():
    """At p = 0, X_p = sum(h v) and both curvatures equal v_e / X_p; small offsets approach it."""
    model = _layered()
    source = np.array([0.0, 0.0, 1300.0])
    receivers = np.array([[0.0, 0.0, 100.0], [1e-2, 0.0, 100.0]])
    for phase, column in (("P", "Vp"), ("SV", "Vs")):
        v = model[column].to_numpy()
        legs = np.array([300.0, 600.0, 300.0])  # 1300 -> 1000 -> 400 -> 100 m
        x_p = float(np.sum(legs * v[[2, 1, 0]]))

        result = _trace(source, receivers, model, source_phase=phase, **EXACT)

        np.testing.assert_allclose(result.doffset_dray_parameter[0], x_p, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(result.doffset_dray_parameter[1], x_p, rtol=1e-8, atol=0.0)
        np.testing.assert_array_equal(result.endpoint_cosines[0], [1.0, 1.0])
        expected = np.array([[v[2], v[2]], [v[0], v[0]]]) / x_p
        np.testing.assert_allclose(result.wavefront_curvatures[0], expected, rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(result.wavefront_curvatures[1], expected, rtol=1e-8, atol=0.0)


_I = laytracer.Interaction
FD_CASES = {
    # name: (source depth, receiver depth, offset, phase, interactions, v at source, v at receiver)
    "direct P": (1200.0, 100.0, 800.0, "P", None, 4500.0, 2000.0),
    "direct SV": (1200.0, 100.0, 800.0, "SV", None, 2600.0, 1100.0),
    "direct SH": (300.0, 1300.0, 900.0, "SH", None, 1100.0, 2600.0),
    "reflected PP": (50.0, 300.0, 2500.0, "P", [_I(1600.0, "reflect", "P")], 2000.0, 2000.0),
    "reflected PS": (50.0, 300.0, 1200.0, "P", [_I(1000.0, "reflect", "SV")], 2000.0, 1100.0),
    "transmitted PS": (1400.0, 100.0, 600.0, "P", [_I(1000.0, "transmit", "SV")], 4500.0, 1100.0),
}


def _phase_kw(phase, interactions):
    if interactions:
        return {"itinerary": laytracer.RayItinerary(phase, interactions)}
    return {"source_phase": phase}


@pytest.mark.parametrize("name", list(FD_CASES))
def test_curvatures_match_central_differences(name):
    """Both curvatures at both endpoints agree with central differences of the travel times."""
    z_s, z_r, x, phase, interactions, v_s, v_r = FD_CASES[name]
    model = _layered()
    source = np.array([0.0, 0.0, z_s])
    receiver = np.array([x, 0.0, z_r])
    kw = dict(_phase_kw(phase, interactions), **EXACT)

    result = _trace(source, receiver, model, **kw)
    (kin_s, kout_s), (kin_r, kout_r) = result.wavefront_curvatures[0]
    c_s, c_r = result.endpoint_cosines[0]

    step = 0.5
    moves = np.array([[step, 0, 0], [-step, 0, 0], [0, step, 0], [0, -step, 0]])
    times = {"t0": _trace(source, receiver, model, requested={"travel_times"},
                          **kw).travel_times[0]}
    times["receiver"] = _trace(source, receiver + moves, model, requested={"travel_times"},
                               **kw).travel_times
    times["source"] = _trace(source + moves, receiver, model, requested={"travel_times"},
                             **kw).travel_times

    def second(t):
        return (t[0] - 2 * times["t0"] + t[1]) / step**2, (t[2] - 2 * times["t0"] + t[3]) / step**2

    along_r, across_r = second(times["receiver"])
    along_s, across_s = second(times["source"])
    np.testing.assert_allclose(along_r, c_r**2 * kin_r / v_r, rtol=1e-6)
    np.testing.assert_allclose(across_r, kout_r / v_r, rtol=1e-6)
    np.testing.assert_allclose(along_s, c_s**2 * kin_s / v_s, rtol=1e-6)
    np.testing.assert_allclose(across_s, kout_s / v_s, rtol=1e-6)


def _sensitivity_cases():
    """Direct, reflected and converted rays of FD_CASES and random direct rays."""
    rng = np.random.default_rng(26)
    cases = [(np.array([0.0, 0.0, z_s]), np.array([x, 0.0, z_r]), _phase_kw(phase, inter))
             for z_s, z_r, x, phase, inter, _, _ in FD_CASES.values()]
    for _ in range(12):
        source = np.array([rng.uniform(-500, 500), rng.uniform(-500, 500), rng.uniform(0, 2000)])
        receiver = np.array([rng.uniform(-4000, 4000), rng.uniform(-4000, 4000),
                             rng.uniform(0, 2000)])
        cases.append((source, receiver, {"source_phase": str(rng.choice(["P", "SV", "SH"]))}))
    return cases


def test_offset_derivative_and_spreading_identity():
    """X_p equals the sensitivity's X_p, and spreading^2 = X X_p c_s c_r / p."""
    requested = {"travel_times", "ray_parameters", "spreading", "sensitivities"} | WAVEFRONT
    for source, receiver, kw in _sensitivity_cases():
        result = _trace(source, receiver, _layered(), requested=requested, **kw)
        x = np.hypot(*(receiver - source)[:2])
        x_p = result.doffset_dray_parameter[0]

        np.testing.assert_allclose(x_p, result.sensitivities[0].doffset_dray_parameter,
                                   rtol=1e-12, atol=0.0)
        np.testing.assert_allclose(
            result.spreading[0] ** 2,
            x * x_p * np.prod(result.endpoint_cosines[0]) / result.ray_parameters[0],
            rtol=1e-12, atol=0.0,
        )


def test_cosines_match_the_endpoint_time_gradient():
    """The vertical slowness c_e / v_e equals the depth derivative of the travel time."""
    requested = {"travel_times", "ray_parameters", "sensitivities"} | WAVEFRONT
    for source, receiver, kw in _sensitivity_cases():
        result = _trace(source, receiver, _layered(), requested=requested, **kw)
        sensitivity = result.sensitivities[0]
        x = np.hypot(*(receiver - source)[:2])
        # v_e = kappa_out X / p at each endpoint.
        velocities = result.wavefront_curvatures[0, :, 1] * x / result.ray_parameters[0]
        slowness = result.endpoint_cosines[0] / velocities
        gradients = [sensitivity.dtravel_time_dsource[2], sensitivity.dtravel_time_dreceiver[2]]
        np.testing.assert_allclose(slowness, np.abs(gradients), rtol=1e-12, atol=0.0)


def test_reciprocity_swaps_the_endpoints():
    """Swapping source and receiver swaps the two endpoints of both outputs."""
    model = _layered()
    rng = np.random.default_rng(3)
    pairs = [(np.array([rng.uniform(-800, 800), rng.uniform(-800, 800), rng.uniform(0, 2000)]),
              np.array([rng.uniform(-4000, 4000), rng.uniform(-4000, 4000), rng.uniform(0, 2000)]),
              {"source_phase": phase}, {"source_phase": phase})
             for phase in ("P", "SV", "SH", "P", "SV")]
    # A converted reflection and its reverse.
    pairs.append((np.array([0.0, 0.0, 50.0]), np.array([1200.0, 300.0, 300.0]),
                  _phase_kw("P", [_I(1000.0, "reflect", "SV")]),
                  _phase_kw("SV", [_I(1000.0, "reflect", "P")])))
    for source, receiver, forward_kw, reverse_kw in pairs:
        forward = _trace(source, receiver, model, **forward_kw, **EXACT)
        reverse = _trace(receiver, source, model, **reverse_kw, **EXACT)

        np.testing.assert_allclose(reverse.doffset_dray_parameter,
                                   forward.doffset_dray_parameter, rtol=1e-12)
        np.testing.assert_allclose(reverse.endpoint_cosines[0],
                                   forward.endpoint_cosines[0, ::-1], rtol=1e-12)
        np.testing.assert_allclose(reverse.wavefront_curvatures[0],
                                   forward.wavefront_curvatures[0, ::-1], rtol=1e-12)


def test_head_wave_has_a_conical_front():
    """A head wave: X_p is infinite, kappa_in = 0, kappa_out = p v_e / X, critical cosines."""
    model = pd.DataFrame({"Depth": [0.0, 300.0, 500.0], "Vp": [1500.0, 2000.0, 4000.0],
                          "Vs": [800.0, 1100.0, 2200.0]})
    itinerary = laytracer.RayItinerary("P", [_I(500.0, "head", "P")])
    source = np.array([0.0, 0.0, 100.0])
    # Receivers in the top layer, in the layer above the interface and on the interface.
    receivers = np.array([[4000.0, 0.0, 50.0], [4000.0, 0.0, 400.0], [4000.0, 0.0, 500.0]])

    result = _trace(source, receivers, model, itinerary=itinerary,
                    requested={"travel_times", "ray_parameters", "sensitivities"} | WAVEFRONT)

    v_n = 4000.0
    v_r = np.array([1500.0, 2000.0, 2000.0])  # on the interface: the layer above it
    assert np.all(np.isinf(result.doffset_dray_parameter))
    np.testing.assert_allclose(result.endpoint_cosines[:, 0], np.sqrt(1.0 - (1500.0 / v_n) ** 2),
                               rtol=1e-15)
    np.testing.assert_allclose(result.endpoint_cosines[:, 1], np.sqrt(1.0 - (v_r / v_n) ** 2),
                               rtol=1e-15)
    assert np.all(result.wavefront_curvatures[:, :, 0] == 0.0)
    np.testing.assert_allclose(result.wavefront_curvatures[:, 0, 1], 1500.0 / (v_n * 4000.0),
                               rtol=1e-15)
    np.testing.assert_allclose(result.wavefront_curvatures[:, 1, 1], v_r / (v_n * 4000.0),
                               rtol=1e-15)
    for k, sensitivity in enumerate(result.sensitivities):
        assert sensitivity.doffset_dray_parameter == result.doffset_dray_parameter[k]
        np.testing.assert_allclose(abs(sensitivity.dtravel_time_dreceiver[2]),
                                   result.endpoint_cosines[k, 1] / v_r[k], rtol=1e-12)

    # The travel time is linear in X and has d2T/dy2 = kappa_out / v_e across the ray plane.
    step = 0.5
    moves = np.array([[step, 0, 0], [-step, 0, 0], [0, step, 0], [0, -step, 0]])
    receiver = receivers[0]
    t0 = _trace(source, receiver, model, itinerary=itinerary).travel_times[0]
    t = _trace(source, receiver + moves, model, itinerary=itinerary).travel_times
    np.testing.assert_allclose((t[0] - 2 * t0 + t[1]) / step**2, 0.0, atol=1e-13)
    np.testing.assert_allclose((t[2] - 2 * t0 + t[3]) / step**2,
                               result.wavefront_curvatures[0, 1, 1] / 1500.0, rtol=1e-6)


@pytest.mark.parametrize("phases, z_s", [
    ("P-P-P", 300.0), ("P-P-SV", 300.0), ("SV-P-P", 1400.0),
])
def test_head_wave_front_is_curved_in_a_gradient_layer(phases, z_s):
    """With one p for all rays, T = p X + tau(z), and kappa_in = p^2 v^3 d2T/dz2."""
    model = pd.DataFrame({"Depth": [0.0, 1000.0], "Vp": [2000.0, 5000.0],
                          "Vs": [1000.0, 2800.0], "dVp_dz": [0.8, 0.0], "dVs_dz": [0.4, 0.3]})
    incoming, along, outgoing = phases.split("-")
    itinerary = laytracer.RayItinerary(incoming, [_I(1000.0, "head", outgoing, along)])
    ends = np.array([[0.0, 0.0, z_s], [6000.0, 0.0, 200.0]])
    curvatures = _trace(*ends, model, itinerary=itinerary).wavefront_curvatures[0]
    step = 2.0
    for end, phase in enumerate((incoming, outgoing)):
        layer = int(ends[end, 2] > 1000.0)
        v = model["Vp" if phase == "P" else "Vs"][layer]
        v += model["dVp_dz" if phase == "P" else "dVs_dz"][layer] * (
            ends[end, 2] - model["Depth"][layer])
        times = []
        for dz in (-step, 0.0, step):
            moved = ends.copy()
            moved[end, 2] += dz
            times.append(_trace(*moved, model, itinerary=itinerary).travel_times[0])
        second = (times[0] - 2.0 * times[1] + times[2]) / step**2
        np.testing.assert_allclose(curvatures[end, 0], v**3 * second / 5000.0**2, rtol=1e-6)
        np.testing.assert_allclose(curvatures[end, 1], v / (5000.0 * 6000.0), rtol=1e-14)


def test_special_rays():
    """A missing head wave and coincident endpoints give NaN; first arrivals follow the branch."""
    model = pd.DataFrame({"Depth": [0.0, 500.0], "Vp": [2000.0, 4000.0], "Vs": [1100.0, 2200.0]})
    source = np.array([0.0, 0.0, 100.0])
    missing = _trace(source, [100.0, 0.0, 200.0], model,
                     itinerary=laytracer.RayItinerary("P", [_I(500.0, "head", "P")]))
    coincident = _trace(source, source, model)
    for result in (missing, coincident):
        assert np.isnan(result.doffset_dray_parameter[0])
        assert np.all(np.isnan(result.endpoint_cosines[0]))
        assert np.all(np.isnan(result.wavefront_curvatures[0]))

    receivers = np.array([[500.0, 0.0, 200.0], [3000.0, 0.0, 200.0]])
    first = _trace(source, receivers, model, first_arrival=True,
                   requested={"travel_times", "branches"} | WAVEFRONT)
    direct = _trace(source, receivers[0], model)
    head = _trace(source, receivers[1], model,
                  itinerary=laytracer.RayItinerary("P", [_I(500.0, "head", "P")]))
    np.testing.assert_array_equal(first.branches, [-1, 1])
    for name in WAVEFRONT:
        np.testing.assert_array_equal(getattr(first, name)[0], getattr(direct, name)[0])
        np.testing.assert_array_equal(getattr(first, name)[1], getattr(head, name)[0])


@pytest.mark.parametrize("kw", [
    dict(source_phase=["P", "SV", "SH"]),
    dict(itinerary=laytracer.RayItinerary("P", [_I(1000.0, "transmit", "SV"),
                                                _I(1600.0, "reflect", "SV")])),
    dict(source_phase=["P", "SV"], first_arrival=True),
], ids=["direct", "itinerary", "first_arrival"])
def test_other_outputs_do_not_change(kw):
    """Requesting the new outputs leaves every other output bit-identical."""
    model = _layered()
    rng = np.random.default_rng(11)
    sources = np.column_stack([rng.uniform(-500, 500, 3), rng.uniform(-500, 500, 3),
                               rng.uniform(0, 900, 3)])
    receivers = np.column_stack([rng.uniform(-3000, 3000, 5), rng.uniform(-3000, 3000, 5),
                                 rng.uniform(0, 900, 5)])
    with_new = _trace(sources, receivers, model, requested=ALL_OUTPUTS, **kw)
    without = _trace(sources, receivers, model, requested=ALL_OUTPUTS - WAVEFRONT, **kw)
    if not isinstance(with_new, dict):
        with_new, without = {"": with_new}, {"": without}

    for phase, result in without.items():
        for name in ("travel_times", "ray_parameters", "tstar", "spreading", "trans_product",
                     "complex_coefficient_product", "branches"):
            np.testing.assert_array_equal(getattr(with_new[phase], name), getattr(result, name))
        for ray, expected in zip(with_new[phase].rays, result.rays):
            np.testing.assert_array_equal(ray, expected)
        for name in WAVEFRONT:
            assert getattr(result, name) is None


def test_solve_outputs():
    """solve() returns the outputs for requested names and for the boolean flags alike."""
    h = np.array([300.0, 600.0, 300.0])
    v = np.array([4500.0, 3000.0, 2000.0])
    segment = {"h": h, "v": v, "qp": np.full(3, 100.0), "phase": "P",
               "start_z": 1300.0, "end_z": 100.0}
    names = {"travel_times", "ray_parameters"} | WAVEFRONT
    for x in (0.0, 800.0):
        by_name = laytracer.solve(h, v, [segment], [], x, 1300.0, 100.0, requested=names, **EXACT)
        by_flag = laytracer.solve(h, v, [segment], [], x, 1300.0, 100.0, **EXACT,
                                  need_doffset_dray_parameter=True, need_endpoint_cosines=True,
                                  need_wavefront_curvatures=True)
        assert by_name.endpoint_cosines.shape == (2,)
        assert by_name.wavefront_curvatures.shape == (2, 2)
        for name in WAVEFRONT:
            np.testing.assert_array_equal(getattr(by_name, name), getattr(by_flag, name))
        plain = laytracer.solve(h, v, [segment], [], x, 1300.0, 100.0, **EXACT)
        for name in WAVEFRONT:
            assert getattr(plain, name) is None
