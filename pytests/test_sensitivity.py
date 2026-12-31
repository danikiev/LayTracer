"""Analytic fixed-topology sensitivity tests."""

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

import laytracer


def _trace(source, receiver, model, **kwargs):
    return laytracer.trace_rays(
        source,
        receiver,
        model,
        tol=1e-11,
        max_iter=50,
        verbose=False,
        **kwargs,
    )


def test_homogeneous_velocity_and_endpoint_sensitivities():
    """The sparse operator reduces to straight-ray derivatives."""
    velocity = 2000.0
    model = pd.DataFrame({"Depth": [0.0], "Vp": [velocity], "Vs": [1000.0]})
    source = np.array([0.0, 50.0, 100.0])
    receiver = np.array([1000.0, 250.0, 500.0])
    delta = receiver - source
    distance = np.linalg.norm(delta)

    result = _trace(
        source,
        receiver,
        model,
        requested={"travel_times", "sensitivities", "diagnostics"},
    )
    sensitivity = result.sensitivities[0]

    assert result.ray_parameters is None
    assert result.diagnostics[0].converged
    assert sensitivity.valid
    np.testing.assert_array_equal(sensitivity.vp_layer_indices, [0])
    assert sensitivity.vs_layer_indices.size == 0
    assert sensitivity.dtravel_time_dvp[0] == pytest.approx(
        -distance / velocity**2, rel=1e-12
    )
    ray_parameter = np.hypot(delta[0], delta[1]) / (velocity * distance)
    assert sensitivity.dray_parameter_dvp[0] == pytest.approx(
        -ray_parameter / velocity, rel=1e-12
    )
    np.testing.assert_allclose(
        sensitivity.dtravel_time_dsource,
        -delta / (velocity * distance),
        rtol=1e-12,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        sensitivity.dtravel_time_dreceiver,
        delta / (velocity * distance),
        rtol=1e-12,
        atol=1e-15,
    )


def test_grazing_sensitivities_match_q_evaluation():
    """Leg cosines from q keep the sensitivities exact for a grazing ray."""
    model = pd.DataFrame({
        "Depth": [0.0, 1000.0, 2000.0],
        "Vp": [1500.0, 5000.0, 7000.0],
        "Vs": [857.0, 2857.0, 4000.0],
    })
    offset = 21000.0
    result = _trace(
        np.array([0.0, 0.0, 2000.1]),
        np.array([offset, 0.0, 0.0]),
        model,
        requested={"travel_times", "sensitivities"},
    )
    sensitivity = result.sensitivities[0]

    # Cancellation-free reference: solve X(q) = offset, cosines from q
    h = np.array([1000.0, 1000.0, 0.1])
    v = np.array([1500.0, 5000.0, 7000.0])
    lmd = v / v.max()
    s = 1.0 - lmd**2
    q = brentq(
        lambda q: np.sum(h * lmd * q / np.sqrt(1.0 + s * q * q)) - offset,
        0.0, 1e15, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500,
    )
    c = np.sqrt((1.0 + s * q * q) / (1.0 + q * q))
    assert q > 1e5

    assert sensitivity.valid
    k = list(sensitivity.vp_layer_indices).index(2)
    assert sensitivity.dtravel_time_dvp[k] == pytest.approx(
        -h[2] / (v[2] ** 2 * c[2]), rel=1e-11
    )
    assert abs(sensitivity.dtravel_time_dsource[2]) == pytest.approx(
        c[2] / v[2], rel=1e-11
    )


@pytest.mark.parametrize("end", ["source", "receiver"])
@pytest.mark.parametrize("phase", ["P", "SV"])
@pytest.mark.parametrize("beyond", [np.spacing(300.0), 5e-10])
def test_endpoint_a_rounding_error_beyond_an_interface(beyond, phase, end):
    """A leg too thin for the solver adds nothing to the derivatives either."""
    model = pd.DataFrame({
        "Depth": [0.0, 300.0], "Vp": [2000.0, 5000.0], "Vs": [1100.0, 2800.0],
    })

    def trace(depth):
        points = [np.array([0.0, 0.0, depth]), np.array([1000.0, 0.0, 0.0])]
        if end == "receiver":
            points.reverse()
        return _trace(*points, model, source_phase=phase,
                      requested={"travel_times", "sensitivities"}).sensitivities[0]

    on_interface, beyond_it = trace(300.0), trace(300.0 + beyond)
    assert beyond_it.valid
    for field in dataclasses.fields(on_interface):
        if field.name not in ("valid", "reason"):
            np.testing.assert_allclose(
                getattr(beyond_it, field.name), getattr(on_interface, field.name),
                rtol=1e-9, atol=1e-16, err_msg=field.name,
            )
    # The ray is a straight line in the upper layer: T = D / v
    velocity = 2000.0 if phase == "P" else 1100.0
    derivative = beyond_it.dtravel_time_dvp if phase == "P" else beyond_it.dtravel_time_dvs
    np.testing.assert_allclose(derivative, [-np.hypot(1000.0, 300.0) / velocity**2], rtol=1e-9)


@pytest.mark.parametrize("phase", ["P", "SV"])
@pytest.mark.parametrize("z_src, z_rcv", [
    (300.0, np.nextafter(300.0, 0.0)), (np.nextafter(300.0, 0.0), 300.0),
])
def test_horizontal_ray_between_both_sides_of_an_interface(z_src, z_rcv, phase):
    """Rounding puts one endpoint above the interface: the ray runs in the upper layer."""
    model = pd.DataFrame({
        "Depth": [0.0, 300.0], "Vp": [2000.0, 5000.0], "Vs": [1100.0, 2800.0],
    })
    result = _trace(np.array([0.0, 0.0, z_src]), np.array([1000.0, 0.0, z_rcv]), model,
                    source_phase=phase, requested={"travel_times", "sensitivities"})
    sensitivity = result.sensitivities[0]
    if phase == "P":
        velocity, layers = 2000.0, sensitivity.vp_layer_indices
        derivative = sensitivity.dtravel_time_dvp
    else:
        velocity, layers = 1100.0, sensitivity.vs_layer_indices
        derivative = sensitivity.dtravel_time_dvs
    assert sensitivity.valid
    np.testing.assert_allclose(result.travel_times, [1000.0 / velocity], rtol=1e-14)
    np.testing.assert_array_equal(layers, [0])
    np.testing.assert_allclose(derivative, [-1000.0 / velocity**2], rtol=1e-14)
    assert sensitivity.ray_parameter == pytest.approx(1.0 / velocity, rel=1e-14)
    np.testing.assert_allclose(
        sensitivity.dtravel_time_dreceiver, [1.0 / velocity, 0.0, 0.0], rtol=1e-14
    )


def test_mixed_reflection_sensitivities_match_finite_differences():
    """Repeated mixed-phase legs aggregate by physical model parameter."""
    model = pd.DataFrame({
        "Depth": [0.0, 1000.0, 2000.0],
        "Vp": [2000.0, 3000.0, 4000.0],
        "Vs": [1000.0, 1600.0, 2200.0],
    })
    source = np.array([0.0, 0.0, 100.0])
    receiver = np.array([1200.0, 300.0, 100.0])
    itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1000.0, "reflect", "SV")]
    )
    result = _trace(
        source,
        receiver,
        model,
        itinerary=itinerary,
        requested={"travel_times", "ray_parameters", "sensitivities"},
    )
    sensitivity = result.sensitivities[0]

    def finite_difference(column, step):
        plus = model.copy()
        minus = model.copy()
        plus.loc[0, column] += step
        minus.loc[0, column] -= step
        requested = {"travel_times", "ray_parameters"}
        result_plus = _trace(
            source, receiver, plus, itinerary=itinerary, requested=requested
        )
        result_minus = _trace(
            source, receiver, minus, itinerary=itinerary, requested=requested
        )
        return (
            (result_plus.travel_times[0] - result_minus.travel_times[0]) / (2 * step),
            (result_plus.ray_parameters[0] - result_minus.ray_parameters[0]) / (2 * step),
        )

    dtime_vp, dparameter_vp = finite_difference("Vp", 1e-2)
    dtime_vs, dparameter_vs = finite_difference("Vs", 1e-2)
    assert sensitivity.dtravel_time_dvp[0] == pytest.approx(dtime_vp, rel=1e-9)
    assert sensitivity.dray_parameter_dvp[0] == pytest.approx(dparameter_vp, rel=1e-9)
    assert sensitivity.dtravel_time_dvs[0] == pytest.approx(dtime_vs, rel=1e-9)
    assert sensitivity.dray_parameter_dvs[0] == pytest.approx(dparameter_vs, rel=1e-9)

    depth_step = 1e-2
    plus = model.copy()
    minus = model.copy()
    plus.loc[1, "Depth"] += depth_step
    minus.loc[1, "Depth"] -= depth_step
    plus_itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1000.0 + depth_step, "reflect", "SV")]
    )
    minus_itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1000.0 - depth_step, "reflect", "SV")]
    )
    requested = {"travel_times", "ray_parameters"}
    result_plus = _trace(
        source, receiver, plus, itinerary=plus_itinerary, requested=requested
    )
    result_minus = _trace(
        source, receiver, minus, itinerary=minus_itinerary, requested=requested
    )
    dtime_depth = (
        result_plus.travel_times[0] - result_minus.travel_times[0]
    ) / (2 * depth_step)
    dparameter_depth = (
        result_plus.ray_parameters[0] - result_minus.ray_parameters[0]
    ) / (2 * depth_step)

    np.testing.assert_array_equal(sensitivity.interface_indices, [1])
    assert sensitivity.dtravel_time_dinterface_depths[0] == pytest.approx(
        dtime_depth, rel=1e-9
    )
    assert sensitivity.dray_parameter_dinterface_depths[0] == pytest.approx(
        dparameter_depth, rel=1e-9
    )


def test_chunked_sensitivities_keep_source_major_order():
    """Optional object outputs follow the legacy flattened ray order."""
    model = pd.DataFrame({"Depth": [0.0], "Vp": [2000.0], "Vs": [1000.0]})
    sources = np.array([[0.0, 0.0, 100.0], [100.0, 0.0, 100.0]])
    receivers = np.array([[300.0, 400.0, 100.0], [600.0, 800.0, 100.0]])
    result = _trace(
        sources,
        receivers,
        model,
        requested={"travel_times", "sensitivities", "diagnostics"},
        n_jobs=2,
        backend="threading",
        sequential_limit=0,
        rays_per_chunk=1,
    )

    assert len(result.sensitivities) == 4
    assert len(result.diagnostics) == 4
    for flat_index, sensitivity in enumerate(result.sensitivities):
        source_index = flat_index // len(receivers)
        receiver_index = flat_index % len(receivers)
        distance = np.linalg.norm(
            receivers[receiver_index] - sources[source_index]
        )
        assert sensitivity.dtravel_time_dvp[0] == pytest.approx(
            -distance / 2000.0**2, rel=1e-12
        )
        assert result.diagnostics[flat_index].converged


def _interface_shift(model, row, step, source, receiver, **kwargs):
    """Time change per metre if only the interface in *row* moves by *step*."""
    moved = model.copy()
    moved.loc[row, "Depth"] += step
    times = [
        _trace(source, receiver, m, requested={"travel_times"}, **kwargs).travel_times[0]
        for m in (model, moved)
    ]
    return (times[1] - times[0]) / step


THREE_LAYERS = pd.DataFrame({
    "Depth": [0.0, 1000.0, 2000.0],
    "Vp": [2000.0, 3000.0, 4000.0],
    "Vs": [1100.0, 1700.0, 2300.0],
})


@pytest.mark.parametrize("z_src, z_rcv, step", [
    (300.0, 1000.0, 0.01),       # the path ends above the interface at 1000 m
    (1700.0, 1000.0, -0.01),     # the path ends below it
    (1000.0, 300.0, 0.01),
    (300.0, 2000.0, 0.01),       # crosses the interface at 1000 m, ends on the one at 2000 m
])
def test_interface_at_the_depth_of_an_endpoint(z_src, z_rcv, step):
    """The end of the ray moves with the endpoint, not with the interface."""
    source, receiver = [0.0, 0.0, z_src], [400.0, 0.0, z_rcv]
    record = _trace(
        source, receiver, THREE_LAYERS, requested={"travel_times", "sensitivities"}
    ).sensitivities[0]
    derivatives = dict(zip(record.interface_indices, record.dtravel_time_dinterface_depths))
    for row in (1, 2):
        expected = _interface_shift(THREE_LAYERS, row, step, source, receiver)
        assert derivatives.get(row, 0.0) == pytest.approx(expected, rel=1e-4, abs=1e-12)


def test_rows_with_one_depth_share_the_derivative():
    """The derivatives of the rows at a repeated depth add up to that of moving them together."""
    def trace(depth):
        model = pd.DataFrame({
            "Depth": [0.0, depth, depth], "Vp": [2000.0, 2500.0, 3000.0],
            "Vs": [1100.0, 1400.0, 1700.0],
        })
        return _trace([0.0, 0.0, 300.0], [900.0, 0.0, 1700.0], model,
                      requested={"travel_times", "sensitivities"})

    change = laytracer.linearized_ray_change(
        trace(1000.0).sensitivities[0], delta_interface_depths=[0.0, 1.0, 1.0]
    )
    expected = 0.5 * (trace(1001.0).travel_times[0] - trace(999.0).travel_times[0])
    assert change.delta_travel_time == pytest.approx(expected, rel=1e-4)


def test_first_row_of_the_model_is_no_interface():
    """A ray across the top of the model has one leg in the first layer."""
    record = _trace(
        [0.0, 0.0, -200.0], [600.0, 0.0, 500.0], THREE_LAYERS,
        requested={"travel_times", "sensitivities"},
    ).sensitivities[0]
    assert record.interface_indices.size == 0
    assert record.dtravel_time_dvp[0] == pytest.approx(-np.hypot(600.0, 700.0) / 2000.0**2)


def test_linearized_ray_change_matches_manual_sparse_products():
    """The public helper applies all sparse derivative families correctly."""
    model = pd.DataFrame({
        "Depth": [0.0, 700.0, 1400.0],
        "Vp": [2600.0, 3400.0, 4300.0],
        "Vs": [1450.0, 1950.0, 2500.0],
    })
    source = np.array([0.0, 0.0, 100.0])
    receiver = np.array([1800.0, 0.0, 100.0])
    itinerary = laytracer.RayItinerary(
        "P", [laytracer.Interaction(1400.0, "reflect", "SV")]
    )
    traced = laytracer.trace_rays(
        source,
        receiver,
        model,
        itinerary=itinerary,
        requested={"travel_times", "sensitivities"},
        n_jobs=1,
        verbose=False,
    )
    sensitivity = traced.sensitivities[0]
    delta_vp = np.array([10.0, -20.0, 0.0])
    delta_vs = np.array([-5.0, 15.0, 0.0])
    delta_depth = np.array([0.0, 3.0, -4.0])
    delta_source = np.array([2.0, 0.0, -1.0])
    delta_receiver = np.array([-3.0, 0.0, 2.0])

    predicted = laytracer.linearized_ray_change(
        sensitivity,
        delta_vp=delta_vp,
        delta_vs=delta_vs,
        delta_interface_depths=delta_depth,
        delta_source=delta_source,
        delta_receiver=delta_receiver,
    )
    expected_time = (
        np.dot(sensitivity.dtravel_time_dvp, delta_vp[sensitivity.vp_layer_indices])
        + np.dot(sensitivity.dtravel_time_dvs, delta_vs[sensitivity.vs_layer_indices])
        + np.dot(
            sensitivity.dtravel_time_dinterface_depths,
            delta_depth[sensitivity.interface_indices],
        )
        + np.dot(sensitivity.dtravel_time_dsource, delta_source)
        + np.dot(sensitivity.dtravel_time_dreceiver, delta_receiver)
    )
    expected_parameter = (
        np.dot(sensitivity.dray_parameter_dvp, delta_vp[sensitivity.vp_layer_indices])
        + np.dot(sensitivity.dray_parameter_dvs, delta_vs[sensitivity.vs_layer_indices])
        + np.dot(
            sensitivity.dray_parameter_dinterface_depths,
            delta_depth[sensitivity.interface_indices],
        )
        + np.dot(sensitivity.dray_parameter_dsource, delta_source)
        + np.dot(sensitivity.dray_parameter_dreceiver, delta_receiver)
    )
    assert predicted.delta_travel_time == pytest.approx(expected_time)
    assert predicted.delta_ray_parameter == pytest.approx(expected_parameter)

    with pytest.raises(ValueError, match="delta_vp"):
        laytracer.linearized_ray_change(sensitivity, delta_vp=np.ones(1))
    with pytest.raises(ValueError, match="finite"):
        laytracer.linearized_ray_change(
            sensitivity,
            delta_vp=np.array([np.nan, 0.0, 0.0]),
        )


@pytest.mark.parametrize("gradient", [0.0, 0.5])
@pytest.mark.parametrize("receiver, itinerary", [
    ([1600.0, -200.0, 300.0],
     laytracer.RayItinerary("P", [laytracer.Interaction(2200.0, "reflect", "SV")])),
    ([300.0, 100.0, 1900.0], None),
    ([2300.0, -200.0, 250.0], None),
], ids=["reflection", "vertical_ray", "direct_ray"])
def test_second_order_expansion_at_nearby_endpoints(receiver, itinerary, gradient):
    """The second-order term of the methodology leaves a remainder of third order.

    The direct ray turns if the layers have a gradient.
    """
    model = pd.DataFrame({
        "Depth": [0.0, 700.0, 1400.0, 2200.0],
        "Vp": [2500.0, 3100.0, 3900.0, 4500.0],
        "Vs": [1300.0, 1700.0, 2200.0, 2600.0],
        "dVp_dz": 4 * [gradient],
        "dVs_dz": 4 * [0.6 * gradient],
    })
    source, receiver = np.array([300.0, 100.0, 200.0]), np.array(receiver)
    ray = _trace(source, receiver, model, itinerary=itinerary,
                 requested={"travel_times", "sensitivities"})
    record = ray.sensitivities[0]
    x_p, offset = record.doffset_dray_parameter, (receiver - source)[:2]
    receiver_gradient = gradient if itinerary is None else 0.6 * gradient

    errors = []
    for scale in (2.0, 1.0):
        d_source = scale * np.array([12.0, -6.0, 4.0])
        d_receiver = scale * np.array([-4.0, 8.0, -2.0])
        change = laytracer.linearized_ray_change(
            record, delta_source=d_source, delta_receiver=d_receiver
        )
        dx = (d_receiver - d_source)[:2]
        if offset.any():
            across = dx - offset * (offset @ dx) / (offset @ offset)
            second = (x_p * change.delta_ray_parameter**2
                      + record.ray_parameter / np.hypot(*offset) * (across @ across))
        else:
            second = dx @ dx / x_p
        for g, dt_dz, dz in ((gradient, record.dtravel_time_dsource[2], d_source[2]),
                             (receiver_gradient, record.dtravel_time_dreceiver[2], d_receiver[2])):
            velocity = 1.0 / np.hypot(record.ray_parameter, dt_dz)
            second -= g * dz**2 / (velocity**3 * dt_dz)
        exact = _trace(source + d_source, receiver + d_receiver, model, itinerary=itinerary,
                       requested={"travel_times"}).travel_times[0]
        errors.append(ray.travel_times[0] + change.delta_travel_time + 0.5 * second - exact)
    assert errors[0] / errors[1] == pytest.approx(8.0, rel=0.05)
