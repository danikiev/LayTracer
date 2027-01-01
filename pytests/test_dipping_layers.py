r"""Tests of parallel dipping layers against exact solutions (#32)."""

import dataclasses
import math

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import laytracer

V1, V2 = 2000.0, 3500.0
ALL_OUTPUTS = [
    "travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product",
    "complex_coefficient_product", "diagnostics", "sensitivities", "branches",
    "doffset_dray_parameter", "endpoint_cosines", "wavefront_curvatures",
    "endpoint_directions", "turning_layers", "kmah_indices",
]


def _two_layers(depth=500.0):
    """A layer of 2000 m/s above a half-space of 3500 m/s, with Q."""
    return pd.DataFrame({
        "Depth": [0.0, depth], "Vp": [V1, V2], "Vs": [V1 / 1.8, V2 / 1.8],
        "Rho": [2200.0, 2500.0], "Qp": [80.0, 200.0], "Qs": [40.0, 100.0],
    })


def _layers(depths, velocities):
    """Constant layers with the tops *depths* and the P velocities *velocities*."""
    n = len(depths)
    return pd.DataFrame({
        "Depth": depths, "Vp": velocities, "Vs": [v / 1.8 for v in velocities],
        "Rho": [2300.0] * n, "Qp": [100.0] * n, "Qs": [50.0] * n,
    })


def _trace(sources, receivers, model, dip, **kw):
    kw.setdefault("verbose", False)
    kw.setdefault("n_jobs", 1)
    kw.setdefault("tol", 1e-11)
    kw.setdefault("requested", ["travel_times", "rays"])
    return laytracer.trace_rays(
        np.asarray(sources, dtype=float), np.asarray(receivers, dtype=float), model,
        dip=dip, **kw,
    )


def _itinerary(depth, kind, phase="P"):
    return laytracer.RayItinerary(phase, [laytracer.Interaction(depth, kind, phase)])


def _anchor(dip, depth):
    """The point of the interface with the Depth value *depth* below the origin."""
    return np.array([dip.origin[0], dip.origin[1], depth])


def _relative(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b) / np.abs(b)))


def _assert_same(a, b, skip=()):
    """Assert that two results or records are bit-identical, except the fields *skip*."""
    if dataclasses.is_dataclass(a):
        assert type(a) is type(b)
        for item in dataclasses.fields(a):
            if item.name not in skip:
                _assert_same(getattr(a, item.name), getattr(b, item.name), skip)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _assert_same(a[key], b[key], skip)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for u, v in zip(a, b):
            _assert_same(u, v, skip)
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert a.tobytes() == b.tobytes()
    elif isinstance(a, float):
        assert np.float64(a).tobytes() == np.float64(b).tobytes()
    else:
        assert a == b


def _fermat_time(source, receiver, dip, depths, velocities):
    """Least time from *source* to *receiver* over the crossing points on the interfaces."""
    rotation = dip.rotation()
    e1, e2, normal = rotation
    anchors = [_anchor(dip, depth) for depth in depths]

    def time_and_gradient(u):
        points = [source] + [
            anchor + u[2 * k] * e1 + u[2 * k + 1] * e2 for k, anchor in enumerate(anchors)
        ] + [receiver]
        time, gradient = 0.0, np.zeros_like(u)
        for j in range(len(points) - 1):
            step = points[j + 1] - points[j]
            length = float(np.linalg.norm(step))
            time += length / velocities[j]
            unit = step / (length * velocities[j])
            if j < len(anchors):
                gradient[2 * j] += unit @ e1
                gradient[2 * j + 1] += unit @ e2
            if j >= 1:
                gradient[2 * j - 2] -= unit @ e1
                gradient[2 * j - 1] -= unit @ e2
        return time, gradient

    start = []
    for anchor in anchors:
        fraction = ((anchor - source) @ normal) / ((receiver - source) @ normal)
        point = source + fraction * (receiver - source) - anchor
        start += [point @ e1, point @ e2]
    best = minimize(
        time_and_gradient, np.array(start), jac=True, method="BFGS",
        options={"gtol": 1e-15, "maxiter": 10000},
    )
    return best.fun


# -- Input --------------------------------------------------------------------


@pytest.mark.parametrize("kwargs", [
    {"angle": -1.0},
    {"angle": 90.0},
    {"angle": float("nan")},
    {"angle": 10.0, "azimuth": float("inf")},
    {"angle": 10.0, "origin": (0.0,)},
    {"angle": 10.0, "origin": (0.0, float("nan"))},
])
def test_layer_dip_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        laytracer.LayerDip(**kwargs)


def test_layer_dip_stores_floats_and_is_frozen():
    dip = laytracer.LayerDip(np.float32(12), 45, [3, -4])
    assert dip == laytracer.LayerDip(12.0, 45.0, (3.0, -4.0))
    assert isinstance(dip.origin, tuple) and all(type(v) is float for v in dip.origin)
    with pytest.raises(dataclasses.FrozenInstanceError):
        dip.angle = 5.0


def test_trace_rays_rejects_a_dip_of_another_type():
    with pytest.raises(TypeError, match="LayerDip"):
        laytracer.trace_rays(np.zeros(3), np.ones(3), _two_layers(), dip=20.0, verbose=False)


def test_frame_is_a_rotation_and_the_interfaces_lie_at_their_vertical_depths():
    dip = laytracer.LayerDip(25.0, 140.0, (120.0, -80.0))
    rotation = dip.rotation()
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), rtol=0.0, atol=1e-15)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-15)
    azimuth = math.radians(140.0)
    # e1 runs down the dip toward the azimuth, e2 is horizontal, n points down.
    np.testing.assert_allclose(
        rotation[0, :2] / np.hypot(*rotation[0, :2]), [math.cos(azimuth), math.sin(azimuth)]
    )
    assert rotation[0, 2] > 0.0 and rotation[1, 2] == 0.0 and rotation[2, 2] > 0.0

    x, y = np.meshgrid(np.linspace(-1000.0, 1000.0, 5), np.linspace(-700.0, 900.0, 4))
    points = np.stack([x, y, dip.vertical_depth(300.0, x, y)], axis=-1).reshape(-1, 3)
    distance = (points - np.array([120.0, -80.0, 0.0])) @ rotation[2]
    np.testing.assert_allclose(distance, 300.0 * math.cos(math.radians(25.0)), rtol=0.0, atol=1e-9)
    deeper = dip.vertical_depth(300.0, 120.0 + math.cos(azimuth), -80.0 + math.sin(azimuth))
    assert deeper == pytest.approx(300.0 + math.tan(math.radians(25.0)))


def test_interaction_depths_are_values_of_the_depth_column():
    dip = laytracer.LayerDip(20.0)
    normal_depth = 500.0 * math.cos(math.radians(20.0))
    with pytest.raises(ValueError, match="Invalid reflection depth"):
        _trace(np.zeros(3), [[300.0, 0.0, 0.0]], _two_layers(), dip,
               itinerary=_itinerary(normal_depth, "reflect"))


# -- Times against exact solutions -------------------------------------------


@pytest.mark.parametrize("angle, azimuth", [(5.0, 0.0), (20.0, 30.0), (35.0, 200.0), (60.0, -75.0)])
def test_reflection_matches_the_image_source(angle, azimuth):
    dip = laytracer.LayerDip(angle, azimuth, origin=(150.0, -60.0))
    depth = 800.0
    normal, anchor = dip.rotation()[2], _anchor(dip, depth)
    source = np.array([40.0, 25.0, 120.0])
    x, y = np.meshgrid(np.linspace(-900.0, 900.0, 5), np.linspace(-600.0, 600.0, 4))
    receivers = np.column_stack([x.ravel() + 40.0, y.ravel() + 25.0, np.full(x.size, 30.0)])
    receivers = receivers[(anchor - receivers) @ normal > 1.0]
    assert len(receivers) >= 8 and (anchor - source) @ normal > 0.0

    image = source + 2.0 * ((anchor - source) @ normal) * normal
    exact = np.linalg.norm(receivers - image, axis=1) / V1
    result = _trace(source, receivers, _two_layers(depth), dip,
                    itinerary=_itinerary(depth, "reflect"))
    assert _relative(result.travel_times, exact) < 1e-14


@pytest.mark.parametrize("angle, azimuth", [(10.0, 0.0), (20.0, 180.0), (15.0, 60.0)])
def test_head_wave_matches_the_dipping_refractor_formula(angle, azimuth):
    dip = laytracer.LayerDip(angle, azimuth)
    depth = 500.0
    delta, phi = math.radians(angle), math.radians(azimuth)
    x = np.arange(-1000.0, 3001.0, 250.0)
    receivers = np.column_stack([x * math.cos(phi), x * math.sin(phi), np.zeros_like(x)])
    # x > 0 runs down the dip, x < 0 up the dip.
    critical = math.asin(V1 / V2)
    h_source = depth * math.cos(delta)
    exact = (np.abs(x) * np.sin(critical + np.sign(x) * delta)
             + 2.0 * h_source * math.cos(critical)) / V1
    h_receiver = h_source + x * math.sin(delta)
    exact[np.abs(x) * math.cos(delta) < (h_source + h_receiver) * math.tan(critical)] = np.nan

    result = _trace(np.zeros(3), receivers, _two_layers(depth), dip,
                    itinerary=_itinerary(depth, "head"))
    np.testing.assert_array_equal(np.isnan(result.travel_times), np.isnan(exact))
    exists = ~np.isnan(exact)
    assert exists.sum() >= 8 and np.any(x[exists] < 0.0) and np.any(np.isnan(exact))
    assert _relative(result.travel_times[exists], exact[exists]) < 1e-14


def test_head_wave_off_the_plane_of_the_dip():
    dip = laytracer.LayerDip(20.0, 30.0, (50.0, 80.0))
    depth = 600.0
    rotation = dip.rotation()
    normal, anchor = rotation[2], _anchor(dip, depth)
    source = np.array([-100.0, 40.0, 25.0])
    x, y = np.meshgrid(np.linspace(-1500.0, 2500.0, 6), np.linspace(-1500.0, 1500.0, 5))
    receivers = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    receivers = receivers[(anchor - receivers) @ normal > 1.0]
    # In-plane distance between the projections, and the distances to the plane.
    along = ((receivers - source) @ rotation[:2].T)
    offset = np.hypot(along[:, 0], along[:, 1])
    heights = (anchor - source) @ normal + (anchor - receivers) @ normal
    critical = math.asin(V1 / V2)
    exact = offset / V2 + heights * math.cos(critical) / V1
    exact[offset < heights * math.tan(critical)] = np.nan

    result = _trace(source, receivers, _two_layers(depth), dip,
                    itinerary=_itinerary(depth, "head"))
    np.testing.assert_array_equal(np.isnan(result.travel_times), np.isnan(exact))
    exists = ~np.isnan(exact)
    assert exists.sum() >= 10
    assert _relative(result.travel_times[exists], exact[exists]) < 1e-14


@pytest.mark.parametrize("n_interfaces", [2, 3])
def test_transmission_matches_fermat(n_interfaces):
    depths = [0.0, 400.0, 900.0, 1500.0][:n_interfaces + 1]
    velocities = [1800.0, 2600.0, 3400.0, 4500.0][:n_interfaces + 1]
    dip = laytracer.LayerDip(18.0, 35.0, (100.0, 50.0))
    source = np.array([-150.0, 80.0, 50.0])
    receivers = np.array([
        [700.0, -300.0, depths[-1] + 900.0],
        [-400.0, 600.0, depths[-1] + 600.0],
        [1200.0, 900.0, depths[-1] + 1100.0],
    ])
    normal = dip.rotation()[2]
    assert (_anchor(dip, depths[1]) - source) @ normal > 0.0
    assert np.all((receivers - _anchor(dip, depths[-1])) @ normal > 0.0)

    exact = [_fermat_time(source, receiver, dip, depths[1:], velocities) for receiver in receivers]
    result = _trace(source, receivers, _layers(depths, velocities), dip)
    assert _relative(result.travel_times, exact) < 1e-12


def test_gradient_layers_match_the_acosh_form():
    g, v0, angle = 0.7, 1800.0, 25.0
    tops = [0.0, 300.0, 750.0]
    velocities = [v0 + g * top for top in tops]
    model = pd.DataFrame({
        "Depth": tops, "Vp": velocities, "Vs": [v / 1.8 for v in velocities],
        "Rho": [2300.0] * 3, "dVp_dz": [g] * 3, "dVs_dz": [g / 1.8] * 3,
    })
    dip = laytracer.LayerDip(angle, 120.0, (40.0, -30.0))
    normal, origin = dip.rotation()[2], np.array([40.0, -30.0, 0.0])
    g_normal = g / math.cos(math.radians(angle))
    source = np.array([10.0, 20.0, 60.0])
    receivers = np.array([
        [600.0, 300.0, 0.0], [-500.0, -200.0, 400.0], [300.0, -700.0, 1200.0], [50.0, 40.0, 900.0],
    ])

    def speed(points):
        return v0 + g_normal * ((points - origin) @ normal)

    distance = np.linalg.norm(receivers - source, axis=1)
    exact = np.arccosh(
        1.0 + g_normal**2 * distance**2 / (2.0 * speed(source) * speed(receivers))
    ) / g_normal
    result = _trace(source, receivers, model, dip)
    assert _relative(result.travel_times, exact) < 1e-13


def test_direct_waves_of_several_phases_record_the_dip():
    dip = laytracer.LayerDip(15.0, 10.0)
    source = np.array([0.0, 0.0, 50.0])
    receivers = np.array([[300.0, 100.0, 0.0], [-200.0, 400.0, 120.0]])
    result = _trace(source, receivers, _two_layers(), dip, source_phase=["P", "SV"])
    distance = np.linalg.norm(receivers - source, axis=1)
    assert _relative(result["P"].travel_times, distance / V1) < 1e-14
    assert _relative(result["SV"].travel_times, distance / (V1 / 1.8)) < 1e-14
    assert result["P"].dip == dip and result["SV"].dip == dip


def test_first_arrival_takes_the_head_wave_along_the_dipping_interface():
    dip = laytracer.LayerDip(20.0)
    delta = math.radians(20.0)
    # The head wave comes first beyond 1037 m up the dip and 4234 m down the dip.
    x = np.arange(-1250.0, 6001.0, 250.0)
    receivers = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    critical = math.asin(V1 / V2)
    h_source = 500.0 * math.cos(delta)
    head = (np.abs(x) * np.sin(critical + np.sign(x) * delta)
            + 2.0 * h_source * math.cos(critical)) / V1
    h_receiver = h_source + x * math.sin(delta)
    head[np.abs(x) * math.cos(delta) < (h_source + h_receiver) * math.tan(critical)] = np.inf
    direct = np.abs(x) / V1

    result = _trace(np.zeros(3), receivers, _two_layers(), dip, first_arrival=True,
                    requested=["travel_times", "branches"])
    away = x != 0.0
    assert _relative(result.travel_times[away], np.minimum(direct, head)[away]) < 1e-14
    np.testing.assert_array_equal(result.branches, np.where(head < direct, 1, -1))
    assert np.any(result.branches == 1) and np.any(result.branches == -1)


@pytest.mark.parametrize("phase, velocity", [("P", V2), ("SV", V2 / 1.8)])
@pytest.mark.parametrize("angle, azimuth", [(5.0, 0.0), (17.0, 130.0), (35.0, -60.0)])
def test_points_along_a_dipping_interface_lie_in_the_layer_below(angle, azimuth, phase, velocity):
    """The rounding errors of the rotation put none of them in the water above it."""
    model = _two_layers().assign(Vs=[0.0, V2 / 1.8])
    dip = laytracer.LayerDip(angle, azimuth, (100.0, -50.0))
    x, y = 70.0 * np.arange(60), 30.0 * np.arange(60)
    points = np.column_stack([x, y, dip.vertical_depth(500.0, x, y)])
    sources, receivers = points[:20], points[20:]
    result = _trace(sources, receivers, model, dip, source_phase=phase)
    distance = np.linalg.norm(receivers - sources[:, None], axis=2).ravel()
    assert _relative(result.travel_times, distance / velocity) < 1e-14


# -- Outputs ------------------------------------------------------------------


def test_ray_parameter_cosines_and_directions_refer_to_the_layers():
    dip = laytracer.LayerDip(30.0, 45.0, (20.0, -10.0))
    depth = 700.0
    rotation = dip.rotation()
    normal, anchor = rotation[2], _anchor(dip, depth)
    source = np.array([0.0, 0.0, 100.0])
    receivers = np.array([[400.0, 300.0, 0.0], [-300.0, 200.0, 50.0], [100.0, -500.0, 0.0]])
    along = (receivers - source) @ rotation[:2].T
    offset = np.hypot(along[:, 0], along[:, 1])
    heights = (anchor - source) @ normal + (anchor - receivers) @ normal
    length = np.hypot(offset, heights)

    result = _trace(source, receivers, _two_layers(depth), dip,
                    itinerary=_itinerary(depth, "reflect"),
                    requested=["travel_times", "ray_parameters", "endpoint_cosines",
                               "endpoint_directions", "doffset_dray_parameter"])
    cosine = heights / length
    assert _relative(result.ray_parameters, offset / (V1 * length)) < 1e-13
    assert _relative(result.endpoint_cosines, np.column_stack([cosine, cosine])) < 1e-13
    np.testing.assert_array_equal(result.endpoint_directions, [[1.0, -1.0]] * 3)
    assert _relative(result.doffset_dray_parameter, heights * V1 / cosine**3) < 1e-12


def test_paths_join_the_endpoints_and_cross_on_the_interfaces():
    depths = [0.0, 300.0, 700.0, 1200.0]
    dip = laytracer.LayerDip(22.0, 300.0, (-50.0, 70.0))
    model = _layers(depths, [1800.0, 2500.0, 3100.0, 4000.0])
    rotation = dip.rotation()
    normal = rotation[2]
    planes = np.array(depths[1:]) * math.cos(math.radians(22.0))
    source = np.array([20.0, -30.0, 40.0])
    receivers = np.array([[800.0, 400.0, 1900.0], [-600.0, -300.0, 1700.0], [300.0, 900.0, 0.0]])

    calls = [
        ({}, receivers[:2]),
        ({"itinerary": _itinerary(1200.0, "reflect")}, receivers[2:]),
    ]
    for kw, targets in calls:
        result = _trace(source, targets, model, dip, **kw)
        for ray, target in zip(result.rays, targets):
            assert np.max(np.abs(ray[0] - source)) < 1e-9
            assert np.max(np.abs(ray[-1] - target)) < 1e-9
            distance = (ray[1:-1] - np.array([-50.0, 70.0, 0.0])) @ normal
            gaps = np.min(np.abs(distance[:, None] - planes[None, :]), axis=1)
            assert len(gaps) >= 2 and np.max(gaps) < 1e-9


def test_reciprocity_of_times_and_tstar():
    dip = laytracer.LayerDip(25.0, 70.0, (30.0, 30.0))
    model = _two_layers(600.0)
    a = np.array([-200.0, 100.0, 60.0])
    points = np.array([[500.0, -300.0, 900.0], [700.0, 400.0, 20.0]])
    requested = ["travel_times", "tstar"]
    for kw, b in (({}, points[0]), ({"itinerary": _itinerary(600.0, "reflect")}, points[1])):
        forward = _trace(a, b, model, dip, requested=requested, **kw)
        backward = _trace(b, a, model, dip, requested=requested, **kw)
        assert _relative(forward.travel_times, backward.travel_times) < 1e-13
        assert _relative(forward.tstar, backward.tstar) < 1e-13


def test_turning_everything_about_a_vertical_axis_keeps_the_times():
    beta = math.radians(50.0)
    turn = np.array([
        [math.cos(beta), -math.sin(beta), 0.0], [math.sin(beta), math.cos(beta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    origin = np.array([100.0, 200.0, 0.0])
    dip = laytracer.LayerDip(22.0, 15.0, tuple(origin[:2]))
    turned_dip = laytracer.LayerDip(22.0, 65.0, tuple((turn @ origin)[:2]))
    sources = np.array([[0.0, 0.0, 30.0], [150.0, -90.0, 80.0]])
    receivers = np.array([[900.0, 300.0, 0.0], [-400.0, 700.0, 10.0], [600.0, -800.0, 0.0]])
    model = _two_layers(700.0)
    for kw in ({}, {"itinerary": _itinerary(700.0, "reflect")}):
        times = _trace(sources, receivers, model, dip, **kw).travel_times
        turned = _trace(sources @ turn.T, receivers @ turn.T, model, turned_dip, **kw)
        assert _relative(turned.travel_times, times) < 1e-12


def test_zero_dip_gives_the_results_of_horizontal_layers():
    model = _layers([0.0, 400.0, 900.0], [1800.0, 2600.0, 3400.0])
    model["dVp_dz"] = [0.3, 0.0, 0.5]
    model["dVs_dz"] = [0.15, 0.0, 0.25]
    rng = np.random.default_rng(32)
    sources = np.column_stack([rng.uniform(-100, 100, 2), rng.uniform(-100, 100, 2), [30.0, 250.0]])
    receivers = np.column_stack([
        rng.uniform(-2000, 2000, 5), rng.uniform(-2000, 2000, 5), [0.0, 50.0, 300.0, 600.0, 1200.0],
    ])
    zero = laytracer.LayerDip(0.0, 63.0, (300.0, -20.0))
    calls = [
        {},
        {"source_phase": ["P", "SV"]},
        {"first_arrival": True},
        {"reflection": [(900.0, "P")]},
        {"sequential_limit": 1, "n_jobs": 2, "backend": "threading"},
    ]
    angle_fields = {
        "dip", "dtravel_time_ddip", "dtravel_time_dazimuth", "dray_parameter_ddip",
        "dray_parameter_dazimuth",
    }
    for kw in calls:
        # No reflected wave reaches the receiver below the reflector.
        points = receivers[:-1] if "reflection" in kw else receivers
        flat = _trace(sources, points, model, None, requested=ALL_OUTPUTS, **kw)
        tilted = _trace(sources, points, model, zero, requested=ALL_OUTPUTS, **kw)
        for result in tilted.values() if isinstance(tilted, dict) else (tilted,):
            assert result.dip == zero
        _assert_same(flat, tilted, skip=angle_fields)
        for result in flat.values() if isinstance(flat, dict) else (flat,):
            assert all(np.isnan(record.dtravel_time_ddip) for record in result.sensitivities)


# -- Sensitivities ------------------------------------------------------------


def _one_ray(model, dip, source, receiver, plan=(), phase="P"):
    """Travel time, ray parameter and sensitivity record of one ray.

    *plan* lists the interactions as ``(row, kind, outgoing phase)``, for a
    head wave also with the phase along the interface; their depths come
    from the ``Depth`` column of *model*.
    """
    itinerary = None
    if plan:
        itinerary = laytracer.RayItinerary(phase, [
            laytracer.Interaction(float(model["Depth"].iloc[row]), kind, *phases)
            for row, kind, *phases in plan
        ])
    result = laytracer.trace_rays(
        np.asarray(source, dtype=float)[None], np.asarray(receiver, dtype=float)[None], model,
        source_phase=phase, itinerary=itinerary, dip=dip, verbose=False, n_jobs=1, tol=1e-12,
        requested=["travel_times", "ray_parameters", "sensitivities"],
    )
    return result.travel_times[0], result.ray_parameters[0], result.sensitivities[0]


def _tilted(dip, angle, azimuth):
    """A dip with other angles; a negative angle dips toward the opposite azimuth."""
    if angle < 0.0:
        angle, azimuth = -angle, azimuth + 180.0
    return laytracer.LayerDip(angle, azimuth, dip.origin)


def _assert_derivatives(model, dip, source, receiver, plan=(), phase="P"):
    """Every derivative of the record agrees with central differences within 1e-6."""
    source, receiver = np.asarray(source, dtype=float), np.asarray(receiver, dtype=float)
    _, _, record = _one_ray(model, dip, source, receiver, plan, phase)
    assert record.valid, record.reason
    n = len(model)

    def full(indices, values):
        array = np.zeros(n)
        array[indices] = values
        return array

    def column(name, row, step):
        changed = model.copy()
        changed.loc[row, name] = changed.loc[row, name] + step
        return changed, dip, source, receiver

    families = {
        "source": ([record.dtravel_time_dsource, record.dray_parameter_dsource], [
            lambda s, i=i: (model, dip, source + s * np.eye(3)[i], receiver) for i in range(3)
        ], 1e-2),
        "receiver": ([record.dtravel_time_dreceiver, record.dray_parameter_dreceiver], [
            lambda s, i=i: (model, dip, source, receiver + s * np.eye(3)[i]) for i in range(3)
        ], 1e-2),
        "Vp": ([full(record.vp_layer_indices, record.dtravel_time_dvp),
                full(record.vp_layer_indices, record.dray_parameter_dvp)],
               [lambda s, k=k: column("Vp", k, s) for k in range(n)], 1e-2),
        "Vs": ([full(record.vs_layer_indices, record.dtravel_time_dvs),
                full(record.vs_layer_indices, record.dray_parameter_dvs)],
               [lambda s, k=k: column("Vs", k, s) for k in range(n)], 1e-2),
        "Depth": ([full(record.interface_indices, record.dtravel_time_dinterface_depths)[1:],
                   full(record.interface_indices, record.dray_parameter_dinterface_depths)[1:]],
                  [lambda s, k=k: column("Depth", k, s) for k in range(1, n)], 1e-2),
        "angles": ([np.array([record.dtravel_time_ddip, record.dtravel_time_dazimuth]),
                    np.array([record.dray_parameter_ddip, record.dray_parameter_dazimuth])], [
            lambda s: (model, _tilted(dip, dip.angle + s, dip.azimuth), source, receiver),
            lambda s: (model, _tilted(dip, dip.angle, dip.azimuth + s), source, receiver),
        ], 1e-4),
    }
    for name, prefix in (("dVp_dz", "vp"), ("dVs_dz", "vs")):
        if name in model.columns:
            indices = getattr(record, f"{prefix}_layer_indices")
            families[name] = (
                [full(indices, getattr(record, f"dtravel_time_d{prefix}_gradient")),
                 full(indices, getattr(record, f"dray_parameter_d{prefix}_gradient"))],
                [lambda s, k=k, name=name: column(name, k, s) for k in range(n)], 1e-5,
            )

    for family, (analytic, changes, step) in families.items():
        differences = np.zeros((2, len(changes)))
        for j, change in enumerate(changes):
            plus = _one_ray(*change(step), plan, phase)
            minus = _one_ray(*change(-step), plan, phase)
            differences[:, j] = [(plus[i] - minus[i]) / (2.0 * step) for i in range(2)]
        for kind, values, expected in zip(("time", "parameter"), differences, analytic):
            scale = float(np.max(np.abs(expected), initial=1e-15))
            np.testing.assert_allclose(
                values, expected, rtol=1e-6, atol=1e-7 * scale,
                err_msg=f"{family} derivatives of the {kind}",
            )
    return record


def test_sensitivities_of_a_reflection_through_a_dipping_layer():
    model = _layers([0.0, 300.0, 750.0], [1900.0, 2600.0, 3400.0])
    dip = laytracer.LayerDip(20.0, 30.0, (50.0, -40.0))
    record = _assert_derivatives(model, dip, [-100.0, 60.0, 40.0], [900.0, 500.0, 0.0],
                                 plan=[(1, "transmit", "P"), (2, "reflect", "P"),
                                       (1, "transmit", "P")])
    assert record.interface_indices.tolist() == [1, 2]
    assert record.dtravel_time_ddip != 0.0 and record.dtravel_time_dazimuth != 0.0


def test_sensitivities_of_a_converted_reflection():
    model = _layers([0.0, 400.0, 900.0], [2000.0, 3000.0, 3600.0])
    dip = laytracer.LayerDip(15.0, -60.0, (0.0, 100.0))
    record = _assert_derivatives(model, dip, [0.0, 0.0, 20.0], [-500.0, 700.0, 0.0],
                                 plan=[(1, "reflect", "SV")])
    assert record.vp_layer_indices.tolist() == [0] and record.vs_layer_indices.tolist() == [0]


def test_sensitivities_of_a_head_wave_along_a_dipping_interface():
    dip = laytracer.LayerDip(15.0, -40.0, (30.0, 30.0))
    record = _assert_derivatives(_two_layers(400.0), dip, [0.0, 0.0, 10.0],
                                 [1500.0, -1300.0, 0.0], plan=[(1, "head", "P")])
    assert np.isinf(record.doffset_dray_parameter)


CONSTANT = pd.DataFrame({
    "Depth": [0.0, 300.0, 750.0], "Vp": [2000.0, 3000.0, 5500.0],
    "Vs": [800.0, 1500.0, 3200.0],
})
GRADIENTS = CONSTANT.assign(dVp_dz=[0.5, 0.3, -0.1], dVs_dz=[0.2, 0.1, -0.05])
# The P wave along the lower interface runs in the layer above it.
FAST_ABOVE = GRADIENTS.assign(Vp=[2000.0, 4000.0, 3000.0])
ON_BOTH_LEGS = [(1, "transmit", "P"), (2, "head", "P", "SV"), (1, "transmit", "SV")]


@pytest.mark.parametrize("model, phase, plan, z_source", [
    (CONSTANT, "P", [(2, "head", "SV", "P")], 20.0),
    (CONSTANT, "SV", ON_BOTH_LEGS, 20.0),
    (GRADIENTS, "SV", ON_BOTH_LEGS, 20.0),
    # The interface lies between the endpoints.
    (CONSTANT, "SV", [(2, "head", "P", "P")], 1000.0),
    (GRADIENTS, "SV", [(2, "head", "P", "P"), (1, "transmit", "SV")], 1000.0),
    (FAST_ABOVE, "SV", [(2, "head", "SV", "P")], 20.0),
    (FAST_ABOVE, "P", [(2, "head", "SV", "P")], 1000.0),
])
def test_sensitivities_of_converted_head_waves(model, phase, plan, z_source):
    dip = laytracer.LayerDip(6.0, 30.0, (50.0, -40.0))
    record = _assert_derivatives(model, dip, [0.0, 0.0, z_source], [5000.0, -3000.0, 0.0],
                                 plan=plan, phase=phase)
    assert np.isinf(record.doffset_dray_parameter)
    assert record.vp_layer_indices.size and record.vs_layer_indices.size


def test_sensitivities_in_gradient_layers_below_a_first_depth_that_is_not_zero():
    model = pd.DataFrame({
        "Depth": [-120.0, 300.0, 800.0], "Vp": [1700.0, 2600.0, 3300.0],
        "Vs": [900.0, 1400.0, 1800.0], "Rho": [2100.0, 2300.0, 2500.0],
        "dVp_dz": [0.6, 0.0, 0.4], "dVs_dz": [0.3, 0.0, 0.2],
    })
    dip = laytracer.LayerDip(25.0, 110.0, (30.0, 20.0))
    record = _assert_derivatives(model, dip, [0.0, 0.0, 10.0], [600.0, -400.0, 1300.0])
    assert 0 in record.vp_layer_indices.tolist()
    assert record.interface_indices.tolist() == [1, 2]


def test_sensitivities_of_many_pairs_are_those_of_single_calls():
    """One receiver lies below the reflector, so three of the records are not valid."""
    model = _layers([0.0, 400.0, 900.0], [2000.0, 3000.0, 3600.0])
    dip = laytracer.LayerDip(15.0, -60.0, (0.0, 100.0))
    sources = np.array([[0.0, 0.0, 20.0], [300.0, -200.0, 90.0], [-100.0, 50.0, 0.0]])
    receivers = np.array([[-500.0, 700.0, 0.0], [100.0, 0.0, 800.0], [600.0, 400.0, 30.0],
                          [900.0, -500.0, 0.0]])
    result = laytracer.trace_rays(
        sources, receivers, model, dip=dip, verbose=False, n_jobs=1, tol=1e-12,
        itinerary=laytracer.RayItinerary("P", [laytracer.Interaction(400.0, "reflect", "SV")]),
        requested=["travel_times", "sensitivities"],
    )
    assert [record.valid for record in result.sensitivities] == 3 * [True, False, True, True]
    for k, record in enumerate(result.sensitivities):
        _, _, single = _one_ray(model, dip, sources[k // 4], receivers[k % 4],
                                plan=[(1, "reflect", "SV")])
        for name, value in vars(single).items():
            if isinstance(value, (float, np.ndarray)):
                np.testing.assert_allclose(getattr(record, name), value, rtol=1e-11, err_msg=name)
            else:
                assert getattr(record, name) == value


def test_sensitivities_in_one_gradient_layer_without_interfaces():
    model = pd.DataFrame({"Depth": [-50.0], "Vp": [2000.0], "Vs": [1100.0], "dVp_dz": [0.5]})
    dip = laytracer.LayerDip(20.0, 30.0, (50.0, -40.0))
    record = _assert_derivatives(model, dip, [0.0, 0.0, 800.0], [900.0, -300.0, 10.0])
    assert record.interface_indices.size == 0


@pytest.mark.parametrize("plan", [[(1, "reflect", "P")], [(1, "head", "P")]])
def test_dip_derivatives_at_a_dip_of_zero(plan):
    dip = laytracer.LayerDip(0.0, 30.0, (100.0, -50.0))
    record = _assert_derivatives(_two_layers(500.0), dip, [0.0, 0.0, 0.0],
                                 [1800.0, 900.0, 0.0], plan=plan)
    assert record.dtravel_time_ddip != 0.0
    assert abs(record.dtravel_time_dazimuth) < 1e-15


# -- Pairs without a path -----------------------------------------------------


@pytest.mark.parametrize("kind, receiver", [
    ("reflect", [700.0, 100.0, 20.0]), ("transmit", [700.0, 100.0, 900.0]),
    ("head", [2500.0, 100.0, 20.0]),
])
def test_interaction_depth_slightly_off_its_interface(kind, receiver):
    """An accepted depth gives the results of the exact depth of its interface."""
    model, dip = _two_layers(), laytracer.LayerDip(12.0, 30.0, (100.0, -50.0))
    names = ["travel_times", "rays", "ray_parameters", "trans_product"]

    def trace(depth):
        return _trace([0.0, 0.0, 50.0], receiver, model, dip, requested=names,
                      itinerary=_itinerary(depth, kind))

    expected = trace(500.0)
    assert np.isfinite(expected.travel_times[0])
    errors = np.array([np.spacing(500.0), 1e-11, 1e-7, 9e-7])
    for depth in 500.0 + np.concatenate((-errors, errors)):
        result = trace(depth)
        for name in names:
            np.testing.assert_array_equal(getattr(result, name), getattr(expected, name), name)


def test_pairs_that_the_itinerary_cannot_reach_get_nan():
    dip = laytracer.LayerDip(20.0)
    model = _two_layers()
    x = np.arange(-2000.0, 3001.0, 500.0)
    receivers = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    # The interface reaches the surface at x = -500 / tan(20 deg) = -1374 m.
    beyond = x < -500.0 / math.tan(math.radians(20.0))
    requested = ["travel_times", "rays", "ray_parameters", "tstar", "diagnostics",
                 "endpoint_cosines"]
    result = _trace(np.zeros(3), receivers, model, dip, requested=requested,
                    itinerary=_itinerary(500.0, "reflect"))
    reachable = _trace(np.zeros(3), receivers[~beyond], model, dip, requested=requested,
                       itinerary=_itinerary(500.0, "reflect"))

    assert np.all(np.isnan(result.travel_times[beyond]))
    assert np.all(np.isnan(result.tstar[beyond]))
    assert np.all(np.isnan(result.endpoint_cosines[beyond]))
    for k in np.flatnonzero(beyond):
        assert result.rays[k].shape == (0, 3)
        assert "not reachable" in result.diagnostics[k].failure_reason
        assert result.diagnostics[k].n_rays == 0
    np.testing.assert_array_equal(result.travel_times[~beyond], reachable.travel_times)
    for k, ray in zip(np.flatnonzero(~beyond), reachable.rays):
        np.testing.assert_array_equal(result.rays[k], ray)

    # Without dip, the same kind of pair stops the whole call.
    with pytest.raises(ValueError, match="not reachable"):
        _trace(np.zeros(3), [[300.0, 0.0, 0.0], [300.0, 0.0, 800.0]], model, None,
               itinerary=_itinerary(500.0, "reflect"))


def test_parallel_tracing_gives_the_sequential_results():
    dip = laytracer.LayerDip(20.0, 15.0, (10.0, 20.0))
    model = _two_layers()
    sources = np.array([[0.0, 0.0, 0.0], [100.0, 50.0, 30.0]])
    x = np.arange(-2000.0, 3001.0, 500.0)
    receivers = np.column_stack([x, 0.3 * x, np.zeros_like(x)])
    requested = ["travel_times", "rays", "ray_parameters", "diagnostics"]
    for kw in ({"itinerary": _itinerary(500.0, "reflect")}, {"source_phase": ["P", "SV"]}):
        sequential = _trace(sources, receivers, model, dip, requested=requested, **kw)
        parallel = _trace(sources, receivers, model, dip, requested=requested,
                          sequential_limit=1, n_jobs=2, backend="threading", **kw)
        _assert_same(sequential, parallel)
        first = sequential if not isinstance(sequential, dict) else sequential["P"]
        assert np.any(np.isfinite(first.travel_times))


def test_reflection_list_with_receivers_behind_the_reflector():
    """The lists give the results of the itinerary: NaN for a pair that has no reflected wave."""
    model = _layers([0.0, 600.0, 1400.0], [2000.0, 3000.0, 4000.0])
    dip = laytracer.LayerDip(12.0)
    receivers = [[500.0, 0.0, 100.0], [500.0, 0.0, 1000.0], [500.0, 0.0, 1900.0]]
    kw = dict(requested=["travel_times", "trans_product", "diagnostics", "spreading"])
    listed = _trace([0.0, 0.0, 0.0], receivers, model, dip, reflection=[(600.0, "P")], **kw)
    planned = _trace([0.0, 0.0, 0.0], receivers, model, dip,
                     itinerary=_itinerary(600.0, "reflect"), **kw)
    np.testing.assert_array_equal(np.isfinite(listed.travel_times), [True, False, False])
    for name in ("travel_times", "trans_product", "spreading"):
        np.testing.assert_array_equal(getattr(listed, name), getattr(planned, name))
    assert "not reachable" in listed.diagnostics[1].failure_reason


def test_messages_give_the_depth_values_of_the_user():
    """The depths of the frame of the layers do not appear in messages."""
    model = _layers([0.0, 1200.0], [2000.0, 2500.0])
    dip = laytracer.LayerDip(35.0)
    with pytest.raises(ValueError, match="interface at depth 1200 "):
        _trace([0.0, 0.0, 0.0], [[3000.0, 0.0, 0.0]], model.assign(dVp_dz=[0.0, 0.5]), dip,
               itinerary=_itinerary(1200.0, "head"))
    result = _trace([0.0, 0.0, 1200.0], [[500.0, 0.0, 100.0]], model, dip,
                    itinerary=_itinerary(1200.0, "reflect"), requested=["travel_times", "diagnostics"])
    assert "starting depth 1200 " in result.diagnostics[0].failure_reason
