r"""Tests of head waves that change between P and SV against closed-form solutions (#40).

A wave is described by its *plan*, a list in the order of the ray: the phase of each part of
the path and, between two phases, the depth where the wave changes.  At the interface of the
head wave, the depth stands in a tuple with the phase along the interface.  The reversed list
is the plan of the reversed path.
"""

import itertools
import math
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

import laytracer

ALL_OUTPUTS = set(laytracer.api.TRACE_OUTPUTS)
TOP = 2000.0
# Two sediment layers over a basement.
MODEL = pd.DataFrame({
    "Depth": [0.0, 800.0, TOP],
    "Vp": [2000.0, 3000.0, 5500.0],
    "Vs": [800.0, 1500.0, 3200.0],
    "Rho": [2100.0, 2300.0, 2650.0],
    "Qp": [80.0, 150.0, 400.0],
    "Qs": [40.0, 90.0, 250.0],
})
WAVES = [[a, (TOP, b), c] for a, b, c in itertools.product(("P", "SV"), repeat=3)]
CASES = [
    *((plan, 1200.0) for plan in WAVES),
    # The interface lies between the source and the receiver at the surface.
    (["SV", (TOP, "P"), "P"], 3000.0),
    (["SV", (TOP, "P"), "SV"], 3000.0),
    # Conversions at the interface at 800 m, on the way up and on the way down.
    (["P", (TOP, "P"), "P", 800.0, "SV"], 1200.0),
    (["SV", 800.0, "P", (TOP, "SV"), "P"], 300.0),
    (["SV", (TOP, "P"), "SV", 800.0, "P"], 3000.0),
]


def _name(plan):
    return "-".join(
        part if isinstance(part, str) else part[1] if isinstance(part, tuple) else f"{part:.0f}m"
        for part in plan
    )


all_cases = pytest.mark.parametrize(
    "plan, z_s", CASES, ids=[f"{_name(plan)}_{z:.0f}" for plan, z in CASES]
)


def _itinerary(plan, kind="head"):
    """Itinerary of *plan*, or of the ray that reflects at the interface or crosses it."""
    return laytracer.RayItinerary(plan[0], [
        laytracer.Interaction(point, "transmit", phase) if not isinstance(point, tuple)
        else laytracer.Interaction(point[0], kind, phase, point[1] if kind == "head" else None)
        for point, phase in zip(plan[1::2], plan[2::2])
    ])


def _trace(plan, source, receiver, model=MODEL, kind="head", **kw):
    kw.setdefault("requested", ALL_OUTPUTS)
    return laytracer.trace_rays(
        source, receiver, model, itinerary=_itinerary(plan, kind), n_jobs=1, verbose=False, **kw
    )


class Exact(NamedTuple):
    """Closed form of a head wave."""

    time: float
    tstar: float
    v_n: float
    critical: float    # critical distance
    path: np.ndarray   # offset and depth of the points on the interfaces and at the ends


def _exact(plan, z_s, z_r, x, model=MODEL):
    """Closed form of the head wave of *plan* at the offset *x*, or None if it does not exist.

    In a layer with a velocity gradient, the leg is an arc with the ray parameter 1/v_n.
    """
    tops = model["Depth"].to_numpy(dtype=float)

    def line(phase, layer, z):
        """Velocity at the depth *z* of a layer, its gradient and Q."""
        name, q = ("Vp", "Qp") if phase == "P" else ("Vs", "Qs")
        gradient = model[f"d{name}_dz"][layer] if f"d{name}_dz" in model else 0.0
        return model[name][layer] + gradient * (z - tops[layer]), gradient, model[q][layer]

    points = plan[1::2]
    head = next(k for k, point in enumerate(points) if isinstance(point, tuple))
    depth, along = points[head]
    row = int(np.flatnonzero(tops == depth)[0])
    v_n, _, q_n = max(line(along, layer, depth) for layer in (row - 1, row))

    stops = [z_s, *(point[0] if isinstance(point, tuple) else point for point in points), z_r]
    legs = ([], [])     # offset, time, t* and last depth of each layer, before and after the glide
    for part, phase in enumerate(plan[::2]):
        z1, z2 = stops[part], stops[part + 1]
        crossed = sorted(z for z in tops[1:] if min(z1, z2) < z < max(z1, z2))
        cuts = [z1, *(crossed if z2 > z1 else crossed[::-1]), z2]
        for a, b in zip(cuts, cuts[1:]):
            if a == b:
                continue    # an endpoint on the interface
            layer = max(int(np.searchsorted(tops, 0.5 * (a + b), side="right")) - 1, 0)
            (v_a, g, q), (v_b, _, _) = line(phase, layer, a), line(phase, layer, b)
            if min(v_a, v_b) <= 0.0 or max(v_a, v_b) > v_n or v_a == v_b == v_n:
                return None
            c_a, c_b = (math.sqrt((v_n - v) * (v_n + v)) / v_n for v in (v_a, v_b))
            if g == 0.0:
                dx, dt = abs(b - a) * v_a / (v_n * c_a), abs(b - a) / (v_a * c_a)
            else:
                dx = abs((c_a - c_b) * v_n / g)
                dt = abs(math.log(v_b * (1.0 + c_a) / (v_a * (1.0 + c_b))) / g)
            legs[part > head].append((dx, dt, dt / q, b))

    offsets, times, tstars, ends = np.array(legs[0] + legs[1]).reshape(-1, 4).T
    glide = x - offsets.sum()
    if glide < 0.0:
        return None
    n = len(legs[0])
    path = np.column_stack([
        np.append(0.0, np.cumsum(np.insert(offsets, n, glide))),
        np.append(z_s, np.insert(ends, n, depth)),
    ])
    return Exact(times.sum() + glide / v_n, tstars.sum() + glide / (v_n * q_n), v_n,
                 offsets.sum(), path)


# -- Closed form --------------------------------------------------------------


@all_cases
def test_waves_match_the_closed_form(plan, z_s):
    """Time, ray parameter, t* and the path, with the critical angle of the phase in each layer."""
    x, azimuth = 9000.0, math.radians(35.0)
    direction = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    source = np.array([100.0, -200.0, z_s])
    receiver = source * [1.0, 1.0, 0.0] + x * direction
    exact = _exact(plan, z_s, 0.0, x)
    result = _trace(plan, source, receiver)

    np.testing.assert_allclose(result.travel_times[0], exact.time, rtol=1e-14)
    np.testing.assert_allclose(result.ray_parameters[0], 1.0 / exact.v_n, rtol=1e-15)
    np.testing.assert_allclose(result.tstar[0], exact.tstar, rtol=1e-13)
    path = source * [1.0, 1.0, 0.0] + exact.path[:, :1] * direction
    path[:, 2] = exact.path[:, 1]
    np.testing.assert_allclose(result.rays[0], path, rtol=0.0, atol=1e-9)
    assert result.branches[0] == 2
    assert result.diagnostics[0].method == "head_wave"
    assert result.doffset_dray_parameter[0] == np.inf
    np.testing.assert_array_equal(result.endpoint_directions[0], [1.0 if z_s < TOP else -1.0, -1.0])
    for name in ("spreading", "trans_product", "complex_coefficient_product"):
        assert np.isnan(getattr(result, name)[0])


@all_cases
def test_wave_starts_at_the_critical_ray(plan, z_s):
    """At X_crit, the wave equals the ray that reflects at the interface, or crosses it."""
    source = [0.0, 0.0, z_s]
    exact = _exact(plan, z_s, 0.0, 1e5)
    receiver = [exact.critical, 0.0, 0.0]
    at = _trace(plan, source, receiver)
    ray = _trace(plan, source, receiver, kind="reflect" if z_s < TOP else "transmit",
                 requested={"travel_times", "ray_parameters"}, tol=1e-11, max_iter=50)
    np.testing.assert_allclose(at.travel_times[0], ray.travel_times[0], rtol=1e-12)
    np.testing.assert_allclose(ray.ray_parameters[0] * exact.v_n, 1.0, rtol=1e-12)

    closer = _trace(plan, source, [exact.critical * (1.0 - 1e-9), 0.0, 0.0])
    for name in ("travel_times", "ray_parameters", "tstar", "endpoint_cosines",
                 "wavefront_curvatures"):
        assert np.all(np.isnan(getattr(closer, name)[0])), name
    assert closer.rays[0].shape == (0, 3)
    assert not closer.sensitivities[0].valid


def test_no_leg_is_as_fast_as_the_wave_along_the_interface():
    """From the basement, only S legs of a P wave along its top are slower than this wave."""
    for plan in WAVES:
        result = _trace(plan, [0.0, 0.0, 3000.0], [9000.0, 0.0, 0.0])
        exists = plan[0] == "SV" and plan[1][1] == "P"
        assert np.isfinite(result.travel_times[0]) == exists
        assert (len(result.rays[0]) > 0) == exists
        assert result.sensitivities[0].valid == exists


@pytest.mark.parametrize("before", [[], [laytracer.Interaction(800.0, "transmit", "P")]])
def test_interface_phase_defaults_to_the_phase_that_meets_the_interface(before):
    source_phase = "SV" if before else "P"
    default, explicit = (
        laytracer.trace_rays(
            [0.0, 0.0, 300.0], [9000.0, 0.0, 0.0], MODEL, verbose=False, requested=ALL_OUTPUTS,
            itinerary=laytracer.RayItinerary(source_phase, [
                *before, laytracer.Interaction(TOP, "head", "SV", interface_phase=phase),
            ]),
        )
        for phase in (None, "P")
    )
    assert np.isfinite(default.travel_times[0])
    for name in ("travel_times", "ray_parameters", "tstar", "endpoint_cosines",
                 "wavefront_curvatures"):
        np.testing.assert_array_equal(getattr(default, name), getattr(explicit, name))
    np.testing.assert_array_equal(default.rays[0], explicit.rays[0])


def test_waves_along_a_hard_sea_floor():
    """P-SV-P runs along the sea floor as S.  An S leg in the water is refused."""
    floor = 1500.0
    model = pd.DataFrame({"Depth": [0.0, floor], "Vp": [1500.0, 4500.0], "Vs": [0.0, 2600.0],
                          "Qp": [1000.0, 200.0], "Qs": [1000.0, 100.0]})
    requested = {"travel_times", "ray_parameters", "tstar", "rays", "sensitivities"}
    pair = [0.0, 0.0, 10.0], [9000.0, 0.0, 20.0], model
    for phases in itertools.product(("P", "SV"), repeat=3):
        plan = [phases[0], (floor, phases[1]), phases[2]]
        if "SV" in phases[::2]:
            with pytest.raises(ValueError, match="A fluid carries only P waves"):
                _trace(plan, *pair, requested=requested)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = _trace(plan, *pair, requested=requested)
        exact = _exact(plan, 10.0, 20.0, 9000.0, model)
        np.testing.assert_allclose(result.travel_times[0], exact.time, rtol=1e-14)
        np.testing.assert_allclose(result.tstar[0], exact.tstar, rtol=1e-13)


@pytest.mark.parametrize("gradients", [False, True])
def test_random_waves_and_their_reversal(gradients):
    """Closed form and reciprocity, also for conversions on the way and endpoints on both sides."""
    rng = np.random.default_rng(40)
    n_waves = n_across = n_converted = 0
    for _ in range(400):
        n = int(rng.integers(2, 6))
        tops = np.append(0.0, np.cumsum(rng.uniform(200.0, 800.0, n - 1)))
        vp = rng.uniform(2000.0, 6500.0, n)
        model = pd.DataFrame({"Depth": tops, "Vp": vp, "Vs": vp / rng.uniform(1.6, 2.6, n),
                              "Qp": rng.uniform(50.0, 400.0, n), "Qs": rng.uniform(30.0, 200.0, n)})
        row = int(rng.integers(1, n))
        if gradients:
            for name, largest in (("dVp_dz", 0.6), ("dVs_dz", 0.3)):
                g = rng.uniform(-0.5 * largest, largest, n)
                # The velocities do not increase away from the interface of the head wave.
                g[row - 1], g[row] = abs(g[row - 1]), -abs(g[row])
                model[name] = g
        z_s, z_r = rng.uniform(0.0, tops[-1] + 400.0, 2)

        def leg(z):
            """Part of the plan from an endpoint to the interface, with one conversion or none."""
            crossed = [t for t in tops[1:] if min(z, tops[row]) < t < max(z, tops[row])]
            phases = [str(phase) for phase in rng.choice(["P", "SV"], 2)]
            if not crossed or rng.random() < 0.5:
                return phases[:1]
            return [phases[0], float(rng.choice(crossed)), phases[1]]

        plan = [*leg(z_s), (float(tops[row]), str(rng.choice(["P", "SV"]))), *leg(z_r)[::-1]]
        x = rng.uniform(1000.0, 15000.0)
        exact = _exact(plan, z_s, z_r, x, model)
        requested = {"travel_times", "ray_parameters", "tstar"}
        forward = _trace(plan, [0.0, 0.0, z_s], [x, 0.0, z_r], model, requested=requested)
        backward = _trace(plan[::-1], [x, 0.0, z_r], [0.0, 0.0, z_s], model, requested=requested)
        assert np.isfinite(forward.travel_times[0]) == (exact is not None)
        if exact is None:
            assert np.isnan(backward.travel_times[0])
            continue
        rtol = 1e-12 if gradients else 1e-14
        np.testing.assert_allclose(forward.travel_times[0], exact.time, rtol=rtol)
        np.testing.assert_allclose(forward.ray_parameters[0], 1.0 / exact.v_n, rtol=1e-14)
        np.testing.assert_allclose(forward.tstar[0], exact.tstar, rtol=10.0 * rtol)
        np.testing.assert_allclose(backward.travel_times[0], forward.travel_times[0], rtol=1e-14)
        np.testing.assert_allclose(backward.tstar[0], forward.tstar[0], rtol=1e-14)
        n_waves += 1
        n_across += (z_s < tops[row]) != (z_r < tops[row])
        n_converted += len(plan) > 3
    assert n_waves > 100 and n_across > 20 and n_converted > 20


def test_waves_along_a_dipping_interface():
    """In the frame of the layers, the waves have the closed form of horizontal layers."""
    dip = laytracer.LayerDip(8.0, -40.0, (200.0, -100.0))
    cosine = math.cos(math.radians(dip.angle))
    flat = MODEL.assign(Depth=MODEL["Depth"] * cosine)
    receiver = np.array([7000.0, 5000.0, 0.0])
    for plan, z_s in CASES:
        source = np.array([300.0, 100.0, z_s])
        a, b = (dip.rotation() @ (point - [200.0, -100.0, 0.0]) for point in (source, receiver))
        flat_plan = [
            part if isinstance(part, str)
            else (part[0] * cosine, part[1]) if isinstance(part, tuple) else part * cosine
            for part in plan
        ]
        exact = _exact(flat_plan, a[2], b[2], math.hypot(*(b - a)[:2]), flat)
        result = _trace(plan, source, receiver, dip=dip)
        np.testing.assert_allclose(result.travel_times[0], exact.time, rtol=1e-14)
        np.testing.assert_allclose(result.tstar[0], exact.tstar, rtol=1e-13)


# -- Endpoints on an interface, repeated depths and errors --------------------


# A fast layer above a slow one: the waves run along the base of the upper layer.
FAST_ABOVE = pd.DataFrame({"Depth": [0.0, 1000.0], "Vp": [5500.0, 3000.0], "Vs": [3200.0, 1500.0]})


@pytest.mark.parametrize("model, plan, z_s, z_r, v_ends, sides", [
    # On the interface of the head wave: the side of the other endpoint, ...
    (MODEL, ["P", (TOP, "P"), "SV"], TOP, 0.0, (3000.0, 800.0), (1, 1)),
    (MODEL, ["SV", (TOP, "P"), "SV"], 3000.0, TOP, (3200.0, 3200.0), (-1, -1)),
    # ... the side where the phase is slower than the wave, ...
    (FAST_ABOVE, ["P", (1000.0, "P"), "SV"], 1000.0, 0.0, (3000.0, 3200.0), (-1, 1)),
    # ... or, with both endpoints on it, the side that does not carry the wave.
    (MODEL, ["P", (TOP, "P"), "SV"], TOP, TOP, (3000.0, 1500.0), (1, 1)),
    (FAST_ABOVE, ["SV", (1000.0, "P"), "P"], 1000.0, 1000.0, (1500.0, 3000.0), (-1, -1)),
    # A receiver at its last conversion meets the outgoing wave.
    (MODEL, ["P", (TOP, "P"), "P", 800.0, "SV"], 1200.0, 800.0, (3000.0, 800.0), (1, 1)),
])
def test_endpoints_on_an_interface(model, plan, z_s, z_r, v_ends, sides):
    x = 9000.0
    result = _trace(plan, [0.0, 0.0, z_s], [x, 0.0, z_r], model, requested={
        "travel_times", "rays", "endpoint_cosines", "wavefront_curvatures", "sensitivities",
    })
    v_n, v_ends, sides = 5500.0, np.array(v_ends), np.array(sides)
    cosines = np.sqrt(1.0 - (v_ends / v_n) ** 2)
    np.testing.assert_allclose(result.endpoint_cosines[0], cosines, rtol=1e-14)
    np.testing.assert_allclose(result.wavefront_curvatures[0, :, 1], v_ends / (v_n * x), rtol=1e-14)
    np.testing.assert_allclose(result.rays[0][[0, -1]], [[0.0, 0.0, z_s], [x, 0.0, z_r]], atol=1e-9)
    # A deeper endpoint shortens a leg above the interface.
    record = result.sensitivities[0]
    slownesses = [record.dtravel_time_dsource[2], record.dtravel_time_dreceiver[2]]
    np.testing.assert_allclose(slownesses, -sides * cosines / v_ends, rtol=1e-14)


def test_layer_without_thickness_changes_no_output():
    """A repeated depth at the interface or at a conversion, however fast its layer is."""
    rows = [0, 1, 1, 2, 2]
    repeated = MODEL.loc[rows].reset_index(drop=True)
    repeated.loc[[1, 3], ["Vp", "Vs"]] = 7000.0, 4000.0
    receiver = [9000.0, 0.0, 0.0]
    for plan, z_s in CASES:
        expected = _trace(plan, [0.0, 0.0, z_s], receiver)
        result = _trace(plan, [0.0, 0.0, z_s], receiver, repeated)
        for name in ("travel_times", "ray_parameters", "tstar", "endpoint_cosines",
                     "wavefront_curvatures"):
            np.testing.assert_allclose(getattr(result, name), getattr(expected, name), rtol=1e-14)
        np.testing.assert_allclose(result.rays[0], expected.rays[0], rtol=0.0, atol=1e-9)
        for name in ("dtravel_time_dsource", "dtravel_time_dreceiver", "dtravel_time_dvp",
                     "dtravel_time_dvs"):
            np.testing.assert_allclose(getattr(result.sensitivities[0], name),
                                       getattr(expected.sensitivities[0], name), rtol=1e-13)


def test_interface_phase_must_not_speed_up_away_from_the_interface():
    """The rule holds for the velocity of the phase along the interface, not of the legs."""
    model = MODEL.assign(dVp_dz=[0.0, 0.0, 0.2], dVs_dz=0.0)
    source, receiver = [0.0, 0.0, 1200.0], [9000.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="increases away"):
        _trace(["SV", (TOP, "P"), "SV"], source, receiver, model)
    plan = ["P", (TOP, "SV"), "P"]
    np.testing.assert_allclose(
        _trace(plan, source, receiver, model).travel_times[0],
        _exact(plan, 1200.0, 0.0, 9000.0).time, rtol=1e-14,
    )


def test_conversion_at_the_depth_of_the_head_wave():
    """The phases of the head wave give the conversions at its own interface."""
    with pytest.raises(ValueError, match="Cannot run a head wave at the starting depth 2000"):
        _trace(["SV", TOP, "P", (TOP, "P"), "SV"], [0.0, 0.0, 1200.0], [9000.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Cannot transmit at the starting depth 2000"):
        _trace(["SV", (TOP, "P"), "P", TOP, "SV"], [0.0, 0.0, 1200.0], [9000.0, 0.0, 0.0])


def test_receiver_that_the_itinerary_cannot_reach():
    """Below its last conversion, a receiver has no path: an error, or NaN with a dip."""
    plan = ["P", (TOP, "P"), "P", 800.0, "SV"]
    source, receivers = [0.0, 0.0, 1200.0], [[9000.0, 0.0, 0.0], [9000.0, 0.0, 900.0]]
    with pytest.raises(ValueError, match="not reachable"):
        _trace(plan, source, receivers)
    result = _trace(plan, source, receivers, dip=laytracer.LayerDip(0.0))
    np.testing.assert_array_equal(np.isfinite(result.travel_times), [True, False])
    assert "not reachable" in result.diagnostics[1].failure_reason
