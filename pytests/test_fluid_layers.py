"""Fluid layers (Vs = 0): interface coefficients, S legs, head waves and velocities (#41)."""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

import laytracer
from laytracer import Interaction, LayerDip, RayItinerary

# Vp and Vs (m/s) and density (kg/m^3) of a medium.
AIR, WATER = (340.0, 0.0, 1.2), (1500.0, 0.0, 1000.0)
BRINE, MAGMA = (1800.0, 0.0, 1200.0), (2600.0, 0.0, 2300.0)
MUD, ROCK, BASEMENT = (1700.0, 300.0, 1700.0), (3500.0, 1900.0, 2400.0), (5500.0, 3200.0, 2650.0)


def _model(depths, media, gradients=None):
    """Model with *media* below *depths*, and with vertical gradients of Vp (1/s) if given.

    The velocities of a layer with a gradient are those at its bottom.
    """
    vp, vs, rho = np.array(media, dtype=float).T
    model = pd.DataFrame({"Depth": np.array(depths, dtype=float), "Vp": vp, "Vs": vs, "Rho": rho})
    model["Qp"], model["Qs"] = 200.0, np.where(vs > 0.0, 100.0, 0.0)
    if gradients is not None:
        gp = np.array(gradients, dtype=float)
        gs = gp * vs / vp
        h = np.append(np.diff(depths), 0.0)
        model = model.assign(Vp=vp - gp * h, Vs=vs - gs * h, dVp_dz=gp, dVs_dz=gs)
    return model


MARINE = _model([0.0, 500.0, 1200.0], [WATER, ROCK, BASEMENT])
SILL = _model([0.0, 1000.0, 1500.0, 2500.0], [ROCK, BASEMENT, MAGMA, BASEMENT])


def _trace(source_depth, receiver_depth, offset, model, **kw):
    """Trace one ray along x."""
    kw.setdefault("requested", {"travel_times", "ray_parameters", "diagnostics"})
    return laytracer.trace_rays([0.0, 0.0, source_depth], [offset, 0.0, receiver_depth], model,
                                verbose=False, n_jobs=1, tol=1e-9, max_iter=50, **kw)


# -- Coefficients -------------------------------------------------------------------------------

def _boundary_conditions(p, medium1, medium2, incident):
    """Coefficients of a wave from medium 1, solved from the conditions at the boundary.

    The normal displacement and the normal traction are continuous.  Between two solids, so are the
    tangential displacement and the shear traction.  At a fluid, the shear traction is zero.
    """
    def wave(medium, kind, down):
        """u_x, u_z and the tractions s_zz and s_xz over i omega, for a displacement of 1."""
        a, b, r = medium
        mu, v, sign = r * b**2, (a if kind == "p" else b), (1 if down else -1)
        kz = sign * np.sqrt(1.0 / v**2 - p**2 + 0j)
        ux, uz = (v * p, v * kz) if kind == "p" else (sign * v * kz, -sign * v * p)
        return ux, uz, r * a**2 * (p * ux + kz * uz) - 2 * mu * p * ux, mu * (kz * ux + p * uz)

    waves = [(side, medium, kind) for side, medium in (("R", medium1), ("T", medium2))
             for kind, v in zip("ps", medium) if v > 0.0]
    columns = [np.array(wave(medium, kind, side == "T")) for side, medium, kind in waves]
    incoming = np.array(wave(medium1, incident, True))
    solids = medium1[1] > 0.0, medium2[1] > 0.0
    scale = np.array([1.0, 1.0, 1e-6, 1e-6])      # rows of the same size
    rows, right = [], []
    for i in (0, 1, 2, 3) if all(solids) else (1, 2):
        rows.append([scale[i] * w[i] * (1 if side == "R" else -1)
                     for (side, *_), w in zip(waves, columns)])
        right.append(-scale[i] * incoming[i])
    if solids[0] != solids[1]:
        solid = "R" if solids[0] else "T"
        rows.append([scale[3] * w[3] * (side == solid) for (side, *_), w in zip(waves, columns)])
        right.append(-scale[3] * incoming[3] * solids[0])
    values = np.linalg.solve(np.array(rows), np.array(right))
    return {f"{side}{incident}{kind}": value for (side, _, kind), value in zip(waves, values)}


BOUNDARIES = {
    "water over rock": (WATER, ROCK), "water over mud": (WATER, MUD),
    "rock over water": (ROCK, WATER), "mud over water": (MUD, WATER),
    "basement over magma": (BASEMENT, MAGMA), "water over brine": (WATER, BRINE),
    "brine over water": (BRINE, WATER), "rock over air": (ROCK, AIR),
}


@pytest.mark.parametrize("name", list(BOUNDARIES))
def test_coefficients_at_a_fluid(name):
    """They satisfy the boundary conditions and keep the energy, also beyond critical angles."""
    medium1, medium2 = BOUNDARIES[name]
    for incident, v in zip("ps", medium1):
        if v == 0.0:
            continue
        p = np.sin(np.radians(np.arange(0.0, 89.5, 1.0))) / v
        forms = laytracer.psv_rt_coefficients(p, *medium1, *medium2)
        q = p * v / np.sqrt(1.0 - (p * v) ** 2)
        from_q = laytracer.psv_rt_coefficients(p, *medium1, *medium2, q=q, vmax=v)
        exact = [_boundary_conditions(p_i, medium1, medium2, incident) for p_i in p]
        energy = 0.0
        for key in [f"{side}{incident}{kind}" for side in "RT" for kind in "ps"]:
            medium = medium1 if key[0] == "R" else medium2
            v_out = medium["ps".index(key[2])]
            if v_out == 0.0:
                assert np.all(forms[key] == 0.0), key       # no S wave leaves into a fluid
                continue
            np.testing.assert_allclose(forms[key], [x[key] for x in exact], rtol=0, atol=2e-13)
            np.testing.assert_allclose(from_q[key], forms[key], rtol=0, atol=2e-13)
            flux_in = medium1[2] * v * np.sqrt(1.0 - (p * v) ** 2)
            flux_out = medium[2] * v_out * np.sqrt(np.maximum(1.0 - (p * v_out) ** 2, 0.0))
            energy = energy + np.abs(forms[key]) ** 2 * flux_out / flux_in
        np.testing.assert_allclose(energy, 1.0, rtol=0, atol=1e-13)


@pytest.mark.parametrize("name", list(BOUNDARIES))
def test_coefficients_at_a_fluid_are_the_limit_of_those_of_two_solids(name):
    """With a small S velocity in the fluid, the difference is in proportion to that velocity."""
    pair = BOUNDARIES[name]
    for incident, v in zip("ps", pair[0]):
        if v == 0.0:
            continue
        p = np.sin(np.radians([10.0, 40.0, 70.0])) / v
        forms = laytracer.psv_rt_coefficients(p, *pair[0], *pair[1])
        keys = [f"{side}{incident}{kind}" for side, medium in zip("RT", pair)
                for kind, v_out in zip("ps", medium) if v_out > 0.0]
        errors = []
        for vs in (1.0, 0.1):
            solids = laytracer.psv_rt_coefficients(
                p, *(value for a, b, r in pair for value in (a, b or vs, r)))
            errors.append(max(np.max(np.abs(solids[key] - forms[key])) for key in keys))
        assert errors[0] < 0.01
        assert errors[1] == pytest.approx(0.1 * errors[0], rel=0.05)


def test_s_waves_at_a_fluid():
    """A fluid gives an incident S wave NaN, and it reflects a whole SH wave."""
    p = np.array([0.0, 1e-4])
    for medium in (ROCK, BRINE):
        forms = laytracer.psv_rt_coefficients(p, *WATER, *medium)
        for key in ("Rsp", "Rss", "Tsp", "Tss"):
            assert np.all(np.isnan(forms[key]))
    sh = laytracer.sh_rt_coefficients(p, *ROCK[1:], *WATER[1:])
    np.testing.assert_array_equal(sh["Rshsh"], 1.0)
    np.testing.assert_array_equal(sh["Tshsh"], 0.0)
    assert np.all(np.isnan(laytracer.sh_rt_coefficients(p, *WATER[1:], *ROCK[1:])["Rshsh"]))


def test_critical_angles_at_a_fluid():
    """An S wave in a fluid has the velocity 0 and no critical angle."""
    assert laytracer.critical_angle(3500.0, 0.0) is None
    angles = laytracer.find_critical_angles(1500.0, {"Rps": 0.0, "Tpp": 3500.0}, include_none=True)
    assert angles == {"Rps": None, "Tpp": pytest.approx(np.degrees(np.arcsin(1500.0 / 3500.0)))}
    with pytest.raises(ValueError, match="must be positive"):
        laytracer.critical_angle(0.0, 3500.0)


# -- Coefficients along a ray -------------------------------------------------------------------

def _itinerary(plan):
    """Itinerary of [phase, (depth, kind, phase), ...]."""
    return RayItinerary(plan[0], [Interaction(*item) for item in plan[1:]])


# Plan, source and receiver depth, model depths, media, and the boundaries on the way as
# (medium of the incident wave, medium beyond, coefficient).
RAYS = {
    "reflection at the sea floor": (
        ["P", (500.0, "reflect", "P")], 10.0, 20.0, [0.0, 500.0, 1200.0],
        [WATER, ROCK, BASEMENT], [(WATER, ROCK, "Rpp")]),
    "P-SV-SV-P from the water to the water": (
        ["P", (500.0, "transmit", "SV"), (1200.0, "reflect", "SV"), (500.0, "transmit", "P")],
        10.0, 20.0, [0.0, 500.0, 1200.0], [WATER, ROCK, BASEMENT],
        [(WATER, ROCK, "Tps"), (ROCK, BASEMENT, "Rss"), (ROCK, WATER, "Tsp")]),
    "SV under the sea floor": (
        ["SV", (500.0, "reflect", "P")], 1100.0, 900.0, [0.0, 500.0, 1200.0],
        [WATER, ROCK, BASEMENT], [(ROCK, WATER, "Rsp")]),
    "through a magma layer": (
        ["SV", (1500.0, "transmit", "P"), (2500.0, "reflect", "P"), (1500.0, "transmit", "SV")],
        1200.0, 1100.0, [0.0, 1500.0, 2500.0], [BASEMENT, MAGMA, ROCK],
        [(BASEMENT, MAGMA, "Tsp"), (MAGMA, ROCK, "Rpp"), (MAGMA, BASEMENT, "Tps")]),
}


@pytest.mark.parametrize("gradients", [None, (0.0, 0.0, 0.2), (0.05, 0.3, 0.0)])
@pytest.mark.parametrize("name", list(RAYS))
def test_products_along_a_ray(name, gradients):
    """The product of the coefficients at the interfaces, with the velocities there."""
    plan, z_s, z_r, depths, media, meets = RAYS[name]
    model = _model(depths, media, gradients)
    outputs = {"travel_times", "ray_parameters", "trans_product", "complex_coefficient_product"}
    itinerary = _itinerary(plan)
    phases = [plan[0], *(item[2] for item in plan[1:])]
    reverse = _itinerary([phases[-1], *(
        (depth, kind, phase) for (depth, kind, _), phase in zip(plan[:0:-1], phases[-2::-1]))])
    # The velocities at the interfaces: *media* holds those at the bottom of each layer.
    at_top = {id(medium): (*model.loc[k, ["Vp", "Vs"]], medium[2])
              for k, medium in enumerate(media)}
    for offset in (0.0, 300.0, 900.0):
        ray = _trace(z_s, z_r, offset, model, itinerary=itinerary, requested=outputs)
        p, expected = ray.ray_parameters[0], 1.0
        for near, beyond, key in meets:
            # The wave meets the bottom of the upper layer and the top of the lower one.
            k_near, k_beyond = (next(k for k, m in enumerate(media) if m is x)
                                for x in (near, beyond))
            pair = [x if upper else at_top[id(x)] for x, upper in (
                (near, k_near < k_beyond), (beyond, k_beyond < k_near))]
            expected = expected * _boundary_conditions(p, *pair, key[1])[key]
        assert ray.complex_coefficient_product[0] == pytest.approx(expected, rel=1e-10)
        assert ray.trans_product[0] == pytest.approx(abs(expected), rel=1e-10)
        forward, backward = (
            _trace(*depths, offset, model, itinerary=path, requested=outputs,
                   transcoef_method="normalized").complex_coefficient_product[0]
            for depths, path in (((z_s, z_r), itinerary), ((z_r, z_s), reverse)))
        assert abs(forward) == pytest.approx(abs(backward), rel=1e-10)


def test_reflection_at_the_sea_surface():
    """A layer of air stands for the free surface: the path from the image of the source."""
    model = _model([-100.0, 0.0, 500.0], [AIR, WATER, ROCK])
    ghost = _trace(40.0, 60.0, 800.0, model, itinerary=_itinerary(["P", (0.0, "reflect", "P")]),
                   requested={"travel_times", "complex_coefficient_product"})
    assert ghost.travel_times[0] == pytest.approx(np.hypot(800.0, 100.0) / 1500.0, rel=1e-13)
    assert ghost.complex_coefficient_product[0] == pytest.approx(-1.0, abs=6e-4)


# -- S legs in a fluid --------------------------------------------------------------------------

S_LEGS = {
    "from the source": (
        10.0, 20.0, MARINE, ["S", (500.0, "reflect", "S")],
        "The S leg from the source to the interface at 500 m starts in a fluid layer (Vs = 0)."),
    "between two interfaces": (
        500.0, 1100.0, SILL, ["S", (1000.0, "transmit", "S"), (2500.0, "reflect", "S"),
                              (1500.0, "transmit", "S")],
        "The S leg from the interface at 1000 m to the interface at 2500 m enters a fluid layer "
        "(Vs = 0) at 1500 m."),
    "to the receiver": (
        800.0, 20.0, MARINE, ["S", (1200.0, "reflect", "S")],
        "The S leg from the interface at 1200 m to the receiver enters a fluid layer (Vs = 0) at "
        "500 m."),
    "from an interface": (
        10.0, 450.0, _model([0.0, 200.0, 500.0], [ROCK, WATER, ROCK]),
        ["S", (200.0, "transmit", "S")],
        "The S leg from the interface at 200 m to the receiver starts in a fluid layer (Vs = 0)."),
    "to a receiver on the interface": (
        900.0, 500.0, MARINE, ["S", (500.0, "transmit", "S")],
        "The S leg from the interface at 500 m to the receiver starts in a fluid layer (Vs = 0)."),
    "head wave": (
        10.0, 20.0, MARINE, ["S", (500.0, "head", "S")],
        "The S leg from the source to the interface at 500 m starts in a fluid layer (Vs = 0)."),
    "head wave, to the receiver": (
        900.0, 20.0, MARINE, ["S", (1200.0, "head", "S")],
        "The S leg from the interface at 1200 m to the receiver enters a fluid layer (Vs = 0) at "
        "500 m."),
}


@pytest.mark.parametrize("gradient", [0.0, 0.05])
@pytest.mark.parametrize("dip", [None, LayerDip(5.0, 30.0)])
@pytest.mark.parametrize("phase", ["SV", "SH"])
@pytest.mark.parametrize("name", list(S_LEGS))
def test_an_s_leg_in_a_fluid_is_refused(name, phase, dip, gradient):
    """The message names the leg; with a dip, it is the reason of the NaN of that pair."""
    z_s, z_r, model, plan, message = S_LEGS[name]
    if gradient:
        model = model.assign(dVp_dz=np.where(model["Vs"] == 0.0, gradient, 0.0), dVs_dz=0.0)
    itinerary = _itinerary([phase, *((depth, kind, phase) for depth, kind, _ in plan[1:])])
    message = message.replace("The S leg", f"The {phase} leg") + " A fluid carries only P waves."
    if phase == "SV" and "enters" in message:
        message += " Convert the wave to P there."
    if dip is None:
        with pytest.raises(ValueError) as error:
            _trace(z_s, z_r, 2000.0, model, itinerary=itinerary)
        assert str(error.value) == message
    else:
        if z_r == 500.0:
            z_r = dip.vertical_depth(z_r, 2000.0, 0.0)
        result = _trace(z_s, z_r, 2000.0, model, itinerary=itinerary, dip=dip)
        assert np.isnan(result.travel_times[0])
        assert result.diagnostics[0].failure_reason == message


def test_an_s_leg_of_the_lists_and_of_a_converted_head_wave_is_refused():
    lists = {"reflection": [(1200.0, "SV")], "refraction": [(500.0, "SV")]}
    with pytest.raises(ValueError, match="from the source to the interface at 500 m starts in"):
        _trace(10.0, 20.0, 2000.0, MARINE, source_phase="SV", **lists)
    with pytest.raises(ValueError, match="from the interface at 500 m to the receiver starts in"):
        _trace(10.0, 20.0, 2000.0, MARINE, **lists)
    with pytest.raises(ValueError, match="from the interface at 500 m to the receiver starts in"):
        _trace(10.0, 500.0, 2000.0, MARINE, reflection=[(500.0, "SV")])
    head = RayItinerary("P", [Interaction(500.0, "head", "SV", "P")])
    with pytest.raises(ValueError, match="from the interface at 500 m to the receiver starts in"):
        _trace(10.0, 20.0, 9000.0, MARINE, itinerary=head)


def test_s_wave_that_leaves_into_the_solid_at_a_receiver_on_the_sea_floor():
    """The receiver meets it on the interface, with the time of the P wave and the coefficient."""
    ray = _trace(10.0, 500.0, 800.0, MARINE, itinerary=_itinerary(["P", (500.0, "transmit", "SV")]),
                 requested={"travel_times", "ray_parameters", "complex_coefficient_product"})
    assert ray.travel_times[0] == pytest.approx(np.hypot(800.0, 490.0) / 1500.0, rel=1e-13)
    expected = _boundary_conditions(ray.ray_parameters[0], WATER, ROCK, "p")["Tps"]
    assert ray.complex_coefficient_product[0] == pytest.approx(expected, rel=1e-10)


def test_direct_s_waves_and_the_approximator():
    """Without a prescribed path, S gives NaN; the approximator names such pairs unreachable."""
    for mode in ({}, {"first_arrival": True}):
        result = _trace(900.0, 20.0, 700.0, MARINE, source_phase="SV", **mode)
        assert np.isnan(result.travel_times[0])
        assert "fluid" in result.diagnostics[0].failure_reason
    sources = np.array([[0.0, 0.0, 900.0]])
    receivers = np.array([[600.0, 0.0, 700.0], [700.0, 0.0, 700.0], [650.0, 0.0, 20.0],
                          [650.0, 0.0, 900.0], [650.0, 0.0, 500.0]])
    for source_depth, itinerary, reachable in (
        (900.0, None, [True, True, False, True, True]),
        (900.0, _itinerary(["SV", (1200.0, "reflect", "SV")]), [True, True, False, True, True]),
        (900.0, _itinerary(["SV", (1200.0, "reflect", "SV"), (500.0, "transmit", "P")]),
         [False, False, True, False, True]),
        (900.0, _itinerary(["SV", (500.0, "transmit", "SV")]), [False] * 5),
        (20.0, _itinerary(["P", (500.0, "reflect", "SV")]), [False] * 5),
        (20.0, None, [False] * 5),
    ):
        sources[0, 2] = source_depth
        approximator = laytracer.TravelTimeApproximator.fit(
            sources, receivers, MARINE, source_phase="SV", itinerary=itinerary,
            source_max_distance=200.0, receiver_max_distance=200.0,
        )
        prediction = approximator.predict(sources, receivers)
        np.testing.assert_array_equal(prediction.valid_mask, reachable)
        np.testing.assert_array_equal(
            prediction.reasons, np.where(reachable, "ok", "unreachable_topology"))


# -- Head waves ---------------------------------------------------------------------------------

def _head_time(offset, legs, v_n):
    """Closed-form time of a head wave with *legs* (thickness, velocity), or NaN."""
    if any(v >= v_n for _, v in legs):
        return np.nan
    if offset < sum(h * v / np.sqrt(v_n**2 - v**2) for h, v in legs):
        return np.nan
    return offset / v_n + sum(h * np.sqrt(1.0 / v**2 - 1.0 / v_n**2) for h, v in legs)


@pytest.mark.parametrize("floor, extra", [(ROCK, {"P-SV-P"}), (MUD, set())])
def test_head_waves_along_a_sea_floor(floor, extra):
    """Over a hard sea floor, whose S wave is faster than the water, P-SV-P runs too."""
    z, x = 500.0, 9000.0
    model = _model([0.0, z], [WATER, floor])
    expected = {("water", "water"): {"P-P-P"} | extra, ("water", "rock"): {"P-P-SV"},
                ("rock", "water"): {"SV-P-P"}, ("rock", "rock"): {"SV-P-SV"}}
    for ends, waves in expected.items():
        found = set()
        z_s, z_r = (z - 200.0 if end == "water" else z + 300.0 for end in ends)
        for phases in itertools.product(("P", "SV"), repeat=3):
            itinerary = RayItinerary(phases[0], [Interaction(z, "head", phases[2], phases[1])])
            legs = [(abs(z_end - z), (WATER if end == "water" else floor)[phase == "SV"])
                    for z_end, end, phase in zip((z_s, z_r), ends, phases[::2])]
            if any(v == 0.0 for _, v in legs):
                with pytest.raises(ValueError, match="A fluid carries only P waves"):
                    _trace(z_s, z_r, x, model, itinerary=itinerary)
                continue
            result = _trace(z_s, z_r, x, model, itinerary=itinerary)
            v_n = max(WATER[0], floor[0]) if phases[1] == "P" else floor[1]
            np.testing.assert_allclose(
                result.travel_times[0], _head_time(x, legs, v_n), rtol=1e-14)
            if np.isfinite(result.travel_times[0]):
                found.add("-".join(phases))
        assert found == waves, ends


def test_head_waves_along_the_boundary_of_two_fluids():
    model = _model([0.0, 500.0], [WATER, BRINE])
    wave = _trace(300.0, 200.0, 9000.0, model,
                  itinerary=RayItinerary("P", [Interaction(500.0, "head", "P")]))
    assert wave.travel_times[0] == pytest.approx(
        _head_time(9000.0, [(200.0, 1500.0), (300.0, 1500.0)], 1800.0), rel=1e-14)
    for dip in (None, LayerDip(5.0)):
        with pytest.raises(ValueError, match="No SV wave runs along the interface at depth 500:"):
            _trace(300.0, 200.0, 9000.0, model, dip=dip,
                   itinerary=RayItinerary("P", [Interaction(500.0, "head", "P", "SV")]))


@pytest.mark.parametrize("phase", ["SV", "SH"])
@pytest.mark.parametrize("gradient", [0.0, 0.3])
@pytest.mark.parametrize("solid", ["above the fluid", "below the fluid"])
def test_s_wave_between_two_points_on_a_fluid(solid, gradient, phase):
    """The points belong to the solid: T = X / Vs, with all outputs and their derivatives."""
    z, x = 500.0, 3000.0
    media = [ROCK, WATER] if solid == "above the fluid" else [WATER, ROCK]
    row = media.index(ROCK)
    model = _model([0.0, z], media)
    vs = ROCK[1]
    if gradient:
        # The S velocity decreases away from the fluid.
        g = np.array([gradient, 0.0]) if row == 0 else np.array([0.0, -gradient])
        model = model.assign(Vs=model["Vs"] - np.maximum(g, 0.0) * z, dVp_dz=0.0, dVs_dz=g)
    call = {"itinerary": RayItinerary(phase, [Interaction(z, "head", phase)])}
    modes = [call]
    if row == 0:                          # the points lie in the layer below: no direct S wave
        modes.append({"source_phase": phase, "first_arrival": True})
    for mode in modes:
        result = _trace(z, z, x, model, **mode, requested=[
            "travel_times", "tstar", "branches", "endpoint_cosines", "sensitivities"])
        assert result.travel_times[0] == pytest.approx(x / vs, rel=1e-15)
        assert result.tstar[0] == pytest.approx(x / vs / 100.0, rel=1e-15)
        assert result.branches[0] == 1
        np.testing.assert_array_equal(result.endpoint_cosines[0], 0.0)
        record = result.sensitivities[0]
        assert record.valid
        assert list(record.vs_layer_indices) == [row]
        assert record.dtravel_time_dvs[0] == pytest.approx(-x / vs**2, rel=1e-14)
        np.testing.assert_allclose(record.dtravel_time_dreceiver, [1.0 / vs, 0.0, 0.0], atol=1e-19)
        np.testing.assert_allclose(record.dtravel_time_dsource, [-1.0 / vs, 0.0, 0.0], atol=1e-19)

        def time(change):
            changed = model.copy()
            changed.loc[row, "Vs"] += change
            return _trace(z, z, x, changed, **mode).travel_times[0]

        difference = (time(1e-2) - time(-1e-2)) / 2e-2
        assert record.dtravel_time_dvs[0] == pytest.approx(difference, rel=1e-8)


# -- Velocities ---------------------------------------------------------------------------------

@pytest.mark.parametrize("column, value", [
    ("Vs", -1.0), ("Vs", np.nan), ("Vs", np.inf), ("Vp", 0.0), ("Vp", -1.0), ("Vp", np.nan),
])
def test_velocities_that_no_layer_can_have(column, value):
    """Only the columns that the phases of the call use are checked."""
    model = MARINE.copy()
    model.loc[1, column] = value
    phase = "P" if column == "Vp" else "SV"
    pair = [0.0, 0.0, 700.0], [600.0, 0.0, 1100.0]
    with pytest.raises(ValueError, match=f"The {column} column must hold finite"):
        laytracer.trace_rays(*pair, model, source_phase=phase)
    with pytest.raises(ValueError, match=f"The {column} column must hold finite"):
        laytracer.trace_all_direct_rays(*pair, model, source_phase=phase)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        other = laytracer.trace_rays(*pair, model, source_phase="P" if phase == "SV" else "SV")
    assert np.isfinite(other.travel_times[0])


def test_velocities_of_every_phase_of_an_itinerary_are_checked():
    model = MARINE.assign(Vs=[0.0, -1900.0, 3200.0])
    plan = _itinerary(["P", (1200.0, "reflect", "SV")])
    with pytest.raises(ValueError, match="The Vs column must hold finite"):
        _trace(700.0, 800.0, 600.0, model, itinerary=plan)
    with pytest.raises(ValueError, match="The Vs column must hold finite"):
        _trace(700.0, 800.0, 600.0, model, reflection=[(1200.0, "SV")])
