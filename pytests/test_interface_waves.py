"""Waves along interfaces, the first-arrival mode and channels in gradient models (#29)."""

import dataclasses
import warnings

import numpy as np
import pandas as pd
import pytest

import laytracer

OUTPUTS = [
    "travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product",
    "complex_coefficient_product", "diagnostics", "branches", "turning_layers",
    "kmah_indices",
]


def _model(depths, vp, gradients, q=100.0):
    vp = np.asarray(vp, dtype=float)
    gradients = np.asarray(gradients, dtype=float)
    q = np.asarray(q, dtype=float) * np.ones_like(vp)
    return pd.DataFrame({
        "Depth": np.asarray(depths, dtype=float), "Vp": vp, "Vs": vp / 1.732,
        "Rho": 2500.0, "Qp": q, "Qs": q / 2.0,
        "dVp_dz": gradients, "dVs_dz": gradients / 1.732,
    })


def _trace(source, receivers, model, **kw):
    kw.setdefault("verbose", False)
    kw.setdefault("n_jobs", 1)
    kw.setdefault("tol", 1e-11)
    kw.setdefault("requested", OUTPUTS)
    return laytracer.trace_rays(
        np.asarray(source, dtype=float), np.atleast_2d(np.asarray(receivers, dtype=float)),
        model, **kw,
    )


def _head(depth, phase="P"):
    return laytracer.RayItinerary(phase, (laytracer.Interaction(depth, "head", phase),))


def _line(offsets, depth=0.0):
    offsets = np.asarray(offsets, dtype=float)
    return np.column_stack([offsets, np.zeros_like(offsets), np.full_like(offsets, depth)])


# The models of Tables 1 and 3 of #29: Figure 9 of Fang and Chen (2019), and a
# transition zone without a velocity jump.
FANG_CHEN = _model([0, 100, 200, 300, 400, 500], [1800, 2400, 2600, 2700, 2850, 2000],
                   [4.0, 0.0, 1.0, 0.0, 1.5, 0.0])
TRANSITION = _model([0, 1000, 1100], [2000, 2300, 2600], [0.3, 3.0, 0.3])


# -- Independent closed forms -------------------------------------------------

def _velocity(model, layer, z):
    return model["Vp"].iat[layer] + model["dVp_dz"].iat[layer] * (z - model["Depth"].iat[layer])


def _leg(model, z, depth, v_i):
    """Offset, intercept time and t* of the leg from depth *z* to the interface at *depth*.

    The leg has the ray parameter 1/v_i.  It is None if the velocity on the
    leg reaches v_i anywhere but at the interface.
    """
    depths = model["Depth"].to_numpy()
    edges = np.concatenate([[-np.inf], depths[1:], [np.inf]])
    top, bottom = min(z, depth), max(z, depth)
    p = 1.0 / v_i
    offset = tau = tstar = 0.0
    for k in range(len(depths)):
        a, b = max(top, edges[k]), min(bottom, edges[k + 1])
        if b - a <= 1e-9:
            continue
        va, vb = _velocity(model, k, a), _velocity(model, k, b)
        g, q = model["dVp_dz"].iat[k], model["Qp"].iat[k]
        for v, end in ((va, a), (vb, b)):
            if v > v_i * (1.0 + 1e-12) or (v >= v_i and end != depth):
                return None
        ca, cb = (np.sqrt(max(1.0 - (p * v) ** 2, 0.0)) for v in (va, vb))
        if g == 0.0:
            offset += (b - a) * p * va / ca
            tau += (b - a) * ca / va
            tstar += (b - a) / (va * ca * q)
        else:
            # tau = (F(v_a) - F(v_b))/g and t* = (G(v_a) - G(v_b))/(g Q).
            G = np.log((1.0 + ca) / (p * va)), np.log((1.0 + cb) / (p * vb))
            offset += (ca - cb) / (g * p)
            tau += ((G[0] - ca) - (G[1] - cb)) / g
            tstar += (G[0] - G[1]) / (g * q)
    return offset, tau, tstar


def _interface_waves(model, z1, z2, offset):
    """Waves along interfaces by the rule of Table 4 of #29, also between the endpoints.

    Returns ``{row: (time, t*, v_i, layer that carries the wave)}``.
    """
    depths = model["Depth"].to_numpy()
    waves = {}
    for row in range(1, len(depths)):
        depth = depths[row]
        for above in (True, False, None):
            # None: the interface lies between the endpoints. The legs then decide
            # whether it has the largest velocity of the path.
            if above is None:
                if not min(z1, z2) < depth < max(z1, z2):
                    continue
            elif (above and max(z1, z2) > depth) or (not above and min(z1, z2) < depth):
                continue
            above = above is not False
            near, far = (row - 1, row) if above else (row, row - 1)
            v_near, v_far = _velocity(model, near, depth), _velocity(model, far, depth)
            v_i = max(v_near, v_far)
            # The side with v_i carries the wave, the far side if the velocity
            # has no jump, but not where its velocity increases away from the
            # interface: away is down for the far side of endpoints above it.
            glide = far if v_far >= v_near - 1e-12 * v_i else near
            away = (1.0 if above else -1.0) * (1.0 if glide == far else -1.0)
            if away * model["dVp_dz"].iat[glide] > 0.0:
                continue
            legs = [_leg(model, z, depth, v_i) for z in (z1, z2)]
            if legs[0] is None or legs[1] is None:
                continue
            critical = legs[0][0] + legs[1][0]
            if offset < critical:
                continue
            time = offset / v_i + legs[0][1] + legs[1][1]
            tstar = legs[0][2] + legs[1][2] + (offset - critical) / (v_i * model["Qp"].iat[glide])
            if row not in waves or time < waves[row][0]:
                waves[row] = (time, tstar, v_i, glide)
    return waves


# -- Tables 2 and 3 -------------------------------------------------------------

TABLE_2_OFFSETS = [300.0, 650.0, 1000.0, 1800.0, 2300.0, 2600.0]
# Table 2 of #29, from a prototype independent of LayTracer: the waves along
# interfaces (row: time) and the first arrivals.
TABLE_2_WAVES = [
    {}, {1: 0.322424}, {1: 0.468257}, {1: 0.801591},
    {1: 1.009924, 3: 0.967013}, {1: 1.134924, 3: 1.078124, 5: 1.069136},
]
TABLE_2_FIRST = [0.162083009820, 0.322423937552, 0.468257270885, 0.781166468983,
                 0.967013170449, 1.069136189205]


def test_closed_forms_reproduce_table_2():
    for offset, expected in zip(TABLE_2_OFFSETS, TABLE_2_WAVES):
        waves = _interface_waves(FANG_CHEN, 10.0, 0.0, offset)
        assert sorted(waves) == sorted(expected)
        for row, time in expected.items():
            assert waves[row][0] == pytest.approx(time, abs=5e-7)


def test_first_arrivals_of_table_2():
    result = _trace([0.0, 0.0, 10.0], _line(TABLE_2_OFFSETS), FANG_CHEN, first_arrival=True)
    np.testing.assert_allclose(result.travel_times, TABLE_2_FIRST, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(result.branches, [-1, 1, 1, -1, 3, 5])
    np.testing.assert_array_equal(result.turning_layers, [0, -1, -1, 2, -1, -1])
    np.testing.assert_array_equal(result.kmah_indices, 0)
    assert [d.method for d in result.diagnostics] == [
        "arc", "head_wave", "head_wave", "turning", "head_wave", "head_wave"]
    waves = result.branches >= 0
    np.testing.assert_allclose(1.0 / result.ray_parameters[waves],
                               [2400.0, 2400.0, 2700.0, 3000.0], rtol=1e-15)
    for name in ("spreading", "trans_product", "complex_coefficient_product"):
        assert np.all(np.isnan(getattr(result, name)[waves])), name
    assert not any(d.channel for d in result.diagnostics)


@pytest.mark.parametrize("depth, row", [(100.0, 1), (300.0, 3), (500.0, 5)])
def test_waves_along_the_interfaces_of_table_2(depth, row):
    """Where the wave does not exist, its outputs are NaN and its path is empty."""
    result = _trace([0.0, 0.0, 10.0], _line(TABLE_2_OFFSETS), FANG_CHEN, itinerary=_head(depth))
    for k, offset in enumerate(TABLE_2_OFFSETS):
        waves = _interface_waves(FANG_CHEN, 10.0, 0.0, offset)
        if row in waves:
            assert result.travel_times[k] == pytest.approx(waves[row][0], rel=1e-13)
            assert result.branches[k] == row
        else:
            assert np.isnan(result.travel_times[k])
            assert len(result.rays[k]) == 0


def test_first_arrivals_of_table_3():
    """No wave runs along an interface of the transition zone: rays that turn arrive earlier."""
    offsets = [3000.0, 5000.0, 7000.0, 8000.0]
    result = _trace([0.0, 0.0, 100.0], _line(offsets), TRANSITION, first_arrival=True)
    np.testing.assert_allclose(
        result.travel_times, [1.4775751135431, 2.4279267320218, 3.1997835399632, 3.5724033765475],
        rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(result.branches, -1)
    np.testing.assert_array_equal(result.turning_layers, [0, 0, 2, 2])


# -- Table 4: the four cases in both orientations --------------------------------

# (model, source and receiver depth, interface row, layer that carries the
# wave, v_i).  The Q of each layer differs, so that t* shows which layer
# carries the wave.
Q = [50.0, 200.0, 400.0]
TABLE_4 = {
    "head wave": (_model([0, 500, 1500], [2000, 4000, 4500], [1.0, 0.0, 0.0], Q),
                  (20.0, 80.0), 1, 1, 4000.0),
    "head wave, below": (_model([0, 1000, 2000], [4000, 2000, 2600], [0.0, 0.5, 0.0], Q),
                         (1500.0, 1200.0), 1, 0, 4000.0),
    "negative gradient": (_model([0, 500, 1500], [2000, 4000, 3000], [1.0, -0.5, 0.0], Q),
                          (20.0, 80.0), 1, 1, 4000.0),
    "negative gradient, below": (_model([0, 1000, 2000], [2500, 2000, 2600], [1.0, 0.5, 0.0], Q),
                                 (1500.0, 1200.0), 1, 0, 3500.0),
    "no jump": (_model([0, 500, 1500], [2000, 2500, 2800], [1.0, 0.0, 0.0], Q),
                (20.0, 80.0), 1, 1, 2500.0),
    "no jump, below": (_model([0, 1000, 2000], [2000, 3000, 2000], [1.0, -0.5, 0.0], Q),
                       (1500.0, 1300.0), 1, 0, 3000.0),
    "velocity maximum": (_model([0, 500, 1500], [2000, 2000, 2500], [1.0, 0.0, 0.0], Q),
                         (20.0, 100.0), 1, 0, 2500.0),
    "velocity maximum, below": (_model([0, 1000, 2000], [2000, 3000, 2200], [0.0, -1.0, 0.0], Q),
                                (1500.0, 1300.0), 1, 1, 3000.0),
}


@pytest.mark.parametrize("case", list(TABLE_4))
def test_the_cases_of_table_4(case):
    model, (z1, z2), row, glide, v_i = TABLE_4[case]
    depth = model["Depth"].iat[row]
    source, receivers = [0.0, 0.0, z1], _line([6000.0], z2)
    time, tstar, velocity, layer = _interface_waves(model, z1, z2, 6000.0)[row]
    assert (velocity, layer) == (v_i, glide)

    explicit = _trace(source, receivers, model, itinerary=_head(depth))
    assert explicit.travel_times[0] == pytest.approx(time, rel=1e-13)
    assert explicit.ray_parameters[0] == pytest.approx(1.0 / v_i, rel=1e-15)
    assert explicit.tstar[0] == pytest.approx(tstar, rel=1e-12)
    assert explicit.branches[0] == row
    for name in ("spreading", "trans_product", "complex_coefficient_product"):
        assert np.isnan(getattr(explicit, name)[0]), name

    first = _trace(source, receivers, model, first_arrival=True)
    direct = laytracer.trace_all_direct_rays(source, receivers[0], model, tol=1e-11).travel_times
    assert np.all(direct > time + 1e-9)
    assert first.branches[0] == row
    assert first.travel_times[0] == explicit.travel_times[0]
    assert first.tstar[0] == explicit.tstar[0]


@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("gradient", [0.0, 0.3])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_two_endpoints_on_an_interface_are_on_its_slower_side(side, gradient, repeated):
    """They take the side that does not carry the wave, with and without gradients (#40).

    *side* is 1 if the slower layer lies above the interface and -1 if it lies below.
    """
    depth, slow, fast, x = 1000.0, 3000.0, 5500.0, 2000.0
    upper, lower = (slow, fast) if side > 0.0 else (fast, slow)
    # The velocities at the interface are the same; the faster layer slows down away from it.
    model = _model([0.0, depth], [upper - gradient * depth, lower], [gradient, -side * gradient])
    row = 1
    if repeated:
        thin = model.iloc[[1]].assign(Vp=9000.0, Vs=5000.0)
        model = pd.concat([model.iloc[:1], thin, model.iloc[1:]], ignore_index=True)
        row = 2 if side > 0.0 else 1
    if gradient == 0.0:
        model = model.drop(columns=["dVp_dz", "dVs_dz"])
    # Without gradients, the direct wave in the lower layer is as early as the wave along its top.
    modes = [{"itinerary": _head(depth)}]
    if side < 0.0 or gradient != 0.0:
        modes.append({"first_arrival": True})
    cosine, p = np.sqrt(1.0 - (slow / fast) ** 2), 1.0 / fast
    for mode in modes:
        result = _trace([0.0, 0.0, depth], _line([x], depth), model, **mode, requested=[
            "travel_times", "branches", "endpoint_cosines", "wavefront_curvatures",
            "sensitivities"])
        assert result.travel_times[0] == pytest.approx(x / fast, rel=1e-15)
        assert result.branches[0] == row
        np.testing.assert_allclose(result.endpoint_cosines[0], cosine, rtol=1e-14)
        np.testing.assert_allclose(
            result.wavefront_curvatures[0],
            [[side * p**2 * slow * gradient / cosine, p * slow / x]] * 2, rtol=1e-13)
        record = result.sensitivities[0]
        assert record.dtravel_time_dsource[2] == pytest.approx(-side * cosine / slow, rel=1e-14)
        assert record.dtravel_time_dreceiver[2] == pytest.approx(-side * cosine / slow, rel=1e-14)
        carrier = len(model) - 1 if side > 0.0 else 0
        assert list(record.vp_layer_indices) == [carrier]
        assert record.dtravel_time_dvp[0] == pytest.approx(-x / fast**2, rel=1e-14)


def test_two_endpoints_on_the_base_of_a_solid_over_a_fluid():
    """No S wave runs in the fluid, so the endpoints of an S wave belong to the solid."""
    model = _model([0.0, 1000.0], [4000.0, 1500.0], [0.5, 0.0]).assign(
        Vs=[1500.0, 0.0], dVs_dz=[0.5, 0.0])
    x, vs = 3000.0, 2000.0
    result = _trace([0.0, 0.0, 1000.0], _line([x], 1000.0), model, itinerary=_head(1000.0, "SV"),
                    requested=["travel_times", "endpoint_cosines", "sensitivities"])
    assert result.travel_times[0] == pytest.approx(x / vs, rel=1e-15)
    np.testing.assert_array_equal(result.endpoint_cosines[0], 0.0)
    assert result.sensitivities[0].dtravel_time_dvs[0] == pytest.approx(-x / vs**2, rel=1e-14)


EXCLUDED = {
    "head wave": (_model([0, 500, 1500], [2000, 4000, 4500], [1.0, 0.5, 0.0]), 500.0, 20.0),
    "head wave, below": (_model([0, 1000, 2000], [4000, 2000, 2600], [-0.5, 0.5, 0.0]),
                         1000.0, 1500.0),
    "no jump": (_model([0, 500, 1500], [2000, 2500, 2800], [1.0, 0.5, 0.0]), 500.0, 20.0),
    "velocity maximum": (_model([0, 500, 1500], [3000, 2000, 2500], [-0.5, 0.0, 0.0]), 500.0, 20.0),
    "Table 1, 200 m": (FANG_CHEN, 200.0, 10.0),
    "Table 1, 400 m": (FANG_CHEN, 400.0, 10.0),
    "Table 3, 1000 m": (TRANSITION, 1000.0, 100.0),
    "Table 3, 1100 m": (TRANSITION, 1100.0, 100.0),
}


@pytest.mark.parametrize("case", list(EXCLUDED))
def test_waves_where_the_velocity_increases_away_are_never_returned(case):
    """On the side with v_i, the velocity increases away from these interfaces."""
    model, depth, z = EXCLUDED[case]
    receivers = _line(np.linspace(500.0, 9000.0, 18), z)
    with pytest.raises(ValueError, match="increases away"):
        _trace([0.0, 0.0, z], receivers, model, itinerary=_head(depth))
    row = int(np.flatnonzero(model["Depth"].to_numpy() == depth)[0])
    first = _trace([0.0, 0.0, z], receivers, model, first_arrival=True)
    assert row not in first.branches


# -- First arrivals: exact times, thin layers, modes ------------------------------

def _random_model(rng):
    """Layers with weak and strong gradients and velocity jumps, as in
    test_turning_rays.py.  The last layer is constant."""
    n = int(rng.integers(5, 9))
    depths = np.concatenate([[0.0], np.cumsum(rng.uniform(100.0, 600.0, n - 1))])
    gradients = rng.choice([0.0, -0.8, 0.2, 0.5, 1.0, 3.0, 5.0], n,
                           p=[0.1, 0.1, 0.2, 0.2, 0.15, 0.15, 0.1])
    gradients[0], gradients[-1] = abs(gradients[0]), 0.0
    vp = np.empty(n)
    vp[0] = rng.uniform(1500.0, 2500.0)
    for k in range(1, n):
        bottom = vp[k - 1] + gradients[k - 1] * (depths[k] - depths[k - 1])
        vp[k] = max(bottom + rng.uniform(-300.0, 400.0), 1200.0)
    return _model(depths, vp, gradients)


def test_first_arrival_is_the_earliest_exact_arrival():
    """The candidates are all rays of the direct wave and the closed forms above."""
    rng = np.random.default_rng(2919)
    earliest = {"direct": 0, "interface": 0, "none": 0}
    for _ in range(10):
        model = _random_model(rng)
        bottom = float(model["Depth"].iat[-1])
        for _ in range(3):
            z1 = rng.uniform(0.0, bottom + 300.0)
            z2 = 0.0 if rng.random() < 0.5 else rng.uniform(0.0, bottom)
            offsets = np.sort(rng.uniform(100.0, 9000.0, 6))
            result = _trace([0.0, 0.0, z1], _line(offsets, z2), model, first_arrival=True,
                            requested=["travel_times", "branches", "turning_layers"])
            for k, offset in enumerate(offsets):
                rays = laytracer.trace_all_direct_rays(
                    [0.0, 0.0, z1], [offset, 0.0, z2], model, tol=1e-11,
                    requested=["travel_times", "turning_layers"])
                waves = _interface_waves(model, z1, z2, offset)
                candidates = sorted(
                    [(t, -1, int(m)) for t, m in zip(rays.travel_times, rays.turning_layers)]
                    + [(wave[0], row, -1) for row, wave in waves.items()])
                if not candidates:
                    assert np.isnan(result.travel_times[k])
                    earliest["none"] += 1
                    continue
                assert abs(result.travel_times[k] - candidates[0][0]) <= 1e-9
                if len(candidates) == 1 or candidates[1][0] - candidates[0][0] > 1e-9:
                    assert (result.branches[k], result.turning_layers[k]) == candidates[0][1:]
                earliest["interface" if candidates[0][1] >= 0 else "direct"] += 1
    assert earliest["direct"] > 20 and earliest["interface"] > 20, earliest


def test_repeated_depths_change_no_output():
    """A layer without thickness is passed over, whatever its velocity and gradient."""
    rng = np.random.default_rng(24)
    names = [name for name in OUTPUTS if name not in ("rays", "diagnostics", "branches",
                                                      "turning_layers")]
    seen = {"first arrival": 0, "itinerary": 0, "turning": 0}
    for _ in range(25):
        model = _random_model(rng)
        k = int(rng.integers(1, len(model)))
        depth = float(model["Depth"].iat[k])
        thin = model.iloc[[k]].assign(Vp=9000.0, Vs=5000.0, dVp_dz=-40.0, dVs_dz=-20.0)
        repeated = pd.concat([model.iloc[:k], thin, model.iloc[k:]], ignore_index=True)
        rows = np.delete(np.arange(len(repeated)), k)    # rows of the layers of *model* in it
        low, high = (0.0, depth) if rng.random() < 0.5 else (depth, depth + 400.0)
        source = [0.0, 0.0, rng.uniform(low, high)]
        receivers = _line(np.sort(rng.uniform(100.0, 6000.0, 6)), rng.uniform(low, high))
        for mode in ({"first_arrival": True}, {"itinerary": _head(depth)}):
            try:
                expected = _trace(source, receivers, model, **mode)
            except ValueError:      # the velocity increases away from the interface
                with pytest.raises(ValueError, match="increases away"):
                    _trace(source, receivers, repeated, **mode)
                continue
            result = _trace(source, receivers, repeated, **mode)
            for name in names:
                np.testing.assert_allclose(getattr(result, name), getattr(expected, name),
                                           rtol=1e-11, err_msg=name)
            for i in range(len(receivers)):
                branch, layer = expected.branches[i], expected.turning_layers[i]
                assert (result.branches[i] >= 0) == (branch >= 0)
                if branch >= 0:
                    assert repeated["Depth"].iat[result.branches[i]] == model["Depth"].iat[branch]
                assert result.turning_layers[i] == (rows[layer] if layer >= 0 else -1)
                if expected.diagnostics[i] is not None:
                    assert result.diagnostics[i].channel == expected.diagnostics[i].channel
                    assert result.diagnostics[i].branch_edge_distance == pytest.approx(
                        expected.diagnostics[i].branch_edge_distance, rel=1e-9, abs=1e-6,
                        nan_ok=True)
            waves = np.isfinite(expected.travel_times) & (expected.branches >= 0)
            seen["first arrival" if "first_arrival" in mode else "itinerary"] += np.sum(waves)
            seen["turning"] += np.sum(expected.turning_layers >= 0)
    assert min(seen.values()) > 10, seen


@pytest.mark.parametrize("vs, gradients, z_src, z_rcv, solid", [
    ([800.0, 0.0, 1200.0, 2600.0], [1.0, 0.0, 1.5, 0.0], 50.0, 120.0, slice(0, 1)),
    ([2600.0, 1900.0, 0.0, 1000.0], [0.0, -1.5, 0.0, 0.8], 950.0, 1200.0, slice(3, 4)),
])
def test_s_waves_stop_at_a_fluid_layer(vs, gradients, z_src, z_rcv, solid):
    """The layers beyond a fluid layer (Vs = 0) change nothing, and no warning is raised."""
    depths = [0.0, 300.0, 600.0, 900.0]
    model = _model(depths, [5000.0] * 4, [0.0] * 4).assign(Vs=vs, dVs_dz=gradients)
    # The reference has the layers on the side of the endpoints, next to a very slow layer
    slow = model.assign(Vs=1.0, dVs_dz=0.0)
    slow.loc[model.index[solid], ["Vs", "dVs_dz"]] = model.loc[model.index[solid], ["Vs", "dVs_dz"]]
    receivers = _line(np.linspace(100.0, 6000.0, 15), z_rcv)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for mode in ({}, {"first_arrival": True}):
            result, expected = (
                _trace([0.0, 0.0, z_src], receivers, m, source_phase="S", **mode)
                for m in (model, slow)
            )
            assert np.any(np.isfinite(expected.travel_times))
            for name in ("travel_times", "ray_parameters", "branches", "turning_layers"):
                np.testing.assert_allclose(getattr(result, name), getattr(expected, name),
                                           rtol=1e-12, err_msg=name)


def _thin_layers(model, dz):
    """Split each gradient layer into layers of thickness *dz*, with the
    velocity at their middle.  The last layer must be constant."""
    depths = model["Depth"].to_numpy()
    rows = []
    for k in range(len(model)):
        layer = model.iloc[k].to_dict()
        if layer["dVp_dz"] == 0.0 and layer["dVs_dz"] == 0.0:
            rows.append(layer)
            continue
        for top in np.arange(depths[k], depths[k + 1] - 0.5 * dz, dz):
            middle = top + 0.5 * dz - depths[k]
            rows.append({**layer, "Depth": top, "Vp": layer["Vp"] + layer["dVp_dz"] * middle,
                         "Vs": layer["Vs"] + layer["dVs_dz"] * middle})
    return pd.DataFrame(rows).drop(columns=["dVp_dz", "dVs_dz"])


@pytest.mark.parametrize("model, depth, offsets", [
    (FANG_CHEN, 10.0, TABLE_2_OFFSETS),
    (TABLE_4["negative gradient"][0], 50.0, [1500.0, 3000.0, 5000.0]),
    (TABLE_4["velocity maximum"][0], 50.0, [1500.0, 4000.0, 6000.0]),
])
def test_thin_layer_first_arrivals_converge(model, depth, offsets):
    """The first arrival of thin constant layers converges to the exact one.

    Where the wave runs in a gradient layer, the thin layer next to the
    interface is slower by g dz/2, and the error grows with the offset.  Near
    the start of such a wave, the error changes sign as dz decreases, so the
    offsets avoid it.
    """
    exact = _trace([0.0, 0.0, depth], _line(offsets), model, first_arrival=True,
                   requested=["travel_times"]).travel_times
    errors = [np.abs(_trace([0.0, 0.0, depth], _line(offsets), _thin_layers(model, dz),
                            first_arrival=True, requested=["travel_times"]).travel_times - exact)
              for dz in (1.0, 0.25)]
    assert np.all((errors[1] <= 0.5 * errors[0]) | (errors[1] < 1e-8)), errors
    assert np.all(errors[0] < 5e-4), errors


@pytest.mark.parametrize("model, z1, z2, offsets", [
    (FANG_CHEN, 10.0, 0.0, TABLE_2_OFFSETS),
    (TABLE_4["no jump, below"][0], 1500.0, 1300.0, [3000.0, 6000.0]),
    (TABLE_4["velocity maximum, below"][0], 1500.0, 1300.0, [3000.0, 6000.0]),
])
def test_first_arrivals_are_reciprocal(model, z1, z2, offsets):
    for offset in offsets:
        forward = _trace([0.0, 0.0, z1], [[offset, 0.0, z2]], model, first_arrival=True)
        backward = _trace([offset, 0.0, z2], [[0.0, 0.0, z1]], model, first_arrival=True)
        assert backward.travel_times[0] == pytest.approx(forward.travel_times[0], rel=1e-13)
        assert backward.tstar[0] == pytest.approx(forward.tstar[0], rel=1e-12)
        assert backward.branches[0] == forward.branches[0]
        assert backward.turning_layers[0] == forward.turning_layers[0]


def test_first_arrivals_in_every_mode():
    receivers = _line(np.linspace(200.0, 3000.0, 40))
    sequential = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, first_arrival=True)
    parallel = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, first_arrival=True, n_jobs=2,
                      sequential_limit=1, backend="threading")
    phases = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, first_arrival=True,
                    source_phase=["P", "SV", "SH"])
    assert set(sequential.branches) == {-1, 1, 3, 5}
    for name in ("travel_times", "tstar", "branches", "turning_layers", "kmah_indices"):
        np.testing.assert_array_equal(getattr(parallel, name), getattr(sequential, name))
        np.testing.assert_array_equal(getattr(phases["P"], name), getattr(sequential, name))
        np.testing.assert_array_equal(getattr(phases["SV"], name), getattr(phases["SH"], name))
    assert [d.channel for d in parallel.diagnostics] == [d.channel for d in sequential.diagnostics]


# -- Channels ----------------------------------------------------------------------

# A layer whose velocity increases upward above a slower layer, and a layer
# whose velocity increases downward below it.
CHANNEL = _model([0, 400, 600], [3000, 2500, 2600], [-1.0, 0.0, 1.0])


def test_a_pair_in_a_channel_sets_the_flag():
    """The rays with more turning points are later arrivals, so there is no warning."""
    receivers = _line([1000.0, 3000.0], 500.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        direct = _trace([0.0, 0.0, 500.0], receivers, CHANNEL)
    assert all(d.channel for d in direct.diagnostics)
    rays = laytracer.trace_all_direct_rays([0.0, 0.0, 500.0], receivers[1], CHANNEL,
                                           requested=["travel_times", "diagnostics"])
    assert len(rays.diagnostics) > 1 and all(d.channel for d in rays.diagnostics)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = _trace([0.0, 0.0, 500.0], receivers, CHANNEL, first_arrival=True)
    assert all(d.channel for d in first.diagnostics)
    assert np.all(np.isfinite(first.travel_times))


@pytest.mark.parametrize("model, depth", [
    (FANG_CHEN, 10.0), (TRANSITION, 100.0), (TABLE_4["no jump, below"][0], 1500.0),
])
def test_no_channel_no_flag(model, depth):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _trace([0.0, 0.0, depth], _line([1000.0, 3000.0]), model, first_arrival=True)
    assert not any(d.channel for d in result.diagnostics)


# -- Sensitivities -------------------------------------------------------------------

def _analytic(model, source, receiver, depth):
    """Derivatives of time and ray parameter, by (column, row) or (endpoint, axis)."""
    result = _trace(source, [receiver], model, itinerary=_head(depth),
                    requested=["travel_times", "sensitivities"])
    record = result.sensitivities[0]
    assert record.valid, record.reason
    out = {}
    for j, row in enumerate(record.vp_layer_indices):
        out["Vp", row] = (record.dtravel_time_dvp[j], record.dray_parameter_dvp[j])
        out["dVp_dz", row] = (record.dtravel_time_dvp_gradient[j],
                              record.dray_parameter_dvp_gradient[j])
    for j, row in enumerate(record.interface_indices):
        out["Depth", row] = (record.dtravel_time_dinterface_depths[j],
                             record.dray_parameter_dinterface_depths[j])
    for axis in range(3):
        out["source", axis] = (record.dtravel_time_dsource[axis],
                               record.dray_parameter_dsource[axis])
        out["receiver", axis] = (record.dtravel_time_dreceiver[axis],
                                 record.dray_parameter_dreceiver[axis])
    return out


STEPS = {"Vp": 1e-3, "dVp_dz": 1e-5, "Depth": 1e-3, "source": 1e-3, "receiver": 1e-3}


def _changed(model, source, receiver, depth, key, step):
    """Time and ray parameter of the wave along *depth* after one change."""
    name, index = key
    model = model.copy()
    source, receiver = np.array(source, dtype=float), np.array(receiver, dtype=float)
    if name == "source":
        source[index] += step
    elif name == "receiver":
        receiver[index] += step
    else:
        if name == "Depth" and model["Depth"].iat[index] == depth:
            depth += step
        model.loc[index, name] += step
    result = _trace(source, [receiver], model, itinerary=_head(depth),
                    requested=["travel_times", "ray_parameters"])
    return np.array([result.travel_times[0], result.ray_parameters[0]])


def _central(model, source, receiver, depth, key):
    step = STEPS[key[0]]
    plus = _changed(model, source, receiver, depth, key, step)
    return (plus - _changed(model, source, receiver, depth, key, -step)) / (2.0 * step)


# Waves in the gradient layer 500-1500 m, whose top no leg reaches, and waves
# along an interface between the endpoints.
CARRIED = _model([0, 500, 1500], [2000, 2000, 2200], [0.0, 0.5, 0.0])
BETWEEN = _model([0, 600, 1000, 3000], [1800, 2100, 2200, 5000], [0.3, 0.6, 0.0, 0.0])
SENSITIVITY_CASES = {
    "Table 1, 500 m": (FANG_CHEN, 500.0, [0.0, 0.0, 10.0], [2590.0, 200.0, 0.0]),
    "carrying layer above": (CARRIED, 1500.0, [0.0, 0.0, 1700.0], [9000.0, 300.0, 1800.0]),
    "between": (BETWEEN, 1000.0, [0.0, 0.0, 100.0], [9000.0, 300.0, 1700.0]),
    "between, upward": (BETWEEN, 1000.0, [0.0, 0.0, 1700.0], [9000.0, 300.0, 700.0]),
}


@pytest.mark.parametrize("case", [
    "negative gradient", "negative gradient, below", "velocity maximum", "velocity maximum, below",
    *SENSITIVITY_CASES,
])
def test_sensitivities_match_central_differences(case):
    """Along 500 m in Table 1, the wave runs in the layer 400-500 m: the
    depths of both its interfaces change the velocity of the wave."""
    if case in SENSITIVITY_CASES:
        model, depth, source, receiver = SENSITIVITY_CASES[case]
    else:
        model, (z1, z2), row, _, _ = TABLE_4[case]
        depth = model["Depth"].iat[row]
        source, receiver = [0.0, 0.0, z1], [6000.0, 300.0, z2]
    analytic = _analytic(model, source, receiver, depth)
    # A row that the record leaves out must have no effect.
    keys = [(name, row) for name in ("Vp", "dVp_dz", "Depth") for row in range(len(model))]
    keys = [key for key in keys if key != ("Depth", 0)]
    keys += [(name, axis) for name in ("source", "receiver") for axis in range(3)]
    assert set(analytic) <= set(keys)
    for key in keys:
        time, parameter = analytic.get(key, (0.0, 0.0))
        fd = _central(model, source, receiver, depth, key)
        assert time == pytest.approx(fd[0], rel=1e-6, abs=1e-11), key
        assert parameter == pytest.approx(fd[1], rel=1e-6, abs=1e-15), key


# Changes that keep the wave along 300 m in Table 1 in the layer below it.
ONE_SIDED = {("Vp", 2): -1.0, ("dVp_dz", 2): -1.0, ("Depth", 2): 1.0,
             ("Vp", 3): 1.0, ("dVp_dz", 3): -1.0, ("Depth", 3): -1.0}


def test_sensitivities_without_a_velocity_jump_are_one_sided():
    """The velocity has no jump at 300 m in Table 1.  The derivatives with
    respect to the velocity lines of the two layers there hold for changes
    that keep the wave in the layer below.  Because the legs end at the
    critical angle, their one-sided differences converge as the square root
    of the step."""
    source, receiver = [0.0, 0.0, 10.0], [2500.0, 0.0, 0.0]
    analytic = _analytic(FANG_CHEN, source, receiver, 300.0)
    assert set(ONE_SIDED) <= set(analytic)
    base = _changed(FANG_CHEN, source, receiver, 300.0, ("source", 0), 0.0)
    for key, (time, parameter) in analytic.items():
        if key not in ONE_SIDED:
            fd = _central(FANG_CHEN, source, receiver, 300.0, key)
            assert time == pytest.approx(fd[0], rel=1e-6, abs=1e-12), key
            assert parameter == pytest.approx(fd[1], rel=1e-6, abs=1e-15), key
            continue
        errors = []
        for step in STEPS[key[0]] * ONE_SIDED[key] * np.array([1.0, 1e-2, 1e-4]):
            fd = (_changed(FANG_CHEN, source, receiver, 300.0, key, step) - base) / step
            if not errors:
                assert parameter == pytest.approx(fd[1], rel=1e-6, abs=1e-15), key
            errors.append((abs(fd[0] - time), 1e-15 / abs(step)))
        for (coarse, _), (fine, roundoff) in zip(errors, errors[1:]):
            assert fine <= 0.2 * coarse + 4.0 * roundoff, (key, errors)


def test_first_arrival_sensitivities_are_those_of_the_wave():
    receivers = _line([650.0, 2300.0, 2600.0])
    first = _trace([0.0, 0.0, 10.0], receivers, FANG_CHEN, first_arrival=True,
                   requested=["travel_times", "sensitivities"])
    for k, depth in enumerate([100.0, 300.0, 500.0]):
        explicit = _trace([0.0, 0.0, 10.0], receivers[k], FANG_CHEN, itinerary=_head(depth),
                          requested=["travel_times", "sensitivities"]).sensitivities[0]
        assert explicit.valid
        for field in dataclasses.fields(explicit):
            np.testing.assert_array_equal(getattr(first.sensitivities[k], field.name),
                                          getattr(explicit, field.name), err_msg=field.name)


# -- First arrivals against all paths, without a list of rays or waves ----------------------

def _earliest_path_time(model, z1, z2, offset, n=60):
    """Least time of all paths between two points of a horizontally layered medium.

    A path covers the depths between the endpoints once and goes down or up
    to a depth D and back.  For given D, its least time is the maximum of
    p X + tau(p) over 0 <= p <= 1/v, with the largest velocity v on the way:
    the dual of a convex problem.  An interface on the way counts with the
    velocities on both of its sides.
    """
    tops, count = model["Depth"].to_numpy(), len(model)
    edges = np.concatenate([[-np.inf], tops[1:], [np.inf]])
    z_min, z_max = min(z1, z2), max(z1, z2)

    def cross(a, b):
        """Velocities at both ends, thickness and gradient of the layers from a to b."""
        parts = [(k, max(a, edges[k]), min(b, edges[k + 1])) for k in range(count)]
        return [(_velocity(model, k, t), _velocity(model, k, u), u - t, model["dVp_dz"].iat[k])
                for k, t, u in parts if u - t > 1e-9]

    def leg(p, va, vb, h, g):
        ca, cb = (np.sqrt(max(1.0 - (p * v) ** 2, 0.0)) for v in (va, vb))
        if g == 0.0:
            return h * ca / va, h * p * va / ca if ca > 0.0 else np.inf
        primitive = [c - np.log((1.0 + c) / (p * v)) for c, v in ((ca, va), (cb, vb))]
        return (primitive[1] - primitive[0]) / g, (ca - cb) / (g * p)

    def least_time(depth):
        down = depth > z_max
        legs = 2 * (cross(z_max, depth) if down else cross(depth, z_min))
        legs += cross(z_min, z_max)
        if any(min(va, vb) <= 0.0 for va, vb, _, _ in legs):
            return np.inf                               # far up a positive gradient
        touched = [z for z in (z_min, z_max, depth, *tops[1:])
                   if min(z_min, depth) <= z <= max(z_max, depth)]
        fastest = max([v for va, vb, _, _ in legs for v in (va, vb)] + [
            _velocity(model, k, z) for z in touched for k in range(count)
            if edges[k] <= z <= edges[k + 1]])
        low, high = 0.0, 1.0 / fastest
        if sum(leg(high, *part)[1] for part in legs) > offset:
            for _ in range(60):
                p = 0.5 * (low + high)
                if sum(leg(p, *part)[1] for part in legs) < offset:
                    low = p
                else:
                    high = p
        return high * offset + sum(leg(high, *part)[0] for part in legs)

    best = least_time(z_max)
    deepest, highest = max(z_max, tops[-1]) + 2.0 * offset, min(z_min, tops[1]) - 2.0 * offset
    for ends in (np.sort([z_max, deepest, *tops[tops > z_max]]),
                 np.sort([highest, z_min, *tops[1:][tops[1:] < z_min]])[::-1]):
        for a, b in zip(ends[:-1], ends[1:]):
            depths = np.linspace(a, b, n)
            times = [least_time(z) for z in depths]
            k = int(np.argmin(times))
            a, b = depths[max(k - 1, 0)], depths[min(k + 1, n - 1)]
            for _ in range(40):                         # golden section
                c, d = a + 0.381966 * (b - a), a + 0.618034 * (b - a)
                a, b = (a, d) if least_time(c) < least_time(d) else (c, b)
            best = min(best, times[k], least_time(0.5 * (a + b)))
    return best


@pytest.mark.parametrize("model, z1, z2, offset, branch", [
    # The largest velocity of the path is at an interface between the endpoints.
    (_model([0, 1000, 3000], [2000, 2200, 5000], [0.5, 0.0, 0.0]), 0.0, 1500.0, 4000.0, 1),
    (_model([0, 800, 1500], [2000, 3500, 3000], [0.2, -0.5, 0.0]), 1700.0, 300.0, 6000.0, 1),
    (_model([0, 700, 1500], [2000, 2400, 2500], [0.8, 0.0, 0.0]), 1200.0, 200.0, 5000.0, 1),
    # Two interfaces have the largest velocity, and the source lies between them, or on one of them.
    (_model([0, 1000, 2000], [2000, 2000, 2000], [1.0, 1.0, 0.0]), 300.0, 2400.0, 7000.0, 2),
    (_model([0, 1000, 1500, 2000], [2000, 3000, 2500, 3000], [1.0, -1.0, 1.0, -1.0]),
     1000.0, 2400.0, 8000.0, 3),
    # Endpoints above the first row, where the first layer continues.
    (_model([0, 500], [2000, 3500], [0.5, 0.0]), -300.0, -300.0, 2500.0, -1),
    (_model([0, 500], [2000, 3500], [0.5, 0.0]), -300.0, -300.0, 4000.0, 1),
    # A low-velocity channel.
    (_model([0, 400, 600], [3000, 2500, 2600], [-1.0, 0.0, 1.0]), 500.0, 450.0, 3000.0, -1),
], ids=["maximum above", "maximum below", "maximum, receiver above", "two maxima",
        "source on a maximum", "above the first row", "above the first row, far", "channel"])
def test_first_arrival_is_the_earliest_of_all_paths(model, z1, z2, offset, branch):
    result = _trace([0.0, 0.0, z1], _line([offset], z2), model, first_arrival=True)
    expected = _earliest_path_time(model, z1, z2, offset)
    assert result.travel_times[0] == pytest.approx(expected, rel=1e-8)
    assert result.branches[0] == branch


def test_wave_between_the_endpoints_continues_the_ray_without_a_turning_point():
    """It starts at the largest offset of that ray, with the same time and ray parameter."""
    model = _model([0, 1000, 3000], [2000, 2200, 5000], [0.5, 0.0, 0.0])
    source, itinerary = [0.0, 0.0, 200.0], _head(1000.0)
    largest = _trace(source, _line([10.0], 1500.0), model).diagnostics[0].branch_edge_distance + 10.0
    receivers = _line([largest - 1.0, largest + 1e-6, largest + 2000.0], 1500.0)
    wave = _trace(source, receivers, model, itinerary=itinerary)
    ray = _trace(source, _line([largest - 1e-6], 1500.0), model)
    assert np.isnan(wave.travel_times[0])
    assert wave.travel_times[1] == pytest.approx(ray.travel_times[0], rel=1e-9)
    np.testing.assert_allclose(wave.ray_parameters[1:], 1.0 / 2500.0, rtol=1e-14)
    np.testing.assert_allclose(ray.ray_parameters, 1.0 / 2500.0, rtol=1e-6)
    assert wave.travel_times[2] - wave.travel_times[1] == pytest.approx(2000.0 / 2500.0, abs=1e-8)
    path = wave.rays[2]
    np.testing.assert_allclose(path[[0, -1]], [source, receivers[2]])
    assert np.count_nonzero(np.abs(path[:, 2] - 1000.0) < 1e-9) >= 2 and np.all(np.diff(path[:, 2]) >= 0.0)


@pytest.mark.parametrize("error", [-1e-12, 0.0, 1e-12])
@pytest.mark.parametrize("depths, vp, gradients, z, row", [
    ([0, 1000, 2000], [2000, 2000, 2000], [1.0, 1.0, 0.0], 300.0, 2),
    ([0, 1000, 1500, 2000], [2000, 3000, 2500, 3000], [1.0, -1.0, 1.0, -1.0], 1000.0, 3),
], ids=["between the endpoints", "one at the source"])
def test_waves_along_two_equal_maxima(depths, vp, gradients, z, row, error):
    """They have the same time, and the first arrival runs along the deeper one.

    A rounding error makes the velocity of one of them larger.
    """
    model = _model(depths, np.add(vp, [0.0, error, 0.0, 0.0][:len(vp)]), gradients)
    source, receivers = [0.0, 0.0, z], _line([7000.0], 2400.0)
    first = _trace(source, receivers, model, first_arrival=True,
                   requested=["travel_times", "branches", "endpoint_cosines"])
    waves = [_trace(source, receivers, model, itinerary=_head(z)) for z in (1000.0, 2000.0)]
    times = [wave.travel_times[0] for wave in waves]
    np.testing.assert_allclose(times, first.travel_times[0], rtol=1e-14)
    assert [wave.branches[0] for wave in waves] == [1, row] and first.branches[0] == row
    assert np.isfinite(first.endpoint_cosines).all()


@pytest.mark.parametrize("seed", range(4))
def test_every_pair_of_points_has_a_first_arrival(seed):
    """Its time is the least time of all paths, so that it is continuous in the velocities.

    The layers begin and end with one of four velocities, or differ a little from them.
    """
    rng = np.random.default_rng(seed)
    for _ in range(5):
        n = int(rng.integers(3, 8))
        depths = np.append(0.0, np.cumsum(rng.choice([100.0, 250.0, 500.0], n - 1)))
        ends = rng.choice([2000.0, 2500.0, 3000.0, 3500.0], (2, n))
        ends[1, -1] = max(ends[:, -1])
        source = [0.0, 0.0, rng.choice(depths)]
        receivers = _line(10.0 ** rng.uniform(2.0, 4.3, 60))
        receivers[:, 2] = rng.choice(np.append(depths, depths[1:] - 30.0), 60)
        times = [_trace(source, receivers, _model(depths, top, (bottom - top) / np.append(
            np.diff(depths), 1000.0)), first_arrival=True, requested=["travel_times"]).travel_times
            for top, bottom in (ends, ends * (1.0 + rng.uniform(-1e-9, 1e-9, (2, n))))]
        np.testing.assert_allclose(*times, rtol=1e-8, equal_nan=False)


def test_no_wave_before_its_critical_offset_above_the_first_row():
    """The legs from endpoints above the first row are complete."""
    model = _model([0, 500], [2000, 3500], [0.5, 0.0])
    lowered = _model([0, 800], [1850, 3500], [0.5, 0.0])       # the same medium, 300 m deeper
    offsets = [900.0, 1100.0, 1200.0, 3000.0]
    actual, expected = (
        _trace([0.0, 0.0, z], _line(offsets, z), m, itinerary=_head(depth))
        for m, z, depth in ((model, -300.0, 500.0), (lowered, 0.0, 800.0))
    )
    np.testing.assert_array_equal(np.isfinite(expected.travel_times), [False, False, True, True])
    np.testing.assert_allclose(actual.travel_times, expected.travel_times, rtol=1e-13)
