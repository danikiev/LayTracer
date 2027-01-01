"""Batch solver for itineraries with a head wave: the results of the code that traces one ray.

Issues #48 and #49.  ``test_converted_head_waves.py`` has the closed forms and the plans of the
waves.
"""

import numpy as np
import pandas as pd
import pytest
from test_batch import ARRAYS, RECORDS, _assert_agree, _assert_same, _bits, _one_by_one, _trace
from test_converted_head_waves import _itinerary

import laytracer
from laytracer import LayerDip
from laytracer.api import TRACE_OUTPUTS, _to_user_frame

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")

DIP = LayerDip(25.0, 130.0, (100.0, 200.0))
# The fourth row has no thickness, and its velocities are of no use.
MODEL = pd.DataFrame({
    "Depth": [0.0, 300.0, 700.0, 1100.0, 1100.0, 1600.0, 2000.0, 2600.0],
    "Vp": [1800.0, 2200.0, 2000.0, 9000.0, 2500.0, 2700.0, 5200.0, 4200.0],
    "Vs": [900.0, 1200.0, 1000.0, 5000.0, 1400.0, 1500.0, 2900.0, 2300.0],
    "Rho": [2000.0, 2100.0, 2050.0, 3000.0, 2200.0, 2250.0, 2700.0, 2600.0],
    "Qp": [40.0, 60.0, 50.0, 300.0, 70.0, 80.0, 200.0, 150.0],
    "Qs": [20.0, 30.0, 25.0, 150.0, 35.0, 40.0, 100.0, 75.0],
})
# Plan of each wave, and the depths between which its sources and its receivers lie
ABOVE, INSIDE, BELOW = (0.0, 2000.0), (2000.0, 2600.0), (2600.0, 3400.0)
CASES = {
    "P": (["P", (2000.0, "P"), "P"], ABOVE, ABOVE),
    "SH": (["SH", (2000.0, "SH"), "SH"], ABOVE, ABOVE),
    "P-SV-P": (["P", (2000.0, "SV"), "P"], ABOVE, ABOVE),
    "P from below": (["P", (2600.0, "P"), "P"], BELOW, BELOW),
    "P-P-SV down": (["P", (2000.0, "P"), "SV"], ABOVE, INSIDE),
    "SV-P-P up": (["SV", (2000.0, "P"), "P"], INSIDE, ABOVE),
    "more conversions": (
        ["SV", 300.0, "P", 1100.0, "SV", (2000.0, "P"), "P", 1600.0, "SV", 700.0, "P"],
        (0.0, 300.0), (0.0, 700.0),
    ),
}


def _with_gradients(case):
    """The model with gradients; the velocity must not increase away from the interface."""
    g = np.array([0.5, 0.0, -0.2, 4.0, 0.3, 0.3, 0.1 if case == "P from below" else -0.1, 0.2])
    return MODEL.assign(dVp_dz=g, dVs_dz=g / 2.0)


def _in_thin_layers(model):
    """The same medium in layers of 50 m, so that the sums over the layers have more terms."""
    z = np.arange(0.0, 3400.0, 50.0)
    thin = model.iloc[np.searchsorted(model["Depth"], z, side="right") - 1].reset_index(drop=True)
    height = z - thin["Depth"]
    return thin.assign(
        Depth=z, Vp=thin["Vp"] + thin["dVp_dz"] * height, Vs=thin["Vs"] + thin["dVs_dz"] * height
    )


def _case(case, dip=None, seed=1):
    """Endpoints and arguments of a wave: pairs with the wave, and pairs before its first ray."""
    plan, *ranges = CASES[case]
    rng = np.random.default_rng(seed)
    points = []
    for (top, bottom), n in zip(ranges, (5, 14)):
        x = rng.uniform(-1.0, 1.0, (n, 2)) * 10.0 ** rng.uniform(2.0, 4.2, (n, 1))
        points.append(np.column_stack([x, rng.uniform(top + 1.0, bottom - 1.0, n)]))
    sources, receivers = points
    receivers[1:4, 2] = receivers[0, 2]
    if receivers[:, 2].max() < 2000.0:
        receivers[4, 2] = 300.0                     # on an interface
    sources[0, 2] = receivers[5, 2] if ranges[0] == ranges[1] else sources[0, 2]
    if dip is not None:
        sources, receivers = (_to_user_frame(dip, x) for x in points)
    return sources, receivers, dict(itinerary=_itinerary(plan), dip=dip)


def _assert_agrees_with_one_ray(sources, receivers, model, **kw):
    """Compare a call with the code that traces one ray, and return its result."""
    names = sorted(set(ARRAYS) & set(kw.get("requested", ARRAYS)))
    results = _trace(sources, receivers, model, **kw)
    _assert_agree(results, _one_by_one(sources, receivers, model, **kw), names)
    return next(iter(results.values()))


def _refuse(*args, **kwargs):
    raise AssertionError("traced one by one")


@pytest.mark.parametrize("dip", [None, DIP], ids=["horizontal", "dipping"])
@pytest.mark.parametrize("case", CASES)
def test_results_agree_with_the_code_for_one_ray(case, dip):
    sources, receivers, kw = _case(case, dip)
    for model in (MODEL, _with_gradients(case)):
        result = _assert_agrees_with_one_ray(sources, receivers, model, **kw)
        found = np.isfinite(result.travel_times)
        assert found.sum() > 20 and (~found).sum() > 10


@pytest.mark.parametrize("vp, gradients", [
    ([2000.0, 2500.0], [0.5, 0.0]),                 # no velocity jump at the interface
    ([2000.0, 2500.0], [0.5, -0.4]),
    ([2000.0, 2600.0], [0.5, -0.4]),                # the wave runs below the interface
    ([2000.0, 1800.0], [0.5, 0.3]),                 # and above it
])
def test_side_of_the_interface_on_which_the_wave_runs(vp, gradients):
    """Endpoints on the same side of the interface and on both sides, in one call."""
    vp, g = np.array(vp), np.array(gradients)
    model = pd.DataFrame({
        "Depth": [0.0, 1000.0], "Vp": vp, "Vs": vp / 1.8, "Qp": [50.0, 90.0], "Qs": [25.0, 45.0],
        "dVp_dz": g, "dVs_dz": g / 1.8,
    })
    sources = [[0.0, 0.0, z] for z in (200.0, 999.0, 1300.0, 1900.0)]
    receivers = [[x, 50.0, z] for x in (300.0, 4000.0, 9000.0) for z in (100.0, 950.0, 1500.0)]
    found = 0
    for plan in (["P", (1000.0, "P"), "P"], ["SV", (1000.0, "P"), "SV"]):
        for kw in ({}, {"dip": LayerDip(1e-3, 40.0)}):
            result = _assert_agrees_with_one_ray(
                sources, receivers, model, itinerary=_itinerary(plan), **kw
            )
            found += np.count_nonzero(np.isfinite(result.travel_times))
    assert found > 20


@pytest.mark.parametrize("depths, vp, gradients, z, exists", [
    ([0.0, 500.0, 1000.0], [2000.0, 2300.0, 2500.0], [1.0, 0.0, 0.0], [700.0, 100.0], True),
    ([0.0, 500.0, 1000.0], [2000.0 + 1e-12, 2300.0, 2500.0], [1.0, 0.0, 0.0], [700.0, 100.0], True),
    ([0.0, 500.0, 1000.0], [2000.0 + 1e-6, 2300.0, 2500.0], [1.0, 0.0, 0.0], [700.0, 100.0], False),
    ([0.0, 1000.0], [2600.0, 2500.0], [-0.25, 0.0], [401.0, 400.0], True),
    ([0.0, 1000.0], [2600.0 + 1e-12, 2500.0], [-0.25, 0.0], [401.0, 400.0], True),
    ([0.0, 1000.0], [2600.0, 2500.0], [-0.25, 0.0], [401.0, 399.0], False),
    ([0.0, 1000.0], [2500.0, 2300.0], [0.0, 0.25], [1799.0, 1800.0], True),
    ([0.0, 1000.0], [2500.0, 2300.0], [0.0, 0.25], [1799.0, 1801.0], False),
], ids=["at another interface", "with a rounding error", "faster", "at an endpoint above",
        "above with a rounding error", "faster above", "at an endpoint below", "faster below"])
def test_a_leg_as_fast_as_the_wave(depths, vp, gradients, z, exists):
    """A P leg can reach 2500 m/s, the velocity of the wave, at single depths, but not exceed it."""
    model = pd.DataFrame({
        "Depth": depths, "Vp": vp, "Vs": 1000.0, "dVp_dz": gradients, "Rho": 2000.0, "Qp": 100.0,
        "Qs": 50.0,
    })
    receivers = [[20000.0, 0.0, depth] for depth in z]
    for phase in ("P", "SV"):
        result = _assert_agrees_with_one_ray(
            [0.0, 0.0, z[0]], receivers, model, requested=TRACE_OUTPUTS,
            itinerary=_itinerary([phase, (1000.0, "P"), "P"]),
        )
        assert np.isfinite(result.travel_times).tolist() == [True, exists]
        assert np.isfinite(result.endpoint_cosines[1]).all() == exists


def test_records_with_a_gradient_only_along_the_interface():
    """The velocity of the wave depends on the depth of its interface."""
    model = MODEL.assign(dVp_dz=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0])
    sources, receivers, kw = _case("P from below")
    kw["itinerary"] = _itinerary(["SV", (2600.0, "P"), "SV"])
    _assert_agrees_with_one_ray(sources, receivers, model, requested=TRACE_OUTPUTS, **kw)


def test_s_wave_along_the_boundary_of_a_fluid():
    """It runs in the solid below the fluid, and no S leg crosses the fluid."""
    model = MODEL.copy()
    model.loc[5, ["Vs", "Qs"]] = 0.0
    sources, receivers, kw = _case("P-SV-P")
    result = _assert_agrees_with_one_ray(
        sources, receivers, model, requested=TRACE_OUTPUTS, **kw
    )
    assert np.nanmax(result.ray_parameters) == 1.0 / 2900.0
    sources, receivers, kw = _case("more conversions")
    with pytest.raises(ValueError, match="fluid") as expected:
        _one_by_one(sources, receivers, model, **kw)
    with pytest.raises(ValueError) as actual:
        _trace(sources, receivers, model, **kw)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("gradient", [0.0, 0.1])
@pytest.mark.parametrize("plan, z_s, z_r, row", [
    (["P", (500.0, "P"), "P"], 100.0, 300.0, 2),    # the last row if an endpoint is above it
    (["SV", (500.0, "P"), "SV"], 700.0, 900.0, 1),  # the first row if both are below it
    (["P", (500.0, "P"), "SV"], 100.0, 700.0, 2),
    (["SV", (500.0, "P"), "P"], 700.0, 100.0, 2),
])
def test_waves_along_a_repeated_depth(plan, z_s, z_r, row, gradient):
    vp = np.array([2000.0, 9000.0, 4000.0, 3500.0])
    g = gradient * np.array([1.0, 0.0, -1.0, 0.0])
    model = pd.DataFrame({"Depth": [0.0, 500.0, 500.0, 1000.0], "Vp": vp, "Vs": vp / 1.8,
                          "Qp": vp / 40.0, "Qs": vp / 80.0, "dVp_dz": g, "dVs_dz": g / 1.8})
    receivers = [[4000.0, 500.0, z_r], [-6000.0, 0.0, z_r], [1.0, 0.0, z_r]]
    result = _assert_agrees_with_one_ray(
        [0.0, 0.0, z_s], receivers, model, itinerary=_itinerary(plan), requested=TRACE_OUTPUTS
    )
    assert result.branches[:2].tolist() == [row, row]
    assert np.isfinite(result.travel_times).tolist() == [True, True, False]
    assert all(row in record.interface_indices for record in result.sensitivities[:2])


@pytest.mark.parametrize("case", CASES)
def test_batch_solver_traces_the_ordinary_pairs(case, monkeypatch):
    """It leaves only pairs with an endpoint on the interface of the head wave."""
    sources, receivers, kw = _case(case)
    monkeypatch.setattr(laytracer.api, "_trace_pair", _refuse)
    _trace(sources, receivers, MODEL, **kw)
    _trace(sources, receivers, _with_gradients(case), **kw)
    receivers[-1, 2] = 2600.0 if case == "P from below" else 2000.0
    with pytest.raises(AssertionError, match="one by one"):
        _trace(sources, receivers, MODEL, **kw)


def test_other_pairs_of_a_call_with_an_endpoint_on_the_interface():
    sources, receivers, kw = _case("P")
    receivers[::3, 2] = 2000.0
    _assert_agrees_with_one_ray(sources, receivers, MODEL, requested=TRACE_OUTPUTS, **kw)


@pytest.mark.parametrize("case", CASES)
def test_results_do_not_depend_on_the_division_of_a_call(case, monkeypatch):
    sources, receivers, kw = _case(case)
    gradients = _with_gradients(case)
    for model in (MODEL, gradients, _in_thin_layers(gradients)):
        expected = _trace(sources, receivers, model, **kw)
        for size in (1, 9):
            _assert_same(_trace(sources, receivers, model, n_jobs=2, backend="threading",
                                sequential_limit=0, rays_per_chunk=size, **kw), expected)
        with monkeypatch.context() as patch:
            for numbers in (1, 30, 10**7):
                patch.setattr(laytracer.batch, "_BLOCK", numbers)
                _assert_same(_trace(sources, receivers, model, **kw), expected)


@pytest.mark.parametrize("gradients", [False, True])
def test_each_output_alone(gradients):
    """An output does not depend on the other outputs of a call."""
    case = "more conversions"
    sources, receivers, kw = _case(case)
    call = sources, receivers, _with_gradients(case) if gradients else MODEL
    expected = _trace(*call, **kw)["SV"]
    for name in TRACE_OUTPUTS:
        result = _trace(*call, requested={"travel_times", name}, **kw)["SV"]
        if name in RECORDS:
            assert [_bits(x) for x in getattr(result, name)] == [
                _bits(x) for x in getattr(expected, name)
            ]
        elif name == "rays":
            for path, expected_path in zip(result.rays, expected.rays, strict=True):
                np.testing.assert_array_equal(path, expected_path)
        else:
            np.testing.assert_array_equal(getattr(result, name), getattr(expected, name))


@pytest.mark.parametrize("value", [None, np.nan, 0.0])
@pytest.mark.parametrize("case, column, row", [
    ("P", "Qp", 1),                                 # in a leg
    ("P", "Qp", 6),                                 # along the interface
    ("P-SV-P", "Qs", 6),
])
def test_missing_and_invalid_quality_factors(case, column, row, value):
    """The errors are those of the code that traces one ray."""
    sources, receivers, kw = _case(case)
    model = MODEL.copy()
    if value is None:
        del model[column]
    else:
        model.loc[row, column] = value
    _assert_agrees_with_one_ray(sources, receivers, model, requested=["travel_times"], **kw)
    kw["requested"] = ["travel_times", "tstar"]
    with pytest.raises(ValueError) as expected:
        _one_by_one(sources, receivers, model, **kw)
    with pytest.raises(ValueError) as actual:
        _trace(sources, receivers, model, **kw)
    assert str(actual.value) == str(expected.value)


def test_coefficients_need_no_density(monkeypatch):
    """A head wave has no coefficients, so they are NaN with and without a density."""
    sources, receivers, kw = _case("P")
    monkeypatch.setattr(laytracer.api, "_trace_pair", _refuse)
    result = _trace(sources, receivers, MODEL.drop(columns="Rho"), requested=ARRAYS, **kw)["P"]
    assert np.isnan(result.trans_product).all() and np.isfinite(result.travel_times).any()


def test_no_wave_where_a_gradient_makes_the_velocity_negative():
    model = pd.DataFrame({"Depth": [0.0, 1000.0], "Vp": [2000.0, 3000.0], "Vs": [1000.0, 1500.0],
                          "dVp_dz": [0.5, -2.0], "dVs_dz": [0.2, -1.0]})
    sources = np.array([[0.0, 0.0, 1400.0]])
    receivers = np.array([[9000.0, 0.0, 1600.0], [9000.0, 0.0, 2700.0]])
    result = _assert_agrees_with_one_ray(
        sources, receivers, model, itinerary=_itinerary(["P", (1000.0, "P"), "P"]),
        requested=["travel_times"],
    )
    assert np.isfinite(result.travel_times).tolist() == [True, False]
