"""Batch solver: the results of the code that traces one ray, for every division of a call.

Issues #43, #44, #47 and #48.
"""

import pickle
from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import laytracer
from laytracer import Interaction, LayerDip, RayItinerary
from laytracer.api import TRACE_OUTPUTS, _to_user_frame

RECORDS = ["diagnostics", "sensitivities"]
ARRAYS = sorted(TRACE_OUTPUTS - {"rays", *RECORDS})

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")


def _model(n_layers, seed=3, fluid=None):
    """Random layers down to about 5 km, the third one with no thickness."""
    rng = np.random.default_rng(seed)
    thickness = rng.uniform(0.5, 1.5, n_layers)
    thickness[2] = 0.0
    depths = np.concatenate(([0.0], np.cumsum(thickness)[:-1])) * 5000.0 / thickness.sum()
    vp = (2000.0 + 0.8 * depths) * rng.uniform(0.85, 1.15, n_layers)
    model = pd.DataFrame({"Depth": depths, "Vp": vp, "Vs": vp / rng.uniform(1.6, 2.1, n_layers),
                          "Rho": 310.0 * vp**0.25, "Qp": vp / 40.0, "Qs": vp / 80.0})
    if fluid is not None:
        model.loc[fluid, ["Vs", "Qs"]] = 0.0
    return model


def _endpoints(model, seed=5):
    """Sources and receivers above the interface in row 8, also for special pairs."""
    rng = np.random.default_rng(seed)
    bottom = float(model["Depth"][8]) - 1.0
    sources = np.column_stack([rng.uniform(-3e3, 3e3, (6, 2)), rng.uniform(0.0, bottom, 6)])
    receivers = np.column_stack([rng.uniform(-2e4, 2e4, (15, 2)), rng.uniform(0.0, bottom, 15)])
    receivers[0] = sources[0] * [1.0, 1.0, 0.5]     # vertical
    receivers[1] = sources[1]                       # both endpoints at one point
    receivers[2, 2] = sources[2, 2]                 # horizontal
    receivers[3, 2] = model["Depth"][5]             # on an interface
    sources[3, 2] = model["Depth"][3]
    receivers[4, 0] = 3e5                           # close to grazing incidence
    receivers[5, :2] = sources[5, :2] + 100.0       # steep
    return sources, receivers


def _wells(model, dip=None):
    """Sources and receivers along two normals of the layers, also at the same points."""
    rng = np.random.default_rng(6)
    points = np.zeros((20, 3))
    points[:, :2] = np.tile([[0.0, 0.0], [3000.0, 700.0]], (10, 1))
    points[:, 2] = rng.uniform(0.0, float(model["Depth"][8]) - 1.0, 20)
    points[[3, 10], 2] = model["Depth"][[3, 5]]     # on an interface
    points[16:] = points[:4]
    points[[8, 9, 10, 11, 16, 17], 0] += [5e-11, 5e-11, 1e-6, 1e-3, 5e-11, 1e-6]
    if dip is not None:
        points = _to_user_frame(dip, points)
    return points[:8], points[8:]


def _call(name, model):
    """Arguments of a kind of call."""
    d = [float(depth) for depth in model["Depth"]]
    return {
        "direct": dict(source_phase=["P", "SV", "SH"]),
        "dip": dict(source_phase=["SV", "P"], dip=LayerDip(20.0, 130.0, (100.0, 200.0))),
        "PP": dict(itinerary=RayItinerary("P", [Interaction(d[8], "reflect", "P")])),
        "PS": dict(itinerary=RayItinerary("P", [Interaction(d[8], "reflect", "SV")])),
        "SH": dict(itinerary=RayItinerary("SH", [Interaction(d[8], "reflect", "SH")])),
        "multiple": dict(itinerary=RayItinerary("SV", [
            Interaction(d[8], "reflect", "P"), Interaction(d[1], "reflect", "P"),
            Interaction(d[9], "transmit", "SV"), Interaction(d[10], "reflect", "SV"),
            Interaction(d[9], "transmit", "P"),
        ])),
        "lists": dict(reflection=[(d[8], "SV")], refraction=[(d[5], "P"), (d[6], "SV")]),
        "first arrivals": dict(first_arrival=True, source_phase=["P", "SV"]),
    }[name]


KINDS = ["direct", "dip", "PP", "PS", "SH", "multiple", "lists", "first arrivals"]


def _trace(sources, receivers, model, **kw):
    """Results of a call by phase."""
    kw = {"requested": TRACE_OUTPUTS, "n_jobs": 1, "verbose": False, **kw}
    result = laytracer.trace_rays(sources, receivers, model, **kw)
    return result if isinstance(result, dict) else {result.source_phase: result}


def _one_by_one(sources, receivers, model, **kw):
    """The same call without the batch solver."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(laytracer.api, "can_trace", lambda *args: False)
        return _trace(sources, receivers, model, **kw)


def _assert_agree(actual, expected, names=ARRAYS, rtol=1e-12):
    """The same results within rounding, with NaN and infinite values in the same places."""
    assert list(actual) == list(expected)
    for phase, result in expected.items():
        for name in names:
            # Cosines and coefficients can be zero, so their error is relative to at least 1e-3.
            small = name in {"endpoint_cosines", "trans_product", "complex_coefficient_product"}
            np.testing.assert_allclose(
                getattr(actual[phase], name), getattr(result, name), rtol=rtol,
                atol=1e-15 if small else 0.0, err_msg=f"{phase} {name}",
            )
        for path, expected_path in zip(actual[phase].rays or [], result.rays or []):
            np.testing.assert_allclose(path, expected_path, rtol=0.0, atol=1e3 * rtol)
        for kind in RECORDS:
            _assert_records_agree(getattr(actual[phase], kind), getattr(result, kind), 10.0 * rtol)


def _assert_records_agree(actual, expected, rtol=1e-11):
    """The same shapes, types, indices and texts, and the same numbers within rounding."""
    assert [x is None for x in actual or []] == [x is None for x in expected or []]
    actual, expected = ([x for x in y or [] if x is not None] for y in (actual, expected))
    for field in fields(expected[0]) if expected else ():
        values, wanted = (
            [getattr(record, field.name) for record in records] for records in (actual, expected)
        )
        for x in (values, wanted):      # a NumPy number is a float too
            x[:] = [float(value) if isinstance(value, float) else value for value in x]
        assert [type(value) for value in values] == [type(value) for value in wanted], field.name
        if not isinstance(wanted[0], (float, np.ndarray)):
            assert values == wanted, field.name
            continue
        assert [np.shape(value) for value in values] == [np.shape(value) for value in wanted]
        values, wanted = (np.concatenate([np.ravel(x) for x in y]) for y in (values, wanted))
        assert values.dtype == wanted.dtype
        atol = 0.0
        if "residual" in field.name or "distance" in field.name:    # the rounding of the offset (m)
            atol = 1e-8
        elif "_d" in field.name or field.name == "ray_parameter":
            # Terms of a derivative can cancel, and the ray parameter of a vertical ray is 0.
            # Those for the azimuth, up to about 0.1 s per degree, cancel if the dip is small.
            scale = 1e-3 if field.name == "dtravel_time_dazimuth" else 1e-9
            atol = 0.1 * rtol * np.max(np.abs(wanted[np.isfinite(wanted)]), initial=scale)
        np.testing.assert_allclose(values, wanted, rtol=rtol, atol=atol, err_msg=field.name)


def _bits(record):
    """The values of all fields, from which any changed bit can be seen; *None* without a record."""
    return record and [value.tobytes() if isinstance(value, np.ndarray) else repr(value)
                       for value in vars(record).values()]


def _assert_same(actual, expected):
    """The same results in every bit."""
    for phase, result in expected.items():
        for name in ARRAYS:
            np.testing.assert_array_equal(
                getattr(actual[phase], name), getattr(result, name), err_msg=f"{phase} {name}"
            )
        for path, expected_path in zip(actual[phase].rays or [], result.rays or [], strict=True):
            np.testing.assert_array_equal(path, expected_path)
        for kind in RECORDS:
            assert [_bits(record) for record in getattr(actual[phase], kind) or []] == [
                _bits(record) for record in getattr(result, kind) or []
            ]


@pytest.mark.parametrize("transcoef_method", ["standard", "normalized"])
@pytest.mark.parametrize("n_layers", [12, 40])
@pytest.mark.parametrize("kind", KINDS)
def test_results_agree_with_the_code_for_one_ray(kind, n_layers, transcoef_method):
    model = _model(n_layers)
    sources, receivers = _endpoints(model)
    kw = dict(_call(kind, model), transcoef_method=transcoef_method)
    _assert_agree(_trace(sources, receivers, model, **kw),
                  _one_by_one(sources, receivers, model, **kw))


@pytest.mark.parametrize("transcoef_method", ["standard", "normalized"])
@pytest.mark.parametrize("kind", KINDS)
def test_vertical_rays_agree_with_the_code_for_one_ray(kind, transcoef_method):
    model = _model(12)
    kw = dict(_call(kind, model), transcoef_method=transcoef_method)
    call = *_wells(model, kw.get("dip")), model
    results = _trace(*call, **kw)
    _assert_agree(results, _one_by_one(*call, **kw))
    for result in results.values():
        vertical = result.ray_parameters == 0.0
        assert np.count_nonzero(vertical) == 36
        assert np.nanmin(result.endpoint_cosines[vertical]) == 1.0


@pytest.mark.parametrize("kind", ["direct", "PP", "first arrivals"])
def test_results_agree_with_a_fluid_layer(kind):
    """The S waves that cross the fluid have NaN outputs, and the P waves of these pairs stay."""
    model = _model(12, fluid=4)
    sources, receivers = _endpoints(model)
    kw = _call(kind, model)
    results = _trace(sources, receivers, model, **kw)
    _assert_agree(results, _one_by_one(sources, receivers, model, **kw))
    if "SV" in results:
        reached = np.isfinite(results["SV"].travel_times)
        assert reached.any() and not reached.all()
        _assert_same(_trace(sources, receivers, model, **{**kw, "source_phase": ["P"]}),
                     {"P": results["P"]})


def test_only_the_phases_that_are_left_are_traced_one_by_one(monkeypatch):
    """The batch solver traces the P waves of the pairs whose S waves cross a fluid."""
    model = _model(12, fluid=4)
    sources, receivers = _endpoints(model)
    left, trace = [], laytracer.api._trace_one_many
    monkeypatch.setattr(laytracer.api, "_trace_one_many",
                        lambda **kw: left.append(kw["source_phases"]) or trace(**kw))
    _trace(sources[4:], receivers[5:], model, source_phase=["P", "SV", "SH"])
    assert set(left) == {("SV", "SH")}


@pytest.mark.parametrize("kind", KINDS)
def test_batch_solver_traces_the_ordinary_pairs(kind, monkeypatch):
    """Vertical rays too, but not rays that need the bracketed root."""
    model = _model(12)
    kw = _call(kind, model)
    sources, receivers = _endpoints(model)
    well = [points[::2] for points in _wells(model, kw.get("dip"))]

    def refuse(*args, **kwargs):
        raise AssertionError("traced one by one")

    monkeypatch.setattr(laytracer.api, "_trace_pair", refuse)
    monkeypatch.setattr(laytracer.api, "_trace_first_arrival", refuse)
    for call in (sources[4:], receivers[5:]), well:
        for result in _trace(*call, model, **kw).values():
            assert np.isfinite(result.travel_times).all()
    with pytest.raises(AssertionError, match="one by one"):
        _trace(sources[4:], receivers[5:], model, max_iter=0, **kw)


@pytest.mark.parametrize("n_layers", [12, 40])
@pytest.mark.parametrize("kind", KINDS)
def test_results_do_not_depend_on_the_division_of_a_call(kind, n_layers, monkeypatch):
    """NumPy adds and multiplies one number in another way than several, which must not matter."""
    model = _model(n_layers)
    sources, receivers = _endpoints(model)
    kw = _call(kind, model)
    expected = _trace(sources, receivers, model, **kw)
    for size in (1, 7):
        _assert_same(_trace(sources, receivers, model, n_jobs=2, backend="threading",
                            sequential_limit=0, rays_per_chunk=size, **kw), expected)
    for numbers in (1, 5 * n_layers, 10**7):
        monkeypatch.setattr(laytracer.batch, "_BLOCK", numbers)
        _assert_same(_trace(sources, receivers, model, **kw), expected)
    _assert_same(pickle.loads(pickle.dumps(expected)), expected)    # as from a worker


@pytest.mark.parametrize("tol, max_iter", [(1e-9, 1), (1e-12, 10), (0.5, 0)])
def test_pairs_without_convergence_use_the_fallback(tol, max_iter):
    model = _model(12)
    sources, receivers = _endpoints(model)
    kw = dict(source_phase="SV", tol=tol, max_iter=max_iter)
    expected = _one_by_one(sources, receivers, model, **kw)
    methods = {record.method for record in expected["SV"].diagnostics}
    assert methods == {"q_newton", "q_brentq"}
    if tol < 1e-10:     # rounding decides about the last iteration
        kw["requested"] = ARRAYS
        expected = _one_by_one(sources, receivers, model, **kw)
    _assert_agree(_trace(sources, receivers, model, **kw), expected)


@pytest.mark.parametrize("value", [None, np.nan, 0.0])
@pytest.mark.parametrize("kind, column, row, output", [
    ("PP", "Rho", 8, "trans_product"),              # beyond the reflector
    ("PP", "Qp", 5, "tstar"),                       # above the reflector
    ("first arrivals", "Qp", 9, "tstar"),           # along the head wave
])
def test_missing_and_invalid_values_of_a_layer(kind, column, row, output, value):
    """The errors are those of the code that traces one ray."""
    model = _model(12)
    if value is None:
        del model[column]
    else:
        model.loc[row, column] = value
    receiver = [900.0 if kind == "PP" else 2e5, 0.0, 1500.0]
    call = [0.0, 0.0, 100.0], receiver, model
    kw = dict(_call(kind, model), requested={"travel_times", output})
    with pytest.raises(ValueError) as expected:
        _one_by_one(*call, **kw)
    with pytest.raises(ValueError) as actual:
        _trace(*call, **kw)
    assert str(actual.value) == str(expected.value)


def test_many_refraction_points():
    """Each pair of a call meets its own points of the list."""
    model = _model(40)
    sources, receivers = _endpoints(model)
    receivers[:, 2] *= 5.0
    points = [(float(depth), "SV" if row % 3 else "P")
              for row, depth in enumerate(model["Depth"][4:36])]
    kw = dict(refraction=points)
    _assert_agree(_trace(sources, receivers, model, **kw),
                  _one_by_one(sources, receivers, model, **kw))


@pytest.mark.parametrize("vp, z", [
    ([2000.0, 3000.0, 4000.0, 3500.0], [100.0, 300.0]),         # endpoints above the interface
    ([4000.0, 3000.0, 2000.0, 2500.0], [700.0, 900.0]),         # and below it
])
def test_head_waves_along_a_repeated_depth(vp, z):
    """The record has the row of the interface that belongs to the layer of the wave."""
    vp = np.array(vp)
    model = pd.DataFrame({"Depth": [0.0, 500.0, 500.0, 1000.0], "Vp": vp, "Vs": vp / 1.8})
    receivers = [[4000.0, 500.0, z[1]], [-6000.0, 0.0, z[1]]]
    kw = dict(first_arrival=True, requested=["travel_times", "branches", *RECORDS])
    results = _trace([0.0, 0.0, z[0]], receivers, model, **kw)
    row = 2 if z[0] < 500.0 else 1
    assert results["P"].branches.tolist() == [row, row]
    assert results["P"].sensitivities[0].interface_indices.tolist() == [row]
    _assert_agree(results, _one_by_one([0.0, 0.0, z[0]], receivers, model, **kw),
                  ["travel_times", "branches"])


def test_first_arrivals_from_endpoints_on_their_interface():
    """These head waves stay for the code that traces one ray, also if there are no others."""
    model = pd.DataFrame({"Depth": [0.0, 500.0], "Vp": [2000.0, 4000.0], "Vs": [1100.0, 2200.0],
                          "Qp": [50.0, 100.0], "Qs": [25.0, 50.0]})
    names = ["travel_times", "tstar", "wavefront_curvatures", "branches"]
    call = [0.0, 0.0, 500.0], [[5000.0, 0.0, 100.0], [9000.0, 0.0, 499.0]], model
    kw = dict(first_arrival=True, requested=names)
    results = _trace(*call, **kw)
    assert results["P"].branches.tolist() == [1, 1]
    _assert_agree(results, _one_by_one(*call, **kw), names)


@pytest.mark.parametrize("vs, gradient", [(0.0, 0.0), (1200.0, 0.0), (1200.0, 0.5)],
                         ids=["fluid", "solid", "gradient"])
def test_two_points_that_count_as_one_have_no_derivatives(vs, gradient):
    """Their time and their ray parameter are 0, which are not those of a horizontal ray."""
    model = pd.DataFrame({"Depth": [0.0], "Vp": [1500.0], "Vs": [vs], "dVp_dz": [0.0],
                          "dVs_dz": [gradient]})
    receivers = [[offset, 0.0, 100.0] for offset in (0.0, 5e-13, 5e-11)]
    kw = dict(source_phase="SV", requested=["travel_times", "ray_parameters", "sensitivities"])
    for trace in (_trace, _one_by_one):
        result = trace([0.0, 0.0, 100.0], receivers, model, **kw)["SV"]
        assert not result.travel_times.any() and not result.ray_parameters.any()
        assert not any(record.valid for record in result.sensitivities)


def test_two_head_waves_with_the_same_time():
    """In a symmetric channel, the first arrival runs along the lower interface.

    In this one, a rounding error makes some waves along the upper interface earlier.
    """
    rng = np.random.default_rng(3)
    h, v = rng.uniform(50.0, 400.0, 4), rng.uniform(1500.0, 3500.0, 4)
    vp = np.array([5000.0, *v, *v[::-1], 5000.0])
    model = pd.DataFrame({"Depth": np.cumsum([0.0, 500.0, *h, *h[::-1]]), "Vp": vp, "Vs": vp / 1.8})
    middle, x = 500.0 + h.sum(), np.linspace(3000.0, 10000.0, 200)
    for half in (0.0, 30.0, 300.0):
        receivers = np.column_stack([x, np.zeros(200), np.full(200, middle + half)])
        for trace in (_trace, _one_by_one):
            result = trace([0.0, 0.0, middle - half], receivers, model, first_arrival=True,
                           requested=["travel_times", "branches"])["P"]
            assert result.branches.tolist() == [9] * 200


def test_default_sequential_limit(monkeypatch):
    """It is higher for the calls of the batch solver, and an explicit number holds for all."""
    model = _model(12)
    gradient = model.assign(dVp_dz=0.05)
    # The code for one ray traces a model with a velocity below zero, here in a layer without rays.
    negative = gradient.copy()
    negative.loc[10:, "dVp_dz"] = [-100.0, 0.0]
    sources, receivers = _endpoints(model)          # 90 pairs
    monkeypatch.setattr(laytracer.api, "_SEQUENTIAL_LIMIT_BATCH", 90)
    monkeypatch.setattr(laytracer.api, "_SEQUENTIAL_LIMIT", 89)
    started, parallel = [], laytracer.api.Parallel
    monkeypatch.setattr(laytracer.api, "Parallel",
                        lambda **kw: started.append(kw["n_jobs"]) or parallel(**kw))

    def uses_workers(model, *records, **kw):
        started.clear()
        _trace(sources, receivers, model, requested={"travel_times", *records}, n_jobs=2,
               backend="threading", **kw)
        return started == [2]

    for kinds in ((), *((kind,) for kind in RECORDS)):
        for case in (model, gradient):
            assert not uses_workers(case, *kinds)
            assert uses_workers(case, *kinds, sequential_limit=89)
        assert uses_workers(negative, *kinds)
        assert not uses_workers(negative, *kinds, sequential_limit=90)


@pytest.mark.parametrize("kind", RECORDS)
def test_large_calls_with_records_check_the_memory(kind, monkeypatch):
    model = _model(12)
    sources, receivers = _endpoints(model)          # 90 pairs
    monkeypatch.setattr(laytracer.api, "_SEQUENTIAL_LIMIT", 89)
    monkeypatch.setattr(laytracer.api.psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=1))
    with pytest.warns(RuntimeWarning, match="memory is available"):
        _trace(sources, receivers, model, requested={"travel_times", kind})
