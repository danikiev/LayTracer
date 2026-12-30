"""Batch solver: the results of the code that traces one ray, for every division of a call (#43)."""

import numpy as np
import pandas as pd
import pytest

import laytracer
from laytracer import Interaction, LayerDip, RayItinerary
from laytracer.api import TRACE_OUTPUTS

ARRAYS = sorted(TRACE_OUTPUTS - {"rays", "diagnostics", "sensitivities"})
OUTPUTS = {*ARRAYS, "rays"}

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
    kw = {"requested": OUTPUTS, "n_jobs": 1, "verbose": False, **kw}
    result = laytracer.trace_rays(sources, receivers, model, **kw)
    return result if isinstance(result, dict) else {result.source_phase: result}


def _one_by_one(sources, receivers, model, **kw):
    """The same call with diagnostics, which only the code that traces one ray has."""
    requested = {*kw.pop("requested", OUTPUTS), "diagnostics"}
    return _trace(sources, receivers, model, requested=requested, **kw)


def _assert_agree(actual, expected, names=ARRAYS):
    """The same results within rounding, with NaN and infinite values in the same places."""
    assert list(actual) == list(expected)
    for phase, result in expected.items():
        for name in names:
            # Cosines and coefficients can be zero, so their error is relative to at least 1e-3.
            small = name in {"endpoint_cosines", "trans_product", "complex_coefficient_product"}
            np.testing.assert_allclose(
                getattr(actual[phase], name), getattr(result, name), rtol=1e-12,
                atol=1e-15 if small else 0.0, err_msg=f"{phase} {name}",
            )
        for path, expected_path in zip(actual[phase].rays or [], result.rays or []):
            np.testing.assert_allclose(path, expected_path, rtol=0.0, atol=1e-9)


def _assert_same(actual, expected):
    """The same results in every bit."""
    for phase, result in expected.items():
        for name in ARRAYS:
            np.testing.assert_array_equal(
                getattr(actual[phase], name), getattr(result, name), err_msg=f"{phase} {name}"
            )
        for path, expected_path in zip(actual[phase].rays, result.rays, strict=True):
            np.testing.assert_array_equal(path, expected_path)


@pytest.mark.parametrize("transcoef_method", ["standard", "normalized"])
@pytest.mark.parametrize("n_layers", [12, 40])
@pytest.mark.parametrize("kind", KINDS)
def test_results_agree_with_the_code_for_one_ray(kind, n_layers, transcoef_method):
    model = _model(n_layers)
    sources, receivers = _endpoints(model)
    kw = dict(_call(kind, model), transcoef_method=transcoef_method)
    _assert_agree(_trace(sources, receivers, model, **kw),
                  _one_by_one(sources, receivers, model, **kw))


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


@pytest.mark.parametrize("kind", KINDS)
def test_batch_solver_traces_the_ordinary_pairs(kind, monkeypatch):
    """Only special pairs, such as vertical ones, are left for the code that traces one ray."""
    model = _model(12)
    sources, receivers = _endpoints(model)

    def refuse(*args, **kwargs):
        raise AssertionError("traced one by one")

    monkeypatch.setattr(laytracer.api, "_trace_pair", refuse)
    monkeypatch.setattr(laytracer.api, "_trace_first_arrival", refuse)
    results = _trace(sources[4:], receivers[5:], model, **_call(kind, model))
    for result in results.values():
        assert np.isfinite(result.travel_times).all()
    with pytest.raises(AssertionError, match="one by one"):
        _trace(sources[0], sources[0], model, **_call(kind, model))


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


@pytest.mark.parametrize("tol, max_iter", [(1e-9, 1), (1e-12, 10), (0.5, 0)])
def test_pairs_without_convergence_use_the_fallback(tol, max_iter):
    model = _model(12)
    sources, receivers = _endpoints(model)
    kw = dict(source_phase="SV", tol=tol, max_iter=max_iter)
    expected = _one_by_one(sources, receivers, model, **kw)
    _assert_agree(_trace(sources, receivers, model, **kw), expected)
    methods = {record.method for record in expected["SV"].diagnostics}
    assert methods == {"q_newton", "q_brentq"}


@pytest.mark.parametrize("case", ["diagnostics", "sensitivities", "gradient", "other gradient",
                                  "head wave"])
def test_calls_outside_the_batch_solver(case, monkeypatch):
    """Coefficients of P and SV waves depend on both velocities, also on their gradients."""
    model = _model(12)
    sources, receivers = _endpoints(model)
    kw = dict(requested={"travel_times", "trans_product"})
    if case in ("diagnostics", "sensitivities"):
        kw["requested"].add(case)
    elif case == "head wave":
        model["Vp"] = np.sort(model["Vp"])
        head = Interaction(float(model["Depth"][8]), "head", "P")
        kw["itinerary"] = RayItinerary("P", [head])
    else:
        model["dVp_dz" if case == "gradient" else "dVs_dz"] = 0.05

    def refuse(*args, **kwargs):
        raise AssertionError("traced by the batch solver")

    monkeypatch.setattr(laytracer.api, "trace_tile", refuse)
    _trace(sources, receivers, model, **kw)
    if case == "other gradient":
        with pytest.raises(AssertionError, match="batch solver"):
            _trace(sources, receivers, model, requested={"travel_times"})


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


def test_default_sequential_limit(monkeypatch):
    """It is higher for the calls of the batch solver, and an explicit number holds for all."""
    model = _model(12)
    sources, receivers = _endpoints(model)          # 90 pairs
    monkeypatch.setattr(laytracer.api, "_SEQUENTIAL_LIMIT_BATCH", 90)
    monkeypatch.setattr(laytracer.api, "_SEQUENTIAL_LIMIT", 89)
    started, parallel = [], laytracer.api.Parallel
    monkeypatch.setattr(laytracer.api, "Parallel",
                        lambda **kw: started.append(1) or parallel(**kw))

    def uses_workers(**kw):
        started.clear()
        _trace(sources, receivers, model, backend="threading", **kw)
        return bool(started)

    single = {"travel_times", "diagnostics"}
    assert not uses_workers()
    assert uses_workers(requested=single)
    assert uses_workers(sequential_limit=89)
    assert not uses_workers(requested=single, sequential_limit=90)
