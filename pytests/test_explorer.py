r"""Tests of the interactive ray explorer :func:`laytracer.plot.ray_explorer`."""

import json
import re

import numpy as np
import pandas as pd
import pytest

import laytracer as lt

REQUESTED = [
    "travel_times",
    "rays",
    "ray_parameters",
    "diagnostics",
    "endpoint_directions",
    "endpoint_cosines",
    "doffset_dray_parameter",
    "spreading",
]


def _two_layers():
    return pd.DataFrame(
        {
            "Depth": [0.0, 1000.0],
            "Vp": [2000.0, 3500.0],
            "Vs": [1150.0, 2000.0],
            "Rho": [2100.0, 2500.0],
        }
    )


def _gradient_model():
    return pd.DataFrame(
        {
            "Depth": [0.0, 2000.0],
            "Vp": [1800.0, 4500.0],
            "Vs": [950.0, 2600.0],
            "Rho": [2200.0, 2650.0],
            "dVp_dz": [0.9, 0.0],
            "dVs_dz": [0.45, 0.0],
        }
    )


def _surface_line(offsets):
    offsets = np.asarray(offsets, dtype=float)
    return np.column_stack([offsets, np.zeros_like(offsets), np.zeros_like(offsets)])


def _payload(fragment):
    match = re.search(r'class="lt-rx-data">(.*?)</script>', fragment, re.S)
    return json.loads(match.group(1))


def test_ray_explorer_sorts_receivers_and_keeps_the_outputs():
    model = _two_layers()
    source = np.array([0.0, 0.0, 600.0])
    receivers = _surface_line([3000.0, -2000.0, 1000.0])
    result = lt.trace_rays(source, receivers, model, requested=REQUESTED, verbose=False)

    explorer = lt.plot.ray_explorer(model, source, receivers, result)
    data = explorer.data

    assert [r[0] for r in data["receivers"]] == [-2000.0, 1000.0, 3000.0]
    order = [1, 2, 0]
    fields = data["waves"][0]["fields"]
    np.testing.assert_allclose(fields["T"], result.travel_times[order], rtol=1e-6)
    np.testing.assert_allclose(fields["p"], result.ray_parameters[order], rtol=1e-6)
    np.testing.assert_allclose(fields["xp"], result.doffset_dray_parameter[order], rtol=1e-6)
    assert fields["method"] == [result.diagnostics[k].method for k in order]
    assert data["unit"] == "m"
    assert data["source"] == [0.0, 600.0]
    # The path to the receiver on the negative side runs at negative offsets.
    path = np.reshape(data["waves"][0]["paths"][0], (-1, 2))
    assert path[0].tolist() == [0.0, 600.0]
    np.testing.assert_allclose(path[-1], [-2000.0, 0.0], atol=1e-6)
    assert np.all(path[:, 0] <= 1e-9)


def test_ray_explorer_gives_the_reason_where_a_wave_has_no_ray():
    model = _gradient_model()
    source = np.array([0.0, 0.0, 1500.0])
    receivers = _surface_line([1000.0, 4000.0, 6000.0])
    result = lt.trace_rays(source, receivers, model, requested=REQUESTED, verbose=False)
    assert np.isnan(result.travel_times[2])

    wave = lt.plot.ray_explorer(model, source, receivers, result).data["waves"][0]

    assert wave["paths"][2] is None
    assert wave["fields"]["T"][2] is None
    assert wave["fields"]["reason"][2] == result.diagnostics[2].failure_reason
    assert wave["fields"]["reason"][2]
    # The ray to 4000 m leaves the source downward and turns in the layer.
    assert wave["turn"][0] is None
    assert 1500.0 < wave["turn"][1][1] < 2000.0
    assert wave["fields"]["dirs"][1] == [1.0, -1.0]


def test_ray_explorer_marks_a_ray_that_turns_above_its_endpoints():
    # The velocity decreases with depth down to 1000 m, so a ray between two
    # deeper endpoints can turn above them, in the first layer.
    model = pd.DataFrame(
        {
            "Depth": [0.0, 1000.0],
            "Vp": [4000.0, 2000.0],
            "Vs": [2300.0, 1150.0],
            "Rho": [2200.0, 2300.0],
            "dVp_dz": [-2.0, 0.0],
            "dVs_dz": [-1.15, 0.0],
        }
    )
    source = np.array([0.0, 0.0, 1500.0])
    receivers = np.column_stack([[500.0, 3000.0], [0.0, 0.0], [1200.0, 1200.0]])
    result = lt.trace_rays(source, receivers, model, requested=REQUESTED + ["turning_layers"],
                           verbose=False)
    assert result.turning_layers.tolist() == [-1, 0]

    wave = lt.plot.ray_explorer(model, source, receivers, result).data["waves"][0]

    assert wave["fields"]["layer"] == [-1, 0]
    assert wave["turn"][0] is None
    assert 0.0 < wave["turn"][1][1] < 1000.0
    assert wave["fields"]["dirs"][1] == [-1.0, 1.0]
    assert wave["fields"]["method"] == ["q_newton", "turning"]
    assert wave["fields"]["q"][1] == "inf"


def test_ray_explorer_shows_up_to_four_waves():
    model = _two_layers()
    source = np.array([0.0, 0.0, 600.0])
    receivers = _surface_line([500.0, 1500.0, 2500.0])
    direct = lt.trace_rays(source, receivers, model, requested=REQUESTED, verbose=False)
    reflected = lt.trace_rays(
        source, receivers, model, reflection=[(1000.0, "P")], requested=REQUESTED, verbose=False
    )

    explorer = lt.plot.ray_explorer(
        model, source, receivers, {"Direct": direct, "Reflected": reflected}
    )

    assert [w["label"] for w in explorer.data["waves"]] == ["Direct", "Reflected"]
    with pytest.raises(ValueError, match="at most 4 waves"):
        lt.plot.ray_explorer(
            model, source, receivers, {str(k): direct for k in range(5)}
        )


def test_ray_explorer_validates_its_inputs():
    model = _two_layers()
    source = np.array([0.0, 0.0, 600.0])
    receivers = _surface_line([500.0, 1500.0])
    result = lt.trace_rays(source, receivers, model, requested=REQUESTED, verbose=False)
    no_rays = lt.trace_rays(source, receivers, model, requested=["travel_times"], verbose=False)

    with pytest.raises(ValueError, match="one source"):
        lt.plot.ray_explorer(model, [source, source + 10.0], receivers, result)
    with pytest.raises(ValueError, match="2 rays, but there are 3 receivers"):
        lt.plot.ray_explorer(model, source, _surface_line([1.0, 2.0, 3.0]), result)
    with pytest.raises(ValueError, match="request 'rays'"):
        lt.plot.ray_explorer(model, source, receivers, no_rays)
    with pytest.raises(ValueError, match="unit"):
        lt.plot.ray_explorer(model, source, receivers, result, unit="ft")


def test_ray_explorer_chooses_the_unit_and_the_vertical_exaggeration():
    model = _two_layers()
    deep = np.array([0.0, 0.0, 900.0])
    near = _surface_line([200.0, 400.0])
    wide = _surface_line([5000.0, 30000.0])
    near_result = lt.trace_rays(deep, near, model, requested=REQUESTED, verbose=False)
    wide_result = lt.trace_rays(deep, wide, model, requested=REQUESTED, verbose=False)

    narrow = lt.plot.ray_explorer(model, deep, near, near_result).data
    broad = lt.plot.ray_explorer(model, deep, wide, wide_result).data
    fixed = lt.plot.ray_explorer(
        model, deep, wide, wide_result, unit="m", vertical_exaggeration=3.0
    ).data

    assert (narrow["unit"], narrow["ve"]) == ("m", 1.0)
    assert broad["unit"] == "km"
    assert broad["ve"] > 1.0
    assert (fixed["unit"], fixed["ve"]) == ("m", 3.0)


def test_ray_explorer_picks_the_nearest_receivers_for_presets_and_start():
    model = _two_layers()
    source = np.array([0.0, 0.0, 600.0])
    receivers = _surface_line([500.0, 1000.0, 1500.0, 2000.0])
    result = lt.trace_rays(source, receivers, model, requested=REQUESTED, verbose=False)

    data = lt.plot.ray_explorer(
        model, source, receivers, result, presets=[980.0, 2100.0], markers={"edge": 1200.0}
    ).data
    started = lt.plot.ray_explorer(
        model, source, receivers, result, presets=np.array([980.0]), start=1600.0
    ).data

    assert data["presets"] == [1, 3]
    assert data["start"] == 1
    assert data["markers"] == [["edge", 1200.0]]
    assert started["start"] == 2


def test_ray_explorer_html_is_self_contained(tmp_path):
    model = _two_layers()
    source = np.array([0.0, 0.0, 600.0])
    receivers = _surface_line([500.0, 1500.0])
    result = lt.trace_rays(source, receivers, model, requested=REQUESTED, verbose=False)
    explorer = lt.plot.ray_explorer(model, source, receivers, {"</script> wave": result})

    fragment = explorer._repr_html_()
    page = tmp_path / "explorer.html"
    explorer.save(page, title="Two <layers>")
    text = page.read_text(encoding="utf-8")

    assert _payload(fragment)["waves"][0]["label"] == "</script> wave"
    assert "<link" not in fragment and " src=" not in fragment
    assert re.findall(r"https?://[^\s\"']+", fragment) == ["http://www.w3.org/2000/svg"]
    assert text.startswith("<!DOCTYPE html>")
    assert "<title>Two &lt;layers&gt;</title>" in text
    assert _payload(text) == explorer.data
