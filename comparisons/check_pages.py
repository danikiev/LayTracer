"""Check that the stored results of the comparison pages still match LayTracer.

The comparison pages are computed by hand (``README.md``), so a page can show
results that the current code no longer gives. Each page script therefore also
writes ``check.npz`` into the results folder of its page. The file holds a
sample of the LayTracer calls of the page: their inputs, their outputs, the
exact reference values and the error statistics that the page prints. This
script repeats the calls with the installed LayTracer and names each page whose
results have changed. It needs only LayTracer and its dependencies, so the
Docs workflow runs it at every push.

Run it from the repository root::

    python comparisons/check_pages.py            # report only
    python comparisons/check_pages.py --strict   # exit status 1 if a page is outdated

A page must be recomputed when one of these changes:

- the pattern of missing values (NaN), or an integer output such as a branch;
- a float output, by more than the tolerance stored with its call. Results
  that converge to rounding error have a relative tolerance of 1e-12. Results
  at the default tolerance of LayTracer are not compared one by one, because
  the last step of the iteration can differ between platforms: their error
  statistics are compared instead;
- an error statistic, in the digits that the page prints, unless the stored and
  the new value are both below the rounding level.

Run times are not checked.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PAGES_DIR = Path(__file__).resolve().parents[1] / "docs" / "source" / "comparisons"
SAMPLE_FILE = "check.npz"
FORMAT = 1


# --------------------------------------------------------------------------
# Writing a sample (used by the page scripts)
# --------------------------------------------------------------------------

def statistic(kind: str, values, reference=None, mask=None):
    """An error statistic of a page: the same function computes it for the page and the check.

    - ``largest_error``: the largest absolute difference from the reference, over the mask;
    - ``largest_relative_error``: the same, divided by the absolute reference;
    - ``largest_partner_difference``: the largest absolute difference between each value
      and the value at the index that ``reference`` gives for it, for example the same ray
      in the other direction, over the mask;
    - ``count_different``: the number of values that differ from the reference.
    """
    values = np.asarray(values)
    if kind == "count_different":
        return int(np.sum(values != np.asarray(reference)))
    if kind not in ("largest_error", "largest_relative_error", "largest_partner_difference"):
        raise ValueError(f"unknown statistic {kind!r}")
    reference = np.asarray(reference)
    if kind == "largest_partner_difference":
        reference = values[reference]
    if mask is not None:
        values, reference = values[np.asarray(mask)], reference[np.asarray(mask)]
    error = np.abs(values - reference)
    if kind == "largest_relative_error":
        error = error / np.abs(reference)
    return float(np.max(error))


def join_outputs(results, name: str) -> np.ndarray:
    """One output of the results of several calls, one call for each receiver, joined in
    the order of the receivers; ``ray_counts`` gives the number of rays of each call."""
    if name == "ray_counts":
        return np.array([np.size(result.travel_times) for result in results], dtype=np.int64)
    return np.concatenate([np.atleast_1d(np.asarray(getattr(result, name)))
                           for result in results])


def save_sample(path: Path, *, calls, models, arrays, statistics, info) -> None:
    """Write the sample of a page.

    ``calls`` lists the LayTracer calls: ``name``, ``function`` (called as
    ``function(source, receivers, model, **kwargs)``), ``model`` (a key of
    ``models``), ``source``, ``receivers`` (a key of ``arrays``), ``kwargs`` (a
    ``dip`` as the dict of the arguments of ``LayerDip``, an ``itinerary`` as the dict
    of ``source_phase`` and ``interactions``, a list of the arguments of each
    ``Interaction``), and
    ``outputs``: for each output name, ``{"exact": True}``, the tolerances
    ``{"rtol": ..., "atol": ...}``, or ``{"values": False}``, which compares only the
    pattern of missing values. With ``"per_receiver": True``, the function is called
    once for each receiver (a row of the receivers array) and the outputs of all calls
    are joined (:func:`join_outputs`). The stored output values are in ``arrays`` under
    ``"<call>__<output>"``. Each entry of ``statistics`` gives ``label``, ``kind`` (see
    :func:`statistic`), ``call``, ``output``, ``reference`` and ``mask`` (keys of
    ``arrays`` or None), ``format``, ``value``, ``printed`` and ``floor``, the rounding
    level below which the printed digits are not compared (None for counts).
    """
    spec = {"format": FORMAT, "info": info, "models": models, "calls": calls,
            "statistics": statistics}
    np.savez_compressed(path, spec=np.array(json.dumps(spec)),
                        **{key: np.asarray(value) for key, value in arrays.items()})


# --------------------------------------------------------------------------
# Checking
# --------------------------------------------------------------------------

def _compare(where: str, stored: np.ndarray, new: np.ndarray, rule: dict) -> list[str]:
    if new.shape != stored.shape:
        return [f"{where}: shape {new.shape} instead of {stored.shape}"]
    inexact = np.issubdtype(stored.dtype, np.inexact)
    if not inexact or rule.get("exact"):
        same = (new == stored) | (np.isnan(new) & np.isnan(stored) if inexact else False)
        count = int(np.sum(~same))
        return [f"{where}: {count} of {stored.size} values differ"] if count else []
    problems = []
    nan_stored, nan_new = np.isnan(stored), np.isnan(new)
    count = int(np.sum(nan_stored != nan_new))
    if count:
        problems.append(f"{where}: {count} of {stored.size} values are missing (NaN) in only "
                        "one of the stored and the new results")
    if rule.get("values") is False:
        return problems
    both = ~(nan_stored | nan_new)
    change = np.abs(new[both] - stored[both])
    limit = rule.get("atol", 0.0) + rule.get("rtol", 0.0) * np.abs(stored[both])
    count = int(np.sum(change > limit))
    if count:
        problems.append(f"{where}: {count} of {stored.size} values change by more than "
                        f"{rule.get('atol', 0.0):.0e} + {rule.get('rtol', 0.0):.0e} times the "
                        f"value; the largest change is {change.max():.2e}")
    return problems


def check_page(path: Path) -> tuple[list[str], dict]:
    """The reasons why the page of ``path`` must be recomputed (empty if it is up to date),
    and the information on the run that stored the sample."""
    import pandas as pd

    import laytracer as lt

    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    spec = json.loads(str(arrays.pop("spec")))
    if spec.get("format") != FORMAT:
        return [f"the sample has format {spec.get('format')}, this script reads format "
                f"{FORMAT}"], spec.get("info", {})
    problems, new = [], {}
    for call in spec["calls"]:
        kwargs = dict(call["kwargs"])
        if "requested" in kwargs:
            kwargs["requested"] = set(kwargs["requested"])
        if "dip" in kwargs:
            dip = kwargs["dip"]
            kwargs["dip"] = lt.LayerDip(angle=dip["angle"], azimuth=dip["azimuth"],
                                        origin=tuple(dip["origin"]))
        if "itinerary" in kwargs:
            itinerary = kwargs["itinerary"]
            kwargs["itinerary"] = lt.RayItinerary(
                itinerary["source_phase"],
                [lt.Interaction(*step) for step in itinerary["interactions"]])
        model = pd.DataFrame(spec["models"][call["model"]])
        source = np.asarray(call["source"], dtype=float)
        receivers = arrays[call["receivers"]]
        try:
            function = getattr(lt, call["function"])
            if call.get("per_receiver"):
                results = [function(source, receiver, model, **kwargs) for receiver in receivers]
            else:
                result = function(source, receivers, model, **kwargs)
        except Exception as error:  # an API change is also a reason to recompute
            problems.append(f"{call['name']}: the call fails with {type(error).__name__}: {error}")
            continue
        for name, rule in call["outputs"].items():
            key = f"{call['name']}__{name}"
            new[key] = (join_outputs(results, name) if call.get("per_receiver")
                        else np.asarray(getattr(result, name)))
            problems += _compare(f"{call['name']}, {name}", arrays[key], new[key], rule)
    for item in spec["statistics"]:
        key = f"{item['call']}__{item['output']}"
        if key not in new or new[key].shape != arrays[key].shape:
            continue  # its call failed, or the output changed its shape: both are reported above
        value = statistic(item["kind"], new[key],
                          arrays[item["reference"]] if item.get("reference") else None,
                          arrays[item["mask"]] if item.get("mask") else None)
        printed = item["format"].format(value)
        if printed == item["printed"]:
            continue
        floor = item.get("floor")
        if floor is not None and value <= floor and item["value"] <= floor:
            continue  # both at the rounding level
        problems.append(f"{item['label']}: the page prints {item['printed']}, "
                        f"the code now gives {printed}")
    return problems, spec["info"]


def pages(names) -> list[Path]:
    """The results folders of the pages: all folders with a run.json, or the given names."""
    if names:
        return [PAGES_DIR / name for name in names]
    return sorted(path.parent for path in PAGES_DIR.glob("*/run.json"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check the stored results of the comparison "
                                                 "pages against the installed LayTracer.")
    parser.add_argument("pages", nargs="*", help="results folders in docs/source/comparisons "
                                                 "(default: all)")
    parser.add_argument("--strict", action="store_true",
                        help="exit with status 1 if a page must be recomputed")
    args = parser.parse_args(argv)
    annotate = os.environ.get("GITHUB_ACTIONS") == "true"
    level = "error" if args.strict else "warning"
    outdated = 0
    for folder in pages(args.pages):
        start = time.perf_counter()
        sample = folder / SAMPLE_FILE
        if sample.exists():
            problems, info = check_page(sample)
            stored = (f"results of {info.get('date')}, LayTracer commit "
                      f"{info.get('laytracer_commit')}")
        else:
            problems, stored = [f"there is no stored sample ({SAMPLE_FILE}) for the check"], None
        elapsed = time.perf_counter() - start
        details = f"{stored}; check {elapsed:.1f} s" if stored else f"check {elapsed:.1f} s"
        if not problems:
            print(f"{folder.name}: up to date ({details})", flush=True)
            continue
        outdated += 1
        print(f"{folder.name}: MUST BE RECOMPUTED ({details})", flush=True)
        for problem in problems:
            print(f"  - {problem}", flush=True)
        if annotate:
            text = "; ".join(problems).replace("%", "%25").replace("\n", "%0A")
            print(f"::{level} title=Comparison page {folder.name} is outdated::{text}. "
                  "See comparisons/README.md to recompute it.", flush=True)
    if outdated:
        print(f"{outdated} page(s) must be recomputed: see comparisons/README.md.")
    return 1 if args.strict and outdated else 0


if __name__ == "__main__":
    sys.exit(main())
