"""Turning rays and later arrivals: exact rays, LayTracer, Pyrocko cake and ObsPy TauPy.

In layers where the velocity increases with depth, rays turn, and more than one
ray of the direct wave can reach a receiver. Four models from the gallery
examples have such layers. For one source at depth and receivers at the surface,
the script computes all rays of the direct P wave at each offset:

- exactly, in mpmath at 40 significant digits (``common.direct_rays``), with the
  KMAH index of each ray;
- with ``trace_all_direct_rays`` of LayTracer, at the default and at a tight
  offset tolerance;
- with cake, on spheres of several radii R;
- with TauPy, from the Earth-flattening transform of the model, with the
  gradient layers split into sublayers of several thicknesses and with three
  samplings of the model.

cake and TauPy give the arrivals of the phase names of the direct wave. An
arrival and an exact ray at the same offset form a pair when they differ by at
most MATCH_TIME and a relative MATCH_P of the ray parameter. The other arrivals
are sorted into reflections, paths along an interface, repeated arrivals and
others.

Run it from the repository root, in the environment of ``environment.yml``::

    python comparisons/turning_rays.py

It writes the figures and tables of the page ``turning_rays.rst`` into
``docs/source/comparisons/turning_rays/``. It also writes the sample of the
check (``check.npz``, see ``check_pages.py``), with the exact reference, and the
stored results of cake and TauPy (``stored.npz``).

After a change of LayTracer, a fast rerun recomputes only the LayTracer
results, the figures and the tables. It reuses the stored exact reference and
the results of cake and TauPy, so it does not need these codes::

    python comparisons/turning_rays.py --laytracer-only
"""

from __future__ import annotations

import common

common.one_thread()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

import check_pages  # noqa: E402
import laytracer as lt  # noqa: E402

PAGE = "turning_rays"
STORED_FILE = "stored.npz"  # results of cake and TauPy of the last full run
TOLERANCES = (1e-4, 1e-9)   # offset tolerances of LayTracer (m): the default and a tight one
TIMING_REPEATS = 3
MATCH_TIME = 0.05           # largest time difference of a pair (s)
MATCH_P = 2e-3              # largest relative difference of the ray parameter of a pair
EXTRA_TIME = 1e-5           # smallest time window of an other arrival (s), compare_arrivals
CAKE_RADII_M = (1e10, 3e10, 1e11, 3e11, 1e12, 3e12, 1e13, 3e13, 1e14)
EARTH_RADIUS_M = 6_371_000.0
TAUPY_TILT = 1e-8           # tilt of the constant layers, as on the page on direct waves
TAUPY_TOL = 1e-6            # ray_param_tol of TauPy (s/rad)
# The defaults of TauPCreate; the fine sampling halves the steps and divides the
# interpolation error by five (as on the page on direct waves); the finer one has
# ray-parameter steps of 1.1 s/rad.
FINE = {"max_depth_interval": 57.5, "max_range_interval": 1.25, "max_interp_error": 0.01,
        "max_delta_p": 5.5}
SAMPLINGS = {"default": {}, "fine": FINE, "finer": dict(FINE, max_delta_p=1.1)}
LAYTRACER_REQUESTED = ("travel_times", "ray_parameters", "turning_layers", "kmah_indices")
PACKAGES = ("numpy", "scipy", "pandas", "mpmath", "pyrocko", "obspy", "joblib", "matplotlib",
            "cmcrameri")
SOLVER_PACKAGES = ("pyrocko", "obspy")
EXTRA_KINDS = ("reflection", "interface", "repeated", "other")
TIME_FLOOR = 1e-16          # Figure 3 draws smaller errors at these values
P_FLOOR = 1e-17
# Statistics of Table 2: column, LayTracer output, kind (check_pages.statistic), reference
# and mask (keys of the sample without the call name), format.
TABLE_STATISTICS = (
    ("Largest time error, no turning point (s)", "travel_times", "largest_error", "exact_time",
     "mask_straight", "{:.1e}"),
    ("Largest time error, turning rays (s)", "travel_times", "largest_error", "exact_time",
     "mask_turning", "{:.1e}"),
    ("Largest relative error of p", "ray_parameters", "largest_relative_error", "exact_p",
     "mask_matched", "{:.1e}"),
    ("Rays with another turning layer", "turning_layers", "count_different", "exact_layer",
     None, "{:d}"),
    ("Rays with another KMAH index", "kmah_indices", "count_different", "exact_kmah", None,
     "{:d}"),
)


def format_seconds(value: float) -> str:
    """A run time with two significant digits and without an exponent, such as 0.64 or 720."""
    return f"{float(f'{value:.2g}'):g}"


def format_power(value: float) -> str:
    """A digit times a power of ten, such as 3e-08 or 1e+10, as 3e-8 or 1e10."""
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _frame(depth, vp, gradient) -> pd.DataFrame:
    depth, vp, gradient = (np.asarray(a, dtype=float) for a in (depth, vp, gradient))
    return pd.DataFrame({"Depth": depth, "Vp": vp, "Vs": vp / 1.732, "Rho": 2500.0,
                         "dVp_dz": gradient, "dVs_dz": gradient / 1.732})


def models() -> dict:
    """The models of the page on first arrivals without the dip, with the offsets of the
    receivers, the sublayer thicknesses of TauPy (m; None: no split) and the reduction
    velocity of Figure 1 (m, m/s, 1/s)."""
    tops = np.array([0.0, 30e3, 70e3])
    g3 = np.array([0.1, 0.04, 0.01])
    depth5 = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
    a5 = np.array([4.0, 0.0, 1.0, 0.0, 1.5, 0.0])
    b5 = np.array([1800.0, 2400.0, 2400.0, 2700.0, 2250.0, 2000.0])
    return {
        "model_iii": {"title": "Model III", "example": "02",
                      "frame": _frame(tops, g3 * tops + np.array([2000.0, 4000.0, 6100.0]), g3),
                      "source_depth": 100e3, "offsets": np.arange(5e3, 300e3 + 1.0, 5e3),
                      "sublayers": (None, 3000.0, 1000.0, 300.0, 100.0), "reduction": 7500.0},
        "five_layers": {"title": "Five layers", "example": "07",
                        "frame": _frame(depth5, a5 * depth5 + b5, a5), "source_depth": 10.0,
                        "offsets": np.arange(25.0, 2601.0, 25.0),
                        "sublayers": (None, 10.0, 3.0, 1.0), "reduction": 2800.0},
        "transition_zone": {"title": "Transition zone", "example": "07",
                            "frame": _frame([0.0, 1000.0, 1100.0], [2000.0, 2300.0, 2600.0],
                                            [0.3, 3.0, 0.3]),
                            "source_depth": 100.0, "offsets": np.arange(100.0, 8001.0, 100.0),
                            "sublayers": (None, 30.0, 10.0, 3.0), "reduction": 2600.0},
        "sediment": {"title": "Sediment layer", "example": "06",
                     "frame": _frame([0.0, 2000.0], [1800.0, 4500.0], [0.9, 0.0]),
                     "source_depth": 1500.0, "offsets": np.arange(100.0, 6001.0, 100.0),
                     "sublayers": (None, 30.0, 10.0, 3.0), "reduction": 3000.0},
    }


def reference_model(model) -> common.GradientModel:
    return common.GradientModel.from_frame(model["frame"])


def run_parallel(function, tasks):
    """function(*task) for each task, in separate processes."""
    return Parallel(n_jobs=-1, max_nbytes=None)(delayed(function)(*task) for task in tasks)


# --------------------------------------------------------------------------
# Exact reference
# --------------------------------------------------------------------------

REFERENCE_FIELDS = ("time", "p", "layer", "kmah", "deepest")


def exact_rays(model) -> dict:
    """All exact rays of the model, offset by offset: arrays of the fields and of the offset
    index of each ray, sorted by offset, then by time."""
    rays = common.direct_rays(reference_model(model), model["source_depth"], 0.0,
                              model["offsets"])
    rows = [(i, *ray) for i, at_offset in enumerate(rays) for ray in at_offset]
    columns = list(zip(*rows))
    out = {"offset_index": np.array(columns[0], dtype=np.int64)}
    for name, column in zip(REFERENCE_FIELDS, columns[1:]):
        out[name] = np.array(column, dtype=np.int64 if name in ("layer", "kmah") else float)
    return out


def rays_at(reference, i):
    """Numbers of the exact rays at the offset with the index i."""
    return np.flatnonzero(reference["offset_index"] == i)


# --------------------------------------------------------------------------
# Pairs of code arrivals and exact rays
# --------------------------------------------------------------------------

def pairs(times, slownesses, found):
    """Pairs (i, j) of exact rays (times, ray parameters) and arrivals ``found`` [(t, p)] at
    one offset, which minimize the sum of the normalized differences."""
    if len(times) == 0 or len(found) == 0:
        return []
    ft = np.array([f[0] for f in found])
    fp = np.array([f[1] for f in found])
    dt = np.abs(np.asarray(times)[:, None] - ft[None, :])
    dp = np.abs(np.asarray(slownesses)[:, None] - fp[None, :]) / np.asarray(slownesses)[:, None]
    rows, cols = linear_sum_assignment(dt / MATCH_TIME + dp / MATCH_P)
    return [(i, j) for i, j in zip(rows, cols) if dt[i, j] <= MATCH_TIME and dp[i, j] <= MATCH_P]


def other_paths(model, x):
    """(time, ray parameter, kind) of the reflections from the interfaces below the source
    and of the paths along an interface, at the offset x (float64)."""
    reference = reference_model(model)
    out = []
    for depth in model["frame"]["Depth"].to_numpy(dtype=float)[1:]:
        if depth > model["source_depth"]:
            t, p = common.reflection(reference, model["source_depth"], 0.0, depth, x)
            if np.isfinite(t):
                below = float(reference.velocity(reference.layer(depth), depth))
                out.append((t, p, "reflection", p * below))
    out += [(t, p, "interface", np.nan)
            for t, p, _ in common.interface_waves(reference, model["source_depth"], 0.0, x)]
    return out


def compare_arrivals(model, reference, found):
    """The arrivals of a code (``found``: a list [(t, p)] at each offset) against the exact
    rays: its time and ray parameter for each exact ray (NaN where it has none), the
    number of the other arrivals of each kind (EXTRA_KINDS), the largest time difference
    of each kind from its exact path, and the smallest p v below the interface of a
    reflection.

    An other arrival is a reflection or a path along an interface when its time differs
    from the exact time of such a path by at most ``limit``, ten times the largest time
    error of the code at the exact rays or EXTRA_TIME, and its ray parameter by at most a
    relative MATCH_P. It is repeated when it equals another arrival at the same offset.
    """
    t = np.full(reference["time"].size, np.nan)
    p = np.full(reference["time"].size, np.nan)
    rest = []
    for i, x in enumerate(model["offsets"]):
        numbers = rays_at(reference, i)
        arrivals = found[i]
        paired = pairs(reference["time"][numbers], reference["p"][numbers], arrivals)
        for a, b in paired:
            t[numbers[a]], p[numbers[a]] = arrivals[b]
        used = {b for _, b in paired}
        rest += [(x, b, arrivals) for b in range(len(arrivals)) if b not in used]
    limit = max(10.0 * largest(t, reference["time"]) if np.isfinite(t).any() else 0.0,
                EXTRA_TIME)
    extras = dict.fromkeys(EXTRA_KINDS, 0)
    differences = dict.fromkeys(("reflection", "interface"), 0.0)
    smallest_pv = np.inf
    for x, b, arrivals in rest:
        tb, pb = arrivals[b]
        close = [(abs(tb - tc), kind, pv) for tc, pc, kind, pv in other_paths(model, x)
                 if abs(tb - tc) <= limit and abs(pb - pc) <= MATCH_P * pc]
        if close:
            difference, kind, pv = min(close)
            differences[kind] = max(differences[kind], difference)
            if kind == "reflection":
                smallest_pv = min(smallest_pv, pv)
        elif any(abs(tb - tc) <= 1e-9 * tb and abs(pb - pc) <= 1e-9 * pb
                 for c, (tc, pc) in enumerate(arrivals) if c != b):
            kind = "repeated"
        else:
            kind = "other"
        extras[kind] += 1
    return t, p, extras, differences, smallest_pv


# --------------------------------------------------------------------------
# LayTracer
# --------------------------------------------------------------------------

def receivers_of(model) -> np.ndarray:
    offsets = model["offsets"]
    return np.column_stack([offsets, np.zeros_like(offsets), np.zeros_like(offsets)])


def laytracer_call(model, tol):
    """trace_all_direct_rays for each receiver: the list of results."""
    source = np.array([0.0, 0.0, model["source_depth"]])
    return [lt.trace_all_direct_rays(source, receiver, model["frame"], "P",
                                     requested=LAYTRACER_REQUESTED, tol=tol)
            for receiver in receivers_of(model)]


def align(model, reference, outputs):
    """For each LayTracer ray (joined outputs, receiver by receiver): the number of its
    exact partner, or -1."""
    partner = np.full(outputs["travel_times"].size, -1, dtype=np.int64)
    start = 0
    for i, count in enumerate(outputs["ray_counts"]):
        numbers = rays_at(reference, i)
        found = list(zip(outputs["travel_times"][start:start + count],
                         outputs["ray_parameters"][start:start + count]))
        for a, b in pairs(reference["time"][numbers], reference["p"][numbers], found):
            partner[start + b] = numbers[a]
        start += count
    return partner


def aligned_reference(reference, partner) -> dict:
    """The exact values of the partners of the LayTracer rays, and the masks of Table 2."""
    matched = partner >= 0
    safe = np.where(matched, partner, 0)
    layer = np.where(matched, reference["layer"][safe], -2)
    return {"exact_time": np.where(matched, reference["time"][safe], np.nan),
            "exact_p": np.where(matched, reference["p"][safe], np.nan),
            "exact_layer": layer,
            "exact_kmah": np.where(matched, reference["kmah"][safe], -1),
            "mask_matched": matched, "mask_straight": matched & (layer == -1),
            "mask_turning": matched & (layer >= 0)}


def laytracer_results(all_models, references):
    """LayTracer at each tolerance: outputs, partners, the rows of Table 2 and the run
    time per receiver."""
    first = next(iter(all_models.values()))
    laytracer_call({**first, "offsets": first["offsets"][:3]}, TOLERANCES[0])  # warm-up
    results, rows = {}, []
    for key, model in all_models.items():
        reference = references[key]
        for tol in TOLERANCES:
            runs = []
            for _ in range(TIMING_REPEATS):
                start = time.perf_counter()
                calls = laytracer_call(model, tol)
                runs.append(time.perf_counter() - start)
            outputs = {name: check_pages.join_outputs(calls, name)
                       for name in (*LAYTRACER_REQUESTED, "ray_counts")}
            partner = align(model, reference, outputs)
            aligned = aligned_reference(reference, partner)
            row = {"Model": model["title"], "Offset tolerance tol (m)": format_power(tol),
                   "Rays found": f"{int(aligned['mask_matched'].sum())} of "
                                 f"{reference['time'].size}",
                   "Rays without an exact partner": f"{int(np.sum(partner < 0))}"}
            for label, output, kind, ref, mask, fmt in TABLE_STATISTICS:
                if mask is not None and not aligned[mask].any():
                    row[label] = ""
                    continue
                value = check_pages.statistic(kind, outputs[output], aligned[ref],
                                              aligned[mask] if mask else None)
                row[label] = fmt.format(value)
            seconds = float(np.median(runs)) / len(model["offsets"])
            row["Run time per receiver (ms)"] = format_seconds(1e3 * seconds)
            rows.append(row)
            results[(key, tol)] = {"outputs": outputs, "partner": partner, "aligned": aligned,
                                   "seconds": seconds}
        print(f"LayTracer, {model['title']}: {rows[-2:]}", flush=True)
    return results, rows


# --------------------------------------------------------------------------
# Model files of cake and TauPy
# --------------------------------------------------------------------------

def velocity(frame, k, z, column="Vp"):
    gradient = frame["dVp_dz" if column == "Vp" else "dVs_dz"].iloc[k]
    return float(frame[column].iloc[k]) + float(gradient) * (z - float(frame["Depth"].iloc[k]))


def model_bottom(model, reference) -> tuple[float, float]:
    """The depth to which TauPy splits the gradient layers, 10 % below the deepest point
    of the exact rays, and the bottom of the model files, twice as deep."""
    z_fine = 1.1 * max(float(np.max(reference["deepest"])), model["source_depth"]) + 10.0
    return z_fine, max(2.0 * z_fine, float(model["frame"]["Depth"].iloc[-1]) + 1000.0)


def pieces(frame, sublayer, z_fine, z_bottom):
    """(top, bottom, layer) of the layers down to z_bottom, with the gradient layers split
    into sublayers of the given thickness down to z_fine (None: no split)."""
    tops = frame["Depth"].to_numpy(dtype=float)
    bottoms = np.append(tops[1:], z_bottom)
    out = []
    for k, (top, bottom) in enumerate(zip(tops, bottoms)):
        if sublayer is None or float(frame["dVp_dz"].iloc[k]) == 0.0:
            out.append((top, bottom, k))
            continue
        fine_bottom = min(bottom, max(top, z_fine))
        edges = [top]
        if fine_bottom > top:
            n = int(math.ceil((fine_bottom - top) / sublayer - 1e-9))
            edges = list(np.linspace(top, fine_bottom, n + 1))
        if fine_bottom < bottom:
            edges.append(bottom)
        out += [(a, b, k) for a, b in zip(edges[:-1], edges[1:])]
    return out


def cake_pieces(frame, radius, z_bottom):
    """The layers of the model file of cake. cake divides by zero for a layer whose thickness
    is 1e-9 of the radius of its top, so such a layer is split in two; the split does not
    change the model."""
    out = []
    for top, bottom, k in pieces(frame, None, 0.0, z_bottom):
        parts = [(top, bottom)]
        while any(abs((b - a) - 1e-9 * (radius - a)) <= 1e-6 * (b - a) for a, b in parts):
            parts = [half for a, b in parts for half in ((a, (a + b) / 2), ((a + b) / 2, b))]
        out += [(a, b, k) for a, b in parts]
    return out


def write_nd(frame, layers, path: Path, transform, interfaces=(), keywords=None) -> Path:
    """A model file in the nd format (km, km/s, g/cm^3); ``transform(z, k, sign)`` gives the
    depth and the factor of the velocities at the top (sign -1) and the bottom (+1) of a
    layer. The depth of a top is repeated where the velocities jump and at the depths of
    ``interfaces``. ``keywords`` maps a depth to a keyword line, such as ``mantle``,
    before the top at that depth."""
    keywords = keywords or {}
    lines, last = [], None
    for a, b, k in layers:
        rho = float(frame["Rho"].iloc[k]) / 1000
        ends = []
        for z, sign in ((a, -1.0), (b, 1.0)):
            depth_km, factor = transform(z, k, sign)
            ends.append((depth_km, velocity(frame, k, z, "Vp") * factor,
                         velocity(frame, k, z, "Vs") * factor))
        keyword = [word for depth, word in keywords.items() if abs(a - depth) < 1e-6]
        lines += keyword
        if last is None or keyword or any(abs(a - depth) < 1e-6 for depth in interfaces) \
                or abs(last[1] - ends[0][1]) > 1e-12 or abs(last[2] - ends[0][2]) > 1e-12:
            lines.append(f"{ends[0][0]:.12f} {ends[0][1]:.15f} {ends[0][2]:.15f} {rho:.6f}")
        lines.append(f"{ends[1][0]:.12f} {ends[1][1]:.15f} {ends[1][2]:.15f} {rho:.6f}")
        last = ends[1]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def taup_depth_km(z) -> float:
    """Depth on the sphere of the Earth-flattening transform in km, rounded to the 12
    decimals of the model file of TauP (see the page on direct waves)."""
    return float(f"{EARTH_RADIUS_M * (1.0 - math.exp(-float(z) / EARTH_RADIUS_M)) / 1000:.12f}")


def write_taup_nd(frame, layers, path: Path, moho=None) -> Path:
    """The Earth-flattening transform of the layers as a model file of TauP.

    A flat depth z maps to the radius R exp(-z/R) and a velocity v to v exp(-z/R).
    In a constant layer the spherical slowness is then constant, which TauP cannot
    build, so its velocity at the top is multiplied by 1 - TAUPY_TILT and at its
    bottom by 1 + TAUPY_TILT. The layers below the model are a placeholder that the
    phases p and Pg do not reach: the keyword ``mantle`` marks the bottom of the model,
    or the interface at the flat depth ``moho``, along which TauP gives the head wave Pn.
    """
    def transform(z, k, sign):
        tilt = TAUPY_TILT if float(frame["dVp_dz"].iloc[k]) == 0.0 else 0.0
        return taup_depth_km(z), math.exp(-z / EARTH_RADIUS_M) / 1000 * (1 + sign * tilt)

    write_nd(frame, layers, path, transform, keywords={} if moho is None else {moho: "mantle"})
    top_speed = max(float(line.split()[1]) for line in path.read_text().splitlines()
                    if line[:1].isdigit())
    vm = max(8.0, 1.2 * top_speed)
    deepest = taup_depth_km(layers[-1][1])
    extra = ["mantle"] if moho is None else []
    extra += [f"{deepest:.12f} {vm:.4f} {vm / 1.8:.4f} 3.3",
              f"2891.0 {vm + 5:.4f} 7.2 5.5", "outer-core", "2891.0 8.0 0.0 9.9",
              "5150.0 10.3 0.0 12.1", "inner-core", "5150.0 11.0 3.5 12.7", "6371.0 11.3 3.7 13.0"]
    path.write_text(path.read_text() + "\n".join(extra) + "\n", encoding="ascii")
    return path


# --------------------------------------------------------------------------
# cake and TauPy
# --------------------------------------------------------------------------

def run_cake(model, radius, z_bottom, folder):
    """All arrivals of the phases p and P at each offset, and the run time per receiver."""
    from pyrocko import cake

    frame = model["frame"]
    path = write_nd(frame, cake_pieces(frame, radius, z_bottom),
                    Path(folder) / f"cake_{model['title']}_{radius:g}.nd".replace(" ", "_"),
                    lambda z, k, sign: (z / 1000, 1.0 / 1000))
    cake.earthradius = radius
    cake.d2m = cake.d2r * radius
    cake.m2d = 1.0 / cake.d2m
    try:
        cake_model = cake.load_model(str(path), format="nd")
        degrees = np.degrees(model["offsets"] / radius)
        found = [[] for _ in degrees]
        start = time.perf_counter()
        for phase in ("p", "P"):
            for ray in cake_model.arrivals(distances=degrees.tolist(),
                                           phases=[cake.PhaseDef(phase)],
                                           zstart=model["source_depth"], zstop=0.0):
                i = int(np.argmin(np.abs(degrees - float(ray.x))))
                if abs(np.radians(degrees[i] - float(ray.x))) * radius < 1e-3:
                    found[i].append((float(ray.t), float(ray.p) / radius))  # p in s/rad
        seconds = (time.perf_counter() - start) / len(degrees)
    except Exception as error:  # noqa: BLE001  a failure is a result of the page
        return {"error": f"{type(error).__name__}: {error}"}
    return {"found": found, "seconds": seconds,
            "split": len(cake_pieces(frame, radius, z_bottom)) > len(frame)}


def run_taupy(model, sublayer, sampling, z_fine, z_bottom, folder):
    """All arrivals of the phases p and Pg at each offset, the run time per receiver and the
    build time and size of the model."""
    from obspy.taup import TauPyModel
    from obspy.taup.taup_create import TauPCreate

    frame = model["frame"]
    stem = f"taup_{model['title']}_{sublayer}_{sampling}".replace(" ", "_")
    path = write_taup_nd(frame, pieces(frame, sublayer, z_fine, z_bottom),
                         Path(folder) / f"{stem}.nd")
    npz = Path(folder) / f"{stem}.npz"
    start = time.perf_counter()
    creator = TauPCreate(str(path), str(npz), **SAMPLINGS[sampling])
    creator.load_velocity_model()
    # In layers of almost constant spherical slowness and in thin layers, the power-law
    # formulas of TauP overflow or divide by zero, and TauP falls back to linear ones.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        creator.run()
    build = time.perf_counter() - start
    taup = TauPyModel(model=str(npz))
    found = []
    start = time.perf_counter()
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for x in model["offsets"]:
            wanted = math.degrees(float(x) / EARTH_RADIUS_M)
            arrivals = taup.get_travel_times(
                source_depth_in_km=taup_depth_km(model["source_depth"]),
                distance_in_degree=wanted, phase_list=["p", "Pg"], receiver_depth_in_km=0.0,
                ray_param_tol=TAUPY_TOL)
            # TauP also gives rays the long way round the sphere: keep the requested distance
            found.append([(float(a.time), float(a.ray_param) / EARTH_RADIUS_M)
                          for a in arrivals if abs(float(a.purist_distance) - wanted) < 1e-9])
    seconds = (time.perf_counter() - start) / len(model["offsets"])
    points = sum(1 for line in path.read_text().splitlines() if line[:1].isdigit())
    return {"found": found, "seconds": seconds, "build": build, "points": points}


def settings_of(model):
    """The settings of cake and TauPy for one model: (key, code, label, parameters)."""
    out = [(f"cake_{format_power(r)}", "cake", f"R = {format_power(r)} m", {"radius": r})
           for r in CAKE_RADII_M]
    finest = model["sublayers"][-1]
    taupy = [(sub, "default") for sub in model["sublayers"]]
    taupy += [(finest, "fine"), (finest, "finer")]
    for sub, sampling in taupy:
        split = "no sublayers" if sub is None else f"sublayers {sub:g} m"
        out.append((f"taupy_{sub}_{sampling}", "taupy", f"{split}, {sampling} sampling",
                    {"sublayer": sub, "sampling": sampling}))
    return out


def run_solvers(all_models, references):
    """cake and TauPy at all settings, in parallel: the summary of each run (one row for each
    model and setting) and the times and ray parameters of each code for the exact rays."""
    tasks, keys, priority = [], [], []
    with tempfile.TemporaryDirectory() as folder:
        for key, model in all_models.items():
            z_fine, z_bottom = model_bottom(model, references[key])
            for setting, code, label, parameters in settings_of(model):
                if code == "cake":
                    tasks.append((run_cake, (model, parameters["radius"], z_bottom, folder)))
                    priority.append((3, 0))
                else:
                    tasks.append((run_taupy, (model, parameters["sublayer"],
                                              parameters["sampling"], z_fine, z_bottom, folder)))
                    size = len(pieces(model["frame"], parameters["sublayer"], z_fine, z_bottom))
                    priority.append((("finer", "fine", "default").index(parameters["sampling"]),
                                     -size))
                keys.append((key, setting, code, label, parameters))
        # the longest TauP builds first: the finest samplings and the most layers
        order = sorted(range(len(tasks)), key=lambda n: priority[n])
        done = Parallel(n_jobs=-1, max_nbytes=None)(
            delayed(tasks[n][0])(*tasks[n][1]) for n in order)
    results = dict(zip(order, done))
    summary, values = [], {}
    for n, (key, setting, code, label, parameters) in enumerate(keys):
        result = results[n]
        row = {"model": key, "setting": setting, "code": code, "label": label,
               "radius": parameters.get("radius"), "sublayer": parameters.get("sublayer"),
               "sampling": parameters.get("sampling"), "error": result.get("error"),
               "seconds": result.get("seconds"), "build": result.get("build"),
               "points": result.get("points"), "split": result.get("split")}
        if row["error"] is None:
            t, p, extras, differences, smallest_pv = compare_arrivals(
                all_models[key], references[key], result["found"])
            values[(key, setting)] = (t, p)
            row.update({f"extra_{kind}": count for kind, count in extras.items()})
            row.update({f"largest_{kind}_difference": value
                        for kind, value in differences.items()})
            row["smallest_pv_reflection"] = smallest_pv if np.isfinite(smallest_pv) else None
        summary.append(row)
        print(f"{all_models[key]['title']}, {code} {label}: "
              + (row["error"] if row["error"] else
                 f"missing {int(np.isnan(values[(key, setting)][0]).sum())}, other arrivals "
                 f"{extras}, largest differences {differences}"), flush=True)
    return pd.DataFrame(summary), values


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def largest(values, reference, mask=None, relative=False):
    """Largest absolute (or relative) difference; NaN values are left out."""
    if mask is not None:
        values, reference = values[mask], reference[mask]
    error = np.abs(values - reference)
    if relative:
        error = error / np.abs(reference)
    return float(np.nanmax(error)) if np.isfinite(error).any() else np.nan


def add_errors(summary, values, references):
    """Columns of the errors and of the missing rays of each run of cake and TauPy."""
    summary = summary.copy()
    for column in ("missing", "largest_time", "largest_p"):
        summary[column] = np.nan
    for n, row in summary.iterrows():
        if (row["model"], row["setting"]) not in values:
            continue
        t, p = values[(row["model"], row["setting"])]
        reference = references[row["model"]]
        summary.loc[n, "missing"] = int(np.isnan(t).sum())
        summary.loc[n, "largest_time"] = largest(t, reference["time"])
        summary.loc[n, "largest_p"] = largest(p, reference["p"], relative=True)
    return summary


def best_settings(summary):
    """For each model and code, the setting with the smallest largest time error among the
    settings that find all exact rays."""
    complete = summary[summary["missing"] == 0]
    best = complete.loc[complete.groupby(["model", "code"])["largest_time"].idxmin()]
    return {(row["model"], row["code"]): row["setting"] for _, row in best.iterrows()}


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def depth_text(depth):
    return f"{depth / 1000:g} km" if depth >= 10e3 else f"{depth:g} m"


def family_names(model):
    """Name of each turning layer of the model (-1: no turning point)."""
    frame = model["frame"]
    tops = frame["Depth"].to_numpy(dtype=float)
    names = {-1: "No turning point"}
    for k, top in enumerate(tops):
        if frame["dVp_dz"].iloc[k] > 0:
            upper = max(top, model["source_depth"])
            names[k] = (f"Turns from {depth_text(upper)} to {depth_text(tops[k + 1])}"
                        if k + 1 < len(tops) else f"Turns below {depth_text(upper)}")
    return names


# LayTracer rays of Figure 1: open circles, so that the exact curves show through them
RAY_MARKER = {"marker": "o", "markersize": 3.4, "markerfacecolor": "none",
              "markeredgecolor": "k", "markeredgewidth": 0.7}


def figure_branches(all_models, curves, references, laytracer, path: Path) -> None:
    fig = plt.figure(figsize=(10.0, 8.8))
    outer = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.22)
    for n, (key, model) in enumerate(all_models.items()):
        inner = outer[n // 2, n % 2].subgridspec(2, 1, height_ratios=(3.0, 1.0), hspace=0.08)
        ax = fig.add_subplot(inner[0])
        counts = fig.add_subplot(inner[1], sharex=ax)
        v_red = model["reduction"]
        x_max = model["offsets"][-1] / 1000
        names = family_names(model)
        colors = {layer: f"C{i}" for i, layer in enumerate(names)}
        for layer, x, t, kmah in curves[key]:
            keep = x <= model["offsets"][-1] * 1.02
            x, t, kmah = x[keep], t[keep], kmah[keep]
            reduced = t - x / v_red
            for value, style in ((0, "-"), (1, "--")):
                ax.plot(x / 1000, np.where(kmah == value, reduced, np.nan), color=colors[layer],
                        linestyle=style, linewidth=1.8, zorder=3)  # on the open circles
        outputs = laytracer[(key, TOLERANCES[0])]["outputs"]
        x_rays = np.repeat(model["offsets"], outputs["ray_counts"])
        ax.plot(x_rays / 1000, outputs["travel_times"] - x_rays / v_red, linestyle="none",
                **RAY_MARKER)
        ax.set_xlim(0.0, x_max)
        ax.set_ylabel(f"T - X / {v_red / 1000:g} km/s (s)")
        ax.set_title(f"({'abcd'[n]}) {model['title']}, source at "
                     f"{depth_text(model['source_depth'])}", loc="left")
        ax.tick_params(labelbottom=False)
        ax.grid(alpha=0.3)
        handles = [Line2D([], [], color=colors[layer], linewidth=1.8, label=name)
                   for layer, name in names.items()
                   if any(layer == c[0] for c in curves[key])]
        if any(np.any(c[3] == 1) for c in curves[key]):
            handles.append(Line2D([], [], color="0.4", linestyle="--", linewidth=1.8,
                                  label="KMAH index 1"))
        handles.append(Line2D([], [], linestyle="none", label="LayTracer", **RAY_MARKER))
        ax.legend(handles=handles, fontsize=7, loc="best", frameon=True, framealpha=0.85)
        reference = references[key]
        exact_counts = np.bincount(reference["offset_index"], minlength=len(model["offsets"]))
        step = (model["offsets"][1] - model["offsets"][0]) / 1000
        counts.bar(model["offsets"] / 1000, exact_counts, width=0.8 * step, color="0.75",
                   label="Exact")
        counts.plot(model["offsets"] / 1000, outputs["ray_counts"], linestyle="none",
                    label="LayTracer", **RAY_MARKER)
        counts.set_ylim(0, 3.6)
        counts.set_yticks([0, 1, 2, 3])
        counts.set_ylabel("Rays")
        counts.set_xlabel("Offset X (km)")
        counts.grid(alpha=0.3, axis="y")
    fig.savefig(path)
    plt.close(fig)


# Codes of Figure 3: label, colour, line width and marker. The thin line of the tight
# tolerance is drawn on the thick one of the default, which shows where the two coincide.
FIGURE_CODES = {
    "laytracer_1e-4": ("LayTracer, tol = 1e-4 m (default)", "k", 2.2, None),
    "laytracer_1e-9": ("LayTracer, tol = 1e-9 m", "0.7", 0.9, None),
    "cake": ("cake, best R of the model (Table 3)", "C0", 1.1, "o"),
    "taupy": ("TauPy, best setting of the model (Table 3)", "C1", 1.1, "s"),
}


def by_offset(model, reference, t, p, column):
    """Largest error over the rays at each offset: of the time (column 0) or the relative
    error of the ray parameter (column 1)."""
    out = np.full(len(model["offsets"]), np.nan)
    for i in range(len(model["offsets"])):
        numbers = rays_at(reference, i)
        if numbers.size:
            out[i] = (largest(t[numbers], reference["time"][numbers]) if column == 0 else
                      largest(p[numbers], reference["p"][numbers], relative=True))
    return out


def code_values(key, reference, laytracer, values, best):
    """Times and ray parameters of each code of Figure 3 for the exact rays."""
    out = {}
    for tol in TOLERANCES:
        result = laytracer[(key, tol)]
        t = np.full(reference["time"].size, np.nan)
        p = np.full(reference["time"].size, np.nan)
        matched = result["partner"] >= 0
        t[result["partner"][matched]] = result["outputs"]["travel_times"][matched]
        p[result["partner"][matched]] = result["outputs"]["ray_parameters"][matched]
        out[f"laytracer_{format_power(tol)}"] = (t, p)
    for code in ("cake", "taupy"):
        if (key, code) in best:
            out[code] = values[(key, best[(key, code)])]
    return out


def figure_errors(all_models, references, laytracer, values, best, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 6.0), sharey="row", layout="constrained")
    for col, (key, model) in enumerate(all_models.items()):
        reference = references[key]
        codes = code_values(key, reference, laytracer, values, best)
        for row, floor in ((0, TIME_FLOOR), (1, P_FLOOR)):
            ax = axes[row, col]
            for code, (label, colour, width, marker) in FIGURE_CODES.items():
                if code not in codes:
                    continue
                errors = by_offset(model, reference, *codes[code], row)
                ax.plot(model["offsets"] / 1000, np.maximum(errors, floor), color=colour,
                        marker=marker, markersize=2.5, linewidth=width, label=label)
            ax.set_yscale("log")
            ax.set_xlim(0.0, model["offsets"][-1] / 1000)
            ax.grid(alpha=0.3, which="major")
            ax.set_title(f"({'abcdefgh'[4 * row + col]}) {model['title']}", loc="left")
            if row == 1:
                ax.set_xlabel("Offset X (km)")
    axes[0, 0].set_ylabel("Largest |time error| (s)")
    axes[1, 0].set_ylabel("Largest relative error of p")
    handles = [Line2D([], [], color=colour, marker=marker, markersize=2.5, linewidth=width,
                      label=label) for label, colour, width, marker in FIGURE_CODES.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def figure_settings(all_models, summary, laytracer_largest, path: Path) -> None:
    """Figure 2: the largest time error of each setting of cake and TauPy that finds all exact
    rays. ``laytracer_largest``: the largest time error of LayTracer with the default
    tolerance, and the title of its model."""
    laytracer_largest, laytracer_model = laytracer_largest
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.6), layout="constrained")
    markers = "osD^"
    for n, (key, model) in enumerate(all_models.items()):
        colour, marker = f"C{n}", markers[n]
        part = summary[(summary.model == key) & (summary.code == "cake")]
        complete = part[part.missing == 0]
        left.loglog(complete.radius, complete.largest_time, color=colour, marker=marker,
                    markersize=5, linewidth=1.2, label=model["title"])
        part = summary[(summary.model == key) & (summary.code == "taupy") & (summary.missing == 0)]
        default = part[part.sampling == "default"]
        right.loglog(default.points, default.largest_time, color=colour, marker=marker,
                     markersize=5, linewidth=1.2, label=f"{model['title']}, default sampling")
        for sampling, face in (("fine", "white"), ("finer", colour)):
            rows = part[part.sampling == sampling]
            right.loglog(rows.points, rows.largest_time, color=colour, marker=marker,
                         markersize=8 if sampling == "finer" else 7, linestyle="none",
                         markerfacecolor=face, markeredgewidth=1.4)
    left.xaxis.set_major_locator(FixedLocator(CAKE_RADII_M))
    left.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: format_power(v)))
    left.xaxis.set_minor_formatter(NullFormatter())
    left.tick_params(axis="x", labelrotation=45)
    left.set_xlabel("Radius R of the sphere (m)")
    left.set_ylabel("Largest |time error| (s)")
    left.set_title("(a) cake", loc="left")
    right.set_xlabel("Points in the model file of TauP")
    right.set_ylabel("Largest |time error| (s)")
    right.set_title(f"(b) TauPy, ray_param_tol = {format_power(TAUPY_TOL)} s/rad", loc="left")
    for ax in (left, right):
        ax.axhline(laytracer_largest, color="0.4", linestyle=":", linewidth=1.2)
        ax.grid(alpha=0.3, which="major")
    handles, _ = left.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.4", linestyle=":", linewidth=1.2,
                       label=f"LayTracer, tol = 1e-4 m, largest error ({laytracer_model})"),
                Line2D([], [], color="0.4", marker="o", linestyle="none", markerfacecolor="white",
                       markeredgewidth=1.4, markersize=7,
                       label="TauPy, fine sampling, thinnest sublayers"),
                Line2D([], [], color="0.4", marker="o", linestyle="none", markersize=8,
                       label="TauPy, finer sampling, thinnest sublayers")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def format_error(value) -> str:
    """An error with two digits, or an empty cell where none is defined."""
    return "" if not np.isfinite(value) else ("0" if value == 0 else f"{value:.1e}")


def write_model_table(out, all_models, references):
    """Table 1."""
    rows = []
    for key, model in all_models.items():
        frame, reference = model["frame"], references[key]
        km = model["source_depth"] >= 10e3
        scale, unit = (1000.0, "km") if km else (1.0, "m")
        offsets = model["offsets"]
        counts = np.bincount(reference["offset_index"], minlength=len(offsets))
        rows.append({
            "Model": model["title"], "Example": model["example"],
            "Tops of the layers": f"{', '.join(f'{v / scale:g}' for v in frame['Depth'])} {unit}",
            "VP at the tops (m/s)": ", ".join(f"{v:g}" for v in frame["Vp"]),
            "Gradients (1/s)": ", ".join(f"{v:g}" for v in frame["dVp_dz"]),
            "Source depth": f"{model['source_depth'] / scale:g} {unit}",
            "Offsets": f"{offsets[0] / scale:g} to {offsets[-1] / scale:g} {unit}, every "
                       f"{(offsets[1] - offsets[0]) / scale:g} {unit}",
            "Exact rays": f"{reference['time'].size}",
            "Offsets with 2 or 3 rays": f"{int(np.sum(counts > 1))}",
            "Offsets without a ray": f"{int(np.sum(counts == 0))}",
        })
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)


def extra_text(row) -> str:
    """The other arrivals of a run of cake or TauPy, by kind."""
    names = {"reflection": "reflections", "interface": "along an interface",
             "repeated": "repeated", "other": "other"}
    parts = [f"{int(row[f'extra_{kind}'])} {names[kind]}" for kind in EXTRA_KINDS
             if row[f"extra_{kind}"] > 0]
    return ", ".join(parts)


def code_rows(all_models, summary, references, settings):
    """Rows of Table 3 (the given settings) or Table 4 (all settings)."""
    rows = []
    titles = {key: model["title"] for key, model in all_models.items()}
    for _, row in summary.iterrows():
        if settings is not None and settings.get((row["model"], row["code"])) != row["setting"]:
            continue
        n_exact = references[row["model"]]["time"].size
        failed = isinstance(row["error"], str)
        rows.append({
            "Model": titles[row["model"]],
            "Code": "cake" if row["code"] == "cake" else "TauPy",
            "Setting": row["label"],
            "Rays found": "" if failed else f"{n_exact - int(row['missing'])} of {n_exact}",
            "Other arrivals": f"fails: {row['error']}" if failed else extra_text(row),
            "Largest time error (s)": "" if failed else format_error(row["largest_time"]),
            "Largest relative error of p": "" if failed else format_error(row["largest_p"]),
            "Run time per receiver (ms)": "" if failed else format_seconds(1e3 * row["seconds"]),
            "TauP model build (s)": (format_seconds(row["build"]) if row["code"] == "taupy"
                                     and not failed else ""),
        })
    return pd.DataFrame(rows)


def write_tables(out, all_models, references, summary, best, laytracer_rows, info, rerun=None):
    """Tables 1 to 5 and run.json. ``info`` describes the full run. A LayTracer-only rerun,
    described by ``rerun``, adds a row to Table 5."""
    write_model_table(out, all_models, references)
    pd.DataFrame(laytracer_rows).to_csv(out / "laytracer.csv", index=False)
    code_rows(all_models, summary, references, best).to_csv(out / "codes.csv", index=False)
    code_rows(all_models, summary, references, None).to_csv(out / "settings.csv", index=False)
    info = dict(info)
    info.pop("laytracer_rerun", None)
    versions = info.pop("versions")
    rows = [("Date", info["date"]),
            ("LayTracer commit", info["laytracer_commit"]
             + (" (modified)" if info["laytracer_modified"] else ""))]
    if rerun is not None:
        changed = [f"{name} {version}" for name, version in rerun["versions"].items()
                   if versions.get(name) != version]
        if rerun["python"] != info["python"]:
            changed.insert(0, f"Python {rerun['python']}")
        if (rerun["platform"], rerun["processor"]) != (info["platform"], info["processor"]):
            changed.append(f"{rerun['platform']}, {rerun['processor']}")
        rows.append(("LayTracer rerun", f"{rerun['date']}, LayTracer commit "
                     f"{rerun['laytracer_commit']}"
                     + (" (modified)" if rerun["laytracer_modified"] else "")
                     + (f", with {', '.join(changed)}" if changed else "")
                     + ": Table 2 and the LayTracer results of Figures 1 to 3 were computed "
                       "again; the other results are from the run above"))
    rows += [("Python", info["python"]), ("Platform", info["platform"]),
             ("Processor", info["processor"])]
    rows += list(versions.items())
    titles = {key: model["title"] for key, model in all_models.items()}
    split = [f"{titles[row['model']]} at R = {format_power(row['radius'])} m"
             for _, row in summary.iterrows() if row["split"] in (True,)]
    rows += [("Threads", "1"), ("Seed", "none: the comparison has no random numbers"),
             ("Pairs", f"an arrival and an exact ray at the same offset differ by at most "
                       f"{MATCH_TIME * 1000:g} ms and a relative {format_power(MATCH_P)} of "
                       "the ray parameter"),
             ("cake", f"phases p and P; radii {format_power(CAKE_RADII_M[0])} to "
                      f"{format_power(CAKE_RADII_M[-1])} m"
                      + (f"; a layer whose thickness is 1e-9 of the radius of its top is split "
                         f"in two, because cake divides by zero for it ({', '.join(split)})"
                         if split else "")),
             ("TauPy", f"phases p and Pg; Earth-flattening transform with R = "
                       f"{EARTH_RADIUS_M / 1000:g} km; velocity tilt "
                       f"{format_power(TAUPY_TILT)} in the constant layers; ray_param_tol "
                       f"{format_power(TAUPY_TOL)} s/rad"),
             ("Command", info["command"])]
    pd.DataFrame(rows, columns=["Item", "Value"]).to_csv(out / "run.csv", index=False)
    run = {**info, "versions": versions}
    if rerun is not None:
        run["laytracer_rerun"] = rerun
    common.write_json(run, out / "run.json")


# --------------------------------------------------------------------------
# Stored results: the sample of the check and the results of cake and TauPy
# --------------------------------------------------------------------------

def write_sample(out, all_models, references, laytracer, info):
    """check.npz: the LayTracer calls of Table 2, their outputs, the exact rays and their
    values for the LayTracer rays."""
    arrays, calls, statistics, frames = {}, [], [], {}
    for key, model in all_models.items():
        reference = references[key]
        arrays[f"receivers_{key}"] = receivers_of(model)
        for name in ("offset_index", *REFERENCE_FIELDS):
            arrays[f"reference_{name}_{key}"] = reference[name]
        frames[key] = {column: model["frame"][column].tolist() for column in model["frame"]}
        rounding = {"travel_times": 1e-12 * float(np.max(reference["time"])),
                    "ray_parameters": 1e-12 * float(np.max(reference["p"]))}
        for tol in TOLERANCES:
            name = f"{key}_tol_{format_power(tol)}"
            result = laytracer[(key, tol)]
            converged = tol == min(TOLERANCES)
            outputs = {output: ({"rtol": 1e-12, "atol": rounding[output]} if converged
                                else {"values": False})
                       for output in ("travel_times", "ray_parameters")}
            outputs.update({output: {"exact": True}
                            for output in ("turning_layers", "kmah_indices", "ray_counts")})
            calls.append({"name": name, "function": "trace_all_direct_rays", "model": key,
                          "source": [0.0, 0.0, model["source_depth"]],
                          "receivers": f"receivers_{key}", "per_receiver": True,
                          "kwargs": {"source_phase": "P",
                                     "requested": sorted(LAYTRACER_REQUESTED), "tol": tol},
                          "outputs": outputs})
            for output in outputs:
                arrays[f"{name}__{output}"] = result["outputs"][output]
            for field, values in result["aligned"].items():
                arrays[f"{field}_{name}"] = values
            for label, output, kind, ref, mask, fmt in TABLE_STATISTICS:
                if mask is not None and not result["aligned"][mask].any():
                    continue
                value = check_pages.statistic(kind, result["outputs"][output],
                                              result["aligned"][ref],
                                              result["aligned"][mask] if mask else None)
                statistics.append({
                    "label": f"Table 2, {model['title']}, tol = {format_power(tol)} m, {label}",
                    "kind": kind, "call": name, "output": output, "reference": f"{ref}_{name}",
                    "mask": f"{mask}_{name}" if mask else None, "format": fmt, "value": value,
                    "printed": fmt.format(value),
                    "floor": (rounding["travel_times"] if kind == "largest_error" else
                              1e-12 if kind == "largest_relative_error" else None)})
    check_pages.save_sample(
        out / check_pages.SAMPLE_FILE, calls=calls, statistics=statistics, arrays=arrays,
        models=frames, info={key: info[key] for key in ("date", "laytracer_commit",
                                                        "laytracer_modified", "command")})


def write_stored(out, summary, values, info):
    """stored.npz: the results of cake and TauPy of a full run, for a LayTracer-only rerun."""
    about = {"date": info["date"], "laytracer_commit": info["laytracer_commit"],
             "versions": {name: info["versions"].get(name) for name in SOLVER_PACKAGES}}
    keys = [list(key) for key in values]
    records = common.records_json(summary)
    arrays = {f"{part}_{i}": array for i, key in enumerate(values)
              for part, array in zip(("t", "p"), values[key])}
    np.savez_compressed(out / STORED_FILE, info=np.array(json.dumps(about)),
                        summary=np.array(records), keys=np.array(json.dumps(keys)), **arrays)


def load_stored(out, all_models):
    """The exact rays, the results of cake and TauPy and the run information of the last
    full run."""
    references = {}
    with np.load(out / check_pages.SAMPLE_FILE, allow_pickle=False) as data:
        for key, model in all_models.items():
            if not np.array_equal(data[f"receivers_{key}"], receivers_of(model)):
                raise SystemExit("The receivers of the page changed: run the full script.")
            references[key] = {name: data[f"reference_{name}_{key}"]
                               for name in ("offset_index", *REFERENCE_FIELDS)}
    with np.load(out / STORED_FILE, allow_pickle=False) as data:
        summary = pd.DataFrame(json.loads(str(data["summary"])))
        keys = json.loads(str(data["keys"]))
        values = {tuple(key): (data[f"t_{i}"], data[f"p_{i}"]) for i, key in enumerate(keys)}
    full_run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    return references, summary, values, full_run


def main():
    parser = argparse.ArgumentParser(description="Compute the results of the page on turning "
                                                 "rays and later arrivals.")
    parser.add_argument("--laytracer-only", action="store_true",
                        help="recompute only the LayTracer results, and reuse the stored exact "
                             "reference and the results of cake and TauPy")
    args = parser.parse_args()
    common.configure_matplotlib()
    out = common.output_dir(PAGE)
    all_models = models()

    if args.laytracer_only:
        references, summary, values, full_run = load_stored(out, all_models)
        print(f"Stored results of the full run of {full_run['date']}", flush=True)
    else:
        start = time.perf_counter()
        references = {key: exact_rays(model) for key, model in all_models.items()}
        print(f"Exact reference of {sum(r['time'].size for r in references.values())} rays in "
              f"{time.perf_counter() - start:.1f} s", flush=True)

    laytracer, laytracer_rows = laytracer_results(all_models, references)
    if not args.laytracer_only:
        summary, values = run_solvers(all_models, references)
        summary = add_errors(summary, values, references)
    best = best_settings(summary)
    curves = {key: common.branch_curves(reference_model(model), model["source_depth"], 0.0)
              for key, model in all_models.items()}
    laytracer_largest = max((largest(result["outputs"]["travel_times"],
                                     result["aligned"]["exact_time"]), all_models[key]["title"])
                            for (key, tol), result in laytracer.items() if tol == TOLERANCES[0])
    figure_branches(all_models, curves, references, laytracer, out / "branches.png")
    figure_errors(all_models, references, laytracer, values, best, out / "errors.png")
    figure_settings(all_models, summary, laytracer_largest, out / "settings.png")

    if args.laytracer_only:
        rerun = common.run_information([p for p in PACKAGES if p not in SOLVER_PACKAGES])
        write_tables(out, all_models, references, summary, best, laytracer_rows, full_run,
                     rerun)
        write_sample(out, all_models, references, laytracer, rerun)
    else:
        pv = summary["smallest_pv_reflection"].astype(float)
        info = common.run_information(
            PACKAGES, rays={key: int(r["time"].size) for key, r in references.items()},
            smallest_pv_reflection=float(pv.min()) if pv.notna().any() else None)
        write_stored(out, summary, values, info)
        write_tables(out, all_models, references, summary, best, laytracer_rows, info)
        write_sample(out, all_models, references, laytracer, info)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
