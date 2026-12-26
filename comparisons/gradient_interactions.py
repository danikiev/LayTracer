"""Reflections, conversions and head waves in layers with velocity gradients: exact times,
LayTracer, Pyrocko cake and ObsPy TauPy.

Three models of the page on turning rays have interfaces above and below layers with
velocity gradients. For one source at depth and receivers at the surface, the script
computes these waves at each offset (``WAVES``):

- P waves reflected as P (PP) or converted to S (PS) at an interface below the source;
- the P wave of a deep source converted to S at an interface on its way up;
- head waves along an interface below the source, and waves along an interface without
  a faster layer below it.

Each wave has at most one ray at an offset. The script computes it:

- exactly, in mpmath at 40 significant digits (``common.ray_through_legs`` and
  ``common.head_wave_through_legs``);
- with ``trace_rays`` of LayTracer, with the wave as an itinerary, at the default and at
  a tight offset tolerance;
- with cake, on spheres of several radii R;
- with TauPy, from the Earth-flattening transform of the model, with the gradient layers
  split into sublayers of several thicknesses and with three samplings of the model.

The models and the settings of cake and TauPy are those of ``turning_rays.py``, whose
functions write the model files of both codes.

Run it from the repository root, in the environment of ``environment.yml``::

    python comparisons/gradient_interactions.py

It writes the figures and tables of the page ``gradient_interactions.rst`` into
``docs/source/comparisons/gradient_interactions/``. It also writes the sample of the
check (``check.npz``, see ``check_pages.py``), with the exact reference, and the stored
results of cake and TauPy (``stored.npz``).

After a change of LayTracer, a fast rerun recomputes only the LayTracer results, the
figures and the tables. It reuses the stored exact reference and the results of cake and
TauPy, so it does not need these codes::

    python comparisons/gradient_interactions.py --laytracer-only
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

import check_pages  # noqa: E402
import laytracer as lt  # noqa: E402
import turning_rays as tr  # noqa: E402
from turning_rays import (CAKE_RADII_M, EARTH_RADIUS_M, MATCH_P, MATCH_TIME,  # noqa: E402
                          PACKAGES, RAY_MARKER, SAMPLINGS, SOLVER_PACKAGES, TAUPY_TILT,
                          TAUPY_TOL, TIMING_REPEATS, TOLERANCES, format_error, format_power,
                          format_seconds)

PAGE = "gradient_interactions"
STORED_FILE = "stored.npz"  # results of cake and TauPy of the last full run
REQUESTED = ("travel_times", "ray_parameters")
TIME_FLOOR = 1e-16          # Figure 3 draws smaller errors at this value


def _wave(model, group, kind, depth, phase, label):
    name = {"reflect": "pp" if phase == "P" else "ps", "transmit": "ps", "head": "head"}[kind]
    return {"key": f"{model}_{name}_{depth:g}", "model": model, "group": group, "kind": kind,
            "depth": depth, "phase": phase, "label": label}


# The waves of the page; each has the outgoing phase of its one interaction
WAVES = [_wave("five_layers", "five_reflections", "reflect", depth, phase,
               f"{name} from {depth:g} m")
         for depth in (100.0, 200.0, 400.0, 500.0) for phase, name in (("P", "PP"), ("SV", "PS"))]
WAVES += [_wave("five_layers", "five_head", "head", 100.0, "P", "head wave along 100 m"),
          _wave("five_layers", "five_along", "head", 300.0, "P", "wave along 300 m"),
          _wave("five_layers", "five_along", "head", 500.0, "P", "wave along 500 m"),
          _wave("sediment", "sediment_reflections", "reflect", 2000.0, "P", "PP from 2000 m"),
          _wave("sediment", "sediment_reflections", "reflect", 2000.0, "SV", "PS from 2000 m"),
          _wave("sediment", "sediment_head", "head", 2000.0, "P", "head wave along 2000 m"),
          _wave("model_iii", "conversion", "transmit", 30e3, "SV", "P to S at 30 km")]
# Groups of waves in the tables and figures: model and title
GROUPS = {"five_reflections": ("five_layers", "Five layers: PP and PS reflections"),
          "five_head": ("five_layers", "Five layers: head wave along 100 m"),
          "five_along": ("five_layers", "Five layers: waves along 300 and 500 m"),
          "sediment_reflections": ("sediment", "Sediment layer: PP and PS reflections"),
          "sediment_head": ("sediment", "Sediment layer: head wave along 2000 m"),
          "conversion": ("model_iii", "Model III: P to S at 30 km")}


def models() -> dict:
    """The three models of the page on turning rays with interfaces between layers of
    different velocities (``turning_rays.models``), with their waves and the interface at
    which the model file of TauP has the keyword ``mantle``. The receivers of the five
    layers reach 4 km, so that the waves along 300 and 500 m, which start beyond 2 km,
    reach more of them."""
    base = tr.models()
    out = {key: dict(base[key]) for key in ("five_layers", "sediment", "model_iii")}
    out["five_layers"]["offsets"] = np.arange(25.0, 4001.0, 25.0)
    for key, moho in (("five_layers", 100.0), ("sediment", 2000.0), ("model_iii", None)):
        out[key]["moho"] = moho
        out[key]["waves"] = [wave for wave in WAVES if wave["model"] == key]
    return out


def receivers_of(model) -> np.ndarray:
    offsets = model["offsets"]
    return np.column_stack([offsets, np.zeros_like(offsets), np.zeros_like(offsets)])


def depth_text(depth) -> str:
    return f"{depth / 1000:g} km" if depth >= 10e3 else f"{depth:g} m"


# --------------------------------------------------------------------------
# Exact reference
# --------------------------------------------------------------------------

def wave_legs(model, wave):
    """The legs of a wave (``GradientModel.segments``) and, for a wave along an interface,
    its velocity: the larger of the velocities on both sides of the interface."""
    frame = model["frame"]
    p_model = common.GradientModel(frame["Depth"], frame["Vp"], frame["dVp_dz"])
    second = p_model if wave["phase"] == "P" else common.GradientModel(
        frame["Depth"], frame["Vs"], frame["dVs_dz"])
    z_source, depth = model["source_depth"], wave["depth"]
    if wave["kind"] == "reflect":
        return p_model.segments(z_source, depth) + second.segments(0.0, depth), None
    if wave["kind"] == "transmit":  # on the way up from the source
        return p_model.segments(depth, z_source) + second.segments(0.0, depth), None
    k = p_model.layer(depth)
    v_head = max(float(p_model.velocity(k - 1, depth)), float(p_model.velocity(k, depth)))
    return p_model.segments(z_source, depth) + p_model.segments(0.0, depth), v_head


def exact_values(model, wave):
    """Exact time and ray parameter of the wave at each offset (NaN where it has no ray)."""
    legs, v_head = wave_legs(model, wave)
    if v_head is None:
        rays = [common.ray_through_legs(legs, x) for x in model["offsets"]]
        return np.array([t for t, _ in rays]), np.array([p for _, p in rays])
    t = np.array([common.head_wave_through_legs(legs, v_head, x) for x in model["offsets"]])
    return t, np.where(np.isfinite(t), 1.0 / v_head, np.nan)


def exact_reference(all_models) -> dict:
    """The exact reference of every wave, in parallel."""
    tasks = [(model, wave) for model in all_models.values() for wave in model["waves"]]
    done = Parallel(n_jobs=-1, max_nbytes=None)(delayed(exact_values)(*task) for task in tasks)
    return {wave["key"]: {"time": t, "p": p} for (_, wave), (t, p) in zip(tasks, done)}


# --------------------------------------------------------------------------
# LayTracer
# --------------------------------------------------------------------------

def itinerary_spec(wave) -> dict:
    return {"source_phase": "P", "interactions": [[wave["depth"], wave["kind"], wave["phase"]]]}


def laytracer_call(model, wave, tol):
    spec = itinerary_spec(wave)
    itinerary = lt.RayItinerary(spec["source_phase"],
                                [lt.Interaction(*step) for step in spec["interactions"]])
    return lt.trace_rays(np.array([0.0, 0.0, model["source_depth"]]), receivers_of(model),
                         model["frame"], itinerary=itinerary, requested=REQUESTED, tol=tol,
                         verbose=False)


def wave_statistics(t, p, reference) -> dict:
    """Counts and largest errors of a code for one wave; the errors are computed by
    ``check_pages.statistic``, as in the check of the page."""
    exact = np.isfinite(reference["time"])
    found = exact & np.isfinite(t)
    out = {"exact": int(exact.sum()), "found": int(found.sum()),
           "missing": int(np.sum(exact & ~np.isfinite(t))),
           "spurious": int(np.sum(~exact & np.isfinite(t))),
           "largest_time": np.nan, "largest_p": np.nan}
    if found.any():
        out["largest_time"] = check_pages.statistic("largest_error", t, reference["time"], found)
        out["largest_p"] = check_pages.statistic("largest_relative_error", p, reference["p"],
                                                 found)
    return out


def laytracer_results(all_models, references):
    """LayTracer at each tolerance: the outputs and the run time per receiver of each wave,
    and the rows of Table 2."""
    first = next(iter(all_models.values()))
    laytracer_call({**first, "offsets": first["offsets"][:3]}, first["waves"][0],
                   TOLERANCES[0])  # warm-up
    results = {}
    for model in all_models.values():
        for wave in model["waves"]:
            for tol in TOLERANCES:
                runs = []
                for _ in range(TIMING_REPEATS):
                    start = time.perf_counter()
                    result = laytracer_call(model, wave, tol)
                    runs.append(time.perf_counter() - start)
                outputs = {name: np.asarray(getattr(result, name)) for name in REQUESTED}
                results[(wave["key"], tol)] = {
                    "outputs": outputs,
                    "seconds": float(np.median(runs)) / len(model["offsets"]),
                    **wave_statistics(outputs["travel_times"], outputs["ray_parameters"],
                                      references[wave["key"]])}
    rows = []
    for group, (key, title) in GROUPS.items():
        waves = [wave for wave in all_models[key]["waves"] if wave["group"] == group]
        for tol in TOLERANCES:
            parts = [results[(wave["key"], tol)] for wave in waves]
            rows.append({
                "Waves": title, "Offset tolerance tol (m)": format_power(tol),
                "Rays found": f"{sum(r['found'] for r in parts)} of "
                              f"{sum(r['exact'] for r in parts)}",
                "Rays without a result": f"{sum(r['missing'] for r in parts)}",
                "Results without a ray": f"{sum(r['spurious'] for r in parts)}",
                "Largest time error (s)": format_error(np.nanmax(
                    [r["largest_time"] for r in parts])),
                "Largest relative error of p": format_error(np.nanmax(
                    [r["largest_p"] for r in parts])),
                "Run time per receiver (ms)": format_seconds(
                    1e3 * float(np.mean([r["seconds"] for r in parts])))})
        print(f"LayTracer, {title}: {rows[-2:]}", flush=True)
    return results, rows


# --------------------------------------------------------------------------
# cake and TauPy
# --------------------------------------------------------------------------

def cake_phase(wave) -> str:
    """Phase name of cake, with the depth in km: a reflection ``Pv<depth>p`` or
    ``Pv<depth>s``, a conversion on the way up ``p<depth>s`` and a wave along an interface
    ``Pv_<depth>p``."""
    depth = f"{wave['depth'] / 1000:g}"
    if wave["kind"] == "reflect":
        return f"Pv{depth}{'p' if wave['phase'] == 'P' else 's'}"
    if wave["kind"] == "transmit":
        return f"p{depth}s"
    return f"Pv_{depth}p"


def taupy_phase(wave, model):
    """Phase name of TauP, with the depth of the interface after the Earth-flattening
    transform; None for a wave along an interface other than the one with the keyword
    ``mantle``: TauP gives a head wave only along it (``Pn``)."""
    depth = f"{tr.taup_depth_km(wave['depth']):.12f}".rstrip("0").rstrip(".")
    if wave["kind"] == "reflect":
        return f"Pv{depth}{'p' if wave['phase'] == 'P' else 's'}"
    if wave["kind"] == "transmit":
        return f"p{depth}s"
    return "Pn" if model["moho"] is not None and abs(wave["depth"] - model["moho"]) < 1e-6 \
        else None


def model_depths(model) -> tuple[float, float]:
    """The depth to which TauPy splits the gradient layers, 10 % below the deepest point of
    the waves, and the bottom of the model files, twice as deep."""
    deepest = max([model["source_depth"]] + [wave["depth"] for wave in model["waves"]])
    z_fine = 1.1 * deepest + 10.0
    return z_fine, max(2.0 * z_fine, float(model["frame"]["Depth"].iloc[-1]) + 1000.0)


def run_cake(model, radius, z_bottom, folder):
    """All arrivals of each wave at each offset, and the run time per receiver."""
    from pyrocko import cake

    frame = model["frame"]
    layers = tr.cake_pieces(frame, radius, z_bottom)
    # every interface of the model is one of the file, also where the velocity does not jump
    path = tr.write_nd(frame, layers,
                       Path(folder) / f"cake_{model['title']}_{radius:g}.nd".replace(" ", "_"),
                       lambda z, k, sign: (z / 1000, 1.0 / 1000),
                       interfaces=frame["Depth"].to_numpy(dtype=float)[1:])
    cake.earthradius = radius
    cake.d2m = cake.d2r * radius
    cake.m2d = 1.0 / cake.d2m
    degrees = np.degrees(model["offsets"] / radius)
    found, seconds, errors = {}, {}, {}
    try:
        cake_model = cake.load_model(str(path), format="nd")
    except Exception as error:  # noqa: BLE001  a failure is a result of the page
        return {"error": f"{type(error).__name__}: {error}"}
    for wave in model["waves"]:
        arrivals = [[] for _ in degrees]
        try:
            start = time.perf_counter()
            for ray in cake_model.arrivals(distances=degrees.tolist(),
                                           phases=[cake.PhaseDef(cake_phase(wave))],
                                           zstart=model["source_depth"], zstop=0.0):
                i = int(np.argmin(np.abs(degrees - float(ray.x))))
                if abs(np.radians(degrees[i] - float(ray.x))) * radius < 1e-3:
                    arrivals[i].append((float(ray.t), float(ray.p) / radius))  # p in s/rad
            seconds[wave["key"]] = (time.perf_counter() - start) / len(degrees)
            found[wave["key"]] = arrivals
        except Exception as error:  # noqa: BLE001
            errors[wave["key"]] = f"{type(error).__name__}: {error}"
    return {"found": found, "seconds": seconds, "errors": errors,
            "split": len(layers) > len(frame)}


def run_taupy(model, sublayer, sampling, z_fine, z_bottom, folder):
    """All arrivals of each wave at each offset (None: TauP has no phase for it), the run
    time per receiver and the build time and size of the model."""
    from obspy.taup import TauPyModel
    from obspy.taup.taup_create import TauPCreate

    frame = model["frame"]
    stem = f"taup_{model['title']}_{sublayer}_{sampling}".replace(" ", "_")
    path = tr.write_taup_nd(frame, tr.pieces(frame, sublayer, z_fine, z_bottom),
                            Path(folder) / f"{stem}.nd", moho=model["moho"])
    npz = Path(folder) / f"{stem}.npz"
    try:
        start = time.perf_counter()
        creator = TauPCreate(str(path), str(npz), **SAMPLINGS[sampling])
        creator.load_velocity_model()
        # In layers of almost constant spherical slowness and in thin layers, the power-law
        # formulas of TauP overflow or divide by zero, and TauP falls back to linear ones.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            creator.run()
        build = time.perf_counter() - start
        taup = TauPyModel(model=str(npz))
    except Exception as error:  # noqa: BLE001  a failure is a result of the page
        return {"error": f"{type(error).__name__}: {error}"}
    found, seconds, errors = {}, {}, {}
    for wave in model["waves"]:
        name = taupy_phase(wave, model)
        if name is None:
            found[wave["key"]] = None
            continue
        arrivals = []
        try:
            start = time.perf_counter()
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                for x in model["offsets"]:
                    wanted = math.degrees(float(x) / EARTH_RADIUS_M)
                    hits = taup.get_travel_times(
                        source_depth_in_km=tr.taup_depth_km(model["source_depth"]),
                        distance_in_degree=wanted, phase_list=[name], receiver_depth_in_km=0.0,
                        ray_param_tol=TAUPY_TOL)
                    # TauP also gives rays the long way round the sphere: keep the requested
                    # distance
                    arrivals.append([(float(a.time), float(a.ray_param) / EARTH_RADIUS_M)
                                     for a in hits if abs(float(a.purist_distance) - wanted) < 1e-9])
            seconds[wave["key"]] = (time.perf_counter() - start) / len(model["offsets"])
            found[wave["key"]] = arrivals
        except Exception as error:  # noqa: BLE001
            errors[wave["key"]] = f"{type(error).__name__}: {error}"
    points = sum(1 for line in path.read_text().splitlines() if line[:1].isdigit())
    return {"found": found, "seconds": seconds, "errors": errors, "build": build,
            "points": points}


def pair_arrivals(reference, found):
    """The arrival of a code that pairs with the exact ray at each offset, and the numbers of
    the other arrivals: repeated ones, equal to an arrival before them or to the pair, and
    others. An arrival pairs with the exact ray when it differs by at most MATCH_TIME and a
    relative MATCH_P of the ray parameter; of several, the one with the smallest sum of the
    differences, each divided by its limit."""
    t = np.full(reference["time"].size, np.nan)
    p = np.full(reference["time"].size, np.nan)
    extras = {"repeated": 0, "other": 0}
    for i, arrivals in enumerate(found):
        best = None
        te, pe = reference["time"][i], reference["p"][i]
        if np.isfinite(te):
            close = [(abs(ta - te) / MATCH_TIME + abs(pa - pe) / (MATCH_P * pe), b)
                     for b, (ta, pa) in enumerate(arrivals)
                     if abs(ta - te) <= MATCH_TIME and abs(pa - pe) <= MATCH_P * pe]
            if close:
                best = min(close)[1]
                t[i], p[i] = arrivals[best]
        kept = [] if best is None else [arrivals[best]]
        for b, (ta, pa) in enumerate(arrivals):
            if b == best:
                continue
            if any(abs(ta - tc) <= 1e-9 * ta and abs(pa - pc) <= 1e-9 * pa for tc, pc in kept):
                extras["repeated"] += 1
            else:
                extras["other"] += 1
                kept.append((ta, pa))
    return t, p, extras


def run_solvers(all_models, references):
    """cake and TauPy at all settings, in parallel: the summary of each wave at each setting
    and the times and ray parameters of each code for the exact rays."""
    tasks, keys, priority = [], [], []
    with tempfile.TemporaryDirectory() as folder:
        for key, model in all_models.items():
            z_fine, z_bottom = model_depths(model)
            for setting, code, label, parameters in tr.settings_of(model):
                if code == "cake":
                    tasks.append((run_cake, (model, parameters["radius"], z_bottom, folder)))
                    priority.append((3, 0))
                else:
                    tasks.append((run_taupy, (model, parameters["sublayer"],
                                              parameters["sampling"], z_fine, z_bottom, folder)))
                    size = len(tr.pieces(model["frame"], parameters["sublayer"], z_fine,
                                         z_bottom))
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
        for wave in all_models[key]["waves"]:
            row = {"model": key, "group": wave["group"], "wave": wave["key"],
                   "setting": setting, "code": code, "label": label,
                   "radius": parameters.get("radius"), "sublayer": parameters.get("sublayer"),
                   "sampling": parameters.get("sampling"),
                   "error": result.get("error") or result["errors"].get(wave["key"]),
                   "no_phase": False, "seconds": None, "build": result.get("build"),
                   "points": result.get("points"), "split": result.get("split")}
            if row["error"] is None and result["found"][wave["key"]] is None:
                row["no_phase"] = True
            elif row["error"] is None:
                reference = references[wave["key"]]
                t, p, extras = pair_arrivals(reference, result["found"][wave["key"]])
                values[(wave["key"], setting)] = (t, p)
                row.update(wave_statistics(t, p, reference))
                row.update({f"extra_{kind}": count for kind, count in extras.items()})
                row["seconds"] = result["seconds"][wave["key"]]
            summary.append(row)
            print(f"{wave['key']}, {code} {label}: "
                  + (row["error"] if row["error"] else "no phase" if row["no_phase"] else
                     f"found {row['found']} of {row['exact']}, other arrivals {extras}, "
                     f"largest {row['largest_time']:.2e} s"), flush=True)
    return pd.DataFrame(summary), values


# --------------------------------------------------------------------------
# Summaries of the groups of waves
# --------------------------------------------------------------------------

def group_summary(summary):
    """One row for each group of waves and setting of cake and TauPy, over the waves for
    which the code has a phase name."""
    rows = []
    for (group, setting), part in summary.groupby(["group", "setting"], sort=False):
        part = part[~part["no_phase"].astype(bool)]
        if part.empty:
            continue
        first = part.iloc[0]
        failed = part["error"].map(lambda e: isinstance(e, str))
        names = ("model", "code", "label", "radius", "sublayer", "sampling", "build",
                 "points", "split")
        row = {name: first[name] for name in names}
        row.update({"group": group, "setting": setting,
                    "error": part.loc[failed, "error"].iloc[0] if failed.any() else None})
        if not failed.any():
            row.update({"exact": int(part["exact"].sum()), "found": int(part["found"].sum()),
                        "missing": int(part["missing"].sum()),
                        "largest_time": float(part["largest_time"].max()),
                        "largest_p": float(part["largest_p"].max()),
                        "extra_repeated": int(part["extra_repeated"].sum()),
                        "extra_other": int(part["extra_other"].sum()),
                        "seconds": float(part["seconds"].mean())})
        rows.append(row)
    order = list(GROUPS)
    rows.sort(key=lambda row: order.index(row["group"]))  # stable: the settings keep their order
    return pd.DataFrame(rows)


def best_settings(groups):
    """For each group of waves and code, the setting with the smallest largest time error
    among the settings that find all exact rays (or, if none does, the fewest missing)."""
    best = {}
    for (group, code), part in groups[groups["error"].isna()].groupby(["group", "code"]):
        row = part.sort_values(["missing", "largest_time"]).iloc[0]
        best[(group, code)] = row["setting"]
    return best


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def wave_style(wave):
    """Colour and line style of a wave in Figure 1: the colour by the depth of the
    interface (five layers) or by the kind of wave, solid for P and dashed for S."""
    if wave["model"] == "five_layers":
        colour = {100.0: "C0", 200.0: "C1", 300.0: "C4", 400.0: "C2", 500.0: "C3"}[wave["depth"]]
    else:
        colour = "C1" if wave["kind"] == "head" else "C0"
    return colour, "--" if wave["phase"] == "SV" else "-"


def profile_panel(ax, model, depth_max, letter):
    """Velocities of P and S against depth, with the interfaces of the waves and the source."""
    frame = model["frame"]
    p_model = common.GradientModel(frame["Depth"], frame["Vp"], frame["dVp_dz"])
    s_model = common.GradientModel(frame["Depth"], frame["Vs"], frame["dVs_dz"])
    tops = frame["Depth"].to_numpy(dtype=float)
    edges = np.concatenate([tops[tops < depth_max], [depth_max]])
    for velocities, style, name in ((p_model, "-", "P"), (s_model, "--", "S")):
        z, v = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            k = velocities.layer(a)
            z += [a, b]
            v += [float(velocities.velocity(k, a)), float(velocities.velocity(k, b))]
        ax.plot(np.array(v) / 1000, np.array(z) / 1000, color="k", linestyle=style,
                linewidth=1.2, label=name)
    for depth in sorted({wave["depth"] for wave in model["waves"]}):
        ax.axhline(depth / 1000, color="0.5", linestyle=":", linewidth=0.9)
    z_source = model["source_depth"]
    ax.plot(float(p_model.velocity_at(z_source)) / 1000, z_source / 1000, marker="*",
            markersize=9, color="k", linestyle="none")
    ax.set_ylim(depth_max / 1000, 0.0)
    ax.set_xlabel("Velocity (km/s)")
    ax.set_ylabel("Depth (km)")
    ax.set_title(f"({letter}) {model['title']}", loc="left")
    ax.legend(fontsize=7, loc="lower left", frameon=True, framealpha=0.85)
    ax.grid(alpha=0.3)


def figure_waves(all_models, references, laytracer, path: Path) -> None:
    """Figure 1: the velocities and the reduced times of the waves of each model."""
    fig = plt.figure(figsize=(10.0, 10.5), layout="constrained")
    grid = fig.add_gridspec(3, 3, width_ratios=(0.55, 1.0, 1.0))
    rows = (("five_layers", 0.6e3,
             ((("five_reflections",), "reflections"),
              (("five_head", "five_along"), "waves along interfaces"))),
            ("sediment", 2.5e3,
             ((("sediment_reflections", "sediment_head"), "reflections and head wave"),)),
            ("model_iii", 110e3, ((("conversion",), "conversion"),)))
    letters = iter("abcdefg")
    for r, (key, depth_max, panels) in enumerate(rows):
        model = all_models[key]
        profile_panel(fig.add_subplot(grid[r, 0]), model, depth_max, next(letters))
        v_red = model["reduction"]
        for c, (groups, name) in enumerate(panels):
            ax = fig.add_subplot(grid[r, 1 + c] if len(panels) == 2 else grid[r, 1:])
            handles = []
            for wave in model["waves"]:
                if wave["group"] not in groups:
                    continue
                colour, style = wave_style(wave)
                x = model["offsets"]
                reference = references[wave["key"]]
                ax.plot(x / 1000, reference["time"] - x / v_red, color=colour, linestyle=style,
                        linewidth=1.6, zorder=3)  # on the open circles
                t = laytracer[(wave["key"], TOLERANCES[0])]["outputs"]["travel_times"]
                ax.plot(x / 1000, t - x / v_red, linestyle="none", **RAY_MARKER)
                handles.append(Line2D([], [], color=colour, linestyle=style, linewidth=1.6,
                                      label=wave["label"]))
            handles.append(Line2D([], [], linestyle="none", label="LayTracer", **RAY_MARKER))
            if len(handles) > 6:  # room above the curves for the legend
                low, high = ax.get_ylim()
                ax.set_ylim(low, high + 0.4 * (high - low))
            ax.legend(handles=handles, fontsize=7, loc="upper right" if len(handles) > 6
                      else "best", frameon=True, framealpha=0.85,
                      ncol=2 if len(handles) > 6 else 1)
            ax.set_xlim(0.0, model["offsets"][-1] / 1000)
            ax.set_xlabel("Offset X (km)")
            ax.set_ylabel(f"T - X / {v_red / 1000:g} km/s (s)")
            ax.set_title(f"({next(letters)}) {model['title']}: {name}", loc="left")
            ax.grid(alpha=0.3)
    fig.savefig(path)
    plt.close(fig)


GROUP_MARKERS = {"five_reflections": "o", "five_head": "s", "five_along": "D",
                 "sediment_reflections": "^", "sediment_head": "v", "conversion": "P"}


def figure_settings(groups, laytracer_largest, path: Path) -> None:
    """Figure 2: the largest time error of each setting of cake and TauPy that finds all
    exact rays of a group of waves. ``laytracer_largest``: the largest time error of
    LayTracer with the default tolerance."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.9), layout="constrained")
    complete = groups[groups["error"].isna() & (groups["missing"] == 0)]
    for n, (group, (_, title)) in enumerate(GROUPS.items()):
        colour, marker = f"C{n}", GROUP_MARKERS[group]
        part = complete[(complete["group"] == group) & (complete["code"] == "cake")]
        left.loglog(part["radius"], part["largest_time"], color=colour, marker=marker,
                    markersize=5, linewidth=1.2, label=title)
        part = complete[(complete["group"] == group) & (complete["code"] == "taupy")]
        default = part[part["sampling"] == "default"]
        right.loglog(default["points"], default["largest_time"], color=colour, marker=marker,
                     markersize=5, linewidth=1.2)
        for sampling, face in (("fine", "white"), ("finer", colour)):
            rows = part[part["sampling"] == sampling]
            right.loglog(rows["points"], rows["largest_time"], color=colour, marker=marker,
                         markersize=8 if sampling == "finer" else 7, linestyle="none",
                         markerfacecolor=face, markeredgewidth=1.4)
    left.xaxis.set_major_locator(FixedLocator(CAKE_RADII_M))
    left.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: format_power(v)))
    left.xaxis.set_minor_formatter(NullFormatter())
    left.tick_params(axis="x", labelrotation=45)
    left.set_xlabel("Radius R of the sphere (m)")
    left.set_title("(a) cake", loc="left")
    right.set_xlabel("Points in the model file of TauP")
    right.set_title(f"(b) TauPy, ray_param_tol = {format_power(TAUPY_TOL)} s/rad", loc="left")
    for ax in (left, right):
        ax.set_ylabel("Largest |time error| (s)")
        ax.axhline(laytracer_largest, color="0.4", linestyle=":", linewidth=1.2)
        ax.grid(alpha=0.3, which="major")
    handles, _ = left.get_legend_handles_labels()
    handles += [Line2D([], [], color="0.4", linestyle=":", linewidth=1.2,
                       label="LayTracer, tol = 1e-4 m, largest error"),
                Line2D([], [], color="0.4", marker="o", linestyle="none", markerfacecolor="white",
                       markeredgewidth=1.4, markersize=7,
                       label="TauPy, fine sampling, thinnest sublayers"),
                Line2D([], [], color="0.4", marker="o", linestyle="none", markersize=8,
                       label="TauPy, finer sampling, thinnest sublayers")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# Codes of Figure 3: label, colour, line width and marker. The thin line of the tight
# tolerance is drawn on the thick one of the default, which shows where the two coincide.
FIGURE_CODES = {
    "laytracer_1e-4": ("LayTracer, tol = 1e-4 m (default)", "k", 2.2, None),
    "laytracer_1e-9": ("LayTracer, tol = 1e-9 m", "0.7", 0.9, None),
    "cake": ("cake, best R of the group (Table 3)", "C0", 1.1, "o"),
    "taupy": ("TauPy, best setting of the group (Table 3)", "C1", 1.1, "s"),
}


def figure_errors(all_models, references, laytracer, values, best, path: Path) -> None:
    """Figure 3: the largest time error over the waves of each group at each offset."""
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 6.4), sharey=True, layout="constrained")
    for n, (group, (key, title)) in enumerate(GROUPS.items()):
        ax = axes.flat[n]
        model = all_models[key]
        waves = [wave for wave in model["waves"] if wave["group"] == group]
        for code, (label, colour, width, marker) in FIGURE_CODES.items():
            errors = []
            for wave in waves:
                reference = references[wave["key"]]
                if code.startswith("laytracer"):
                    tol = TOLERANCES[0] if code.endswith("1e-4") else TOLERANCES[1]
                    t = laytracer[(wave["key"], tol)]["outputs"]["travel_times"]
                elif (group, code) in best and (wave["key"], best[(group, code)]) in values:
                    t = values[(wave["key"], best[(group, code)])][0]
                else:
                    continue
                errors.append(np.abs(t - reference["time"]))
            if not errors:
                continue
            with np.errstate(invalid="ignore"):
                stacked = np.vstack(errors)
                largest = np.where(np.isfinite(stacked).any(axis=0),
                                   np.nanmax(np.where(np.isfinite(stacked), stacked, -1.0),
                                             axis=0), np.nan)
            ax.plot(model["offsets"] / 1000, np.where(np.isfinite(largest),
                                                      np.maximum(largest, TIME_FLOOR), np.nan),
                    color=colour, marker=marker, markersize=2.5, linewidth=width, label=label)
        ax.set_yscale("log")
        ax.set_xlim(0.0, model["offsets"][-1] / 1000)
        ax.grid(alpha=0.3, which="major")
        ax.set_title(f"({'abcdef'[n]}) {title}", loc="left", fontsize=9)
        if n >= 3:
            ax.set_xlabel("Offset X (km)")
        if n % 3 == 0:
            ax.set_ylabel("Largest |time error| (s)")
    handles = [Line2D([], [], color=colour, marker=marker, markersize=2.5, linewidth=width,
                      label=label) for label, colour, width, marker in FIGURE_CODES.values()]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def write_model_table(out, all_models, references):
    """Table 1."""
    rows = []
    for group, (key, title) in GROUPS.items():
        model = all_models[key]
        waves = [wave for wave in model["waves"] if wave["group"] == group]
        scale, unit = (1000.0, "km") if model["source_depth"] >= 10e3 else (1.0, "m")
        offsets = model["offsets"]
        depths = sorted({wave["depth"] for wave in waves})
        rows.append({
            "Waves": title, "Example": model["example"],
            "Interfaces": f"{', '.join(f'{d / scale:g}' for d in depths)} {unit}",
            "Source depth": f"{model['source_depth'] / scale:g} {unit}",
            "Offsets": f"{offsets[0] / scale:g} to {offsets[-1] / scale:g} {unit}, every "
                       f"{(offsets[1] - offsets[0]) / scale:g} {unit}",
            "Exact rays": f"{sum(int(np.isfinite(references[w['key']]['time']).sum()) for w in waves)}"})
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)


def extra_text(row) -> str:
    parts = [f"{int(row[f'extra_{kind}'])} {kind}" for kind in ("repeated", "other")
             if row[f"extra_{kind}"] > 0]
    return ", ".join(parts)


def code_rows(groups, settings):
    """Rows of Table 3 (the given settings) or Table 4 (all settings)."""
    rows = []
    for _, row in groups.iterrows():
        if settings is not None and settings.get((row["group"], row["code"])) != row["setting"]:
            continue
        failed = isinstance(row["error"], str)
        rows.append({
            "Waves": GROUPS[row["group"]][1],
            "Code": "cake" if row["code"] == "cake" else "TauPy",
            "Setting": row["label"],
            "Rays found": "" if failed else f"{int(row['found'])} of {int(row['exact'])}",
            "Other arrivals": f"fails: {row['error']}" if failed else extra_text(row),
            "Largest time error (s)": "" if failed else format_error(row["largest_time"]),
            "Largest relative error of p": "" if failed else format_error(row["largest_p"]),
            "Run time per receiver (ms)": "" if failed else format_seconds(1e3 * row["seconds"]),
            "TauP model build (s)": (format_seconds(row["build"]) if row["code"] == "taupy"
                                     and isinstance(row["build"], float)
                                     and np.isfinite(row["build"]) else ""),
        })
    return pd.DataFrame(rows)


def write_tables(out, all_models, references, groups, best, laytracer_rows, summary, info,
                 rerun=None):
    """Tables 1 to 5 and run.json. ``info`` describes the full run. A LayTracer-only rerun,
    described by ``rerun``, adds a row to Table 5."""
    write_model_table(out, all_models, references)
    pd.DataFrame(laytracer_rows).to_csv(out / "laytracer.csv", index=False)
    code_rows(groups, best).to_csv(out / "codes.csv", index=False)
    code_rows(groups, None).to_csv(out / "settings.csv", index=False)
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
    split = sorted({(titles[row["model"]], row["radius"]) for _, row in summary.iterrows()
                    if row["split"] in (True,)}, key=lambda item: (item[0], item[1]))
    mohos = [f"{depth_text(model['moho'])} ({model['title']})" for model in all_models.values()
             if model["moho"] is not None]
    rows += [("Threads", "1"), ("Seed", "none: the comparison has no random numbers"),
             ("Pairs", f"an arrival and an exact ray at the same offset differ by at most "
                       f"{MATCH_TIME * 1000:g} ms and a relative {format_power(MATCH_P)} of "
                       "the ray parameter"),
             ("cake", "phases Pv<depth>p and Pv<depth>s (reflections), p<depth>s (conversion) "
                      "and Pv_<depth>p (waves along an interface), with the depth in km; radii "
                      f"{format_power(CAKE_RADII_M[0])} to {format_power(CAKE_RADII_M[-1])} m; "
                      "every interface of the model is one of the model file"
                      + ("; a layer whose thickness is 1e-9 of the radius of its top is split "
                         "in two, because cake divides by zero for it ("
                         + ", ".join(f"{name} at R = {format_power(radius)} m"
                                     for name, radius in split) + ")" if split else "")),
             ("TauPy", "phases Pv<depth>p, Pv<depth>s and p<depth>s, with the depth after the "
                       "Earth-flattening transform, and Pn; the keyword mantle at "
                       f"{' and '.join(mohos)}; Earth-flattening transform with R = "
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
    """check.npz: the LayTracer calls of Table 2, their outputs and the exact reference."""
    arrays, calls, statistics, frames = {}, [], [], {}
    for key, model in all_models.items():
        arrays[f"receivers_{key}"] = receivers_of(model)
        frames[key] = {column: model["frame"][column].tolist() for column in model["frame"]}
        for wave in model["waves"]:
            reference = references[wave["key"]]
            exact = np.isfinite(reference["time"])
            arrays[f"reference_time_{wave['key']}"] = reference["time"]
            arrays[f"reference_p_{wave['key']}"] = reference["p"]
            rounding = {"travel_times": 1e-12 * float(np.nanmax(reference["time"])),
                        "ray_parameters": 1e-12 * float(np.nanmax(reference["p"]))}
            for tol in TOLERANCES:
                name = f"{wave['key']}_tol_{format_power(tol)}"
                outputs = laytracer[(wave["key"], tol)]["outputs"]
                converged = tol == min(TOLERANCES)
                rules = {output: ({"rtol": 1e-12, "atol": rounding[output]} if converged
                                  else {"values": False}) for output in REQUESTED}
                calls.append({"name": name, "function": "trace_rays", "model": key,
                              "source": [0.0, 0.0, model["source_depth"]],
                              "receivers": f"receivers_{key}",
                              "kwargs": {"itinerary": itinerary_spec(wave),
                                         "requested": sorted(REQUESTED), "tol": tol,
                                         "verbose": False},
                              "outputs": rules})
                found = exact & np.isfinite(outputs["travel_times"])
                arrays[f"mask_{name}"] = found
                for output in REQUESTED:
                    arrays[f"{name}__{output}"] = outputs[output]
                if not found.any():
                    continue
                for label, output, kind, ref in (
                        ("largest time error", "travel_times", "largest_error",
                         f"reference_time_{wave['key']}"),
                        ("largest relative error of p", "ray_parameters",
                         "largest_relative_error", f"reference_p_{wave['key']}")):
                    value = check_pages.statistic(kind, outputs[output], arrays[ref], found)
                    statistics.append({
                        "label": f"Table 2, {GROUPS[wave['group']][1]}, {wave['label']}, "
                                 f"tol = {format_power(tol)} m, {label}",
                        "kind": kind, "call": name, "output": output, "reference": ref,
                        "mask": f"mask_{name}", "format": "{:.1e}", "value": value,
                        "printed": f"{value:.1e}",
                        "floor": rounding["travel_times"] if kind == "largest_error" else 1e-12})
    check_pages.save_sample(
        out / check_pages.SAMPLE_FILE, calls=calls, statistics=statistics, arrays=arrays,
        models=frames, info={key: info[key] for key in ("date", "laytracer_commit",
                                                        "laytracer_modified", "command")})


def write_stored(out, summary, values, info):
    """stored.npz: the results of cake and TauPy of a full run, for a LayTracer-only rerun."""
    about = {"date": info["date"], "laytracer_commit": info["laytracer_commit"],
             "versions": {name: info["versions"].get(name) for name in SOLVER_PACKAGES}}
    keys = [list(key) for key in values]
    arrays = {f"{part}_{i}": array for i, key in enumerate(values)
              for part, array in zip(("t", "p"), values[key])}
    np.savez_compressed(out / STORED_FILE, info=np.array(json.dumps(about)),
                        summary=np.array(common.records_json(summary)),
                        keys=np.array(json.dumps(keys)), **arrays)


def load_stored(out, all_models):
    """The exact reference, the results of cake and TauPy and the run information of the
    last full run."""
    references = {}
    with np.load(out / check_pages.SAMPLE_FILE, allow_pickle=False) as data:
        for key, model in all_models.items():
            if not np.array_equal(data[f"receivers_{key}"], receivers_of(model)):
                raise SystemExit("The receivers of the page changed: run the full script.")
            for wave in model["waves"]:
                references[wave["key"]] = {"time": data[f"reference_time_{wave['key']}"],
                                           "p": data[f"reference_p_{wave['key']}"]}
    with np.load(out / STORED_FILE, allow_pickle=False) as data:
        summary = pd.DataFrame(json.loads(str(data["summary"])))
        keys = json.loads(str(data["keys"]))
        values = {tuple(key): (data[f"t_{i}"], data[f"p_{i}"]) for i, key in enumerate(keys)}
    full_run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    return references, summary, values, full_run


def main():
    parser = argparse.ArgumentParser(description="Compute the results of the page on "
                                                 "reflections, conversions and head waves in "
                                                 "layers with velocity gradients.")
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
        references = exact_reference(all_models)
        print(f"Exact reference of "
              f"{sum(int(np.isfinite(r['time']).sum()) for r in references.values())} rays in "
              f"{time.perf_counter() - start:.1f} s", flush=True)

    laytracer, laytracer_rows = laytracer_results(all_models, references)
    if not args.laytracer_only:
        summary, values = run_solvers(all_models, references)
    groups = group_summary(summary)
    best = best_settings(groups)
    laytracer_largest = float(np.nanmax([result["largest_time"]
                                         for (_, tol), result in laytracer.items()
                                         if tol == TOLERANCES[0]]))
    figure_waves(all_models, references, laytracer, out / "waves.png")
    figure_settings(groups, laytracer_largest, out / "settings.png")
    figure_errors(all_models, references, laytracer, values, best, out / "errors.png")

    if args.laytracer_only:
        rerun = common.run_information([p for p in PACKAGES if p not in SOLVER_PACKAGES])
        write_tables(out, all_models, references, groups, best, laytracer_rows, summary,
                     full_run, rerun)
        write_sample(out, all_models, references, laytracer, rerun)
    else:
        info = common.run_information(
            PACKAGES, rays={group: int(sum(np.isfinite(references[wave["key"]]["time"]).sum()
                                           for wave in WAVES if wave["group"] == group))
                            for group in GROUPS})
        write_stored(out, summary, values, info)
        write_tables(out, all_models, references, groups, best, laytracer_rows, summary, info)
        write_sample(out, all_models, references, laytracer, info)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
