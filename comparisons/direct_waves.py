"""Direct waves in layered models: exact times, LayTracer, Pyrocko cake and ObsPy TauPy.

The page compares LayTracer with two codes for a spherical Earth, set up so
that they compute a flat layered model:

- Pyrocko cake receives the flat layers as shells of a sphere with a large
  radius R;
- ObsPy TauPy receives the exact Earth-flattening transform of the model.

The script uses four models, P and S waves, eight endpoint depths in each model
(interfaces included) and 15 offsets from 0 to 50 km. It computes:

- the exact travel time and ray parameter, in mpmath at 40 significant digits;
- LayTracer at the default and at a tight offset tolerance, in both directions
  between each pair of depths and between points at the same depth;
- cake and TauPy, from the deeper endpoint up: for a downgoing direct wave and
  for two points at the same depth they need other phase names, so the page
  uses reciprocity;
- cake at several radii R, with the exact time on each sphere, which splits
  the error of cake into the difference between the sphere and the flat model
  and the error of cake on the sphere;
- TauPy at several tilts of the velocities in its model file, two samplings of
  the model and two tolerances of the ray parameter;
- the run time per ray of each code in one process.

Run it from the repository root, in the environment of ``environment.yml``::

    python comparisons/direct_waves.py

It writes the figures and tables of the page ``direct_waves.rst`` into
``docs/source/comparisons/direct_waves/``. It also writes the sample of the
check (``check.npz``, see ``check_pages.py``), with the exact reference, and
the stored results of cake and TauPy (``stored.npz``).

After a change of LayTracer, a fast rerun recomputes only the LayTracer
results, the figures and the tables. It reuses the stored exact reference and
the results of cake and TauPy, so it does not need these codes::

    python comparisons/direct_waves.py --laytracer-only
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
from cmcrameri import cm  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter  # noqa: E402

import check_pages  # noqa: E402
import laytracer as lt  # noqa: E402

PAGE = "direct_waves"
STORED_FILE = "stored.npz"  # results of cake and TauPy of the last full run
SEED = 20261224             # seed of the model with thin layers
OFFSETS = np.array([0.0, 1.0, 10.0, 100.0, 300.0, 1000.0, 2000.0, 3500.0, 5000.0, 7500.0,
                    10000.0, 15000.0, 20000.0, 30000.0, 50000.0])
N_DEPTHS = 8                # endpoint depths in each model
# Wave: velocity column, phase of LayTracer, phase of cake and TauPy from the deeper endpoint
WAVES = {"P": ("Vp", "P", "p"), "S": ("Vs", "SV", "s")}
TOLERANCES = (1e-4, 1e-9)   # offset tolerances of LayTracer (m): the default and a tight one
TIMING_REPEATS = 50
EARTH_RADIUS_M = 6_371_000.0
FLAT_BOTTOM_M = 40_000.0    # bottom of the deepest layer in the model files of cake and TauPy
CAKE_RADII_M = (5e9, 1e10, 2e10, 3e10, 5e10, 8e10)
CAKE_RADIUS_M = 3e10        # radius of the main results: the smallest largest error
SPHERE_STRIDE = 6           # every 6th ray gets an exact time on each sphere
TAUPY_TILT = 1e-8           # tilt of the main results: the smallest largest error
TAUPY_TILTS = (1e-10, 1e-9, 3e-9, 1e-8, 3e-8, 1e-7, 3e-7, 1e-6)
SWEEP_STRIDE = 6            # the tilt sweep uses every 6th ray
SWEEP_TOL = 1e-6            # ray-parameter tolerance of the tilt sweep (s/rad)
TIMING_RAYS = 150           # rays of each model and wave that time TauPy
# The defaults of TauPCreate: 115-km depth and 2.5-degree range intervals, an
# interpolation error of 0.05 s, ray-parameter steps from 0.1 to 11 s/rad. The finer
# sampling halves the steps and divides the interpolation error by five. A sampling that
# is 10 to 50 times finer takes more than 20 minutes to build for the thin layers.
FINE = {"max_depth_interval": 57.5, "max_range_interval": 1.25, "max_interp_error": 0.01,
        "max_delta_p": 5.5}
# Setting: model sampling and ray_param_tol (s/rad); 0.1 s/rad is the default tolerance.
TAUPY_SETTINGS = {"taupy_default": ("default", 0.1), "taupy_tol": ("default", 1e-6),
                  "taupy_fine": ("fine", 1e-6)}
# Code: label, colour, line style and marker of Figure 3
CODES = {
    "laytracer_1e-4": ("LayTracer, tol = 1e-4 m (default)", "k", "-", None),
    "laytracer_1e-9": ("LayTracer, tol = 1e-9 m", "0.6", "-", None),
    "cake": ("cake, R = 3e10 m", "C0", "-", "o"),
    "taupy_default": ("TauPy, ray_param_tol = 0.1 s/rad (default)", "C1", ":", "s"),
    "taupy_tol": ("TauPy, ray_param_tol = 1e-6 s/rad", "C1", "-", "s"),
    "taupy_fine": ("TauPy, finer sampling, ray_param_tol = 1e-6 s/rad", "C3", "--", "^"),
}
SOLVER_CODES = ("cake", "taupy_default", "taupy_tol", "taupy_fine")
MODEL_KEYS = {"Four layers": "four_layers", "Low-velocity layer": "low_velocity",
              "Thin fast layer": "thin_fast", "Thin layers": "thin_layers"}
PACKAGES = ("numpy", "scipy", "pandas", "mpmath", "pyrocko", "obspy", "joblib", "matplotlib",
            "cmcrameri")
PAIR_CODES = ("laytracer_1e-4", "cake", "taupy_tol")  # the rows of Figure 4
SOLVER_PACKAGES = ("pyrocko", "obspy")
TIME_FLOOR = 1e-16          # Figure 3 draws smaller errors at these values
P_FLOOR = 1e-17


def format_power(value: float) -> str:
    """A digit times a power of ten, such as 3e-08 or 5e+10, as 3e-8 or 5e10."""
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def laytracer_code(tol: float) -> str:
    return f"laytracer_{format_power(tol)}"


# --------------------------------------------------------------------------
# Models and rays
# --------------------------------------------------------------------------

def thin_layers():
    """25 layers from the seed: thicknesses of 20 to 200 m and P velocities of 2000 to
    6000 m/s, rounded to 0.1 m and 1 m/s."""
    rng = np.random.default_rng(SEED)
    tops = np.round(np.concatenate([[0.0], np.cumsum(rng.uniform(20.0, 200.0, 24))]), 1)
    return tops, np.round(rng.uniform(2000.0, 6000.0, tops.size))


def models() -> dict:
    """Name: (model, depths of the endpoints). The endpoint depths include interfaces."""
    tops, vp = thin_layers()
    middles = (tops[:-1] + tops[1:]) / 2
    table = {
        "Four layers": ([0, 1000, 2000, 3500], [3000, 4500, 5500, 6500],
                        [1500, 2250, 2750, 3250], [2200, 2500, 2700, 2900],
                        [0, 250, 1000, 1500, 2000, 2750, 3500, 4500]),
        "Low-velocity layer": ([0, 600, 1500, 2300], [2800, 4800, 3600, 5800],
                               [1500, 2700, 2000, 3300], [2100, 2500, 2300, 2650],
                               [0, 300, 600, 1000, 1500, 1900, 2300, 3000]),
        # cake cannot load a layer that is exactly 1e-9 R thick, such as 30 m at R = 3e10 m:
        # its interpolation of the velocity in the layer then divides by zero.
        "Thin fast layer": ([0, 1200, 1225, 2500], [3200, 7000, 4000, 4500],
                            [1600, 4000, 2300, 2600], [2200, 2800, 2400, 2600],
                            [0, 600, 1200, 1212.5, 1225, 1800, 2500, 3200]),
        # Gardner's relation for the density, which does not change the times
        "Thin layers": (tops, vp, np.round(vp / 1.8), np.round(310.0 * vp ** 0.25, -1),
                        [0, tops[4], middles[8], tops[12], middles[16], tops[20], tops[24],
                         tops[24] + 300]),
    }
    return {name: (pd.DataFrame({"Depth": np.asarray(d, dtype=float),
                                 "Vp": np.asarray(p, dtype=float),
                                 "Vs": np.asarray(s, dtype=float),
                                 "Rho": np.asarray(r, dtype=float)}),
                   np.asarray(z, dtype=float))
            for name, (d, p, s, r, z) in table.items()}


def cases():
    """(case key, model name, wave) of the eight cases."""
    return [(f"{MODEL_KEYS[name]}_{wave}", name, wave) for name in MODEL_KEYS for wave in WAVES]


def ray_indices():
    """Depth index of the source and of the receiver and offset index of each ray, in the
    order of trace_rays: ray (i, j, k) has the number (i * N_DEPTHS + j) * len(OFFSETS) + k."""
    grids = np.meshgrid(np.arange(N_DEPTHS), np.arange(N_DEPTHS), np.arange(len(OFFSETS)),
                        indexing="ij")
    return tuple(grid.ravel() for grid in grids)


I_SOURCE, I_RECEIVER, I_OFFSET = ray_indices()
# The depths of each model increase, so a source with a larger index is deeper.
MASKS = {"mask_up": I_SOURCE > I_RECEIVER, "mask_down": I_SOURCE < I_RECEIVER,
         "mask_same": I_SOURCE == I_RECEIVER, "mask_moving": OFFSETS[I_OFFSET] > 0}
MASKS["mask_up_moving"] = MASKS["mask_up"] & MASKS["mask_moving"]
PARTNER = (I_RECEIVER * N_DEPTHS + I_SOURCE) * len(OFFSETS) + I_OFFSET  # the reverse ray
UP_PAIRS = [(i, j) for i in range(N_DEPTHS) for j in range(N_DEPTHS) if i > j]


def pair_rays(i, j):
    """Numbers of the rays of the pair of depths (i, j), one at each offset."""
    return (i * N_DEPTHS + j) * len(OFFSETS) + np.arange(len(OFFSETS))


def points(depths):
    """Sources and receivers of trace_rays for one model."""
    sources = np.column_stack([np.zeros(N_DEPTHS), np.zeros(N_DEPTHS), depths])
    z, x = np.meshgrid(depths, OFFSETS, indexing="ij")
    return sources, np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])


def run_parallel(function, tasks):
    """function(*task) for each task, in separate processes."""
    return Parallel(n_jobs=-1, max_nbytes=None)(delayed(function)(*task) for task in tasks)


# --------------------------------------------------------------------------
# Exact reference
# --------------------------------------------------------------------------

def segments(model, column, z_from, z_to):
    """(top, bottom, velocity) of each part of a layer between two depths."""
    tops = model["Depth"].to_numpy(dtype=float)
    bottoms = np.append(tops[1:], np.inf)
    lo, hi = min(z_from, z_to), max(z_from, z_to)
    return [(max(lo, top), min(hi, bottom), float(v))
            for top, bottom, v in zip(tops, bottoms, model[column])
            if min(hi, bottom) > max(lo, top)]


def _exact_chunk(model, column, rows):
    return [common.reference_two_point([(b - a, v) for a, b, v in segments(model, column, zd, zs)],
                                       x, full=True)[:2] for x, zd, zs in rows]


def exact_reference(model_set):
    """Exact time and ray parameter of every ray of each case.

    The rays from the deeper endpoint are solved in mpmath. A ray in the other
    direction has the same time and ray parameter, and a ray between two points
    at the same depth is horizontal, in the layer below the depth if the depth
    is on an interface, as in LayTracer.
    """
    up = np.flatnonzero(MASKS["mask_up"])
    tasks, keys = [], []
    for key, name, wave in cases():
        model, depths = model_set[name]
        rows = [(OFFSETS[I_OFFSET[r]], depths[I_SOURCE[r]], depths[I_RECEIVER[r]]) for r in up]
        for start in range(0, len(rows), 60):
            tasks.append((model, WAVES[wave][0], rows[start:start + 60]))
            keys.append(key)
    parts = run_parallel(_exact_chunk, tasks)
    exact = {}
    for key, name, wave in cases():
        model, depths = model_set[name]
        values = np.array([value for k, part in zip(keys, parts) if k == key for value in part])
        t, p = np.full(I_SOURCE.size, np.nan), np.full(I_SOURCE.size, np.nan)
        t[up], p[up] = values[:, 0], values[:, 1]
        down = np.flatnonzero(MASKS["mask_down"])
        t[down], p[down] = t[PARTNER[down]], p[PARTNER[down]]
        same = np.flatnonzero(MASKS["mask_same"])
        layer = np.searchsorted(model["Depth"].to_numpy(dtype=float), depths[I_SOURCE[same]],
                                side="right") - 1
        v = model[WAVES[wave][0]].to_numpy(dtype=float)[layer]
        x = OFFSETS[I_OFFSET[same]]
        t[same], p[same] = x / v, np.where(x > 0, 1.0 / v, 0.0)
        exact[key] = (t, p)
    print(f"Exact reference of {len(up) * len(exact)} rays from the deeper endpoint", flush=True)
    return exact


def _sphere_chunk(model, column, rows, radius):
    return [common.reference_sphere(segments(model, column, zd, zs), x, radius)
            for x, zd, zs in rows]


# --------------------------------------------------------------------------
# LayTracer
# --------------------------------------------------------------------------

LAYTRACER_REQUESTED = ("ray_parameters", "travel_times")
# Statistics of each call in the sample of the check: label, output, kind
# (check_pages.statistic), reference (with {case}) and mask.
LAYTRACER_STATISTICS = (
    ("largest time error, rays from the deeper point", "travel_times", "largest_error",
     "exact_time_{case}", "mask_up"),
    ("largest time error, rays from the shallower point", "travel_times", "largest_error",
     "exact_time_{case}", "mask_down"),
    ("largest time error, points at the same depth", "travel_times", "largest_error",
     "exact_time_{case}", "mask_same"),
    ("largest time difference between the two directions", "travel_times",
     "largest_partner_difference", "partner", None),
    ("largest relative error of p, rays from the deeper point", "ray_parameters",
     "largest_relative_error", "exact_p_{case}", "mask_up_moving"),
    ("largest relative error of p, all rays", "ray_parameters", "largest_relative_error",
     "exact_p_{case}", "mask_moving"),
)


def laytracer_case(model, depths, wave, tol):
    """Times and ray parameters of LayTracer for one model and wave, in one process."""
    sources, receivers = points(depths)
    result = lt.trace_rays(sources, receivers, model, source_phase=WAVES[wave][1], tol=tol,
                           n_jobs=1, requested=set(LAYTRACER_REQUESTED), verbose=False)
    return (np.asarray(result.travel_times, dtype=float),
            np.asarray(result.ray_parameters, dtype=float))


def median_time(function, repeats=TIMING_REPEATS):
    """Median run time of a function, after one call to warm it up."""
    function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def laytracer_results(model_set):
    """LayTracer at each tolerance: results[code][case] = (times, ray parameters), and the
    run time per ray of each case."""
    results, seconds = {}, {}
    first = cases()[0]
    laytracer_case(*model_set[first[1]], first[2], TOLERANCES[0])  # compile
    for tol in TOLERANCES:
        code = laytracer_code(tol)
        results[code], seconds[code] = {}, {}
        for key, name, wave in cases():
            results[code][key] = laytracer_case(*model_set[name], wave, tol)
            seconds[code][key] = median_time(
                lambda: laytracer_case(*model_set[name], wave, tol)) / I_SOURCE.size
    print("LayTracer done", flush=True)
    return results, seconds


# --------------------------------------------------------------------------
# cake
# --------------------------------------------------------------------------

def write_nd(model, path: Path) -> Path:
    """The flat layers as a model file of cake (km, km/s, g/cm^3)."""
    tops = model["Depth"].to_numpy(dtype=float)
    bottoms = np.append(tops[1:], FLAT_BOTTOM_M)
    lines = []
    for k, (top, bottom) in enumerate(zip(tops, bottoms)):
        vp, vs, rho = model.loc[k, ["Vp", "Vs", "Rho"]].to_numpy(dtype=float)
        for z in (top, bottom):
            lines.append(f"{z / 1000:.9f} {vp / 1000:.12f} {vs / 1000:.12f} {rho / 1000:.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def load_cake(nd_path, radius: float):
    """cake on a sphere of the given radius, and the model on it."""
    from pyrocko import cake

    cake.earthradius = radius
    cake.d2m = cake.d2r * radius
    cake.m2d = 1.0 / cake.d2m
    return cake, cake.load_model(str(nd_path), format="nd")


def cake_pair(cake_model, phase, radius, z_deep, z_shallow, offsets=OFFSETS):
    """Time and ray parameter of the earliest arrival at each offset; NaN where cake finds
    none."""
    degrees = np.degrees(offsets / radius)
    out = np.full((len(offsets), 2), np.nan)
    for ray in cake_model.arrivals(distances=degrees.tolist(), phases=[phase],
                                   zstart=float(z_deep), zstop=float(z_shallow)):
        k = int(np.argmin(np.abs(degrees - float(ray.x))))
        if abs(np.radians(degrees[k] - float(ray.x))) * radius < 1e-3 and not out[k, 0] <= ray.t:
            out[k] = float(ray.t), float(ray.p) / radius  # cake gives p in s/rad
    return out


def _cake_chunk(nd_path, radius, phase_name, depth_pairs):
    cake, cake_model = load_cake(nd_path, radius)
    phase = cake.PhaseDef(phase_name)
    return [cake_pair(cake_model, phase, radius, zd, zs) for zd, zs in depth_pairs]


def cake_times(nd_paths, model_set, radii):
    """cake[radius][case] = (times, ray parameters) of the rays from the deeper endpoint."""
    tasks, keys = [], []
    for radius in radii:
        for key, name, wave in cases():
            depths = model_set[name][1]
            for chunk in (UP_PAIRS[k::7] for k in range(7)):
                tasks.append((str(nd_paths[name]), radius, WAVES[wave][2],
                              [(depths[i], depths[j]) for i, j in chunk]))
                keys.append((radius, key, chunk))
    parts = run_parallel(_cake_chunk, tasks)
    out = {radius: {key: (np.full(I_SOURCE.size, np.nan), np.full(I_SOURCE.size, np.nan))
                    for key, _, _ in cases()} for radius in radii}
    for (radius, key, chunk), part in zip(keys, parts):
        t, p = out[radius][key]
        for (i, j), values in zip(chunk, part):
            t[pair_rays(i, j)], p[pair_rays(i, j)] = values[:, 0], values[:, 1]
    return out


def cake_seconds(nd_path, depths, wave):
    """Run time per ray of cake for all rays of a case from the deeper endpoint, in one
    process. A first model warms up the code. The timed model is a new one, because cake
    keeps the paths that it has computed for a phase and a pair of depths."""
    cake, warm = load_cake(nd_path, CAKE_RADIUS_M)
    phase = cake.PhaseDef(WAVES[wave][2])
    cake_pair(warm, phase, CAKE_RADIUS_M, depths[1], depths[0])
    _, cake_model = load_cake(nd_path, CAKE_RADIUS_M)
    start = time.perf_counter()
    for i, j in UP_PAIRS:
        cake_pair(cake_model, phase, CAKE_RADIUS_M, depths[i], depths[j])
    return (time.perf_counter() - start) / (len(UP_PAIRS) * len(OFFSETS))


def radius_sweep(model_set, nd_paths, exact):
    """Errors of cake for each radius, and its results at CAKE_RADIUS_M."""
    times = cake_times(nd_paths, model_set, CAKE_RADII_M)
    subset = np.flatnonzero(MASKS["mask_up"])[::SPHERE_STRIDE]
    tasks = [(model_set[name][0], WAVES[wave][0],
              [(OFFSETS[I_OFFSET[r]], model_set[name][1][I_SOURCE[r]],
                model_set[name][1][I_RECEIVER[r]]) for r in subset], radius)
             for radius in CAKE_RADII_M for key, name, wave in cases()]
    spheres = iter(run_parallel(_sphere_chunk, tasks))
    rows, up = [], MASKS["mask_up"]
    for radius in CAKE_RADII_M:
        flat, own, curvature = [], [], []
        for key, _, _ in cases():
            t = times[radius][key][0]
            sphere = np.array(next(spheres))
            flat.append(t[up] - exact[key][0][up])
            own.append(t[subset] - sphere)
            curvature.append(sphere - exact[key][0][subset])
        flat, own, curvature = (np.abs(np.concatenate(v)) for v in (flat, own, curvature))
        rows.append({"radius": radius, "flat_largest": np.nanmax(flat),
                     "curvature_largest": np.nanmax(curvature), "own_largest": np.nanmax(own),
                     "missing": int(np.isnan(flat).sum())})
        print(f"cake, R = {radius:.0e} m: largest error {rows[-1]['flat_largest']:.2e} s, "
              f"missing {rows[-1]['missing']}", flush=True)
    return pd.DataFrame(rows), times[CAKE_RADIUS_M]


# --------------------------------------------------------------------------
# TauPy
# --------------------------------------------------------------------------

def spherical_depth(z):
    """Depth on the sphere of the Earth-flattening transform, for a flat depth z."""
    return EARTH_RADIUS_M * (1.0 - np.exp(-np.asarray(z, dtype=float) / EARTH_RADIUS_M))


def taup_depth_km(z) -> float:
    """Depth on the sphere in km, rounded to the 12 decimals of the model file of TauP.

    An endpoint on an interface must have exactly the depth of the interface in the file.
    Without the rounding, it can be a fraction of a nanometre below the interface: TauPy
    then puts it into the layer below and has no upgoing ray that is too flat for that layer.
    """
    return float(f"{float(spherical_depth(z)) / 1000:.12f}")


def write_flattened_nd(model, path: Path, tilt: float) -> Path:
    """The exact Earth-flattening transform of the flat model, as a model file of TauP.

    A flat layer [z1, z2] of constant velocity v maps to the shell between the
    radii R exp(-z2/R) and R exp(-z1/R), with the velocity v r / R. Its
    spherical slowness r / v is then constant, and TauP cannot build such a
    layer. The velocity at the top of each layer is therefore multiplied by
    1 - tilt and at its bottom by 1 + tilt. The deep Earth below 40 km flat
    depth is a placeholder that the rays do not reach. The file has the nd
    format of TauP: km, km/s and g/cm^3.
    """
    tops = model["Depth"].to_numpy(dtype=float)
    bottoms = np.append(tops[1:], FLAT_BOTTOM_M)
    lines = []
    for k, (top, bottom) in enumerate(zip(tops, bottoms)):
        vp, vs, rho = model.loc[k, ["Vp", "Vs", "Rho"]].to_numpy(dtype=float)
        for z, sign in ((top, -1.0), (bottom, 1.0)):
            factor = math.exp(-z / EARTH_RADIUS_M) / 1000 * (1 + sign * tilt)
            lines.append(f"{taup_depth_km(z):.12f} {vp * factor:.15f} "
                         f"{vs * factor:.15f} {rho / 1000:.6f}")
    deepest = taup_depth_km(FLAT_BOTTOM_M)
    lines += ["mantle", f"{deepest:.12f} 8.0 4.5 3.3", "2891.0 13.7 7.2 5.5",
              "outer-core", "2891.0 8.0 0.0 9.9", "5150.0 10.3 0.0 12.1",
              "inner-core", "5150.0 11.0 3.5 12.7", "6371.0 11.3 3.7 13.0"]
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def build(nd_path, npz_path, sampling: str) -> float:
    """Build a TauP model; return the build time in s."""
    from obspy.taup.taup_create import TauPCreate

    start = time.perf_counter()
    creator = TauPCreate(str(nd_path), str(npz_path), **(FINE if sampling == "fine" else {}))
    creator.load_velocity_model()
    # In layers of almost constant spherical slowness and in very thin layers, the
    # power-law formulas of TauP overflow or divide by zero, and TauP falls back to
    # linear interpolation.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        creator.run()
    return time.perf_counter() - start


def taupy_query(taup, phase, rows, tol):
    """Time and ray parameter of the earliest arrival for each (offset, deeper depth,
    shallower depth); NaN where TauPy finds none."""
    values = []
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):  # see build()
        for x, z_deep, z_shallow in rows:
            arrivals = taup.get_travel_times(
                source_depth_in_km=taup_depth_km(z_deep),
                distance_in_degree=math.degrees(x / EARTH_RADIUS_M), phase_list=[phase],
                receiver_depth_in_km=taup_depth_km(z_shallow),
                ray_param_tol=tol)
            values.append((float(arrivals[0].time), float(arrivals[0].ray_param) / EARTH_RADIUS_M)
                          if len(arrivals) else (np.nan, np.nan))  # TauPy gives p in s/rad
    return values


def _taupy_chunk(npz_path, phase, rows, tol):
    from obspy.taup import TauPyModel

    return taupy_query(TauPyModel(model=str(npz_path)), phase, rows, tol)


def up_rows(depths, rays):
    """(offset, deeper depth, shallower depth) of the given rays from the deeper endpoint."""
    return [(OFFSETS[I_OFFSET[r]], depths[I_SOURCE[r]], depths[I_RECEIVER[r]]) for r in rays]


def taupy_times(npz_paths, model_set, tol, rays):
    """TauPy[case] = (times, ray parameters) of the given rays; ``npz_paths`` gives the TauP
    model of each model name."""
    tasks, keys = [], []
    for key, name, wave in cases():
        rows = up_rows(model_set[name][1], rays)
        for start in range(0, len(rows), 60):
            tasks.append((str(npz_paths[name]), WAVES[wave][2], rows[start:start + 60], tol))
            keys.append((key, rays[start:start + 60]))
    out = {key: (np.full(I_SOURCE.size, np.nan), np.full(I_SOURCE.size, np.nan))
           for key, _, _ in cases()}
    for (key, chunk), part in zip(keys, run_parallel(_taupy_chunk, tasks)):
        values = np.array(part, dtype=float)
        out[key][0][chunk], out[key][1][chunk] = values[:, 0], values[:, 1]
    return out


def taupy_seconds(npz_path, depths, wave, tol):
    """Run time per ray in one process, over TIMING_RAYS rays spread over the case."""
    from obspy.taup import TauPyModel

    rays = np.flatnonzero(MASKS["mask_up"])
    rows = up_rows(depths, rays[::max(1, len(rays) // TIMING_RAYS)][:TIMING_RAYS])
    taup = TauPyModel(model=str(npz_path))
    taupy_query(taup, WAVES[wave][2], rows[:1], tol)  # warm-up
    start = time.perf_counter()
    taupy_query(taup, WAVES[wave][2], rows, tol)
    return (time.perf_counter() - start) / len(rows)


def _build_task(model, work, name, tilt, sampling):
    nd_path = write_flattened_nd(model, Path(work) / f"{name}_{tilt:g}.nd", tilt)
    npz_path = Path(work) / f"{name}_{tilt:g}_{sampling}.npz"
    build(nd_path, npz_path, sampling)
    return npz_path


def tilt_sweep(model_set, work: Path, exact):
    """Errors of TauPy for each tilt, with the default sampling, on every 6th ray."""
    names = list(MODEL_KEYS)
    paths = iter(run_parallel(_build_task, [(model_set[name][0], str(work), MODEL_KEYS[name],
                                             tilt, "default")
                                            for tilt in TAUPY_TILTS for name in names]))
    subset = np.flatnonzero(MASKS["mask_up"])[::SWEEP_STRIDE]
    rows = []
    for tilt in TAUPY_TILTS:
        npz_paths = {name: next(paths) for name in names}
        times = taupy_times(npz_paths, model_set, SWEEP_TOL, subset)
        error = np.abs(np.concatenate([times[key][0][subset] - exact[key][0][subset]
                                       for key, _, _ in cases()]))
        rows.append({"tilt": tilt, "largest": np.nanmax(error), "median": np.nanmedian(error),
                     "missing": int(np.isnan(error).sum())})
        print(f"TauPy, tilt {tilt:g}: largest error {rows[-1]['largest']:.2e} s, "
              f"missing {rows[-1]['missing']}", flush=True)
    return pd.DataFrame(rows)


def taupy_settings(model_set, work: Path):
    """Results, build times and run times per ray of each setting of TAUPY_SETTINGS."""
    builds, npz = {}, {}
    for name, (model, _) in model_set.items():
        nd_path = write_flattened_nd(model, work / f"{MODEL_KEYS[name]}.nd", TAUPY_TILT)
        for sampling in ("default", "fine"):
            npz[(name, sampling)] = work / f"{MODEL_KEYS[name]}_{sampling}.npz"
            builds[f"{MODEL_KEYS[name]}_{sampling}"] = build(nd_path, npz[(name, sampling)],
                                                             sampling)
    results, seconds = {}, {}
    rays = np.flatnonzero(MASKS["mask_up"])
    for code, (sampling, tol) in TAUPY_SETTINGS.items():
        paths = {name: npz[(name, sampling)] for name in model_set}
        results[code] = taupy_times(paths, model_set, tol, rays)
        seconds[code] = {key: taupy_seconds(paths[name], model_set[name][1], wave, tol)
                         for key, name, wave in cases()}
        print(f"{code} done", flush=True)
    return results, seconds, builds


def run_solvers(model_set, exact):
    """cake and TauPy: their results, run times, build times and sweeps."""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        nd_paths = {name: write_nd(model, work / f"{MODEL_KEYS[name]}_flat.nd")
                    for name, (model, _) in model_set.items()}
        radius, results = radius_sweep(model_set, nd_paths, exact)
        results = {"cake": results}
        seconds = {"cake": {key: cake_seconds(nd_paths[name], model_set[name][1], wave)
                            for key, name, wave in cases()}}
        tilt = tilt_sweep(model_set, work, exact)
        taupy, taupy_runs, builds = taupy_settings(model_set, work)
    results.update(taupy)
    seconds.update(taupy_runs)
    return results, seconds, builds, radius, tilt


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------

def largest(values, reference, mask, relative=False):
    """Largest absolute (or relative) difference over the mask; NaN values are left out."""
    error = np.abs(values[mask] - reference[mask])
    if relative:
        error = error / np.abs(reference[mask])
    return float(np.nanmax(error)) if np.isfinite(error).any() else np.nan


def comparison_rows(results, exact):
    """Rows of Table 1: rays from the deeper endpoint."""
    rows = []
    for code, (label, *_) in CODES.items():
        row = {"Code": label}
        for name in MODEL_KEYS:
            row[f"{name} (s)"] = max(largest(results[code][key][0], exact[key][0],
                                             MASKS["mask_up"])
                                     for key, n, _ in cases() if n == name)
        row["Largest relative error of p"] = max(
            largest(results[code][key][1], exact[key][1], MASKS["mask_up_moving"], True)
            for key, _, _ in cases())
        missing = sum(int(np.isnan(results[code][key][0][MASKS["mask_up"]]).sum())
                      for key, _, _ in cases())
        rays = int(MASKS["mask_up"].sum()) * len(cases())
        row["Rays without a result"] = f"{missing} of {rays}"
        rows.append(row)
    return pd.DataFrame(rows)


def laytracer_rows(results, exact):
    """Rows of Table 3: LayTracer on all rays."""
    rows = []
    for tol in TOLERANCES:
        code = laytracer_code(tol)
        times = {key: results[code][key][0] for key, _, _ in cases()}
        row = {"Offset tolerance tol (m)": format_power(tol)}
        for label, mask in (("Rays from the deeper point", "mask_up"),
                            ("Rays from the shallower point", "mask_down"),
                            ("Points at the same depth", "mask_same")):
            row[f"{label} (s)"] = max(largest(times[key], exact[key][0], MASKS[mask])
                                      for key in times)
        row["Two directions (s)"] = max(float(np.max(np.abs(t - t[PARTNER])))
                                        for t in times.values())
        row["Relative error of p"] = max(
            largest(results[code][key][1], exact[key][1], MASKS["mask_moving"], True)
            for key in times)
        rows.append(row)
    return pd.DataFrame(rows)


def taupy_limit(model, column, z_shallow):
    """The fastest layer between the shallower endpoint and the surface: its velocity, top
    and bottom; velocity 0 if the endpoint is at the surface.

    TauPy has no upgoing ray to an endpoint at depth whose ray parameter is larger than
    1 / v of this layer, also where the ray does not cross the layer: TauPy limits the ray
    parameter of a phase to a receiver at depth to the rays that reach the receiver from
    the surface.
    """
    tops = model["Depth"].to_numpy(dtype=float)
    above = np.flatnonzero(tops < z_shallow)
    if above.size == 0:
        return 0.0, np.nan, np.nan
    k = above[np.argmax(model[column].to_numpy(dtype=float)[above])]
    bottom = tops[k + 1] if k + 1 < tops.size else np.inf
    return float(model[column].iloc[k]), float(tops[k]), float(bottom)


def taupy_missing(results, exact, model_set):
    """The pairs of depths with rays without a TauPy arrival (Table 2), and for each setting
    of TauPy the number of rays from the deeper endpoint whose result the rule of
    taupy_limit predicts: no arrival exactly where p v > 1 for the fastest layer above the
    shallower endpoint."""
    rows, agree = [], {code: 0 for code in TAUPY_SETTINGS}
    for key, name, wave in cases():
        model, depths = model_set[name]
        for i, j in UP_PAIRS:
            rays = pair_rays(i, j)
            v_limit, top, bottom = taupy_limit(model, WAVES[wave][0], depths[j])
            predicted = exact[key][1][rays] * v_limit > 1.0
            for code in TAUPY_SETTINGS:
                agree[code] += int(np.sum(predicted == np.isnan(results[code][key][0][rays])))
            missing = OFFSETS[np.isnan(results["taupy_tol"][key][0][rays])]
            if missing.size:
                contiguous = missing.size == np.sum(OFFSETS >= missing.min())
                rows.append({"Model": name, "Deeper point (m)": f"{depths[i]:g}",
                             "Shallower point (m)": f"{depths[j]:g}", "Wave": wave,
                             "Offsets without an arrival (m)":
                                 f"{missing.min():g} to {missing.max():g}" if contiguous
                                 else ", ".join(f"{x:g}" for x in missing),
                             "Fastest layer above the shallower point (m)":
                                 f"{top:g} to {bottom:g}"})
    table = pd.DataFrame(rows)
    if not table.empty:  # one row for P and S where both have the same offsets and layer
        columns = [c for c in table.columns if c != "Wave"]
        table = (table.groupby(columns, sort=False)["Wave"].agg(" and ".join)
                 .reset_index()[["Model", "Deeper point (m)", "Shallower point (m)", "Wave",
                                 "Offsets without an arrival (m)",
                                 "Fastest layer above the shallower point (m)"]])
        table = table.rename(columns={"Wave": "Waves"})
    return table, agree


def laytracer_largest(results, exact):
    """Largest time error of LayTracer at the default tolerance, over the rays from the
    deeper endpoint: the dotted lines of Figure 2."""
    return max(largest(results[laytracer_code(TOLERANCES[0])][key][0], exact[key][0],
                       MASKS["mask_up"]) for key, _, _ in cases())


def by_offset(results, exact, code, name, column):
    """Largest error at each offset over the rays from the deeper endpoint of both waves:
    of the time (column 0) or the relative error of the ray parameter (column 1)."""
    out = np.full(len(OFFSETS), np.nan)
    for k in range(len(OFFSETS)):
        mask = MASKS["mask_up"] & (I_OFFSET == k)
        if column == 1:
            mask &= MASKS["mask_moving"]
        if mask.any():
            out[k] = max(largest(results[code][key][column], exact[key][column], mask,
                                 column == 1) for key, n, _ in cases() if n == name)
    return out


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figure_models(model_set, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(10.0, 3.8), sharey=True)
    bottom = 1e-3 * max(depths[-1] for _, depths in model_set.values()) + 0.3
    for ax, letter, (name, (model, depths)) in zip(axes, "abcd", model_set.items()):
        tops = model["Depth"].to_numpy() / 1000
        edges = np.column_stack([tops, np.append(tops[1:], bottom)]).ravel()
        for column, colour, label in (("Vp", "C0", "P"), ("Vs", "C1", "S")):
            v = model[column].to_numpy() / 1000
            ax.plot(np.repeat(v, 2), edges, color=colour, linewidth=1.2, label=f"{label} velocity")
        for top in tops[1:]:
            ax.axhline(top, color="0.85", linewidth=0.6, zorder=0)
        ax.plot(np.full(len(depths), 0.6), depths / 1000, ">", color="k", markersize=5,
                label="Endpoint depths")
        ax.set_xlim(0.4, 7.6)
        ax.set_title(f"({letter}) {name}", loc="left")
        ax.set_xlabel("Velocity (km/s)")
        ax.grid(alpha=0.3, axis="x")
    axes[0].set_ylim(bottom, 0)
    axes[0].set_ylabel("Depth (km)")
    axes[0].legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(2.3, -0.18))
    fig.savefig(path)
    plt.close(fig)


def figure_errors(results, exact, path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 6.0), sharex=True, sharey="row")
    for column, floor, row in ((0, TIME_FLOOR, axes[0]), (1, P_FLOOR, axes[1])):
        for ax, letter, name in zip(row, "abcd" if column == 0 else "efgh", MODEL_KEYS):
            for code, (label, colour, style, marker) in CODES.items():
                values = by_offset(results, exact, code, name, column)
                ax.plot(OFFSETS, np.maximum(values, floor), color=colour, linestyle=style,
                        marker=marker, markersize=3.5, linewidth=1.2, label=label)
            ax.set_yscale("log")
            ax.set_xscale("symlog", linthresh=1.0, linscale=0.5)
            ax.xaxis.set_major_locator(FixedLocator([0, 1, 10, 100, 1e3, 1e4]))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(
                lambda v, _: f"{v:g}" if v < 100 else f"$10^{{{round(np.log10(v))}}}$"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.grid(alpha=0.3, which="major")
            ax.set_title(f"({letter}) {name}", loc="left")
            if column == 1:
                ax.set_xlabel("Offset (m)")
    axes[0, 0].set_ylabel("Largest |time error| (s)")
    axes[1, 0].set_ylabel("Largest relative error of p")
    axes[1, 0].legend(loc="upper center", ncol=3, frameon=False, fontsize=8,
                      bbox_to_anchor=(2.3, -0.28))
    fig.savefig(path)
    plt.close(fig)


def figure_settings(radius, tilt, laytracer_largest, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    r = radius["radius"].to_numpy()
    left.loglog(r, radius["flat_largest"], color="k", marker="o", linewidth=1.4,
                label="cake minus exact flat time")
    left.loglog(r, radius["curvature_largest"], color="C0", marker="s", linestyle="--",
                linewidth=1.0, label="Exact time on the sphere minus exact flat time")
    left.loglog(r, radius["own_largest"], color="C1", marker="^", linestyle="--", linewidth=1.0,
                label="cake minus exact time on the sphere")
    left.axvline(CAKE_RADIUS_M, color="0.75", linewidth=0.8, zorder=0,
                 label=f"Radius of the main results, {format_power(CAKE_RADIUS_M)} m")
    left.xaxis.set_major_locator(FixedLocator(CAKE_RADII_M))
    left.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: format_power(v)))
    left.xaxis.set_minor_formatter(NullFormatter())
    left.set_xlabel("Radius R of the sphere (m)")
    left.set_ylabel("Largest |time difference| (s)")
    left.set_title("(a) cake", loc="left")
    right.loglog(tilt["tilt"], tilt["largest"], color="C1", marker="o", linewidth=1.4,
                 label="TauPy, largest error")
    right.loglog(tilt["tilt"], tilt["median"], color="C1", marker="o", markerfacecolor="white",
                 linestyle="--", linewidth=1.0, label="TauPy, median error")
    right.axvline(TAUPY_TILT, color="0.75", linewidth=0.8, zorder=0,
                  label=f"Tilt of the main results, {format_power(TAUPY_TILT)}")
    right.set_xlabel("Relative velocity tilt of each layer")
    right.set_ylabel("|TauPy time minus exact time| (s)")
    right.set_title("(b) TauPy, ray_param_tol = 1e-6 s/rad", loc="left")
    for ax in (left, right):
        ax.axhline(laytracer_largest, color="0.4", linestyle=":", linewidth=1.2,
                   label="LayTracer, tol = 1e-4 m, largest error")
        ax.grid(alpha=0.3, which="major")
        ax.legend(loc="upper center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def figure_pairs(results, exact, model_set, path: Path) -> None:
    """Largest time error of each pair of depths over the offsets and both waves."""
    fig, axes = plt.subplots(len(PAIR_CODES), 4, figsize=(10.0, 7.6), constrained_layout=True)
    norm = LogNorm(vmin=1e-10, vmax=1e-5)
    for r, (row, code) in enumerate(zip(axes, PAIR_CODES)):
        for ax, name in zip(row, MODEL_KEYS):
            grid = np.full((N_DEPTHS, N_DEPTHS), np.nan)
            missing = []
            for i, j in UP_PAIRS:
                rays = pair_rays(i, j)
                keys = [key for key, n, _ in cases() if n == name]
                errors = np.concatenate([np.abs(results[code][k][0][rays] - exact[k][0][rays])
                                         for k in keys])
                grid[i, j] = np.nanmax(errors) if np.isfinite(errors).any() else np.nan
                if np.isnan(errors).any():
                    missing.append((i, j))
            image = ax.imshow(np.clip(grid, norm.vmin, norm.vmax), norm=norm, cmap=cm.batlow,
                              origin="upper")
            if missing:
                ax.plot([j for _, j in missing], [i for i, _ in missing], "x", color="white",
                        markersize=6, markeredgewidth=1.5)
            depths = model_set[name][1]
            labels = [f"{z:g}" for z in depths]
            ax.set_xticks(range(N_DEPTHS), labels, rotation=90, fontsize=7)
            ax.set_yticks(range(N_DEPTHS), labels, fontsize=7)
            ax.set_title(f"{CODES[code][0].split(',')[0]}: {name}", loc="left", fontsize=8)
            if ax is row[0]:
                ax.set_ylabel("Deeper point (m)")
            if r == len(PAIR_CODES) - 1:
                ax.set_xlabel("Shallower point (m)")
    fig.colorbar(image, ax=axes, shrink=0.6, label="Largest |time error| (s)")
    fig.savefig(path)
    plt.close(fig)


def format_error(value) -> str:
    """An error with two digits, or an empty cell where none is defined."""
    return "" if not np.isfinite(value) else ("0" if value == 0 else f"{value:.1e}")


def format_two_digits(value) -> str:
    """Two significant digits without an exponent, for example 0.16, 66 or 110."""
    return f"{float(f'{value:.2g}'):g}"


def format_milliseconds(seconds) -> str:
    return format_two_digits(1e3 * seconds)


def cost_rows(seconds, builds):
    """Rows of Table 4: run time per ray of each model, in ms, in one process."""
    rows = []
    for code in (*map(laytracer_code, TOLERANCES), *SOLVER_CODES):
        row = {"Code": CODES[code][0]}
        for name in MODEL_KEYS:
            keys = [key for key, n, _ in cases() if n == name]
            row[f"{name} (ms)"] = format_milliseconds(np.mean([seconds[code][k] for k in keys]))
        if code.startswith("taupy"):
            sampling = TAUPY_SETTINGS[code][0]
            values = [builds[f"{MODEL_KEYS[name]}_{sampling}"] for name in MODEL_KEYS]
            row["TauP model build (s)"] = (f"{format_two_digits(min(values))} to "
                                           f"{format_two_digits(max(values))}")
        else:
            row["TauP model build (s)"] = ""
        rows.append(row)
    return pd.DataFrame(rows)


def write_tables(out, results, exact, seconds, builds, model_set, info, rerun=None):
    """Tables 1 to 5 and run.json. ``info`` describes the full run. A LayTracer-only rerun,
    described by ``rerun``, adds a row to Table 5."""
    table = comparison_rows(results, exact)
    for column in table.columns[1:-1]:
        table[column] = table[column].map(format_error)
    table.to_csv(out / "comparison.csv", index=False)
    table = laytracer_rows(results, exact)
    for column in table.columns[1:]:
        table[column] = table[column].map(format_error)
    table.to_csv(out / "laytracer.csv", index=False)
    cost_rows(seconds, builds).to_csv(out / "cost.csv", index=False)
    missing, agree = taupy_missing(results, exact, model_set)
    missing.to_csv(out / "missing.csv", index=False)
    print(f"TauPy rule: rays whose result it predicts, of {len(UP_PAIRS) * len(OFFSETS) * 8}: "
          f"{agree}", flush=True)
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
                     + ": Tables 1, 3 and 4 and Figures 2 to 4 got new LayTracer results; "
                       "the other results are from the run above"))
    rows += [("Python", info["python"]), ("Platform", info["platform"]),
             ("Processor", info["processor"])]
    rows += list(versions.items())
    rows += [("Threads", "1"),
             ("Seed", f"{SEED}, for the model with thin layers (numpy.random.default_rng)"),
             ("cake", f"radius R = {format_power(CAKE_RADIUS_M)} m; flat model file to "
                      f"{FLAT_BOTTOM_M / 1000:g} km depth"),
             ("TauPy", f"Earth-flattening transform with R = {EARTH_RADIUS_M / 1000:g} km, "
                       f"velocity tilt {format_power(TAUPY_TILT)}"),
             ("Command", info["command"])]
    pd.DataFrame(rows, columns=["Item", "Value"]).to_csv(out / "run.csv", index=False)
    run = {**info, "versions": versions, "taupy_rule_agreement": agree}
    if rerun is not None:
        run["laytracer_rerun"] = rerun
    common.write_json(run, out / "run.json")


# --------------------------------------------------------------------------
# Stored results: the sample of the check and the results of cake and TauPy
# --------------------------------------------------------------------------

def write_sample(out, model_set, exact, results, info):
    """check.npz: the LayTracer calls of the page, their outputs, and the exact reference."""
    arrays = {**MASKS, "partner": PARTNER}
    models_json, calls, statistics = {}, [], []
    for name, (model, depths) in model_set.items():
        models_json[MODEL_KEYS[name]] = {column: model[column].tolist() for column in model}
        arrays[f"receivers_{MODEL_KEYS[name]}"] = points(depths)[1]
    for key, name, wave in cases():
        arrays[f"exact_time_{key}"], arrays[f"exact_p_{key}"] = exact[key]
        rounding = {"travel_times": 1e-12 * float(np.nanmax(exact[key][0])),
                    "ray_parameters": 1e-12 * float(np.nanmax(exact[key][1]))}
        for tol in TOLERANCES:
            call = f"{key}_tol_{format_power(tol)}"
            converged = tol == min(TOLERANCES)
            outputs = {output: ({"rtol": 1e-12, "atol": rounding[output]} if converged
                                else {"values": False}) for output in LAYTRACER_REQUESTED}
            kwargs = {"source_phase": WAVES[wave][1], "requested": list(LAYTRACER_REQUESTED),
                      "tol": tol, "n_jobs": 1, "verbose": False}
            calls.append({"name": call, "function": "trace_rays", "model": MODEL_KEYS[name],
                          "source": points(model_set[name][1])[0].tolist(),
                          "receivers": f"receivers_{MODEL_KEYS[name]}", "kwargs": kwargs,
                          "outputs": outputs})
            values = dict(zip(("travel_times", "ray_parameters"),
                              results[laytracer_code(tol)][key]))
            for output in LAYTRACER_REQUESTED:
                arrays[f"{call}__{output}"] = values[output]
            for label, output, kind, reference, mask in LAYTRACER_STATISTICS:
                reference = reference.format(case=key)
                value = check_pages.statistic(kind, values[output], arrays[reference],
                                              arrays[mask] if mask else None)
                floor = 1e-12 if kind == "largest_relative_error" else rounding["travel_times"]
                statistics.append({"label": f"{name}, {wave}, tol = {format_power(tol)} m, "
                                            f"{label}",
                                   "kind": kind, "call": call, "output": output,
                                   "reference": reference, "mask": mask, "format": "{:.1e}",
                                   "value": value, "printed": f"{value:.1e}", "floor": floor})
    check_pages.save_sample(
        out / check_pages.SAMPLE_FILE, calls=calls, statistics=statistics, arrays=arrays,
        models=models_json,
        info={key: info[key] for key in ("date", "laytracer_commit", "laytracer_modified",
                                         "command")})


def write_stored(out, results, seconds, builds, radius, tilt, info):
    """stored.npz: the results of cake and TauPy of a full run, for a LayTracer-only rerun."""
    about = {"date": info["date"], "laytracer_commit": info["laytracer_commit"],
             "versions": {name: info["versions"].get(name) for name in SOLVER_PACKAGES}}
    arrays = {f"{code}__{key}__{part}": values
              for code in SOLVER_CODES for key, (t, p) in results[code].items()
              for part, values in (("t", t), ("p", p))}
    np.savez_compressed(
        out / STORED_FILE, info=np.array(json.dumps(about)),
        seconds=np.array(json.dumps({code: seconds[code] for code in SOLVER_CODES})),
        builds=np.array(json.dumps(builds)),
        radius=np.array(common.records_json(radius)),
        tilt=np.array(common.records_json(tilt)), **arrays)


def load_stored(out, model_set):
    """The exact reference, the results of cake and TauPy and the run information of the
    last full run."""
    with np.load(out / check_pages.SAMPLE_FILE, allow_pickle=False) as data:
        for name, (_, depths) in model_set.items():
            if not np.array_equal(data[f"receivers_{MODEL_KEYS[name]}"], points(depths)[1]):
                raise SystemExit("The rays of the page changed: run the full script.")
        exact = {key: (data[f"exact_time_{key}"], data[f"exact_p_{key}"])
                 for key, _, _ in cases()}
    with np.load(out / STORED_FILE, allow_pickle=False) as data:
        results = {code: {key: (data[f"{code}__{key}__t"], data[f"{code}__{key}__p"])
                          for key, _, _ in cases()} for code in SOLVER_CODES}
        seconds = json.loads(str(data["seconds"]))
        builds = json.loads(str(data["builds"]))
        radius = pd.DataFrame(json.loads(str(data["radius"])))
        tilt = pd.DataFrame(json.loads(str(data["tilt"])))
    full_run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    return exact, results, seconds, builds, radius, tilt, full_run


def main():
    parser = argparse.ArgumentParser(description="Compute the results of the page on direct "
                                                 "waves in layered models.")
    parser.add_argument("--laytracer-only", action="store_true",
                        help="recompute only the LayTracer results, and reuse the stored exact "
                             "reference and the results of cake and TauPy")
    args = parser.parse_args()
    common.configure_matplotlib()
    out = common.output_dir(PAGE)
    model_set = models()

    if args.laytracer_only:
        exact, results, seconds, builds, radius, tilt, full_run = load_stored(out, model_set)
        print(f"Stored results of the full run of {full_run['date']}", flush=True)
    else:
        exact = exact_reference(model_set)

    laytracer, laytracer_seconds = laytracer_results(model_set)
    if not args.laytracer_only:
        results, seconds, builds, radius, tilt = run_solvers(model_set, exact)
    results.update(laytracer)
    seconds.update(laytracer_seconds)

    figure_models(model_set, out / "models.png")
    figure_errors(results, exact, out / "errors.png")
    figure_settings(radius, tilt, laytracer_largest(results, exact), out / "settings.png")
    figure_pairs(results, exact, model_set, out / "pairs.png")

    if args.laytracer_only:
        rerun = common.run_information([p for p in PACKAGES if p not in SOLVER_PACKAGES])
        write_tables(out, results, exact, seconds, builds, model_set, full_run, rerun)
        write_sample(out, model_set, exact, results, rerun)
    else:
        info = common.run_information(PACKAGES, rays=int(I_SOURCE.size) * len(cases()))
        write_stored(out, results, seconds, builds, radius, tilt, info)
        write_tables(out, results, exact, seconds, builds, model_set, info)
        write_sample(out, model_set, exact, results, info)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
