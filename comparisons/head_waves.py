"""Head waves and first arrivals: exact times, LayTracer and grid eikonal solvers.

The model is the four-layer model of the gallery examples 01 and 05, with the
source at the surface. The script computes the first-arrival time of the P
wave at 3780 points of a vertical section:

- exactly, in mpmath at 40 significant digits: the head-wave times from their
  closed form, the direct-wave times from a two-point solution of the leg
  list, and the earliest of them;
- with the first-arrival mode of LayTracer;
- with three grid eikonal solvers, fteikpy, PyKonal and scikit-fmm, at several
  grid spacings.

A second, three-layer model has head waves that change between P and SV at the
interface. The script computes their eight combinations of P and SV:

- exactly, from the closed form in mpmath;
- with LayTracer, with the wave as an itinerary;
- with Pyrocko cake, on spheres of several radii R, for the six waves that have a
  phase name;
- with PyKonal, at several grid spacings, in three marches: to the interface, along it
  and away from it.

Run it from the repository root, in the environment of ``environment.yml``::

    python comparisons/head_waves.py

It writes the figures and tables of the page ``head_waves.rst`` into
``docs/source/comparisons/head_waves/``. It also writes the sample of the
check (``check.npz``, see ``check_pages.py``), with the exact reference, and
the stored results of the solvers (``stored.npz``).

After a change of LayTracer, a fast rerun recomputes only the LayTracer
results, the figures and the tables. It reuses the stored exact reference and
solver results, so it does not need the solvers::

    python comparisons/head_waves.py --laytracer-only
"""

from __future__ import annotations

import common

common.one_thread()

import argparse  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from cmcrameri import cm  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import check_pages  # noqa: E402
import direct_waves as dw  # noqa: E402
import laytracer as lt  # noqa: E402

PAGE = "head_waves"
STORED_FILE = "stored.npz"  # solver errors and error maps of the last full run
DEPTHS = np.array([0.0, 1000.0, 2000.0, 3500.0])
VP = np.array([3000.0, 4500.0, 5500.0, 6500.0])
VS = np.array([1500.0, 2250.0, 2750.0, 3250.0])
RHO = np.array([2200.0, 2500.0, 2700.0, 2900.0])

# Points of the section (m). They are nodes of every grid below, and none of
# them is on an interface.
POINT_X = np.arange(150.0, 21000.1, 150.0)
POINT_Z = np.arange(0.0, 3900.1, 150.0)

# Grids: x from -PAD to X_MAX + PAD, z from 0 to Z_MAX, square cells of size h.
PAD, X_MAX, Z_MAX = 300.0, 21000.0, 4050.0
ON_GRID_LINES = (50.0, 25.0, 12.5, 6.25, 3.125)
INSIDE_CELLS = (30.0, 15.0, 7.5, 3.75)   # interfaces 1/3 or 2/3 of a cell from a grid line
MAP_SPACINGS = {"on grid lines": 12.5, "inside cells": 15.0}

FTEIKPY_SWEEPS = 2
SKFMM_START_CELLS = 5      # radius of the starting circle of scikit-fmm, in cells
TOLERANCES = (1e-4, 1e-9)  # offset tolerances of LayTracer (m): the default and a tight one
BRANCH_STEP = 50.0         # cell size of the map of the first branch (m)
TIMING_REPEATS = 50

LAYTRACER_KWARGS = {"first_arrival": True, "requested": {"travel_times", "branches"},
                    "verbose": False}
# Statistics of Table 1: column, LayTracer output, kind (check_pages.statistic),
# reference and mask (keys of the sample), format.
TABLE_STATISTICS = (
    ("Largest error, direct wave (s)", "travel_times", "largest_error", "exact_time",
     "mask_direct", "{:.1e}"),
    ("Largest error, head waves (s)", "travel_times", "largest_error", "exact_time",
     "mask_head", "{:.1e}"),
    ("Points with another first branch", "branches", "count_different", "exact_branch",
     None, "{:d}"),
)

SOLVERS = ("fteikpy", "PyKonal", "scikit-fmm")
SOLVER_STYLE = {"fteikpy": ("C0", "o"), "PyKonal": ("C1", "s"), "scikit-fmm": ("C2", "^")}
BRANCH_NAMES = ["Direct wave"] + [f"Head wave along {d:.0f} m" for d in DEPTHS[1:]]
BRANCH_COLORS = ["C0", "C1", "C2", "C3"]
PACKAGES = ("numpy", "scipy", "pandas", "mpmath", "fteikpy", "pykonal",
            "scikit-fmm", "pyrocko", "matplotlib", "cmcrameri")
SOLVER_PACKAGES = ("fteikpy", "pykonal", "scikit-fmm", "pyrocko")

# Converted head waves along the top of the deepest layer. Its S velocity is larger than the
# P velocities above it, so the head wave exists for every combination of P and SV.
CONVERTED_MODEL = pd.DataFrame({"Depth": [0.0, 800.0, 2000.0], "Vp": [2000.0, 3000.0, 5500.0],
                                "Vs": [800.0, 1500.0, 3200.0], "Rho": [2100.0, 2300.0, 2650.0]})
CONVERTED_INTERFACE = 2000.0
CONVERTED_SOURCE = 1200.0                      # depth of the source (m)
CONVERTED_X = np.arange(100.0, 12000.1, 100.0)  # offsets of the receivers at the surface (m)
# Phases of the leg to the interface, along it and away from it
CONVERTED_WAVES = {"-".join(wave): wave for wave in
                   [(down, along, up) for along in ("P", "SV") for down in ("P", "SV")
                    for up in ("P", "SV")]}
CAKE_RADII_M = (1e9, 3e9, 1e10, 3e10, 1e11, 3e11, 1e12)
CAKE_RADIUS_M = 3e11       # radius of Table 3: the smallest largest error
STAGE_SPACINGS = (20.0, 10.0, 5.0, 2.5)  # grid spacings of PyKonal in stages (m)
STAGE_START_CELLS = 5      # radius around the source with exact starting times, in cells
STAGE_DEPTH_CELLS = 40     # depth of the grid below the interface; 20 or 80 give the same times
CONVERTED_FORMAT = "{:.1e}"  # errors of Table 3


def velocity_frame() -> pd.DataFrame:
    return pd.DataFrame({"Depth": DEPTHS, "Vp": VP, "Vs": VS, "Rho": RHO})


def section_points() -> np.ndarray:
    """(x, z) of the points, row by row in depth."""
    x, z = np.meshgrid(POINT_X, POINT_Z)
    return np.column_stack([x.ravel(), z.ravel()])


# --------------------------------------------------------------------------
# Exact reference
# --------------------------------------------------------------------------

def branch_times(x: float, z: float) -> list[float]:
    """Exact times of the direct wave and of the head wave along each interface.

    The source is at the surface, above every interface. A head wave along an
    interface exists only for a point above it, and only beyond its critical
    distance; otherwise its time is NaN.
    """
    times = [common.reference_direct(DEPTHS, VP, 0.0, z, x)]
    for row in range(1, len(DEPTHS)):
        depth = DEPTHS[row]
        if z < depth:
            legs = (common.legs_between(DEPTHS, VP, 0.0, depth)
                    + common.legs_between(DEPTHS, VP, z, depth))
            times.append(common.reference_head_wave(legs, VP[row], x))
        else:
            times.append(np.nan)
    return times


def _branch_chunk(chunk):
    return [branch_times(x, z) for x, z in chunk]


def exact_first_arrivals(points):
    """Exact first-arrival time and its branch: -1 direct, else the interface row."""
    parts = Parallel(n_jobs=-1, max_nbytes=None)(delayed(_branch_chunk)(chunk)
                                for chunk in np.array_split(points, 64))
    times = np.array([row for part in parts for row in part])
    first = np.nanargmin(times, axis=1)
    return times[np.arange(len(points)), first], np.where(first == 0, -1, first)


# --------------------------------------------------------------------------
# LayTracer
# --------------------------------------------------------------------------

def laytracer_receivers(points):
    return np.column_stack([points[:, 0], np.zeros(len(points)), points[:, 1]])


def laytracer_first_arrivals(points, tol=1e-4, n_jobs=1):
    receivers = laytracer_receivers(points)
    start = time.perf_counter()
    result = lt.trace_rays(np.zeros(3), receivers, velocity_frame(), tol=tol, n_jobs=n_jobs,
                           **LAYTRACER_KWARGS)
    return result.travel_times, np.asarray(result.branches), time.perf_counter() - start


def reference_arrays(exact, branch):
    """The exact reference and the masks of Table 1, as stored in the sample."""
    return {"exact_time": exact, "exact_branch": branch,
            "mask_direct": branch < 0, "mask_head": branch >= 0}


def laytracer_results(points, exact, branch):
    """LayTracer at each tolerance: the rows of Table 1, the largest error at the
    default tolerance, and the outputs of the first of the timed runs."""
    reference = reference_arrays(exact, branch)
    laytracer_first_arrivals(points)  # warm-up
    rows, outputs = [], {}
    for tol in TOLERANCES:
        runs = [laytracer_first_arrivals(points, tol) for _ in range(TIMING_REPEATS)]
        outputs[tol] = {"travel_times": runs[0][0], "branches": runs[0][1]}
        row = {"Offset tolerance tol (m)": f"{tol:g}"}
        for label, output, kind, ref, mask, fmt in TABLE_STATISTICS:
            value = check_pages.statistic(kind, outputs[tol][output], reference[ref],
                                          reference[mask] if mask else None)
            row[label] = fmt.format(value)
        row["Run time (ms)"] = f"{1e3 * np.median([r[2] for r in runs]):.1f}"
        rows.append(row)
    largest = float(np.max(np.abs(outputs[TOLERANCES[0]]["travel_times"] - exact)))
    return rows, largest, outputs


# --------------------------------------------------------------------------
# Grid eikonal solvers
# --------------------------------------------------------------------------

def grid_nodes(h):
    x = np.arange(-PAD, X_MAX + PAD + h / 2, h)
    z = np.arange(0.0, Z_MAX + h / 2, h)
    return x, z


def layer_velocity(z):
    """Velocity of the layer that contains depth z; an interface belongs to the layer below."""
    return VP[np.searchsorted(DEPTHS, z, side="right") - 1]


def point_indices(points, h):
    iz = np.rint(points[:, 1] / h).astype(int)
    ix = np.rint((points[:, 0] + PAD) / h).astype(int)
    x, z = grid_nodes(h)
    assert np.array_equal(x[ix], points[:, 0]) and np.array_equal(z[iz], points[:, 1])
    return iz, ix


def solve_fteikpy(h, sweeps=FTEIKPY_SWEEPS):
    """Fast sweeping; velocities in cells, the source is a point."""
    from fteikpy import Eikonal2D

    x, z = grid_nodes(h)
    centres = 0.5 * (z[1:] + z[:-1])
    velocity = np.tile(layer_velocity(centres)[:, None], (1, len(x) - 1))
    solver = Eikonal2D(velocity, gridsize=(h, h), origin=(0.0, -PAD))
    start = time.perf_counter()
    times = np.asarray(solver.solve((0.0, 0.0), nsweep=sweeps).grid)
    return times, time.perf_counter() - start


def solve_pykonal(h):
    """Fast marching; velocities at nodes, the source is one node."""
    import pykonal

    x, z = grid_nodes(h)
    solver = pykonal.EikonalSolver(coord_sys="cartesian")
    solver.velocity.min_coords = (-PAD, 0.0, 0.0)
    solver.velocity.node_intervals = (h, h, 1.0)
    solver.velocity.npts = (len(x), len(z), 1)
    solver.velocity.values = np.tile(layer_velocity(z)[None, :, None], (len(x), 1, 1))
    source = (int(round(PAD / h)), 0, 0)
    solver.traveltime.values[source] = 0.0
    solver.unknown[source] = False
    solver.trial.push(*source)
    start = time.perf_counter()
    solver.solve()
    elapsed = time.perf_counter() - start
    return np.asarray(solver.traveltime.values[:, :, 0]).T, elapsed


def solve_skfmm(h):
    """Second-order fast marching; velocities at nodes.

    The march starts from a circle of radius SKFMM_START_CELLS * h around the
    source, where the time is the radius over the velocity of the top layer.
    ``travel_time`` returns the time from the circle, positive on both sides.
    """
    import skfmm

    x, z = grid_nodes(h)
    zz, xx = np.meshgrid(z, x, indexing="ij")
    radius = SKFMM_START_CELLS * h
    phi = np.hypot(xx, zz) - radius
    speed = np.tile(layer_velocity(z)[:, None], (1, len(x)))
    start = time.perf_counter()
    from_circle = np.asarray(skfmm.travel_time(phi, speed, dx=h))
    elapsed = time.perf_counter() - start
    return radius / VP[0] + np.where(phi < 0, -1.0, 1.0) * from_circle, elapsed


SOLVE = {"fteikpy": solve_fteikpy, "PyKonal": solve_pykonal, "scikit-fmm": solve_skfmm}


def run_solvers(points, exact):
    solve_fteikpy(50.0)  # compile the Numba functions of fteikpy
    rows, maps = [], {}
    for series, spacings in (("on grid lines", ON_GRID_LINES), ("inside cells", INSIDE_CELLS)):
        for h in spacings:
            iz, ix = point_indices(points, h)
            for name in SOLVERS:
                grid, elapsed = SOLVE[name](h)
                error = grid[iz, ix] - exact
                rows.append({"solver": name, "interfaces": series, "h": h, "nodes": grid.size,
                             "elapsed": elapsed, "largest": np.max(np.abs(error)),
                             "rms": np.sqrt(np.mean(error ** 2)), "mean": np.mean(error)})
                if h == MAP_SPACINGS[series]:
                    maps[(name, series)] = error
                print(f"{name:10s} {series:13s} h = {h:6.3f} m: {elapsed:6.2f} s, "
                      f"largest error {1e3 * rows[-1]['largest']:.3f} ms", flush=True)
    return pd.DataFrame(rows), maps


def sweep_check(h=12.5):
    """Largest change of the fteikpy times with one more sweep."""
    two, _ = solve_fteikpy(h, FTEIKPY_SWEEPS)
    three, _ = solve_fteikpy(h, FTEIKPY_SWEEPS + 1)
    return float(np.max(np.abs(three - two)))


# --------------------------------------------------------------------------
# Converted head waves
# --------------------------------------------------------------------------

def converted_velocities(phase):
    return CONVERTED_MODEL["Vp" if phase == "P" else "Vs"].to_numpy()


def converted_reference() -> dict:
    """Critical distance and exact times at the receivers of each wave, NaN closer than it."""
    depths = CONVERTED_MODEL["Depth"].to_numpy()
    out = {}
    for name, (down, along, up) in CONVERTED_WAVES.items():
        legs = (common.legs_between(depths, converted_velocities(down), CONVERTED_SOURCE,
                                    CONVERTED_INTERFACE)
                + common.legs_between(depths, converted_velocities(up), 0.0, CONVERTED_INTERFACE))
        v_along = float(converted_velocities(along)[-1])
        out[name] = {
            "critical": sum(h * v / np.sqrt(v_along ** 2 - v ** 2) for h, v in legs),
            "time": np.array([common.reference_head_wave(legs, v_along, x)
                              for x in CONVERTED_X])}
    return out


def converted_receivers():
    zeros = np.zeros_like(CONVERTED_X)
    return np.column_stack([CONVERTED_X, zeros, zeros])


def converted_itinerary(wave) -> dict:
    down, along, up = wave
    return {"source_phase": down, "interactions": [[CONVERTED_INTERFACE, "head", up, along]]}


def laytracer_converted() -> dict:
    """Times of LayTracer at the receivers of each wave."""
    out = {}
    for name, wave in CONVERTED_WAVES.items():
        spec = converted_itinerary(wave)
        itinerary = lt.RayItinerary(spec["source_phase"],
                                    [lt.Interaction(*step) for step in spec["interactions"]])
        out[name] = lt.trace_rays([0.0, 0.0, CONVERTED_SOURCE], converted_receivers(),
                                  CONVERTED_MODEL, itinerary=itinerary,
                                  requested={"travel_times"}, verbose=False).travel_times
    return out


def cake_head_wave(wave):
    """Phase name of cake and the depths where it starts and stops; None without a name.

    In cake, the wave along the interface has the phase that meets it. The waves P-SV-SV and
    SV-P-P are therefore traced from the receiver to the source, and P-SV-P and SV-P-SV have
    no phase name.
    """
    down, along, up = wave
    if along == down:
        first, last, ends = down, up, (CONVERTED_SOURCE, 0.0)
    elif along == up:
        first, last, ends = up, down, (0.0, CONVERTED_SOURCE)
    else:
        return None
    return (f"{first[0]}v_{CONVERTED_INTERFACE / 1000:g}{last[0].lower()}", *ends)


def cake_converted(radius, folder) -> dict:
    """Times of cake at the receivers of each wave with a phase name."""
    path = dw.write_nd(CONVERTED_MODEL, Path(folder) / "converted.nd")
    cake, cake_model = dw.load_cake(path, radius)
    out = {}
    for name, wave in CONVERTED_WAVES.items():
        named = cake_head_wave(wave)
        if named is not None:
            phase, z_start, z_stop = named
            out[name] = dw.cake_pair(cake_model, cake.PhaseDef(phase), radius, z_start, z_stop,
                                     CONVERTED_X)[:, 0]
    return out


def pykonal_march(velocity, h, starts):
    """Fast marching from the nodes (ix, iz) with given times; velocities at the nodes."""
    import pykonal

    solver = pykonal.EikonalSolver(coord_sys="cartesian")
    solver.velocity.min_coords = (0.0, 0.0, 0.0)
    solver.velocity.node_intervals = (h, h, 1.0)
    solver.velocity.npts = (*velocity.shape, 1)
    solver.velocity.values = velocity[:, :, None]
    for ix, iz, start_time in starts:
        solver.traveltime.values[ix, iz, 0] = start_time
        solver.unknown[ix, iz, 0] = False
        solver.trial.push(ix, iz, 0)
    solver.solve()
    return np.asarray(solver.traveltime.values[:, :, 0])


def pykonal_converted(wave, h):
    """Times of a wave at the receivers from three marches of PyKonal, each with the
    velocities of one phase: from the source to the interface, in the layer below it, and
    from the interface to the surface. The first march starts from exact times near the
    source, and each other one from the times of the march before it at the interface."""
    down, along, up = wave
    x = np.arange(-PAD, CONVERTED_X[-1] + PAD + h / 2, h)
    z = np.arange(0.0, CONVERTED_INTERFACE + h / 2, h)
    split = CONVERTED_MODEL["Depth"][1]

    def above(phase):
        v = converted_velocities(phase)
        return np.tile(np.where(z < split, v[0], v[1]), (len(x), 1))

    distance = np.hypot(x[:, None], z - CONVERTED_SOURCE)
    near = np.argwhere(distance <= STAGE_START_CELLS * h)
    v_source = converted_velocities(down)[1]
    times = pykonal_march(above(down), h, [(i, k, distance[i, k] / v_source)
                                           for i, k in near])[:, -1]
    below = np.full((len(x), STAGE_DEPTH_CELLS + 1), converted_velocities(along)[-1])
    times = pykonal_march(below, h, [(i, 0, t) for i, t in enumerate(times)])[:, 0]
    times = pykonal_march(above(up), h, [(i, len(z) - 1, t) for i, t in enumerate(times)])[:, 0]
    return times[np.rint((CONVERTED_X + PAD) / h).astype(int)]


def converted_error(times, exact) -> float:
    """Largest error beyond the critical distance."""
    return check_pages.statistic("largest_error", times, exact, np.isfinite(exact))


def run_converted_solvers(reference) -> pd.DataFrame:
    """cake and PyKonal at all settings: the largest error of each wave beyond its critical
    distance and the number of receivers with a time. PyKonal has one at every receiver: closer
    than the critical distance, it is the time of a reflection."""
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for radius in CAKE_RADII_M:
            for name, times in cake_converted(radius, folder).items():
                rows.append({"solver": "cake", "setting": radius, "wave": name,
                             "receivers": int(np.isfinite(times).sum()),
                             "largest": converted_error(times, reference[name]["time"])})
    tasks = [(name, h) for h in STAGE_SPACINGS[::-1] for name in CONVERTED_WAVES]
    done = Parallel(n_jobs=-1)(delayed(pykonal_converted)(CONVERTED_WAVES[name], h)
                               for name, h in tasks)
    for (name, h), times in zip(tasks, done):
        rows.append({"solver": "PyKonal", "setting": h, "wave": name,
                     "receivers": int(np.isfinite(times).sum()),
                     "largest": converted_error(times, reference[name]["time"])})
    summary = pd.DataFrame(rows)
    for (solver, setting), part in summary.groupby(["solver", "setting"]):
        print(f"{solver:10s} {setting:g} m, {len(part)} converted head waves: largest error "
              f"{part.largest.max():.2e} s", flush=True)
    return summary


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _section_axes(ax):
    for depth in DEPTHS[1:]:
        ax.axhline(depth / 1000, color="0.25", linewidth=0.8, linestyle="--")
    ax.plot(0.0, 0.0, marker="*", color="k", markersize=12, clip_on=False, zorder=5)
    ax.set_xlim(0.0, X_MAX / 1000)
    ax.set_ylim(POINT_Z[-1] / 1000 + 0.075, 0.0)
    ax.set_ylabel("Depth (km)")


def branch_map():
    """First branch and time of LayTracer at the centres of BRANCH_STEP cells."""
    x = np.arange(BRANCH_STEP / 2, X_MAX, BRANCH_STEP)
    z = np.arange(BRANCH_STEP / 2, POINT_Z[-1] + 75.0, BRANCH_STEP)
    xx, zz = np.meshgrid(x, z)
    times, branches, _ = laytracer_first_arrivals(np.column_stack([xx.ravel(), zz.ravel()]))
    index = np.where(branches < 0, 0, branches).reshape(xx.shape)
    return x, z, index, times.reshape(xx.shape)


def figure_first_arrivals(bmap, path):
    x, z, index, times = bmap
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.imshow(index, cmap=ListedColormap(BRANCH_COLORS), vmin=-0.5, vmax=3.5, alpha=0.45,
              extent=(0.0, x[-1] / 1000 + BRANCH_STEP / 2000, z[-1] / 1000 + BRANCH_STEP / 2000,
                      0.0), aspect="auto", interpolation="nearest")
    lines = ax.contour(x / 1000, z / 1000, times, levels=np.arange(0.5, 4.1, 0.5),
                       colors="k", linewidths=0.6)
    ax.clabel(lines, fmt="%.1f s", fontsize=8)
    _section_axes(ax)
    ax.set_xlabel("Offset (km)")
    handles = [Patch(facecolor=c, alpha=0.45, label=n) for c, n in zip(BRANCH_COLORS, BRANCH_NAMES)]
    handles.append(Line2D([], [], color="0.25", linestyle="--", linewidth=0.8, label="Interface"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1),
               frameon=False)
    fig.savefig(path)
    plt.close(fig)


def figure_error_maps(maps, bmap, path, limit_ms=2.0):
    x, z, index, _ = bmap
    fig, axes = plt.subplots(3, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    edges_x = np.append(POINT_X - 75.0, POINT_X[-1] + 75.0) / 1000
    edges_z = np.append(POINT_Z - 75.0, POINT_Z[-1] + 75.0) / 1000
    for col, (series, h) in enumerate(MAP_SPACINGS.items()):
        for row, name in enumerate(SOLVERS):
            letter = "abcdef"[2 * row + col]
            ax = axes[row, col]
            error = 1e3 * maps[(name, series)].reshape(len(POINT_Z), len(POINT_X))
            image = ax.pcolormesh(edges_x, edges_z, error, cmap=cm.vik, vmin=-limit_ms,
                                  vmax=limit_ms, shading="flat")
            ax.contour(x / 1000, z / 1000, index, levels=[0.5, 1.5, 2.5], colors="k",
                       linewidths=0.6, linestyles=":")
            _section_axes(ax)
            if col == 1:
                ax.set_ylabel("")
            ax.set_title(f"({letter}) {name}, h = {h:g} m, interfaces {series}", loc="left",
                         pad=8)
    for ax in axes[-1]:
        ax.set_xlabel("Offset (km)")
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", fraction=0.04, pad=0.08,
                       extend="both")
    bar.set_label("Solver time minus exact time (ms)")
    fig.savefig(path)
    plt.close(fig)


def figure_convergence(summary, laytracer_largest, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharex=True)
    for ax, column, title in ((axes[0], "largest", "Largest error"),
                              (axes[1], "rms", "Root-mean-square error")):
        for name in SOLVERS:
            color, marker = SOLVER_STYLE[name]
            for series, style, face in (("on grid lines", "-", color), ("inside cells", "--", "white")):
                part = summary[(summary.solver == name) & (summary.interfaces == series)]
                ax.loglog(part.h, 1e3 * part[column], linestyle=style, color=color, marker=marker,
                          markerfacecolor=face, markersize=6)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Grid spacing h (m)")
        ax.set_xticks([3, 5, 10, 20, 50])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.3, which="both")
        ax.set_ylabel("Error (ms)")
    axes[0].axhline(1e3 * laytracer_largest, color="0.3", linestyle=":", linewidth=1.2)
    handles = [Line2D([], [], color=SOLVER_STYLE[n][0], marker=SOLVER_STYLE[n][1], label=n)
               for n in SOLVERS]
    handles += [Line2D([], [], color="0.4", linestyle="-", marker="o", label="Interfaces on grid lines"),
                Line2D([], [], color="0.4", linestyle="--", marker="o", markerfacecolor="white",
                       label="Interfaces inside cells"),
                Line2D([], [], color="0.3", linestyle=":", label="LayTracer, largest error")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14),
               frameon=False)
    fig.savefig(path)
    plt.close(fig)


def figure_converted(reference, laytracer, summary, path):
    """Figure 4: the times of the converted head waves, and the errors of cake and PyKonal."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), width_ratios=(1.25, 1, 1))
    fig.subplots_adjust(wspace=0.38)
    axes[2].sharey(axes[1])
    handles = []
    # one column of the legend for each pair of legs, one row for each phase along the interface
    for i, (down, up) in enumerate([("P", "P"), ("P", "SV"), ("SV", "P"), ("SV", "SV")]):
        for along, line in (("P", "-"), ("SV", "--")):
            name = f"{down}-{along}-{up}"
            style = {"color": f"C{i}", "linestyle": line, "marker": "o", "markersize": 5,
                     "markerfacecolor": f"C{i}" if along == "P" else "white"}
            handles.append(Line2D([], [], label=name, **style))
            beyond, critical = np.isfinite(laytracer[name]), reference[name]["critical"]
            x, times = CONVERTED_X[beyond], laytracer[name][beyond]
            start = times[0] - (x[0] - critical) / converted_velocities(along)[-1]
            axes[0].plot(np.append(critical, x) / 1000, np.append(start, times), markevery=[0],
                         **style)
            for ax, solver in zip(axes[1:], ("cake", "PyKonal")):
                part = summary[(summary.solver == solver) & (summary.wave == name)]
                ax.loglog(part.setting, part.largest, **style)
    axes[0].set(xlim=(0.0, CONVERTED_X[-1] / 1000), ylim=(0.0, None), xlabel="Offset (km)",
                ylabel="Travel time (s)")
    axes[0].set_title("(a) Head waves along 2000 m", loc="left")
    axes[1].set(xlabel="Radius R of the sphere (m)", ylabel="Largest error (s)")
    axes[1].set_title("(b) cake", loc="left")
    axes[2].set_xlabel("Grid spacing h (m)")
    axes[2].set_title("(c) PyKonal in three marches", loc="left")
    axes[2].set_xticks(STAGE_SPACINGS)
    axes[2].xaxis.set_major_formatter(FormatStrFormatter("%g"))
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.18),
               frameon=False)
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def write_converted_table(out, reference, laytracer, summary):
    """Table 3."""
    best = {solver: summary[(summary.solver == solver) & (summary.setting == setting)]
            .set_index("wave") for solver, setting in (("cake", CAKE_RADIUS_M),
                                                       ("PyKonal", min(STAGE_SPACINGS)))}
    rows = []
    for name in CONVERTED_WAVES:
        exact, in_cake = reference[name]["time"], name in best["cake"].index
        rows.append({
            "Wave": name,
            "Critical distance (m)": f"{reference[name]['critical']:.1f}",
            "Receivers beyond it": f"{np.isfinite(exact).sum()}",
            "Receivers, LayTracer": f"{np.isfinite(laytracer[name]).sum()}",
            "Receivers, cake": f"{best['cake'].receivers[name]}" if in_cake else "no phase name",
            "Largest error, LayTracer (s)":
                CONVERTED_FORMAT.format(converted_error(laytracer[name], exact)),
            "Largest error, cake (s)":
                CONVERTED_FORMAT.format(best["cake"].largest[name]) if in_cake else "",
            "Largest error, PyKonal (s)":
                CONVERTED_FORMAT.format(best["PyKonal"].largest[name])})
    pd.DataFrame(rows).to_csv(out / "converted.csv", index=False)


def write_tables(out, summary, laytracer_rows, info, rerun=None):
    """Tables 1, 2 and 4 and run.json. ``info`` describes the full run. A LayTracer-only
    rerun, described by ``rerun``, keeps Table 2 and adds a row to Table 4."""
    pd.DataFrame(laytracer_rows).to_csv(out / "laytracer.csv", index=False)
    if rerun is None:
        write_solver_table(out, summary)
    info = dict(info)
    info.pop("laytracer_rerun", None)
    versions = info.pop("versions")
    rows = [("Date", info["date"]),
            ("LayTracer commit", info["laytracer_commit"]
             + (" (modified)" if info["laytracer_modified"] else ""))]
    if rerun is not None:
        # Name what the rerun ran with when it is not what the run above ran with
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
                     + ": Table 1 and the LayTracer results of Figures 1 to 4 and of Table 3 "
                       "were computed again; the other results are from the run above"))
    rows += [("Python", info["python"]), ("Platform", info["platform"]),
             ("Processor", info["processor"])]
    rows += list(versions.items())
    sweeps = (f"{FTEIKPY_SWEEPS}; a third sweep gives the same times" if info["sweep_change"] == 0
              else f"{FTEIKPY_SWEEPS}; a third sweep changes the times by at most "
                   f"{info['sweep_change']:.1e} s")
    rows += [("Threads", "1"), ("Seed", "none: the comparison has no random numbers"),
             ("fteikpy sweeps", sweeps),
             ("scikit-fmm start", f"circle of radius {SKFMM_START_CELLS} h around the source"),
             ("Command", info["command"])]
    pd.DataFrame(rows, columns=["Item", "Value"]).to_csv(out / "run.csv", index=False)
    run = {**info, "versions": versions}
    if rerun is not None:
        run["laytracer_rerun"] = rerun
    common.write_json(run, out / "run.json")


def write_solver_table(out, summary):
    """Table 2."""
    table = pd.DataFrame({
        "Solver": summary.solver,
        "Interfaces": summary.interfaces,
        "h (m)": summary.h.map(lambda v: f"{v:g}"),
        "Nodes": summary.nodes.map(lambda v: f"{v:,}"),
        "Run time (s)": summary.elapsed.map(lambda v: f"{v:.2f}"),
        "Largest error (ms)": (1e3 * summary.largest).map(lambda v: f"{v:.3f}"),
        "RMS error (ms)": (1e3 * summary.rms).map(lambda v: f"{v:.3f}"),
        "Mean error (ms)": (1e3 * summary["mean"]).map(lambda v: f"{v:+.3f}"),
    })
    table.to_csv(out / "solvers.csv", index=False)


# --------------------------------------------------------------------------
# Stored results: the sample of the check and the solver results
# --------------------------------------------------------------------------

def write_sample(out, points, exact, branch, outputs, converted, converted_times, info):
    """check.npz: the LayTracer calls of Tables 1 and 3, their outputs, and the exact
    reference."""
    arrays = {"receivers": laytracer_receivers(points), **reference_arrays(exact, branch)}
    rounding = 1e-12 * float(np.nanmax(exact))
    model = velocity_frame()
    calls, statistics = [], []
    for tol in TOLERANCES:
        name = f"tol_{tol:g}"
        converged = tol == min(TOLERANCES)
        kwargs = {**LAYTRACER_KWARGS, "requested": sorted(LAYTRACER_KWARGS["requested"]),
                  "tol": tol, "n_jobs": 1}
        time_rule = {"rtol": 1e-12, "atol": rounding} if converged else {"values": False}
        calls.append({"name": name, "function": "trace_rays", "model": "model",
                      "source": [0.0, 0.0, 0.0], "receivers": "receivers", "kwargs": kwargs,
                      "outputs": {"travel_times": time_rule, "branches": {"exact": True}}})
        for output, values in outputs[tol].items():
            arrays[f"{name}__{output}"] = values
        for label, output, kind, ref, mask, fmt in TABLE_STATISTICS:
            value = check_pages.statistic(kind, outputs[tol][output], arrays[ref],
                                          arrays[mask] if mask else None)
            statistics.append({"label": f"Table 1, tol = {tol:g} m, {label}", "kind": kind,
                               "call": name, "output": output, "reference": ref, "mask": mask,
                               "format": fmt, "value": value, "printed": fmt.format(value),
                               "floor": rounding if kind == "largest_error" else None})
    arrays["converted_receivers"] = converted_receivers()
    for name, wave in CONVERTED_WAVES.items():
        reference, times = converted[name]["time"], converted_times[name]
        floor = 1e-12 * float(np.nanmax(reference))
        arrays.update({f"{name}_time": reference, f"{name}_mask": np.isfinite(reference),
                       f"{name}__travel_times": times})
        calls.append({"name": name, "function": "trace_rays", "model": "converted",
                      "source": [0.0, 0.0, CONVERTED_SOURCE], "receivers": "converted_receivers",
                      "kwargs": {"itinerary": converted_itinerary(wave),
                                 "requested": ["travel_times"], "verbose": False},
                      "outputs": {"travel_times": {"rtol": 1e-12, "atol": floor}}})
        value = converted_error(times, reference)
        statistics.append({"label": f"Table 3, {name}, Largest error, LayTracer (s)",
                           "kind": "largest_error", "call": name, "output": "travel_times",
                           "reference": f"{name}_time", "mask": f"{name}_mask",
                           "format": CONVERTED_FORMAT, "value": value,
                           "printed": CONVERTED_FORMAT.format(value), "floor": floor})
    check_pages.save_sample(
        out / check_pages.SAMPLE_FILE, calls=calls, statistics=statistics, arrays=arrays,
        models={key: {column: frame[column].tolist() for column in frame.columns}
                for key, frame in (("model", model), ("converted", CONVERTED_MODEL))},
        info={key: info[key] for key in ("date", "laytracer_commit", "laytracer_modified",
                                         "command")})


def write_stored(out, summary, maps, converted_summary, info):
    """stored.npz: the solver errors of a full run, for a LayTracer-only rerun. Their run
    times are not stored: a rerun keeps Table 2."""
    keys = [list(key) for key in maps]
    records = json.dumps(summary.drop(columns="elapsed").to_dict(orient="records"),
                         default=lambda value: value.item())
    about = {"date": info["date"], "laytracer_commit": info["laytracer_commit"],
             "versions": {name: info["versions"].get(name) for name in SOLVER_PACKAGES}}
    np.savez_compressed(out / STORED_FILE, info=np.array(json.dumps(about)),
                        summary=np.array(records), map_keys=np.array(json.dumps(keys)),
                        converted=np.array(common.records_json(converted_summary)),
                        **{f"map_{i}": maps[tuple(key)] for i, key in enumerate(keys)})


def load_stored(out, points, converted):
    """The exact reference, the solver errors and the run information of the last full run."""
    with np.load(out / check_pages.SAMPLE_FILE, allow_pickle=False) as data:
        if not np.array_equal(data["receivers"], laytracer_receivers(points)):
            raise SystemExit("The points of the page changed: run the full script.")
        if not all(np.array_equal(data[f"{name}_time"], values["time"], equal_nan=True)
                   for name, values in converted.items()):
            raise SystemExit("The converted head waves changed: run the full script.")
        exact, branch = data["exact_time"], data["exact_branch"]
    with np.load(out / STORED_FILE, allow_pickle=False) as data:
        summary = pd.DataFrame(json.loads(str(data["summary"])))
        keys = json.loads(str(data["map_keys"]))
        maps = {tuple(key): data[f"map_{i}"] for i, key in enumerate(keys)}
        converted_summary = pd.DataFrame(json.loads(str(data["converted"])))
    full_run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    return exact, branch, summary, maps, converted_summary, full_run


def main():
    parser = argparse.ArgumentParser(description="Compute the results of the page on head "
                                                 "waves and first arrivals.")
    parser.add_argument("--laytracer-only", action="store_true",
                        help="recompute only the LayTracer results, and reuse the stored exact "
                             "reference and solver results")
    args = parser.parse_args()
    common.configure_matplotlib()
    out = common.output_dir(PAGE)
    points = section_points()
    converted = converted_reference()

    if args.laytracer_only:
        exact, branch, summary, maps, converted_summary, full_run = load_stored(out, points,
                                                                                converted)
        print(f"Stored results of the full run of {full_run['date']}", flush=True)
    else:
        exact, branch = exact_first_arrivals(points)
        print(f"Exact reference at {len(points)} points", flush=True)

    laytracer_rows, laytracer_largest, outputs = laytracer_results(points, exact, branch)
    print(laytracer_rows, flush=True)
    converted_times = laytracer_converted()

    if not args.laytracer_only:
        summary, maps = run_solvers(points, exact)
        converted_summary = run_converted_solvers(converted)
    bmap = branch_map()
    figure_first_arrivals(bmap, out / "first_arrivals.png")
    figure_error_maps(maps, bmap, out / "error_maps.png")
    figure_convergence(summary, laytracer_largest, out / "convergence.png")
    figure_converted(converted, converted_times, converted_summary, out / "converted.png")
    write_converted_table(out, converted, converted_times, converted_summary)

    if args.laytracer_only:
        rerun = common.run_information([p for p in PACKAGES if p not in SOLVER_PACKAGES])
        write_tables(out, summary, laytracer_rows, full_run, rerun)
        write_sample(out, points, exact, branch, outputs, converted, converted_times, rerun)
    else:
        info = common.run_information(PACKAGES, points=len(points), sweep_change=sweep_check())
        write_stored(out, summary, maps, converted_summary, info)
        write_tables(out, summary, laytracer_rows, info)
        write_sample(out, points, exact, branch, outputs, converted, converted_times, info)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
