"""First arrivals in layers with velocity gradients: exact times, LayTracer and grid solvers.

Five models from the gallery examples have layers in which the velocity
increases linearly with depth. The script computes the first-arrival time of
the P wave at the points of a vertical section of each model:

- exactly, in mpmath at 40 significant digits (``common.first_arrivals``): the
  earliest of all rays of the direct wave and all paths along interfaces;
- with the first-arrival mode of LayTracer;
- with three grid eikonal solvers, fteikpy, PyKonal and scikit-fmm, at several
  grid spacings.

Run it from the repository root, in the environment of ``environment.yml``::

    python comparisons/gradient_first_arrivals.py

It writes the figures and tables of the page ``gradient_first_arrivals.rst``
into ``docs/source/comparisons/gradient_first_arrivals/``. It also writes the
sample of the check (``check.npz``, see ``check_pages.py``), with the exact
reference, and the stored results of the solvers (``stored.npz``).

After a change of LayTracer, a fast rerun recomputes only the LayTracer
results, the figures and the tables. It reuses the stored exact reference and
solver results, so it does not need the solvers::

    python comparisons/gradient_first_arrivals.py --laytracer-only
"""

from __future__ import annotations

import common

common.one_thread()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from cmcrameri import cm  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402

import check_pages  # noqa: E402
import laytracer as lt  # noqa: E402

PAGE = "gradient_first_arrivals"
STORED_FILE = "stored.npz"   # solver errors and error maps of the last full run
TOLERANCES = (1e-4, 1e-9)    # offset tolerances of LayTracer (m): the default and a tight one
TIMING_REPEATS = 50
FTEIKPY_SWEEPS = 2
SKFMM_START_CELLS = 5        # radius of the starting circle of scikit-fmm, in cells
EXCLUDED_CELLS = 6           # points closer to the source are left out, in coarsest cells
PAD_CELLS = 6                # grid columns beyond both ends of the section, in coarsest cells
MAP_POINTS = (261, 101)      # points of the map of the first branch, along x and z
SOLVERS = ("fteikpy", "PyKonal", "scikit-fmm")
SOLVER_STYLE = {"fteikpy": ("C0", "o"), "PyKonal": ("C1", "s"), "scikit-fmm": ("C2", "^")}
PACKAGES = ("numpy", "scipy", "pandas", "mpmath", "joblib", "fteikpy", "pykonal",
            "scikit-fmm", "matplotlib", "cmcrameri")
SOLVER_PACKAGES = ("fteikpy", "pykonal", "scikit-fmm")
LAYTRACER_REQUESTED = ("branches", "travel_times", "turning_layers")
# Statistics of Table 2: column, LayTracer output, kind (check_pages.statistic),
# reference and mask (keys of the sample without the model key), format.
TABLE_STATISTICS = (
    ("Largest error, no turning point (s)", "travel_times", "largest_error", "exact_time",
     "mask_straight", "{:.1e}"),
    ("Largest error, turning rays (s)", "travel_times", "largest_error", "exact_time",
     "mask_turning", "{:.1e}"),
    ("Largest error, waves along interfaces (s)", "travel_times", "largest_error", "exact_time",
     "mask_interface", "{:.1e}"),
    ("Points with another first branch", "branches", "count_different", "exact_branch", None,
     "{:d}"),
    ("Points with another turning layer", "turning_layers", "count_different", "exact_layer",
     None, "{:d}"),
)


def _frame(depth, vp, gradient) -> pd.DataFrame:
    depth, vp, gradient = (np.asarray(a, dtype=float) for a in (depth, vp, gradient))
    return pd.DataFrame({"Depth": depth, "Vp": vp, "Vs": vp / 1.732, "Rho": 2500.0,
                         "dVp_dz": gradient, "dVs_dz": gradient / 1.732})


def models() -> dict:
    """The models, with their points, grids and plot settings (m, m/s, 1/s, s)."""
    tops = np.array([0.0, 30e3, 70e3])
    g3 = np.array([0.1, 0.04, 0.01])
    depth5 = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
    a5 = np.array([4.0, 0.0, 1.0, 0.0, 1.5, 0.0])
    b5 = np.array([1800.0, 2400.0, 2400.0, 2700.0, 2250.0, 2000.0])
    sediment = _frame([0.0, 2000.0], [1800.0, 4500.0], [0.9, 0.0])
    common_grid = {"spacings": (20.0, 10.0, 5.0, 2.5), "dip": None}
    return {
        "model_iii": {"title": "Model III", "example": "02",
                      "frame": _frame(tops, g3 * tops + np.array([2000.0, 4000.0, 6100.0]), g3),
                      "source_depth": 100e3, "x": np.arange(4e3, 300e3 + 1.0, 4e3),
                      "z": np.arange(0.0, 128e3 + 1.0, 4e3), "z_max": 140e3,
                      "spacings": (2000.0, 1000.0, 500.0, 250.0, 125.0), "dip": None,
                      "contours": 5.0},
        "five_layers": {"title": "Five layers", "example": "07",
                        "frame": _frame(depth5, a5 * depth5 + b5, a5), "source_depth": 10.0,
                        "x": np.arange(25.0, 2601.0, 25.0), "z": np.arange(0.0, 596.0, 35.0),
                        "z_max": 630.0, "spacings": (5.0, 2.5, 1.25, 0.625), "dip": None,
                        "contours": 0.1},
        "transition_zone": {"title": "Transition zone", "example": "07",
                            "frame": _frame([0.0, 1000.0, 1100.0], [2000.0, 2300.0, 2600.0],
                                            [0.3, 3.0, 0.3]),
                            "source_depth": 100.0, "x": np.arange(100.0, 8001.0, 100.0),
                            "z": np.arange(0.0, 1441.0, 60.0), "z_max": 2100.0,
                            "contours": 0.5, **common_grid},
        "sediment": {"title": "Sediment layer", "example": "06", "frame": sediment,
                     "source_depth": 1500.0, "x": np.arange(100.0, 6001.0, 100.0),
                     "z": np.arange(0.0, 2461.0, 60.0), "z_max": 2540.0, "contours": 0.25,
                     **common_grid},
        "dipping_sediment": {"title": "Dipping sediment layer", "example": "06",
                             "frame": sediment, "source_depth": 1500.0,
                             "x": np.arange(100.0, 6001.0, 100.0),
                             "z": np.arange(0.0, 2461.0, 60.0), "z_max": 2540.0,
                             "contours": 0.25, "spacings": common_grid["spacings"],
                             "dip": {"angle": 10.0, "azimuth": 180.0, "origin": [0.0, 0.0]}},
    }


def section_points(model) -> np.ndarray:
    """(x, z) of the points, row by row in depth, without the points next to the source."""
    x, z = np.meshgrid(model["x"], model["z"])
    points = np.column_stack([x.ravel(), z.ravel()])
    distance = np.hypot(points[:, 0], points[:, 1] - model["source_depth"])
    return points[distance > EXCLUDED_CELLS * max(model["spacings"])]


def layer_frame(model):
    """Unit vectors along the layers and normal to them ((x, z) parts, in the plane y = 0),
    and the reference model along the normal. The origin of the dip is (0, 0)."""
    dip = model["dip"]
    if dip is None:
        return (np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                common.GradientModel.from_frame(model["frame"]))
    assert dip["origin"] == [0.0, 0.0] and dip["azimuth"] in (0.0, 180.0)
    angle, azimuth = np.radians(dip["angle"]), np.radians(dip["azimuth"])
    along = np.array([np.cos(angle) * np.cos(azimuth), np.sin(angle)])
    normal = np.array([-np.sin(angle) * np.cos(azimuth), np.cos(angle)])
    return along, normal, common.GradientModel.from_frame(model["frame"], np.cos(angle))


def velocity_at(model, x, z):
    """P velocity at the points (x, z); an interface belongs to the layer below."""
    _, normal, reference = layer_frame(model)
    return reference.velocity_at(x * normal[0] + z * normal[1])


# --------------------------------------------------------------------------
# Exact reference
# --------------------------------------------------------------------------

def _reference_rows(reference, z_source, tasks):
    return [common.first_arrivals(reference, z_source, z, offsets) for z, offsets in tasks]


def exact_first_arrivals(model, points) -> dict:
    """Exact time, branch and turning layer at each point (common.first_arrivals), and
    the time from the first arrival to the earliest path of another branch."""
    along, normal, reference = layer_frame(model)
    source = np.array([0.0, model["source_depth"]])
    offsets = np.abs((points - source) @ along)
    depths = points @ normal
    unique, inverse = np.unique(depths, return_inverse=True)
    tasks = [(float(z), offsets[inverse == i]) for i, z in enumerate(unique)]
    chunks = [list(range(len(tasks)))[i::64] for i in range(64)]
    parts = Parallel(n_jobs=-1, max_nbytes=None)(
        delayed(_reference_rows)(reference, float(source @ normal), [tasks[i] for i in chunk])
        for chunk in chunks)
    columns = np.full((len(points), 5), np.nan)
    for chunk, part in zip(chunks, parts):
        for i, result in zip(chunk, part):
            columns[inverse == i] = np.column_stack(result)
    if np.isnan(columns[:, 0]).any():
        raise RuntimeError("The reference has no path at some points.")
    branch, layer = columns[:, 1].astype(int), columns[:, 2].astype(int)
    return {"exact_time": columns[:, 0], "exact_branch": branch, "exact_layer": layer,
            "mask_straight": (branch < 0) & (layer < 0), "mask_turning": layer >= 0,
            "mask_interface": branch >= 0, "gap": columns[:, 4]}


# --------------------------------------------------------------------------
# LayTracer
# --------------------------------------------------------------------------

def laytracer_receivers(points):
    return np.column_stack([points[:, 0], np.zeros(len(points)), points[:, 1]])


def laytracer_kwargs(model, tol, n_jobs=1, requested=LAYTRACER_REQUESTED) -> dict:
    kwargs = {"first_arrival": True, "requested": set(requested), "verbose": False,
              "tol": tol, "n_jobs": n_jobs}
    if model["dip"] is not None:
        dip = model["dip"]
        kwargs["dip"] = lt.LayerDip(angle=dip["angle"], azimuth=dip["azimuth"],
                                    origin=tuple(dip["origin"]))
    return kwargs


def laytracer_first_arrivals(model, points, tol=1e-4, n_jobs=1,
                             requested=LAYTRACER_REQUESTED):
    start = time.perf_counter()
    result = lt.trace_rays(np.array([0.0, 0.0, model["source_depth"]]),
                           laytracer_receivers(points), model["frame"],
                           **laytracer_kwargs(model, tol, n_jobs, requested))
    return result, time.perf_counter() - start


def laytracer_results(model, points, reference):
    """LayTracer at each tolerance: the rows of Table 2, the largest error at the default
    tolerance, and the outputs of the first of the timed runs."""
    laytracer_first_arrivals(model, points)  # warm-up
    rows, outputs = [], {}
    for tol in TOLERANCES:
        runs = [laytracer_first_arrivals(model, points, tol) for _ in range(TIMING_REPEATS)]
        outputs[tol] = {name: np.asarray(getattr(runs[0][0], name))
                        for name in LAYTRACER_REQUESTED}
        row = {"Model": model["title"], "Offset tolerance tol (m)": f"{tol:g}"}
        for label, output, kind, ref, mask, fmt in TABLE_STATISTICS:
            if mask is not None and not reference[mask].any():
                row[label] = ""
                continue
            value = check_pages.statistic(kind, outputs[tol][output], reference[ref],
                                          reference[mask] if mask else None)
            row[label] = fmt.format(value)
        row["Run time (ms)"] = f"{1e3 * np.median([run[1] for run in runs]):.1f}"
        rows.append(row)
    largest = float(np.max(np.abs(outputs[TOLERANCES[0]]["travel_times"]
                                  - reference["exact_time"])))
    return rows, largest, outputs


def check_paths(model, points):
    """The paths of the first arrivals must lie inside the grids of the solvers."""
    result, _ = laytracer_first_arrivals(model, points, n_jobs=-1,
                                         requested=("travel_times", "rays"))
    path = np.concatenate([np.asarray(ray) for ray in result.rays])
    pad = PAD_CELLS * max(model["spacings"])
    inside = ((path[:, 0] >= -pad) & (path[:, 0] <= model["x"][-1] + pad)
              & (path[:, 2] >= -1e-6) & (path[:, 2] <= model["z_max"]))
    if not inside.all():
        raise RuntimeError(f"{model['title']}: a path leaves the grid of the solvers.")
    return float(path[:, 2].max())


# --------------------------------------------------------------------------
# Grid eikonal solvers
# --------------------------------------------------------------------------

class Grid:
    """Square cells of size h, from -pad to the last offset + pad in x and from 0 to
    z_max in depth. Every point of the section is a node."""

    def __init__(self, model, h):
        self.model, self.h = model, h
        self.pad = PAD_CELLS * max(model["spacings"])
        self.x = np.arange(-self.pad, model["x"][-1] + self.pad + h / 2, h)
        self.z = np.arange(0.0, model["z_max"] + h / 2, h)

    def nodes(self):
        zz, xx = np.meshgrid(self.z, self.x, indexing="ij")
        return xx, zz

    def index(self, points):
        ix = np.rint((points[:, 0] + self.pad) / self.h).astype(int)
        iz = np.rint(points[:, 1] / self.h).astype(int)
        assert np.allclose(self.x[ix], points[:, 0]) and np.allclose(self.z[iz], points[:, 1])
        return iz, ix

    def source_layer_time(self, xx, zz):
        """Exact time from the source to (xx, zz) in the layer of the source, continued
        without bound: with the gradient g along the normal and the velocities v_s, v_r
        at both points, acosh(1 + g^2 r^2 / (2 v_s v_r)) / g."""
        _, normal, reference = layer_frame(self.model)
        n_source = self.model["source_depth"] * normal[1]
        k = reference.layer(n_source)
        g, v_s = float(reference.g[k]), float(reference.velocity(k, n_source))
        r = np.hypot(xx, zz - self.model["source_depth"])
        if g == 0.0:
            return r / v_s, v_s, g
        v_r = reference.velocity(k, xx * normal[0] + zz * normal[1])
        return np.arccosh(1.0 + g * g * r * r / (2.0 * v_s * v_r)) / g, v_s, g


def solve_fteikpy(grid, sweeps=FTEIKPY_SWEEPS):
    """Fast sweeping; velocities in cells, at their centres; the source is a point."""
    from fteikpy import Eikonal2D

    zc, xc = 0.5 * (grid.z[1:] + grid.z[:-1]), 0.5 * (grid.x[1:] + grid.x[:-1])
    zz, xx = np.meshgrid(zc, xc, indexing="ij")
    solver = Eikonal2D(velocity_at(grid.model, xx, zz), gridsize=(grid.h, grid.h),
                       origin=(0.0, -grid.pad))
    start = time.perf_counter()
    times = np.asarray(solver.solve((grid.model["source_depth"], 0.0), nsweep=sweeps).grid)
    return times, time.perf_counter() - start


def solve_pykonal(grid):
    """Fast marching; velocities at nodes; the source is one node."""
    import pykonal

    xx, zz = grid.nodes()
    solver = pykonal.EikonalSolver(coord_sys="cartesian")
    solver.velocity.min_coords = (-grid.pad, 0.0, 0.0)
    solver.velocity.node_intervals = (grid.h, grid.h, 1.0)
    solver.velocity.npts = (len(grid.x), len(grid.z), 1)
    solver.velocity.values = velocity_at(grid.model, xx, zz).T[:, :, None]
    source = (int(round(grid.pad / grid.h)), int(round(grid.model["source_depth"] / grid.h)), 0)
    solver.traveltime.values[source] = 0.0
    solver.unknown[source] = False
    solver.trial.push(*source)
    start = time.perf_counter()
    solver.solve()
    elapsed = time.perf_counter() - start
    return np.asarray(solver.traveltime.values[:, :, 0]).T, elapsed


def solve_skfmm(grid):
    """Second-order fast marching; velocities at nodes.

    The march starts from a wavefront of the source: the points of the exact time t0
    in the layer of the source, a circle of radius SKFMM_START_CELLS * h (its centre is
    below the source in a gradient). ``travel_time`` returns the time from that
    wavefront, positive on both sides.
    """
    import skfmm

    xx, zz = grid.nodes()
    exact, v_s, g = grid.source_layer_time(xx, zz)
    radius = SKFMM_START_CELLS * grid.h
    t0 = radius / v_s if g == 0.0 else np.arcsinh(radius * g / v_s) / g
    phi = exact - t0
    speed = velocity_at(grid.model, xx, zz)
    start = time.perf_counter()
    from_front = np.asarray(skfmm.travel_time(phi, speed, dx=grid.h))
    elapsed = time.perf_counter() - start
    return t0 + np.where(phi < 0, -1.0, 1.0) * from_front, elapsed


SOLVE = {"fteikpy": solve_fteikpy, "PyKonal": solve_pykonal, "scikit-fmm": solve_skfmm}


def run_solvers(key, model, points, exact):
    rows, maps = [], {}
    for h in model["spacings"]:
        grid = Grid(model, h)
        iz, ix = grid.index(points)
        for name in SOLVERS:
            times, elapsed = SOLVE[name](grid)
            error = times[iz, ix] - exact
            rows.append({"model": key, "solver": name, "h": h, "nodes": times.size,
                         "elapsed": elapsed, "largest": np.max(np.abs(error)),
                         "rms": np.sqrt(np.mean(error ** 2)), "mean": np.mean(error)})
            if h == model["spacings"][-2]:
                maps[(key, name)] = error
            print(f"  {name:10s} h = {h:7g} m: {elapsed:6.2f} s, largest error "
                  f"{1e3 * rows[-1]['largest']:.3f} ms", flush=True)
    return rows, maps


def sweep_check(model):
    """Largest change of the fteikpy times with one more sweep, at the spacing of Figure 3."""
    grid = Grid(model, model["spacings"][-2])
    two, _ = solve_fteikpy(grid, FTEIKPY_SWEEPS)
    three, _ = solve_fteikpy(grid, FTEIKPY_SWEEPS + 1)
    return float(np.max(np.abs(three - two)))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def depth_text(model, depth):
    if model["z_max"] >= 10e3:
        return f"{depth / 1000:g} km"
    return f"{depth:g} m"


def branch_names(model):
    """Name of each (branch, turning layer) pair of the model."""
    frame = model["frame"]
    tops = frame["Depth"].to_numpy(dtype=float)
    names = {(-1, -1): "Direct wave, no turning point"}
    for k, top in enumerate(tops):
        if frame["dVp_dz"].iloc[k] > 0:
            bottom = (f"to {depth_text(model, tops[k + 1])}" if k + 1 < len(tops)
                      else "and deeper")
            names[(-1, k)] = f"Direct wave, turns from {depth_text(model, top)} {bottom}"
        if k > 0:
            names[(k, -1)] = f"Wave along {depth_text(model, top)}"
    if model["dip"] is not None:
        names = {key: name.replace("Wave along 2000 m", "Wave along the basement")
                 for key, name in names.items()}
    return names


def branch_map(model):
    """First branch (index into its categories) and time of LayTracer on a regular grid."""
    x = np.linspace(0.0, model["x"][-1], MAP_POINTS[0])
    z = np.linspace(0.0, model["z"][-1], MAP_POINTS[1])
    xx, zz = np.meshgrid(x, z)
    points = np.column_stack([xx.ravel(), zz.ravel()])
    result, _ = laytracer_first_arrivals(model, points, n_jobs=-1)
    pairs = list(zip(np.asarray(result.branches), np.asarray(result.turning_layers)))
    names = branch_names(model)
    present = [key for key in names if key in set(pairs)]
    index = np.array([present.index(pair) for pair in pairs]).reshape(xx.shape)
    return {"x": x, "z": z, "index": index, "times": result.travel_times.reshape(xx.shape),
            "labels": [names[key] for key in present]}


def _interfaces(ax, model, x_km):
    along, normal, _ = layer_frame(model)
    for depth in model["frame"]["Depth"].to_numpy(dtype=float)[1:]:
        # interface: x n_x + z n_z = depth * cos(dip)
        z = (depth * normal[1] - 1000 * x_km * normal[0]) / normal[1]
        ax.plot(x_km, z / 1000, color="0.25", linewidth=0.8, linestyle="--")


def _section_axes(ax, model):
    x_km = np.array([0.0, model["x"][-1] / 1000])
    _interfaces(ax, model, x_km)
    ax.plot(0.0, model["source_depth"] / 1000, marker="*", color="k", markersize=11,
            clip_on=False, zorder=5)
    ax.set_xlim(0.0, model["x"][-1] / 1000)
    ax.set_ylim(model["z"][-1] / 1000, 0.0)


def figure_models(all_models, maps, path):
    fig = plt.figure(figsize=(10, 2.05 * len(all_models)))
    grid = fig.add_gridspec(len(all_models), 3, width_ratios=(1.1, 5.6, 2.6), wspace=0.08,
                            hspace=0.45)
    for row, (key, model) in enumerate(all_models.items()):
        bmap = maps[key]
        letter = "abcdefghij"[row]
        profile = fig.add_subplot(grid[row, 0])
        depth = np.linspace(0.0, model["z"][-1], 600)
        profile.plot(velocity_at(model, 0.0 * depth, depth) / 1000, depth / 1000, color="k",
                     linewidth=1.2)
        profile.set_ylim(model["z"][-1] / 1000, 0.0)
        profile.set_ylabel("Depth (km)")
        profile.set_title(f"({letter}) {model['title']}", loc="left", fontsize=10)
        if row == len(all_models) - 1:
            profile.set_xlabel("$V_P$ at x = 0\n(km/s)")
        ax = fig.add_subplot(grid[row, 1], sharey=profile)
        colors = [f"C{i}" for i in range(len(bmap["labels"]))]
        x, z = bmap["x"] / 1000, bmap["z"] / 1000
        dx, dz = x[1] - x[0], z[1] - z[0]
        ax.imshow(bmap["index"], cmap=ListedColormap(colors), vmin=-0.5,
                  vmax=len(colors) - 0.5, alpha=0.45, aspect="auto", interpolation="nearest",
                  extent=(x[0] - dx / 2, x[-1] + dx / 2, z[-1] + dz / 2, z[0] - dz / 2))
        step = model["contours"]
        lines = ax.contour(x, z, bmap["times"], colors="k", linewidths=0.6,
                           levels=np.arange(step, np.nanmax(bmap["times"]), step))
        ax.clabel(lines, fmt="%g s", fontsize=7)
        _section_axes(ax, model)
        ax.tick_params(labelleft=False)
        if row == len(all_models) - 1:
            ax.set_xlabel("Offset (km)")
        legend = fig.add_subplot(grid[row, 2])
        legend.axis("off")
        handles = [Patch(facecolor=c, alpha=0.45, label=name)
                   for c, name in zip(colors, bmap["labels"])]
        handles.append(Line2D([], [], color="0.25", linestyle="--", linewidth=0.8,
                              label="Interface"))
        legend.legend(handles=handles, loc="center left", frameon=False, fontsize=8,
                      borderaxespad=0.0)
    fig.savefig(path)
    plt.close(fig)


def _nice_limit(value):
    """The smallest of 1, 2 and 5 times a power of ten that is at least value."""
    power = 10.0 ** np.floor(np.log10(value))
    return next(m * power for m in (1.0, 2.0, 5.0, 10.0) if m * power >= value * (1 - 1e-12))


def figure_error_maps(all_models, point_sets, solver_maps, maps, path):
    fig, axes = plt.subplots(len(all_models), 3, figsize=(10, 2.0 * len(all_models)),
                             sharex="row", sharey="row", gridspec_kw={"hspace": 0.6,
                                                                      "wspace": 0.12})
    for row, (key, model) in enumerate(all_models.items()):
        points = point_sets[key]
        ix = np.searchsorted(model["x"], points[:, 0])
        iz = np.searchsorted(model["z"], points[:, 1])
        limit = _nice_limit(np.percentile(np.abs(np.concatenate(
            [solver_maps[(key, name)] for name in SOLVERS])), 99) * 1e3)
        edges_x = np.append(model["x"] - (model["x"][1] - model["x"][0]) / 2,
                            model["x"][-1] + (model["x"][1] - model["x"][0]) / 2) / 1000
        edges_z = np.append(model["z"] - (model["z"][1] - model["z"][0]) / 2,
                            model["z"][-1] + (model["z"][1] - model["z"][0]) / 2) / 1000
        bmap = maps[key]
        for col, name in enumerate(SOLVERS):
            ax = axes[row, col]
            error = np.full((len(model["z"]), len(model["x"])), np.nan)
            error[iz, ix] = 1e3 * solver_maps[(key, name)]
            image = ax.pcolormesh(edges_x, edges_z, error, cmap=cm.vik, vmin=-limit,
                                  vmax=limit, shading="flat")
            if len(bmap["labels"]) > 1:
                ax.contour(bmap["x"] / 1000, bmap["z"] / 1000, bmap["index"],
                           levels=np.arange(0.5, len(bmap["labels"]) - 1), colors="k",
                           linewidths=0.6, linestyles=":")
            _section_axes(ax, model)
            letter = "abcdefghijklmnopqrstuvwxyz"[3 * row + col]
            ax.set_title(f"({letter}) {model['title']}, {name}", loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel("Depth (km)")
            if row == len(all_models) - 1:
                ax.set_xlabel("Offset (km)")
        bar = fig.colorbar(image, ax=axes[row].tolist(), fraction=0.02, pad=0.01,
                           extend="both")
        bar.set_label(f"ms, h = {model['spacings'][-2]:g} m", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def figure_convergence(all_models, summary, laytracer_largest, path):
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    flat = axes.ravel()
    for letter, ax, (key, model) in zip("abcde", flat, all_models.items()):
        part = summary[summary.model == key]
        for name in SOLVERS:
            color, marker = SOLVER_STYLE[name]
            rows = part[part.solver == name]
            ax.loglog(rows.h, 1e3 * rows.largest, color=color, marker=marker, markersize=5)
            ax.loglog(rows.h, 1e3 * rows.rms, color=color, marker=marker, markersize=5,
                      linestyle="--", markerfacecolor="white")
        ax.axhline(1e3 * laytracer_largest[key], color="0.3", linestyle=":", linewidth=1.2)
        ax.set_title(f"({letter}) {model['title']}", loc="left")
        ax.set_xticks(model["spacings"])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.3, which="both")
        ax.set_xlabel("Grid spacing h (m)")
        ax.set_ylabel("Error (ms)")
    flat[-1].axis("off")
    handles = [Line2D([], [], color=SOLVER_STYLE[n][0], marker=SOLVER_STYLE[n][1], label=n)
               for n in SOLVERS]
    handles += [Line2D([], [], color="0.4", marker="o", label="Largest error"),
                Line2D([], [], color="0.4", linestyle="--", marker="o", markerfacecolor="white",
                       label="Root-mean-square error"),
                Line2D([], [], color="0.3", linestyle=":", label="LayTracer, largest error")]
    flat[-1].legend(handles=handles, loc="center", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def _list(values, scale=1.0):
    return ", ".join(f"{v / scale:g}" for v in values)


def write_model_table(out, all_models, point_sets):
    """Table 1."""
    rows = []
    for key, model in all_models.items():
        frame = model["frame"]
        km = model["z_max"] >= 10e3
        scale, unit = (1000.0, "km") if km else (1.0, "m")
        dip = model["dip"]
        rows.append({
            "Model": model["title"],
            "Example": model["example"],
            "Tops of the layers": f"{_list(frame['Depth'], scale)} {unit}"
                                  + (f", at x = 0; dip {dip['angle']:g} degrees, deeper toward -x"
                                     if dip else ""),
            "VP at the tops (m/s)": _list(frame["Vp"]),
            "Gradients (1/s)": _list(frame["dVp_dz"]),
            "Source depth": f"{model['source_depth'] / scale:g} {unit}",
            "Points": f"{len(point_sets[key]):,}",
            "Point spacing in x and z": (f"{(model['x'][1] - model['x'][0]) / scale:g} {unit}, "
                                         f"{(model['z'][1] - model['z'][0]) / scale:g} {unit}"),
            "Grid spacings h (m)": _list(model["spacings"]),
        })
    pd.DataFrame(rows).to_csv(out / "models.csv", index=False)


def write_solver_table(out, all_models, summary):
    """Table 3."""
    titles = {key: model["title"] for key, model in all_models.items()}
    table = pd.DataFrame({
        "Model": summary.model.map(titles),
        "Solver": summary.solver,
        "h (m)": summary.h.map(lambda v: f"{v:g}"),
        "Nodes": summary.nodes.map(lambda v: f"{v:,}"),
        "Run time (s)": summary.elapsed.map(lambda v: f"{v:.2f}"),
        "Largest error (ms)": (1e3 * summary.largest).map(lambda v: f"{v:.3f}"),
        "RMS error (ms)": (1e3 * summary.rms).map(lambda v: f"{v:.3f}"),
        "Mean error (ms)": (1e3 * summary["mean"]).map(lambda v: f"{v:+.3f}"),
    })
    table.to_csv(out / "solvers.csv", index=False)


def write_tables(out, all_models, point_sets, summary, laytracer_rows, info, rerun=None):
    """Tables 1 to 4 and run.json. ``info`` describes the full run. A LayTracer-only
    rerun, described by ``rerun``, keeps Table 3 and adds a row to Table 4."""
    write_model_table(out, all_models, point_sets)
    pd.DataFrame(laytracer_rows).to_csv(out / "laytracer.csv", index=False)
    if rerun is None:
        write_solver_table(out, all_models, summary)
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
                     + ": Table 2 and the LayTracer results of Figures 1 and 3 were computed "
                       "again; the other results are from the run above"))
    rows += [("Python", info["python"]), ("Platform", info["platform"]),
             ("Processor", info["processor"])]
    rows += list(versions.items())
    changes = info["sweep_change"]
    sweeps = (f"{FTEIKPY_SWEEPS}; a third sweep gives the same times in every model"
              if max(changes.values()) == 0 else
              f"{FTEIKPY_SWEEPS}; a third sweep changes the times by at most "
              f"{max(changes.values()):.1e} s")
    rows += [("Threads", "1"), ("Seed", "none: the comparison has no random numbers"),
             ("fteikpy sweeps", sweeps),
             ("scikit-fmm start", f"wavefront of radius {SKFMM_START_CELLS} h around the source"),
             ("Command", info["command"])]
    pd.DataFrame(rows, columns=["Item", "Value"]).to_csv(out / "run.csv", index=False)
    run = {**info, "versions": versions}
    if rerun is not None:
        run["laytracer_rerun"] = rerun
    common.write_json(run, out / "run.json")


# --------------------------------------------------------------------------
# Stored results: the sample of the check and the solver results
# --------------------------------------------------------------------------

REFERENCE_KEYS = ("exact_time", "exact_branch", "exact_layer", "mask_straight", "mask_turning",
                  "mask_interface")


def write_sample(out, all_models, point_sets, references, outputs, info):
    """check.npz: the LayTracer calls of Table 2, their outputs, and the exact reference."""
    arrays, calls, statistics, frames = {}, [], [], {}
    for key, model in all_models.items():
        reference = references[key]
        arrays[f"receivers_{key}"] = laytracer_receivers(point_sets[key])
        for name in REFERENCE_KEYS:
            arrays[f"{name}_{key}"] = reference[name]
        rounding = 1e-12 * float(np.max(reference["exact_time"]))
        frames[key] = {column: model["frame"][column].tolist()
                       for column in model["frame"].columns}
        for tol in TOLERANCES:
            name = f"{key}_tol_{tol:g}"
            kwargs = {"first_arrival": True, "requested": sorted(LAYTRACER_REQUESTED),
                      "verbose": False, "tol": tol, "n_jobs": 1}
            if model["dip"] is not None:
                kwargs["dip"] = model["dip"]
            time_rule = ({"rtol": 1e-12, "atol": rounding} if tol == min(TOLERANCES)
                         else {"values": False})
            calls.append({"name": name, "function": "trace_rays", "model": key,
                          "source": [0.0, 0.0, model["source_depth"]],
                          "receivers": f"receivers_{key}", "kwargs": kwargs,
                          "outputs": {"travel_times": time_rule, "branches": {"exact": True},
                                      "turning_layers": {"exact": True}}})
            for output, values in outputs[key][tol].items():
                arrays[f"{name}__{output}"] = values
            for label, output, kind, ref, mask, fmt in TABLE_STATISTICS:
                if mask is not None and not reference[mask].any():
                    continue
                value = check_pages.statistic(kind, outputs[key][tol][output], reference[ref],
                                              reference[mask] if mask else None)
                statistics.append({
                    "label": f"Table 2, {model['title']}, tol = {tol:g} m, {label}",
                    "kind": kind, "call": name, "output": output, "reference": f"{ref}_{key}",
                    "mask": f"{mask}_{key}" if mask else None, "format": fmt, "value": value,
                    "printed": fmt.format(value),
                    "floor": rounding if kind == "largest_error" else None})
    check_pages.save_sample(
        out / check_pages.SAMPLE_FILE, calls=calls, statistics=statistics, arrays=arrays,
        models=frames, info={key: info[key] for key in ("date", "laytracer_commit",
                                                        "laytracer_modified", "command")})


def write_stored(out, summary, solver_maps, info):
    """stored.npz: the solver errors of a full run, for a LayTracer-only rerun. Their run
    times are not stored: a rerun keeps Table 3."""
    keys = [list(key) for key in solver_maps]
    records = json.dumps(summary.drop(columns="elapsed").to_dict(orient="records"),
                         default=lambda value: value.item())
    about = {"date": info["date"], "laytracer_commit": info["laytracer_commit"],
             "versions": {name: info["versions"].get(name) for name in SOLVER_PACKAGES}}
    np.savez_compressed(out / STORED_FILE, info=np.array(json.dumps(about)),
                        summary=np.array(records), map_keys=np.array(json.dumps(keys)),
                        **{f"map_{i}": solver_maps[tuple(key)] for i, key in enumerate(keys)})


def load_stored(out, all_models, point_sets):
    """The exact reference, the solver errors and the run information of the last full run."""
    references = {}
    with np.load(out / check_pages.SAMPLE_FILE, allow_pickle=False) as data:
        for key in all_models:
            if not np.array_equal(data[f"receivers_{key}"],
                                  laytracer_receivers(point_sets[key])):
                raise SystemExit("The points of the page changed: run the full script.")
            references[key] = {name: data[f"{name}_{key}"] for name in REFERENCE_KEYS}
    with np.load(out / STORED_FILE, allow_pickle=False) as data:
        summary = pd.DataFrame(json.loads(str(data["summary"])))
        keys = json.loads(str(data["map_keys"]))
        solver_maps = {tuple(key): data[f"map_{i}"] for i, key in enumerate(keys)}
    full_run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    return references, summary, solver_maps, full_run


def main():
    parser = argparse.ArgumentParser(description="Compute the results of the page on first "
                                                 "arrivals in layers with velocity gradients.")
    parser.add_argument("--laytracer-only", action="store_true",
                        help="recompute only the LayTracer results, and reuse the stored exact "
                             "reference and solver results")
    args = parser.parse_args()
    common.configure_matplotlib()
    out = common.output_dir(PAGE)
    all_models = models()
    point_sets = {key: section_points(model) for key, model in all_models.items()}

    if args.laytracer_only:
        references, summary, solver_maps, full_run = load_stored(out, all_models, point_sets)
        print(f"Stored results of the full run of {full_run['date']}", flush=True)
    else:
        references, gaps, deepest = {}, {}, {}
        for key, model in all_models.items():
            start = time.perf_counter()
            references[key] = exact_first_arrivals(model, point_sets[key])
            gap = float(np.min(references[key]["gap"]))
            gaps[key] = gap if np.isfinite(gap) else None
            deepest[key] = check_paths(model, point_sets[key])
            print(f"{model['title']}: exact reference at {len(point_sets[key])} points in "
                  f"{time.perf_counter() - start:.1f} s; smallest time to another branch "
                  f"{gap:.2e} s; deepest path {deepest[key]:.0f} m", flush=True)

    laytracer_rows, laytracer_largest, outputs = [], {}, {}
    for key, model in all_models.items():
        rows, laytracer_largest[key], outputs[key] = laytracer_results(
            model, point_sets[key], references[key])
        laytracer_rows += rows
        print(rows, flush=True)

    if not args.laytracer_only:
        rows, solver_maps = [], {}
        for key, model in all_models.items():
            print(model["title"], flush=True)
            solve_fteikpy(Grid(model, model["spacings"][0]))  # compile the Numba functions
            part, maps = run_solvers(key, model, point_sets[key],
                                     references[key]["exact_time"])
            rows += part
            solver_maps.update(maps)
        summary = pd.DataFrame(rows)
    branch_maps = {key: branch_map(model) for key, model in all_models.items()}
    figure_models(all_models, branch_maps, out / "first_arrivals.png")
    figure_error_maps(all_models, point_sets, solver_maps, branch_maps, out / "error_maps.png")
    figure_convergence(all_models, summary, laytracer_largest, out / "convergence.png")

    if args.laytracer_only:
        rerun = common.run_information([p for p in PACKAGES if p not in SOLVER_PACKAGES])
        write_tables(out, all_models, point_sets, summary, laytracer_rows, full_run, rerun)
        write_sample(out, all_models, point_sets, references, outputs, rerun)
    else:
        info = common.run_information(
            PACKAGES, points={key: len(p) for key, p in point_sets.items()},
            smallest_time_to_another_branch=gaps, deepest_path=deepest,
            sweep_change={key: sweep_check(model) for key, model in all_models.items()})
        write_stored(out, summary, solver_maps, info)
        write_tables(out, all_models, point_sets, summary, laytracer_rows, info)
        write_sample(out, all_models, point_sets, references, outputs, info)
    print(f"Results in {out}")


if __name__ == "__main__":
    main()
