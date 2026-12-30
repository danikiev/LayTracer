<p align="center">
  <img src="https://raw.githubusercontent.com/danikiev/LayTracer/main/docs/source/_static/laytracer-logo-full.svg" alt="LayTracer logo" width="720">
</p>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18850919.svg)](https://doi.org/10.5281/zenodo.18850919)
[![PyPI](https://img.shields.io/pypi/v/laytracer.svg)](https://pypi.org/project/laytracer/)
[![Pytest](https://github.com/danikiev/LayTracer/actions/workflows/pytest.yml/badge.svg)](https://github.com/danikiev/LayTracer/actions/workflows/pytest.yml)
[![Docs](https://github.com/danikiev/LayTracer/actions/workflows/docs.yml/badge.svg)](https://github.com/danikiev/LayTracer/actions/workflows/docs.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellowgreen.svg)](https://github.com/danikiev/LayTracer/blob/main/LICENSE)

# LayTracer

**Fast two-point seismic ray tracing in layered media.**

LayTracer is an open-source Python package for computing ray paths, travel times, and amplitude attributes in horizontally layered (1D) velocity models whose layers have a constant velocity or a velocity that changes linearly with depth.
The layers can also all dip by one angle.
It traces direct, turning, reflected, transmitted, converted, and head waves, and it returns first-arrival times without a grid.
It also computes sparse fixed-topology derivatives of traveltime and ray parameter with respect to layer velocities, interface depths, and source/receiver coordinates for sensitivity analysis and inversion.
The ray tracing core algorithm is based on the dimensionless ray parameter method of [Fang & Chen (2019)](https://doi.org/10.1111/1365-2478.12799), achieving rapid convergence.

Documentation: [https://danikiev.github.io/LayTracer](https://danikiev.github.io/LayTracer/)

---

## ✨ Features

| Category | Capability |
| :------- | :--------- |
| **Ray tracing** | Second-order dimensionless-*q* iteration with a checked bracketed fallback, independently verified endpoint residual, and full precision up to grazing incidence |
| **Phase itineraries** | Explicit prescribed direct, reflected, transmitted, converted, multiple, and head-wave P–SV/SH paths |
| **Head waves and first arrivals** | Head waves, also with conversion between P and SV, and, in models with gradients, other waves along interfaces in closed form; the earliest of the direct wave and all these waves of one phase for every source–receiver pair, as from an eikonal solver but without a grid |
| **Gradient layers** | Layers whose velocities change linearly with depth, next to layers of constant velocity: closed-form circular arcs, with the same outputs as in constant layers |
| **Turning waves** | Direct waves that turn in any layer with a gradient: the earliest ray, or all rays of a triplication, with KMAH indices and the distance to the edge of a branch |
| **Dipping layers** | Parallel interfaces with one dip and azimuth, traced exactly in the frame of the layers, with derivatives with respect to the dip and its azimuth |
| **Fluid layers** | Water, magma or air as layers with `Vs` = 0: waves that convert at the sea floor, with closed-form coefficients there, and the head waves along it |
| **Diagnostics** | Opt-in solve route, iterations, residual, conditioning, and criticality margin for every ray |
| **Sensitivities** | Sparse fixed-topology derivatives of traveltime and physical ray parameter with respect to layer velocities, velocity gradients, interface depths, endpoints, and the dip of the layers |
| **Travel time** | Layer-by-layer travel time summation from the solved ray parameter |
| **Attenuation** | Intrinsic absorption operator *t\** from quality factors *Q* |
| **Relative amplitude attributes** | Geometrical spreading, attenuation, and angle-dependent P-SV/SH coefficient products; these are not complete synthetic amplitudes |
| **Wavefront at the endpoints** | Opt-in ∂*X*/∂*p*, ray direction cosines, and principal curvatures of the wavefront at the source and at the receiver |
| **Brewster angles** | Automatic detection of Brewster-like zeros in R/T coefficient curves |
| **Batch solver** | Many source–receiver pairs in one NumPy calculation: a million direct travel times in 10 layers in about half a second, in one process |
| **Parallel execution** | Multi-ray tracing with `joblib` / `loky` backend for large surveys |
| **Visualisation** | 2-D ray path plots (matplotlib), interactive 3-D viewer (Plotly), and an interactive HTML ray explorer for a line of receivers |
| **Documentation** | Comprehensive [Sphinx docs](https://danikiev.github.io/LayTracer/) with extensive theory, gallery examples, comparisons with exact solutions and other codes, and API reference |

---

## 📦 Installation

### Prerequisites

- Python 3.10 or newer and `pip`
- [Conda](https://conda.io) package manager (recommended for full reproducible setup via [miniforge](https://github.com/conda-forge/miniforge))

### Install with conda

```bash
# 1. Create the environment base (Python and pip) from environment.yml
conda env create -f environment.yml

# 2. Activate it
conda activate laytracer

# 3. Install LayTracer in editable mode with the development dependencies defined in pyproject.toml
python -m pip install -e ".[dev]"
```

For a minimal runtime-only installation, use `python -m pip install -e .` instead.

### Install from PyPI (stable releases only)

```bash
python -m pip install --upgrade pip
pip install laytracer
```

### Check installed version

```bash
python -c "import laytracer; print(laytracer.__version__)"
```

Alternative:

```bash
python -m pip show laytracer
```

Use this mode when you want a published stable release. For development or latest unreleased changes, install from the repository with `pip install -e .`.

### Quick install (Windows)

```batch
install.bat
```

### Quick install (Linux / macOS)

```bash
chmod +x install.sh
./install.sh
```

### Install with pip only (no conda)

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

`pip`-only installation is suitable for running LayTracer. In either workflow, add the optional extras defined in `pyproject.toml` for development (`".[dev]"`), documentation (`".[docs]"`) or both (`".[dev,docs]"`).

### Dependencies

- Python ≥ 3.10
- NumPy (≥ 2), SciPy, Pandas
- Matplotlib, Plotly, cmcrameri
- psutil, joblib (≥ 1.6)

### NumPy's BLAS threads and memory

When NumPy is imported, its OpenBLAS library may reserve a working buffer for every thread it can use. On Windows this memory is committed at once. With conda-forge's OpenBLAS it is about 135 MB per thread, so on a machine with 22 logical CPUs a Python process commits about 3 GB before doing any work. LayTracer's parallel workers already use one BLAS thread each, because ray tracing makes no BLAS calls. For your own Python process, limit the threads, for example to four:

```bash
conda env config vars set OPENBLAS_NUM_THREADS=4 -n laytracer
conda deactivate
conda activate laytracer
```

The setting applies whenever the environment is activated. Remove it with `conda env config vars unset OPENBLAS_NUM_THREADS -n laytracer`. Without conda, set the environment variable `OPENBLAS_NUM_THREADS` before Python starts.

---

## 🚀 Quick Start

### Define a velocity model

```python
import laytracer
import numpy as np
import pandas as pd

vel_df = pd.DataFrame({
    "Depth": [0.0, 1000.0, 2000.0, 3500.0],
    "Vp":    [3000.0, 4500.0, 5500.0, 6500.0],
    "Vs":    [1500.0, 2250.0, 2750.0, 3250.0],
    "Rho":   [2200.0, 2500.0, 2700.0, 2900.0],
    "Qp":    [200.0,  400.0,  600.0,  800.0],
    "Qs":    [100.0,  200.0,  300.0,  400.0],
})
```

``Vs`` = 0 marks a fluid layer, such as water; a marine model follows below.

### Trace a single ray

```python
source = np.array([0.0, 0.0, 3000.0])
receiver = np.array([5000.0, 1000.0, 0.0])
result = laytracer.trace_rays(
    source,
    receiver,
    vel_df,
    requested={"travel_times", "rays", "ray_parameters"},
)

print(f"Travel time:   {result.travel_times[0]:.4f} s")
print(f"Ray parameter: {result.ray_parameters[0]:.6e} s/m")
```

### Prescribe a converted reflection and request derivatives

```python
itinerary = laytracer.RayItinerary(
    source_phase="P",
    interactions=[
        laytracer.Interaction(3500.0, "reflect", "SV"),
    ],
)

converted = laytracer.trace_rays(
    source,
    receiver,
    vel_df,
    itinerary=itinerary,
    requested={
        "travel_times",
        "rays",
        "ray_parameters",
        "diagnostics",
        "sensitivities",
    },
)

certificate = converted.diagnostics[0]
kernel = converted.sensitivities[0]
print(certificate.method, certificate.absolute_offset_residual)
print(kernel.vp_layer_indices, kernel.dtravel_time_dvp)
print(kernel.vs_layer_indices, kernel.dtravel_time_dvs)
```

The itinerary is fixed by the caller. Apart from the first-arrival mode and the
turning waves below, LayTracer does not search for phase branches. The legacy
``reflection=`` and ``refraction=`` tuple arguments remain available; in that
API ``refraction`` means a prescribed transmission or mode conversion, not a
head wave.

### Trace head waves and first arrivals

```python
head = laytracer.trace_rays(
    source,
    receiver,
    vel_df,
    itinerary=laytracer.RayItinerary("P", [laytracer.Interaction(3500.0, "head", "P")]),
)

first = laytracer.trace_rays(
    source,
    receiver,
    vel_df,
    first_arrival=True,
    requested={"travel_times", "rays", "branches"},
)
print(head.travel_times[0], first.travel_times[0], first.branches[0])
```

A head wave runs along an interface in the faster layer beyond it. Its time,
ray parameter and path have a closed form, and its outputs are NaN where it does
not exist. Its spreading and coefficient products are NaN, because a head wave
is not a zero-order ray. With ``first_arrival=True``, each pair returns the
earliest of the direct wave and all head waves. This is the first-arrival time
that an eikonal solver computes on a grid; LayTracer computes it from rays,
without a grid. ``branches`` is -1 for the direct wave, or the row of the
head-wave interface in the ``Depth`` column.

### Trace converted head waves

```python
# P to the interface and along it, SV to the receiver
pps = laytracer.RayItinerary("P", [laytracer.Interaction(3500.0, "head", "SV")])
# P only along the interface
sps = laytracer.RayItinerary(
    "SV", [laytracer.Interaction(3500.0, "head", "SV", interface_phase="P")]
)
# P-P-P that changes to SV at 1000 m
ppp_s = laytracer.RayItinerary("P", [
    laytracer.Interaction(3500.0, "head", "P"),
    laytracer.Interaction(1000.0, "transmit", "SV"),
])
for itinerary in (pps, sps, ppp_s):
    wave = laytracer.trace_rays(source, receiver, vel_df, itinerary=itinerary)
    print(wave.travel_times[0])
```

A head wave can change between P and SV where it meets the interface and where it
leaves it. ``interface_phase`` is the phase along the interface, by default the
phase that meets it. ``"transmit"`` interactions before and after the head wave
convert it at other interfaces. The endpoints can also lie on different sides of
the interface, and the outputs are those of any head wave.
``first_arrival=True`` compares waves of one phase only.

### Get the wavefront at the source and at the receiver

```python
front = laytracer.trace_rays(
    source,
    receiver,
    vel_df,
    requested={
        "travel_times",
        "doffset_dray_parameter",
        "endpoint_cosines",
        "wavefront_curvatures",
    },
)
print(front.endpoint_cosines[0])         # at the source, at the receiver
print(front.wavefront_curvatures[0, 1])  # at the receiver (1/m): in the ray plane, across it
```

``endpoint_cosines`` are the cosines of the angle between the ray and the
vertical. ``wavefront_curvatures`` are the two principal curvatures of the
wavefront where the ray meets each endpoint, for a wave that comes from the
other endpoint. In a homogeneous model both are one over the source-receiver
distance; in a layered model they generally differ from it and from each other.
``doffset_dray_parameter`` is ∂*X*/∂*p*, from which the geometrical spreading
and the curvature in the ray plane follow.

### Trace rays in layers with a velocity gradient

```python
grad_df = pd.DataFrame({
    "Depth":  [0.0, 2000.0],
    "Vp":     [1800.0, 4500.0],
    "Vs":     [950.0, 2600.0],
    "dVp_dz": [0.9, 0.0],  # Vp = 1800 + 0.9 z in the first layer
    "dVs_dz": [0.45, 0.0],
})
arc = laytracer.trace_rays(
    np.array([0.0, 0.0, 1500.0]),
    np.array([[2000.0, 0.0, 0.0], [4000.0, 0.0, 0.0], [6000.0, 0.0, 0.0]]),
    grad_df,
    requested={"travel_times", "rays", "endpoint_directions", "diagnostics"},
)
print(arc.travel_times)                 # NaN at 6 km
print(arc.endpoint_directions[:, 0])    # +1: the ray leaves the source downward
print(arc.diagnostics[2].failure_reason)

first = laytracer.trace_rays(
    np.array([0.0, 0.0, 1500.0]),
    np.array([[6000.0, 0.0, 0.0]]),
    grad_df,
    first_arrival=True,
    requested={"travel_times", "branches"},
)
print(first.branches)                   # [1]: the head wave along the basement top
```

``Vp`` and ``Vs`` are the velocities at the top of each layer, and the optional
``dVp_dz`` and ``dVs_dz`` columns give their gradients (1/s). Each leg in a
gradient layer is an arc of a circle with a closed-form offset, time and
derivatives, and all outputs of constant layers are available. Between two
endpoints in one gradient layer, the arc can turn: the ray to 4 km leaves the
source downward. At 6 km, the ray would have to turn in the basement, which has
no gradient, so the outputs are NaN and the diagnostics give a
``failure_reason``. There, the first arrival is the head wave along the
basement top. With gradients, a wave also runs along an interface without a
velocity jump, or along the largest velocity of a gradient layer next to a
slower layer, and ``first_arrival=True`` and
``Interaction(depth, "head", phase)`` include these waves. The traveltime
approximator is not available for models with gradients.

### Trace turning waves and all rays of a triplication

```python
zone_df = pd.DataFrame({
    "Depth":  [0.0, 1000.0, 1100.0],
    "Vp":     [2000.0, 2300.0, 2600.0],
    "Vs":     [1155.0, 1328.0, 1501.0],
    "dVp_dz": [0.3, 3.0, 0.3],  # the velocity increases fast from 1000 to 1100 m
    "dVs_dz": [0.173, 1.73, 0.173],
})
turning = laytracer.trace_all_direct_rays(
    np.array([0.0, 0.0, 100.0]),
    np.array([5000.0, 0.0, 0.0]),
    zone_df,
    requested={"travel_times", "rays", "turning_layers", "kmah_indices", "diagnostics"},
)
print(turning.travel_times)    # three rays, at 2.428, 2.440 and 2.473 s
print(turning.turning_layers)  # [0 2 1]: the rows of the layers in which they turn
print(turning.kmah_indices)    # [0 0 1]: the last ray touched a caustic
```

Where the velocity increases with depth, a ray of the direct wave can turn and
come back up. ``trace_rays()`` returns the earliest direct ray, also if it turns
in a layer below or above both endpoints. ``trace_all_direct_rays()`` returns
all direct rays of one source-receiver pair, sorted by time, and so also the
later arrivals of a triplication. ``turning_layers`` is -1 for a ray that does
not turn. ``kmah_indices`` counts the caustics that a ray touches; each one
shifts the phase of the amplitude by 90 degrees. ``branch_edge_distance`` in the
diagnostics is the offset distance to the nearest edge of a branch, where the
amplitudes of ray theory are not accurate. LayTracer traces rays with at most
one turning point: for a pair in a low-velocity channel, ``channel`` in the
diagnostics is True, and later arrivals with more turning points exist.

### Trace rays in parallel dipping layers

```python
dip = laytracer.LayerDip(angle=20.0, azimuth=0.0)  # the layers get deeper toward +x
dip_df = pd.DataFrame({
    "Depth": [0.0, 500.0],  # vertical depths at the origin of the dip, (0, 0)
    "Vp":    [2000.0, 3500.0],
    "Vs":    [1100.0, 1950.0],
    "Rho":   [2200.0, 2500.0],
})
x = np.array([-2000.0, -1000.0, 0.0, 1000.0, 2000.0])
reflected = laytracer.trace_rays(
    np.zeros(3),
    np.column_stack([x, np.zeros(5), np.zeros(5)]),
    dip_df,
    itinerary=laytracer.RayItinerary("P", [laytracer.Interaction(500.0, "reflect", "P")]),
    dip=dip,
    requested={"travel_times", "rays", "diagnostics", "sensitivities"},
)
print(reflected.travel_times)                        # NaN at -2 km, beyond the outcrop
print(reflected.diagnostics[0].failure_reason)
print(reflected.sensitivities[4].dtravel_time_ddip)  # 0.0043 s per degree, at 2 km
```

With ``dip``, all interfaces are parallel planes with one dip and one
azimuth. In a frame that turns with the layers, the model is horizontally
layered, so LayTracer traces the rays exactly in that frame and returns the
paths and the derivatives in your frame. The model is the log of a vertical
well at the origin of the dip: ``Depth`` gives the vertical depths of the
interfaces there, and ``dVp_dz`` and ``dVs_dz`` the vertical gradients.
``ray_parameters``, ``doffset_dray_parameter``, ``endpoint_cosines`` and
``endpoint_directions`` refer to the frame of the layers. Here the interface
reaches the surface at x = -1374 m, so the receiver at -2 km lies below it:
the reflection has no path to it, and its outputs are NaN, while the other
receivers keep their values. ``dtravel_time_ddip`` and
``dtravel_time_dazimuth`` give the derivatives with respect to the dip and its
azimuth. ``trace_all_direct_rays()`` and the traveltime approximator do not
take ``dip``. The ray explorer draws dipping layers for receivers on a line
along the dip direction.

### Trace waves in a marine model

```python
marine_df = pd.DataFrame({
    "Depth": [0.0, 500.0, 1200.0],
    "Vp":    [1500.0, 3500.0, 5500.0],
    "Vs":    [0.0, 1900.0, 3200.0],  # 0: the first layer is a fluid
    "Rho":   [1000.0, 2400.0, 2650.0],
})
marine_source, streamer = np.array([0.0, 0.0, 10.0]), np.array([2000.0, 0.0, 20.0])
converted_twice = laytracer.trace_rays(
    marine_source,
    streamer,
    marine_df,
    itinerary=laytracer.RayItinerary("P", [
        laytracer.Interaction(500.0, "transmit", "SV"),   # into the rock
        laytracer.Interaction(1200.0, "reflect", "SV"),
        laytracer.Interaction(500.0, "transmit", "P"),    # back into the water
    ]),
    requested={"travel_times", "rays", "trans_product"},
)
print(converted_twice.travel_times[0])   # 1.802 s
print(converted_twice.trans_product[0])  # 0.687; 0.233 for P waves in all layers

along_floor = laytracer.trace_rays(  # S wave along the sea floor, P waves in the water
    marine_source,
    streamer,
    marine_df,
    itinerary=laytracer.RayItinerary(
        "P", [laytracer.Interaction(500.0, "head", "P", interface_phase="SV")]
    ),
)
print(along_floor.travel_times[0])       # 1.450 s
```

A fluid carries P waves but no S waves. The first wave is an S wave in the rock,
so it converts at the sea floor on its way down and on its way up. Its
coefficients there are closed forms for the boundary of a fluid, which
``psv_rt_coefficients()`` also gives for ``Vs`` = 0. An itinerary with an S leg in
a fluid raises a ``ValueError`` that names the leg. The second wave runs along
the sea floor as an S wave, which needs a hard sea floor: one whose S velocity is
higher than the P velocity of the water.

### Approximate a dense traveltime table from exact anchors

```python
# 609 sources in a vertical section, three receivers at the surface
x, z = np.meshgrid(np.arange(0.0, 1001.0, 50.0), np.arange(2050.0, 3451.0, 50.0))
sources = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])
receivers = np.array([[0.0, 0.0, 0.0], [2500.0, 0.0, 0.0], [5000.0, 0.0, 0.0]])

approximator = laytracer.TravelTimeApproximator.fit(
    sources,
    receivers,
    vel_df,
    source_max_distance=100.0,
    receiver_max_distance=None,  # keep every receiver as an exact anchor
    source_phase="P",
)
prediction = approximator.predict(order=2)

times = prediction.travel_time_matrix
valid = prediction.valid_matrix
print(approximator.exact_ray_count, times.shape)
```

Anchor placement accepts arbitrary 3-D point clouds. Predictions use only
nearby anchors with the same ordered layer, phase, and vertical-direction
topology. Unsupported targets are returned as ``NaN`` with a validity mask and
reason code; LayTracer does not silently retrace them. ``order=1`` is the
default linear endpoint predictor. ``order=2`` adds analytic fixed-topology
endpoint curvature and uses the exact straight-path expression when both
endpoints lie in one homogeneous layer.

### Trace multiple rays in 3-D (with relative amplitude attributes)

```python
src = np.array([0.0, 0.0, 3000.0])
rcvs = np.column_stack([
    np.arange(500, 15001, 500),
    np.zeros(30),
    np.zeros(30),
])

result = laytracer.trace_rays(
    sources=src,
    receivers=rcvs,
    velocity_df=vel_df,
    source_phase="P",  # also accepts "SV", "SH", "S", or a list such as ["P", "SH", "SV"]
    requested={"travel_times", "rays", "ray_parameters", "tstar", "spreading", "trans_product"},
    transcoef_method="standard",  # standard Zoeppritz coefficients without normalization
)

# Access results
print(result.travel_times)   # travel times (s)
print(result.tstar)          # attenuation operator t*
print(result.spreading)      # geometrical spreading
print(result.trans_product)  # nonnegative coefficient-magnitude product
```

### Visualise results

```python
# 2-D ray paths over velocity cross-section
laytracer.plot.rays_2d(vel_df, rays=result.rays)

# 1-D velocity profile
laytracer.plot.velocity_profile(vel_df, param="Vp")

# Interactive 3-D viewer
fig = laytracer.plot.rays_3d(vel_df, rays=result.rays, sources=src, receivers=rcvs)
fig.show()

# Interactive ray explorer: a slider, a Play button and the outputs of each ray.
# It shows in Jupyter as the last expression of a cell; save() writes an HTML file.
explorer = laytracer.plot.ray_explorer(vel_df, src, rcvs, {"Direct wave": result})
explorer.save("explorer.html")
```

---

## 📐 API Overview

### Model

| Symbol | Description |
| --- | --- |
| `LayerStack` | Data class holding layer thicknesses, velocities (Vp, Vs) and their gradients, densities, and Q-factors |
| `ModelArrays` | Pre-extracted NumPy arrays from a velocity DataFrame for efficient repeated tracing |
| `LayerDip(angle, azimuth, origin)` | Common dip of all interfaces, for the `dip` argument of `trace_rays` and of the plots |
| `build_layer_stack(vel_model, z_src, z_rcv)` | Extract the traversed layer stack between source and receiver depths (accepts DataFrame or `ModelArrays`) |

### Solver

| Symbol | Description |
| --- | --- |
| `solve(h, v, segments, interactions, ...)` | Low-level two-point solve for a compiled path |
| `RayResult` | Result container: travel time, ray path, physical and transformed ray parameters, optional attributes, and diagnostics |
| `SolveDiagnostics` | Solve route, iteration counts, transformed and physical parameters, endpoint residual, conditioning, and criticality margin; with velocity gradients also the reason where no ray exists, the number of direct rays, the distance to the edge of a branch, and the mark of a low-velocity channel |
| `offset(q, h, lmd)` | Total horizontal offset *X(q)* |
| `offset_dq(q, h, lmd)` | First derivative d*X*/d*q* |
| `offset_dq2(q, h, lmd)` | Second derivative d²*X*/d*q*² |
| `q_from_p(p, vmax)` / `p_from_q(q, vmax)` | Convert between slowness *p* and dimensionless *q* |
| `initial_q(X_target, h, lmd)` | Asymptotic initial estimate for Newton iteration |
| `newton_step(q_i, X_target, h, lmd)` | One quadratic Newton step |

### Amplitude

| Symbol | Description |
| --- | --- |
| `psv_rt_coefficients(p, vp1, vs1, rho1, vp2, vs2, rho2)` | All 8 P-SV reflection/transmission coefficients (Zoeppritz), also at the boundary of a fluid (`vs1` or `vs2` = 0) |
| `sh_rt_coefficients(p, vs1, rho1, vs2, rho2)` | Decoupled SH-SH reflection/transmission coefficients |
| `normalize_rt_coefficient(coeff, p, v_in, rho_in, v_out, rho_out)` | Energy-flux normalization of R/T coefficients (Červený, 2001) |
| `transmission_normal(v1, rho1, v2, rho2)` | Displacement transmission coefficient at normal incidence |
| `critical_angle(v_incident, v_outgoing)` | Critical angle in degrees for a faster outgoing wave, or `None` if there is none |
| `find_critical_angles(v_incident, velocities, ...)` | Critical angles for several outgoing wave speeds, by label |
| `find_brewster_angles(rt_coefficients, angles, ...)` | Detect Brewster-like zeros in R/T curves |

The first three functions also take the keyword arguments `q` and `vmax`, with which they keep full precision near grazing incidence.

### Multi-ray

| Symbol | Description |
| --- | --- |
| `trace_rays(sources, receivers, velocity_df, ...)` | Trace all source–receiver pairs with optional parallelism; multi-phase input returns a phase-keyed result dictionary; `first_arrival=True` returns the earliest of the direct wave and the head waves; `dip=LayerDip(...)` traces parallel dipping layers |
| `trace_all_direct_rays(source, receiver, velocity_df, ...)` | Trace all rays of the direct wave between one source and one receiver, sorted by time, in a model with velocity gradients |
| `Interaction` / `RayItinerary` | Ordered, fixed-topology reflection, transmission/mode-conversion and head-wave description |
| `TraceResult` | Container: source phase, travel times, ray paths, ray parameters, optional attributes, wavefront and ray directions at the endpoints, turning layers, KMAH indices, diagnostics, sensitivities, and branches |
| `RaySensitivity` | Sparse fixed-topology derivatives with respect to layer velocities, velocity gradients, interface depths, endpoint coordinates, and the dip and its azimuth |

### Approximation

| Symbol | Description |
| --- | --- |
| `linearized_ray_change(...)` | Apply one sparse sensitivity record to model and endpoint perturbations |
| `LinearizedRayChange` | Result of `linearized_ray_change`: the predicted changes of travel time and ray parameter |
| `select_anchors(points, max_distance, groups=None)` | Deterministic grouped point-cloud anchor coverage |
| `AnchorSelection` | Result of `select_anchors`: the selected anchors, and the anchor and distance of each point |
| `TravelTimeApproximator` | Fit exact topology-compatible anchors and predict nearby traveltimes at first or second endpoint-Taylor order |
| `TravelTimePrediction` | Predicted times, validity/reason arrays, and anchor-assignment diagnostics |

### Visualisation (`laytracer.plot`)

| Function | Description |
| --- | --- |
| `velocity_profile(vel_df, ...)` | 1-D velocity–depth profile, linear within gradient layers (matplotlib) |
| `rays_2d(vel_df, rays, ...)` | 2-D ray paths over layered velocity cross-section, also of dipping layers (matplotlib) |
| `rays_3d(vel_df, rays, ...)` | Interactive 3-D ray visualisation, with dipping interfaces as planes (Plotly) |
| `ray_explorer(vel_df, source, receivers, results, ...)` | Self-contained HTML app that steps through the rays of a receiver line, with the outputs of each ray and of up to four waves |
| `coefficient_panels(panels, shape, ...)` | Grid of panels with coefficient curves, for example reflection and transmission coefficients against the incidence angle (matplotlib) |

---

## 📖 Documentation

Full documentation is built with [Sphinx](https://www.sphinx-doc.org) and includes:

- **Getting Started** — installation and environment setup
- **Methodology** — complete mathematical derivations (dimensionless parameter, Newton iteration, batch solver, travel time, head waves and first arrivals, *t\**, geometrical spreading, wavefront curvatures, Zoeppritz coefficients, critical & Brewster angles, fluid layers, gradient layers and turning rays, 3-D extension)
- **Examples Gallery** — runnable scripts for each wave type, with interactive ray explorers, rendered with [Sphinx-Gallery](https://sphinx-gallery.github.io)
- **Comparisons** — LayTracer against exact solutions and other codes, such as grid eikonal solvers
- **API Reference** — auto-generated from docstrings with [numpydoc](https://numpydoc.readthedocs.io)

### Build the docs

Install the optional documentation dependencies defined in `pyproject.toml` first:

```bash
conda activate laytracer
python -m pip install -e ".[docs]"
```

Then build:

```bash
conda activate laytracer
# Windows
build-docs.bat
# Linux / macOS
chmod +x build-docs.sh
./build-docs.sh
```

Build docs with PDF output:

```bash
conda activate laytracer
# Windows
build-docs.bat -pdf
# Linux / macOS
chmod +x build-docs.sh
./build-docs.sh -pdf
```

You can do also using `make` commands:

```bash
conda activate laytracer
cd docs
# Build HTML
make html
# Build PDF
make latexpdf
# Run a local server to view HTML
cd build/html
python -m http.server
```

### Automatic docs deployment to GitHub Pages

This repository includes a GitHub Actions workflow at `.github/workflows/docs.yml` that runs on every push to `main` and:

- builds Sphinx HTML docs,
- builds the PDF (`laytracer.pdf`),
- copies the PDF into the published site (`_static/laytracer.pdf`),
- deploys HTML docs to GitHub Pages,
- checks that the live site shows the version it deployed,
- uploads the PDF as a workflow artifact.

Pushing a release tag runs the same workflow on `main` for that tag. To deploy the docs by hand, see [Deploying the docs manually](https://github.com/danikiev/LayTracer/blob/main/RELEASE.md#deploying-the-docs-manually) in `RELEASE.md`.

One-time GitHub setup:

1. Open **Settings → Pages** in your GitHub repository.
2. Set **Source** to **GitHub Actions**.
3. Push to `main`.

Published docs URL:

[https://danikiev.github.io/LayTracer](https://danikiev.github.io/LayTracer/)

---

## 🔬 Theory

LayTracer implements the method of [Fang & Chen (2019)](https://doi.org/10.1111/1365-2478.12799) for two-point ray tracing in horizontally layered media:

1. **Dimensionless ray parameter** *q* = *p* · *v*_max / √(1 − *p*² · *v*²_max) maps the full range of take-off angles to [0, ∞) without singularities.

2. **Offset equation** *X*(*q*) is a smooth, monotonically increasing function — ideal for Newton iteration.

3. **Safeguarded transformed-parameter solver** attempts rapid Newton iteration, falls back to a checked bracketed solve when needed, and accepts a solution only after independently recomputing the endpoint offset.

4. **Amplitude attributes** are computed inline:
   - Travel time from vertical slowness summation
   - Attenuation *t\** from per-layer *Q*-factors
   - Geometrical spreading from analytic ∂*X*/∂*p*
   - Full P-SV R/T coefficients and decoupled SH-SH coefficients (Lay & Wallace (1995) formulation)

5. **Head waves** travel along an interface with the velocity of the faster layer next to it, which fixes their ray parameter. Their travel time and path therefore have a closed form, also where they change between P and SV. The first-arrival mode takes the earliest of the direct wave and all head waves of the same phase.

6. **Gradient layers and turning rays**: in a layer whose velocity changes linearly with depth, a ray is an arc of a circle, and its offset and time have a closed form in the same parameter *q*. Where the velocity increases with depth, the direct wave can turn. The rays that turn in one layer form a branch, and where branches fold back or overlap, several rays reach the same receiver.

7. **Parallel dipping layers**: when all interfaces dip by one angle, the model is horizontally layered in a frame that turns with the layers. The rays are traced in that frame and rotated back, and the chain rule gives their derivatives with respect to the dip and its azimuth.

### Key references

- Fang, X. & Chen, X. (2019). *A fast and robust two-point ray tracing method in layered media with constant or linearly varying layer velocity.* Geophysical Prospecting, 67(7), 1811–1824. [doi:10.1111/1365-2478.12799](https://doi.org/10.1111/1365-2478.12799)
- Aki, K. & Richards, P.G. (2002). *Quantitative Seismology.* 2nd ed., University Science Books.
- Lay, T. & Wallace, T.C. (1995). *Modern Global Seismology.* Academic Press.
- Červený, V. (2001). *Seismic Ray Theory.* Cambridge University Press. [doi:10.1017/CBO9780511529399](https://doi.org/10.1017/CBO9780511529399)

---

## 🧪 Testing

LayTracer includes a comprehensive test suite covering the solver, amplitude calculations, API, and physical symmetries.

```bash
conda activate laytracer
pytest
```

Test modules:

- `test_solver.py` — Newton convergence, Snell's law, travel time accuracy
- `test_amplitude.py` — Zoeppritz coefficients, energy-flux normalization, Brewster detection
- `test_api.py` — multi-ray tracing interface
- `test_batch.py` — batch solver against the code for one ray, and the same bits for every division of a call
- `test_model.py` — velocity model input and discretized gradient layers
- `test_head_waves.py` — head waves and first arrivals against closed-form solutions
- `test_converted_head_waves.py` — head waves that change between P and SV against closed-form solutions
- `test_wavefront.py` — ∂*X*/∂*p*, endpoint cosines and wavefront curvatures against exact answers
- `test_sensitivity.py` — analytic traveltime and ray-parameter derivatives
- `test_approximation.py` — traveltime approximation from exact anchors
- `test_generalized.py` — generalized layered-media validation cases
- `test_equivalent_models.py` — equivalent models: a homogeneous medium in identical layers, unfolded reflections, other scales and units, exchanged layers, a hidden layer and the rms velocity
- `test_gradient_layers.py` — layers with a velocity gradient against closed forms: arcs, rays without a solution, outputs and sensitivities
- `test_turning_rays.py` — rays of the direct wave that turn in gradient layers: branches, triplications, all rays of a pair, KMAH indices, edges and sensitivities
- `test_interface_waves.py` — waves along interfaces, first arrivals and low-velocity channels in gradient models
- `test_dipping_layers.py` — parallel dipping layers against exact solutions: reflections, head waves, transmissions, gradient layers, pairs without a path, outputs and sensitivities
- `test_fluid_layers.py` — fluid layers: coefficients against the boundary conditions, S legs, head waves along the boundary of a fluid, and velocities that no layer can have
- `test_plot.py` — plotting helpers and visualisation options
- `test_explorer.py` — interactive ray explorer: its data, missing rays, dipping layers and HTML page
- `test_symmetry.py` — reciprocity and physical consistency checks
- `test_docstrings.py` — documentation of every public parameter, return value and field
- `test_source_ascii.py` — plain ASCII in the package source

---

## 📂 Project Structure

```text
LayTracer/
├── laytracer/               # Main package
│   ├── __init__.py          # Public API exports
│   ├── model.py             # LayerStack, ModelArrays, LayerDip, build_layer_stack
│   ├── solver.py            # Core ray tracing solver (q-parameter + Newton)
│   ├── batch.py             # Batch solver: many source-receiver pairs in one calculation
│   ├── turning.py           # Direct rays that turn in gradient layers, waves along interfaces
│   ├── sensitivity.py       # Sparse fixed-topology analytic sensitivities
│   ├── approximation.py     # Traveltime approximation from exact anchors
│   ├── amplitude.py         # Transmission coefficients, Zoeppritz, Brewster
│   ├── api.py               # High-level multi-ray interface (trace_rays)
│   ├── plot.py              # Visualisation (2-D, 3-D, velocity profiles, ray explorer)
│   └── _explorer.py         # HTML, CSS and JavaScript of the ray explorer
├── examples/                # Sphinx-Gallery example scripts
│   ├── 01_basic_raytracing.py
│   ├── 02_direct_waves.py
│   ├── 03_reflected_waves.py
│   ├── 04_reflection_transmission.py
│   ├── 05_head_waves_first_arrivals.py
│   ├── 06_gradient_layers.py
│   ├── 07_turning_waves.py
│   ├── 08_dipping_layers.py
│   ├── 09_fluid_layers.py
│   ├── 10_amplitude_analysis.py
│   ├── 11_equivalent_models.py
│   ├── 12_visualizing_sensitivities.py
│   └── README.txt
├── comparisons/             # Scripts of the comparison pages, run by hand
├── branding/                # Branding assets and logo source
│   └── logo/                # Logo generator, vendored Poppins font, and usage docs
├── pytests/                 # Test suite
│   ├── test_solver.py
│   ├── test_amplitude.py
│   ├── test_api.py
│   ├── test_batch.py
│   ├── test_model.py
│   ├── test_head_waves.py
│   ├── test_converted_head_waves.py
│   ├── test_wavefront.py
│   ├── test_sensitivity.py
│   ├── test_approximation.py
│   ├── test_generalized.py
│   ├── test_equivalent_models.py
│   ├── test_gradient_layers.py
│   ├── test_turning_rays.py
│   ├── test_interface_waves.py
│   ├── test_dipping_layers.py
│   ├── test_fluid_layers.py
│   ├── test_plot.py
│   ├── test_explorer.py
│   ├── test_symmetry.py
│   ├── test_docstrings.py
│   └── test_source_ascii.py
├── docs/                    # Sphinx documentation
│   └── source/
|       ├── api/                # Generated API reference pages
│       |   └── index.rst       # API reference landing page
|       ├── changelog.rst       # Changelog page with a placeholder for changelog content generated from CHANGELOG.md
│       ├── citing.rst          # Citation information and BibTeX entries
│       ├── comparisons/        # Comparison pages with their stored results
│       ├── conf.py             # Sphinx configuration
│       ├── contributing.rst    # How to report issues and propose changes
│       ├── credits.rst         # Author and contributor acknowledgements and library credits
│       ├── getting_started.rst # Installation and quick start
│       ├── index.rst           # Main index page with links to all sections
│       ├── methodology.rst     # Full mathematical derivations
│       └── references.bib      # Bibliography for the docs
├── pyproject.toml           # Build configuration (setuptools + setuptools-scm)
├── environment.yml          # Conda environment base (Python and pip)
├── pytest.ini               # Pytest configuration
├── CHANGELOG.md             # Changelog
├── LICENSE                  # MIT License file
├── RELEASE.md               # Release guidelines and GitHub Actions workflow documentation
└── README.md                # This README file 
```

---

## 📄 License

LayTracer is released under the [MIT License](https://github.com/danikiev/LayTracer/blob/main/LICENSE).

---

## 👤 Author

[**Denis Anikiev**](https://github.com/danikiev) — [danikiev@gmail.com](mailto:danikiev@gmail.com)

---

## 📝 Citation

If you use LayTracer in your research, please cite:

```bibtex
@software{Anikiev2026LayTracer,
  author       = {Anikiev, Denis},
  title        = {{LayTracer}: {F}ast two-point seismic ray tracing in layered media},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.18850919},  
  url          = {https://github.com/danikiev/LayTracer}
}
```

The DOI in the above citation points to the latest version of LayTracer.
If you use a specific version, please cite that version's DOI (available on the Zenodo release page), e.g.:

```bibtex
@software{Anikiev2026LayTracerVersion,
  author       = {Anikiev, Denis},
  title        = {{LayTracer}: {F}ast two-point seismic ray tracing in layered media},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {0.6.0},    
  license      = {MIT},
  doi          = {10.5281/zenodo.25605649},
  url          = {https://github.com/danikiev/LayTracer}
}
```
