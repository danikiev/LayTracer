r"""
05. Head waves and first arrivals
=================================

This example traces the head waves along the interfaces of a layered model,
and the first arrival at each receiver: the earliest of the direct wave and
all head waves. All of them are rays. An interactive explorer first steps
through these waves, receiver by receiver. The first arrival is the travel
time that an eikonal solver computes on a grid; LayTracer computes it from
rays, without a grid. The last section shows the amplitudes, and where the
amplitude formula of a head wave fails.
"""

###############################################################################
# Setup
# -----

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

###############################################################################
# Define velocity model and geometry
# ----------------------------------
#
# The four-layer model of example 01, with velocity increasing with depth. The
# source and the receivers are at the surface, as in a refraction survey.

vel_df = pd.DataFrame({
    "Depth": [0.0, 1000.0, 2000.0, 3500.0],
    "Vp":    [3000.0, 4500.0, 5500.0, 6500.0],
    "Vs":    [1500.0, 2250.0, 2750.0, 3250.0],
    "Rho":   [2200.0, 2500.0, 2700.0, 2900.0],
    "Qp":    [200.0,  400.0,  600.0,  800.0],
    "Qs":    [100.0,  200.0,  300.0,  400.0],
})

source = np.array([0.0, 0.0, 0.0])
offsets = np.arange(250.0, 30001.0, 250.0)
receivers = np.column_stack([offsets, np.zeros_like(offsets), np.zeros_like(offsets)])
interfaces = vel_df["Depth"].values[1:]

###############################################################################
# Step through the first arrivals
# -------------------------------
#
# The explorer below shows the direct wave and the three head waves to each
# receiver. The table gives their outputs and marks the wave that arrives
# first. Move the slider, press *Play*, or press a button to go to a crossover
# distance, where another wave becomes the first arrival. Before its critical
# distance, a head wave has no ray. The next sections explain these waves.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

shown = ["travel_times", "rays", "ray_parameters", "diagnostics", "endpoint_cosines", "tstar"]
waves = {"Direct wave": lt.trace_rays(source, receivers, vel_df, requested=shown,
                                      verbose=False)}
for depth in interfaces:
    itinerary = lt.RayItinerary("P", [lt.Interaction(depth, "head", "P")])
    waves[f"Head wave, {depth:.0f} m"] = lt.trace_rays(
        source, receivers, vel_df, itinerary=itinerary, requested=shown, verbose=False)
fastest = np.nanargmin(np.vstack([wave.travel_times for wave in waves.values()]), axis=0)
crossovers = offsets[np.flatnonzero(np.diff(fastest)) + 1]
print("Crossover distances (km):", crossovers / 1000)
lt.plot.ray_explorer(vel_df, source, receivers, waves, presets=crossovers,
                     start=crossovers[0])

###############################################################################
# Trace the direct wave and the head waves
# ----------------------------------------
#
# A head wave is an interaction of kind ``"head"``. It is the only interaction
# of its itinerary, and its phase is the source phase. It exists only beyond
# its critical distance: closer to the source, its travel time is NaN.

direct = lt.trace_rays(source, receivers, vel_df, source_phase="P", verbose=False)

head_times = []
for depth in interfaces:
    itinerary = lt.RayItinerary("P", [lt.Interaction(depth, "head", "P")])
    head = lt.trace_rays(source, receivers, vel_df, itinerary=itinerary, verbose=False)
    head_times.append(head.travel_times)
    nearest = offsets[np.isfinite(head.travel_times)][0]
    print(f"Head wave along {depth:4.0f} m: first receiver at {nearest / 1000:5.2f} km")

###############################################################################
# Trace the first arrivals
# ------------------------
#
# With ``first_arrival=True``, each receiver gets the earliest of the direct
# wave and all head waves. The ``branches`` output is -1 for the direct wave,
# or the row of the head-wave interface in the ``Depth`` column.

first = lt.trace_rays(
    source,
    receivers,
    vel_df,
    first_arrival=True,
    requested={"travel_times", "rays", "branches"},
    verbose=False,
)

earliest = np.nanmin(np.vstack([direct.travel_times, *head_times]), axis=0)
print(f"Largest difference to the earliest branch: "
      f"{np.max(np.abs(first.travel_times - earliest)):.1e} s")

names = {-1: "Direct wave"}
names.update({row: f"Head wave along {vel_df['Depth'][row]:.0f} m"
              for row in range(1, len(vel_df))})
for branch in np.unique(first.branches):
    on_branch = offsets[first.branches == branch]
    print(f"{on_branch[0] / 1000:5.2f} to {on_branch[-1] / 1000:5.2f} km: {names[branch]}")

###############################################################################
# Plot the travel-time curves
# ---------------------------
#
# The first arrival (thick gray line) follows the direct wave up to the first
# crossover distance. Beyond it, it follows the head waves along deeper and
# faster interfaces. Each head wave starts at its critical distance.

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(offsets / 1000, first.travel_times, color="0.8", linewidth=7,
        label="First arrival")
ax.plot(offsets / 1000, direct.travel_times, color="C0", linewidth=1.5,
        label=names[-1])
for i, times in enumerate(head_times):
    ax.plot(offsets / 1000, times, color=f"C{i + 1}", linewidth=1.5,
            label=names[i + 1])
ax.set_xlim(0, offsets[-1] / 1000)
ax.set_ylim(0, 1.25 * np.max(first.travel_times))
ax.set_xlabel("Offset (km)")
ax.set_ylabel("Travel time (s)")
ax.grid(alpha=0.3)
ax.legend(loc="upper left")
plt.show()

###############################################################################
# Plot the first-arrival rays
# ---------------------------
#
# The rays to every tenth receiver, in the colors of the travel-time curves.
# Each head wave runs along its interface in the faster layer below it.

picked = np.arange(9, len(offsets), 10)
fig, ax = plt.subplots(figsize=(10, 4))
lt.plot.rays_2d(vel_df, rays=[], ax=ax, unit="km", xlim=(0.0, 30.0),
                ylim=(4.5, -0.1), layer_colors=["0.96", "0.9", "0.84", "0.78"],
                equal_scale=False, add_colorbar=True, discrete_colorbar=True)
for i, branch in enumerate([-1, *range(1, len(vel_df))]):
    rays = [first.rays[k] for k in picked if first.branches[k] == branch]
    lt.plot.rays_2d(vel_df, rays=rays, ax=ax, unit="km", plot_model=False,
                    equal_scale=False, ray_color=f"C{i}", ray_alpha=1.0,
                    ray_linewidth=1.5)
ax.scatter(0.0, 0.0, marker="*", s=150, color="k", zorder=5, clip_on=False)
ax.scatter(offsets[picked] / 1000, np.zeros(len(picked)), marker="v", s=40,
           color="k", zorder=5, clip_on=False)
ax.legend(handles=[Line2D([], [], color=f"C{i}", linewidth=1.5, label=names[b])
                   for i, b in enumerate([-1, *range(1, len(vel_df))])],
          loc="lower center", ncol=2)
plt.show()

###############################################################################
# Outputs of a head wave
# ----------------------
#
# The travel time, ray parameter, path and t* of a head wave have a closed
# form. Its ray parameter is the slowness of the layer that carries it. Its
# spreading and coefficient products are NaN: a head wave is not a
# zero-order ray (see :ref:`head-wave-amplitude`).

head = lt.trace_rays(
    source,
    [20000.0, 0.0, 0.0],
    vel_df,
    itinerary=lt.RayItinerary("P", [lt.Interaction(3500.0, "head", "P")]),
    requested={"travel_times", "ray_parameters", "tstar", "spreading",
               "trans_product"},
    verbose=False,
)

print(f"Travel time:          {head.travel_times[0]:.4f} s")
print(f"Ray parameter x Vp:   {head.ray_parameters[0] * 6500.0:.6f}")
print(f"t*:                   {head.tstar[0]:.3e} s")
print(f"Spreading:            {head.spreading[0]}")
print(f"Transmission product: {head.trans_product[0]}")

###############################################################################
# Amplitudes near the critical distance
# -------------------------------------
#
# The methodology section :ref:`head-wave-amplitude` gives the first-order
# amplitude of a head wave and explains where it fails. Here it is evaluated
# for the head wave along the first interface, at 10 and 40 Hz. The direct
# and the reflected wave come from LayTracer: their amplitude is :math:`v_1`
# times the coefficient product over the spreading. All amplitudes are for a
# point source of unit amplitude at 1 m, without the free surface.

top, below = vel_df.iloc[0], vel_df.iloc[1]
p_star = 1.0 / below.Vp
eta1 = np.sqrt(1.0 / top.Vp**2 - p_star**2)
x_crit = 2.0 * interfaces[0] * p_star / eta1

# |dR_PP/d eta2| at p*, from two real ray parameters just below p*
eta2 = np.array([1e-7, 2e-7])
rpp = lt.psv_rt_coefficients(np.sqrt(p_star**2 - eta2**2), top.Vp, top.Vs,
                             top.Rho, below.Vp, below.Vs, below.Rho)["Rpp"]
slope = abs(rpp[1] - rpp[0]) / (eta2[1] - eta2[0])
print(f"Critical distance: {x_crit / 1000:.3f} km")
print(f"|dR_PP/d eta2| at p*: {slope:.4g} m/s")

near = np.linspace(500.0, 10000.0, 381)
near_receivers = np.column_stack([near, np.zeros_like(near), np.zeros_like(near)])
amplitude_outputs = {"travel_times", "spreading", "complex_coefficient_product"}
direct_near = lt.trace_rays(source, near_receivers, vel_df,
                            requested=amplitude_outputs, verbose=False)
reflected = lt.trace_rays(
    source,
    near_receivers,
    vel_df,
    itinerary=lt.RayItinerary("P", [lt.Interaction(interfaces[0], "reflect", "P")]),
    requested=amplitude_outputs,
    verbose=False,
)
head_near = lt.trace_rays(
    source,
    near_receivers,
    vel_df,
    itinerary=lt.RayItinerary("P", [lt.Interaction(interfaces[0], "head", "P")]),
    verbose=False,
)
lead = reflected.travel_times - head_near.travel_times
beyond = near > x_crit
length = near[beyond] - x_crit

fig, ax = plt.subplots(figsize=(9, 5))
for result, color, label in ((direct_near, "C0", names[-1]),
                             (reflected, "C4", "Reflection from 1000 m")):
    amplitude = top.Vp * np.abs(result.complex_coefficient_product) / result.spreading
    ax.semilogy(near / 1000, amplitude, color=color, linewidth=1.5, label=label)
for frequency, style in ((10.0, "-"), (40.0, "--")):
    head_amplitude = np.full_like(near, np.nan)
    head_amplitude[beyond] = slope * p_star / (
        2.0 * np.pi * frequency * eta1 * np.sqrt(near[beyond]) * length**1.5)
    ax.semilogy(near / 1000, head_amplitude, color="C1", linestyle=style,
                linewidth=1.5, label=f"{names[1]}, {frequency:.0f} Hz")
    k = np.argmax(lead >= 1.0 / frequency)
    ax.plot(near[k] / 1000, head_amplitude[k], "o", color="C1", markersize=8,
            markerfacecolor="white", markeredgewidth=1.5)
    print(f"{frequency:.0f} Hz: the head wave leads the reflection by one period "
          f"from {near[k] / 1000:.2f} km")
ax.axvline(x_crit / 1000, color="0.4", linestyle=":", linewidth=1.5)
ax.text(x_crit / 1000 + 0.1, 3e-7, "Critical distance", rotation=90, va="bottom",
        color="0.3")
ax.plot([], [], "o", color="C1", markerfacecolor="white", markeredgewidth=1.5,
        label="Head wave one period ahead of the reflection")
ax.set_xlim(near[0] / 1000, near[-1] / 1000)
ax.set_ylim(2e-7, 1e-2)
ax.set_xlabel("Offset (km)")
ax.set_ylabel("Amplitude (1/m)")
ax.grid(alpha=0.3)
ax.legend(loc="upper right")
plt.show()

###############################################################################
# The head-wave amplitude grows without bound at the critical distance, where
# the formula fails. The reflected amplitude has a sharp kink there, and it is
# not reliable either. The formula holds only to the right of the circles,
# where the head wave leads the reflection by more than one period. Between
# 4.5 and 7.9 km, this head wave is the first arrival, but it is about 8 to
# 100 times weaker than the reflected wave at 10 and 40 Hz.
