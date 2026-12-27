r"""
09. Fluid layers
================

This example traces rays in a marine model: water above rock. Water is a
fluid. It carries P waves but no S waves, so a wave can be an S wave only
below the sea floor. An S velocity of 0 marks a fluid layer. An interactive
explorer first steps through two reflections and two head waves, receiver by
receiver. The example then draws waves that change between P and S at the sea
floor, and compares a hard and a soft sea floor: their coefficients, the
amplitudes of the reflections from below them, and their head waves. Last, a
layer of air above the water reflects waves at the sea surface.
"""

###############################################################################
# Setup
# -----

from textwrap import fill

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# sphinx_gallery_thumbnail_number = 1

###############################################################################
# Define the model
# ----------------
#
# The model has 500 m of water, 700 m of rock and a basement. ``Vs`` = 0 marks
# the water as a fluid. The source is 10 m below the sea surface, and the
# receivers are on a streamer at a depth of 20 m.

sea_floor, basement = 500.0, 1200.0
hard = pd.DataFrame({
    "Depth": [0.0, sea_floor, basement],
    "Vp":    [1500.0, 3500.0, 5500.0],
    "Vs":    [0.0, 1900.0, 3200.0],
    "Rho":   [1000.0, 2400.0, 2650.0],
})
source = np.array([0.0, 0.0, 10.0])
x = np.arange(50.0, 6001.0, 50.0)
streamer = np.column_stack([x, np.zeros_like(x), np.full_like(x, 20.0)])

###############################################################################
# Step through the rays
# ---------------------
#
# In the water, every leg is a P leg. A wave that crosses the rock as an SV
# wave changes at the sea floor, on its way down and on its way up. In the
# itinerary, ``"transmit"`` interactions make these changes. The explorer
# below shows two reflections from the basement and two head waves along the
# sea floor. The four letters of a reflection are the phases of its legs: down
# through the water and the rock, and up through the rock and the water. A
# head wave has the phase to the sea floor, along it and away from it. Move the
# slider, press *Play*, or press a button to go to the first receiver that one
# of the head waves reaches.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

plans = {
    "Reflection PPPP": [lt.Interaction(basement, "reflect", "P")],
    "Reflection PSSP": [
        lt.Interaction(sea_floor, "transmit", "SV"),
        lt.Interaction(basement, "reflect", "SV"),
        lt.Interaction(sea_floor, "transmit", "P"),
    ],
    "Head wave P-P-P": [lt.Interaction(sea_floor, "head", "P")],
    "Head wave P-SV-P": [
        lt.Interaction(sea_floor, "head", "P", interface_phase="SV"),
    ],
}


def trace(model, name, receivers=streamer,
          requested=("travel_times", "rays")):
    """Trace the wave *name* of ``plans`` from the source to *receivers*."""
    return lt.trace_rays(source, receivers, model, requested=requested,
                         itinerary=lt.RayItinerary("P", plans[name]),
                         verbose=False)


shown = ["travel_times", "rays", "ray_parameters", "diagnostics",
         "endpoint_cosines"]
waves = {name: trace(hard, name, requested=shown) for name in plans}
first_receivers = [x[np.isfinite(waves[name].travel_times)][0]
                   for name in plans if "Head" in name]
lt.plot.ray_explorer(hard, source, streamer, waves,
                     presets=first_receivers, start=2000.0)

###############################################################################
# Draw the waves that change at the sea floor
# -------------------------------------------
#
# The first two panels show the reflections to the streamer. In the third, the
# receivers are on the sea floor. They stand on the rock and record S waves,
# so the wave PPS needs no change to P there: it is a P wave down to the
# basement and an SV wave on its way up.

plans["Reflection PPS"] = [lt.Interaction(basement, "reflect", "SV")]
picked = np.arange(500.0, 4001.0, 500.0)
near_surface = np.array([[offset, 0.0, 20.0] for offset in picked])
on_floor = np.array([[offset, 0.0, sea_floor] for offset in picked])
colors = {"P": "C0", "S": "C3"}

fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for ax, name, receivers in zip(
        axes, ("Reflection PPPP", "Reflection PSSP", "Reflection PPS"),
        (near_surface, near_surface, on_floor)):
    lt.plot.rays_2d(hard, rays=[], ax=ax, equal_scale=False,
                    xlim=(-100, 4100), ylim=(1400, -60), add_colorbar=False,
                    layer_colors=["#d6e9f5", "0.9", "0.78"])
    for ray in trace(hard, name, receivers).rays:
        for i, phase in enumerate(name.split()[1]):
            ax.plot(ray[i:i + 2, 0], ray[i:i + 2, 2], color=colors[phase])
    ax.plot(source[0], source[2], "k*", ms=12, clip_on=False, zorder=5)
    ax.plot(picked, receivers[:, 2], "kv", ms=6, clip_on=False, zorder=5)
    ax.set_title(name, fontsize=10)
    ax.label_outer()
axes[0].legend(handles=[Line2D([], [], color=colors["P"], label="P"),
                        Line2D([], [], color=colors["S"], label="SV")],
               loc="lower right", ncol=2)
fig.tight_layout()
plt.show()

###############################################################################
# With the receivers on the streamer, the last leg of PPS would be an S wave in
# the water. Such a wave does not exist, so LayTracer refuses the itinerary and
# names the leg:

try:
    trace(hard, "Reflection PPS")
except ValueError as error:
    print(fill(str(error), 75))

###############################################################################
# Compare a hard and a soft sea floor
# -----------------------------------
#
# The sea floor of this model is hard: the S velocity of the rock is higher
# than the P velocity of the water. Mud makes a soft sea floor, with a much
# lower S velocity. The second model has a layer of mud in place of the rock.
#
# :func:`~laytracer.psv_rt_coefficients` takes an S velocity of 0 and then uses
# closed forms for the boundary of a fluid (see :ref:`fluid-layers`). Up to its
# critical angle, the square of the normalized coefficient of a wave is its
# share of the energy. The three shares add up to 1.

soft = hard.assign(Vp=[1500.0, 1700.0, 5500.0], Vs=[0.0, 300.0, 3200.0],
                   Rho=[1000.0, 1700.0, 2650.0])
models = {"Hard sea floor": hard, "Soft sea floor": soft}

angles = np.linspace(0.0, 89.9, 900)
p = np.sin(np.radians(angles)) / hard.Vp[0]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (title, model) in zip(axes, models.items()):
    water, solid = model.iloc[0], model.iloc[1]
    coefficients = lt.psv_rt_coefficients(
        p, water.Vp, water.Vs, water.Rho, solid.Vp, solid.Vs, solid.Rho)
    shares = []
    for key, v, rho in (("Rpp", water.Vp, water.Rho),
                        ("Tpp", solid.Vp, solid.Rho),
                        ("Tps", solid.Vs, solid.Rho)):
        normalized = lt.normalize_rt_coefficient(
            coefficients[key], p, water.Vp, water.Rho, v, rho)
        shares.append(np.where(p * v < 1.0, np.abs(normalized) ** 2, 0.0))
    ax.stackplot(
        angles, shares, colors=["0.85", "C0", "C3"], alpha=0.75,
        labels=["Reflected P", "Transmitted P", "Transmitted SV"])
    ax.set_title(title)
    ax.set_xlim(0.0, 90.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Angle of incidence in the water (deg)")
    critical = lt.find_critical_angles(
        water.Vp, {"P": solid.Vp, "SV": solid.Vs})
    error = np.max(np.abs(np.sum(shares, axis=0) - 1.0))
    print(f"{title}: critical angle of "
          + ", of ".join(f"{phase} {angle:.1f} deg"
                         for phase, angle in critical.items()))
    print(f"    largest share of SV {100 * np.max(shares[2]):.0f} %, "
          f"sum of the shares 1 within {error:.0e}")
axes[0].set_ylabel("Share of the energy")
axes[1].legend(loc="lower left")
fig.tight_layout()
plt.show()

###############################################################################
# The hard sea floor lets P waves into the rock up to 25.4 degrees only. At
# larger angles, the wave in the rock is an SV wave, and beyond 52.1 degrees,
# the sea floor reflects all the energy. The soft sea floor lets P waves into
# the mud up to 61.9 degrees, and the SV wave there stays weak.
#
# Compare the reflections from the basement
# -----------------------------------------
#
# The amplitude of a reflection is the P velocity of the water times the
# product of its coefficients over its spreading, for a point source of unit
# amplitude at 1 m. The product holds the two transmissions through the sea
# floor and the reflection from the basement.

fine = np.arange(20.0, 6001.0, 20.0)
fine_streamer = np.array([[offset, 0.0, 20.0] for offset in fine])
outputs = ("travel_times", "spreading", "complex_coefficient_product")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (title, model) in zip(axes, models.items()):
    amplitudes = []
    for name, color in zip(("Reflection PPPP", "Reflection PSSP"),
                           ("C0", "C3")):
        wave = trace(model, name, fine_streamer, outputs)
        product = np.abs(wave.complex_coefficient_product)
        amplitudes.append(model.Vp[0] * product / wave.spreading)
        ax.semilogy(fine / 1000, amplitudes[-1], color=color, label=name)
    ratio = np.interp([1000.0, 2000.0, 6000.0], fine,
                      amplitudes[1] / amplitudes[0])
    print(f"{title}: PSSP / PPPP = {ratio[0]:.2g} at 1 km, "
          f"{ratio[1]:.2g} at 2 km, {ratio[2]:.2g} at 6 km")
    ax.set_title(title)
    ax.set_xlim(0.0, fine[-1] / 1000)
    ax.set_ylim(1e-7, 1e-3)
    ax.set_xlabel("Offset (km)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Amplitude (1/m)")
axes[0].legend(loc="lower right")
fig.tight_layout()
plt.show()

###############################################################################
# Through the hard sea floor, PSSP is the stronger reflection at large offsets,
# by a factor of 6 at 2 km. Through the soft sea floor, PPPP is much stronger
# at every offset. The kinks of the curves mark critical angles, where the
# amplitudes of ray theory are not accurate.
#
# Trace the head waves
# --------------------
#
# A head wave needs a wave along the sea floor that is faster than its legs.
# In the water, the legs are P legs. The P wave of the solid is faster than
# them in both models, but the SV wave only in the hard sea floor. P-SV-P
# therefore exists only there. Each head wave starts at its critical distance,
# where its time equals that of the reflection from the sea floor.

plans["Reflection PP"] = [lt.Interaction(sea_floor, "reflect", "P")]
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
for ax, (title, model) in zip(axes, models.items()):
    for name, color in (("Reflection PP", "0.6"),
                        ("Head wave P-P-P", "C0"),
                        ("Head wave P-SV-P", "C3")):
        times = trace(model, name).travel_times
        ax.plot(x / 1000, times, color=color, lw=1.8, label=name)
        if name.startswith("Head"):
            reached = x[np.isfinite(times)]
            print(f"{title}: {name}", f"from {reached[0]:.0f} m"
                  if reached.size else "does not exist")
    ax.set_title(title)
    ax.set_xlabel("Offset (km)")
    ax.grid(alpha=0.3)
axes[0].set_xlim(0.0, x[-1] / 1000)
axes[0].set_ylabel("Travel time (s)")
axes[0].legend()
fig.tight_layout()
plt.show()

###############################################################################
# In the rock, a P leg is as fast as the P wave along the sea floor. A source
# or a receiver in the rock therefore has an SV leg. These are all the head
# waves along the hard sea floor:

for start, end, legs in (("water", "water", "P-P-P"),
                         ("water", "water", "P-SV-P"),
                         ("water", "rock", "P-P-SV"),
                         ("rock", "water", "SV-P-P"),
                         ("rock", "rock", "SV-P-SV")):
    down, along, up = legs.split("-")
    head = lt.RayItinerary(down, [
        lt.Interaction(sea_floor, "head", up, interface_phase=along)])
    depths = {"water": 20.0, "rock": 900.0}
    wave = lt.trace_rays(
        [0.0, 0.0, depths[start]], [5000.0, 0.0, depths[end]], hard,
        itinerary=head, verbose=False)
    print(f"{start:5s} to {end:5s}: {legs:7s} {wave.travel_times[0]:.3f} s")

###############################################################################
# Reflect waves at the sea surface
# --------------------------------
#
# The top of the model is not an interface, so no ray reflects there. A layer
# of air above the water, which is a fluid too, makes the sea surface an
# interface. The wave below goes up from the source, reflects at the sea
# surface and then follows PPPP. This ghost travels twice the depth of the
# source farther than PPPP and has the opposite sign: the coefficient of water
# below air is close to -1, the coefficient of a free surface.

air = pd.DataFrame(
    {"Depth": [-100.0], "Vp": [340.0], "Vs": [0.0], "Rho": [1.2]})
with_air = pd.concat([air, hard], ignore_index=True)
plans["Ghost"] = [lt.Interaction(0.0, "reflect", "P"),
                  *plans["Reflection PPPP"]]
below = np.array([0.0, 0.0, 20.0])
primary, ghost = (trace(with_air, name, below, outputs)
                  for name in ("Reflection PPPP", "Ghost"))
delay = ghost.travel_times[0] - primary.travel_times[0]
ratio = (ghost.complex_coefficient_product[0]
         / primary.complex_coefficient_product[0]).real
print(f"Delay of the ghost: {1000 * delay:.2f} ms, "
      f"2 x 10 m / 1500 m/s = {1000 * 20.0 / 1500.0:.2f} ms")
print(f"Coefficient at the sea surface: {ratio:.4f}")
