r"""
06. Layers with a velocity gradient
===================================

Sediments often get faster with depth. This example gives a sediment layer a
velocity that increases linearly with depth, with the ``dVp_dz`` and
``dVs_dz`` columns of the model. In such a layer, each ray is an arc of a
circle, and LayTracer traces it with closed forms. An interactive explorer
first steps through the direct wave, the head wave and the reflection,
receiver by receiver. The example then compares the results with the same
layer split into thin layers of constant velocity, the usual approximation.
The theory is in :ref:`gradient-layers`.
"""

###############################################################################
# Setup
# -----

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

###############################################################################
# Define velocity model and geometry
# ----------------------------------
#
# Sediments with :math:`V_P = 1800 + 0.9\,z` m/s down to 2 km, over a basement
# of constant velocity. ``Vp`` and ``Vs`` are the velocities at the top of
# each layer, and ``dVp_dz`` and ``dVs_dz`` are the gradients (1/s). A missing
# gradient column, or a gradient of zero, gives a layer of constant velocity.
# The event is at 1.5 km depth, and the receivers are at the surface.

vel_df = pd.DataFrame({
    "Depth":  [0.0, 2000.0],
    "Vp":     [1800.0, 4500.0],
    "Vs":     [950.0, 2600.0],
    "Rho":    [2200.0, 2650.0],
    "Qp":     [100.0, 400.0],
    "Qs":     [50.0, 200.0],
    "dVp_dz": [0.9, 0.0],
    "dVs_dz": [0.45, 0.0],
})

source = np.array([0.0, 0.0, 1500.0])
offsets = np.arange(100.0, 6001.0, 100.0)
receivers = np.column_stack([offsets, np.zeros_like(offsets), np.zeros_like(offsets)])

###############################################################################
# Step through the rays
# ---------------------
#
# The explorer below shows the direct wave, the head wave along the basement
# top and the reflection from the basement top, for receivers every 25 m. The
# table gives their outputs and marks the wave that arrives first. A direct
# ray without a turning point reaches at most the offset
# :math:`X_\infty = \sqrt{v_s^2 - v_r^2}/g`, where it becomes horizontal at
# the source. Farther away, the ray turns below the source, and a dot marks
# its turning point. Move the slider, press *Play*, or press a button to go to
# an offset that the next sections discuss. Where a wave has no ray, the
# explorer gives the reason.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

g = vel_df["dVp_dz"][0]
v_source, v_receiver = 1800.0 + g * source[2], 1800.0
x_inf = np.sqrt(v_source**2 - v_receiver**2) / g

line_offsets = np.arange(0.0, 6001.0, 25.0)
line = np.column_stack([line_offsets, np.zeros_like(line_offsets), np.zeros_like(line_offsets)])
shown = ["travel_times", "rays", "ray_parameters", "spreading", "diagnostics",
         "endpoint_directions", "endpoint_cosines", "doffset_dray_parameter", "tstar"]
waves = {
    "Direct wave": lt.trace_rays(source, line, vel_df, requested=shown, verbose=False),
    "Head wave": lt.trace_rays(
        source, line, vel_df, requested=shown, verbose=False,
        itinerary=lt.RayItinerary("P", [lt.Interaction(2000.0, "head", "P")])),
    "Reflection": lt.trace_rays(source, line, vel_df, reflection=[(2000.0, "P")],
                                requested=shown, verbose=False),
}
lt.plot.ray_explorer(vel_df, source, line, waves, markers={"X\u221e": x_inf},
                     presets=[1000.0, x_inf, 4000.0, 5600.0], start=4000.0)

###############################################################################
# Plot the velocity profile
# -------------------------
#
# In the sediments, :math:`V_P` and :math:`V_S` increase linearly with depth.
# The basement below 2 km has a constant velocity.

fig, ax = plt.subplots(figsize=(4, 5))
lt.plot.velocity_profile(vel_df, param="Vp", ax=ax, ylim=(2600.0, 0.0), label="Vp")
lt.plot.velocity_profile(vel_df, param="Vs", ax=ax, ylim=(2600.0, 0.0), label="Vs",
                         color="tab:orange")
ax.set_xlabel("Velocity (m/s)")
ax.legend(loc="lower left")
plt.show()

###############################################################################
# Trace the direct wave
# ---------------------
#
# The source and the receivers are in the same layer, so each ray is one arc.
# Beyond :math:`X_\infty`, the arc leaves the source downward and turns below
# it. ``endpoint_directions`` shows this: +1 where the ray moves downward and
# -1 where it moves upward. ``endpoint_cosines`` has no sign and cannot show
# it. Beyond 5.4 km, the arc would turn below the basement top. That ray would
# leave its layer, so the outputs are NaN and the diagnostics give the reason.

requested = ["travel_times", "rays", "ray_parameters", "spreading", "diagnostics",
             "endpoint_directions", "endpoint_cosines", "doffset_dray_parameter"]
direct = lt.trace_rays(source, receivers, vel_df, requested=requested, verbose=False)

exists = np.isfinite(direct.travel_times)
turns = exists & (direct.endpoint_directions[:, 0] > 0.0)
print(f"X_inf = {x_inf:.1f} m")
print(f"The ray leaves the source downward from {offsets[turns][0]:.0f} m")
print(f"Last ray: {offsets[exists][-1]:.0f} m. Next offset: "
      f"{direct.diagnostics[np.flatnonzero(~exists)[0]].failure_reason}")

###############################################################################
# Plot the rays
# -------------
#
# Every fifth ray. The rays that leave the source upward are blue, and the
# rays that turn below the source are orange. The background shows the
# velocity, which increases with depth in the sediments.

fig, ax = plt.subplots(figsize=(10, 4.5))
picked = np.arange(4, len(offsets), 5)
lt.plot.rays_2d(vel_df, rays=[], ax=ax, xlim=(-100.0, 6100.0), ylim=(2500.0, -50.0),
                add_colorbar=True, model_alpha=0.6)
for color, selection in (("tab:blue", exists & ~turns), ("tab:orange", turns)):
    rays = [direct.rays[k] for k in picked if selection[k]]
    lt.plot.rays_2d(vel_df, rays=rays, ax=ax, plot_model=False, ray_color=color,
                    ray_alpha=1.0, ray_linewidth=1.3)
ax.scatter(0.0, source[2], marker="*", s=180, color="red", zorder=5)
ax.scatter(offsets[picked], np.zeros(len(picked)), marker="v", s=40, color="k",
           zorder=5, clip_on=False)
ax.axvline(x_inf, color="0.3", linestyle=":", linewidth=1.0)
ax.text(x_inf + 50.0, 2420.0, r"$X_\infty$", color="0.3")
ax.set_title("Direct rays from an event at 1.5 km")
plt.show()

###############################################################################
# Compare with thin layers of constant velocity
# ---------------------------------------------
#
# :func:`~laytracer.model.discretize_gradient_layer` splits the sediments into
# thin layers, with the velocity at the middle of each layer. Up to
# :math:`X_\infty`, both models have the same direct ray. The time error
# decreases as :math:`\Delta z^2`. The spreading error decreases only as
# :math:`\Delta z`, because the velocity at the source is that of its thin
# layer. Near :math:`X_\infty`, the ray is almost horizontal at the source,
# and the spreading error becomes large. The time error changes sign at about
# 2 km, so its curves have a dip there.


def thin_layers(dz):
    """The model with its sediments split into layers of thickness dz."""
    sediments = lt.model.discretize_gradient_layer(
        0.0, 2000.0, lambda z: 1800.0 + 0.9 * z, dz=dz
    )
    sediments["Vs"] = 950.0 + 0.45 * (sediments["Depth"] + dz / 2.0)
    return pd.concat([sediments, vel_df.iloc[[1]].drop(columns=["dVp_dz", "dVs_dz"])],
                     ignore_index=True)


steps = [50.0, 25.0, 12.5, 6.25]
thin, thin_first = {}, {}
for dz in steps:
    model = thin_layers(dz)
    thin[dz] = lt.trace_rays(source, receivers, model, verbose=False,
                             requested=["travel_times", "spreading"])
    thin_first[dz] = lt.trace_rays(source, receivers, model, first_arrival=True,
                                   verbose=False)
    at_1km = offsets == 1000.0
    print(f"dz = {dz:5.2f} m, {len(model):3d} layers: at 1 km, time error "
          f"{1e6 * abs(thin[dz].travel_times[at_1km][0] - direct.travel_times[at_1km][0]):6.3f} us, "
          f"spreading error {abs(thin[dz].spreading[at_1km][0] / direct.spreading[at_1km][0] - 1):.1e}")

same_ray = offsets < x_inf
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
for i, dz in enumerate(steps):
    color = plt.cm.viridis(i / len(steps))
    axes[0].semilogy(offsets[same_ray],
                     1e3 * np.abs(thin[dz].travel_times - direct.travel_times)[same_ray],
                     color=color, label=f"dz = {dz:g} m")
    axes[1].semilogy(offsets[same_ray],
                     np.abs(thin[dz].spreading / direct.spreading - 1.0)[same_ray],
                     color=color, label=f"dz = {dz:g} m")
for ax in axes:
    ax.set_xlabel("Offset (m)")
    ax.grid(alpha=0.3, which="both")
axes[0].set_ylabel("|Time error| (ms)")
axes[1].set_ylabel("|Relative spreading error|")
axes[0].set_title("Direct wave in thin layers: time error")
axes[1].set_title("Spreading error")
axes[1].legend(loc="lower right")
fig.tight_layout()
plt.show()

###############################################################################
# Beyond the largest offset of the direct ray
# -------------------------------------------
#
# A ray in thin layers of constant velocity cannot turn. Beyond
# :math:`X_\infty`, the thin-layer direct ray runs almost horizontally in the
# thin layer of the source, and it arrives late. With ``first_arrival=True``,
# LayTracer also traces the head waves along the thin interfaces below the
# source. Their first arrival approaches the arrival of the turning ray as
# the layers get thinner.
#
# In the gradient model, ``first_arrival=True`` returns the earliest of the
# direct wave and the waves along interfaces. Here, this is the head wave
# along the basement top, whose legs cross the gradient layer. It arrives
# first beyond 3.6 km. The legs of the reflection from the basement top also
# cross the gradient layer. Like the direct wave, the reflection exists only
# up to 5.4 km.
#
# The plot shows the reduced time :math:`T - X/(4500` m/s), so the head wave
# along the basement top is a horizontal line, and small time differences
# become visible.

head = lt.trace_rays(source, receivers, vel_df, verbose=False,
                     itinerary=lt.RayItinerary("P", [lt.Interaction(2000.0, "head", "P")]))
reflection = lt.trace_rays(source, receivers, vel_df, reflection=[(2000.0, "P")],
                           requested=["travel_times", "diagnostics"], verbose=False)
first = lt.trace_rays(source, receivers, vel_df, first_arrival=True, verbose=False,
                      requested=["travel_times", "branches"])
print(f"The head wave arrives first from {offsets[first.branches == 1][0]:.0f} m")
reflected = np.isfinite(reflection.travel_times)
print(f"Reflection up to {offsets[reflected][-1]:.0f} m. Next offset: "
      f"{reflection.diagnostics[np.flatnonzero(~reflected)[0]].failure_reason}")
for dz in steps:
    print(f"dz = {dz:5.2f} m: largest first-arrival difference "
          f"{1e3 * np.max(np.abs(thin_first[dz].travel_times - first.travel_times)):.3f} ms")

fig, ax = plt.subplots(figsize=(9, 5))
reduced = offsets / 4500.0
ax.plot(offsets, direct.travel_times - reduced, color="tab:blue", linewidth=2.0,
        label="Direct wave")
ax.plot(offsets, head.travel_times - reduced, color="tab:red", linewidth=1.5,
        label="Head wave along the basement top")
ax.plot(offsets, reflection.travel_times - reduced, color="tab:green", linewidth=1.5,
        label="Reflection from the basement top")
ax.plot(offsets, thin[12.5].travel_times - reduced, color="0.2", linestyle="--",
        linewidth=1.2, label="Thin layers (dz = 12.5 m): direct wave")
ax.plot(offsets, thin_first[12.5].travel_times - reduced, color="0.2", linestyle=":",
        linewidth=2.0, label="Thin layers (dz = 12.5 m): first arrival")
ax.axvline(x_inf, color="0.3", linestyle=":", linewidth=1.0)
ax.text(x_inf + 50.0, 0.03, r"$X_\infty$", color="0.3", transform=ax.get_xaxis_transform())
ax.set_xlabel("Offset (m)")
ax.set_ylabel("Reduced time T - X / (4500 m/s) (s)")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
plt.show()

###############################################################################
# Outputs of a ray that turns
# ---------------------------
#
# The ray to 4 km leaves the source downward and arrives at the receiver
# upward. :math:`X_p = \partial X/\partial p` is negative, because a larger
# ray parameter turns the arc earlier and gives a smaller offset. The
# spreading uses :math:`|X_p|`. The wavefront is a sphere, so its two
# curvatures are equal at each endpoint. The sensitivities include the
# derivatives with respect to the gradient of each layer. A trace with a
# slightly larger gradient confirms the derivative.

k = int(np.flatnonzero(offsets == 4000.0)[0])
one = lt.trace_rays(source, receivers[k], vel_df, verbose=False,
                    requested=requested + ["wavefront_curvatures", "sensitivities"])
print(f"p = {one.ray_parameters[0]:.4e} s/m, turning velocity 1/p = "
      f"{1.0 / one.ray_parameters[0]:.1f} m/s")
print(f"Travel time {one.travel_times[0]:.6f} s, method {one.diagnostics[0].method!r}")
print(f"endpoint_directions {one.endpoint_directions[0]}, "
      f"endpoint_cosines {np.round(one.endpoint_cosines[0], 4)}")
print(f"doffset_dray_parameter {one.doffset_dray_parameter[0]:.4e} m^2/s, "
      f"spreading {one.spreading[0]:.4e} m^2/s")
print(f"wavefront_curvatures (1/m):\n{one.wavefront_curvatures[0]}")

sensitivity = one.sensitivities[0]
step = 1e-4
steeper = vel_df.assign(dVp_dz=vel_df["dVp_dz"] + [step, 0.0])
shifted = lt.trace_rays(source, receivers[k], steeper, verbose=False).travel_times[0]
print(f"dT/d(dVp_dz) of the sediments: {sensitivity.dtravel_time_dvp_gradient[0]:.5e} s^2, "
      f"difference of two traces: {(shifted - one.travel_times[0]) / step:.5e} s^2")
