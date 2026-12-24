r"""
08. Dipping layers
==================

This example traces rays in a model whose interfaces all dip by the same
angle. In a frame that turns with the layers, such a model is horizontally
layered, so the ``dip`` argument of :func:`~laytracer.trace_rays` gives exact
rays. An interactive explorer first steps through the reflection, the head
wave and the direct wave, receiver by receiver. The example then compares
the reflection and the head wave of a dipping interface with exact
solutions, shows the error when the dip is ignored, draws the rays in a
vertical section and in 3-D, and gives the derivatives of the travel times
with respect to the dip. Last, it traces the reflections from three
interfaces with a smaller dip, also with a velocity gradient in one layer.
"""

###############################################################################
# Setup
# -----

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# sphinx_gallery_thumbnail_number = 2

###############################################################################
# Define the model and the dip
# ----------------------------
#
# A layer of 2000 m/s lies above a half-space of 3500 m/s.
# :class:`~laytracer.LayerDip` gives the dip of the interface: 20 degrees,
# with the layers deeper toward the azimuth 0, the +x direction. The model is
# the log of a vertical well at the origin of the dip, here (0, 0): the
# ``Depth`` column gives the vertical depth of the interface there, 500 m.
# Elsewhere, :meth:`~laytracer.LayerDip.vertical_depth` gives its depth. The
# interface reaches the surface up the dip, at x = -500 m / tan 20 deg. The
# source is at the origin, and the receivers are at the surface along x.

v1, v2 = 2000.0, 3500.0
vel_df = pd.DataFrame({
    "Depth": [0.0, 500.0],
    "Vp":    [v1, v2],
    "Vs":    [1100.0, 1950.0],
    "Rho":   [2200.0, 2500.0],
})
dip = lt.LayerDip(angle=20.0, azimuth=0.0, origin=(0.0, 0.0))
outcrop = -500.0 / np.tan(np.radians(dip.angle))
print(f"The interface reaches the surface at x = {outcrop:.0f} m.")
print("Depth of the interface at x = 0, 1000 and 2000 m:",
      dip.vertical_depth(500.0, np.array([0.0, 1000.0, 2000.0]), 0.0))

source = np.zeros(3)
x = np.arange(-2000.0, 6001.0, 50.0)
receivers = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])

###############################################################################
# Step through the rays
# ---------------------
#
# The explorer below shows the reflection, the head wave and the direct wave
# to each receiver. The receivers lie on a line along the dip direction, so
# each ray stays in the vertical plane of this line, and the explorer draws
# the interface where it cuts this plane. The table gives the outputs of the
# rays and marks the wave that arrives first. Its ray parameters and cosines
# refer to the frame of the layers. Move the slider, press *Play*, or press a
# button to go to a crossover distance, where another wave becomes the first
# arrival. Beyond the outcrop, the receivers lie below the interface, where
# the reflection and the head wave have no ray. Near the source, the head wave
# has no ray either.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

shown = ["travel_times", "rays", "ray_parameters", "diagnostics",
         "endpoint_cosines"]
waves = {}
for name, kind in (("Reflection", "reflect"), ("Head wave", "head")):
    waves[name] = lt.trace_rays(
        source, receivers, vel_df, dip=dip, requested=shown, verbose=False,
        itinerary=lt.RayItinerary("P", [lt.Interaction(500.0, kind, "P")]))
waves["Direct wave"] = lt.trace_rays(source, receivers, vel_df, dip=dip,
                                     requested=shown, verbose=False)
times = np.vstack([wave.travel_times for wave in waves.values()])
crossovers = x[np.flatnonzero(np.diff(np.nanargmin(times, axis=0))) + 1]
print("Crossover distances (m):", crossovers)
lt.plot.ray_explorer(vel_df, source, receivers, waves,
                     markers={"outcrop": outcrop}, presets=crossovers,
                     start=crossovers[-1])

###############################################################################
# Trace the reflection and the head wave
# --------------------------------------
#
# With ``dip``, LayTracer rotates the source and the receivers into the frame
# of the layers, traces the rays there with the solver of horizontal layers,
# and returns the paths in the frame of the user. The depths of an itinerary
# are ``Depth`` values. Receivers beyond the outcrop lie below the interface,
# where the reflection has no path. These pairs get NaN outputs, an empty ray
# path and a reason in the diagnostics, and the other pairs keep their values.


def trace(kind, layer_dip, requested=("travel_times", "rays", "diagnostics")):
    """Trace the wave *kind* at the interface to all receivers."""
    itinerary = lt.RayItinerary("P", [lt.Interaction(500.0, kind, "P")])
    return lt.trace_rays(source, receivers, vel_df, itinerary=itinerary,
                         dip=layer_dip, requested=requested, verbose=False)


reflection = trace("reflect", dip)
head = trace("head", dip)
beyond = np.isnan(reflection.travel_times)
print(f"{beyond.sum()} receivers beyond the outcrop, "
      f"from x = {x[beyond][0]:.0f} to {x[beyond][-1]:.0f} m:")
print(reflection.diagnostics[0].failure_reason)

###############################################################################
# Compare with exact solutions
# ----------------------------
#
# Both waves have exact travel times. Let :math:`\mathbf{n}` be the unit normal
# of the interface toward the half-space, and :math:`h_s` and :math:`h_r` the
# distances from the source and from the receiver to the interface along it.
# The reflection comes from the image of the source in the plane of the
# interface, :math:`\mathbf{S}^* = \mathbf{S} + 2 h_s \mathbf{n}`, so its time
# is :math:`|\mathbf{R} - \mathbf{S}^*|/v_1`. The head wave runs along the
# interface in the half-space. In the frame of the layers, its time is
#
# .. math::
#    T = \frac{X'}{v_2} + \frac{(h_s + h_r)\cos i_c}{v_1}, \qquad
#    \sin i_c = \frac{v_1}{v_2},
#
# where :math:`X'` is the offset along the layers. It exists where
# :math:`X' \ge (h_s + h_r)\tan i_c`. For receivers at the distance
# :math:`x` along the dip direction, this is the dipping-refractor formula
# :math:`T = (|x|\sin(i_c \pm \delta) + 2 h_s \cos i_c)/v_1`, with :math:`+`
# down the dip and :math:`-` up the dip.

normal = dip.rotation()[2]
anchor = np.array([0.0, 0.0, 500.0])  # a point of the interface
h_source = (anchor - source) @ normal
h_receiver = (anchor - receivers) @ normal
above = h_receiver > 0.0

image = source + 2.0 * h_source * normal
reflection_exact = np.where(
    above, np.linalg.norm(receivers - image, axis=1) / v1, np.nan)

critical = np.arcsin(v1 / v2)
offset = np.linalg.norm(np.cross(receivers - source, normal), axis=1)
heights = h_source + h_receiver
head_exact = offset / v2 + heights * np.cos(critical) / v1
head_exact[~above | (offset < heights * np.tan(critical))] = np.nan

for name, traced, exact in (("Reflection", reflection, reflection_exact),
                            ("Head wave", head, head_exact)):
    same_nan = np.array_equal(np.isnan(traced.travel_times), np.isnan(exact))
    error = np.nanmax(np.abs(traced.travel_times - exact))
    print(f"{name}: NaN at the same receivers: {same_nan}, "
          f"largest difference {error:.1e} s")

###############################################################################
# Ignore the dip
# --------------
#
# A trace without ``dip`` puts the interface at 500 m everywhere. Up the dip,
# the interface is shallower, so the reflection of the dipping interface
# arrives earlier than that of the flat model; down the dip, it arrives later.
# The head wave of the dipping interface has the apparent velocity
# :math:`v_1/\sin(i_c + \delta)` down the dip and
# :math:`v_1/\sin(i_c - \delta)` up the dip, instead of :math:`v_2`.

flat_reflection = trace("reflect", None)
flat_head = trace("head", None)
print("Apparent velocity of the head wave: "
      f"{v1 / np.sin(critical + np.radians(dip.angle)):.0f} m/s down the dip, "
      f"{v1 / np.sin(critical - np.radians(dip.angle)):.0f} m/s up the dip")

fig, (ax_t, ax_d) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
ax_t.plot(x / 1000, reflection.travel_times, color="C0", label="Reflection")
ax_t.plot(x / 1000, flat_reflection.travel_times, color="C0", ls="--",
          label="Reflection, dip ignored")
ax_t.plot(x / 1000, head.travel_times, color="C1", label="Head wave")
ax_t.plot(x / 1000, flat_head.travel_times, color="C1", ls="--",
          label="Head wave, dip ignored")
ax_t.set_ylabel("Travel time (s)")
ax_t.legend(loc="lower right")
ax_d.plot(x / 1000,
          1000 * (flat_reflection.travel_times - reflection.travel_times),
          color="C0", label="Reflection")
ax_d.plot(x / 1000, 1000 * (flat_head.travel_times - head.travel_times),
          color="C1", label="Head wave")
ax_d.axhline(0.0, color="0.5", lw=0.8)
ax_d.set_ylabel("Dip ignored minus\nexact time (ms)")
ax_d.set_xlabel("x (km)")
ax_d.legend(loc="lower left")
for ax in (ax_t, ax_d):
    ax.axvline(outcrop / 1000, color="0.4", ls=":", lw=1.0)
    ax.grid(alpha=0.3)
ax_t.text(outcrop / 1000, 0.9, " outcrop", color="0.3",
          transform=ax_t.get_xaxis_transform())
fig.tight_layout()
plt.show()

###############################################################################
# Draw the rays
# -------------
#
# :func:`~laytracer.plot.rays_2d` with ``dip`` draws the layers where they cut
# the vertical x-z plane through the origin of the dip. The rays go to every
# tenth receiver. The reflected rays meet the interface at equal angles to its
# normal, not to the vertical. The head waves leave the interface at the
# critical angle to the normal. The receivers beyond the outcrop have no
# reflected ray, and those near the source have no head wave.

picked = np.arange(0, len(x), 10)
fig, (ax_r, ax_h) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True)
for ax, result, color, title in ((ax_r, reflection, "C0", "Reflected rays"),
                                 (ax_h, head, "C1", "Head-wave rays")):
    rays = [result.rays[k] for k in picked if result.rays[k].size]
    lt.plot.rays_2d(vel_df, rays, ax=ax, sources=source,
                    receivers=receivers[picked], dip=dip,
                    xlim=(x[0], x[-1]), ylim=(1800, -100),
                    layer_colors=["0.94", "0.82"], discrete_colorbar=True,
                    ray_color=color, ray_alpha=1.0, ray_linewidth=1.0)
    ax.set_title(title)
ax_r.set_xlabel("")
fig.tight_layout()
plt.show()

###############################################################################
# First arrivals
# --------------
#
# ``first_arrival=True`` takes the dip too. Up the dip, the head wave is fast
# and overtakes the direct wave close to the source; down the dip, it is slow
# and overtakes it far away. The ``branches`` output is 1 where the head wave
# along the interface in row 1 of ``Depth`` arrives first.

first = lt.trace_rays(source, receivers, vel_df, first_arrival=True, dip=dip,
                      requested={"travel_times", "branches"}, verbose=False)
up, down = first.branches[x < 0] == 1, first.branches[x > 0] == 1
print(f"The head wave arrives first from x = {x[x < 0][up].min():.0f} to "
      f"{x[x < 0][up].max():.0f} m up the dip, and beyond "
      f"x = {x[x > 0][down].min():.0f} m down the dip.")

###############################################################################
# Receivers off the plane of the dip
# ----------------------------------
#
# A ray in dipping layers stays in the plane that holds the source, the
# receiver and the normal of the layers. To a receiver off the plane of the
# dip, this plane is not vertical. The 3-D view shows the reflected rays to a
# grid of receivers at the surface, with the interface as a dipping plane.
# Drag the view to turn it.

gx, gy = np.meshgrid(np.linspace(-1000.0, 3000.0, 5),
                     np.linspace(-2000.0, 2000.0, 5))
grid = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
grid_rays = lt.trace_rays(
    source, grid, vel_df, dip=dip, verbose=False,
    itinerary=lt.RayItinerary("P", [lt.Interaction(500.0, "reflect", "P")]))
fig = lt.plot.rays_3d(vel_df, grid_rays.rays, sources=source, receivers=grid,
                      dip=dip)
fig

###############################################################################
# Derivatives with respect to the dip
# -----------------------------------
#
# With ``sensitivities`` requested, each record also holds the derivatives of
# the travel time with respect to the dip angle and to the azimuth, in s per
# degree. The interface turns about the vertical through the origin, where it
# stays at 500 m. A steeper dip lowers the interface down the dip from that
# point and raises it up the dip. The reflection therefore arrives later where
# its reflection point lies down the dip from the point below the origin, and
# earlier where it lies up the dip. Receivers beyond the outcrop have NaN. A
# central difference of two traces checks one value.

derivatives = trace("reflect", dip, ("travel_times", "sensitivities"))
ddip = np.array([record.dtravel_time_ddip
                 for record in derivatives.sensitivities])
print(f"dT/d(dip) changes its sign at x = "
      f"{x[np.nanargmin(np.abs(ddip))]:.0f} m.")

k = int(np.argmin(np.abs(x - 2000.0)))
step = 0.01
steeper = trace("reflect", lt.LayerDip(dip.angle + step)).travel_times[k]
gentler = trace("reflect", lt.LayerDip(dip.angle - step)).travel_times[k]
print(f"At x = {x[k]:.0f} m: dT/d(dip) = {1000 * ddip[k]:.4f} ms per degree, "
      f"central difference {1000 * (steeper - gentler) / (2 * step):.4f}")

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(x / 1000, 1000 * ddip, color="C0")
ax.axhline(0.0, color="0.5", lw=0.8)
ax.axvline(outcrop / 1000, color="0.4", ls=":", lw=1.0)
ax.set_xlabel("x (km)")
ax.set_ylabel("dT/d(dip) of the\nreflection (ms/degree)")
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

###############################################################################
# Reflections from several dipping layers
# ---------------------------------------
#
# The next model has three interfaces, at 400, 1000 and 1700 m below the
# origin, and a smaller dip of 10 degrees, again toward +x. The first
# interface reaches the surface at x = -400 m / tan 10 deg = -2268 m, beyond
# the receivers, so each interface has a reflection to every receiver. In
# ``reflection``, the depth of an interface is its ``Depth`` value.
#
# The travel time of a reflection is smallest at a receiver up the dip from
# the source. For the first interface, the image source of the exact solution
# above puts this point at :math:`x = -D \sin 2\delta` = -137 m, between the
# receivers at -150 and -100 m. For the deeper interfaces, it lies farther up
# the dip.

layers_df = pd.DataFrame({
    "Depth": [0.0, 400.0, 1000.0, 1700.0],
    "Vp":    [1800.0, 2400.0, 3300.0, 4200.0],
    "Vs":    [1000.0, 1350.0, 1850.0, 2400.0],
})
gentle_dip = lt.LayerDip(angle=10.0)
interfaces = layers_df["Depth"].to_numpy()[1:]


def trace_reflections(model):
    """Trace the reflection from each interface of *model* to all receivers."""
    return [lt.trace_rays(source, receivers, model, reflection=[(depth, "P")],
                          dip=gentle_dip, verbose=False,
                          requested=("travel_times", "rays", "diagnostics"))
            for depth in interfaces]


constant = trace_reflections(layers_df)
for depth, wave in zip(interfaces, constant):
    print(f"Reflection from {depth:.0f} m: earliest at "
          f"x = {x[np.nanargmin(wave.travel_times)]:.0f} m")

###############################################################################
# Add a velocity gradient
# -----------------------
#
# In the second layer, the velocity now increases with depth, by ``dVp_dz`` =
# 1 m/s per metre, from 2400 m/s at its top to 3000 m/s at its base. Like
# ``Depth``, the gradient is that of the vertical well at the origin. In every
# vertical, the velocity then increases by 1 m/s per metre below the top of
# the layer, and along the layer it does not change.
#
# As the offset grows, the rays meet the base of this layer at a larger angle
# to its normal, and at about x = 4.8 km, they meet it parallel to the layers.
# A ray to a receiver farther away would have to turn in the layer before it
# reaches the base, as the turning waves of
# :ref:`sphx_glr_examples_07_turning_waves.py` do. The reflection from 1000 m
# has no ray to these receivers, and their outputs are NaN. The reason in the
# diagnostics gives the offsets along the layers, x cos 10 deg.

graded_df = layers_df.assign(dVp_dz=[0.0, 1.0, 0.0, 0.0])
graded = trace_reflections(graded_df)
lost = np.isnan(graded[1].travel_times)
print(f"Reflection from 1000 m: last ray at x = {x[~lost][-1]:.0f} m, "
      f"no ray to {lost.sum()} receivers:")
print(graded[1].diagnostics[np.flatnonzero(lost)[0]].failure_reason)

###############################################################################
# Draw the reflected rays
# -----------------------
#
# The rays go to a receiver every kilometre, and their colour gives the
# interface. In both models, a ray meets its interface at equal angles to the
# normal. In the gradient layer, the rays bend: on the way down, they turn
# away from the normal of the layers, and on the way up, back toward it. In
# the lower panel, the receivers at 5 and 6 km have no ray from 1000 m.

colors = ["C9", "C1", "C6"]  # light colours stand out on the dark top layer
every_km = np.arange(0, len(x), 20)
fig, axes = plt.subplots(2, 1, figsize=(9, 7.4), sharex=True)
for ax, model, result, title in (
        (axes[0], layers_df, constant, "Constant velocity in each layer"),
        (axes[1], graded_df, graded, "Velocity gradient in the second layer")):
    lt.plot.rays_2d(model, [], ax=ax, dip=gentle_dip, sources=source,
                    receivers=receivers[every_km], xlim=(x[0], x[-1]),
                    ylim=(3000, -100), add_colorbar=True)
    for color, wave in zip(colors, result):
        rays = [wave.rays[i] for i in every_km if wave.rays[i].size]
        lt.plot.rays_2d(model, rays, ax=ax, plot_model=False, ray_color=color,
                        ray_alpha=1.0, ray_linewidth=1.0)
    ax.set_title(title)
axes[0].set_xlabel("")
handles = [plt.Line2D([], [], color=color, label=f"{depth:.0f} m")
           for color, depth in zip(colors, interfaces)]
axes[0].legend(handles=handles, title="Reflection from", loc="lower left")
fig.tight_layout()
plt.show()

###############################################################################
# Compare the travel times
# ------------------------
#
# The upper panel gives the travel times in the model of constant layers
# (solid) and with the gradient (dashed). A dot marks the earliest arrival of
# each reflection. Far down the dip, the reflection from 400 m arrives last:
# its rays stay in the slowest layer, while the rays of the deeper reflections
# run a long way through faster layers.
#
# The lower panel gives the change by the gradient. The reflection from 400 m
# stays in the first layer, so its time does not change. At the source, the
# other two rays cross the second layer twice along its normal, and both
# arrive 53 ms earlier. With the offset, the rays run a longer way through the
# second layer, and the change grows. The dashed curve of the reflection from
# 1000 m ends at x = 4.8 km. There, its rays run nearly parallel to the base
# of the layer, where the velocity is largest, and the change is largest too.

at_source = x == 0.0
for depth, const, grad in zip(interfaces, constant, graded):
    change = 1000 * (grad.travel_times - const.travel_times)
    print(f"Reflection from {depth:.0f} m: {change[at_source][0]:.1f} ms at "
          f"the source, {np.nanmin(change):.1f} ms at x = "
          f"{x[np.nanargmin(change)]:.0f} m")

fig, (ax_t, ax_d) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for color, depth, const, grad in zip(colors, interfaces, constant, graded):
    for wave, style in ((const, "-"), (grad, "--")):
        i = np.nanargmin(wave.travel_times)
        ax_t.plot(x / 1000, wave.travel_times, color=color, ls=style)
        ax_t.plot(x[i] / 1000, wave.travel_times[i], "o", color=color)
    ax_d.plot(x / 1000, 1000 * (grad.travel_times - const.travel_times),
              color=color, label=f"Reflection from {depth:.0f} m")
ax_t.plot([], [], color="0.3", label="Constant velocity")
ax_t.plot([], [], color="0.3", ls="--", label="Gradient in the second layer")
ax_t.set_ylabel("Travel time (s)")
ax_t.legend(loc="upper left")
ax_d.axhline(0.0, color="0.5", lw=0.8)
ax_d.set_ylabel("Gradient minus\nconstant (ms)")
ax_d.set_xlabel("x (km)")
ax_d.legend(loc="lower left")
for ax in (ax_t, ax_d):
    ax.axvline(0.0, color="0.4", ls=":", lw=1.0)
    ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

###############################################################################
# Restrictions
# ------------
#
# All interfaces share one dip and one azimuth. With different dips, a ray
# leaves its plane, which needs a three-dimensional two-point solver. The model
# continues above the ground, as for horizontal layers, so a path can leave the
# ground where an interface crops out between the endpoints.
# :func:`~laytracer.trace_all_direct_rays` and
# :class:`~laytracer.TravelTimeApproximator` do not take ``dip``.
# :func:`~laytracer.plot.ray_explorer` draws dipping layers only for receivers
# in the vertical plane through the source along the dip direction, as here.
# See :ref:`dipping-layers` in the methodology.
