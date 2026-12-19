r"""
07. Turning waves
=================

Where the velocity increases with depth, a ray can turn and come back up. The
rays that turn in one layer form a *branch*, which reaches a limited range of
offsets. This example traces the turning waves in the five-layer model of
:cite:t:`FangChen2019`. An interactive explorer first steps through the direct
wave and the waves along interfaces, receiver by receiver. The example then
reproduces Figures 14 and 12 of :cite:t:`FangChen2019`, with the axes, ticks and
labels of the paper. A second model has a transition zone, where the velocity
increases fast. There, three rays reach one receiver: a triplication. The theory
is in :ref:`turning-rays`.
"""

###############################################################################
# Setup
# -----

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# sphinx_gallery_thumbnail_number = 4

GRID = {"color": "0.88", "linewidth": 0.7}


def surface(x):
    """Receivers at the surface at the offsets x (m)."""
    return np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])


###############################################################################
# Step through the direct wave
# ----------------------------
#
# The five layers are those of :ref:`sphx_glr_examples_03_reflected_waves.py`:
# in layers 1, 3 and 5, the velocity increases linearly with depth,
# :math:`v = a z + b`, and layers 2 and 4 have a constant velocity. The paper
# gives no velocity below 500 m. Here, a slower half-space lies there, so that
# no head wave runs in it. It does not change the turning rays. The source is
# at 10 m depth, and the receivers are at the surface.
#
# The explorer below shows the direct wave and the waves along the interfaces
# at 100, 300 and 500 m. The direct wave is the earliest ray that neither
# reflects nor runs along an interface, and ``turning_layers`` gives the row of
# the layer in which it turns. Move the slider or press *Play*: with growing
# offset, the ray turns in layer 1, then in layer 3 and then in layer 5, and in
# each layer it turns deeper and deeper. Between 618 and 715 m, and beyond
# 2479 m, the direct wave has no ray, and the table shows NaN. The text after
# the explorer explains why. The last three buttons go to the rays of Figure 14
# of :cite:t:`FangChen2019`. The function ``offset`` gives their offsets, and
# the next section explains it.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

depth = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
a = np.array([4.0, 0.0, 1.0, 0.0, 1.5, 0.0])
b = np.array([1800.0, 2400.0, 2400.0, 2700.0, 2250.0, 2000.0])
vp = a * depth + b
vel_df = pd.DataFrame({
    "Depth": depth,
    "Vp": vp,
    "Vs": vp / 1.732,
    "Rho": 2500.0,
    "dVp_dz": a,
    "dVs_dz": a / 1.732,
})
source = np.array([0.0, 0.0, 10.0])


def legs(z_source):
    """Thickness and end velocities of each leg of a ray above 400 m."""
    parts = []
    for z_end in (z_source, 0.0):
        stack = lt.build_layer_stack(vel_df, z_end, 400.0)
        parts.append([stack.h, stack.vp, stack.vp_bottom])
    both = np.hstack(parts)
    return both[:, both[0] > 0.0]  # without the empty legs in layer 5


def offset(z_turn, z_source=10.0):
    """Offsets (m) of rays that turn in layer 5 at the depths z_turn (m)."""
    v = a[4] * np.asarray(z_turn) + b[4]
    h, v1, v2 = legs(z_source)
    u = v[:, np.newaxis]
    above = h * (v1 + v2) / (np.sqrt(u**2 - v1**2) + np.sqrt(u**2 - v2**2))
    return above.sum(axis=1) + 2.0 * np.sqrt(v**2 - vp[4]**2) / a[4]


# The turning depths of the rays in Figure 14 of Fang and Chen (2019)
z_turns = np.array([425.0, 450.0, 475.0])
x_turns = offset(z_turns)

x_line = np.union1d(np.arange(0.0, 2601.0, 10.0), x_turns)
shown = ["travel_times", "rays", "ray_parameters", "turning_layers",
         "spreading"]
waves = {"Direct wave": lt.trace_rays(source, surface(x_line), vel_df,
                                      requested=shown, verbose=False)}
for z in (100.0, 300.0, 500.0):
    itinerary = lt.RayItinerary("P", [lt.Interaction(z, "head", "P")])
    waves[f"Along {z:.0f} m"] = lt.trace_rays(
        source, surface(x_line), vel_df, itinerary=itinerary,
        requested=shown, verbose=False)
lt.plot.ray_explorer(vel_df, source, surface(x_line), waves,
                     presets=[300.0, 1000.0, *x_turns], start=x_turns[1])

###############################################################################
# At some offsets, the direct wave has no ray, and its outputs are NaN. Direct
# rays reach only these offsets:
#
# =======================  ==============
# Direct ray               Offsets
# =======================  ==============
# Goes up without turning  0 to 95 m
# Turns in layer 1         95 to 618 m
# Turns in layer 3         715 to 2059 m
# Turns in layer 5         1604 to 2479 m
# =======================  ==============
#
# The two ranges without a direct ray are shadow zones, with different causes:
#
# * **618 to 715 m**: the velocity jumps from 2200 to 2400 m/s at 100 m, is
#   constant in layer 2, and jumps to 2600 m/s at 200 m. A ray can only turn
#   where the velocity increases gradually, so no ray turns at a velocity
#   between 2200 and 2600 m/s. The rays that would do so reflect at 100 or
#   200 m instead.
# * **Beyond 2479 m**: rays that go deeper than 500 m do not return from the
#   half-space. If layer 5 continued downward, this shadow zone would not
#   exist.
#
# Other waves still reach these receivers. The first arrival runs along 100 m
# in the first shadow zone and along 500 m in the second one, so
# ``first_arrival=True`` gives a travel time at every receiver. Reflections
# arrive there too, but the explorer does not show them.

###############################################################################
# Rays that turn in the fifth layer
# ---------------------------------
#
# The plot below reproduces Figure 14 of :cite:t:`FangChen2019`: the rays that
# turn at 425, 450 and 475 m. A ray with the ray parameter :math:`p` turns
# where the velocity is :math:`v = 1/p`. Its offset is the sum of the offsets
# of its legs between the endpoints and 400 m and of the arc below 400 m. A
# leg of thickness :math:`h` with the velocities :math:`v_1` and :math:`v_2`
# at its ends has the offset
# :math:`h\,(v_1 + v_2)/(\sqrt{v^2 - v_1^2} + \sqrt{v^2 - v_2^2})`, and the
# arc has the offset :math:`2\sqrt{v^2 - v_5^2}/a`, with the velocity
# :math:`v_5 = 2850` m/s at the top of layer 5 and its gradient :math:`a`. The
# function ``offset`` adds them, and LayTracer traces the rays to these
# offsets.
#
# The paper gives the range of offsets from 1730 to 2483 m for the rays that
# turn in layer 5, and the arrow in the figure marks it. The rays that turn at
# 401 and 499 m have these offsets if the source is at the surface. From the
# source at 10 m, where the rays of the figure start, they reach 1722 and
# 2475 m. The full range is from 1604 m, for the ray that turns at the top of
# the layer, to 2479 m, for the ray that turns at its bottom. The first metre
# below the top of the layer changes the offset by 117 m.

print(vel_df)
turning = lt.trace_rays(source, surface(x_turns), vel_df, verbose=False,
                        requested=["travel_times", "rays", "turning_layers"])
for x, ray, layer in zip(x_turns, turning.rays, turning.turning_layers):
    z_max = np.max(ray[:, 2])
    print(f"Offset {x:.1f} m: the ray turns in row {layer} at {z_max:.2f} m")
x_paper = offset([401.0, 499.0], z_source=0.0)
print("Turning points at 401 and 499 m, source at the surface: offsets",
      np.round(x_paper, 1))
print("Turning points at 401 and 499 m, source at 10 m: offsets",
      np.round(offset([401.0, 499.0]), 1))
print("Turning points at 400 and 500 m, source at 10 m: offsets",
      np.round(offset([400.0, 500.0]), 1))

fig, ax = plt.subplots(figsize=(9.6, 2.9))
for ray in turning.rays:
    ax.plot(ray[:, 0], ray[:, 2], color="k", linewidth=1.8)
ax.set_aspect("equal")
ax.set_xlim(0.0, 2600.0)
ax.set_ylim(500.0, 0.0)
ax.set_xticks([0.0, *x_paper])
ax.set_xticklabels(["0"] + [f"{x:.0f}" for x in x_paper])
ax.set_yticks(np.arange(0, 501, 100))
ax.grid(**GRID)
ax.set_axisbelow(True)
ax.tick_params(direction="in", top=True, right=True, length=5,
               labeltop=True, labelbottom=False)
ax.tick_params(axis="x", pad=14)
ax.xaxis.set_label_position("top")
ax.set_xlabel("Offset (m)")
ax.set_ylabel("Depth (m)")
# The range of offsets, above the frame
for x in x_paper:
    ax.plot([x, x], [0.0, -34.0], color="k", linewidth=0.8, clip_on=False)
ax.annotate("", xy=(x_paper[1], -20.0), xytext=(x_paper[0], -20.0),
            annotation_clip=False,
            arrowprops={"arrowstyle": "<|-|>", "color": "k",
                        "linewidth": 0.8, "mutation_scale": 12.0,
                        "shrinkA": 0.0, "shrinkB": 0.0})
plt.show()

###############################################################################
# Error of the initial estimate
# -----------------------------
#
# The plot below reproduces Figure 12 of :cite:t:`FangChen2019`. For a wave
# that turns in layer 5, the paper uses the variable
# :math:`q = p/\sqrt{p^2 - 1/v_M^2}`, with the velocity :math:`v_M = 3000` m/s
# at the bottom of the layer. A ray that turns deeper has a larger :math:`q`,
# and :math:`q \to \infty` at the bottom of the layer. The paper approximates
# the offset by the rational function
# :math:`X \approx (\gamma_0 + \gamma_2 q^2)/(1 + \sigma q^2)` (its equation
# (23)) and solves it for :math:`q` to get the initial estimate at the offset
# :math:`X` (its equation (24)).
#
# The three coefficients follow from the offsets at both ends of the layer and
# the derivative of the offset at its bottom (Appendix C of the paper). At the
# top, :math:`q = q_A` and the offset is :math:`d_0`. Near the bottom,
# :math:`X \approx c_0 - c_{-2}/q^2`. With the velocity :math:`v` at the turning
# point, :math:`1/q^2 = 1 - v^2/v_M^2`, so :math:`c_{-2}` is :math:`v_M^2` times
# the derivative of the offset with respect to :math:`v^2`.
#
# The figure shows the offset error of this estimate, in metres (black) and in
# per cent (gray), for the rays that turn at 401, 402, ..., 499 m. The estimate
# is exact at both ends of the layer. Between them, the error is largest close
# to the top, where the offset changes fastest. LayTracer does not use this
# estimate. It finds where each branch folds back, and then solves for the
# turning point with a safeguarded Newton iteration (see :ref:`turning-rays`).

v_max = a[4] * 500.0 + b[4]
d0, c0 = offset([400.0, 500.0])
q_a2 = 1.0 / (1.0 - (vp[4] / v_max)**2)
h, v1, v2 = legs(source[2])
s1, s2 = np.sqrt(v_max**2 - v1**2), np.sqrt(v_max**2 - v2**2)
c_m2 = v_max**2 * (1.0 / (a[4] * np.sqrt(v_max**2 - vp[4]**2))
                   - np.sum(h * (v1 + v2) / (2.0 * s1 * s2 * (s1 + s2))))
sigma = (c0 - d0) / (c_m2 - (c0 - d0) * q_a2)
gamma0, gamma2 = c0 - c_m2 * sigma, c0 * sigma
print(f"d0 = {d0:.2f} m, c0 = {c0:.2f} m, c-2 = {c_m2:.2f} m")

z12 = np.arange(401.0, 499.1, 1.0)
x_true = offset(z12)
q2 = (x_true - gamma0) / (gamma2 - sigma * x_true)  # equation (24), squared
z_estimate = (v_max * np.sqrt(1.0 - 1.0 / q2) - b[4]) / a[4]
error = np.abs(offset(z_estimate) - x_true)
relative = 100.0 * error / x_true
for values, unit in ((error, "m"), (relative, "%")):
    print(f"Largest error {values.max():.2f} {unit}, for the ray that turns "
          f"at {z12[values.argmax()]:.0f} m")

fig, ax = plt.subplots(figsize=(5.6, 4.0))
ax.plot(z12, error, color="k", linewidth=1.8)
ax.set_xlim(400.0, 500.0)
ax.set_ylim(0.0, 200.0)
ax.set_xticks(np.arange(400, 501, 20))
ax.set_yticks(np.arange(0, 201, 50))
ax.grid(**GRID)
ax.set_axisbelow(True)
ax.tick_params(direction="in", top=True, length=4)
ax.set_xlabel("Depth of turning point (m)")
ax.set_ylabel("Error of offset (m)")
ax_right = ax.twinx()
ax_right.plot(z12, relative, color="0.55", linewidth=1.8)
ax_right.set_ylim(0.0, 10.0)
ax_right.set_yticks([0.0, 2.5, 5.0, 7.5, 10.0])
ax_right.set_yticklabels(["0", "2.5", "5", "7.5", "10"])
ax_right.tick_params(direction="in", length=4, colors="0.55")
ax_right.set_ylabel("Error of offset (%)", color="0.55")
fig.tight_layout()
plt.show()

###############################################################################
# Travel times of all rays
# ------------------------
#
# Between 1604 and 2059 m, two branches overlap: one ray turns in layer 3 and
# one in layer 5. :func:`~laytracer.trace_rays` returns the earliest ray, and
# :func:`~laytracer.trace_all_direct_rays` returns all rays to one receiver.
# The function ``rays_by_layer`` below sorts them by branch.


def rays_by_layer(model, source, x):
    """All direct rays to receivers at the surface at the offsets x (m).

    Returns one TraceResult for each turning layer (-1: no turning point),
    with NaN where its branch does not reach a receiver. In the two models
    here, each branch has at most one ray to a receiver.
    """
    n = len(x)
    requested = ["travel_times", "rays", "ray_parameters", "turning_layers",
                 "kmah_indices", "doffset_dray_parameter", "spreading",
                 "diagnostics"]
    by_layer = {}
    for i, receiver in enumerate(surface(x)):
        found = lt.trace_all_direct_rays(source, receiver, model,
                                         requested=requested)
        for k, layer in enumerate(found.turning_layers):
            if layer not in by_layer:
                empty = {name: np.full(n, np.nan) for name in requested}
                empty.update(rays=[None] * n, diagnostics=[None] * n,
                             turning_layers=np.full(n, -1),
                             kmah_indices=np.zeros(n, dtype=int))
                by_layer[layer] = lt.TraceResult(**empty)
            for name in requested:
                getattr(by_layer[layer], name)[i] = getattr(found, name)[k]
    return by_layer


###############################################################################
# The plot shows the travel times of the three branches and of the waves along
# the interfaces, as the reduced time :math:`T - X/(2700` m/s). The wave along
# 100 m is a head wave in layer 2, which is faster than layer 1. The waves along
# 300 and 500 m start where the rays turn at the bottom of layer 3 and of
# layer 5. They continue these branches as straight lines (see
# :ref:`interface-waves`). With ``first_arrival=True``,
# :func:`~laytracer.trace_rays` returns the earliest of all these waves (thick
# gray line). It changes between turning rays and waves along interfaces five
# times.


def name_of(row, layer):
    """Name of a first arrival from its branches and turning_layers."""
    if row > 0:
        return f"wave along {depth[row]:.0f} m"
    if layer >= 0:
        return f"ray that turns in layer {layer + 1}"
    return "ray without a turning point"


def reduced_ms(wave):
    """Reduced travel times (ms) of a wave at the offsets x_line."""
    return 1e3 * (wave.travel_times - x_line / 2700.0)


by_layer = rays_by_layer(vel_df, source, x_line)
first = lt.trace_rays(
    source, surface(x_line), vel_df, first_arrival=True, verbose=False,
    requested=["travel_times", "branches", "turning_layers"])
names = [name_of(*pair) for pair in zip(first.branches, first.turning_layers)]
print("First arrivals and their ranges of offsets (m):")
print(pd.Series(x_line).groupby(names, sort=False).agg(["min", "max"]))

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(x_line, reduced_ms(first), color="0.8", linewidth=8,
        label="First arrival")
for layer, x_text, t_text in ((0, 370.0, 45.0), (2, 760.0, 108.0),
                              (4, 1620.0, 136.0)):
    ax.plot(x_line, reduced_ms(by_layer[layer]), color="C0", linewidth=1.8,
            label="Rays that turn" if layer == 0 else None)
    ax.text(x_text, t_text, f"Layer {layer + 1}")
for color, z in (("C1", 100.0), ("C2", 300.0), ("C4", 500.0)):
    ax.plot(x_line, reduced_ms(waves[f"Along {z:.0f} m"]), color=color,
            linestyle="--", linewidth=1.8, label=f"Wave along {z:.0f} m")
ax.set_xlim(200.0, 2600.0)
ax.set_ylim(30.0, 180.0)
ax.set_xlabel("Offset (m)")
ax.set_ylabel("Reduced time T - X / (2700 m/s) (ms)")
ax.grid(alpha=0.3)
ax.legend(loc="upper left")
plt.show()

###############################################################################
# Step through a triplication
# ---------------------------
#
# In the second model, the velocity increases by 0.3 m/s per metre, and ten
# times faster in a transition zone between 1000 and 1100 m. The velocity has
# no jump. The source is at 100 m depth. The receivers start at 1200 m, because
# rays to nearer receivers go up without a turning point.
#
# The explorer below shows the rays that turn above, in and below the zone. Up
# to 3678 m, one ray reaches each receiver, and the table shows NaN for the
# other two. At 3678 m, two more rays appear: one turns at the bottom of the
# zone, and the other just below it. With growing offset, the ray in the zone
# turns at smaller and smaller depths. At 7390 m, it meets the ray that turns
# above the zone, and both disappear. These two offsets are the *edges* of the
# triplication: there, two branches end. They follow from
# ``branch_edge_distance`` in the diagnostics, the offset distance from a ray to
# the nearest edge of its branch.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

gradient = np.array([0.3, 3.0, 0.3])
zone_df = pd.DataFrame({
    "Depth": [0.0, 1000.0, 1100.0],
    "Vp": [2000.0, 2300.0, 2600.0],
    "Vs": np.array([2000.0, 2300.0, 2600.0]) / 1.732,
    "Rho": 2300.0,
    "dVp_dz": gradient,
    "dVs_dz": gradient / 1.732,
})
zone_source = np.array([0.0, 0.0, 100.0])

buttons = [3000.0, 3679.0, 5000.0, 7390.0, 8000.0]
x_zone = np.union1d(np.arange(1200.0, 10001.0, 50.0), buttons)
rays = rays_by_layer(zone_df, zone_source, x_zone)
distance = np.array([np.nan if d is None else d.branch_edge_distance
                     for d in rays[1].diagnostics])
edges = np.nanmin(x_zone - distance), np.nanmax(x_zone + distance)
print(f"Edges of the triplication at {edges[0]:.1f} m and {edges[1]:.1f} m")
zone_waves = {"Above zone": rays[0], "In zone": rays[1],
              "Below zone": rays[2]}
lt.plot.ray_explorer(zone_df, zone_source, surface(x_zone), zone_waves,
                     markers={f"{x:.0f} m": x for x in edges},
                     presets=buttons, start=5000.0)

###############################################################################
# Why three rays arrive
# ---------------------
#
# The lower panel shows rays whose take-off angles differ by about
# :math:`1^{\circ}`. Above and below the zone, a steeper ray turns deeper and
# comes back farther away. In the zone, the velocity increases so fast that a
# ray turns within 100 m, almost as at a reflector, and a steeper ray comes back
# closer. The rays in the zone cross each other: they touch a caustic.
#
# The upper panel shows the travel times of the three branches, as the reduced
# time :math:`T - X/(2400` m/s). Between the two edges (dotted lines), the curve
# looks like a bow tie, and the rays in the zone arrive last. The first arrival
# changes from the rays above the zone to the rays below it near 5150 m, where
# their curves cross. It does not show the edges.

print(zone_df)
zone_first = lt.trace_rays(zone_source, surface(x_zone), zone_df,
                           first_arrival=True, verbose=False,
                           requested=["travel_times", "turning_layers"])
x_change = x_zone[zone_first.turning_layers == 2][0]
print(f"The rays that turn below the zone arrive first from {x_change:.0f} m")
v_source = 2000.0 + 0.3 * zone_source[2]

fig, (ax_t, ax_z) = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
ax_t.plot(x_zone, zone_first.travel_times - x_zone / 2400.0, color="0.8",
          linewidth=8, label="First arrival")
for layer, label in ((0, "Turns above the zone"),
                     (1, "Turns in the zone (KMAH index 1)"),
                     (2, "Turns below the zone")):
    branch, color = rays[layer], f"C{layer}"
    ax_t.plot(x_zone, branch.travel_times - x_zone / 2400.0, color=color,
              linestyle="--" if layer == 1 else "-", linewidth=1.8,
              label=label)
    angle = np.degrees(np.arcsin(v_source * branch.ray_parameters))
    for degrees in np.arange(45.0, 81.0):
        k = np.nanargmin(np.abs(angle - degrees))
        if abs(angle[k] - degrees) < 0.2:
            ray = branch.rays[k]
            ax_z.plot(ray[:, 0], ray[:, 2], color=color, linewidth=1.0)
for x in edges:
    ax_t.axvline(x, color="0.3", linestyle=":", linewidth=1.0)
    ax_z.axvline(x, color="0.3", linestyle=":", linewidth=1.0)
ax_t.set_xlim(0.0, 10000.0)
ax_t.set_ylabel("Reduced time T - X / (2400 m/s) (s)")
ax_t.grid(alpha=0.3)
ax_t.legend(loc="lower center")
ax_z.axhspan(1000.0, 1100.0, color="0.85", linewidth=0.0, zorder=0)
ax_z.text(9900.0, 1050.0, "Transition zone", ha="right", va="center")
ax_z.scatter(0.0, zone_source[2], marker="*", s=180, color="red", zorder=5,
             clip_on=False)
ax_z.set_ylim(1800.0, 0.0)
ax_z.set_xlabel("Offset (m)")
ax_z.set_ylabel("Depth (m)")
fig.tight_layout()
plt.show()

###############################################################################
# Outputs of three rays to one receiver
# -------------------------------------
#
# At 5 km, :func:`~laytracer.trace_all_direct_rays` returns three rays, sorted
# by time. A turning ray has touched a caustic if
# :math:`X_p = \partial X/\partial p` is positive, as for the ray in the zone.
# Its KMAH index in ``kmah_indices`` is then 1, and the caustic shifts the phase
# of its pulse by :math:`90^{\circ}` (see :ref:`caustics`). Every output of
# :func:`~laytracer.trace_rays` is available for the later rays too. The
# sensitivities show which layers a ray samples: only the ray below the zone
# depends on the velocities of all three layers.

three = lt.trace_all_direct_rays(
    zone_source, [5000.0, 0.0, 0.0], zone_df,
    requested=["travel_times", "ray_parameters", "turning_layers",
               "kmah_indices", "doffset_dray_parameter", "spreading",
               "sensitivities"])
layer = zone_df.iloc[three.turning_layers].reset_index(drop=True)
below_top = (1.0 / three.ray_parameters - layer["Vp"]) / layer["dVp_dz"]
print(pd.DataFrame({
    "Time (s)": three.travel_times,
    "Row": three.turning_layers,
    "Turns at (m)": layer["Depth"] + below_top,
    "KMAH": three.kmah_indices,
    "dX/dp (m^2/s)": three.doffset_dray_parameter,
    "Spreading (m^2/s)": three.spreading,
}))
for time, record in zip(three.travel_times, three.sensitivities):
    print(f"{time:.4f} s, dT/dVp of rows {record.vp_layer_indices}: "
          f"{record.dtravel_time_dvp} s/(m/s)")

###############################################################################
# .. only:: html
#
#    References
#    ----------
#
#    .. bibliography::
#       :style: unsrt
#       :filter: docname in docnames
#
# .. raw:: html
#
#    <br><br>
