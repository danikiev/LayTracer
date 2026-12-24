r"""
03. Reflected waves
===================

This example traces the reflected wave in the five-layer model of
:cite:t:`FangChen2019`. An interactive explorer first steps through the
reflected wave, receiver by receiver. The example then reproduces Figures 3,
4, 8, 9 and 10 of :cite:t:`FangChen2019`, with the axes, ticks and labels of
the paper. LayTracer traces every ray in these figures.
"""

###############################################################################
# Setup
# -----

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# sphinx_gallery_thumbnail_number = 5

GRID = {"color": "0.88", "linewidth": 0.7}
DASHES = {"color": "k", "linestyle": (0, (6, 4)), "linewidth": 0.8}


def paper_ticks(ax):
    """Ticks inside the frame, on all four sides, as in the paper."""
    ax.tick_params(direction="in", top=True, right=True, length=4)


def surface(x):
    """Receivers at the surface at the offsets x."""
    return np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])


###############################################################################
# Step through the reflected wave
# -------------------------------
#
# The model of :cite:t:`FangChen2019` has five layers above a reflector at
# 500 m. Layers 2 and 4 have a constant velocity. In layers 1, 3 and 5, the
# velocity changes linearly with depth, :math:`v = a z + b`. In LayTracer,
# ``Vp`` is the velocity at the top of each layer and ``dVp_dz`` is the
# gradient :math:`a` (see :ref:`gradient-layers`). The paper gives no velocity
# below 500 m. The half-space only makes the bottom of layer 5 a reflector,
# and it does not change the rays. In all the numerical examples of the paper,
# the source is at 10 m depth and the receivers are at the surface.

depth = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
a = np.array([4.0, 0.0, 1.0, 0.0, 1.5, 0.0])
b = np.array([1800.0, 2400.0, 2400.0, 2700.0, 2250.0, 3200.0])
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

###############################################################################
# The explorer below traces the reflected wave to receivers every 10 m. Move
# the slider, press *Play*, or press a button to go to the offset of one of
# the five rays of Figure 9 of :cite:t:`FangChen2019`. The function
# ``offset`` gives these offsets from the reflection angles of the rays, and
# a later section explains it. The table gives the outputs of the ray to the
# selected receiver. Near 2.4 km, a small change of the offset needs a large
# change of :math:`p`, while :math:`q` changes smoothly, as Figure 4 of
# :cite:t:`FangChen2019` shows. A later section reproduces that figure.
#
# Beyond :math:`X_\infty = 2479` m, the reflected wave does not exist, and the
# explorer gives the reason (see :ref:`gradient-layers`). :math:`X_\infty` is
# the offset of the ray with :math:`p = 1/v_M`, which is horizontal at the
# reflector. :math:`v_M = 3000` m/s is the highest velocity along the ray.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

v_max = 3000.0
legs = []
for z_end in (source[2], 0.0):
    stack = lt.build_layer_stack(vel_df, z_end, 500.0)
    keep = stack.h > 0.0  # the stack ends with an empty leg in the half-space
    legs.append(np.column_stack([stack.h, stack.vp, stack.vp_bottom])[keep])
h_leg, v1_leg, v2_leg = np.concatenate(legs).T


def offset(p):
    """Offset (m) of the reflected ray with the ray parameter p (s/m)."""
    p = np.atleast_1d(p)[:, np.newaxis]
    c1 = np.sqrt(1.0 - (p * v1_leg) ** 2)
    c2 = np.sqrt(1.0 - (p * v2_leg) ** 2)
    return np.sum(p * h_leg * (v1_leg + v2_leg) / (c1 + c2), axis=1)


# The reflection angles of the rays of Figure 9 of Fang and Chen (2019)
angles = np.array([1.0, 30.0, 50.0, 85.0, 89.0])
p_angles = np.sin(np.radians(angles)) / v_max
x_angles = offset(p_angles)
x_inf = offset(1.0 / v_max)[0]
print(f"X_inf = {x_inf:.1f} m")

x_line = np.union1d(np.arange(0.0, 2501.0, 10.0), x_angles)
reflected = lt.trace_rays(
    source, surface(x_line), vel_df, reflection=[(500.0, "P")], verbose=False,
    requested=["travel_times", "rays", "ray_parameters", "diagnostics",
               "endpoint_directions", "endpoint_cosines", "doffset_dray_parameter",
               "spreading"],
)
lt.plot.ray_explorer(vel_df, source, surface(x_line), {"Reflection from 500 m": reflected},
                     markers={"X\u221e": x_inf}, presets=x_angles, start=x_angles[2])

###############################################################################
# The five-layer model
# --------------------
#
# The plot below reproduces Figure 3 of :cite:t:`FangChen2019`: the velocity
# of the model as a function of depth. It is a straight line in each layer,
# with a step at each interface.

print(vel_df)
z_line = np.column_stack([depth[:-1], depth[1:]]).ravel()
v_line = np.column_stack([vp[:-1], vp[:-1] + a[:-1] * np.diff(depth)]).ravel()

fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(v_line, z_line, color="k", linewidth=1.5)
for z in depth[1:-1]:
    ax.axhline(z, **DASHES)
labels = [r"$v_1$ = 4$z$+1800", r"$v_2$ = 2400", r"$v_3$ = $z$+2400",
          r"$v_4$ = 2700", r"$v_5$ = 1.5$z$+2250"]
for top, label in zip(depth, labels):
    ax.text(1545.0, top + 45.0, label, va="center", fontsize=12)
ax.set_xlim(1500.0, 3100.0)
ax.set_ylim(500.0, 0.0)
ax.set_xticks([1800, 2200, 2400, 2700, 3000])
ax.set_yticks(np.arange(0, 501, 100))
ax.grid(axis="x", **GRID)
ax.set_axisbelow(True)
paper_ticks(ax)
ax.set_xlabel("Velocity (m/s)")
ax.set_ylabel("Depth (m)")
plt.show()

###############################################################################
# Offset against the ray parameter
# --------------------------------
#
# The plot below reproduces Figure 4 of :cite:t:`FangChen2019`: the offset of
# the reflected wave as a function of the ray parameter :math:`p` and of the
# transformed ray parameter :math:`q`. The reflection angle :math:`\theta` at
# the reflector gives the ray parameter :math:`p = \sin\theta / v_M`. The
# transformed ray parameter is :math:`q = p/\sqrt{1/v_M^2 - p^2} = \tan\theta`.
#
# The offset of a ray is the sum of the offsets of its legs. A leg of
# thickness :math:`h` with the velocities :math:`v_1` and :math:`v_2` at its
# ends has the offset :math:`p\,h\,(v_1 + v_2)/(c_1 + c_2)`, with
# :math:`c = \sqrt{1 - p^2 v^2}`. This one form holds for layers with and
# without a gradient. The function ``offset`` of the explorer section adds the
# offsets of the legs that :func:`~laytracer.model.build_layer_stack` gives,
# down from the source and up to the receiver.
#
# The offsets of reflection angles from 0° to 89° give the receivers.
# LayTracer then traces the rays to these receivers. The black curves show
# the ray parameters ``ray_parameters`` and the values of :math:`q`
# (``diagnostics.final_q``) that LayTracer finds.

theta = np.arange(0.0, 89.01, 0.5)
p_theta = np.sin(np.radians(theta)) / v_max
x_theta = offset(p_theta)
curve = lt.trace_rays(source, surface(x_theta), vel_df, reflection=[(500.0, "P")],
                      requested=["travel_times", "ray_parameters", "diagnostics"],
                      verbose=False)
q_traced = np.array([d.final_q for d in curve.diagnostics])
print(f"Largest difference to p of the reflection angle: "
      f"{np.max(np.abs(curve.ray_parameters - p_theta)):.1e} s/m")
print(f"Largest difference to tan(theta): "
      f"{np.max(np.abs(q_traced - np.tan(np.radians(theta)))):.1e}")

###############################################################################
# The dashed grey curves show the rational function of equation (18) of
# :cite:t:`FangChen2019`,
# :math:`X \approx (\alpha_1 q + \alpha_2 q^2)/(1 + \beta_1 q + \beta_2 q^2)`.
# Its four coefficients follow from the series of :math:`X(q)` at small and
# at large :math:`q` (Appendix C of the paper): :math:`X \approx d_1 q` as
# :math:`q \to 0`, and :math:`X \approx c_0 + c_{-1}/q + c_{-2}/q^2` as
# :math:`q \to \infty`. In this model, no layer of constant velocity has the
# velocity :math:`v_M`, so the offset has a finite limit :math:`c_0`. It is
# the offset :math:`X_\infty` of the explorer.
#
# For a leg with a gradient, :math:`X = (\mu/q)\,(\sqrt{1 + e_1 q^2} -
# \sqrt{1 + e_2 q^2})`, with :math:`\mu = v_M h/(v_2 - v_1)` and
# :math:`e = 1 - v^2/v_M^2` at the ends of the leg. For a leg of constant
# velocity, :math:`X = (h v/v_M)\,q/\sqrt{1 + e q^2}`.


def series_coefficients():
    """Coefficients d1, c0, c-1 and c-2 of the series of X(q)."""
    d1 = c0 = c_m1 = c_m2 = 0.0
    for h, v1, v2 in zip(h_leg, v1_leg, v2_leg):
        e1, e2 = 1.0 - (v1 / v_max) ** 2, 1.0 - (v2 / v_max) ** 2
        at_vmax = [e < 1e-12 for e in (e1, e2)]
        if v2 != v1:
            mu = v_max * h / (v2 - v1)
            d1 += mu * (e1 - e2) / 2.0
            c0 += mu * (np.sqrt(e1) - np.sqrt(e2))
            c_m1 += mu * (float(at_vmax[0]) - float(at_vmax[1]))
            c_m2 += mu / 2.0 * ((0.0 if at_vmax[0] else 1.0 / np.sqrt(e1))
                                - (0.0 if at_vmax[1] else 1.0 / np.sqrt(e2)))
        else:
            d1 += h * v1 / v_max
            c0 += h * v1 / v_max / np.sqrt(e1)
            c_m2 -= h * v1 / v_max / (2.0 * e1**1.5)
    return d1, c0, c_m1, c_m2


d1, c0, c_m1, c_m2 = series_coefficients()
alpha1 = d1
alpha2 = c0 * (c0**2 + d1 * c_m1) / (c_m1**2 - c0 * c_m2)
beta1 = (c0 * c_m1 + d1 * c_m2) / (c0 * c_m2 - c_m1**2)
beta2 = (c0**2 + d1 * c_m1) / (c_m1**2 - c0 * c_m2)
print(f"d1 = {d1:.2f} m, c0 = {c0:.2f} m, c-1 = {c_m1:.2f} m, c-2 = {c_m2:.2f} m")

q_line = np.linspace(0.0, np.tan(np.radians(89.0)), 1000)
x_rational = (alpha1 * q_line + alpha2 * q_line**2) / (1.0 + beta1 * q_line + beta2 * q_line**2)
p_line = q_line / (v_max * np.sqrt(1.0 + q_line**2))

fig, (ax_p, ax_q) = plt.subplots(1, 2, figsize=(9.0, 4.2))
for ax, traced, line in ((ax_p, 1e3 * curve.ray_parameters, 1e3 * p_line),
                         (ax_q, q_traced, q_line)):
    ax.plot(traced, x_theta, color="k", linewidth=1.5)
    ax.plot(line, x_rational, color="0.6", linestyle=(0, (5, 3)), linewidth=1.5)
    ax.set_ylim(0.0, 2500.0)
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    paper_ticks(ax)
ax_p.set_xlim(0.0, 0.4)
ax_p.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
ax_q.set_xlim(0.0, 60.0)
ax_q.set_xticks([0, 20, 40, 60])
ax_p.set_xlabel(r"$p$ (10$^{-3}$ s/m)")
ax_q.set_xlabel(r"$q$")
ax_p.set_ylabel("Offset (m)")
ax_p.text(0.04, 0.97, "(a)", transform=ax_p.transAxes, va="top", fontweight="bold", fontsize=13)
ax_q.text(0.04, 0.97, "(b)", transform=ax_q.transAxes, va="top", fontweight="bold", fontsize=13)
fig.tight_layout()
plt.show()

###############################################################################
# Error of the initial estimate
# -----------------------------
#
# The plot below reproduces Figure 8 of :cite:t:`FangChen2019`. The paper
# solves the rational function for :math:`q` to get the initial estimate of
# :math:`q` at the offset :math:`X` (its equation (19)). The figure shows the
# offset error of this estimate, in metres (black) and in per cent (grey).
# The largest error is about 22 m at 42°, and the largest relative error is
# 4 % at 25°. LayTracer does not use this estimate. It starts its iteration
# from the two linear asymptotes of :math:`X(q)` (see
# :ref:`initial-estimate`), and ``diagnostics.initial_q`` gives its value.

theta8 = np.linspace(1.0, 89.0, 881)
x_true = offset(np.sin(np.radians(theta8)) / v_max)
root = np.sqrt((beta1**2 - 4.0 * beta2) * x_true**2
               + 2.0 * (2.0 * alpha2 - alpha1 * beta1) * x_true + alpha1**2)
q_initial = (beta1 * x_true - alpha1 + root) / (2.0 * (alpha2 - beta2 * x_true))
error = np.abs(offset(q_initial / (v_max * np.sqrt(1.0 + q_initial**2))) - x_true)
print(f"Largest error {error.max():.1f} m at {theta8[error.argmax()]:.1f} deg, largest "
      f"relative error {np.max(100.0 * error / x_true):.2f} % at "
      f"{theta8[np.argmax(error / x_true)]:.1f} deg")

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(theta8, error, color="k", linewidth=1.5)
ax.set_xlim(0.0, 90.0)
ax.set_ylim(0.0, 25.0)
ax.set_xticks(np.arange(0, 91, 10))
ax.grid(**GRID)
ax.set_axisbelow(True)
ax.tick_params(direction="in", top=True, length=4)
ax.set_xlabel("Reflection angle (deg)")
ax.set_ylabel("Error of offset (m)")
ax_right = ax.twinx()
ax_right.plot(theta8, 100.0 * error / x_true, color="0.55", linewidth=1.5)
ax_right.set_ylim(0.0, 5.0)
ax_right.tick_params(direction="in", length=4, colors="0.55")
ax_right.set_ylabel("Error of offset (%)", color="0.55")
fig.tight_layout()
plt.show()

###############################################################################
# Rays of five reflected waves
# ----------------------------
#
# The plot below reproduces Figure 9 of :cite:t:`FangChen2019`. The rays have
# the reflection angles 1°, 30°, 50°, 85° and 89° at the reflector. LayTracer
# traces them to the offsets of these angles, which the buttons of the
# explorer also use. The paper labels the offset of the 30° ray as 469 m,
# which is its offset for a source at the surface. With the source at 10 m,
# as for the other four rays, the offset is 466 m.

fan = lt.trace_rays(source, surface(x_angles), vel_df, reflection=[(500.0, "P")],
                    verbose=False)
print("Offsets (m):", np.round(x_angles, 2))
print(f"Largest difference to p of the reflection angle: "
      f"{np.max(np.abs(fan.ray_parameters - p_angles)):.1e} s/m")

fig, ax = plt.subplots(figsize=(9.6, 2.9))
for ray in fan.rays:
    ax.plot(ray[:, 0], ray[:, 2], color="k", linewidth=1.4)
ax.set_aspect("equal")
ax.set_xlim(-50.0, 2500.0)
ax.set_ylim(500.0, 0.0)
ax.set_xticks(np.concatenate([[0.0], x_angles]))
ax.set_xticklabels(["0", ""] + [f"{x:.0f}" for x in x_angles[1:]])
ax.set_yticks(np.arange(0, 501, 100))
ax.grid(**GRID)
ax.set_axisbelow(True)
paper_ticks(ax)
ax.tick_params(labeltop=True, labelbottom=False)
ax.xaxis.set_label_position("top")
ax.set_xlabel("Offset (m)")
ax.set_ylabel("Depth (m)")
# Reflection angles under the reflection points, kept apart
placed = []
for ray, angle in zip(fan.rays, angles):
    x = ray[np.argmax(ray[:, 2]), 0]
    placed.append(max(x, placed[-1] + 220.0) if placed else x)
    ax.text(placed[-1], 515.0, rf"$\theta$ = {angle:.0f}°", ha="center", va="top",
            fontsize=10)
x_85 = fan.rays[3][np.argmax(fan.rays[3][:, 2]), 0]
ax.plot([x_85, x_85], [500.0, 420.0], color="k", linewidth=0.8)
ax.text(x_85 + 15.0, 445.0, r"$\theta$")
plt.show()

###############################################################################
# Rays in a random model
# ----------------------
#
# The plot below reproduces Figure 10 of :cite:t:`FangChen2019`. The paper
# tests the robustness of the method with 1000 random models. Each layer is
# 10 to 200 m thick, and its velocity at the top and at the bottom is between
# 1500 and 3000 m/s. The reflector is at 1000 m. The figure shows one of these
# models, with ten layers. The paper does not list its values, so the model
# below is read off the figure: the interface depths to about 2 m, and the
# velocities to about 10 m/s. As in the paper, the thinnest layer is 18 m and
# the thickest is 189 m. In some layers, the velocity decreases with depth: in
# the 18-m layer, by 490 m/s.

tops = np.array([0.0, 40.0, 152.0, 278.0, 296.0, 390.0, 529.0, 718.0, 819.0, 838.0])
bottoms = np.append(tops[1:], 1000.0)
v_top = np.array([2330.0, 1940.0, 2820.0, 2820.0, 1520.0,
                  2180.0, 2910.0, 1740.0, 1940.0, 2510.0])
v_bottom = np.array([2670.0, 2420.0, 2320.0, 2330.0, 2320.0,
                     2900.0, 2820.0, 2910.0, 1960.0, 2600.0])
gradient = (v_bottom - v_top) / (bottoms - tops)
random_df = pd.DataFrame({
    "Depth": np.append(tops, 1000.0),
    "Vp": np.append(v_top, 3000.0),
    "Vs": np.append(v_top, 3000.0) / 1.732,
    "Rho": 2500.0,
    "dVp_dz": np.append(gradient, 0.0),
    "dVs_dz": np.append(gradient, 0.0) / 1.732,
})
targets = np.array([500.0, 1000.0, 2000.0])
random_rays = lt.trace_rays(source, surface(targets), random_df,
                            reflection=[(1000.0, "P")], verbose=False)
print(f"Layer thickness from {np.min(bottoms - tops):.0f} to {np.max(bottoms - tops):.0f} m")
print("Travel times (s):", np.round(random_rays.travel_times, 4))

fig, (ax, ax_v) = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True,
                               gridspec_kw={"width_ratios": [2150.0, 403.0], "wspace": 0.0})
for ray in random_rays.rays:
    ax.plot(ray[:, 0], ray[:, 2], color="k", linewidth=1.4)
for z in tops[1:]:
    ax.axhline(z, **DASHES)
    ax_v.axhline(z, **DASHES)
ax.set_xlim(-50.0, 2100.0)
ax.set_ylim(1000.0, 0.0)
ax.set_xticks([0, 500, 1000, 2000])
ax.set_yticks(np.arange(0, 1001, 250))
paper_ticks(ax)
ax.tick_params(labeltop=True, labelbottom=False)
ax.xaxis.set_label_position("top")
ax.set_xlabel("Offset (m)")
ax.set_ylabel("Depth (m)")
z_random = np.column_stack([tops, bottoms]).ravel()
v_random = np.column_stack([v_top, v_bottom]).ravel()
ax_v.fill_betweenx(z_random, 1500.0, v_random, color="0.55", linewidth=0.0)
ax_v.plot(v_random, z_random, color="k", linewidth=0.8)
ax_v.set_xlim(1500.0, 3000.0)
ax_v.set_xticks([1500, 3000])
ax_v.tick_params(direction="in", right=True, labelleft=False, length=4)
ax_v.set_xlabel("Velocity (m/s)")
fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.14)
plt.show()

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
