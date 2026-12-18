r"""
02. Direct waves
================

A direct wave goes from the source to the receiver without a reflection. Its
ray changes direction at each interface, and in a layer with a velocity
gradient it bends continuously. An interactive explorer first steps through
the direct wave in a model with three gradient layers, receiver by receiver.
The example then reproduces Figures 15c and 16b of :cite:t:`FangChen2019`,
with the axes, ticks and labels of the paper. Both models are from
:cite:t:`KimBaag2002`, and LayTracer traces every ray in the figures.
"""

###############################################################################
# Setup
# -----

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# sphinx_gallery_thumbnail_number = 2

GRID = {"color": "0.88", "linewidth": 0.7}
DASHES = {"color": "k", "linestyle": (0, (6, 4)), "linewidth": 0.8}
COLORS = ["black", "red", "blue", "magenta"]


def surface(x):
    """Receivers at the surface at the offsets x (m)."""
    return np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])


def paper_axes(ax, xticks, yticks):
    """Offsets on top, ticks inside the frame and a light grid, as in the paper."""
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    ax.tick_params(direction="in", top=True, right=True, length=4,
                   labeltop=True, labelbottom=False)
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Offset (km)")
    ax.set_ylabel("Depth (km)")


###############################################################################
# Step through the direct wave
# ----------------------------
#
# Model III of :cite:t:`KimBaag2002` has three layers in which the velocity
# changes linearly with depth: :math:`v = 0.1 z + 2` down to 30 km,
# :math:`v = 0.04 z + 4` down to 70 km and :math:`v = 0.01 z + 6.1` below,
# with :math:`v` in km/s and :math:`z` in km. In LayTracer, ``Vp`` is the
# velocity at the top of each layer, in m/s, and ``dVp_dz`` is the gradient,
# in 1/s. The source is at 100 km depth, and each ray is an arc of a circle in
# each layer.
#
# The explorer below traces the direct wave to receivers every 2.5 km. Move
# the slider, press *Play*, or press a button to go to one of the four offsets
# of Figure 16b of :cite:t:`FangChen2019`. The last section of this example
# reproduces that figure. The table gives the outputs of the ray to the
# selected receiver.
#
# The farther the receiver, the more horizontally the ray leaves the source.
# At the offset :math:`X_\infty`, the ray is horizontal at the source. Beyond
# :math:`X_\infty`, the ray would have to leave the source downward, turn
# below it and then cross the layers above. LayTracer traces a ray that turns
# only when both endpoints are in the layer where it turns (see
# :ref:`gradient-layers`), so the explorer gives the reason instead.
# :math:`X_\infty` is the sum of the offsets of the legs with :math:`p = 1/v`
# at the source.
#
# .. only:: latex
#
#    The explorer is interactive, and only the HTML documentation shows it.

tops = np.array([0.0, 30.0, 70.0]) * 1000.0
gradient = np.array([0.1, 0.04, 0.01])
vp_top = gradient * tops + np.array([2.0, 4.0, 6.1]) * 1000.0
gradient_df = pd.DataFrame({
    "Depth": tops,
    "Vp": vp_top,
    "Vs": vp_top / 1.732,
    "Rho": 3000.0,
    "dVp_dz": gradient,
    "dVs_dz": gradient / 1.732,
})

deep_source = np.array([0.0, 0.0, 100000.0])
# The receivers of Figure 16b of Fang and Chen (2019)
offsets_16 = np.array([20.0, 100.0, 180.0, 280.0]) * 1000.0

stack = lt.build_layer_stack(gradient_df, deep_source[2], 0.0)
keep = stack.h > 0.0  # the stack ends with an empty leg in the half-space
h, v1, v2 = stack.h[keep], stack.vp[keep], stack.vp_bottom[keep]
p_limit = 1.0 / v2[-1]
x_limit = np.sum(p_limit * h * (v1 + v2) / (np.sqrt(1.0 - (p_limit * v1) ** 2)
                                             + np.sqrt(1.0 - (p_limit * v2) ** 2)))
print(f"X_inf = {x_limit / 1000.0:.1f} km")

x_line = np.arange(0.0, 300001.0, 2500.0)
line = lt.trace_rays(
    deep_source, surface(x_line), gradient_df, verbose=False,
    requested=["travel_times", "rays", "ray_parameters", "diagnostics",
               "endpoint_directions", "endpoint_cosines", "doffset_dray_parameter",
               "spreading"],
)
lt.plot.ray_explorer(gradient_df, deep_source, surface(x_line), {"Direct wave": line},
                     markers={"X\u221e": x_limit}, presets=offsets_16,
                     start=offsets_16[1])

###############################################################################
# Six layers of constant velocity
# -------------------------------
#
# The plot below reproduces Figure 15c of :cite:t:`FangChen2019`. Model I of
# :cite:t:`KimBaag2002` has six layers of constant velocity above a reflector
# at 42 km. The source is at 28 km depth. The figure shows the direct and the
# reflected rays to receivers at 20, 60, 100 and 300 km. The direct ray to
# 300 km is almost horizontal in the 22-32 km layer of the source. The paper
# gives no velocity below 42 km. The half-space only makes the 42-km interface
# a reflector, and it does not change the rays.

depth = np.array([0.0, 5.0, 10.0, 15.0, 22.0, 32.0, 42.0]) * 1000.0
vp = np.array([5.5, 5.8, 6.2, 6.6, 7.2, 7.9, 8.0]) * 1000.0
crust_df = pd.DataFrame({"Depth": depth, "Vp": vp, "Vs": vp / 1.732, "Rho": 2700.0})

source = np.array([0.0, 0.0, 28000.0])
offsets = np.array([20.0, 60.0, 100.0, 300.0]) * 1000.0
direct = lt.trace_rays(source, surface(offsets), crust_df, verbose=False)
reflected = lt.trace_rays(source, surface(offsets), crust_df, reflection=[(42000.0, "P")],
                          verbose=False)
print("Direct wave, travel times (s):   ", np.round(direct.travel_times, 3))
print("Reflected wave, travel times (s):", np.round(reflected.travel_times, 3))

fig, ax = plt.subplots(figsize=(10.0, 4.9))
for color, ray_direct, ray_reflected in zip(COLORS, direct.rays, reflected.rays):
    for ray in (ray_direct, ray_reflected):
        ax.plot(ray[:, 0] / 1000.0, ray[:, 2] / 1000.0, color=color, linewidth=1.5)
for top, bottom, v in zip(depth[:-1], depth[1:], vp):
    if bottom < depth[-1]:
        ax.axhline(bottom / 1000.0, **DASHES)
    ax.text(300.0, bottom / 1000.0 - 0.4, rf"$v$ = {v / 1000.0:.1f} km/s", va="bottom",
            fontsize=12)
ax.set_xlim(0.0, 340.0)
ax.set_ylim(42.0, 0.0)
paper_axes(ax, [0, 20, 60, 100, 300], depth / 1000.0)
ax.text(-0.06, 1.13, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=14)
fig.subplots_adjust(left=0.08, right=0.97, top=0.84, bottom=0.03)
plt.show()

###############################################################################
# Three layers with velocity gradients
# ------------------------------------
#
# The plot below reproduces Figure 16b of :cite:t:`FangChen2019`: the direct
# rays in Model III, the model of the explorer, to receivers at 20, 100, 180
# and 280 km.

print(gradient_df)
deep = lt.trace_rays(deep_source, surface(offsets_16), gradient_df, verbose=False)
print("Travel times (s):", np.round(deep.travel_times, 3))

fig, ax = plt.subplots(figsize=(5.8, 5.6))
for color, ray in zip(COLORS, deep.rays):
    ax.plot(ray[:, 0] / 1000.0, ray[:, 2] / 1000.0, color=color, linewidth=1.5)
for z in tops[1:]:
    ax.axhline(z / 1000.0, **DASHES)
for z, label in zip([15.0, 50.0, 90.0],
                    [r"$v$ = 0.1z+2", r"$v$ = 0.04z+4", r"$v$ = 0.01z+6.1"]):
    ax.text(179.0, z, label, va="center", fontsize=12)
ax.set_xlim(0.0, 300.0)
ax.set_ylim(110.0, 0.0)
paper_axes(ax, offsets_16 / 1000.0, [0, 30, 70, 100])
ax.text(-0.13, 1.06, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=14)
fig.subplots_adjust(left=0.14, right=0.96, top=0.86, bottom=0.03)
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
