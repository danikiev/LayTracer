r"""
11. Equivalent models
=====================

Two models, or two descriptions of one wave, can give the same results. This
example compares seven such pairs. The first four agree in all outputs, or
differ by known factors, so they test LayTracer. The last three are different
models with the same travel times, for all rays or for some of them. They show
what travel times alone cannot tell apart. Where two results must be equal,
the example stops with an error if they are not.
"""

###############################################################################
# What stays the same
# -------------------
#
# The table names the outputs that are the same in each pair, and those that are
# not. The outputs are the travel time, the ray parameter, :math:`t^*`, the
# geometrical spreading, the curvatures of the wavefront, and the product of
# the transmission and reflection coefficients along the ray, here called the
# coefficients.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 34 30 36
#
#    * - Section
#      - The same
#      - Different
#    * - `1. Interfaces without a contrast`_
#      - all outputs
#      - nothing
#    * - `2. Reflection without a reflector`_
#      - all but the coefficients
#      - the coefficients; for PP, by the factor :math:`|R_{PP}|`
#    * - `3. Source and receiver exchanged`_
#      - all outputs, with normalized coefficients
#      - the displacement coefficients, by a known factor
#    * - `4. Other scale and units`_
#      - the coefficients
#      - the other outputs, by known factors
#    * - `5. Layers in another order`_
#      - all but the coefficients
#      - the coefficients
#    * - `6. Hidden layer`_
#      - the first arrivals
#      - the depth of the refractor, and its reflections
#    * - `7. One homogeneous layer`_
#      - the travel time and the spreading near zero offset
#      - all outputs at larger offsets

###############################################################################
# Setup
# -----
#
# The model has five layers. There are two sources, at depths of 2600 m and
# 800 m, and the receivers are at a depth of 100 m. ``trace`` calculates all
# outputs with a small tolerance. ``compare`` stops the example if an output of
# two results differs by more than 1e-10 of its value. Otherwise, it prints the
# largest relative difference.

from types import SimpleNamespace

import laytracer as lt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cmcrameri import cm

# sphinx_gallery_thumbnail_number = 2

model = pd.DataFrame({
    "Depth": [0.0, 500.0, 1200.0, 2000.0, 3000.0],
    "Vp":    [2000.0, 2800.0, 3600.0, 4300.0, 5200.0],
    "Vs":    [1000.0, 1550.0, 2050.0, 2480.0, 3000.0],
    "Rho":   [2100.0, 2250.0, 2400.0, 2500.0, 2650.0],
    "Qp":    [80.0, 120.0, 200.0, 300.0, 500.0],
    "Qs":    [40.0, 60.0, 100.0, 150.0, 250.0],
})
deep, shallow = np.array([0.0, 0.0, 2600.0]), np.array([0.0, 0.0, 800.0])
x = np.arange(250.0, 10001.0, 250.0)
receivers = np.column_stack([x, np.zeros_like(x), np.full_like(x, 100.0)])
outputs = ["travel_times", "ray_parameters", "tstar", "spreading",
           "wavefront_curvatures", "trans_product"]


def trace(sources, receivers, model, tol=1e-9, **options):
    """Trace a wave with all *outputs* and with normalized coefficients."""
    return lt.trace_rays(sources, receivers, model, tol=tol, max_iter=50,
                         requested=[*outputs, "rays", "sensitivities"],
                         transcoef_method="normalized", verbose=False,
                         **options)


def compare(name, expected, result, skip=(), **factors):
    """Compare two results, with the *factors* by which outputs must differ."""
    largest = 0.0
    for output in outputs:
        if output not in skip:
            right = getattr(expected, output) * factors.get(output, 1.0)
            found = getattr(result, output)
            np.testing.assert_allclose(found, right, rtol=1e-10,
                                       err_msg=f"{name}: {output}")
            largest = max(largest, np.max(np.abs(found / right - 1.0)))
    print(f"{name + ':':38s}{largest:.0e}")


###############################################################################
# 1. Interfaces without a contrast
# --------------------------------
#
# A homogeneous medium stays the same when it is cut into layers. Its rays are
# straight. With the offset :math:`X`, the distance :math:`R` between the
# endpoints, the velocity :math:`v` and the quality factor :math:`Q`, the
# outputs are
#
# .. math::
#
#    T = \frac{R}{v}, \qquad p = \frac{X}{v R}, \qquad t^* = \frac{T}{Q},
#    \qquad L = v R, \qquad \kappa = \frac{1}{R},
#
# where :math:`L` is the spreading and :math:`\kappa` the curvature of the
# wavefront. The coefficients are 1. One layer, two equal layers with an
# interface at 1500 m, and 100 equal layers must all give these values.


def medium(n, gp=0.0, gs=0.0):
    """One medium in *n* layers, with gradients of Vp and Vs (1/s)."""
    z = np.arange(n) * 3000.0 / n
    return pd.DataFrame({
        "Depth": z, "Vp": 2000.0 + gp * z, "Vs": 1100.0 + gs * z,
        "Rho": 2400.0, "Qp": 100.0, "Qs": 50.0,
        "dVp_dz": gp, "dVs_dz": gs})


def straight_rays(v, q):
    """The outputs in a homogeneous medium."""
    R = np.hypot(x, deep[2] - receivers[:, 2])
    return SimpleNamespace(
        travel_times=R / v, ray_parameters=x / (v * R),
        tstar=R / (v * q), spreading=v * R, trans_product=1.0,
        wavefront_curvatures=np.ones((2, 2)) / R[:, None, None])


for phase, v, q in ("P", 2000, 100), ("SV", 1100, 50), ("SH", 1100, 50):
    for n in 1, 2, 100:
        compare(f"{phase} wave, {n} layer(s)", straight_rays(v, q),
                trace(deep, receivers, medium(n), source_phase=phase))

###############################################################################
# The figure compares one layer with two equal layers for the P wave. The rays
# cross the interface without a change of direction, and the curves of the two
# models lie on top of each other. The last curve is the amplitude relative to
# that at the nearest receiver, for a source that radiates equally in all
# directions. It combines three outputs. With the product :math:`C` of the
# normalized coefficients and the frequency :math:`f`, here 10 Hz, the
# amplitude is
#
# .. math::
#
#    A(f) \propto \frac{C}{L} \exp(-\pi f t^*).

fig, axes = plt.subplot_mosaic("AAABBB;CCDDEE", figsize=(10, 7))
for n, name, ax, style in (
        (1, "One layer", axes["A"], {"lw": 4, "alpha": 0.5}),
        (2, "Two equal layers", axes["B"], {"lw": 2, "ls": "--"})):
    result = trace(deep, receivers, medium(n))
    lt.plot.rays_2d(medium(n), result.rays[3::4], ax=ax, sources=deep,
                    receivers=receivers[3::4], layer_colors=[cm.batlow(0.5)],
                    model_alpha=0.35, unit="km", equal_scale=False,
                    xlim=(-0.2, 10.2), ylim=(3, 0))
    ax.set_title(name)
    amplitude = (result.trans_product / result.spreading
                 * np.exp(-np.pi * 10.0 * result.tstar))
    for panel, label, values in (
            ("C", "Travel time (s)", result.travel_times),
            ("D", "Spreading (m²/s)", result.spreading),
            ("E", "Relative amplitude, 10 Hz", amplitude / amplitude[0])):
        axes[panel].plot(x / 1000, values, label=name, **style)
        axes[panel].set(xlabel="Offset (km)", ylabel=label)
        axes[panel].grid(alpha=0.3)
axes["C"].legend()
fig.tight_layout()
plt.show()

###############################################################################
# The layers can also have a dip. Only the ray parameter then differs, because
# it is the slowness along the layers. The derivatives of the travel time
# agree as well: those with respect to the 100 velocities add up to the
# derivative for one layer, and those with respect to the depths of the
# interfaces are zero.

compare("P wave, 100 layers with a dip", straight_rays(2000, 100),
        trace(deep, receivers, medium(100), dip=lt.LayerDip(25.0, 40.0)),
        skip=["ray_parameters"])
one, many = (trace(deep, receivers, medium(n)) for n in (1, 100))
for a, b in zip(one.sensitivities, many.sensitivities):
    np.testing.assert_allclose(b.dtravel_time_dvp.sum(),
                               a.dtravel_time_dvp.sum(), rtol=1e-10)
    assert not b.dtravel_time_dinterface_depths.any()

###############################################################################
# A medium whose velocities grow linearly with depth can be cut in the same
# way. The rays bend, and from the shallow source, most of them go down and
# turn. In the model with 12 layers, they turn in different layers.

compare("Velocity gradient, 1 and 12 layers",
        trace(shallow, receivers, medium(1, 0.8, 0.45)),
        trace(shallow, receivers, medium(12, 0.8, 0.45)))

###############################################################################
# 2. Reflection without a reflector
# ---------------------------------
#
# A mirror at the reflector turns a reflected ray into a direct one. Below the
# reflector, repeat the layers above it in the opposite order, and move the
# receivers to their mirror points. The direct wave in this unfolded model has
# all outputs of the reflection except for the coefficients, because nothing
# reflects there. For PP, the reflection coefficient makes the difference. For
# PS, the direct wave changes from P to S at the depth of the reflector.

reflector = 2000.0
above = model.iloc[:3]
unfolded = pd.concat(
    [above, above.iloc[::-1].assign(Depth=[2000.0, 2800.0, 3500.0])],
    ignore_index=True)
mirrored = receivers * [1, 1, -1] + [0.0, 0.0, 2 * reflector]


def wave(kind, first, second):
    """The itinerary with the phases before and after the reflector."""
    interaction = lt.Interaction(reflector, kind, second)
    return lt.RayItinerary(first, [interaction])


for phase in "SV", "P":
    direct = trace(shallow, mirrored, unfolded,
                   itinerary=wave("transmit", "P", phase))
    reflected = trace(shallow, receivers, model,
                      itinerary=wave("reflect", "P", phase))
    compare(f"P{phase[0]} reflection, unfolded model", direct, reflected,
            skip=["trans_product"])

media = model[["Vp", "Vs", "Rho"]].to_numpy()
r = lt.psv_rt_coefficients(direct.ray_parameters, *media[2], *media[3])
compare("PP with the factor |R_PP|", direct, reflected,
        trans_product=np.abs(r["Rpp"]))

###############################################################################
# The figure shows the PP rays to four receivers. The way up of the reflected
# rays and its mirror image, the lower half of the direct rays, are red.

colors = cm.batlow(np.linspace(0.0, 1.0, len(model)))
picked = slice(3, 16, 4)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
for ax, layers, result, ends, title in (
        (axes[0], model, reflected, receivers, "Reflected wave"),
        (axes[1], unfolded, direct, mirrored, "Direct wave, unfolded model")):
    lt.plot.rays_2d(layers, [], ax=ax, sources=shallow, receivers=ends[picked],
                    layer_colors=colors[:layers["Vp"].nunique()],
                    model_alpha=0.35, equal_scale=False,
                    xlim=(-100, 4200), ylim=(4000, 0))
    for ray in result.rays[picked]:
        ax.plot(ray[:3, 0], ray[:3, 2], color="C0")
        ax.plot(ray[2:, 0], ray[2:, 2], color="C3")
    ax.axhline(reflector, color="k", lw=2)
    ax.set_title(title)
    ax.label_outer()
fig.tight_layout()
plt.show()

###############################################################################
# 3. Source and receiver exchanged
# --------------------------------
#
# A ray takes the same path in both directions, and the reverse of a PS
# reflection is an SP reflection. All outputs agree. The curvatures only change
# places, because those at the source come first. This holds for the
# *normalized* coefficients, which this example uses. The product of the
# displacement coefficients, ``transcoef_method="standard"``, depends on the
# direction: from A to B, it is :math:`\rho_A v_A \cos\theta_A / (\rho_B v_B
# \cos\theta_B)` times that from B to A.

for name, source, forward, backward in (
        ("Direct P wave", deep, None, None),
        ("PS reflection", shallow, wave("reflect", "P", "SV"),
         wave("reflect", "SV", "P"))):
    reverse = trace(receivers, source, model, itinerary=backward)
    reverse.wavefront_curvatures = reverse.wavefront_curvatures[:, ::-1]
    compare(f"{name} and its reverse",
            trace(source, receivers, model, itinerary=forward), reverse)

###############################################################################
# 4. Other scale and units
# ------------------------
#
# Multiply all lengths by :math:`a` and all velocities by :math:`b`. The rays
# keep their shape, and the coefficients keep their values. The travel time and
# :math:`t^*` change by the factor :math:`a/b`, the ray parameter by
# :math:`1/b`, the spreading by :math:`ab` and the curvatures by :math:`1/a`.
# The densities can keep their values, because only their ratios matter. One
# example is a model in the laboratory. Another one is a change of units: in
# kilometres and km/s, :math:`a = b = 0.001`, and the times stay the same.


def scaled(a, b):
    """The model with lengths times *a* and velocities times *b*."""
    return model.assign(Depth=a * model["Depth"], Vp=b * model["Vp"],
                        Vs=b * model["Vs"])


direct = trace(deep, receivers, model)
for name, a, b in ("Laboratory", 1e-4, 0.5), ("Kilometres", 1e-3, 1e-3):
    compare(name, direct,
            trace(a * deep, a * receivers, scaled(a, b), tol=a * 1e-9),
            travel_times=a / b, tstar=a / b, ray_parameters=1 / b,
            spreading=a * b, wavefront_curvatures=1 / a)

###############################################################################
# The tolerance ``tol`` is a length too. For a model in kilometres, its default
# of 1e-4 means 0.1 m instead of 0.1 mm, and the travel times are less accurate.
# Such a model needs ``tol=1e-7`` for the same accuracy.

for unit, a in ("metres", 1.0), ("kilometres", 1e-3):
    default = lt.trace_rays(a * deep, a * receivers, scaled(a, a),
                            verbose=False)
    error = np.abs(default.travel_times - direct.travel_times).max()
    print(f"Default tol, model in {unit}: time error up to {error:.0e} s")

###############################################################################
# 5. Layers in another order
# --------------------------
#
# The travel time is a sum over the layers, and the order of its terms does not
# matter. If two layers between the endpoints change places, all outputs stay
# the same except for the coefficients. The travel times of the direct wave
# cannot tell which layer is the upper one, unless there are receivers between
# the two. The amplitudes can, because the contrasts at the interfaces change.

exchanged = model.iloc[[0, 2, 1, 3, 4]].assign(
    Depth=[0.0, 500.0, 1300.0, 2000.0, 3000.0])
other = trace(deep, receivers, exchanged)
compare("Two layers exchanged", direct, other, skip=["trans_product"])


def draw_profiles(ax, bottom, models, legend="lower left"):
    """Draw the P velocity of *models*, a dictionary {label: model}."""
    for i, (label, layers) in enumerate(models.items()):
        ax.stairs(layers["Vp"], [*layers["Depth"], bottom],
                  baseline=None, orientation="horizontal", lw=2,
                  color=f"C{i}", ls=["-", "--", ":"][i], label=label)
    ax.set(ylim=(bottom, 0), xlabel="Vp (m/s)", ylabel="Depth (m)")
    ax.legend(loc=legend)
    ax.grid(alpha=0.3)


fig, (ax_v, ax) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1, 2])
draw_profiles(ax_v, 3500.0, {"Model": model, "Exchanged": exchanged})
ax.plot(x / 1000, direct.trans_product, lw=2, label="Model")
ax.plot(x / 1000, other.trans_product, "--", lw=2, label="Exchanged")
ax.set(xlabel="Offset (km)", ylabel="Product of the coefficients")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

###############################################################################
# 6. Hidden layer
# ---------------
#
# A refraction survey uses the first arrivals at the surface. Here, 15 m of
# soil and 12 m of weathered rock lie above fresh rock. The head wave along the
# weathered rock is never the first arrival, so this layer is hidden. A model
# without it has the same first arrivals if the thickness of its soil is
#
# .. math::
#
#    h = h_1 + h_2 \sqrt{\frac{v_2^{-2} - v_3^{-2}}{v_1^{-2} - v_3^{-2}}}.
#
# The fresh rock then lies at 20.5 m instead of 27 m. A reflection from it can
# tell the two models apart: at zero offset, it arrives at 51.2 ms instead of
# 52.5 ms. In the figure, the head wave along the weathered rock almost reaches
# the first arrivals at 52 m. With a thickness of more than 12.2 m, this layer
# would no longer be hidden.

h1, h2 = 15.0, 12.0
v1, v2, v3 = 800.0, 1600.0, 3500.0
h = h1 + h2 * np.sqrt((v2**-2 - v3**-2) / (v1**-2 - v3**-2))
three = pd.DataFrame({"Depth": [0.0, h1, h1 + h2], "Vp": [v1, v2, v3],
                      "Vs": [400.0, 800.0, 1900.0]})
two = three.iloc[[0, 2]].assign(Depth=[0.0, h])
print(f"Fresh rock at {h1 + h2:.1f} m or {h:.1f} m, reflection at "
      f"{2000 * (h1 / v1 + h2 / v2):.1f} ms or {2000 * h / v1:.1f} ms")

offsets = np.arange(1.0, 151.0)
geophones = offsets[:, None] * [1.0, 0.0, 0.0]


def arrivals(layers, **options):
    """Travel times from a shot at the surface (ms)."""
    return 1000 * lt.trace_rays(
        np.zeros(3), geophones, layers, tol=1e-9, max_iter=50,
        verbose=False, **options).travel_times


first = arrivals(three, first_arrival=True)
first_two = arrivals(two, first_arrival=True)
np.testing.assert_allclose(first_two, first, rtol=1e-10)
hidden = arrivals(three, itinerary=lt.RayItinerary(
    "P", [lt.Interaction(h1, "head", "P")]))

fig, (ax_v, ax) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1, 2])
draw_profiles(ax_v, 35.0, {"Three layers": three, "Two layers": two})
ax.plot(offsets, first, lw=5, alpha=0.5,
        label="First arrivals, three layers")
ax.plot(offsets, first_two, "--", label="First arrivals, two layers")
ax.plot(offsets, hidden, color="0.4", lw=1,
        label="Head wave along the weathered rock")
ax.set(xlabel="Offset (m)", ylabel="Travel time (ms)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

###############################################################################
# 7. One homogeneous layer
# ------------------------
#
# Near zero offset, a stack of layers acts like one homogeneous layer that has
# the same vertical time :math:`T_0` and the rms velocity of the stack. With the
# vertical paths :math:`h_k` in the layers,
#
# .. math::
#
#    T_0 = \sum_k \frac{h_k}{v_k}, \qquad
#    v_\mathrm{rms}^2 = \frac{1}{T_0} \sum_k h_k v_k, \qquad
#    T(X) \approx \sqrt{T_0^2 + X^2 / v_\mathrm{rms}^2}.
#
# At zero offset, the spreading is also the same,
# :math:`v_\mathrm{rms}^2 T_0`. But the vertical path is
# :math:`v_\mathrm{rms} T_0` = 2583 m instead of 2500 m, so the source seems to
# be 83 m too deep. The average velocity, :math:`\sum_k h_k / T_0`, gives the
# right depth, but its times are less accurate.

paths = np.diff([100.0, 500.0, 1200.0, 2000.0, 2600.0])
speeds = model["Vp"].to_numpy()[:4]
t0 = np.sum(paths / speeds)
rms, average = np.sqrt(np.sum(paths * speeds) / t0), paths.sum() / t0
print(f"T0 = {t0:.4f} s, rms velocity {rms:.0f} m/s, "
      f"average {average:.0f} m/s, path {rms * t0:.0f} m")

ratio = np.geomspace(0.05, 4.0, 60)
ends = np.column_stack([2500.0 * ratio, np.zeros(60), np.full(60, 100.0)])
exact = trace(deep, ends, model).travel_times
fig, (ax_v, ax) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[1, 2])
profiles = {"Model": model}
for i, (name, v) in enumerate({"rms": rms, "average": average}.items(), 1):
    profiles[name] = pd.DataFrame({"Depth": [0.0], "Vp": [v]})
    error = np.hypot(t0, 2500.0 * ratio / v) / exact - 1.0
    ax.loglog(ratio, error, color=f"C{i}", ls=["-", "--", ":"][i], lw=2,
              label=f"{name} velocity")
draw_profiles(ax_v, 3000.0, profiles, legend="upper right")
ax.set(xlabel="Offset / vertical path", ylabel="Relative error of the time")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
plt.show()

###############################################################################
# With the rms velocity, the error first grows with the fourth power of the
# offset. It is less than 0.1 % up to an offset of 0.4 times the vertical path,
# and 1.2 % where the two are equal. With the average velocity, it first grows
# with the second power.
