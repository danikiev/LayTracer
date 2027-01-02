.. _methodology:

===========
Methodology
===========

This chapter presents the theoretical foundations of the ray tracing algorithm implemented in LayTracer.

----

Two-point ray tracing problem
=============================

Given a horizontally layered velocity model with :math:`N` constant-velocity
layers and two points—a source S at :math:`(x_s, z_s)` and a receiver R at
:math:`(x_r, z_r)`—the task is to find the ray path connecting them that
satisfies **Snell's law** at every interface:

.. math::
   p = \frac{\sin \theta_k}{v_k} = \text{const}

where :math:`p` is the **horizontal slowness** (ray parameter) and :math:`\theta_k`
is the ray angle from vertical in layer :math:`k`.  A layer can also have a
velocity that changes linearly with depth; see :ref:`gradient-layers`.

An interface belongs to the layer below it.  A point within :math:`10^{-9}` m
of an interface counts as a point on it, so that a rounding error of its depth
does not select its layer.  If S and R lie on the same interface, a horizontal
ray between them therefore runs in the layer below.  For the ray in the layer
above, move both points up, for example by 1 mm.  If the layer above is faster,
``first_arrival=True`` gives the wave that runs in it along the interface.

----

Phase and polarization convention
=================================

For each source-receiver pair, LayTracer uses a local ray coordinate
system. The radial axis lies in the horizontal source-receiver direction,
the vertical axis is normal to the horizontal interfaces, and the
transverse axis is perpendicular to this radial-vertical plane.

The scalar ray-tracing equations are phase agnostic once the appropriate
layer velocity is selected: :math:`v_P` for P waves and :math:`v_S` for
both SV and SH waves. Thus SV and SH share the same ray path, ray
parameter, travel time, geometrical spreading, and :math:`t^*` in
isotropic layered media. They differ only in polarization and interface
coefficients: SV belongs to the coupled P-SV system, whereas SH is the
transverse, decoupled shear mode.

----

Prescribed phase itineraries
============================

LayTracer solves a branch selected by the caller.  A
:class:`~laytracer.RayItinerary` is an ordered sequence of interface
interactions.  ``reflect`` reverses vertical propagation direction and
``transmit`` retains it; each interaction also specifies the phase on the
outgoing leg.  Every monotonic segment is split into atomic physical-layer
legs, so a layer crossed more than once contributes more than once to the
offset and traveltime while retaining one physical model-parameter index.

The legacy ``reflection`` and ``refraction`` tuple arguments compile to the
same representation for each source-receiver pair.  In that legacy spelling,
``refraction`` denotes a prescribed transmission or mode conversion, not a
head wave, and acts wherever the path crosses its depth.  Head waves have
their own interaction kind, ``head``, described in the next section.  Apart
from the first-arrival mode of that section, the solver does not perform
branch discovery or automatic phase search.

The path must exist.  If the endpoints cannot be connected in the prescribed
order, LayTracer raises a ``ValueError``, for example for a receiver below the
reflector of a wave that comes from above, or for an S leg in a fluid (see
:ref:`fluid-layers`).  With ``dip``, the outputs of such a pair are NaN instead
(see :ref:`dipping-layers`).  They are also NaN where the path exists but no ray
follows it, for example for a head wave short of its critical distance.

----

.. _head-waves-first-arrivals:

Head waves and first arrivals
=============================

A ray cannot turn inside a flat layer of constant velocity.  The first arrival
between two points is therefore the direct wave or a head wave.  In a layer
with a velocity gradient, a ray can turn, and a wave can also run along an
interface where the velocity has no jump (see :ref:`gradient-layers`).  A
head wave of one phase runs along an interface at depth :math:`d` in the layer
beyond it: in the layer below :math:`d` if both endpoints are above :math:`d`,
and in the layer above :math:`d` if both endpoints are below it.  Let
:math:`v_n` be the velocity of that layer, and let :math:`h_k` and :math:`v_k`
be the thicknesses and velocities of the legs between the endpoints and the
interface.  The head wave has the closed form

.. math::
   p = \frac{1}{v_n}, \qquad
   T = \frac{X}{v_n} + \sum_k h_k \sqrt{\frac{1}{v_k^2} - \frac{1}{v_n^2}},

with the critical distance and the length of the path along the interface

.. math::
   X_{\mathrm{crit}} = \sum_k h_k \tan\theta_k, \quad
   \sin\theta_k = \frac{v_k}{v_n}, \qquad
   L = X - X_{\mathrm{crit}}.

The head wave exists only if every :math:`v_k < v_n` and
:math:`X \ge X_{\mathrm{crit}}`.  At :math:`X = X_{\mathrm{crit}}` its time
equals that of the critically reflected wave.  An endpoint on the interface
has a leg of zero length.

In an itinerary, ``Interaction(depth, "head", phase)`` with the source phase
describes this head wave.  LayTracer evaluates the closed form without a root
solve, and the diagnostics report ``method="head_wave"``.
Where the head wave does not exist, its outputs are NaN and its ray path is
empty.  The attenuation operator adds :math:`L/(v_n Q_n)` for the path along
the interface.  The sensitivities use the leg derivatives of
`Fixed-topology analytic sensitivities`_ at :math:`p = 1/v_n` and add

.. math::
   \frac{\partial T}{\partial v_n} = -\frac{L}{v_n^2}, \qquad
   \frac{\partial p}{\partial v_n} = -\frac{1}{v_n^2}.

In layers of constant velocity, the ray parameter does not depend on the
geometry.  Therefore :math:`\partial X/\partial p` is infinite, and all other
ray-parameter derivatives are zero.

With ``first_arrival=True``, :func:`~laytracer.trace_rays` traces the direct
wave, evaluates every head wave that exists, and returns the earliest.  In a
model with gradients, the direct wave includes its rays that turn, and the
head waves include all `Waves along interfaces`_.  If waves have the same
time, as the head waves above and below a symmetric low-velocity channel, the
direct wave comes first, and then the wave along the deepest interface.  The
``branches`` output is -1 for the direct wave, or the row of the head-wave
interface in the ``Depth`` column.  Each phase is traced on its own velocity,
without mode conversion.  The result is the first-arrival time that an eikonal
solver computes on a grid of Vp or Vs, but LayTracer computes it from rays,
without a grid.
A velocity gradient split into thin layers of constant velocity gives a chain
of head waves.  As the layers get thinner, their first arrival approaches that
of the gradient layer, which the columns ``dVp_dz`` and ``dVs_dz`` describe
exactly.  :ref:`sphx_glr_examples_06_gradient_layers.py` compares the two.

.. _converted-head-waves:

Converted head waves
--------------------

An interface couples P and SV waves.  The leg to the interface, the part along
it and the leg away from it can therefore have different phases.  These three
phases name the wave: P-P-SV runs along the interface as a P wave and leaves
it as an SV wave.  In an itinerary, ``interface_phase`` is the phase along the
interface.  Without it, the wave keeps the phase that meets the interface:

.. code-block:: python

   # P-P-SV
   RayItinerary("P", [Interaction(2000.0, "head", "SV")])
   # SV-P-SV
   RayItinerary("SV", [Interaction(2000.0, "head", "SV", interface_phase="P")])
   # P-P-P that changes to SV at 800 m, on its way to the receiver
   RayItinerary("P", [Interaction(2000.0, "head", "P"),
                      Interaction(800.0, "transmit", "SV")])

``"transmit"`` interactions convert the wave at other interfaces, before and
after the head wave.  An itinerary with a head wave has no second one and no
reflections.

The closed form stays the same.  :math:`v_k` is now the velocity of the phase
that the wave has in the layer, and :math:`v_n` the velocity of the phase along
the interface.  The wave runs on the side of the interface where :math:`v_n`
is larger.  It exists under the same two conditions, every :math:`v_k < v_n`
and :math:`X \ge X_{\mathrm{crit}}`, but they now allow more:

- **Endpoints on both sides of the interface.**  An S leg is slower than a P
  wave in the same layer.  The waves SV-P-P and SV-P-SV can therefore start
  below the interface, run along it in the same layer and leave it upward.
- **Fluid layers.**  A P leg can cross a layer with :math:`v_S = 0`.  The wave
  P-SV-P runs along a hard sea floor as an S wave (see :ref:`fluid-layers`).

At :math:`X = X_{\mathrm{crit}}`, the time equals that of the ray with the same
legs that reflects at the interface, or crosses it if it lies between the
endpoints.

Let :math:`\eta = \sqrt{1/v^2 - p^2}` be the vertical slowness of a phase.  The
waves P-P-P and P-P-SV have the same :math:`p`, so the delay between them,

.. math::
   T_{\text{P-P-SV}} - T_{\text{P-P-P}} =
   \sum_k h_k \left(\eta_{S,k} - \eta_{P,k}\right),

does not depend on the offset.  It comes only from the layers between the
interface and the receiver.  Such converted refractions are used for S-wave
statics (:cite:t:`MeulenbroekHearn2011`).

Each derivative of the time belongs to the P or the S velocity of a layer, by
the phase of the leg there.  With the vertical slownesses
:math:`\eta_{\mathrm{in}}` and :math:`\eta_{\mathrm{out}}` of the waves that
meet and leave the interface, the derivative with respect to its depth is

.. math::
   \frac{\partial T}{\partial d} =
   s_{\mathrm{in}}\,\eta_{\mathrm{in}} + s_{\mathrm{out}}\,\eta_{\mathrm{out}},

where :math:`s` is 1 for a leg above the interface and -1 for a leg below it.

LayTracer does not search for these waves: the itinerary names them, and
``first_arrival=True`` leaves them out.  The phase along the interface can also
run on its slower side.  This wave never arrives earlier, and LayTracer does
not trace it.  Nor does it trace a wave along the top of the model, which is
not an interface.

:ref:`sphx_glr_examples_05_head_waves_first_arrivals.py` shows converted head
waves, and :ref:`comparison-head-waves` compares all eight combinations with
exact times and two other codes.

.. _head-wave-amplitude:

Head-wave amplitude
-------------------

A head wave is not a zero-order ray.  It comes from the branch point of the
plane-wave reflection coefficient :math:`R(p)` at :math:`p^* = 1/v_n`, where
the vertical slowness :math:`\eta_n` in the layer beyond the interface is
zero.  Near this point :math:`R` changes linearly with :math:`\eta_n`, and the
leading term of the head wave has an extra factor :math:`1/\omega`
(:cite:t:`CervenyRavindra1971`).  If both legs are in one layer of velocity
:math:`v_1`, and the point source has unit amplitude at 1 m, the amplitude
is

.. math::
   A_{\mathrm{head}} = \frac{\left|\partial R/\partial\eta_n\right| p^*}
                            {\omega\,\eta_1\,X^{1/2}\,L^{3/2}},
   \qquad
   \eta_1 = \sqrt{\frac{1}{v_1^2} - \frac{1}{v_n^2}},

with :math:`R = R_{PP}` for a P head wave and the derivative taken at
:math:`\eta_n = 0`.  For legs through several layers, see
:cite:t:`CervenyRavindra1971`.

A converted head wave comes from the coefficient for the phases that meet and
leave the interface, at the branch point of the phase along it.  P-P-SV and
P-SV-SV, for example, come from the two branch points of :math:`R_{PS}` at the
slownesses of the P and the S wave along the interface.  If the interface lies
between the endpoints, the transmission coefficient takes the place of
:math:`R`.

The formula fails near the critical distance.  As :math:`L \to 0` it grows
without bound, while the true amplitude stays finite.  There the head wave
and the reflected wave arrive within about one period of each other and
interfere.  The zero-order amplitude of the reflected wave is not reliable
there either, because :math:`R` changes fast near :math:`p^*`.  The formula
holds only where the head wave arrives more than about one period before
the reflected wave.  At a higher frequency, this zone starts closer to
:math:`X_{\mathrm{crit}}`.  Farther out, the head wave can be the first
arrival and still be much weaker than the reflected wave.

The spreading and the coefficient products of LayTracer do not depend on
frequency, so they are NaN for a head wave.  See
:ref:`sphx_glr_examples_05_head_waves_first_arrivals.py` for the amplitudes
of one model and where the formula fails.

----

Dimensionless ray parameter
===========================

:cite:t:`FangChen2019` introduce a dimensionless parameter

.. math::
   q = \sqrt{\frac{p^2}{1/v_{\max}^2 - p^2}}
     = \frac{p\,v_{\max}}{\sqrt{1 - p^2\,v_{\max}^2}}

where :math:`v_{\max} = \max_k v_k`.  The inverse relation is

.. math::
   p = \frac{q}{v_{\max}\,\sqrt{1 + q^2}}

Key advantages:

- :math:`q \in [0, \infty)` maps the full range of valid take-off angles
- The offset function :math:`X(q)` is well-behaved (monotonically increasing,
  smooth, avoids singularities near the critical angle)

----

Offset equation
===============

The total horizontal distance (offset) :math:`X` traversed by a ray through
:math:`N` layers is (Eq. 3 of :cite:t:`FangChen2019`):

.. math::
   X(q) = \sum_{k=1}^{N} \frac{q\,\lambda_k\,h_k}
          {\sqrt{1 + (1 - \lambda_k^2)\,q^2}}

where :math:`\lambda_k = v_k / v_{\max}` and :math:`h_k` is the thickness of the
:math:`k`-th traversed layer.

First derivative
----------------

.. math::
   \frac{\mathrm{d}X}{\mathrm{d}q}
   = \sum_{k=1}^{N} \frac{\lambda_k\,h_k}
     {\bigl[1 + (1 - \lambda_k^2)\,q^2\bigr]^{3/2}}

Second derivative
-----------------

.. math::
   \frac{\mathrm{d}^2X}{\mathrm{d}q^2}
   = -3\,q\,\sum_{k=1}^{N}
     \frac{(1 - \lambda_k^2)\,\lambda_k\,h_k}
     {\bigl[1 + (1 - \lambda_k^2)\,q^2\bigr]^{5/2}}

----

.. _initial-estimate:

Asymptotic initial estimate
===========================

Two linear asymptotes of :math:`X(q)` provide an efficient initial guess
(see "Initial estimate of q" in :cite:t:`FangChen2019`):

**Near-field** (:math:`q \to 0`):

.. math::
   X \approx m_0\,q, \qquad m_0 = \sum_k \lambda_k\,h_k

**Far-field** (:math:`q \to \infty`):

.. math::
   X \approx m_\infty\,q + b_\infty

where

.. math::
   m_\infty = \sum_{k:\,\lambda_k=1} h_k, \qquad
   b_\infty = \sum_{k:\,\lambda_k<1}
              \frac{\lambda_k\,h_k}{\sqrt{1 - \lambda_k^2}}

The initial estimate :math:`q_0` is chosen from the appropriate asymptote
based on whether the target offset :math:`X_R` falls in the near-field
or far-field regime.

----

Quadratic Newton iteration
==========================

The two-point problem :math:`X(q) = X_R` is solved by second-order
Newton iteration (see :cite:t:`FangChen2019`).  At each
step, :math:`X(q)` is expanded to second order about the current iterate
:math:`q_i`:

.. math::
   \tfrac{1}{2}\,X''(q_i)\,\Delta q^2 + X'(q_i)\,\Delta q
   + \bigl[X(q_i) - X_R\bigr] = 0

This quadratic equation in :math:`\Delta q` yields two roots.  The root
minimising :math:`|X(q_i + \Delta q) - X_R|` is selected.  With
:math:`A = \tfrac{1}{2}X''(q_i)`, :math:`B = X'(q_i) > 0` and
:math:`C = X(q_i) - X_R`, the roots are evaluated as :math:`C/Q` and
:math:`Q/A`, where :math:`Q = -\tfrac{1}{2}\bigl(B + \sqrt{B^2 - 4AC}\bigr)`.
Near convergence and in the far field :math:`4|AC| \ll B^2`; the textbook form
:math:`(-B \pm \sqrt{B^2 - 4AC})/(2A)` then cancels to a zero step, whereas
:math:`C/Q` approaches the Newton step :math:`-C/B`.  LayTracer takes this
Newton step if :math:`A = 0` or if the quadratic has no real root with
:math:`q_i + \Delta q > 0`, and halves :math:`q_i` if the step does not keep
:math:`q` positive.  The iteration is
usually rapid, but convergence is not inferred from a fixed iteration count;
the independently recomputed endpoint residual below is the acceptance test.

----

Safeguarding and numerical diagnostics
======================================

The production solve accepts a quadratic-iteration result only after
independently recomputing :math:`X(q)-X_R`.  If the requested offset tolerance
is not met, monotonicity of :math:`X(q)` is used to construct a bracket on
:math:`q\in[0,\infty)` and Brent's method supplies a safeguarded root.  The
returned :class:`~laytracer.SolveDiagnostics` record identifies the accepted
route (``q_newton`` or ``q_brentq``), primary and fallback iteration counts,
initial and final :math:`q` and :math:`p`, signed and absolute endpoint
residuals, the criticality margin
:math:`1-pv_{\max} = 1/\bigl(\sqrt{1+q^2}\,(\sqrt{1+q^2}+q)\bigr)`, evaluated in
this form to avoid cancellation near grazing incidence, and the dimensionless
logarithmic slope

.. math::
   \kappa_q = \left|\frac{q}{X}\frac{\mathrm{d}X}{\mathrm{d}q}\right|.

Diagnostics are opt-in and do not allocate per-ray diagnostic objects for
ordinary calls.  Invalid itineraries and missing properties required by a
requested output raise an explicit exception; they are not reported as a
successful trace.

----

.. _batch-solver:

Batch solver
============

One ray needs only a few arithmetic operations per layer.  If each ray is
computed alone, the fixed cost of the NumPy calls takes nearly all of the
time.  :func:`~laytracer.trace_rays` shares this cost: it solves the offset
equation for many source--receiver pairs in one calculation.

The pairs whose paths have the same interactions have offset equations of the
same form.  With one row :math:`k` for each layer and wave type (P or S), and
one column :math:`j` for each pair, they are

.. math::
   X_j(q_j) = \sum_k \frac{\lambda_{kj}\,h_{kj}\,q_j}
                          {\sqrt{1 + (1-\lambda_{kj}^2)\,q_j^2}},
   \qquad
   \lambda_{kj} = \frac{v_k}{v_{\max,j}},

where :math:`v_{\max,j}` is the largest velocity on the path of the pair.  The
thickness :math:`h_{kj}` is the sum over the legs that cross the layer with
this wave type, and zero if there is none.  Each column starts from the
initial estimate above and takes the steps of the quadratic Newton iteration,
always with the root :math:`C/Q`, until it meets the offset tolerance.  The
times and the other outputs are then sums over the rows, with the equations of
the sections below.  A vertical ray needs no iteration, because its solution is
:math:`q_j = 0`.  Its outputs that depend on :math:`p/X` use the limit
:math:`1/X_p` of this ratio (see :ref:`wavefront-at-endpoints`).

The time of a head wave is :math:`X/v_n` plus one term for the source and one
for the receiver (see `Head waves and first arrivals`_).  For an itinerary with
a head wave, the batch solver computes these terms once for each different
depth of the endpoints.  For first arrivals, it computes them once for each
endpoint and interface, and keeps the earliest wave of each pair.

The derivatives of `Fixed-topology analytic sensitivities`_ need no further
solution.  They are products of :math:`h_{kj}` with functions of :math:`v_k`,
:math:`p_j`, :math:`\partial X/\partial p` and the cosine of the ray in the
layer.  A deeper interface makes a leg longer above it and shorter below it, so
each leg adds the difference of two rows to the derivatives with respect to its
depth.  For the diagnostics, the solver keeps the initial estimate, the number
of iterations and the final residual of each column.  Each ray then gets its
own records with these values, and the creation of the records takes most of
the time.

In layers with a velocity gradient, the paths without a turning point have the
offset equation of `Legs without a turning point`_, with one row for each layer
of each leg.  The solution is the same iteration.  An arc in the layer of both
endpoints has a closed form, and a wave along an interface has one term for the
source and one for the receiver, like a head wave.

A ray that turns in another layer needs a search, because a branch can reach
the offset of the receiver several times, or never (see :ref:`turning-rays`).
Along a branch, the sum over the legs decreases with :math:`u`, and the term of
the turning layer increases.  Between two turning velocities
:math:`u_1 < u_2`, the offset therefore has the strict limits

.. math::
   \sum_k n_k X_k(u_2) + \frac{2\sqrt{u_1^2 - v_e^2}}{|g_m|}
   \;\le\; X(u) \;\le\;
   \sum_k n_k X_k(u_1) + \frac{2\sqrt{u_2^2 - v_e^2}}{|g_m|}.

The derivative :math:`\partial X/\partial u` is also the difference of two
terms, and divided by :math:`u`, both decrease.  Their values at :math:`u_1` and
:math:`u_2` show whether :math:`X(u)` can have a fold between them.  The solver
starts with whole branches and uses these limits:

- if they exclude the offset of the receiver, the interval has no ray;
- if :math:`X(u)` has no fold, the interval has at most one ray, and a Newton
  iteration that cannot leave the interval finds it;
- all other intervals are divided into two.

This needs no samples of the branch, and it misses no ray, even close to a
fold.  In the first and the last layer, which have no far edge, the search ends
at :math:`u^2 = u_0^2 + (g_m X/2)^2`, because all rays that turn at a higher
velocity have a larger offset.

The path of a ray in a layer with a gradient is an arc, and the number of its
points depends on its angle.  The solver computes the points of all arcs in one
long list, and then divides the list into the paths.  Half of the angle of an
arc, :math:`\delta`, follows from the length of its chord.  For a leg with the
horizontal step :math:`\Delta x` and the thickness :math:`h`,

.. math::
   \sin\delta = \tfrac{1}{2}\,p\,|g|\sqrt{\Delta x^2 + h^2}.

The derivatives need no further solution here either: they are the closed forms
of :ref:`gradient-layers`, with one row for each layer of each leg.

``branch_edge_distance`` in the diagnostics needs the offsets at which a branch
folds back (see :ref:`caustics`).  There, :math:`\partial X/\partial u = 0`, or

.. math::
   F(u) = |g_m| \sum_k \frac{n_k h_k\,(v_{a,k} + v_{b,k})}
                            {R_{s,k}\,(R_{f,k} + R_{s,k})}\;
          \frac{R_e}{R_{f,k}} = 2, \qquad R = \sqrt{u^2 - v^2},

where the indices :math:`f` and :math:`s` mean the faster and the slower end of
a leg, and :math:`R_e` belongs to :math:`v_e`.  The first factor decreases with
:math:`u`, and the second one changes in one direction only.  Their values at
:math:`u_1` and :math:`u_2` therefore give strict limits for :math:`F` between
them.  The solver divides a branch into intervals until these limits exclude 2,
or until an interval is very narrow.  A fold lies between an interval with
:math:`F < 2`, where the offset increases, and one with :math:`F > 2`.  The folds
depend only on the depths of the endpoints and on the turning layer, so the
solver finds them once for all rays that have these in common.

The result of a pair does not depend on the pairs that are solved with it, not
even in the last digit.  A column that meets the tolerance keeps its
:math:`q_j` while the others iterate, and the sums always add the rows in the
same order.  A call therefore gives the same numbers for every size of the
tiles and every number of workers.

The batch solver covers all outputs and all layers, also fluid and dipping ones.
LayTracer traces only special pairs ray by ray:

- pairs without a path, and pairs that need the bracketed root of the last
  section;
- offsets within rounding of the first ray, the last ray or a fold of a branch;
- waves along an interface from an endpoint on it;
- direct waves with diagnostics in a model in which a layer with a gradient
  continues the velocity line of the layer above it, because the rays that turn
  in the two layers are then one family.

Both ways use the same equations.  Their results agree within rounding, with
relative differences below about :math:`10^{-12}`, or :math:`10^{-11}` for the
derivative of :math:`p` with respect to the dip, where large terms cancel.  In
layers with a gradient, they are below about :math:`10^{-10}`, but the
coefficients near grazing incidence can differ by :math:`10^{-8}`.  For a ray
that turns in another layer, ``iterations`` and ``initial_ray_parameter`` in the
diagnostics describe the search that found it, so they differ.

----

Travel time
===========

Once the ray parameter :math:`p` is determined, the travel time through
each layer is

.. math::
   \Delta t_k = \frac{h_k}{v_k^2\,\eta_k}

where :math:`\eta_k = \sqrt{1/v_k^2 - p^2}` is the vertical slowness in
layer :math:`k`.  The total travel time is :math:`t = \sum_k \Delta t_k`.

Near grazing incidence, where :math:`p\,v_{\max} \to 1`, the difference under
the root cancels.  Each leg is therefore evaluated from :math:`q`, with
:math:`\lambda_k = v_k/v_{\max}` and

.. math::
   1 - p^2 v_k^2 = \frac{1 + (1-\lambda_k^2)\,q^2}{1 + q^2},
   \qquad
   \Delta t_k = \frac{h_k\sqrt{1+q^2}}{v_k\sqrt{1 + (1-\lambda_k^2)\,q^2}}.

The horizontal step of the leg, :math:`h_k\lambda_k q/\sqrt{1 + (1-\lambda_k^2)\,q^2}`,
is the corresponding term of :math:`X(q)`, so the ray path ends at the solved
offset.  The same cosines are used for :math:`t^*`, the geometrical spreading,
the interface coefficients and the sensitivities below.  Legs in a layer with
a velocity gradient have the forms of :ref:`gradient-layers`.

----

Fixed-topology analytic sensitivities
=====================================

Ray tracing predicts an arrival time; many practical tasks also need to know
*why* that prediction changes.  For example, an event locator needs the
Jacobian of travel time with respect to source position for a Gauss--Newton
update, and a network-design or uncertainty study needs the Jacobian with
respect to layer velocities and interface depths.  Those Jacobians turn small
model perturbations into predicted arrival-time perturbations,

.. math::
   \delta\mathbf{t} \approx \mathbf{J}_m\,\delta\mathbf{m}
   + \mathbf{J}_x\,\delta\mathbf{x}.

They also permit first-order propagation of velocity-model uncertainty into an
arrival-time covariance, for example
:math:`\mathbf{C}_t = \mathbf{J}_m\mathbf{C}_m\mathbf{J}_m^\mathsf{T} + \mathbf{C}_{\mathrm{pick}}`.
Without analytic derivatives, each column of these matrices normally requires
several perturbed ray traces; the resulting finite differences are slower and
can be noisy when the nonlinear ray solve is poorly conditioned.

LayTracer therefore differentiates the *already solved* ray.  ``"Fixed
topology"`` means that, over the small perturbation being considered, the ray
retains the same ordered sequence of layer legs, phase conversions, and
reflections.  It is the appropriate local approximation for a specified
arrival (for example, a PP reflection from a selected interface) rather than
an automatic comparison or switch between competing branches.  LayTracer
returns the derivatives; selecting phases, defining an objective function, and
performing the inversion remain the caller's responsibility.

The ray parameter must change when a velocity, interface, source, or receiver
is perturbed so that the ray still joins the same endpoints.  For atomic leg
:math:`j`, define

.. math::
   c_j=\sqrt{1-p^2v_j^2},\qquad
   X_p=\sum_j\frac{h_jv_j}{c_j^3}.

Here :math:`p` is the physical horizontal slowness (the cosines :math:`c_j` are
evaluated from :math:`q` as in the travel-time section), :math:`h_j` and :math:`v_j`
are the leg thickness and phase velocity, and :math:`X_p` measures the local
change in offset with ray parameter.  If :math:`X_m` and :math:`T_m` denote the
partial offset and travel-time changes at fixed :math:`p`, implicit
differentiation of the endpoint-offset constraint and Fermat stationarity give

.. math::
   \frac{\mathrm{d}p}{\mathrm{d}m}=-\frac{X_m}{X_p},\qquad
   \left.\frac{\mathrm{d}T}{\mathrm{d}m}\right|_X=T_m-pX_m.

The first expression is the small refraction-angle adjustment required to keep
the endpoints fixed.  The second is the corresponding travel-time derivative:
the direct effect of changing the parameter plus the effect of re-bending the
ray, without tracing a separate perturbed ray.

After this fixed-offset correction, the per-leg velocity and vertical-thickness
building blocks reduce to

.. math::
   \frac{\mathrm{d}T}{\mathrm{d}v_j}
   =-\frac{h_j}{v_j^2c_j},\qquad
   \frac{\mathrm{d}T}{\mathrm{d}h_j}=\frac{c_j}{v_j}.

The implementation aggregates repeated leg contributions into sparse
derivatives for :math:`V_P` and :math:`V_S` in each physical layer.  Thus a
multiple that crosses one layer several times contributes to that layer's
single model parameter rather than creating duplicate columns.  Signed
incidence coefficients map thickness derivatives to interface-depth
derivatives.  The two ends of the ray move with the source and the receiver,
not with an interface that happens to lie at their depth.  Endpoint
derivatives are returned for source and receiver
``x``, ``y``, and ``z`` coordinates, together with derivatives of the physical
ray parameter :math:`p`.  Calculating the derivatives in :math:`p` avoids
introducing an artificial discontinuity when the identity of the fastest
traversed leg changes.  :ref:`gradient-layers` gives the derivatives for
layers with a velocity gradient, and with respect to the gradients.

These are deliberately **local** derivatives of the solved ray.  They are
valid only while the endpoint layer membership, prescribed phase itinerary,
and propagating branch remain unchanged.  A perturbation that moves an
endpoint across an interface, creates or removes a leg, changes the selected
arrival, or reaches critical incidence is outside this linearization, and
the derivatives themselves do not detect it.  A sensitivity record is marked
invalid, with a reason, only when the ray cannot be differentiated: no ray
exists, its ray parameter is not finite, a leg is at or beyond critical
incidence, or :math:`X_p` is not positive and finite.  A ray that turns in a
layer with a velocity gradient can have a negative :math:`X_p`, and only
:math:`X_p = 0` makes its record invalid.  Near-critical rays, whose
linearization holds only for small perturbations, can be identified with the
``criticality_margin`` and ``conditioning`` fields of
:class:`~laytracer.SolveDiagnostics`.

----

.. _nearby-endpoints:

Traveltimes at nearby endpoints
===============================

The endpoint derivatives of one ray also predict the traveltime of the same
arrival between nearby endpoints.  For a ray from :math:`\mathbf{s}_0` to
:math:`\mathbf{r}_0` with the traveltime :math:`T_0`, the first-order
expansion is

.. math::
   T(\mathbf{s},\mathbf{r}) \approx T_0
   + \nabla_{\mathbf{s}}T_0\mathbin{\cdot}
     (\mathbf{s}-\mathbf{s}_0)
   + \nabla_{\mathbf{r}}T_0\mathbin{\cdot}
     (\mathbf{r}-\mathbf{r}_0).

:func:`~laytracer.linearized_ray_change` evaluates these terms, together with
those of the velocities and the interface depths.

The second order needs no other ray.  Let :math:`R` be the horizontal offset
of the ray, :math:`p` its physical ray parameter,
:math:`X_p=\partial X/\partial p`, and :math:`p'` the directional change in
ray parameter obtained from the endpoint derivatives.  Let
:math:`\delta\mathbf{x}` be the horizontal part of the relative endpoint
displacement :math:`(\mathbf{r}-\mathbf{r}_0) - (\mathbf{s}-\mathbf{s}_0)`,
and :math:`\delta\mathbf{x}_\perp` its component perpendicular to the azimuth
of the ray.  For each of the two endpoints :math:`e`, let :math:`\delta z_e` be
its vertical displacement, :math:`v_e` the velocity there and :math:`g_e` the
velocity gradient of its layer.  The directional curvature is
(:cite:t:`Cerveny2001`, Eq. 4.9.24)

.. math::
   T'' = X_p(p')^2
   + \frac{p}{R}\|\delta\mathbf{x}_\perp\|^2
   - \sum_e \frac{g_e\,(\delta z_e)^2}{v_e^3\,\partial T_0/\partial z_e},

and :math:`T''/2` is added to the linear prediction.  The last term follows
from the eikonal equation, because a vertical displacement in a layer with a
gradient changes the velocity at the endpoint.  It is zero in layers of
constant velocity.  At zero offset, the first two terms become
:math:`\|\delta\mathbf{x}\|^2/X_p`.  If the endpoints move horizontally along
the azimuth of the ray and change the offset by :math:`\Delta X`, then
:math:`p'=\Delta X/X_p` and :math:`T''=(\Delta X)^2/X_p`.  The traveltime curve
:math:`T(X)` thus has the slope :math:`p` and the curvature :math:`1/X_p`.

This form of :math:`T''` needs a finite :math:`X_p`.  In parallel dipping
layers, its horizontal and vertical quantities are those of the frame of the
layers, and :math:`g_e` is the gradient along their normal (see
:ref:`dipping-layers`).

Both orders are local and describe one ray topology.  They do not hold beyond
an interface or for another branch.  Their errors are largest where the ray
changes quickly, for example at short offsets or where it passes a thin part
of a layer at a large angle.  For the exact traveltimes of many pairs, call
:func:`~laytracer.trace_rays` with all sources and receivers (see
:ref:`batch-solver`).  :ref:`sphx_glr_examples_12_visualizing_sensitivities.py`
compares both orders with exact traveltimes.

----

Attenuation operator :math:`t^*`
================================

The attenuation operator (:cite:t:`AkiRichards2002`, Ch. 5) measures
the cumulative dissipative loss of wave amplitude along the ray path. Since the
spatial path length in layer :math:`k` is :math:`\Delta s_k = v_k \Delta t_k`,
the spatial integral representing intrinsic absorption corresponds exactly to:

.. math::
   t^* = \sum_{k=1}^{N} \frac{\Delta t_k}{Q_k}

where :math:`Q_k` is the quality factor in layer :math:`k`.  This gives
the spectral decay :math:`\exp(-\pi f\,t^*)` at frequency :math:`f`.

For a **vertical ray**: :math:`t^* = \sum h_k / (v_k\,Q_k)`.

For **uniform** :math:`Q`: :math:`t^* = t / Q`.

----

Geometrical spreading
=====================

In a 1-D layered medium with cylindrical symmetry (3-D point source),
the classical geometrical spreading factor :math:`\mathcal{L}` relates the
solid angle of the ray tube at the source to its cross-sectional area at the
receiver (:cite:t:`Cerveny2001`, :cite:t:`AkiRichards2002`):

.. math::
    \mathcal{L} = \sqrt{\frac{X \cdot \cos\theta_s \cdot \cos\theta_r}{p}
                            \left| \frac{\partial X}{\partial p} \right|}

where :math:`\theta_s, \theta_r` are the ray angles at source and
receiver. 
Equation above defines the **relative geometrical spreading** (see
:cite:t:`Cerveny2001`, Eq. 4.10.22).  A narrow ray tube with the solid angle
:math:`\mathrm{d}\Omega` at the source has the cross-sectional area
:math:`\mathrm{d}A` at the receiver, with

.. math::
   \sqrt{\frac{\mathrm{d}A}{\mathrm{d}\Omega}} = \frac{\mathcal{L}}{v_s},

where :math:`v_s` is the velocity at the source.  In a homogeneous medium,
:math:`\mathcal{L}` is the distance times the velocity.

The derivative :math:`\partial X / \partial p` is computed
analytically via the chain rule:

.. math::
   \frac{\partial X}{\partial p}
   = \frac{\mathrm{d}X}{\mathrm{d}q} \cdot \frac{\mathrm{d}q}{\mathrm{d}p},
   \qquad
   \frac{\mathrm{d}q}{\mathrm{d}p}
   = \frac{v_{\max}}{(1 - p^2\,v_{\max}^2)^{3/2}}
   = v_{\max}\,(1 + q^2)^{3/2},

which is evaluated in its :math:`q` form, as are :math:`\cos\theta_s` and
:math:`\cos\theta_r`.

----

.. _wavefront-at-endpoints:

Wavefront at the endpoints
==========================

The spreading combines :math:`X_p = \partial X/\partial p` with the cosines
of the ray at the source and at the receiver.  On request,
:func:`~laytracer.trace_rays` returns these quantities as
``doffset_dray_parameter`` and ``endpoint_cosines``, and the two principal
curvatures of the wavefront at both endpoints as ``wavefront_curvatures``.
Some uses need the shape of the front where the ray meets an endpoint.  For
example, the response of a free surface near the S-wave critical angle
depends on the curvature of the incident front.

Take an endpoint with the velocity :math:`v_e` and the cosine
:math:`c_e = \cos\theta_e`, where :math:`\theta_e` is the angle between the
ray and the vertical, and a wave that comes from the other endpoint.  If the
endpoint moves horizontally in the ray plane,
:math:`\mathrm{d}T/\mathrm{d}X = p`, so

.. math::
   \frac{\partial^2 T}{\partial X^2} = \frac{\mathrm{d}p}{\mathrm{d}X}
   = \frac{1}{X_p}.

In a layer of constant velocity, the rays near the endpoint are straight.  The
second derivative of :math:`T` is then :math:`\kappa / v_e` along the front,
where :math:`\kappa` is the curvature of the front, and zero along the ray.
A horizontal step in the ray plane has the component :math:`c_e` along the
front, so :math:`\partial^2 T/\partial X^2 = c_e^2\,\kappa_{\mathrm{in}}/v_e`.
A horizontal step across the ray plane is along the front, and the
cylindrical symmetry of the model gives
:math:`\partial^2 T/\partial y^2 = p/X` for it.  The two principal
curvatures are therefore

.. math::
   \kappa_{\mathrm{in}} = \frac{v_e}{c_e^2\,X_p}, \qquad
   \kappa_{\mathrm{out}} = \frac{p\,v_e}{X} = \frac{\sin\theta_e}{X}

in the ray plane and across it.  A front that moves away from the other
endpoint has positive curvatures.  ``wavefront_curvatures[:, 0]`` holds
:math:`(\kappa_{\mathrm{in}}, \kappa_{\mathrm{out}})` at the source, for a
wave from the receiver, and ``wavefront_curvatures[:, 1]`` holds them at the
receiver.

Special cases:

- **Homogeneous model:** :math:`X = R\sin\theta` and
  :math:`X_p = v R/\cos^2\theta`, where :math:`R` is the source-receiver
  distance, so both curvatures equal :math:`1/R` at both endpoints.  In a
  layered model the radii of the front differ from :math:`R`.
- **Vertical ray** (:math:`p = 0`): :math:`X_p = \sum_k h_k v_k`, and both
  curvatures equal :math:`v_e/X_p`.
- **Horizontal ray within one layer:** :math:`X_p` is infinite, the cosines
  are zero, and both curvatures equal :math:`1/X`.
- **Head wave:** :math:`X_p` is infinite and
  :math:`\kappa_{\mathrm{in}} = 0`, because the front of a head wave is a
  cone.  An endpoint on the interface takes the velocity on a side where the
  wave exists: the side of the other endpoint, if possible.  Two endpoints on
  the interface take the side that does not carry the wave.  For an S wave
  along the boundary of a fluid, they take the solid side.  For a converted
  head wave (see :ref:`converted-head-waves`), a side where the phase of the
  leg is slower than the phase along the interface takes precedence.
- **Receiver on the interface of the last interaction:** the wave at the
  receiver is the outgoing one, with its velocity and cosine.  The spreading,
  the coefficient product and the derivatives belong to the same wave.
- **Coincident endpoints:** the three outputs are NaN.

For every ray except a head wave and a horizontal ray, each leg adds
:math:`h_k v_k/c_k^3 > 0` to :math:`X_p`.  :math:`X_p` is therefore
positive, :math:`\kappa_{\mathrm{in}}` is positive and finite, and no
caustic occurs.  As for the spreading, :math:`X_p` and the cosines are
evaluated from :math:`q`, so they keep full precision near grazing
incidence.  At an endpoint in a layer with a velocity gradient,
:math:`\kappa_{\mathrm{in}}` has one more term, and a ray that turns has a
negative :math:`X_p` (see :ref:`gradient-layers`).

----

Reflection and transmission coefficients
========================================

In layered media, wave amplitudes are modified at every crossed interface.
LayTracer computes interface coefficients using the full angle-dependent P-SV Zoeppritz formulation for P and SV, and the decoupled SH-SH formulation for SH.  Two variants are available via the ``transcoef_method`` parameter:

- ``"standard"`` — displacement-amplitude coefficients (Zoeppritz); this is the default.
- ``"normalized"`` — energy-flux-normalized coefficients following :cite:t:`Cerveny2001`, Eq. 5.3.10.

The formulations of this section hold for a solid on both sides of the
interface.  :ref:`fluid-layers` gives the coefficients where one side or both
are a fluid.

The signs refer to these positive displacements: along the ray for P waves,
with a horizontal part that points forward for SV waves, and in one direction
for all SH waves.  At vertical incidence on a medium with a higher impedance,
:math:`R_{PP}` is therefore positive, and :math:`R_{SS}` and
:math:`R_{SHSH}` are negative.

Angle-dependent P-SV formulation (welded solid-solid interface)
---------------------------------------------------------------

For horizontal slowness (ray parameter) :math:`p`, the vertical slownesses are

.. math::
   \eta_{\alpha i} = \sqrt{\frac{1}{v_{Pi}^2} - p^2},
   \qquad
   \eta_{\beta i} = \sqrt{\frac{1}{v_{Si}^2} - p^2}.

Along a traced ray, they are evaluated from :math:`q` as in the travel-time
section, :math:`\eta = v^{-1}\sqrt{(1 + (1 - v^2/v_{\max}^2)\,q^2)/(1 + q^2)}`;
:func:`~laytracer.psv_rt_coefficients`, :func:`~laytracer.sh_rt_coefficients`
and :func:`~laytracer.normalize_rt_coefficient` accept ``q`` and ``vmax`` for
this purpose.  The auxiliary quantities are

.. math::
   a = \rho_2\!\left(1-2v_{S2}^2p^2\right)-\rho_1\!\left(1-2v_{S1}^2p^2\right),

.. math::
   b = \rho_2\!\left(1-2v_{S2}^2p^2\right)+2\rho_1v_{S1}^2p^2,

.. math::
   c = \rho_1\!\left(1-2v_{S1}^2p^2\right)+2\rho_2v_{S2}^2p^2,

.. math::
   d = 2\left(\rho_2v_{S2}^2-\rho_1v_{S1}^2\right).

Define the cosine-dependent intermediate terms

.. math::
   E=b\,\eta_{\alpha1}+c\,\eta_{\alpha2},
   \quad
   F=b\,\eta_{\beta1}+c\,\eta_{\beta2},
   \quad
   G=a-d\,\eta_{\alpha1}\eta_{\beta2},
   \quad
   H=a-d\,\eta_{\alpha2}\eta_{\beta1},

and the system determinant

.. math::
   D = EF + GH\,p^2.

The complete :math:`4\times 4` scattering matrix
(:cite:t:`AkiRichards2002`, Eqs. 5.38-5.40) is computed by LayTracer.
The eight independent P-SV coefficients are listed below.

**Incident P-wave** — reflection and transmission:

.. math::
   R_{PP} = \frac{\left(b\,\eta_{\alpha1}-c\,\eta_{\alpha2}\right)F
             - \left(a+d\,\eta_{\alpha1}\eta_{\beta2}\right)H\,p^2}{D},

.. math::
   R_{PS} = -\frac{2\,\eta_{\alpha1}\left(ab+cd\,\eta_{\alpha2}\eta_{\beta2}\right)
             p\,(v_{P1}/v_{S1})}{D},

.. math::
   T_{PP} = \frac{2\rho_1\,\eta_{\alpha1}\,F\,(v_{P1}/v_{P2})}{D},

.. math::
   T_{PS} = \frac{2\rho_1\,\eta_{\alpha1}\,H\,p\,(v_{P1}/v_{S2})}{D}.

**Incident SV-wave** — reflection and transmission:

.. math::
   R_{SP} = -\frac{2\,\eta_{\beta1}\left(ab+cd\,\eta_{\alpha2}\eta_{\beta2}\right)
             p\,(v_{S1}/v_{P1})}{D},

.. math::
   R_{SS} = -\frac{\left(b\,\eta_{\beta1}-c\,\eta_{\beta2}\right)E
             - \left(a+d\,\eta_{\alpha2}\eta_{\beta1}\right)G\,p^2}{D},

.. math::
   T_{SP} = -\frac{2\rho_1\,\eta_{\beta1}\,G\,p\,(v_{S1}/v_{P2})}{D},

.. math::
   T_{SS} = \frac{2\rho_1\,\eta_{\beta1}\,E\,(v_{S1}/v_{S2})}{D}.

For references and details on the derivation of these formulas, see
:cite:t:`LayWallace1995` (Table 3.1, note the sign error in the second
term of :math:`b`) and :cite:t:`AkiRichards2002` (Equations 5.38-5.40).

For post-critical incidence the coefficients may become complex; for
amplitude modelling the software uses :math:`|T_l|`.

Angle-dependent SH formulation (welded solid-solid interface)
-------------------------------------------------------------

In isotropic layered media, SH is decoupled from the P-SV system
(:cite:t:`AkiRichards2002`, Section 5.2.3; :cite:t:`LayWallace1995`,
Eq. 3.109).  With vertical slowness

.. math::
   \eta_i = \sqrt{\frac{1}{v_{Si}^2} - p^2},

the SH displacement coefficients at a welded interface are

.. math::
   R_{SHSH} =
   \frac{\rho_1 v_{S1}^2 \eta_1 - \rho_2 v_{S2}^2 \eta_2}
        {\rho_1 v_{S1}^2 \eta_1 + \rho_2 v_{S2}^2 \eta_2},

.. math::
   T_{SHSH} =
   \frac{2\rho_1 v_{S1}^2 \eta_1}
        {\rho_1 v_{S1}^2 \eta_1 + \rho_2 v_{S2}^2 \eta_2}.

At normal incidence these reduce to the shear-impedance forms with
:math:`Z_S = \rho v_S`.  Since SH does not couple to P or SV in this
model class, LayTracer rejects P/SV-to-SH mode conversions.

Energy-flux-normalized coefficients
-----------------------------------

The standard (displacement-amplitude) Zoeppritz coefficients
:math:`\bar{R}_{mn}` do **not** conserve energy flux across an interface.
For applications where energy conservation is essential (e.g. seismic-moment
estimation in layered media), :cite:t:`Cerveny2001` (Eq. 5.3.10) defines
**normalized** reflection/transmission coefficients:

.. math::
   \mathcal{R}_{mn}
   = \bar{R}_{mn}\,
     \sqrt{\frac{v_{\mathrm{out}}\,\rho_{\mathrm{out}}\,
                 \cos\theta_{\mathrm{out}}}
                {v_{\mathrm{in}}\,\rho_{\mathrm{in}}\,
                 \cos\theta_{\mathrm{in}}}},

where :math:`\cos\theta = \sqrt{1 - v^2 p^2}` and subscripts "in"/"out" refer to the incident and scattered wave, respectively (for reflections, "out" uses properties of the same side of the interface). 
For subcritical incidence at a lossless interface, the normalized coefficients ensure conservation of energy flux, with reflected and transmitted energy fractions summing to unity.

Critical angles
---------------

A **critical angle** occurs when a reflected or transmitted wave mode in a
faster medium becomes evanescent, meaning it no longer propagates away from
the interface but decays normal to it. For any incident mode :math:`m` and
outgoing mode :math:`n`, the critical angle is

.. math::
   \theta_c^{m \to n} =
   \arcsin\!\left(\frac{v_{m,\mathrm{in}}}{v_{n,\mathrm{out}}}\right),

provided :math:`v_{n,\mathrm{out}} > v_{m,\mathrm{in}}`. For P-SV
scattering, :math:`v_m` and :math:`v_n` are selected from the P or SV
wave speeds on the incident and outgoing sides. For SH-SH transmission, the
same rule applies with :math:`v_S` on both sides:

.. math::
   \theta_c^{SH \to SH} =
   \arcsin\!\left(\frac{v_{S,\mathrm{in}}}{v_{S,\mathrm{out}}}\right).

Beyond the critical angle the corresponding vertical slowness becomes
imaginary, the coefficient becomes complex, and the outgoing wave mode carries
no propagating normal energy flux.

Brewster angles
---------------

By analogy with optics, a **Brewster angle** is an incidence angle at which a
reflection or transmission coefficient passes through zero or a deep minimum.
In electromagnetic theory, Brewster's angle is the incidence angle at which
:math:`R_p = 0` for p-polarised light at a dielectric interface.  In
elastodynamics, the same phenomenon occurs: certain combinations of elastic
parameters produce incidence angles where one of the P-SV scattering
coefficients vanishes.

Unlike critical angles, which depend only on velocity ratios, P-SV Brewster
angles depend on *all six* elastic parameters (:math:`v_{P1}`,
:math:`v_{S1}`, :math:`\rho_1`, :math:`v_{P2}`, :math:`v_{S2}`,
:math:`\rho_2`). Physically, they arise from destructive interference
between the P and SV displacement potentials at the welded interface: the
two potential contributions to a particular scattered mode cancel exactly,
driving that coefficient to zero.

For example, the reflected P coefficient :math:`R_{PP}` may vanish at an
angle well below the critical angle.  At this Brewster angle the incident
energy is partitioned entirely into the transmitted P-wave and the
mode-converted waves, with no same-mode reflection.

For SH, the analogous zero has a simpler interpretation because SH is
decoupled from the P-SV potentials. The reflected SH coefficient vanishes
when the oblique shear impedances match across the interface:

.. math::
   \rho_1 v_{S1}^2 \eta_1 = \rho_2 v_{S2}^2 \eta_2,

or equivalently

.. math::
   \rho_1 v_{S1}\cos\theta_1 =
   \rho_2 v_{S2}\cos\theta_2.

This SH null depends only on shear velocities, densities, and incidence
angle.

LayTracer provides the function :func:`~laytracer.amplitude.find_brewster_angles`
which numerically detects these minima in the computed coefficient curves by
searching for local minima of :math:`|C(\theta)|` whose value falls below a
user-specified threshold.

----

.. _fluid-layers:

Fluid layers
============

A layer with :math:`v_S = 0` is a fluid, for example water or magma.  In the
velocity model, ``Vs`` = 0 marks it.  With gradient columns, ``dVs_dz`` is 0
there too.  A fluid carries P waves, and the equations of this page hold for
them.  It carries no S waves.  This section describes what follows for the
path of a wave, for the interface coefficients and for head waves.
:ref:`sphx_glr_examples_09_fluid_layers.py` shows these waves in a marine
model.

Waves that cross a fluid
------------------------

A wave that is an S wave in a solid changes to P where it enters a fluid.  The
itinerary prescribes this change with a ``"transmit"`` interaction:

.. code-block:: python

   # Water down to 500 m: P legs in the water, SV legs between 500 and 1200 m
   RayItinerary("P", [Interaction(500.0, "transmit", "SV"),
                      Interaction(1200.0, "reflect", "SV"),
                      Interaction(500.0, "transmit", "P")])

An itinerary with an S leg in a fluid raises a ``ValueError`` that names the
leg, also if the receiver lies on the interface where this leg would start.
With ``dip``, the outputs of the pair are NaN instead, and the diagnostics give
the same text as ``failure_reason``.  A direct S wave through a fluid always
has NaN outputs with a reason, also with ``first_arrival=True``, because these
calls do not prescribe a path.

Coefficients at the boundary of a fluid
---------------------------------------

At the boundary of a fluid, the normal displacement and the normal traction
are continuous, as at a welded interface.  But a fluid can slip along a solid:
the tangential displacement can have a jump, and the shear traction on the
solid is zero.  Let :math:`v_S`, :math:`\eta_{\alpha}` and
:math:`\eta_{\beta}` be the S velocity and the vertical slownesses of the
solid, and

.. math::
   \Gamma = 1 - 2v_S^2p^2, \qquad
   \Lambda = 4v_S^4p^2\,\eta_{\alpha}\eta_{\beta}.

**Incident P-wave in a fluid** (:math:`v_{S1} = 0`):

.. math::
   D = \rho_2\,\eta_{\alpha1}\left(\Gamma^2+\Lambda\right)
       + \rho_1\,\eta_{\alpha2},

.. math::
   R_{PP} = \frac{\rho_2\,\eta_{\alpha1}\left(\Gamma^2+\Lambda\right)
                  - \rho_1\,\eta_{\alpha2}}{D},

.. math::
   T_{PP} = \frac{2\rho_1\,\eta_{\alpha1}\,\Gamma\,(v_{P1}/v_{P2})}{D},
   \qquad
   T_{PS} = -\frac{4\rho_1v_{P1}v_S\,p\,\eta_{\alpha1}\eta_{\alpha2}}{D}.

If medium 2 is a fluid too, :math:`\Gamma = 1` and :math:`\Lambda = 0`.

**Incident P- or SV-wave in a solid that meets a fluid**
(:math:`v_{S2} = 0`):

.. math::
   D = \rho_2\,\eta_{\alpha1}
       + \rho_1\,\eta_{\alpha2}\left(\Gamma^2+\Lambda\right),

.. math::
   R_{PP} = \frac{\rho_2\,\eta_{\alpha1}
                  - \rho_1\,\eta_{\alpha2}\left(\Gamma^2-\Lambda\right)}{D},
   \qquad
   R_{SS} = \frac{\rho_2\,\eta_{\alpha1}
                  + \rho_1\,\eta_{\alpha2}\left(\Gamma^2-\Lambda\right)}{D},

.. math::
   R_{PS} = \frac{4\rho_1v_{P1}v_S\,p\,\eta_{\alpha1}\eta_{\alpha2}\,\Gamma}{D},
   \qquad
   R_{SP} = \frac{4\rho_1\,(v_S^3/v_{P1})\,p\,\eta_{\beta}\eta_{\alpha2}\,\Gamma}{D},

.. math::
   T_{PP} = \frac{2\rho_1\,\eta_{\alpha1}\,\Gamma\,(v_{P1}/v_{P2})}{D},
   \qquad
   T_{SP} = -\frac{4\rho_1\,(v_S^3/v_{P2})\,p\,\eta_{\alpha1}\eta_{\beta}}{D}.

An SH wave in the solid reflects completely: :math:`R_{SHSH} = 1` and
:math:`T_{SHSH} = 0`.

For the waves that exist, these coefficients are the limit of those of a
welded interface for a vanishing S velocity in the fluid.  The coefficient of
an S wave that would leave into a fluid is 0, and the coefficients of an S
wave that would arrive in one are NaN.  The energy-flux normalization, the
critical angles and the evaluation from :math:`q` are the same as above.
:cite:t:`Ergin1952` derives the shares of the energy that the waves carry away
from a boundary between water and rock.

Head waves along the boundary of a fluid
----------------------------------------

The rules of :ref:`converted-head-waves` apply.  A wave along the boundary
runs on the side where its phase is faster, and each leg must be slower than
it.  An S wave can run only in the solid.  If the P velocity of the solid is
higher than that of the fluid, as at most sea floors, these head waves exist:

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Source in
     - Receiver in
     - Head waves
   * - the fluid
     - the fluid
     - P-P-P; also P-SV-P if the S velocity of the solid is higher than the P
       velocity of the fluid (a hard sea floor)
   * - the fluid
     - the solid
     - P-P-SV
   * - the solid
     - the fluid
     - SV-P-P
   * - the solid
     - the solid
     - SV-P-SV

Between two endpoints on the boundary itself, SV-SV-SV and SH-SH-SH are the S
wave along the solid, with the time :math:`X/v_S`.  No S wave runs along the
boundary of two fluids, so an itinerary with one raises a ``ValueError``.
Scholte and Stoneley waves are not rays, and LayTracer does not compute them.

Reflection at a free surface
----------------------------

The top of the model is not an interface, so no ray reflects there.  A layer
of air above it, with :math:`v_P = 340` m/s, :math:`v_S = 0` and
:math:`\rho = 1.2` kg/m\ :sup:`3`, makes the surface an interface that
reflects rays.  Air has a much lower impedance than water and rock, so the
coefficients of this interface are close to those of a free surface.  In the
model of the gallery example, they differ from them by at most
:math:`5.4 \times 10^{-4}` for the water and :math:`1.5 \times 10^{-4}` for the
rock.

----

.. _gradient-layers:

Layers with a velocity gradient
===============================

With the optional columns ``dVp_dz`` and ``dVs_dz`` (1/s), the velocity in
layer :math:`k` changes linearly with depth:

.. math::
   v(z) = V_k + g_k\,(z - D_k),

where :math:`V_k` is the ``Vp`` or ``Vs`` value, :math:`D_k` the ``Depth`` of
the layer and :math:`g_k` its gradient.  The first layer continues the same
line above its top.  ``Rho``, ``Qp`` and ``Qs`` stay constant in each layer.
A missing gradient column, or zero gradients only, gives the results of
constant layers unchanged.  The velocity must stay positive on the path of
every ray; otherwise the trace raises a ``ValueError``.

Snell's law, :math:`p = \sin\theta(z)/v(z)`, holds at every depth.  In a
layer with a gradient, the ray is an arc of a circle with the radius
:math:`1/(p\,|g_k|)`.  :cite:t:`FangChen2019` treat layers of constant
velocity and layers with a linear velocity with the same parameter
:math:`q`.

Legs without a turning point
----------------------------

A leg of thickness :math:`h` runs from the velocity :math:`v_a` and the
cosine :math:`c_a = \sqrt{1 - p^2 v_a^2}` at its top to :math:`v_b` and
:math:`c_b` at its bottom.  Its offset, time and intercept time
:math:`\tau = T - pX` are

.. math::
   X = \frac{p\,h\,(v_a + v_b)}{c_a + c_b}, \qquad
   T = K\,\bigl(1 + d^2\varphi(d)\bigr), \qquad
   \tau = K\,\bigl(c_a c_b + d^2\varphi(d)\bigr),

with

.. math::
   K = \frac{h\,(v_a + v_b)}{v_a^2 c_b + v_b^2 c_a}, \qquad
   d = g\,K, \qquad
   \varphi(d) = \frac{\operatorname{atanh} d - d}{d^3}.

The time equals :math:`\operatorname{atanh}(d)/g`.  This is Equation (A2) of
:cite:t:`FangChen2019`, written without the division by :math:`g`.  For
:math:`g = 0` the forms give the constant-velocity leg,
:math:`T = h/(v c)` and :math:`\tau = h c/v`.  For :math:`|d| < 0.1`, a
series evaluates :math:`\varphi` without cancellation, so a small gradient
keeps full precision.  With :math:`\lambda = v/v_{\max}`,
:math:`s = 1 - \lambda^2` and :math:`R = \sqrt{1 + s\,q^2}` at both ends of
each leg, the offset is

.. math::
   X(q) = \sum_k \frac{q\,h_k\,(\lambda_{a,k} + \lambda_{b,k})}{R_{a,k} + R_{b,k}},

which reduces to the `Offset equation`_ of constant layers.  Here
:math:`v_{\max}` is the largest velocity at the ends of the legs.

Largest offset without a turning point
--------------------------------------

As :math:`q \to \infty`, the ray becomes horizontal where the velocity is
:math:`v_{\max}`.  In a constant layer with this velocity, the ray can run
horizontally, and the offset has no limit.  A leg with a gradient reaches
:math:`v_{\max}` only at one end, where the ray would turn.  Unless a
constant layer has the velocity :math:`v_{\max}`, the offset is therefore
smaller than

.. math::
   X_\infty = \sum_k \frac{h_k\,(\lambda_{a,k} + \lambda_{b,k})}
                         {\sqrt{s_{a,k}} + \sqrt{s_{b,k}}}.

For :math:`X \ge X_\infty`, the itinerary has no ray without a turning
point.  The direct wave can then reach the receiver along a ray that turns
(see `Rays that turn in another layer`_).  Otherwise, LayTracer returns NaN
outputs and an empty ray path, and the diagnostics give the reason in
``failure_reason``.  Near :math:`X_\infty`,
the offset follows the asymptote :math:`X \approx X_\infty - C/q`, where
:math:`C = \sum_k h_k(\lambda_{o,k} + 1)/s_{o,k}` runs over the legs that
reach :math:`v_{\max}` at one end, and :math:`o` is their other end.  The
asymptote gives the initial estimate :math:`q_0 = C/(X_\infty - X)`.  The
`Quadratic Newton iteration`_ and its safeguards then work as for constant
layers.

Two endpoints in one layer
--------------------------

If both endpoints lie in one layer with a gradient, and the itinerary has no
interactions, the ray is one arc.  LayTracer solves it in closed form, and
the diagnostics report ``method="arc"``.  With :math:`\Delta z = z_2 - z_1`,
:math:`r = \sqrt{X^2 + \Delta z^2}` and
:math:`W = \sqrt{v_1 v_2 + g^2 r^2/4}`,

.. math::
   p = \frac{X}{r\,W}, \qquad
   T = \frac{r}{\sqrt{v_1 v_2}}\,\frac{\operatorname{asinh} s}{s}, \quad
   s = \frac{|g|\,r}{2\sqrt{v_1 v_2}}, \qquad
   \mathcal{L} = r\,W.

The cosines of the ray at the endpoints, with a sign that is positive
downward, are

.. math::
   c_1 = \frac{g\,r^2 + 2 v_1 \Delta z}{2 r W}, \qquad
   c_2 = \frac{2 v_2 \Delta z - g\,r^2}{2 r W}.

If they have opposite signs, the arc turns between the endpoints, where the
velocity is :math:`1/p`.  The arc must stay in its layer: if this turning
point is outside the layer, there is no ray.  For an arc that turns,
:math:`X_p = r W/(c_1 c_2)` is negative, because a larger :math:`p` turns
the arc earlier and gives a smaller offset.  The spreading uses
:math:`|X_p|`.  In a linear velocity, the wavefronts from a point are
spheres, so both principal curvatures equal
:math:`p\,v_e/X = v_e/(r\,W)` at each endpoint.

.. _turning-rays:

Rays that turn in another layer
-------------------------------

The direct wave can also reach the receiver along a ray that turns in
another layer: below the deeper endpoint in a layer with :math:`g > 0`, or
above the shallower endpoint in a layer with :math:`g < 0`.  The ray crosses
each layer between the endpoints once, and each layer between them and its
turning point twice.  At the turning point, the ray is horizontal and the
velocity is :math:`u = 1/p`.  With the legs of
`Legs without a turning point`_ at :math:`p = 1/u`, each counted
:math:`n_k = 1` or 2 times, a ray that turns in layer :math:`m` has

.. math::
   X(u) = \sum_k n_k X_k + \frac{2}{|g_m|}\sqrt{u^2 - v_e^2}, \qquad
   T(u) = \sum_k n_k T_k + \frac{2}{|g_m|}\operatorname{acosh}\frac{u}{v_e},

where :math:`v_e` is the velocity where the ray enters layer :math:`m`: at
its edge, or at the endpoint if the endpoint lies in layer :math:`m`.  The
last terms are the arc from there to the turning point and back.

The rays that turn in one layer form a branch.  At the start of the
branch, :math:`u = u_0`, the largest velocity of the legs and at the entry
point, and the ray is horizontal where it meets :math:`u_0`, for example
along an interface.  The branch ends where the turning point reaches the
far edge of the layer.  In the first and the last layer, which continue
without an edge, it has no end.  If :math:`u_0` is the velocity at an
endpoint in layer :math:`m`, the branch continues the ray without a turning
point at :math:`X_\infty`, without a jump in :math:`T`, :math:`p` or the
spreading, unless the ray there is horizontal at a second point.

Along a branch, :math:`X` usually grows as the turning point moves away
from the endpoints.  Where it decreases, the branch folds back, and up to
three rays of the branch reach the same offset: a triplication.  The
branches of different layers can also overlap.  LayTracer finds the rays of
all branches and returns the earliest of all rays, the ray without a turning
point included.  In a symmetric low-velocity channel, a ray that turns above the
endpoints and its mirror image below them have the same time.  The ray below
then comes first, because the other one can run above the top of the model.
Close to an interface or a fold, a ray that touches a caustic (see
:ref:`caustics`) can have almost the same time as a ray that touches none.  The
ray that touches none is the earlier one, and it comes first.
Times that agree within a relative tolerance of :math:`10^{-12}` count as the
same, so that a rounding error does not select one of the two rays.  The
:ref:`batch solver <batch-solver>` finds the rays with strict limits for the
offset.  Where LayTracer traces ray by ray, also in
:func:`~laytracer.trace_all_direct_rays`, it samples :math:`dX/du` on each
branch to find the folds, and solves :math:`X(u) = X` on each monotonic piece
with a safeguarded Newton iteration.  ``n_rays``
in the diagnostics counts the rays, ``turning_layers`` gives the layer in
which the returned ray turns, and the diagnostics report
``method="turning"``.  Where no ray exists, for example in a shadow zone
between two branches, the outputs are NaN.
:func:`~laytracer.trace_all_direct_rays` returns all rays of one source and
one receiver, sorted by time.  It gives the later arrivals of a
triplication, which :func:`~laytracer.trace_rays` does not return.

Near the start of a branch, :math:`u` is close to :math:`u_0`, and the
cosines :math:`\sqrt{1 - v^2/u^2}` lose digits if they are computed from
:math:`u`.  This is the problem that :math:`q` solves for rays without a
turning point.  On a branch, LayTracer uses the variable :math:`\sqrt{w}`,
where :math:`w` is the distance of the turning point from the start of the
branch, and evaluates :math:`u - v = |g_m|\,w + (u_0 - v)` at the end of
each leg.  A ray that turns 1 mm from the start of a branch keeps a
relative precision of about :math:`10^{-12}`.

The outputs below hold for a turning ray, with each leg counted once or
twice and the turning arc added.  The arc adds the term
:math:`-2u^2/(|g_m|\,c_e)` to :math:`X_p`, with the cosine :math:`c_e` where
the ray enters layer :math:`m`.  :math:`X_p` is negative on most of a
branch and positive on a piece that folds back.  The interface coefficients
include every interface that the ray crosses, once downward and once upward
where it crosses twice.  The ray leaves the deeper endpoint downward or the
shallower endpoint upward, and ``endpoint_directions`` shows this.

Outputs
-------

- **Travel time and** :math:`t^*`: the sums of the leg times :math:`T_k`
  and of :math:`T_k/Q_k`.
- **Spreading and wavefront**: the formulas of `Geometrical spreading`_ and
  `Wavefront at the endpoints`_ hold with

  .. math::
     X_p = \sum_k \frac{h_k\,(v_{a,k} + v_{b,k})}
                       {c_{a,k}\,c_{b,k}\,(c_{a,k} + c_{b,k})}.

  Near an endpoint in a layer with a gradient, the rays are not straight,
  and the curvature in the ray plane has one more term:

  .. math::
     \kappa_{\mathrm{in}} = \frac{v_e}{c_e^2 X_p}
                          - \sigma_e\,\frac{p^2 v_e\,g_e}{c_e},

  with :math:`\sigma_e = 1` for a wave that arrives at the endpoint moving
  downward and :math:`-1` for one that arrives moving upward.  LayTracer
  evaluates it in a rearranged form that does not divide by :math:`c_e`.
  For a head wave, :math:`X_p` is infinite and only the last term remains.
  It is infinite where the ray is horizontal at the endpoint: on the
  interface, in a layer with a gradient that carries the wave.
- **Interface coefficients**: on each side of an interface, the velocity is
  the velocity at the interface depth: the bottom of the layer above, and
  the top of the layer below.  An interface with the same velocities and
  density on both sides transmits the full amplitude.
- **Ray path**: the points of an arc are at most 1° of ray angle apart.
  One more point at :math:`10^{-4}` rad from each endpoint makes the first
  and the last segment of the path follow the ray at the endpoints within
  :math:`10^{-4}` rad.
- **Endpoint directions**: ``endpoint_directions`` gives the vertical
  direction of the ray at each endpoint, +1 downward and -1 upward, in the
  direction from the source to the receiver.  ``endpoint_cosines`` has no
  sign, and a ray that turns leaves a deep source downward.

.. _caustics:

Caustics and edges
------------------

Where a branch folds back, :math:`X_p = 0`.  The neighbouring rays touch
there and form a caustic.  The spreading is zero at the fold, and
zero-order ray theory gives an infinite amplitude.  A ray that turns in
another layer touches a caustic between its turning point and the receiver
if :math:`X_p > 0` on its piece of the branch, and touches no caustic if
:math:`X_p < 0`.  Its KMAH index :cite:p:`Cerveny2001`, the
number of caustics that it touches, is 1 or 0.  This rule holds only for
turning rays: a ray without a turning point has :math:`X_p > 0` and touches
no caustic.  An arc in the layer of both endpoints has :math:`X_p < 0` where
it turns.  Both have the index 0.  ``kmah_indices`` gives the index of each
ray.

The index sets the phase of the amplitude.  For the time dependence
:math:`e^{-i\omega t}` with :math:`\omega > 0`, as in
:cite:t:`AkiRichards2002` and :cite:t:`Cerveny2001`, each caustic multiplies
the amplitude by :math:`e^{-i\pi/2}`.  A ray with the index :math:`k` thus
has the phase factor :math:`e^{-ik\pi/2}`.  For the same time dependence,
``complex_coefficient_product`` uses the vertical slowness with a positive
imaginary part beyond the critical angle, so that the wave beyond the
interface decays away from it.  For the time dependence
:math:`e^{i\omega t}`, take the complex conjugate of both.  The spreading
uses :math:`|X_p|`, so it does not change sign.

Zero-order ray theory also fails near the end of a branch where the ray
grazes an interface with a jump in the velocity or in its gradient.  These
ends and the folds are the *edges* of the direct wave.  The outputs keep the
values of ray theory near an edge.  ``branch_edge_distance`` in the
diagnostics gives the offset distance from the ray to the nearest edge of
its family of rays, so that rays with inaccurate amplitudes can be found.
Two junctions are not edges, because a family of rays continues smoothly
across them:

- the junction at :math:`X_\infty`, where the ray without a turning point
  is horizontal at an endpoint, and the branch of the layer of that
  endpoint continues it.  If this ray is also horizontal at the other
  endpoint or at an interface, the spreading goes to zero or has a jump
  there, and the junction is an edge;
- an interface without a jump in the velocity or in its gradient, where the
  branch of the next layer continues the branch of a layer, or the arc in
  the layer of both endpoints.

In a medium with one gradient split into layers, all rays form one family
without an edge, and ``branch_edge_distance`` is infinite.  It is also
infinite in a model without gradients, and NaN where no ray exists.  For
the other itineraries in a model with gradients, the largest offset
:math:`X_\infty` counts as an edge.

.. _interface-waves:

Waves along interfaces
----------------------

In constant layers, a head wave runs along an interface in the faster layer
beyond it (see `Head waves and first arrivals`_).  With gradients, a wave
also runs along an interface in three more cases.  Let :math:`v_i` be the
larger of the two velocities of its phase at the interface depth.  One rule
covers all cases:

- **Side**: the wave runs on the side of the interface that has
  :math:`v_i`.  If the velocity has no jump, it runs in the layer beyond
  the interface.
- **Condition**: the velocity on that side does not increase away from the
  interface.  Where it increases, a path a little farther from the interface
  is faster at every offset beyond :math:`X_{\mathrm{crit}}`.  The wave along
  the interface is then the tangent to the branch of that layer at its start,
  and it is never first.
- **Legs**: on each leg from an endpoint to the interface, the velocity is
  not larger than :math:`v_i`.  It can reach :math:`v_i` only at single
  depths, where the leg is horizontal.
- **Time**: with the legs of `Legs without a turning point`_ at
  :math:`p = 1/v_i`,

  .. math::
     T = \frac{X}{v_i} + \sum_k \tau_k, \qquad
     X \ge X_{\mathrm{crit}} = \sum_k X_k.

The four cases are:

- **Head wave**: the layer beyond the interface has :math:`v_i` and a
  constant velocity.
- **Head wave along a negative gradient**: the layer beyond the interface
  has :math:`v_i`, and its velocity decreases away from the interface.
- **No velocity jump**: both layers have :math:`v_i` at the interface.
- **Velocity maximum**: a gradient layer on the side of the endpoints
  reaches :math:`v_i` at the interface, next to a slower layer.

The last two cases start where a branch of the direct wave ends, with the
ray that turns at the interface.  Their :math:`T(X)` continues that branch
as a straight line.

The interface can also lie between the endpoints, if :math:`v_i` is the
largest velocity on the way from one to the other.  The ray without a turning
point is then horizontal at the interface when it reaches its largest offset
:math:`X_\infty = X_{\mathrm{crit}}`, and the wave along the interface
continues it.  If more than one interface on the way has the velocity
:math:`v_i`, the waves along them have the same time.

LayTracer traces these waves as head waves, with
``Interaction(depth, "head", phase)`` or ``first_arrival=True``.  The
interaction raises a ``ValueError`` where the velocity on the side with
:math:`v_i` increases away from the interface.  As for a head wave, the
spreading and the coefficient products are NaN.  The attenuation operator
adds :math:`L/(v_i Q)` along the interface, with the :math:`Q` of the layer
that carries the wave.  The sensitivities are those of a head wave with
:math:`v_n = v_i`.  If the wave runs in the layer above the interface,
:math:`v_i` is the velocity of that layer at the interface, so it changes
with the depths of the interface and of the top of that layer.  Where the
velocity has no jump, the legs end at the critical angle, and the
derivatives with respect to the velocities, gradients and top depths of the
two layers at the interface are one-sided.  They hold for changes that keep
the wave in the layer beyond the interface.  The derivatives are also
one-sided where a leg reaches :math:`v_i` at another depth.

The rule also holds for `Converted head waves`_.  :math:`v_i` then belongs to
the phase along the interface, and no leg is faster than it with the velocity
of its own phase.  If :math:`v_i` has no jump and the endpoints lie on
different sides, the wave runs in the layer below the interface.  Without a
jump, the velocity must not increase away from the interface on either side.

Channels
--------

LayTracer traces rays with at most one turning point.  A ray with more
turning points needs a low-velocity channel: one ray parameter turns a ray
both above the endpoints, in a layer with a negative gradient, and below
them, in a layer with a positive gradient.  The ray then bounces between
the two.  For a pair in such a channel, ``channel`` in the diagnostics is
True.  A ray with more turning points is never the first arrival.  A path
that runs along the level of its first turning point, and from there to the
receiver, has the same ray parameter and offset, but fewer legs.  Each leg
adds a positive :math:`\tau` to the time, so this path is earlier.

Sensitivities
-------------

For a leg with a gradient, the derivatives at fixed :math:`p` come from four
integrals over the depth :math:`w` below the top of the leg:

.. math::
   J_0 = \int \frac{\mathrm{d}w}{v^2 c}, \quad
   M_0 = \int \frac{p\,\mathrm{d}w}{c^3}, \quad
   J_1 = \int \frac{w\,\mathrm{d}w}{v^2 c}, \quad
   M_1 = \int \frac{w\,\mathrm{d}w}{c^3}.

All four have closed forms without the division by :math:`g`.  A change
:math:`\delta V_k` moves the velocity line of layer :math:`k`.  Each leg in
the layer then changes :math:`\tau` by :math:`-J_0\,\delta V_k` and
:math:`X` by :math:`M_0\,\delta V_k`.  A change :math:`\delta g_k` of the
gradient changes the velocity by :math:`\delta g_k\,(z - D_k)`.  A leg with
its top at :math:`z_t` then changes :math:`\tau` by
:math:`-\bigl((z_t - D_k)J_0 + J_1\bigr)\,\delta g_k` and :math:`X` by
:math:`\bigl((z_t - D_k)M_0 + p\,M_1\bigr)\,\delta g_k`.  As in
`Fixed-topology analytic sensitivities`_, the ray parameter changes by
:math:`-\delta X/X_p`, and the time between fixed endpoints by
:math:`\delta\tau`.  A move of the top :math:`D_k` of a layer with a
gradient also moves its velocity line.  This adds :math:`g_k J_0` to the
time and :math:`-g_k M_0` to the offset of each leg in the layer, besides
the change of the leg lengths.  The arc of `Two endpoints in one layer`_ has
closed-form derivatives.

A ray that turns in another layer has one more leg: the arc from the depth
where it enters layer :math:`m` to the turning point and back.  The turning
point moves with the velocity, and :math:`M_0` has no finite value up to it.
The derivatives of the offset :math:`X_a` and the intercept time
:math:`\tau_a = T_a - p X_a` of the arc replace the four integrals.  With the
last terms of `Rays that turn in another layer`_,

.. math::
   X_a = \frac{2 u c_e}{|g_m|}, \qquad
   \tau_a = \frac{2\,(\operatorname{atanh} c_e - c_e)}{|g_m|},

they are

.. math::
   J_0 = \frac{2 c_e}{|g_m|\,v_e}, \quad
   M_0 = -\frac{2 p v_e}{|g_m|\,c_e}, \quad
   J_1 = \frac{\tau_a}{g_m}, \quad
   M_1 = -\frac{X_a}{g_m\,p}.

The rules above then hold, with the depth where the ray enters layer
:math:`m` as :math:`z_t`.  The derivatives are valid while the turning point
stays in its layer.  At a fold, :math:`X_p = 0`: the ray parameter has no
derivatives, and the record is invalid.  Towards a fold, the derivatives of
:math:`p` grow without limit, and those of the time stay finite.  Near it, the
linear prediction of :math:`p` holds only for changes that shift the offset at
fixed :math:`p` by much less than ``branch_edge_distance``.

:class:`~laytracer.RaySensitivity` gives the derivatives with respect to the
gradients in ``dtravel_time_dvp_gradient`` and
``dray_parameter_dvp_gradient``, and the same for ``dVs_dz``.  For a layer
of constant velocity, they give the effect of a small gradient.  Each leg
then contributes :math:`(z_m - D_k)` times its derivative with respect to
:math:`V_k`, where :math:`z_m` is the depth of the middle of the leg.

Restrictions
------------

- A ray that turns is traced only for the direct wave, with one turning
  point.  Other itineraries whose ray would have to turn give NaN outputs
  and a ``failure_reason``.  A ray that turns between two interactions,
  such as a free-surface multiple of a diving wave, is not traced.  Nor is
  a ray with more than one turning point (see `Channels`_).
- A wave along an interface where the velocity on the side with
  :math:`v_i` increases away from the interface raises a ``ValueError``.

:ref:`sphx_glr_examples_06_gradient_layers.py` compares a layer with a
gradient and the same layer split into thin layers of constant velocity.
:ref:`sphx_glr_examples_07_turning_waves.py` shows the branches of two models,
a triplication and the waves along interfaces.

----

Extension to 3-D layered media
==============================

The formulae above are written in a local incidence coordinate system. The
ray geometry is two-dimensional because the velocity model varies only with
depth, so the horizontal slowness direction is fixed along the path. P and
SV particle motions are in the radial-vertical incidence plane; SH motion is
polarized along the transverse axis perpendicular to that plane.

The 2-D reduction is therefore a reduction of geometry and material
dependence, not a statement that every displacement vector lies in the
incidence plane. Because horizontally layered media possess *cylindrical
symmetry* about the vertical axis through the source, any source-receiver
pair in three-dimensional space can be **reduced to an equivalent 2-D
problem** without loss of generality (:cite:t:`Cerveny2001`, Ch. 3;
:cite:t:`AkiRichards2002`, Ch. 4). The local incidence plane is obtained
by rotating the 2-D problem into the source-receiver azimuth.

Coordinate projection
---------------------

Let the source position be :math:`\mathbf{s} = (x_s, y_s, z_s)` and the
receiver position :math:`\mathbf{r} = (x_r, y_r, z_r)`.  The
**epicentral distance** (horizontal distance) is

.. math::
   \Delta = \sqrt{(x_r - x_s)^2 + (y_r - y_s)^2}

and the **unit direction vector** from source to receiver in the
horizontal plane is

.. math::
   \hat{\mathbf{u}} = \frac{1}{\Delta}
       \begin{pmatrix} x_r - x_s \\ y_r - y_s \end{pmatrix},
   \qquad \Delta > 0

(for vanishing :math:`\Delta` the azimuth is arbitrary, and we default to
:math:`\hat{\mathbf{u}} = (1,\,0)`).

The 2-D ray tracing problem is then solved exactly as described in the
preceding sections, with the epicentral distance :math:`\Delta` playing
the role of the target offset :math:`X_R` and the depth coordinates
:math:`z_s, z_r` determining the traversed layers.

Back-projection to 3-D
----------------------

Once the 2-D ray path :math:`\{(x_k^{(2\mathrm{D})},\, z_k)\}_{k=0}^M`
has been computed, it is mapped back to 3-D Cartesian coordinates via

.. math::
   \begin{aligned}
   X_k &= x_s + x_k^{(2\mathrm{D})}\;\hat{u}_x, \\
   Y_k &= y_s + x_k^{(2\mathrm{D})}\;\hat{u}_y, \\
   Z_k &= z_k.
   \end{aligned}

This simply *sweeps* the 2-D ray along the source-receiver azimuth.

Validity of amplitude attributes
--------------------------------

Because the medium properties depend only on depth, every quantity
computed from the 2-D ray remains valid in 3-D:

- **Ray parameter** :math:`p` — determined solely by Snell's law across
  horizontal interfaces.
- **Travel time** — sum of vertical-slowness contributions
  :math:`\Delta t_k`, unchanged by azimuth.
- **Attenuation operator** :math:`t^*` — depends only on
  :math:`\Delta t_k` and :math:`Q_k`.
- **Geometrical spreading** — the formula incorporates the
  epicentral distance :math:`X` to capture the 3-D cylindrical
  divergence of the ray-tube out of the incidence plane
  (:cite:t:`Cerveny2001`, §4.10).
- **Interface coefficients** - scalar reflection/transmission
  coefficients depend on ray parameter and layer elastic properties, not
  on absolute azimuth. P and SV use the coupled P-SV coefficients; SH uses
  the decoupled SH-SH coefficients. The SH polarization direction itself
  rotates with the source-receiver azimuth.

Thus, the layered-media solver operates in the 2-D incidence plane; the
3-D ray geometry and scalar amplitude attributes are recovered by rotation.
`Parallel dipping layers`_ extends the same reduction to layers that all dip
by one angle.
Full vector receiver components or source radiation patterns require an
additional polarization/projection step.  The legacy ``trans_product`` is a
real, nonnegative product of coefficient magnitudes.  Request
``complex_coefficient_product`` separately when polarity and post-critical
phase are needed; for the same compatible path,
``trans_product == abs(complex_coefficient_product)``.  Neither coefficient
product nor the spreading factor is a complete synthetic amplitude because
source radiation, free-surface response, polarization projection, and
finite-frequency effects are outside this operator.  Density and quality
factor columns are validated only when an output that depends on them is
requested.

----

.. _dipping-layers:

Parallel dipping layers
=======================

With the argument ``dip`` of :func:`~laytracer.trace_rays`, all interfaces
are parallel planes that dip by the angle :math:`\delta` toward the azimuth
:math:`\varphi`, as :class:`~laytracer.LayerDip` describes.  In a frame that
turns with the layers, the model depends only on the distance along the
normal of the layers.  It is a horizontally layered model in that frame, so
the method of the preceding sections applies without change, and every ray
stays in one plane: the plane that holds the source, the receiver and the
normal.

Frame of the layers
-------------------

The unit vectors of the frame are

.. math::

   \mathbf{e}_1 &= (\cos\delta\cos\varphi,\ \cos\delta\sin\varphi,\ \sin\delta), \\
   \mathbf{e}_2 &= (-\sin\varphi,\ \cos\varphi,\ 0), \\
   \mathbf{n} &= (-\sin\delta\cos\varphi,\ -\sin\delta\sin\varphi,\ \cos\delta).

:math:`\mathbf{e}_1` runs down the dip along the layers, :math:`\mathbf{e}_2`
along the strike, and :math:`\mathbf{n}` is normal to the layers and points
toward the deeper ones.  A point :math:`\mathbf{P}` has the coordinates

.. math::
   \mathbf{P}' = R\,(\mathbf{P} - \mathbf{O}), \qquad
   \mathbf{O} = (x_0, y_0, 0),

in this frame, where the rows of :math:`R` are :math:`\mathbf{e}_1`,
:math:`\mathbf{e}_2` and :math:`\mathbf{n}`, and :math:`(x_0, y_0)` is the
``origin`` of the dip.  The third coordinate is the distance along the
normal, which takes the place of the depth.  LayTracer traces the ray between
:math:`\mathbf{P}'_s` and :math:`\mathbf{P}'_r` and returns its path as
:math:`\mathbf{P} = \mathbf{O} + R^{\mathsf{T}}\mathbf{P}'`.

Meaning of the model columns
----------------------------

The velocity model is the log of a vertical well at the origin of the dip:

- ``Depth`` gives the vertical depth :math:`D_k` of the top of layer
  :math:`k` at the origin.  The interface lies at the distance
  :math:`\zeta_k = D_k\cos\delta` from :math:`\mathbf{O}` along the normal,
  and at the vertical depth

  .. math::
     z_k(x, y) = D_k + \tan\delta\,\bigl((x - x_0)\cos\varphi
     + (y - y_0)\sin\varphi\bigr)

  at the point :math:`(x, y)`, which
  :meth:`~laytracer.LayerDip.vertical_depth` gives.
- ``dVp_dz`` and ``dVs_dz`` are the vertical gradients :math:`g_k` along
  that well.  Along the normal, the gradient is
  :math:`g'_k = g_k/\cos\delta`, so that the velocities of the log at the
  origin do not change.
- ``Vp``, ``Vs``, ``Rho``, ``Qp`` and ``Qs`` keep their meaning.  As for
  horizontal layers, the first layer continues upward and the last layer
  downward.

The depths of an :class:`~laytracer.Interaction` and of the ``reflection``
and ``refraction`` arguments are ``Depth`` values.

Outputs
-------

Travel times, :math:`t^*`, spreading, interface coefficients, wavefront
curvatures, branches, turning layers, KMAH indices and diagnostics do not
depend on the frame.  The ray paths are in the frame of the user.  Four
outputs refer to the frame of the layers:

- ``ray_parameters`` is the component of the slowness along the layers, in
  the plane of the ray.
- :math:`X` in ``doffset_dray_parameter`` is the offset along the layers.
- ``endpoint_cosines`` are the cosines of the angle between the ray and
  :math:`\mathbf{n}`.
- ``endpoint_directions`` is +1 where the ray moves toward the deeper layers
  along :math:`\mathbf{n}`.

``TraceResult.dip`` records the dip.  A pair that an itinerary cannot reach
gets NaN outputs, an empty ray path and a ``failure_reason`` in its
diagnostics, and the other pairs of the call keep their values.  This
happens, for example, for a receiver beyond the line where an interface
reaches the surface: the receiver lies below the interface, and a reflection
from above cannot reach it.  Without ``dip``, such a pair raises a
``ValueError``.

Sensitivities
-------------

The records of :class:`~laytracer.RaySensitivity` give the derivatives with
respect to the inputs of the user.  The chain rule turns the derivatives of
the frame of the layers into

.. math::
   T_{\mathbf{P}} = R^{\mathsf{T}}\,T_{\mathbf{P}'}, \qquad
   T_{D_k} = \cos\delta\,T_{\zeta_k}, \qquad
   T_{g_k} = \frac{T_{g'_k}}{\cos\delta},

for the source and the receiver, the interfaces and the gradients.  The
derivatives with respect to the velocities do not change, and those of the
ray parameter follow the same rules.  For the derivatives with respect to
the angles, the interfaces turn about the vertical through the origin, where
their ``Depth`` values stay fixed.  With the derivatives of the frame of the
user,

.. math::

   T_\delta &= \sum_{\mathbf{P}} T_{\mathbf{P}} \cdot
   R^{\mathsf{T}} R_\delta\,(\mathbf{P} - \mathbf{O})
   + \tan\delta\,\Bigl(-\sum_{k \ge 1} D_k\,T_{D_k}
   + D_0\,g_0\,T_{V_0} + \sum_k g_k\,T_{g_k}\Bigr), \\
   T_\varphi &= \sum_{\mathbf{P}} T_{\mathbf{P}} \cdot
   R^{\mathsf{T}} R_\varphi\,(\mathbf{P} - \mathbf{O}),

where the sums over :math:`\mathbf{P}` run over the source and the receiver,
and :math:`R_\delta` and :math:`R_\varphi` are the derivatives of :math:`R`.
The first sum moves the endpoints in the frame of the layers.  The other
terms move the interfaces along the normal, :math:`\partial\zeta_k/\partial
\delta = -D_k\sin\delta`, and change the gradients along it,
:math:`\partial g'_k/\partial\delta = g_k\sin\delta/\cos^2\delta`.  The term
with :math:`D_0` moves the velocity line of the first layer, whose top is not
an interface.  ``dtravel_time_ddip`` and ``dtravel_time_dazimuth`` hold
these derivatives in s per degree, and ``dray_parameter_ddip`` and
``dray_parameter_dazimuth`` the same forms for :math:`p`.  A dip of zero
gives them too, with :math:`T_\varphi = 0`, so that an inversion for the dip
can start from horizontal layers.  There, an inversion for both angles needs
other unknowns, such as :math:`\delta\cos\varphi` and
:math:`\delta\sin\varphi`, whose derivatives are :math:`T_\delta` for the
azimuths 0 and 90 degrees.

Restrictions
------------

- All interfaces have one dip and one azimuth.  With different dips, a ray
  leaves its plane, and the offset equation in :math:`q` does not apply; this
  needs a three-dimensional two-point solver.
- As for horizontal layers, the model continues above the ground.  Where an
  interface crops out between the endpoints, a path can leave the ground;
  LayTracer does not check this.
- :func:`~laytracer.trace_all_direct_rays` does not take ``dip``.
- :func:`~laytracer.plot.ray_explorer` draws results with a dip only when
  the source and the receivers lie in the vertical plane along the dip
  direction.  Only there does each ray stay in the drawn section.
- :func:`~laytracer.plot.rays_2d` draws the layers where they cut the
  vertical x-z plane through the origin, and :func:`~laytracer.plot.rays_3d`
  draws the interfaces as planes.

:ref:`sphx_glr_examples_08_dipping_layers.py` compares the reflection and the
head wave of a dipping interface with exact solutions.  It also traces the
reflections from three dipping interfaces, with and without a velocity
gradient in one layer.

----

.. only:: html

   References
   ==========

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
