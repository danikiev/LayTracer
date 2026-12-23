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
is the ray angle from vertical in layer :math:`k`.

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
reflector of a wave that comes from above.

----

.. _head-waves-first-arrivals:

Head waves and first arrivals
=============================

A ray cannot turn inside a flat layer of constant velocity.  The first arrival
between two points is therefore the direct wave or a head wave.  A head wave
runs along an interface at depth :math:`d` in the layer beyond it: in the layer
below :math:`d` if both endpoints are above :math:`d`, and in the layer above
:math:`d` if both endpoints are below it.  Let :math:`v_n` be the velocity of
that layer, and let :math:`h_k` and :math:`v_k` be the thicknesses and
velocities of the legs between the endpoints and the interface.  The head wave
has the closed form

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

``Interaction(depth, "head", phase)`` is the only interaction of its
itinerary, and its phase is the source phase.  LayTracer evaluates the closed
form without a root solve, and the diagnostics report ``method="head_wave"``.
Where the head wave does not exist, its outputs are NaN and its ray path is
empty.  The attenuation operator adds :math:`L/(v_n Q_n)` for the path along
the interface.  The sensitivities use the leg derivatives of
`Fixed-topology analytic sensitivities`_ at :math:`p = 1/v_n` and add

.. math::
   \frac{\partial T}{\partial v_n} = -\frac{L}{v_n^2}, \qquad
   \frac{\partial p}{\partial v_n} = -\frac{1}{v_n^2}.

The ray parameter does not depend on the geometry.  Therefore
:math:`\partial X/\partial p` is infinite, and all other ray-parameter
derivatives are zero.

With ``first_arrival=True``, :func:`~laytracer.trace_rays` traces the direct
wave, evaluates every head wave that exists, and returns the earliest.  The
``branches`` output is -1 for the direct wave, or the row of the head-wave
interface in the ``Depth`` column.  Each phase is traced on its own velocity,
without mode conversion.  The result is the first-arrival time that an
eikonal solver computes on a grid of Vp or Vs, but LayTracer computes it
from rays, without a grid.
A velocity gradient split into thin layers of constant velocity gives a chain
of head waves.  As the layers get thinner, their first arrival approaches that
of the diving wave.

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
:ref:`sphx_glr_examples_07_head_waves_first_arrivals.py` for the amplitudes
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
:math:`C/Q` approaches the Newton step :math:`-C/B`.  The iteration is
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
the interface coefficients and the sensitivities below.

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
traversed leg changes.

These are deliberately **local** derivatives of the solved ray.  They are
valid only while the endpoint layer membership, prescribed phase itinerary,
and propagating branch remain unchanged.  A perturbation that moves an
endpoint across an interface, creates or removes a leg, changes the selected
arrival, or reaches critical incidence is outside this linearization, and
the derivatives themselves do not detect it.  A sensitivity record is marked
invalid, with a reason, only when the ray cannot be differentiated: no ray
exists, its ray parameter is not finite, a leg is at or beyond critical
incidence, or :math:`X_p` is not positive and finite.  Near-critical rays, whose
linearization holds only for small perturbations, can be identified with the
``criticality_margin`` and ``conditioning`` fields of
:class:`~laytracer.SolveDiagnostics`.

----

Topology-safe traveltime approximation
======================================

The endpoint derivatives can replace repeated exact tracing in a dense local
source-receiver table.  For an exact anchor ray joining
:math:`\mathbf{s}_a` and :math:`\mathbf{r}_a`, LayTracer evaluates

.. math::
   T(\mathbf{s},\mathbf{r}) \approx T_a
   + \nabla_{\mathbf{s}}T_a\mathbin{\cdot}
     (\mathbf{s}-\mathbf{s}_a)
   + \nabla_{\mathbf{r}}T_a\mathbin{\cdot}
     (\mathbf{r}-\mathbf{r}_a).

This is the default first-order interpolation of one selected arrival, not a
new ray solve.  The velocity model and any explicit
:class:`~laytracer.RayItinerary` are fixed for the lifetime of a
:class:`~laytracer.TravelTimeApproximator`. Changing either requires refitting.

Second-order endpoint prediction is available with ``predict(order=2)``.  Let
:math:`R` be the anchor's horizontal offset, :math:`p` its physical ray
parameter, :math:`X_p=\partial X/\partial p`, and :math:`p'` the directional
change in ray parameter obtained from the endpoint derivatives.  If
:math:`\delta\mathbf{r}_\perp` is the component of the relative horizontal
endpoint displacement perpendicular to the anchor azimuth, the directional
curvature is

.. math::
   T'' = X_p(p')^2
   + \frac{p}{R}\|\delta\mathbf{r}_\perp\|^2.

The zero-offset limit replaces the second term by
:math:`\|\delta\mathbf{r}\|^2/X_p`.  LayTracer adds :math:`T''/2` to the
linear prediction.  Direct endpoints in the same physical layer use the exact
homogeneous straight-path traveltime instead, including the horizontal limit.
Coincident endpoints have no derivatives, so an anchor pair of this kind
predicts nothing.  Second order remains a local, fixed-topology
approximation; it does not make extrapolation across a layer boundary or ray
branch valid.

Anchor coverage
---------------

:func:`~laytracer.select_anchors` uses deterministic farthest-point coverage
of an arbitrary three-dimensional point cloud.  It starts from the
lexicographically smallest point in each group and adds the farthest point
until every target lies within the requested Euclidean distance of an anchor.
During approximator fitting, source and receiver anchors are initially
selected independently within their physical endpoint layers.  The sets are
then refined until every reachable fitting pair has a topology-compatible
anchor pair inside both distance limits.  A limit of ``None`` keeps every
supplied endpoint of that type as an exact anchor.

The final Cartesian product of source and receiver anchors is traced once with
sensitivities and diagnostics.  When one endpoint type is retained exactly,
coverage is refined independently for each exact endpoint and topology; this
avoids repeatedly scanning the full anchor-pair product.  For each prediction,
candidate anchor pairs are ranked using the source and receiver distances
normalized by their respective limits.  The nearest compatible valid
sensitivity supplies the first- or second-order prediction above.

Topology and validity
---------------------

Compatibility is defined by the ordered physical path legs.  Each leg records
its model-layer index, phase, and vertical direction.  Consequently, the
approximator does not use an anchor that would move an endpoint across an
interface, reverse the vertical direction of a direct ray, change a prescribed
itinerary, or switch phase sequence.

Unsupported predictions are not silently retraced.  They are returned as
``NaN`` with a validity mask and one of four reason codes:

- ``unreachable_topology``: the requested fixed itinerary cannot connect the endpoints;
- ``no_topology_match``: no fitted anchor ray represents the requested branch;
- ``outside_anchor_distance``: compatible anchors exist but are beyond a distance limit;
- ``invalid_anchor_sensitivity``: compatible nearby anchor rays have unusable derivatives.

Anchor distance controls locality but is not an intrinsic error estimate.
Approximation error depends on model contrasts, geometry, and distance from
the anchor, and can be largest near rapidly varying configurations such as
very short source-receiver offsets.  The second-order mode reduces this local
curvature error but does not provide an error bound. Applications should select
distance limits using representative validation retraces. LayTracer
deliberately does not perform those retraces, adapt anchors to an error
tolerance, or fall back to exact tracing automatically. The visual
accuracy--cost experiments in
:ref:`sphx_glr_examples_06_visualizing_sensitivities.py` illustrate this
validation workflow.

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
the classical geometrical spreading factor :math:`L` relates the solid angle
of the ray tube at the source to its cross-sectional area at the receiver
(:cite:t:`Cerveny2001`, :cite:t:`AkiRichards2002`):

.. math::
    L = \sqrt{\frac{X \cdot \cos\theta_s \cdot \cos\theta_r}{p}
                            \left| \frac{\partial X}{\partial p} \right|}

where :math:`\theta_s, \theta_r` are the ray angles at source and
receiver. 
Equation above defines the **relative geometrical spreading** (see :cite:t:`Cerveny2001`, Eq. 4.10.22), which measures the ray-tube geometrical divergence strictly from the ray curvature, without the source-point velocity multiplier :math:`1/v_r`. 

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

Near the endpoint the velocity is constant and the rays are straight.  The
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
  cone.  An endpoint on the interface takes the velocity of the layer on the
  side of the endpoints.
- **Receiver on the interface of the last interaction:** the wave at the
  receiver is the outgoing one, with its velocity and cosine.  The spreading,
  the coefficient product and the derivatives belong to the same wave.
- **Coincident endpoints:** the three outputs are NaN.

For every ray except a head wave, each leg adds
:math:`h_k v_k/c_k^3 > 0` to :math:`X_p`.  :math:`X_p` is therefore
positive, :math:`\kappa_{\mathrm{in}}` is positive and finite, and no
caustic occurs.  As for the spreading, :math:`X_p` and the cosines are
evaluated from :math:`q`, so they keep full precision near grazing
incidence.

----

Reflection and transmission coefficients
========================================

In layered media, wave amplitudes are modified at every crossed interface.
LayTracer computes interface coefficients using the full angle-dependent P-SV Zoeppritz formulation for P and SV, and the decoupled SH-SH formulation for SH.  Two variants are available via the ``transcoef_method`` parameter:

- ``"standard"`` — displacement-amplitude coefficients (Zoeppritz); this is the default.
- ``"normalized"`` — energy-flux-normalized coefficients following :cite:t:`Cerveny2001`, Eq. 5.3.10.

The formulations hold for a solid on both sides of the interface.  At the
boundary of a fluid layer (:math:`v_S = 0`), the coefficient outputs raise a
``ValueError``, while travel times of P waves remain available.  An S wave does
not cross a fluid layer, so its outputs are NaN there.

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

.. only:: html

   References
   ==========

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
