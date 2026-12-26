.. _comparison-turning-rays:

Turning rays and later arrivals
===============================

In layers where the velocity increases with depth, rays turn, and more than
one ray of the direct wave can reach a receiver.  ``trace_all_direct_rays``
returns all of these rays, with the layer in which each ray turns and its
KMAH index (see :ref:`turning-rays` and :ref:`caustics`).  This page compares
them with exact rays and with two ray tracers for layered models: cake of
Pyrocko :cite:p:`HeimannEtAl2017` and TauPy of ObsPy
:cite:p:`KrischerEtAl2015`.  It compares every ray at each receiver, not only
the first arrival.  The script is ``comparisons/turning_rays.py``.

Setup
-----

- **Models:** the four models of :ref:`comparison-gradient-first-arrivals`
  without a dip, because cake and TauPy have horizontal layers only
  (Table 1).  The page uses their P velocities.

  - *Model III* of :cite:t:`KimBaag2002`, from example 02: the source is at
    100 km depth, below all interfaces.
  - *Five layers* of :cite:t:`FangChen2019`, from example 07: layers 1, 3 and
    5 have gradients, and layers 2 and 4 have a constant velocity.  A slower
    half-space lies below 500 m.
  - *Transition zone*, from example 07: the gradient is ten times larger
    between 1000 and 1100 m, which gives a triplication.
  - *Sediment layer*, from example 06: :math:`V_P = 1800 + 0.9\,z` m/s down
    to 2000 m, over a basement of 4500 m/s.

- **Source and receivers:** the source is at offset 0, and the receivers are
  at the surface (Table 1).
- **Exact reference:** no gradient in these models is negative, so a ray can
  turn only at its deepest point.  The reference finds all rays of the
  direct wave at each offset:

  - The rays form families: the rays without a turning point, and the rays
    that turn in each layer with a positive gradient at or below the source.
  - In each family, the offset *X* and the time *T* of a ray are closed forms
    of its ray parameter *p*.  The folds of a family, where
    :math:`dX/dp = 0`, divide it into pieces on which *X* changes
    monotonically with *p*.
  - On each piece, at most one ray reaches a given offset.  The reference
    finds this ray in float64, and then solves for it again in mpmath at 40
    significant digits.

- **KMAH index:** the number of caustics that a ray touches
  :cite:p:`Cerveny2001`.  In these models, a turning ray touches one caustic
  if *X* increases with *p* on its piece, and none if *X* decreases.  A ray
  without a turning point touches no caustic.  The reference gets the sign
  of :math:`dX/dp` from its closed form.

.. tabularcolumns:: \Y{0.11}\Y{0.08}\Y{0.12}\Y{0.13}\Y{0.10}\Y{0.10}\Y{0.12}\Y{0.07}\Y{0.09}\Y{0.08}

.. csv-table:: **Table 1.** The models of the page and their exact rays.
   Each model comes from the gallery example in the second column.  The
   velocity in each layer is the velocity at its top plus the gradient times
   the depth below the top.  The last three columns give the number of exact
   rays, the number of offsets that two or three rays reach, and the number
   of offsets that no ray of the direct wave reaches.
   :file: turning_rays/models.csv
   :header-rows: 1

Figure 1 shows all exact rays and the rays of LayTracer.

.. figure:: turning_rays/branches.png
   :width: 100%
   :alt: Reduced time of all rays of the direct wave against the offset, and
         the number of rays at each offset, for the four models.

   **Figure 1.** Upper panels: the reduced time :math:`T - X/v_r` of all rays
   against the offset *X*, with the reduction velocity :math:`v_r` on the
   vertical axis.  The lines are the exact rays.  Their colour gives the
   layer in which they turn, and a dashed line marks the KMAH index 1.  The
   open circles are the rays of LayTracer with the default tolerance.  Lower
   panels: the number of exact rays (grey bars) and of LayTracer rays
   (circles) at each offset.  Each circle is on a line, and the circles are
   at the tops of the bars: LayTracer finds every ray.  (a) The rays leave
   the source upward up to 290 km offset, and downward beyond it.  (b) Two
   rays reach the offsets from 1.625 to 2.05 km.  No ray reaches the offsets
   from 0.625 to 0.7 km and beyond 2.475 km.  (c) Three rays reach each
   offset from 3.7 to 7.3 km: the rays that turn above the transition zone
   (orange), in it (green) and below it (red).  The rays that turn in the
   zone have the KMAH index 1.  (d) No ray of the direct wave reaches the
   offsets beyond 5.4 km.

LayTracer
---------

Table 2 compares LayTracer with the exact reference at all offsets.

- **Call:** one call of ``trace_all_direct_rays`` for each receiver gives all
  rays of the direct wave, sorted by time, with their ``turning_layers`` and
  ``kmah_indices``.
- **Pairs:** at each offset, the script pairs the LayTracer rays with the
  exact rays by the rule of the next section.
- **Rays in the layer of the source:** in the five layers, the transition
  zone and the sediment layer, the source and the receivers are in the first
  layer.  A ray in this layer, with or without a turning point, is an arc of
  a circle in closed form.  Its errors are at the level of rounding for each
  ``tol``.
- **Other rays without a turning point:** in Model III, the two-point solve
  stops when the offset of the ray is within ``tol`` of the target offset.
  The error of the time is therefore about ``tol`` times the ray parameter.
- **Rays that turn in a deeper layer:** their solve stops when the offset is
  within about 16 rounding errors of the target offset, for each ``tol``.
  Their errors are at the level of rounding.
- **Branches:** LayTracer finds every exact ray and no other ray.  Each ray
  has the same turning layer and KMAH index as its exact partner.

.. tabularcolumns:: \Y{0.10}\Y{0.08}\Y{0.09}\Y{0.09}\Y{0.11}\Y{0.11}\Y{0.10}\Y{0.11}\Y{0.10}\Y{0.11}

.. csv-table:: **Table 2.** LayTracer against the exact reference for the
   default offset tolerance and for a tight one.  The columns give the rays
   found, the rays without an exact partner, the largest errors, the number
   of rays with another turning layer or KMAH index than their partner, and
   the run time per receiver in one process.  Only the errors of the rays
   without a turning point in Model III change with ``tol``.  All other
   errors are at the level of rounding for both tolerances.
   :file: turning_rays/laytracer.csv
   :header-rows: 1

cake and TauPy
--------------

Both codes trace rays in a spherical Earth.  They get the flat model as on
:ref:`comparison-direct-waves`:

- **cake:** each flat layer is a shell on a sphere of radius *R*, from 1e10
  to 1e14 m, and each offset *X* is the angle *X*/*R*.  cake gives the
  arrivals of the phases ``p`` and ``P``: the rays that leave the source
  upward and downward.  cake divides by zero for a layer whose thickness is
  1e-9 times the radius of its top.  The script splits such a layer in two,
  which does not change the model (Table 5).
- **TauPy:** the model goes through the exact Earth-flattening transform
  :cite:p:`Chapman1973`, and the velocities of each constant layer get the
  tilt 1e-8.  TauPy gives the arrivals of the phases ``p`` and ``Pg``, with
  ``ray_param_tol`` = 1e-6 s/rad.
- **Sublayers and sampling for TauPy:** TauP approximates the velocity
  between the points of its model file.  The script therefore also splits
  each gradient layer into sublayers of the same thickness, from the surface
  to 10 % below the deepest exact ray.  TauP builds each model with its
  default sampling.  With the thinnest sublayers, it also builds the model
  with the fine sampling of :ref:`comparison-direct-waves` and with a finer
  one, which has steps of 1.1 s/rad in the ray parameter.

The codes give arrivals by phase name, so the script sorts them:

- **Pairs:** at each offset, an arrival and an exact ray form a pair if their
  times differ by at most 50 ms and their ray parameters by at most a
  relative 2e-3.  Of all such pairs, the script takes the set with the
  smallest sum of differences, each divided by its limit.  An exact ray
  without a pair is missing.
- **Other arrivals:** the phases also give arrivals that are not rays of the
  direct wave.

  - *Reflections* from the interfaces below the source.  The phases ``P`` and
    ``Pg`` include the reflections beyond the critical offset.  LayTracer
    traces them with the ``reflection`` argument of ``trace_rays``.
  - Waves *along an interface*.  TauPy gives them at the top of a constant
    layer: because of the tilt, some rays turn just below the top of this
    layer.
  - *Repeated* arrivals: the same arrival twice at one offset.
  - *Other* arrivals: none of the above.

  An arrival is a reflection or a wave along an interface if its time
  differs from the exact time of that wave by at most ten times the largest
  error of the code at the rays of the direct wave, or 1e-5 s, and its ray
  parameter by at most a relative 2e-3.

Figure 2 shows how the settings change the errors of cake and TauPy.

.. figure:: turning_rays/settings.png
   :width: 100%
   :alt: Largest time errors of cake against the radius of its sphere, and of
         TauPy against the number of points in its model file.

   **Figure 2.** Largest time error of cake and TauPy at the exact rays of
   each model, for the settings that find all exact rays.  (a) cake against
   the radius *R* of its sphere.  (b) TauPy against the number of points in
   its model file, with ``ray_param_tol`` = 1e-6 s/rad.  The lines join the
   settings of a model with the default sampling, from no sublayers on the
   left to the thinnest sublayers on the right.  The open and the filled markers are the
   fine and the finer sampling with the thinnest sublayers.  The dotted line
   is the largest error of LayTracer with its default tolerance, in Model
   III.  In the other three models, the errors of LayTracer are at the level
   of rounding, below the axes (Table 2).  The errors of cake decrease in
   proportion to 1/*R* in three models, up to the largest radius.  In the
   five layers, they are smallest at *R* = 3e10 m and then increase with
   *R*.  The errors of TauPy decrease with thinner sublayers and with a finer
   sampling.

- **cake in the five layers:** the rays that stay in the first layer have
  errors that decrease in proportion to 1/*R*.  The rays that turn deeper
  cross the layers of constant velocity.  Their errors are smallest at
  *R* = 3e10 m and increase with *R* above it.  This is the same as on
  :ref:`comparison-direct-waves`, where all layers have a constant
  velocity.
- **TauPy:** without sublayers, it misses the last ray before the shadow
  zone of the sediment layer, at 5.4 km offset.  This ray turns 0.18 m
  above the basement.  With sublayers, TauPy finds all rays.

Table 3 gives the setting of each code with the smallest largest error, and
Figure 3 shows the errors of these settings at each offset.

.. tabularcolumns:: \Y{0.10}\Y{0.09}\Y{0.15}\Y{0.09}\Y{0.15}\Y{0.10}\Y{0.10}\Y{0.11}\Y{0.11}

.. csv-table:: **Table 3.** cake and TauPy at their best setting for each
   model: the setting with the smallest largest time error of those that
   find all exact rays.  The columns give the rays found, the other arrivals,
   the largest errors, the run time per receiver in one process, and the time
   to build the TauP model.  The best settings are the largest radius for
   cake, except in the five layers, and the thinnest sublayers with the finer
   sampling for TauPy.
   :file: turning_rays/codes.csv
   :header-rows: 1

.. figure:: turning_rays/errors.png
   :width: 100%
   :alt: Largest time errors and relative errors of the ray parameter of
         LayTracer, cake and TauPy against the offset.

   **Figure 3.** Largest time error (a to d) and largest relative error of
   the ray parameter (e to h) over the exact rays at each offset, for
   LayTracer and for cake and TauPy at their settings of Table 3.  Errors
   below 1e-16 s and 1e-17 are drawn at these values.  The thick black line
   of LayTracer with the default tolerance and the thin grey line with
   ``tol`` = 1e-9 m are the same in (b) to (d) and (f) to (h): there, all
   rays are exact to rounding for both tolerances.  In (a) and (e), the
   errors of the rays without a turning point with the default tolerance
   reach 1.1e-8 s.  The errors of cake increase with the offset in all
   models.  In (b), they increase at 0.725 km, where the rays begin to cross
   the layer of constant velocity at 100 m.  The errors of TauPy are largest
   in Model III, about 1e-6 s at all offsets.

.. dropdown:: Table 4. cake and TauPy at all settings

   The same columns as Table 3, for each setting of cake and TauPy.

   .. tabularcolumns:: \Y{0.10}\Y{0.09}\Y{0.15}\Y{0.09}\Y{0.15}\Y{0.10}\Y{0.10}\Y{0.11}\Y{0.11}

   .. csv-table::
      :file: turning_rays/settings.csv
      :header-rows: 1

The other arrivals of the codes (Tables 3 and 4):

- **Reflections:** both codes give 128 reflections in the five layers, and
  32 or 33 in the sediment layer.  All of them are beyond the critical
  offset.  At the settings of Table 3, their times differ from the exact
  reflection times by at most 3.4e-8 s.
- **Along an interface:** TauPy gives 97 such arrivals in the five layers and
  39 in the sediment layer, for each setting.  At the settings of Table 3,
  their times differ from the exact times of these waves by at most
  3.6e-7 s.
- **Other:** at *R* = 1e10 m in the five layers and at *R* = 3e10 m in the
  sediment layer, cake also gives 80 and 30 other arrivals.  Their ray
  parameter is 1/*v* of the constant layer below an interface, but many of
  them have the same time at several offsets.  They are not waves of the
  model.  cake gives no such arrival at the other radii.

Result
------

- LayTracer finds all 381 exact rays of the four models, and no other ray.
  Each ray has the turning layer and the KMAH index of its exact partner.
  With the default tolerance, its largest error is 1.1e-8 s, at the rays
  without a turning point of Model III.  With ``tol`` = 1e-9 m, it is
  1.4e-14 s.  All its other errors are at the level of rounding.
- cake finds all exact rays at each radius.  At the best radius of each
  model, its largest errors are 1.6e-11 to 4.9e-8 s.  Where the rays cross a
  layer of constant velocity, its errors increase with the radius.
- TauPy finds all exact rays when the gradient layers are split into
  sublayers.  With the thinnest sublayers and the finer sampling, its
  largest errors are 3.3e-9 to 9.3e-7 s.
- In cake and TauPy, the phases of the direct wave also give reflections,
  and in TauPy waves along an interface.  At two radii, cake also gives
  arrivals that are not waves of the model.  ``trace_all_direct_rays``
  gives only the rays of the direct wave.
- A difference between LayTracer and cake or TauPy is therefore an error of
  cake or TauPy.

Run
---

.. tabularcolumns:: \Y{0.2}\Y{0.8}

.. csv-table:: **Table 5.** Information on the run that computed the results of
   this page.  A row "LayTracer rerun", if there is one, names a later run that
   computed only the LayTracer results again.
   :file: turning_rays/run.csv
   :header-rows: 1

``comparisons/README.md`` tells how to compute the results again.

.. only:: html

   References
   ----------

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
