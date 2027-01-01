.. _comparison-gradient-interactions:

Reflections, conversions and head waves in layers with velocity gradients
=========================================================================

LayTracer traces reflected, converted and head waves along a prescribed
itinerary, also through layers where the velocity changes with depth (see
:ref:`gradient-layers` and :ref:`interface-waves`).  This page compares these
waves with exact times and with two ray tracers for layered models: cake of
Pyrocko :cite:p:`HeimannEtAl2017` and TauPy of ObsPy
:cite:p:`KrischerEtAl2015`.  The script is
``comparisons/gradient_interactions.py``.

Setup
-----

- **Models:** three models of :ref:`comparison-turning-rays` that have
  interfaces between layers of different velocities (Table 1).  The S
  velocity of each layer is its P velocity divided by 1.732.

  - *Five layers* of :cite:t:`FangChen2019`, from example 07: the velocity
    jumps up at 100, 200 and 400 m, has no jump at 300 m, and jumps down at
    500 m.  The velocity just above 500 m, 3000 m/s, is the largest velocity
    of the model.
  - *Sediment layer*, from example 06: :math:`V_P = 1800 + 0.9\,z` m/s down
    to 2000 m, over a basement of 4500 m/s.
  - *Model III* of :cite:t:`KimBaag2002`, from example 02: the velocity
    jumps up from 5000 to 5200 m/s at 30 km.

- **Source and receivers:** the source is at offset 0, and the receivers are
  at the surface (Table 1).  In the five layers, the receivers reach 4 km, so
  that the waves along 300 and 500 m reach more of them.
- **Waves:** each wave has one interaction with one interface (Table 1).

  - *PP and PS reflections* from an interface below the source: the P wave
    goes down, and the reflected P or S wave goes up to the receiver.
  - *P to S conversion* on the way up: the P wave of the deep source becomes
    an S wave at 30 km.
  - *Head waves* along the top of a faster layer with a constant velocity: at
    100 m in the five layers and at 2000 m in the sediment layer.
  - *Waves along an interface* without a faster layer below it: at 300 m,
    where the velocity has no jump, and at 500 m, where the largest velocity
    of a gradient layer lies above a slower layer.  Each runs along the
    interface with the larger of the two velocities at it
    (:ref:`interface-waves`).

- **Exact reference:** a ray of these waves has no turning point.  Its offset
  *X* and its time *T* are sums of closed forms over its legs, as functions of
  the ray parameter *p*.  On each leg, *X* increases with *p*, so at most one
  ray reaches each offset.  The reference finds this ray in mpmath at 40
  significant digits.  A head wave or a wave along an interface has
  :math:`p = 1/v_i`, with :math:`v_i` the velocity along the interface, and
  :math:`T = X/v_i + \sum_k \tau_k` beyond its critical offset.

.. tabularcolumns:: \Y{0.24}\Y{0.09}\Y{0.17}\Y{0.11}\Y{0.27}\Y{0.12}

.. csv-table:: **Table 1.** The waves of the page.  Each model comes from the
   gallery example in the second column.  The last column gives the number of
   exact rays of the waves, summed over the offsets.
   :file: gradient_interactions/models.csv
   :header-rows: 1

Figure 1 shows the models, the exact times and the times of LayTracer.

.. figure:: gradient_interactions/waves.png
   :width: 100%
   :alt: Velocity profiles of the three models, and reduced times of the
         reflections, conversions and head waves against the offset.

   **Figure 1.** Left panels: the P velocity (solid) and the S velocity
   (dashed) against depth.  The dotted lines are the interfaces of the
   waves, and the star is the source.  Other panels: the reduced time
   :math:`T - X/v_r` of each wave against the offset *X*, with the reduction
   velocity :math:`v_r` on the vertical axis.  The lines are the exact times,
   solid for a wave that goes up as P and dashed for one that goes up as S.
   The open circles are the times of LayTracer with the default tolerance.
   Each circle is on its line.  (b) The reflections from 100 and 500 m end
   at the largest offset of their rays, where the rays reach the interface
   horizontally.  The reflections from 200 and 400 m reach every offset,
   because the largest velocity on their way is that of a constant layer.
   (c) The head wave along 100 m starts at its critical offset, 0.30 km.
   The waves along 300 and 500 m start at 2.06 and 2.48 km, where the rays
   that turn just above each interface end.  (e) The PP reflection from
   2000 m ends at 5.40 km, and the head wave starts at 2.15 km.  (g) The
   conversion ends at 283 km.

LayTracer
---------

Table 2 compares LayTracer with the exact reference at all offsets.

- **Call:** one call of ``trace_rays`` for each wave, with an ``itinerary``:
  a ``RayItinerary`` with one ``Interaction``.  Its kind is ``"reflect"``
  with the phase ``"P"`` or ``"SV"``, ``"transmit"`` with ``"SV"``, or
  ``"head"`` with ``"P"``.
- **Reflections and the conversion:** the two-point solve stops when the
  offset of the ray is within ``tol`` of the target offset.  The error of the
  time is therefore about ``tol`` times the ray parameter.
- **Head waves and waves along an interface:** their times are closed forms
  at :math:`p = 1/v_i`.  Their errors are at the level of rounding for each
  ``tol``.
- **Rays:** LayTracer gives a time at every offset that an exact ray
  reaches, and NaN at every other offset.
- **Run time:** the median of 50 calls with all offsets of a wave.  The
  :ref:`batch solver <batch-solver>` traces the reflections and the conversion
  in one calculation.  LayTracer traces the head waves and the waves along an
  interface one by one, so they take more time, although they have closed
  forms.

.. tabularcolumns:: \Y{0.22}\Y{0.09}\Y{0.09}\Y{0.10}\Y{0.10}\Y{0.13}\Y{0.13}\Y{0.14}

.. csv-table:: **Table 2.** LayTracer against the exact reference for the
   default offset tolerance and for a tight one.  The columns give the rays
   found, the rays without a result, the results without an exact ray, the
   largest errors, and the run time per receiver in one process.  Only the
   errors of the reflections and the conversion change with ``tol``.
   :file: gradient_interactions/laytracer.csv
   :header-rows: 1

cake and TauPy
--------------

Both codes trace rays in a spherical Earth.  They get the flat model as on
:ref:`comparison-turning-rays`:

- **cake:** each flat layer is a shell on a sphere of radius *R*, from 1e10
  to 1e14 m, and each offset *X* is the angle *X*/*R*.  cake names a wave by
  the depth of its interface.  It gives a reflection as ``Pv<depth>p`` or
  ``Pv<depth>s``, the conversion as ``p<depth>s``, and a wave along an
  interface as ``Pv_<depth>p``.  cake needs an interface at each such depth,
  so each top of the model is one of its model file, also at 300 m, where
  the velocity has no jump.
- **TauPy:** the model goes through the exact Earth-flattening transform
  :cite:p:`Chapman1973`, and the velocities of each constant layer get the
  tilt 1e-8.  The phase names of the reflections and the conversion are
  those of cake, with the depth of the interface after the transform.  TauP
  gives a head wave only along the interface that its model file names
  ``mantle``, as ``Pn``.  The script puts this name at 100 m in the five
  layers and at 2000 m in the sediment layer.  TauP has no phase for the
  waves along 300 and 500 m.
- **Sublayers and sampling for TauPy:** as on
  :ref:`comparison-turning-rays`, the script splits each gradient layer into
  sublayers, from the surface to 10 % below the deepest point of the waves.
  TauP builds each model with its default sampling.  With the thinnest
  sublayers, it also builds the model with the fine and the finer sampling.

The codes give arrivals by phase name, so the script sorts them:

- **Pairs:** at each offset, an arrival and the exact ray form a pair if
  their times differ by at most 50 ms and their ray parameters by at most a
  relative 2e-3.  Of several such arrivals, the script takes the one with the
  smallest sum of differences, each divided by its limit.  An exact ray
  without a pair is missing.
- **Other arrivals:** an arrival that is equal to an arrival before it, or
  to the pair, to 1e-9 in time and ray parameter is *repeated*.  All other
  arrivals are *other*.

Figure 2 shows how the settings change the errors of cake and TauPy.

.. figure:: gradient_interactions/settings.png
   :width: 100%
   :alt: Largest time errors of cake against the radius of its sphere, and of
         TauPy against the number of points in its model file.

   **Figure 2.** Largest time error of cake and TauPy at the exact rays of
   each group of waves, for the settings that find all exact rays.  (a) cake
   against the radius *R* of its sphere.  (b) TauPy against the number of
   points in its model file, with ``ray_param_tol`` = 1e-6 s/rad.  The lines
   join the settings of a group with the default sampling, from no sublayers
   on the left to the thinnest sublayers on the right.  The open and the
   filled markers are the fine and the finer sampling with the thinnest
   sublayers.  The dotted line is the largest error of LayTracer with its
   default tolerance, at the reflections of the five layers.  The reflections
   of the sediment layer have no line in (a), because cake misses one of
   their rays at every radius.  In (b), their line starts at the thickest
   sublayers, for the same reason.  TauP has no phase for the waves along 300
   and 500 m, so (b) does not show them.  In (a), the errors of cake decrease
   in proportion to 1/*R* for the head waves and the conversion.  For the
   reflections of the five layers and the waves along 300 and 500 m, they are
   smallest at *R* = 1e10 and 1e11 m and increase with *R* above it.  In (b),
   the errors of TauPy decrease with thinner sublayers and a finer sampling.

- **cake:** where the legs of a wave stay in layers with a gradient, the
  errors of cake decrease in proportion to 1/*R*, up to the largest radius.
  This is true for the head waves, the conversion and the reflections from
  100 m in the five layers.  Where the legs cross a layer of constant
  velocity, the error of cake on the sphere increases with *R*, as on
  :ref:`comparison-direct-waves`.  In the five layers, the reflections from
  200, 400 and 500 m and the waves along 300 and 500 m cross such a layer.
- **Grazing reflection:** cake misses the PP reflection of the sediment layer
  at 5.4 km at every radius, and gives no other arrival there.  This ray
  reaches the interface 0.004° from horizontal, 0.6 m before the largest
  offset of the reflection.  TauPy without sublayers also misses it.
- **TauPy:** without sublayers, its errors reach 1.7e-2 s in Model III
  (Table 4).  With the thinnest sublayers and the finer sampling, its largest
  errors are 3.9e-9 to 9.9e-7 s.

Table 3 gives the setting of each code with the smallest largest error, and
Figure 3 shows the errors of these settings at each offset.

.. tabularcolumns:: \Y{0.15}\Y{0.09}\Y{0.14}\Y{0.09}\Y{0.11}\Y{0.10}\Y{0.10}\Y{0.11}\Y{0.11}

.. csv-table:: **Table 3.** cake and TauPy at their best setting for each
   group of waves: the setting with the fewest missing rays and, of these,
   the smallest largest time error.  The columns give the rays found, the
   other arrivals, the largest errors, the run time per receiver in one
   process, and the time to build the TauP model.  One TauP model serves all
   waves of its model.  The best settings of cake are a small radius for the
   waves that cross a layer of constant velocity and the largest radius for
   the others.  The best settings of TauPy are the thinnest sublayers with
   the finer sampling.
   :file: gradient_interactions/codes.csv
   :header-rows: 1

.. figure:: gradient_interactions/errors.png
   :width: 100%
   :alt: Largest time errors of LayTracer, cake and TauPy against the offset,
         for each group of waves.

   **Figure 3.** Largest time error over the waves of each group at each
   offset, for LayTracer and for cake and TauPy at their settings of Table 3.
   Errors below 1e-16 s are drawn at this value.  (a), (d), (f) With the
   default tolerance, the errors of LayTracer at the reflections and the
   conversion reach 3.9e-8 s.  With ``tol`` = 1e-9 m, they stay at or below
   4.0e-13 s.  (b), (c), (e) The head waves and the waves along an interface
   of LayTracer are exact to rounding for both tolerances: the thick black
   line and the thin grey line are the same.  The errors of cake increase
   with the offset in each group.  In (c), the line of cake steps up at
   2.5 km, where the wave along 500 m starts, and there is no line of TauPy.

.. dropdown:: Table 4. cake and TauPy at all settings

   The same columns as Table 3, for each setting of cake and TauPy.

   .. tabularcolumns:: \Y{0.15}\Y{0.09}\Y{0.14}\Y{0.09}\Y{0.11}\Y{0.10}\Y{0.10}\Y{0.11}\Y{0.11}

   .. csv-table::
      :file: gradient_interactions/settings.csv
      :header-rows: 1

The other arrivals of the codes (Tables 3 and 4):

- **Repeated:** cake gives each head wave and each wave along an interface
  twice, with the same time and ray parameter, at each radius.
- **Other:** the codes give no other arrival for these phases.

Result
------

- LayTracer gives a time at all 1302 exact rays of the 15 waves, and NaN at
  every offset without an exact ray.  With the default tolerance, its largest
  error is 3.9e-8 s, at the reflections of the five layers.  With ``tol`` =
  1e-9 m, it is 4.0e-13 s.  The head waves and the waves along an interface
  are exact to rounding for both tolerances.
- cake finds all exact rays except the grazing PP reflection of the sediment
  layer at 5.4 km.  At the best radius of each group, its largest errors are
  1.6e-12 to 4.6e-8 s.  Where the legs cross a layer of constant velocity,
  its errors increase with the radius.
- TauPy finds all exact rays when the gradient layers are split into
  sublayers.  With the thinnest sublayers and the finer sampling, its largest
  errors are 3.9e-9 to 9.9e-7 s.  It gives a head wave only along the
  interface that its model file names ``mantle``, and no wave along an
  interface without a faster layer below it.
- With ``tol`` = 1e-9 m, the errors of LayTracer are at least 100 times
  smaller than those of cake and TauPy at their best settings.  A difference
  between LayTracer with this tolerance and cake or TauPy is therefore an
  error of cake or TauPy.
- With the default tolerance, the errors of LayTracer at the reflections can
  be larger than those of cake or TauPy at their best settings.  They come
  from the offset tolerance of 0.1 mm, and they are below 4e-8 s.

Run
---

.. tabularcolumns:: \Y{0.2}\Y{0.8}

.. csv-table:: **Table 5.** Information on the run that computed the results of
   this page.  A row "LayTracer rerun", if there is one, names a later run that
   computed only the LayTracer results again.
   :file: gradient_interactions/run.csv
   :header-rows: 1

``comparisons/README.md`` tells how to compute the results again.

.. only:: html

   References
   ----------

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
