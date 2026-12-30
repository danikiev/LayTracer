.. _comparison-direct-waves:

Direct waves in layered models
==============================

This page compares the direct-wave times of LayTracer with exact times and
with two ray tracers for layered models: cake of Pyrocko
:cite:p:`HeimannEtAl2017` and TauPy of ObsPy :cite:p:`KrischerEtAl2015`.
TauPy is the Python version of the TauP Toolkit :cite:p:`CrotwellEtAl1999`.
Both codes trace rays in a spherical Earth, so each of them gets the flat
model in a form for its sphere.  The script is ``comparisons/direct_waves.py``.

Setup
-----

- **Models:** four models with different features (Figure 1).

  - *Four layers:* the model of the gallery examples 01 and 05.  The velocity
    increases with depth.
  - *Low-velocity layer:* a layer of 3600 m/s from 1500 to 2300 m depth,
    below a layer of 4800 m/s.
  - *Thin fast layer:* a layer of 7000 m/s that is 25 m thick, at 1200 m
    depth.
  - *Thin layers:* 24 layers from 20 to 200 m thick above a half-space, with
    P velocities from 2000 to 6000 m/s.  A random generator with a fixed seed
    gives the thicknesses and the velocities.

  The S velocities are 0.50 to 0.58 times the P velocities.
- **Rays:** each model has eight endpoint depths, and some of them are on
  interfaces.  Each pair of depths and each of 15 offsets from 0 to 50 km give
  one ray, for the P wave and for the S wave.  This gives 960 rays for each
  model and wave, and 7680 rays in total.
- **LayTracer:** one call of ``trace_rays`` for each model and wave traces all
  its rays: from the deeper endpoint up, from the shallower endpoint down, and
  between endpoints at the same depth.
- **cake and TauPy:** they trace the 3360 rays from the deeper endpoint.  Each
  code computes the upgoing phase ``p`` or ``s`` from a source at the deeper
  endpoint to a receiver at the shallower endpoint.
- **Exact reference:** a two-point solution of the leg list in mpmath at 40
  significant digits, for the rays from the deeper endpoint.  A ray in the
  other direction has the same time and ray parameter.  A ray between two
  points at the same depth is horizontal.  A point on an interface is in the
  layer below it, as in LayTracer.

.. figure:: direct_waves/models.png
   :width: 100%
   :alt: P and S velocity profiles of the four models, with the endpoint depths.

   **Figure 1.** P velocity (blue) and S velocity (orange) of the four models
   against depth.  The black triangles show the eight endpoint depths of each
   model, and the grey lines show the interfaces.  Some endpoints are on
   interfaces, for example at 600 and 2300 m in (b), and at 1200 and 1225 m,
   the top and the bottom of the thin fast layer, in (c).  In (d), the
   velocity changes at 24 interfaces in the upper 2.3 km.

cake and TauPy on a flat model
------------------------------

- **cake:** the script gives each flat layer to cake as a shell of the same
  velocity on a sphere of radius *R*, and each offset *X* as the angle
  *X*/*R*.  The exact time on this sphere is not the exact flat time.  This
  curvature error decreases in proportion to 1/*R*, but the error of cake on
  the sphere increases with *R*.  cake cannot load a layer that is exactly
  1e-9 *R* thick, because it then divides by zero.  At *R* = 3e10 m this is
  30 m, so the thin fast layer is 25 m thick.
- **TauPy:** the script gives the model to TauPy through the exact
  Earth-flattening transform :cite:p:`Chapman1973`.  On this sphere, the exact
  times are the exact flat times.  The spherical slowness of each layer is
  then constant, and TauP cannot build such a layer.  The velocity at the top
  of each layer is therefore multiplied by 1 - *ε*, and at its bottom by
  1 + *ε*.
- **Depths for TauPy:** the model file of TauP has the depths in km with 12
  decimals, and TauPy gets the endpoint depths with the same rounding.
  Without it, an endpoint on an interface can be a fraction of a nanometre
  below the interface.  TauPy then puts it into the layer below, and it has
  no ray that is too flat for that layer.

Figure 2 shows how the radius *R* changes the errors of cake, and how the tilt
*ε* changes the errors of TauPy.

.. figure:: direct_waves/settings.png
   :width: 100%
   :alt: Errors of cake against the radius of the sphere, and errors of TauPy against the tilt.

   **Figure 2.** (a) Largest time differences of cake against the radius *R*.
   Black: cake minus the exact flat time, at the 3360 rays from the deeper
   endpoint.  Blue: the exact time on the sphere minus the exact flat time.
   Orange: cake minus the exact time on the sphere.  The blue and orange lines
   use every 6th ray.  The curvature error (blue) decreases as 1/*R*, and the
   error of cake on the sphere (orange) increases with *R*.  The largest error
   of cake (black) is smallest at *R* = 3e10 m (grey line), which the other
   results use.  (b) Largest error (filled circles) and median error (open
   circles) of TauPy against the tilt *ε*, at every 6th ray, with the default
   model sampling and ``ray_param_tol`` = 1e-6 s/rad.  At small tilts the
   formulas of TauP lose precision, and at large tilts the tilt changes the
   model.  Both errors are smallest at *ε* = 1e-8 (grey line), which the
   other results use.  The dotted lines show the largest error of LayTracer
   with its default tolerance.

TauPy has two more accuracy settings:

- **Model sampling:** TauP samples the model in depth, distance and ray
  parameter when it builds it.  The finer sampling of this page halves the
  default steps and reduces the interpolation error from 0.05 to 0.01 s.  A
  sampling 10 to 50 times finer takes more than 20 minutes to build for the
  model with thin layers.
- **Ray-parameter tolerance:** for each arrival, TauPy refines the ray
  parameter until its change is less than ``ray_param_tol``.  The default of
  ``get_travel_times`` is 0.1 s/rad.

Errors
------

Table 1 compares the codes with the exact reference at the 3360 rays from the
deeper endpoint.

- **LayTracer:** with the default tolerance ``tol`` = 1e-4 m, the two-point
  solve stops when the offset of the ray is within ``tol`` of the target
  offset.  The time error is then at most about ``tol`` times the ray
  parameter, and it is 2.5e-8 s or less.  With ``tol`` = 1e-9 m, the errors
  are 3.5e-13 s or less.
- **cake:** its errors are 1.6e-6 to 3.0e-6 s, about 100 times those of
  LayTracer with its default tolerance.  They come from the sphere on which
  cake works (Figure 2a).
- **TauPy:** with its default ``ray_param_tol`` of 0.1 s/rad, its errors reach
  6.8e-4 s.  With 1e-6 s/rad, they are 1.4e-7 to 2.5e-7 s, about ten times
  those of LayTracer with its default tolerance.  The finer sampling does not
  reduce them.  With each setting, TauPy has no arrival for 254 rays
  (Table 2).

.. csv-table:: **Table 1.** Largest time error (s) of each code for each model
   at the rays from the deeper endpoint, the largest relative error of the ray
   parameter *p*, and the number of rays without a result.  LayTracer has the
   smallest errors with both tolerances.  With ``ray_param_tol`` = 1e-6 s/rad,
   the errors of TauPy are about ten times those of LayTracer with its default
   tolerance.
   :file: direct_waves/comparison.csv
   :header-rows: 1

Figure 3 shows how the errors change with the offset.

.. figure:: direct_waves/errors.png
   :width: 100%
   :alt: Largest time errors and relative errors of the ray parameter against the offset.

   **Figure 3.** Largest time error (a to d) and largest relative error of the
   ray parameter (e to h) at each offset, over the rays from the deeper
   endpoint of both waves.  The offset axis is linear from 0 to 1 m and
   logarithmic above.  At offset 0 the ray is vertical and *p* is 0, so (e)
   to (h) have no value there.  The errors of cake (blue) increase with the
   offset, because the curvature error increases with the length of the ray.
   The errors of TauPy with its default tolerance (dotted) increase above
   1 km offset, and its relative error of *p* is up to 2.5e-3 at small
   offsets.  With ``ray_param_tol`` = 1e-6 s/rad (solid and dashed), the
   errors of TauPy are about 1e-7 s at every offset.  The errors of LayTracer
   with its default tolerance (black) stay at 2.5e-8 s or less.

Figure 4 shows the errors for each pair of endpoint depths.

.. figure:: direct_waves/pairs.png
   :width: 100%
   :alt: Largest time error of each code for each pair of endpoint depths.

   **Figure 4.** Largest time error over the 15 offsets and both waves for
   each pair of endpoint depths.  Rows: LayTracer with its default tolerance,
   cake with *R* = 3e10 m, and TauPy with ``ray_param_tol`` = 1e-6 s/rad.
   Each cell is one pair: the deeper point is on the vertical axis, and the
   shallower point on the horizontal axis.  Errors below 1e-10 s have the
   darkest colour.  A white cross marks a pair with offsets at which TauPy
   has no arrival (Table 2).  The errors of cake increase with the depth
   difference of the endpoints.  They are largest for the rays to and from
   the middle of the thin fast layer (1212.5 m): at large offsets, these rays
   are almost horizontal in this layer.

Rays without a TauPy arrival
----------------------------

With each of its settings, TauPy has no arrival for 254 of the 3360 rays
(Table 2).  All these rays go up to a receiver below a layer that is faster
than every layer between the two endpoints: below the layer of 4800 m/s in
the model with the low-velocity layer, below the thin fast layer, and below a
fast layer in the model with thin layers.

- **Rule:** TauPy has no upgoing ray to a receiver at depth whose ray
  parameter is larger than 1/*v* of the fastest layer between the receiver and
  the surface.  This is also so when the ray does not cross that layer.
- **Check:** the script applies this rule to all 3360 rays.  For each setting
  of TauPy, the rule gives the correct result at every ray.
- **Cause:** TauPy limits the ray parameter of a phase to a receiver at depth
  to the rays that can reach the receiver depth from the surface
  (``obspy.taup.seismic_phase``).
- **Other codes:** cake and LayTracer trace these rays (Table 1).

.. csv-table:: **Table 2.** Pairs of endpoint depths with rays without a TauPy
   arrival, with ``ray_param_tol`` = 1e-6 s/rad, and the fastest layer between
   the shallower point and the surface.  At the given offsets, the ray
   parameter of the ray is larger than 1/*v* of this layer, although the ray
   does not cross it.  P and S have the same offsets without an arrival.
   :file: direct_waves/missing.csv
   :header-rows: 1

LayTracer in both directions
----------------------------

LayTracer also traces each ray from the shallower endpoint down, and the rays
between endpoints at the same depth.  Table 3 compares these rays with the
exact reference, and the two directions of each ray with each other.

.. csv-table:: **Table 3.** Largest error of LayTracer against the exact
   reference for each direction of the rays, over all models and both waves,
   and the largest difference between the times of the two directions of a
   ray.  The rays in both directions have the same errors, and the two
   directions of a ray give exactly the same time.  The rays between points
   at the same depth are exact.
   :file: direct_waves/laytracer.csv
   :header-rows: 1

Run time
--------

Table 4 gives the run time per ray in one process.

- **LayTracer:** one call of ``trace_rays`` traces the 960 rays of a model and
  wave.  The run time is the median of 50 calls.  The
  :ref:`batch solver <batch-solver>` traces 896 of the rays in one
  calculation.  The other 64 rays are vertical or have both endpoints at one
  point.  LayTracer traces them one by one, which takes most of the time.
- **cake:** one call traces all the offsets of one pair of depths.
- **TauPy:** one call computes one ray, with the model already loaded.  The
  run time is the mean over 150 rays of each model and wave.  For a receiver
  below the surface, TauPy also splits its model at the receiver depth in
  each call.

.. csv-table:: **Table 4.** Run time per ray (ms) in one process, and the time
   to build the TauP models of the four models.  LayTracer needs about the
   same time with both tolerances.  cake is about 300 to 900 times slower
   than LayTracer with its default tolerance, and TauPy with its default
   model sampling about 1900 to 10000 times.  All codes need more time per
   ray in the model with thin layers.
   :file: direct_waves/cost.csv
   :header-rows: 1

Result
------

- LayTracer has the smallest errors of the three codes: 2.5e-8 s or less with
  the default tolerance, and 3.5e-13 s or less with ``tol`` = 1e-9 m.  It
  gives the same time in both directions of a ray.
- cake traces every ray, with errors up to 3.0e-6 s.  These errors come from
  the sphere on which cake works: the curvature, and the error of cake on a
  sphere of large radius.
- TauPy needs a small change of the flat model and ``ray_param_tol`` =
  1e-6 s/rad for errors of 2.5e-7 s or less.  With its default tolerance, its
  errors reach 6.8e-4 s.  Below a fast layer, it has no ray that is flatter
  than a ray in that layer can be: this is 8 % of the rays of this page.
- Per ray, LayTracer is about 300 to 900 times faster than cake and
  1900 to 10000 times faster than TauPy with its default model sampling, if
  one call has many rays.  A call of LayTracer has a fixed cost of about
  0.3 ms.

Run
---

.. csv-table:: **Table 5.** Information on the run that computed the results of
   this page.  A row "LayTracer rerun", if there is one, names a later run that
   computed only the LayTracer results again.
   :file: direct_waves/run.csv
   :header-rows: 1

``comparisons/README.md`` tells how to compute the results again.

.. only:: html

   References
   ----------

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
