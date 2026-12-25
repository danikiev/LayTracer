.. _comparison-gradient-first-arrivals:

First arrivals in layers with velocity gradients
================================================

This page compares the first-arrival times of LayTracer in models with linear
velocity gradients with exact times and with three grid eikonal solvers:
fteikpy, which uses the method of :cite:t:`NobleEtAl2014`, PyKonal
:cite:p:`WhiteEtAl2020` and scikit-fmm.  LayTracer uses its first-arrival
mode, ``trace_rays(..., first_arrival=True)``.  In a model with gradients, the
first arrival can be a ray without a turning point, a ray that turns in a
deeper layer, or a wave along an interface (see :ref:`turning-rays` and
:ref:`interface-waves`).  The script is
``comparisons/gradient_first_arrivals.py``.

Setup
-----

- **Models:** five models of the gallery examples (Table 1).  The page uses
  their P velocities.

  - *Model III* of :cite:t:`KimBaag2002`, from example 02: three layers in
    which the gradient decreases with depth.  The source is at 100 km depth.
  - *Five layers* of :cite:t:`FangChen2019`, from example 07: layers 1, 3 and
    5 have gradients, and layers 2 and 4 have a constant velocity.  A slower
    half-space lies below 500 m.
  - *Transition zone*, from example 07: the velocity has no jump, and its
    gradient is ten times larger between 1000 and 1100 m.
  - *Sediment layer*, from example 06: :math:`V_P = 1800 + 0.9\,z` m/s down
    to 2000 m, over a basement of 4500 m/s.
  - *Dipping sediment layer:* the sediment layer with a dip of 10 degrees.
    The interface is at 2000 m at offset 0 and gets deeper toward -x.
    LayTracer gets the dip from its ``dip`` argument, as in example 08.

- **Source:** at offset 0, at the depth of Table 1.
- **Points:** a regular grid of points in the vertical plane through the
  source (Table 1).  The points nearer to the source than six times the
  largest grid spacing of the solvers are not used.  Thus, the comparison
  does not depend on how each solver starts at the source.  No point is on an
  interface.
- **Exact reference:** no gradient in these models is negative, so a ray can
  turn only at its deepest point.  The first arrival is then the earliest of
  these paths, and the reference computes the time of each of them that
  reaches a point:

  - rays without a turning point, and rays that turn in each layer with a
    positive gradient: a two-point solution of the leg list, with the closed
    forms of the legs in mpmath at 40 significant digits;
  - waves along each interface, on each side of it: their closed form, also
    in mpmath.

  A reflected wave is never earlier than these paths.  In the dipping model,
  the reference uses a frame that turns with the layers.  In this frame, the
  model is horizontally layered: the interface is at :math:`2000\cos 10^\circ`
  m, and the gradient along the normal is :math:`0.9/\cos 10^\circ` 1/s (see
  :ref:`dipping-layers`).

.. csv-table:: **Table 1.** The models of the page.  Each model comes from the
   gallery example in the second column.  The velocity in each layer is the
   velocity at its top plus the gradient times the depth below the top.  The
   last columns give the number and the spacing of the points, and the grid
   spacings of the solvers.
   :file: gradient_first_arrivals/models.csv
   :header-rows: 1

Figure 1 shows the velocity profile of each model, and the branch that
arrives first at each point of its section.

.. figure:: gradient_first_arrivals/first_arrivals.png
   :width: 100%
   :alt: Velocity profiles and maps of the first-arrival branch and time of
         the five models.

   **Figure 1.** Left: P velocity against depth at offset 0.  Right: the
   first-arrival branch (colours) and the first-arrival time (black lines),
   from LayTracer on a grid of 261 by 101 points.  The star is the source and
   the dashed lines are the interfaces.  The rays that turn in a layer are
   first in a band that gets wider with offset.  In the five layers (b), each
   gradient layer has its own band of turning rays.  At larger offsets, the
   wave along the interface at the bottom of the layer follows.  The rays
   that turn in the transition zone (c) are first at one point only, at
   1.9 km offset and 1.08 km depth.  At all other points, the rays that turn
   above or below the zone are earlier.  The dip (e) brings the wave along
   the basement to the surface at 3.0 km offset, and at 3.6 km without the
   dip (d).

LayTracer
---------

Table 2 compares LayTracer with the exact reference at all points.

- **Rays without a turning point:** the two-point solve stops when the offset
  of the ray is within ``tol`` of the target offset.  The error of the time is
  therefore about ``tol`` times the ray parameter.
- **Turning rays:** their solve stops when the offset is within about 16
  rounding errors of the target offset, for each ``tol``.  Their errors are
  at the level of rounding.
- **Waves along interfaces:** their times are closed forms, so their errors
  are at the level of rounding.
- **Branches:** LayTracer finds the same first branch and the same turning
  layer as the reference at every point.

.. csv-table:: **Table 2.** Largest error of LayTracer against the exact
   reference for the default offset tolerance and for a tight one, and the
   run time for all points of a model in one process.  An empty cell means
   that the model has no point of that branch.  Only the errors of the rays
   without a turning point change with ``tol``.  The other errors are at the
   level of rounding for both tolerances.
   :file: gradient_first_arrivals/laytracer.csv
   :header-rows: 1

Grid eikonal solvers
--------------------

Each solver computes the first-arrival time at all nodes of a grid.  The grid
is the vertical plane through the source and the points.  The models do not
change normal to this plane, so its times are the same as in 3-D.  In the
dipping model, the plane contains the direction of the dip.

- **Grid:** square cells of size *h*, at the spacings of Table 1.  In
  offset, the grid reaches six times the largest *h* beyond the points on
  each side.  In depth, it reaches from the surface to below the deepest
  first-arrival path of LayTracer.  Every point is a node of the grid.
- **Velocity:** each cell (fteikpy) or node (PyKonal, scikit-fmm) takes the
  velocity of the model at its centre or its position.  A node on an
  interface takes the velocity of the layer below.  In the dipping model,
  the interface crosses the cells, so it is a staircase on the grid.
- **fteikpy:** ``Eikonal2D``, a fast sweeping method with velocities in
  cells.  The source is a point.  Two sweeps are used: a third sweep gives
  the same times in every model.
- **PyKonal:** ``EikonalSolver``, a fast marching method with velocities at
  nodes, on a grid with one node in the third direction.  The source is one
  node with time zero.
- **scikit-fmm:** ``travel_time``, a second-order fast marching method with
  velocities at nodes.  The march starts from the exact wavefront of the
  source with a radius of 5\ *h*.

Figure 2 shows where the errors of the solvers are.

.. figure:: gradient_first_arrivals/error_maps.png
   :width: 100%
   :alt: Maps of the solver errors at the points of the five models.

   **Figure 2.** Solver time minus exact time at the points, for the
   second-smallest grid spacing of each model: brown is late and blue is
   early.  Each row has its own colour scale, and the colour bar gives its
   grid spacing *h*.  The dotted black lines are the boundaries of the
   branches of Figure 1.  The points near the source are not used (white).
   In the four models without a dip, fteikpy (left) has the smallest
   root-mean-square error.  Its largest errors are on the boundaries between
   branches (d, g, j), for example between the turning rays and the wave
   along the basement in (j).  In the dipping sediment layer (m), fteikpy is
   early in all the region of the wave along the basement.  PyKonal (k) and
   scikit-fmm (l) are early in that region of the flat sediment layer,
   because their nodes on the interface have the velocity of the basement.
   Where the interface is a staircase (n, o), they are late.

Figure 3 and Table 3 show how the errors change with the grid spacing.

.. figure:: gradient_first_arrivals/convergence.png
   :width: 100%
   :alt: Largest and root-mean-square solver errors against the grid spacing.

   **Figure 3.** Largest error (solid lines, filled markers) and
   root-mean-square error (dashed lines, open markers) of the solvers at the
   points, against the grid spacing *h*.  The dotted line is the largest
   error of LayTracer with the default tolerance.  The errors of PyKonal and
   scikit-fmm decrease in proportion to *h* in all models.  The largest error
   of fteikpy decreases more slowly than *h* in (b) and (c), and only a little
   in (d) and (e).  It is on the boundaries between branches in (b) to (d),
   and in the region of the wave along the dipping basement in (e)
   (Figure 2).  The largest errors of the solvers stay at least 3000 times
   larger than the largest error of LayTracer.

.. dropdown:: Table 3. Errors and run times of the grid solvers

   Errors against the exact reference at the points, and the run time of one
   solve in one process.  The mean error is positive when the solver is late
   on average.  The solvers compute the times at all nodes of the grid;
   LayTracer computes them only at the points.

   .. csv-table::
      :file: gradient_first_arrivals/solvers.csv
      :header-rows: 1

Result
------

- LayTracer finds the same first branch and turning layer as the exact
  reference at all points of the five models.  Its largest errors are
  3.3e-8 s with the default tolerance and 3.3e-13 s with ``tol`` = 1e-9 m.
  Its turning rays and waves along interfaces are exact to rounding for both
  tolerances.
- The grid solvers converge to the exact times.  At the smallest grid
  spacings, their largest errors are 0.11 to 3.9 ms (Table 3).
- At the grid spacings of Figure 2, fteikpy has the smallest
  root-mean-square errors in the four models without a dip.  Its largest
  errors decrease slowly or not at all: they are
  on the boundaries between branches, and in the region of the wave along
  the dipping basement.
- A difference between LayTracer and a grid solver is therefore an error of
  the grid solver.

Run
---

.. csv-table:: **Table 4.** Information on the run that computed the results of
   this page.  A row "LayTracer rerun", if there is one, names a later run that
   computed only the LayTracer results again.
   :file: gradient_first_arrivals/run.csv
   :header-rows: 1

``comparisons/README.md`` tells how to compute the results again.

.. only:: html

   References
   ----------

   .. bibliography::
      :style: unsrt
      :filter: docname in docnames
