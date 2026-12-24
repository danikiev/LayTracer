.. _comparison-head-waves:

Head waves and first arrivals
=============================

This page compares the first-arrival times of LayTracer with exact times and
with three grid eikonal solvers: fteikpy, PyKonal and scikit-fmm.  LayTracer
uses its first-arrival mode, ``trace_rays(..., first_arrival=True)``, which
returns the earliest of the direct wave and all head waves (see
:ref:`head-waves-first-arrivals`).  The script is
``comparisons/head_waves.py``.

Setup
-----

- **Model:** the four layers of the gallery examples 01 and 05.  Their P
  velocities are 3000, 4500, 5500 and 6500 m/s, and the interfaces are at
  1000, 2000 and 3500 m.
- **Source:** at the surface, at offset 0.
- **Points:** 3780 points on a 150 m grid, at offsets from 0.15 to 21 km and
  depths from 0 to 3.9 km.  No point is on an interface.
- **Exact reference:** the head-wave times from their closed form, and the
  direct-wave times from a two-point solution of the leg list, both in mpmath
  at 40 significant digits.  A ray cannot turn inside a layer of constant
  velocity, so the earliest of these times is the exact first-arrival time.

Figure 1 shows which branch arrives first at each point of the section.

.. figure:: head_waves/first_arrivals.png
   :width: 100%
   :alt: Map of the first-arrival branch and time in the section.

   **Figure 1.** The first-arrival branch (colours) and the first-arrival time
   (black lines, every 0.5 s), from LayTracer on a 50 m grid.  The star is the
   source and the dashed lines are the interfaces.  Each head wave is first
   from an offset that decreases as the point gets closer to its interface.
   Below the deepest interface, the direct wave is first at every offset.

LayTracer
---------

Table 1 compares LayTracer with the exact reference at the 3780 points.

- **Head waves:** their times are closed forms, so their error is at the level
  of rounding.
- **Direct waves:** the two-point solve stops when the offset of the ray is
  within ``tol`` of the target offset.  The error of the time is therefore
  about ``tol`` times the ray parameter.
- **Branches:** LayTracer finds the same first branch as the reference at every
  point.

.. csv-table:: **Table 1.** Largest error of LayTracer against the exact
   reference at the 3780 points, and its run time in one process, for the
   default offset tolerance and for a tight one.
   :file: head_waves/laytracer.csv
   :header-rows: 1

Grid eikonal solvers
--------------------

Each solver computes the first-arrival time at all nodes of a grid.  The model
has no lateral change, so the grid is the vertical plane through the source
and the points: its times are the same as in 3-D.

- **Grid:** square cells of size *h*, from -300 to 21300 m in offset and from
  0 to 4050 m in depth.  Every point is a node of the grid.
- **Velocity:** each cell (fteikpy) or node (PyKonal, scikit-fmm) takes the
  velocity of the layer that contains its centre or its position.  A node on
  an interface takes the velocity of the layer below.
- **fteikpy:** ``Eikonal2D``, a fast sweeping method with velocities in cells.
  The source is a point.  Two sweeps are used: a third sweep gives the same
  times.
- **PyKonal:** ``EikonalSolver``, a fast marching method with velocities at
  nodes, on a grid with one node in the third direction.  The source is one
  node with time zero.
- **scikit-fmm:** ``travel_time``, a second-order fast marching method with
  velocities at nodes.  The march starts from a circle of radius 5\ *h* around
  the source, where the time is the radius divided by 3000 m/s.

The solvers run in two series of grids:

- **Interfaces on grid lines:** *h* = 50, 25, 12.5, 6.25 and 3.125 m.
- **Interfaces inside cells:** *h* = 30, 15, 7.5 and 3.75 m.  Each interface is
  then 1/3 or 2/3 of a cell from the nearest grid line.

Figure 2 shows where the errors of the solvers are, for a similar grid spacing
in each series.

.. figure:: head_waves/error_maps.png
   :width: 100%
   :alt: Maps of the solver errors at the points of the section.

   **Figure 2.** Solver time minus exact time at the 3780 points: red is late
   and blue is early.  Left: interfaces on grid lines, *h* = 12.5 m.  Right:
   interfaces inside cells, *h* = 15 m.  The dotted black lines are the
   boundaries of the branches of Figure 1, and errors beyond 2 ms have the
   darkest colour.  With interfaces on grid lines, fteikpy (a) is almost
   exact, except on the boundaries between two branches.  With interfaces
   inside cells (b, d, f), each solver sees an interface at a wrong depth: its
   error is about the same along each head-wave branch.  PyKonal (c) and
   scikit-fmm (e) are early even with interfaces on grid lines, because their
   nodes on an interface have the velocity of the faster layer below.

Figure 3 and Table 2 show how the errors change with the grid spacing.

.. figure:: head_waves/convergence.png
   :width: 100%
   :alt: Largest and root-mean-square solver errors against the grid spacing.

   **Figure 3.** Largest error (left) and root-mean-square error (right) of the
   solvers at the 3780 points, against the grid spacing *h*.  Filled markers:
   interfaces on grid lines.  Open markers: interfaces inside cells.  The
   dotted line is the largest error of LayTracer with the default tolerance.
   Most errors decrease in proportion to *h*.  The largest error of fteikpy
   with interfaces on grid lines does not decrease: it is on the boundaries
   between two branches (Figure 2a).  The largest errors of the solvers stay
   four to six orders of magnitude above the largest error of LayTracer.

.. dropdown:: Table 2. Errors and run times of the grid solvers

   Errors against the exact reference at the 3780 points, and the run time of
   one solve in one process.  The solvers compute the times at all nodes of
   the grid; LayTracer computes them only at the requested points.

   .. csv-table::
      :file: head_waves/solvers.csv
      :header-rows: 1

Result
------

- The errors of a grid solver come from the grid: the position of each
  interface on the grid, the point source, and the boundaries between
  branches.  Their largest values go from 15 ms at *h* = 50 m to 0.5 to
  0.9 ms at *h* = 3.125 and 3.75 m (Table 2).
- LayTracer has none of these errors.  Its head-wave times are exact to
  rounding, and its direct-wave times are exact to the offset tolerance.
- A difference between LayTracer and a grid solver is therefore an error of
  the grid solver.

Run
---

.. csv-table:: **Table 3.** Information on the run that computed the results of
   this page. A row "LayTracer rerun", if there is one, names a later run that
   computed only the LayTracer results again.
   :file: head_waves/run.csv
   :header-rows: 1

``comparisons/README.md`` tells how to compute the results again.
