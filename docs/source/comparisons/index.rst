.. _comparisons:

Comparisons
===========

These pages compare LayTracer with exact solutions and with other codes.
Scripts in the folder ``comparisons/`` of the repository compute their
figures and tables. The scripts are run by hand, in the environment of
``comparisons/environment.yml``. The documentation includes only the stored
results: its build does not run the scripts and does not need their packages.

All pages use the same rules:

- **Exact reference:** every code, LayTracer included, is compared with an
  exact solution. This is a closed form where one exists, and otherwise a
  two-point solution of the leg list of the ray in mpmath at 40 significant
  digits.
- **Approximate codes:** a code that approximates the solution, such as a grid
  eikonal solver, runs at several accuracy settings. The page shows its own
  error at each setting.
- **Interpretation:** a difference between LayTracer and an approximate code is
  judged against the error of that code. It is not an error of LayTracer.

Each page states the software versions, the date of the run, and the seed of
the random numbers, if any. ``comparisons/README.md`` tells how to run the
scripts again.

.. toctree::
   :maxdepth: 1

   head_waves
