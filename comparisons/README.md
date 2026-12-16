# Comparisons

The scripts in this folder compute the figures and tables of the comparison
pages of the documentation (`docs/source/comparisons/`). They compare
LayTracer with exact solutions and with other codes.

- The scripts are run by hand. They are not part of the package, and pytest
  does not collect them.
- Each script writes its results into `docs/source/comparisons/<page>/`. The
  results are committed together with the page.
- The documentation build includes only the stored results. It does not run
  the scripts and does not need their packages.

| Script | Page | Run time |
|---|---|---|
| `head_waves.py` | Head waves and first arrivals | 1 to 2 minutes |

## Environment

The scripts need packages that LayTracer does not depend on. Create their
environment from the repository root, then install LayTracer from the
checkout:

```bash
conda env create -f comparisons/environment.yml
conda activate laytracer-comparisons
pip install --no-deps -e .
```

PyKonal has no binary wheel for every platform. Where it has none, pip builds
it, which needs a C compiler.

## Run

From the repository root:

```bash
python comparisons/head_waves.py
```

The script limits BLAS, OpenMP and Numba to one thread, so that the run times
of the codes can be compared. Then build the documentation as usual.

## Rules of every page

- **Exact reference:** every code, LayTracer included, is compared with an
  exact solution. This is a closed form where one exists, and otherwise a
  two-point solution of the leg list of the ray in mpmath at 40 significant
  digits (`common.py`).
- **Approximate codes:** a code that approximates the solution, such as a grid
  eikonal solver, runs at several accuracy settings. The page shows its own
  error at each setting.
- **Interpretation:** a difference between LayTracer and an approximate code is
  judged against the error of that code. It is not an error of LayTracer.
- **Run information:** each page states the software versions, the date of the
  run and the seed of the random numbers, if any (`run.csv` and `run.json`).
