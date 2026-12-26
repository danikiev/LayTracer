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
| `direct_waves.py` | Direct waves in layered models | 10 to 20 minutes |
| `head_waves.py` | Head waves and first arrivals | 1 to 2 minutes |
| `gradient_first_arrivals.py` | First arrivals in layers with velocity gradients | 3 to 5 minutes |
| `turning_rays.py` | Turning rays and later arrivals | 10 to 20 minutes |
| `gradient_interactions.py` | Reflections, conversions and head waves in layers with velocity gradients | 10 to 20 minutes |
| `check_pages.py` | All pages: the check of the stored results | less than a minute |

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
python comparisons/direct_waves.py
python comparisons/head_waves.py
python comparisons/gradient_first_arrivals.py
python comparisons/turning_rays.py
python comparisons/gradient_interactions.py
```

Each script limits BLAS, OpenMP and Numba to one thread, so that the run times
of the codes can be compared. The reference and the other codes run in
parallel processes, one on each processor. To use fewer processors, set the
environment variable `LOKY_MAX_CPU_COUNT`. Then build the documentation as
usual.

## Check of the stored results

The documentation build does not run the scripts, so a page can show results
that the current code no longer gives. `check_pages.py` finds such a page.

- **Sample:** each page script also writes `check.npz` into the results folder
  of its page. The file holds a sample of the LayTracer calls of the page,
  with their inputs and outputs, the exact reference values, and the error
  statistics that the page prints.
- **Check:** `check_pages.py` repeats these calls with the installed LayTracer.
  It needs only LayTracer and its dependencies, and it takes less than a minute:

  ```bash
  python comparisons/check_pages.py
  ```

- **CI:** the Docs workflow runs the check before the build. On `dev`, an
  outdated page gives a warning. On `main` and for a release tag, the check
  runs with `--strict` and the workflow fails, so that a release cannot
  publish an outdated page.

A page must be recomputed when one of these changes:

- the pattern of missing values (NaN), or an integer output such as a branch;
- a float output, by more than the tolerance stored with its call. Results
  that converge to rounding error have a relative tolerance of 1e-12. Results
  at the default tolerance of LayTracer are not compared one by one, because
  the last step of the iteration can differ between platforms: their error
  statistics are compared instead;
- an error statistic, in the digits that the page prints, unless the stored
  and the new value are both at the rounding level.

Run times are not checked: each page gives them for the machine and the date
of its run.

## Recompute an outdated page

After a change of LayTracer, a fast rerun recomputes only the LayTracer
results of a page, with its figures and tables. It reuses the exact reference
and the results of the other codes that the last full run stored (`check.npz`
and `stored.npz`), so it does not need the other codes:

```bash
python comparisons/direct_waves.py --laytracer-only
python comparisons/head_waves.py --laytracer-only
python comparisons/gradient_first_arrivals.py --laytracer-only
python comparisons/turning_rays.py --laytracer-only
python comparisons/gradient_interactions.py --laytracer-only
```

The table of the run information on the page keeps the information on the
full run and gets a row "LayTracer rerun" with the date and the commit of the
rerun. A full run is needed only when a case of the page or another code
changes. Run the check again, and commit the new results with the change of
LayTracer.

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
