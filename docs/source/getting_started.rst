.. _getting_started:

===============
Getting Started
===============

This chapter provides everything you need to begin using LayTracer. 
It includes :ref:`installation instructions<installation>` including :ref:`dependency management<dependencies>` and general description of the :ref:`package design<package_design>`.

----

.. _requirements:

Requirements
============

LayTracer can be installed either with `Conda <https://conda.io>`_ or with standard Python ``pip``.
For a reproducible full environment, we recommend using the `miniforge <https://github.com/conda-forge/miniforge>`_ Conda implementation.

----

.. _installation:

Installation
============

.. _dependencies:

Dependencies
------------

LayTracer leverages numerous Python packages. 
Below are the key dependencies:

* `Python <https://www.python.org>`_ (3.10 or newer)
* `NumPy <https://www.numpy.org>`_ (2 or newer)
* `SciPy <https://www.scipy.org>`_
* `Pandas <https://pandas.pydata.org/>`_
* `psutil <https://pypi.org/project/psutil/>`_
* `joblib <https://joblib.readthedocs.io/>`_ (1.6 or newer)
* `Matplotlib <https://matplotlib.org/>`_
* `Plotly <https://plotly.com/python/>`_
* `cmcrameri <https://pypi.org/project/cmcrameri/>`_

All dependencies are declared in ``pyproject.toml``. The optional ``dev`` extra adds pytest and setuptools_scm, and the optional ``docs`` extra adds the packages used to build the documentation:

* `Sphinx <https://www.sphinx-doc.org>`_
* `pydata-sphinx-theme <https://pydata-sphinx-theme.readthedocs.io/>`_
* `sphinx-gallery <https://sphinx-gallery.github.io/stable/>`_
* `sphinxcontrib-bibtex <https://sphinxcontrib-bibtex.readthedocs.io/>`_
* `sphinx-design <https://sphinx-design.readthedocs.io/>`_
* `numpydoc <https://numpydoc.readthedocs.io/>`_

The authors are incredibly grateful to the developers of these packages.

.. _install_using_conda:

Install using conda
-------------------

The best way to install is by creating a new conda environment. Its base, Python and ``pip``, is defined in ``environment.yml``:

.. code-block:: bash

    conda env create -f environment.yml

**Note:** to speed up creation of the environment, use `mamba` instead of `conda`, which is a faster alternative.

Then activate the newly created environment:

.. code-block:: bash

    conda activate laytracer

Finally, install the package in editable mode with the optional development dependencies defined in ``pyproject.toml``:

.. code-block:: bash

    python -m pip install -e ".[dev]"

For a minimal runtime-only installation, use ``python -m pip install -e .`` instead.

.. _install_from_pypi:

Install from PyPI (stable releases only)
----------------------------------------

If you want the latest published stable release, install directly from PyPI:

.. code-block:: bash

    python -m pip install --upgrade pip
    pip install laytracer

Use this mode for stable releases. For development work or unreleased changes, install from the repository with ``pip install -e .``.

.. _install_using_pip:

Install using pip only
----------------------

If you prefer not to use Conda, you can install LayTracer into a standard virtual environment.

On Linux / macOS:

.. code-block:: bash

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -e .

On Windows (PowerShell):

.. code-block:: powershell

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -e .

The pip-only approach is appropriate for package usage. In either workflow, add the optional extras for development (``".[dev]"``), documentation (``".[docs]"``) or both (``".[dev,docs]"``).

.. _install_using_script:

Install using script
--------------------

For quick installation, you can use the specially designed installation scripts which implement all of the above mentioned steps.

On Windows, in miniforge prompt run:

.. code-block:: batch

    install.bat

On Linux / macOS, from the repository root run:

.. code-block:: bash

    chmod +x install.sh
    ./install.sh

.. _blas_threads:

Limit NumPy's BLAS threads
--------------------------

When NumPy is imported, its OpenBLAS library may reserve a working buffer for every thread it can use. On Windows this memory is committed at once. With conda-forge's OpenBLAS it is about 135 MB per thread, so on a machine with 22 logical CPUs a Python process commits about 3 GB before doing any work. LayTracer's parallel workers already use one BLAS thread each, because ray tracing makes no BLAS calls (see :func:`laytracer.trace_rays`). For your own Python process, limit the threads, for example to four:

.. code-block:: bash

    conda env config vars set OPENBLAS_NUM_THREADS=4 -n laytracer
    conda deactivate
    conda activate laytracer

The setting applies whenever the environment is activated. Remove it with ``conda env config vars unset OPENBLAS_NUM_THREADS -n laytracer``. Without Conda, set the environment variable ``OPENBLAS_NUM_THREADS`` before Python starts.

.. _build_docs_using_script:

Build documentation using script
--------------------------------

Building the documentation needs the optional documentation dependencies defined in ``pyproject.toml``:

.. code-block:: bash

    python -m pip install -e ".[docs]"

To build and serve the documentation quickly, use the platform-specific scripts.

On Windows:

.. code-block:: batch

    build-docs.bat

Build HTML + PDF on Windows:

.. code-block:: batch

    build-docs.bat -pdf

On Linux / macOS:

.. code-block:: bash

    chmod +x build-docs.sh
    ./build-docs.sh

Build HTML + PDF on Linux / macOS:

.. code-block:: bash

    chmod +x build-docs.sh
    ./build-docs.sh -pdf

.. _build_docs_using_make:

Build documentation using make
------------------------------

If you prefer explicit Sphinx/Make commands, you can build the docs directly from the ``docs`` folder.

On Linux / macOS:

.. code-block:: bash

    cd docs
    make html

Build HTML + PDF on Linux / macOS:

.. code-block:: bash

    cd docs
    make html
    make latexpdf

On Windows:

.. code-block:: batch

    cd docs
    make.bat html

Build HTML + PDF on Windows:

.. code-block:: batch

    cd docs
    make.bat html
    make.bat latexpdf

.. _uninstall:

Uninstall
---------

If you need to add/change packages, deactivate the environment first:

.. code-block:: bash

    conda deactivate

Then remove the appropriate environment:

.. code-block:: bash

    conda remove -n laytracer --all

----

.. _package_design:

Package Design
==============

LayTracer is structured as a :fab:`python;pst-color-primary` Python package with a layered, modular architecture designed for numerical reliability, API clarity, and maintainability.

High-level architecture
-----------------------

The implementation is separated into focused modules with clear responsibilities:

* ``laytracer.model``

    * Defines model-level data containers (for example, ``LayerStack``) and the common dip of all layers (``LayerDip``).
    * Converts tabular velocity/depth input into solver-ready layer stacks.

* ``laytracer.solver``

    * Implements the core two-point ray tracing algorithm (dimensionless-parameter Newton solver).
    * Computes per-ray kinematics such as travel time and ray geometry.

* ``laytracer.batch``

    * Runs the same solver for many source-receiver pairs in one NumPy calculation, with one column per pair.
    * Marks the pairs that it has traced, so that the code for one ray traces the others.

* ``laytracer.turning``

    * Finds the direct rays that turn in a layer with a velocity gradient, and the waves along interfaces in models with gradients.
    * Describes the rays that turn in one layer as a branch, whose folds and ends are the edges of the direct wave.

* ``laytracer.amplitude``

    * Implements amplitude-related physics (transmission/reflection coefficients, Brewster-angle analysis).
    * Provides reusable low-level functions independent of plotting/UI concerns.

* ``laytracer.api``

    * Exposes high-level user workflows (for example, multi source-receiver tracing via ``trace_rays``).
    * Handles batching, parallel execution, and result aggregation into user-facing containers.

* ``laytracer.sensitivity``

    * Computes sparse fixed-topology derivatives of travel time and physical ray parameter.
    * Keeps model-layer indices explicit so the derivatives can be assembled into custom Jacobians.

* ``laytracer.approximation``

    * Selects deterministic point-cloud anchors and traces their Cartesian product once.
    * Predicts nearby traveltimes from analytic endpoint derivatives while enforcing compatible ray topology.

* ``laytracer.plot``

    * Provides visualization utilities (2-D profiles and 3-D interactive rendering).
    * Keeps visualization optional and decoupled from numerical core logic.

Public API surface
------------------

The package root (``laytracer.__init__``) re-exports the primary classes/functions so typical user workflows stay concise while internal module boundaries remain explicit.

Approximate nearby traveltimes
------------------------------

For a dense source-receiver table, exact rays can be retained at sparse
anchors and nearby traveltimes predicted from their analytic endpoint
derivatives.  This is useful when many endpoints are close together and the
velocity model and selected ray branch remain fixed.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import laytracer

    model = pd.DataFrame({
        "Depth": [0.0, 700.0, 1400.0],
        "Vp": [2600.0, 3400.0, 4300.0],
        "Vs": [1450.0, 1950.0, 2500.0],
    })
    sources = np.column_stack([
        np.arange(0.0, 2000.0, 50.0),
        np.zeros(40),
        np.full(40, 100.0),
    ])
    receivers = np.array([
        [2500.0, 0.0, 100.0],
        [2750.0, 0.0, 100.0],
    ])

    approximator = laytracer.TravelTimeApproximator.fit(
        sources,
        receivers,
        model,
        source_phase="P",
        source_max_distance=150.0,
        receiver_max_distance=None,
    )
    prediction = approximator.predict()

    travel_times = prediction.travel_time_matrix
    valid = prediction.valid_matrix
    print(approximator.exact_ray_count, travel_times.shape)

Coordinates and anchor distances are in metres, and traveltimes are in
seconds.  ``receiver_max_distance=None`` keeps every supplied receiver as an
exact anchor.  Invalid local predictions are ``NaN``; inspect
``prediction.reason_matrix`` rather than assuming that every requested branch
can be extrapolated.  See :ref:`sphx_glr_examples_12_visualizing_sensitivities.py`
for visual error experiments and :ref:`methodology` for the validity rules.

Design principles
-----------------

LayTracer follows several engineering principles:

* **Separation of concerns**: numerical solvers, physical coefficients, API orchestration, and plotting are isolated.
* **Composability**: low-level building blocks can be used independently in custom workflows.
* **Performance-aware implementation**: NumPy calculations over layers and source-receiver pairs, and optional parallel execution for survey-scale runs.
* **Reproducibility**: environment-driven dependency management and deterministic, test-backed numerical and anchor-selection behavior.
* **Extensibility**: new physical attributes or workflow wrappers can be added without rewriting the solver core.

Typical execution flow
----------------------

1. Build a layered model from input data (``build_layer_stack`` or high-level API input).
2. Solve one or many source-receiver ray paths (``solve`` / ``trace_rays``).
3. Optionally request sensitivities or attenuation/spreading/transmission attributes.
4. For dense nearby endpoints, fit a ``TravelTimeApproximator`` and predict a local traveltime table from exact anchor rays.
5. Visualize outputs using ``laytracer.plot`` helpers.

