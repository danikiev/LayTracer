# Changelog

All notable changes to Laytracer will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- layers with a linear velocity gradient, set by the optional ``dVp_dz`` and ``dVs_dz`` columns: their legs are closed-form arcs, which can turn between two endpoints in one layer, with derivatives with respect to the gradients, the opt-in output ``endpoint_directions``, ``SolveDiagnostics.failure_reason`` for itineraries without a ray, plots, and the gallery example 06 (#28)
- turning rays of the direct wave in models with velocity gradients: the direct wave is the earliest of all rays between its endpoints, also those that turn in a deeper or shallower layer, and ``trace_all_direct_rays`` returns all of them, with their sensitivities, the opt-in outputs ``turning_layers`` and ``kmah_indices`` and the diagnostics ``n_rays`` and ``branch_edge_distance``; ``first_arrival=True`` and head-wave interactions now work in these models and include the waves along an interface without a velocity jump or along the largest velocity of a gradient layer, and ``SolveDiagnostics.channel`` marks pairs in a low-velocity channel, where rays with more turning points can arrive earlier; the gallery example 07 shows these waves and reproduces Figures 12 and 14 of Fang & Chen (2019) (#29)
- ``plot.ray_explorer``, an interactive HTML app that steps through the rays of a receiver line and shows the outputs of up to four waves at each receiver; it works in Jupyter, in the gallery examples and, with ``RayExplorer.save``, as a standalone page (#30)
- parallel dipping layers, set by ``LayerDip`` and the new ``dip`` argument of ``trace_rays``: the rays are traced exactly in the frame of the layers, a pair that an itinerary cannot reach gets NaN outputs instead of an error for the whole call, the sensitivity records add the derivatives with respect to the dip and its azimuth, ``rays_2d``, ``rays_3d`` and ``ray_explorer`` draw the dipping interfaces, and the gallery example 08 compares the rays with exact solutions (#32)
- comparison pages on direct waves in layered models, against exact times, Pyrocko cake and ObsPy TauPy, on first arrivals in layers with velocity gradients, against exact times, fteikpy, PyKonal and scikit-fmm, on all rays of the direct wave in such layers, triplications included, and on reflections, P-to-S conversions and head waves in them, against exact times, cake and TauPy; ``comparisons/check_pages.py``, a check in the documentation workflow that names the comparison pages whose stored LayTracer results the code no longer gives; and the option ``--laytracer-only`` of the page scripts, which recomputes only these results (#38)
- head waves that change between P and SV, set by ``Interaction.interface_phase`` for the phase along the interface and by ``"transmit"`` interactions for conversions at other interfaces before and after the head wave, also with the interface between the endpoints; the gallery example 05 shows them, and the comparison page on head waves compares them with exact times, cake and PyKonal (#40)
- fluid layers, such as water or magma, marked by ``Vs`` = 0: closed-form coefficients at their boundaries with a solid or another fluid, for ``psv_rt_coefficients``, ``sh_rt_coefficients`` and the products of ``trace_rays``, and critical angles there; the gallery example 09 traces a marine model (#41)

### Changed

- ``trace_rays`` traces many source-receiver pairs in one calculation instead of one by one, so large calls in 10 layers are more than 100 times faster in one process, and about 50 times with ``sensitivities`` or ``diagnostics`` (#43, #44, #47, #48)
- the new calculation also traces rays in layers with a velocity gradient, turning rays and first arrivals included, so large calls in 10 layers are 80 to 500 times faster in one process, and 40 to 300 times with ``rays``, ``sensitivities`` or ``diagnostics`` (#46, #49)
- ``sequential_limit`` of ``trace_rays`` is ``None`` by default: parallel workers start above 1,000,000 rays if the new calculation can trace the call, and above 10,000 rays, as before, if not; with ``sensitivities`` or ``diagnostics``, the new calculation uses no workers, because they need longer to return the records (#43, #44, #46)
- example 02 is split into 02 Direct waves and 03 Reflected waves, which reproduce Figures 3, 4, 8, 9, 10, 15c and 16b of Fang & Chen (2019) with the models, source depths, axes and labels of the paper; the examples on wave types and models come first, so examples 03 to 07 become 04, 10, 11, 12 and 05, and examples 02, 03 and 05 to 09 start with a ray explorer (#28, #29, #31, #32, #41)
- the gallery example 11, Homogeneous equivalence before, is now called Equivalent models: next to a homogeneous medium in identical layers, it compares reflections with direct waves in the unfolded model, waves with their reverse, other scales and units, and different models with the same travel times (#42)
- an itinerary, or a ``reflection`` or ``refraction`` list, with an S leg in a fluid layer raises a ``ValueError`` that names the leg instead of giving NaN; with ``dip``, the pair keeps its NaN, and its diagnostics name the leg (#41)
- the documentation requires sphinx-design 0.8.0 or later: the cards of the start page use its ``card-header`` directive in place of the ``^^^`` separator, which 0.8.0 deprecates

### Removed

- ``TravelTimeApproximator`` and ``select_anchors``, with their results ``TravelTimePrediction`` and ``AnchorSelection``: ``trace_rays`` now gives the exact times of a dense table in less time; the gallery example 12 predicts nearby travel times from the derivatives of one ray instead (#45)

### Fixed

- a rounding error no longer selects one of two waves: of two head waves with the same time, as in a symmetric low-velocity layer, the first arrival is the one along the lower interface, and a horizontal ray between two points within 1e-9 m of an interface runs in the layer below it; and two points that count as one, at the same depth and less than 1e-10 m apart, have no sensitivities instead of those of a horizontal ray (#50)
- velocities that no layer can have raise a ``ValueError``, where ``Vs`` = -1 gave a negative travel time, and an S wave between two points on the boundary of a fluid gives its sensitivities instead of a ``ZeroDivisionError`` (#41)
- the DOI badge shows on GitHub again: it uses Zenodo's image of the DOI of all versions, since Zenodo answers GitHub's image proxy with HTTP 406 for the old ``badge/1160026484.svg`` image
- the documentation pages no longer ask for two files that the build does not have, ``_static/require.js`` and ``_static/css/theme.css``
- the API overview of the README lists all public names; ``LinearizedRayChange``, ``critical_angle``, ``find_critical_angles``, ``transmission_normal`` and ``plot.coefficient_panels`` were missing

## [v0.6.0] - 2026-12-24

### Added

- head waves, as the interaction kind ``Interaction(depth, "head", phase)``, and the first-arrival mode ``trace_rays(..., first_arrival=True)``, which returns the earliest of the direct wave and all head waves, with the new output ``branches``; gallery example 07 shows both (#24)
- optional ``q`` and ``vmax`` keyword arguments of ``psv_rt_coefficients``, ``sh_rt_coefficients`` and ``normalize_rt_coefficient``, which evaluate the coefficients without cancellation near grazing incidence (#18)
- ``RayResult.q``, the transformed ray parameter of the solved ray (#18)
- support for PEP 440 pre-release tags such as ``v1.0.0rc1`` in the release workflows, described in ``RELEASE.md`` (#23)
- a Comparisons section in the documentation, whose pages compare LayTracer with exact solutions and other codes from results stored by the scripts in ``comparisons/``; the first page compares the first-arrival mode with three grid eikonal solvers (#25)
- ``doffset_dray_parameter``, ``endpoint_cosines`` and ``wavefront_curvatures``, opt-in outputs of ``trace_rays`` and ``solve`` with dX/dp, the cosines of the ray at both endpoints and the principal curvatures of the wavefront there (#26)
- support for Python 3.15, which the tests now cover
- a PyPI badge in the README, which shows the latest released version
- links to the documentation, the repository, the changelog and the issues on the PyPI page

### Changed

- ``joblib>=1.6`` is required; earlier versions could stop a long parallel ``trace_rays`` call with ``RuntimeError: Set changed size during iteration`` ([joblib/joblib#1789](https://github.com/joblib/joblib/pull/1789))
- the package source is plain ASCII, which a test enforces; plot labels and the rendered documentation look as before (#22)
- the reference list at the end of the PDF documentation is titled References, as on the HTML pages
- the documentation requires Sphinx 9.1.1 or later, whose PDF tables work with the June 2026 LaTeX release, in place of the workaround in ``conf.py`` ([sphinx-doc/sphinx#14465](https://github.com/sphinx-doc/sphinx/issues/14465))
- the gallery examples show velocity models and error maps in the color map batlow of ``cmcrameri``
- building the package needs setuptools 77 or later, because the license is declared in the form that setuptools requires from February 2027

### Removed

- the unused private helper ``solver._interface_transmission`` and unused imports in ``solver.py``; ``LayerStack`` remains available from ``laytracer`` and ``laytracer.model`` (#20)
- support for Python 3.9, which reached its end of life in October 2025; LayTracer needs Python 3.10 or later

### Fixed

- the live documentation shows the released version. GitHub Pages ignores a deployment from a tag when ``main`` has already deployed the same commit ([actions/deploy-pages#383](https://github.com/actions/deploy-pages/issues/383)), so a pushed ``v*`` tag now starts a ``docs.yml`` run on ``main`` that deploys the tag and checks the live site
- the quadratic Newton step in q no longer stalls at large offsets: its roots are evaluated without cancellation, so the rays that fell back to the bracketed solver, about 5% at the default tolerance, converge in the quadratic step (#17)
- travel times, t*, ray paths, geometrical spreading, interface coefficients and sensitivities keep full precision for near-grazing rays, which are now evaluated from ``q`` instead of the ray parameter; for a source 1 mm or less below a faster interface, travel times were off by milliseconds up to seconds or were NaN, and for one only a rounding error below it the sensitivities were marked invalid, or belonged to the wrong layer for a horizontal ray (#18)
- ``SolveDiagnostics.criticality_margin`` is evaluated from ``q`` and no longer reads 0 for near-grazing rays that still propagate (#19)
- the example 5 plot title and the test docstrings show their non-ASCII characters again; an encoding error had replaced them with question marks since v0.3.0
- the documentation states correctly when sensitivity records are marked invalid, and every public function and dataclass documents its parameters, return values and fields (#21)
- display formulas in the documentation no longer show a small vertical scroll bar in Chrome and Edge
- the wheel holds only the ``laytracer`` package; ``docs``, ``examples`` and ``branding`` are no longer installed as top-level packages next to it (#27)
- the DOI badges link to the DOI of all versions, which resolves to the latest one; Zenodo's ``badge/latestdoi`` addresses return 404 since November 2026
- prescribed reflections, conversions and transmissions take their coefficients from the right layers also when the given depth is slightly off its interface, which gave a coefficient of 0 or an infinite travel time, and when the ray comes from below and the layer above the interface is thinner than 1 m (#33)
- the geometrical spreading is right when the offset is only a rounding error, as for a source exactly below a receiver in UTM coordinates; it was too small there, for example 20 times for a source at 5 km depth (#34)
- a receiver exactly on the interface of the last interaction gets the coefficient, spreading, cosine, wavefront curvature and derivatives of the outgoing wave, and the interface-depth derivatives are right for an interface at the depth of an endpoint and for rows with the same depth; the coefficient was 1 for a path with one leg (#35)
- the ``reflection`` and ``refraction`` lists of ``trace_rays`` give the same results as a ``RayItinerary``: a receiver behind the reflector raises a ``ValueError`` instead of getting the time of the direct wave, a pair at one depth gets its direct wave instead of NaN, and interfaces at or above depth 0 can reflect (#36)
- coordinates that are not finite and a ``Depth`` column that is not in order raise a ``ValueError``; a missing depth gave a finite travel time marked as valid (#37)
- an S wave that meets a fluid layer (``Vs`` = 0) gives NaN with the reason in the diagnostics, and interface coefficients at a fluid raise a clear ``ValueError``, in place of ``inf`` or a ``ZeroDivisionError`` (#37)
- ``TravelTimeApproximator`` skips anchor pairs that the itinerary cannot reach instead of failing, and ``predict(order=2)`` keeps the curvature across a horizontal ray (#37)
- ``discretize_gradient_layer`` gives a thinner last layer the velocity at its middle depth and adds no layer without thickness (#37)
- ``solve`` accepts ``tol=0``, and segments without quality factors if t* is not requested; ``plot.rays_2d`` shows what lies above depth 0 by default (#37)
- all code examples of the README run as written; three of them stopped with an error
- the logo and the license link of the README also work on the PyPI page
- the text of gallery example 04 describes the spreading curves of its figure; it still described those of v0.4.0

## [v0.5.0] - 2026-10-12

### Added

- ordered ``Interaction`` and ``RayItinerary`` objects for prescribed direct, reflected, transmitted, converted, and multiple phase paths
- opt-in per-ray ``SolveDiagnostics`` with accepted solve route, iteration counts, transformed and physical ray parameters, independently recomputed endpoint residual, conditioning, and criticality margin
- sparse fixed-topology analytic derivatives of traveltime and physical ray parameter with respect to layer ``Vp``/``Vs``, interface depths, and source and receiver coordinates
- reusable linearized-ray, point-cloud anchor-selection, and topology-safe dense traveltime approximation APIs
- opt-in second-order endpoint traveltime prediction, including the zero-offset curvature limit and exact direct same-layer paths
- a visual sensitivity example showing scaled traveltime and ray-parameter effects, local model prediction, dense endpoint prediction, and a vertical-well microseismic traveltime table approximated from sparse source anchors
- optional ``complex_coefficient_product`` output alongside the established real coefficient-magnitude product
- LayTracer logo and branding assets, including full, medium, icon, circular icon, and PDF-compatible logo variants (#12)
- deterministic logo generation script under `branding/logo/` with vendored Poppins font assets and staleness checking (#12)
- logo integration in the repository README, HTML documentation overview, Sphinx header, favicon, and LaTeX/PDF title page (#12)
- branding documentation describing the logo design concept, color palette, generated outputs, usage locations, and regeneration commands (#12)
- a Contributing page in the documentation, covering issue reports, the development setup, branches and releases, tests, the documentation build, and the changelog; it replaces the short contributing note in Credits
- a section in the README and in Getting Started on limiting NumPy's BLAS threads with ``OPENBLAS_NUM_THREADS``, because on Windows some OpenBLAS builds commit a buffer for every thread when NumPy is imported (#15)

### Changed

- the transformed-parameter solver now uses a checked bracketed fallback and accepts a result only after independently verifying the endpoint offset
- density and quality-factor columns are validated only when a requested output depends on them
- legacy ``reflection`` and ``refraction`` tuples compile through the same fixed-itinerary representation; ``refraction`` continues to mean prescribed transmission or mode conversion rather than a head wave
- new scientific outputs remain additive and opt-in; the 0.4 public ``trace_rays`` argument order, result flattening, phase dispatch, and default
  allocations are unchanged
- exact-endpoint anchor fitting and per-pair prediction bookkeeping are streamlined for dense traveltime tables
- ``rays_per_chunk`` now caps the rays per parallel task rather than per chunk. Left as ``None``, the task size follows from the number of rays and workers and from the output size per ray, measured on a probe of up to 64 rays; ``trace_rays`` issues a ``RuntimeWarning`` when the estimated output exceeds available memory (#15)
- ``n_jobs=1`` above ``sequential_limit`` uses the same bounded-memory path, in-process (#15)
- verbose tracing prints the task plan and the estimated output size, then progress in 10% steps, instead of one line per chunk (#15)
- ``joblib>=1.4`` is required, for results streamed back as tasks finish (#15)
- loky workers trace with one BLAS/OpenMP thread each (joblib's ``inner_max_num_threads=1``), because tracing makes no BLAS calls. On Windows, OpenBLAS commits a buffer for every thread when NumPy is imported, about 135 MB per thread with conda-forge builds, so the default of CPUs divided by workers could cost a worker over 1 GB (#15)
- LayTracer requires NumPy 2 (``numpy>=2``) and Python 3.9 or newer, without the previous upper bound of 3.13; continuous integration tests Python 3.9 to 3.14
- dependencies are declared only in ``pyproject.toml``, as in PyNetDesign: a new ``dev`` extra adds pytest and setuptools_scm next to the existing ``docs`` extra, and ``install.bat`` and ``install.sh`` install ``".[dev]"``. Installs therefore take NumPy from its PyPI wheels, which bundle OpenBLAS
- the documentation's project pages follow the main chapters in the order Citing, Contributing, Changelog, Credits, as do the panels on the overview, where the PDF download now spans the full width
- chapters of the PDF start on the next page rather than the next right-hand one, so the PDF has no blank pages
- the documentation workflow builds with Python 3.12, which Sphinx 9.1 requires
- the changelog page shows version headings without brackets, each followed by a link to its changes on GitHub, taken from the link definitions now at the end of ``CHANGELOG.md``; code written between double backticks there renders as code instead of showing stray backticks

### Removed

- support for Python 3.8 and for NumPy 1
- the automatic ``rays_per_chunk`` value, 50% of available RAM divided by the number of workers at an assumed 64 bytes per ray, and its ``Auto-detected rays_per_chunk`` message. No parameter was removed: ``rays_per_chunk`` remains and now caps the rays per task, sized as described under Changed (#15)
- the package list in ``environment.yml``, which now provides only Python and ``pip``; the runtime, test and documentation packages are installed from ``pyproject.toml``
- the ``release.yml`` workflow that published packages when a tag was pushed; packages are now published only from a published GitHub Release, after the tag and the Zenodo metadata are validated

### Fixed

- parallel ``trace_rays`` no longer runs out of memory on large grids, where it failed with ``MemoryError`` in a loky worker sending its results back. Tasks now return NumPy columns that are copied into the output as soon as each task finishes, instead of one Python tuple per ray held for a whole chunk, first in the workers and then in the main process. For travel times of two phases the 0.4 chunk size assumed 64 bytes per ray, while the tuples, their pickling and the indices needed close to 1 kB per ray; memory use is now the output plus a few tasks per worker (#15)
- reflected and multiple-ray spreading now uses the actual source- and receiver-side phase velocities (#13)
- coefficient products retain complex sign and phase when explicitly requested while ``trans_product`` remains a real, nonnegative magnitude for
  existing workflows
- 2-D ray plotting uses the public pyplot colormap accessor and remains compatible with Matplotlib 3.11, where ``matplotlib.cm.get_cmap`` was removed
- the PDF builds with the June 2026 LaTeX release, where tables in the default ``colorrows`` style of Sphinx 9.1.0 exhausted the TeX input stack (sphinx-doc/sphinx#14465)
- citations in the PDF link to its bibliography; they pointed at the reference lists that only the HTML pages contain
- ``build-docs.bat`` detects failed steps inside its blocks, and both build scripts stop at a LaTeX error instead of waiting at the TeX prompt
- ``make cleanall`` removes the generated example gallery in ``docs/source/examples``
- a push to ``dev`` no longer cancels a running documentation build of ``main`` or of a release tag, and with it the Pages deployment

## [v0.4.0] - 2026-05-02

### Added

- `trace_rays(..., source_phase=...)` now accepts a list of phases, for example `["P", "SH", "SV"]`, and returns a `dict[str, TraceResult]` for multi-phase requests (#7)
- explicit SH-wave ray tracing support, including SH-SH reflection/transmission coefficients for welded isotropic interfaces (#7)
- `TraceResult.source_phase` to record the canonical traced phase (#7)
- regression tests for multi-phase API behavior, S/SV aliasing, SV/SH shared kinematics, SH energy conservation, SH post-critical behavior, and upward-path SV/SH equality for `tstar` and spreading (#7)
- coefficient-panel styling for complex-valued coefficient segments and truly evanescent outgoing branches, with regression tests for the plot helper and SH reflected-coefficient null
- optional `layer_colors` and `ray_linewidth` arguments for `laytracer.plot.rays_2d()`, with regression tests for custom layer palettes, ray widths, and unpadded x limits

### Changed

- canonicalized phase handling so legacy `S` maps to `SV`, while `P`, `SV`, and `SH` are available as explicit source phases (#7)
- multi-phase tracing reuses kinematic solves across phases when possible; SV and SH share ray paths, travel times, ray parameters, `tstar`, and geometrical spreading, while retaining phase-specific transmission/reflection products (#7)
- example 03 now includes SH reflection/transmission cases, distinguishes complex coefficient phase shifts from evanescent outgoing branches, and annotates the SH oblique impedance-match null (#7)
- clarified the methodology narrative for SH in 3-D layered media, distinguishing 2-D incidence-plane ray geometry from transverse SH polarization (#7)
- expanded example 04 with an SV/SH comparison showing shared S-wave kinematics and phase-specific interface coefficient products (#7)
- example 03 ray-path diagrams now use a seven-color ColorBrewer Accent palette, explicit incident-ray paths, solid ray lines, and clearer layer/ray contrast
- cleaned up and refactored example 03
- API and methodology documentation now describe SH support, multi-phase tracing, and the decoupled SH behavior in isotropic 1-D media (#7)

### Fixed

- Removed unnecessary `plt.show()` call from 3D ray plot in example 01 to enable 3D plot in docs pages

## [v0.3.1] - 2026-04-20

### Added

- `critical_angle()` and `find_critical_angles()` helpers in `laytracer.amplitude`
  for reusable critical-angle detection
- `laytracer.plot.coefficient_panels()` for reusable multi-panel plotting of
  reflection/transmission coefficient curves
- new regression tests for the critical-angle helpers and coefficient-panel
  plotting helper
- citing docs section with updated DOI and citation info
- credits docs section with author and contributor acknowledgements and library credits

### Changed

- refactored example 3 to use the new critical-angle and coefficient-panel
  helpers instead of open-coded calculations and repeated subplot logic
- updated the API reference to include the new amplitude and plotting helpers
- docs index page revised

## [v0.3.0] - 2026-03-14

### Added

- add explicit `requested={...}` output selection to `trace_rays()` and `solve()`, replacing the coarse amplitude switch (#3)

### Changed

- only build and return ray paths, ray parameters, and path-dependent scalar outputs when explicitly requested (#3)

### Fixed

- fix degenerate direct-ray amplitude outputs for zero-offset vertical rays and
  exact same-point rays (#2)
- make amplitude result packing robust to mixed `None` and finite values (#2)
- add regression tests for degenerate direct-ray amplitude cases (#2)

## [v0.2.1] - 2026-03-07

### Added

- `normalize_rt_coefficient()` function in `amplitude.py` implementing
  Červený (2001) Eq. 5.3.10 energy-flux normalization of R/T coefficients (#1)
- `transcoef_method="normalized"` option in `trace_rays` and `solve` for
  energy-flux-normalized transmission coefficient products (#1)
- new tests: `test_transmission_normalized`, `test_normalized_vertical_ray` (#1)
- methodology docs: section on energy-flux-normalized coefficients (#1)

### Changed

- `transcoef_method` values renamed: `"angle"` → `"standard"`,
  `"angle_normalized"` → `"normalized"` (#1)
- default `transcoef_method` is now `"standard"` (was `"angle"`) (#1)
- updated documentation to reflect new method names and default (#1)
- updated example 5 to use new method names and default (#1)
- updated example 4 to compare standard vs normalized transmission coefficients (#1)
- updated example 3 to show comparison of standard vs normalized transmission and reflection coefficients (#1)

### Removed

- `"normal"` (impedance-only) transmission coefficient method — only
  `"standard"` and `"normalized"` are supported (#1)
- normal-incidence section removed from methodology docs (#1)

## [v0.2.0] - 2026-03-04

### Added

- `ModelArrays` dataclass for pre-extracted NumPy arrays, avoiding repeated
  DataFrame column extraction during parallel tracing
- fast path in `_trace_one` for direct waves (no reflections/refractions)
- memory-aware `rays_per_chunk` auto-sizing and progress reporting with ETA
  in `trace_rays`

### Changed

- `build_layer_stack` now accepts both `pd.DataFrame` and `ModelArrays`
  (unified from the former `build_layer_stack` / `build_layer_stack_fast` pair)
- batched parallel dispatch: rays are grouped into ~n_workers batches with
  lightweight NumPy-only serialisation instead of per-ray DataFrame pickling
- updated documentation index page

### Removed

- dead first-pass loop in `_trace_one` that built unused variables

### Fixed

- handle degenerate case in `_trace_one` function to return minimal result
- fix NaN results for same-depth source–receiver rays (e.g. stations and grid
  points both at z = 0): zero-thickness layer stack is now handled as a
  horizontal straight-line ray with correct travel time, geometrical spreading,
  attenuation t*, and transmission product instead of returning NaN

## [v0.1.0] - 2026-03-03

### Added

- Files for initial release
- This changelog
- GitHub Actions CI for pytest, docs build, and release automation

[Unreleased]: https://github.com/danikiev/LayTracer/compare/v0.6.0...HEAD
[v0.6.0]: https://github.com/danikiev/LayTracer/compare/v0.5.0...v0.6.0
[v0.5.0]: https://github.com/danikiev/LayTracer/compare/v0.4.0...v0.5.0
[v0.4.0]: https://github.com/danikiev/LayTracer/compare/v0.3.1...v0.4.0
[v0.3.1]: https://github.com/danikiev/LayTracer/compare/v0.3.0...v0.3.1
[v0.3.0]: https://github.com/danikiev/LayTracer/compare/v0.2.1...v0.3.0
[v0.2.1]: https://github.com/danikiev/LayTracer/compare/v0.2.0...v0.2.1
[v0.2.0]: https://github.com/danikiev/LayTracer/compare/v0.1.0...v0.2.0
[v0.1.0]: https://github.com/danikiev/LayTracer/releases/tag/v0.1.0
