# Revised-scope implementation report

## Outcome and scope

Revised milestones A–F are implemented in the repository. The specification was
replaced before source implementation to make curvature estimation/adaptation,
bounded subdivision, curvature-aware sampling, native persistence, mathematical
export, Qt desktop controls and targeted optimization required features.
Original surface picking, Gaussian covariance/opacity mathematics, continuous
painting, visibility modes and comparison functionality are preserved. No
reconstruction/training/neural-rendering pipeline or experimental evaluation was
added. No commit or push was performed.

This is implementation and scripted verification, not certification of physical
desktop interaction, sustained performance or reconstruction quality. Remaining
manual acceptance and the next evaluation milestone are listed below.

## Files

| Created | Purpose |
| --- | --- |
| `src/gaussianpaintbrush/curvature.py` | Pure NumPy shape-operator fit, tensor interpolation, scale constraints/settings |
| `src/gaussianpaintbrush/construction.py` | Original requests, final placement groups, deterministic projected subdivision and collective coverage |
| `src/gaussianpaintbrush/project.py` | Native project validation, atomic JSON save/load and Gaussian-only export |
| `src/gaussianpaintbrush/desktop.py` | Qt shell, embedded viewport, dialogs, save guards and coalesced render requests |
| `tests/test_curvature.py` | Analytic curvature/frame/scale/fallback tests |
| `tests/test_construction.py` | Directional/biaxial subdivision, projection, bounds, determinism and opacity |
| `tests/test_project.py` | Empty/populated/subdivided round trips, invalid data, atomic failure and export |
| `tests/test_desktop.py` | Scripted Qt input isolation, focus, shortcuts, save guards, settings and rendering |
| `tools/benchmark.py` | Reproducible reference-versus-vectorized geometry generation and targeted timings |
| `docs/performance.json` | Machine/environment/methodology and measured results |
| `docs/IMPLEMENTATION.md` | This report |

Modified: `SPECIFICATION.md`, `AGENTS.md`, `README.md`, `.gitignore`,
`pyproject.toml`, `uv.lock`, and existing `app.py`, `gaussian.py`, `mesh.py`,
`painting.py`, `renderer.py`, `tests/test_app.py`. The original tests were preserved;
new application tests were appended. Geometry and package entry modules were
reused without source changes.

## Mathematical decisions

Curvature is the symmetric shape operator **S=-dn**, fit with a three-parameter
least-squares system enforcing symmetry during estimation. Rows use tangent
edge displacements normalized by their tangent lengths and matching normal
differences divided by those lengths. Outward sphere curvatures are negative.
Small one-rings expand to two rings; rank/conditioning, normal hemisphere and
relative fit residual checks identify unavailable estimates. Those use a finite
zero tensor/arbitrary tangent frame with an explicit unavailable flag and message;
they are not claimed as verified flat estimates.

World-space per-vertex tensors are cached and barycentrically interpolated,
projected into the hit tangent plane and eigendecomposed. Deterministic direction
signs and cross products give proper frames. Nearly isotropic tensors are
approximated by equal mean eigenvalues at 1% relative / 1e-12 absolute separation,
with a deterministic tangent frame. Sharp features remain outside the smooth
model. Degenerate meshes are rejected rather than producing NaNs.

Adaptive tangents use independent `sqrt(2*delta/abs(k))/3` caps, then a common
reduction if the sum of absolute axis deviations exceeds delta for rectangular
three-sigma support. Tangents are limited to `[1e-5, 0.1] * mesh diagonal`; a
minimum-scale violation records unsatisfied tolerance. Thickness is reduced to
at most 10% of the smaller effective tangent. Covariance is derived, validated
positive definite, and never independently mutable. The error is a local quadratic
estimate, not a guaranteed global bound.

Subdivision is deterministic bounded binary splitting along the largest
`abs(k_i)*requested_s_i**2` contribution, triggered only by excessive error and
significant dimension reduction. A child tangent is 0.7 times its candidate
parent's dimension and its centre offset is ±0.9 parent standard deviations.
This preserves nominal three-sigma outer support while allowing meaningful
Gaussian overlap before projection/adaptation. Tangent dimension tensors resolve
principal-axis/sign correspondence at children.

A cached VTK locator prunes child projection candidates. Bounded Dijkstra traversal
uses manifold edge adjacency and cached travel costs, stops at opposing faces,
and caps visited triangles at 4,096. A parent-normal line intersects that local
patch; separated multiple intersections or invalid projections are rejected.
Children receive their own hit, principal frame, curvatures, scales and thickness.
Projection failure retains the valid constrained candidate. Default bounds are
16 final children / depth 4; hard settings ceilings are 64 / 8. Exhaustion retains
bounded constrained leaves and records incomplete coverage. The original parent
is not also rendered.

Opacity follows the original envelope with an optical-depth overlap correction
at child centres. It is an approximation, not exact distribution/appearance
preservation. Severe tolerances and small budgets may leave visible holes,
including at the requested centre; this is explicitly recorded/documented as a
coverage limitation. Reducing requested size or increasing the budget can help.

## Sampling, comparison and persistence

Single adaptive placements use directional effective ellipse extent for stroke
spacing. Subdivided groups use connected 1.5-sigma child coverage intervals along
the stroke through the original centre, capped by requested extent; central gaps
fall back to a conservative individual extent. Stationary prevention, component/
normal/jump discontinuities and screen-space re-picking are preserved. Each
placement group is generated completely before collective renderer insertion.

All four strategies are exposed. Original requested dimensions/centre/attributes
and per-request adaptation settings remain available for explicit rebuilds.
Fixed/aligned/adaptive rebuilds preserve original centres; subdivision explicitly
changes final samples/counts. Brush changes affect only future placements. The
legacy `a` orientation display comparison remains reversible and does not change
saved/exported mathematical primitives.

Native `.gpaint.json` uses format `gaussianpaintbrush-project`, version 1, with an
embedded prepared mesh, grouped original/final mathematical records, limitations,
brush/adaptation/construction/display settings and camera state. R/scales are
authoritative and covariance is derived. Existing final Gaussians are restored
without regeneration. JSON round-trip attributes are checked at `rtol=atol=1e-12`.

Saves flush/fsync a same-directory temporary file before atomic replacement.
Loads validate all data and prepare replacement rendering resources before
committing active state. Invalid files and simulated renderer preparation failures
preserve active mesh, samples, actors and save status. No executable serialization
or transient GUI/VTK objects are written.

Gaussian-only export uses a separate custom versioned JSON document, containing
actual final centres, orientations, scales, derived covariances, RGB, peak alpha
and group IDs. Metadata documents coordinates/units, column rotation convention,
standard deviations, covariance construction and colour/opacity/count semantics.
It is not advertised as compatible with standard 3DGS renderers.

## Desktop and dependencies

The normal module/console entry point now creates a PySide6 QMainWindow with
PyVistaQt.QtInteractor, conventional menus, toolbar, scrollable settings sidebar
and status bar. Old viewport panels/sliders are absent from the desktop shell.
The standalone Application regression harness remains for the original synthetic
VTK tests; the product does not display both interfaces.

New/Open/Save/Save As/Import/Export/Exit, Clear, Paint/Navigate, visibility,
construction, explicit rebuild, camera reset, help and colour picking are
functional. Save/Discard/Cancel guards protect replacement/close; Clear has a
separate confirmation. Ctrl+S/Ctrl+O are conventional shortcuts. Focus changes,
dialogs, GUI actions, pointer exit and camera gestures terminate strokes.

Added through uv: **PySide6 6.12.1** and **PyVistaQt 0.14.1**, with their locked
transitive packages. They were imported and exercised with Python 3.12.10,
PyVista 0.49.3 and VTK 9.7.2. The full PySide6 distribution remains declared;
a later attempt to narrow it to Essentials encountered a Windows package-metadata
removal error and was reverted, restoring/synchronizing the working locked
environment. No extra environment or dependency source was created.

## Performance evidence

The original renderer already used one actor and growing buffers. Baseline
profiling of 1,000 samples put about 35 ms of a profiled 49 ms batch insertion
inside per-Gaussian patch generation. Expanded subdivision profiling then found
repeated `PolyData.faces` connectivity exports and scalar triangle calculations:
a 16-child sphere request at triangle 1,000 took about **0.970 s under cProfile**,
of which local projection used 0.938 s. After cached connectivity/scaled triangle
bases/adjacency costs and batched intersection calculations, the same profiled
request took about **0.064 s**, with 0.038 s in projection. These are individual
profiled observations, not medians or FPS claims.

The checked-in reproducible benchmark retains the original numerical generator
as a reference and verifies identical float64 positions (1e-14 tolerance) and
exact RGBA output before timing both over preallocated buffers. Gaussian arrays
are vectorized in chunks of 128, normalized opacity falloff is cached, and Qt
render requests coalesce per event-loop turn.

`docs/performance.json`: Windows 11 / Python 3.12.10 / AMD64 Family 25 Model 97 /
AMD Radeon 610M, 800×600, 1,000 deterministic sphere samples, five repeats:

| Observation | Seconds |
| --- | --- |
| Reference geometry generation median | 0.0451207 |
| Vectorized geometry generation median | 0.0299818 |
| Batch insertion, one observation | 0.0402387 |
| Alignment median | 0.0256853 |
| Mesh preparation including curvature, one observation | 0.6808378 |
| 16-child placement median | 0.0518204 |
| Screenshot/readback median | 0.0029545 |

The latter is readback overhead and is not synchronized frame time or FPS. The
placement records a coverage budget limitation. Default sphere preparation before
curvature was observed at about 0.182 s, so caching curvature adds startup cost;
there is no claim that preprocessing became faster. Large collections, overlap,
JSON size and complex meshes remain potential performance limits.

## Verification

Baseline: **159 passed**. Final full run: **205 passed in 39.12 s** on this machine,
using `uv run python -m pytest -q --basetemp .test-tmp/final` with local UV_CACHE_DIR.
Initial attempts hit cache/temporary-directory permissions; rerunning inside the
writable workspace established the passing baseline before source edits.

Verified automatically:

- Existing numerical geometry, covariance, opacity, picking, mesh import,
  camera/painting state and framebuffer regression tests.
- Analytic plane/sphere/cylinder/saddle signed curvatures and identifiable directions;
  frame handedness, interpolation, boundary and rank-deficient fallback.
- Rectangular scale constraints, signs, anisotropy, monotonic tolerance effects,
  thickness, positive covariance and scale-floor reporting.
- Directional/biaxial subdivision, surface associations/local child frames,
  determinism, limits, parent replacement, projection fallback/disconnected layers.
- Directional/group stroke spacing, stationary group suppression, unchanged old
  placements and controlled explicit strategy rebuilds.
- Empty/populated/subdivided portable project round trips, restored settings/mesh,
  invalid/corrupt/version/nonfinite data rejection, atomic failure safety,
  transactional rendering-preparation failure and export covariance consistency.
- Qt shell without viewport widgets, real scripted viewport click, sidebar input
  isolation, focus termination, Ctrl+S, canceled destructive operations, restored
  controls and coalesced renders.

A native module-entry torus smoke check opened/rendered/closed the actual desktop
shell (3,906 triangles); a default sphere window and painted/subdivided sphere
were also opened/rendered/closed. Captured sphere and torus window images were
visually inspected. An initial timer-based smoke harness was interrupted because
it could fire before the window became visible; the corrected visibility-gated
harness completed successfully. These scripted checks are not physical-user
acceptance. `git diff --check` also passed.

## Remaining manual acceptance and next milestone

Physical mouse/keyboard painting, native modal dialog use, multiple DPI/resizing,
transparency/depth artifacts on the target driver, complex/noisy/non-manifold
meshes, thin folded geometry and sustained high-count responsiveness remain
manual checks. The README contains the concrete checklist. Cache/tensor fitting
and local projection are approximations, not sharp-feature repair or a global
geometric guarantee. Tight budgets can sacrifice coverage even when leaf error
estimates satisfy tolerance.

Complete that manual acceptance first. The subsequent separately authorized
milestone is full experimental evaluation: controlled strategy/camera comparisons,
coverage versus local error, primitive count/efficiency, reliable frame-time/GPU
measurements, preprocessing/placement latency, file size and a complex reference
mesh. No results from that evaluation are claimed.

## User commands

```powershell
uv sync --locked
uv run python -m gaussianpaintbrush
uv run python -m pytest
uv run python tools/benchmark.py --output docs/performance.json
```
