# Surface-Aligned Gaussian Paintbrush

COMP 5115 Geometry Processing. Paint flattened mathematical Gaussians onto a
triangle mesh and compare fixed, surface-aligned, curvature-adaptive and subdivided
representations. The geometry foundation is in [SPECIFICATION.md](SPECIFICATION.md);
the active rendering migration is governed by [RENDERER_MIGRATION.md](RENDERER_MIGRATION.md).

SuGaR (Guédon and Lepetit, CVPR 2024) and 2D Gaussian Splatting (Huang et al.,
SIGGRAPH 2024) motivate the geometry. This demonstration uses a known mesh; it
does not reconstruct photographs, train a model, or reproduce either rendering
pipeline.

## Status

The **integrated GPU renderer is now the default**: analytic oriented surfels,
GPU radix ordering/culling, incremental buffers, compact float64 mathematical
storage, numerical native projects and binary export. Existing painting, picking,
construction strategies and Qt controls remain available. See the
[current implementation and verification report](docs/PRODUCTION_RENDERER.md).

Complete data and rendering were tested through **10 million primitives**. A
**one-million-placement** project actually saved, reloaded, exported and opened
in the application, then accepted another painted placement. The current
regression suite passed **289 tests**, including 24 evaluation tests.
Physical desktop acceptance remains outstanding.

The production migration performance measurements below used **Radeon 610M**.
At one million distributed sphere surfels, static/moving medians were 51.85/69.56 ms;
at five million, 259.50/361.97 ms. These are actual completed-frame timings,
not proof of the requested RTX performance targets. The report identifies exact
remaining hardware/performance checks and known limitations.

Revised milestones A–F have implementations: cached signed principal curvature,
anisotropic adaptation, bounded surface-projected subdivision, footprint-aware
stroke sampling, portable native projects, mathematical export, a Qt desktop shell,
and targeted performance improvements. The experimental evaluation CLI measures
these construction strategies on procedural meshes, a local Stanford Bunny, and
native projects. Physical desktop interaction and sustained large-collection
responsiveness still require the manual checks below.

The original picking, procedural sphere/torus, local mesh import, continuous
painting, camera controls, visibility modes, reversible orientation display,
inspection markers and single batched Gaussian actor remain available.

## Portable Windows x64 app

Extract `GaussianPaintbrush-Windows-x64.zip` with **Extract All**, open the
extracted folder, and double-click **GaussianPaintbrush.exe**. Keep `_internal`
beside the executable. The package carries its own Python and native libraries.
It uses the installed Windows graphics driver and runs under a standard user
account, with local mesh and project files. It requires no network connection at
launch or during the desktop workflows.

The default renderer requires desktop OpenGL 4.3. If startup detects a graphics
problem, choose **Launch legacy renderer** to retry with the OpenGL 3.2 renderer.
You can also select it directly. The existing launch arguments work from PowerShell:

```powershell
.\GaussianPaintbrush.exe --renderer legacy
.\GaussianPaintbrush.exe --shape torus
.\GaussianPaintbrush.exe --mesh "C:\path\to\mesh.obj"
.\GaussianPaintbrush.exe --project "C:\path\to\painting.gpaint"
.\GaussianPaintbrush.exe --help
```

Startup and crash logs are in `%LOCALAPPDATA%\GaussianPaintbrush\Logs`, with
`%TEMP%\GaussianPaintbrush\Logs` as a fallback. Each run writes a separate session
log with application and dependency versions, the Qt platform, the detected
OpenGL driver, and any Python or native crash traceback captured after startup.
VTK messages go to a matching `.vtk.log` when emitted. Include those files when
reporting startup or rendering problems.

### Build and verify the archive

On Windows x64, use Python 3.12 x64 and uv in the existing repository environment:

```powershell
.\tools\build_windows.ps1
```

The script uses the locked `packaging` dependency group, runs PyInstaller in
one-directory mode, and creates `dist\GaussianPaintbrush-Windows-x64.zip`. It
prints the SHA-256 hash. PyInstaller's analysis and warnings are under
`build\pyinstaller`. Extract the ZIP to run the finished build. The
[PyInstaller spec](tools/GaussianPaintbrush.spec) retains the import readers,
Qt plugins, native libraries, metadata and app resources. GPU shaders are
embedded Python strings. Mesh, project and export paths work relative to the
launch directory and can also be absolute. Runtime logs go to the user profile.

For graphical release verification, run the smoke script from an interactive
Windows desktop with a visible, unobstructed test window. It extracts a fresh
copy, starts it with a minimal system PATH and a different working directory,
exercises the real Qt controls and file dialogs, and leaves screenshots, saved
files and logs under `.test-tmp\windows-smoke`.

```powershell
.\tools\smoke_windows.ps1
uv run python -m pytest tests/test_windows_packaging.py
```

The extracted archive passed the smoke test on Windows 10 x64 with an NVIDIA
RTX 4060 Ti and a standard-integrity Windows token. The executable loaded Python,
Qt and Visual C++ from the archive. The test rendered and painted a GPU sphere
with all four strategies and a legacy torus, imported an OBJ, saved native and
legacy projects, and reloaded the native project with a byte-identical Gaussian
export. Both renderers exited normally. The `--mesh` and `--project` launch paths
also passed. The full regression suite passed all 304 tests.

Clean-machine compatibility still requires a separate check on a freshly
installed Windows x64 machine with a suitable OpenGL driver. Copy the ZIP and
`tools\smoke_windows.ps1` to that machine. In an interactive PowerShell session
under a standard account with the network disconnected, run
`.\smoke_windows.ps1 -Archive .\GaussianPaintbrush-Windows-x64.zip -OutputDirectory .\smoke-results`.
The archive includes third-party notices and Qt library replacement instructions.
For public distribution under LGPL, arrange access to the corresponding source
for the bundled Qt libraries alongside the binary release. [Qt's LGPL guidance](https://www.qt.io/development/open-source-lgpl-obligations)

## Installation, launch and tests

Use Python 3.12 and uv from this repository, without another virtual environment:

```powershell
uv sync --locked
uv run python -m gaussianpaintbrush
uv run python -m gaussianpaintbrush --shape torus
uv run python -m gaussianpaintbrush --mesh "C:\path\to\mesh.obj"
uv run python -m gaussianpaintbrush --project "C:\path\to\painting.gpaint.json"
uv run python -m gaussianpaintbrush --renderer legacy
uv run python -m pytest
```

`uv run gaussianpaintbrush` is the equivalent console entry point. Procedural
meshes require no downloads. OBJ, PLY, STL and VTP import have automated coverage;
other PyVista polygonal formats may work. Volumes and multiblock scenes are rejected.

Authoritative dependencies are [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock):
NumPy, PyVista, VTK, PySide6 and PyVistaQt. Pytest is a development dependency,
and PyInstaller is in the dedicated `packaging` group.
PySide6 supplies conventional desktop controls/file dialogs and PyVistaQt embeds
the existing VTK renderer. No browser interface or backend service is used. Use
`uv add` for dependency changes.

PyOpenGL 3.1.10 is now a runtime dependency. Desktop OpenGL 4.3 is required;
`--renderer legacy` retains the original compatibility renderer with a 1 GiB
geometry guard. No CUDA/PyTorch/compiler dependency was added. The old
`gpu-prototype` extra remains a compatibility alias for R1 commands. Reproduce:

```powershell
uv sync --locked --extra gpu-prototype
uv run --extra gpu-prototype python tools/probe_rendering.py --output docs/rendering-capabilities.json
uv run --extra gpu-prototype python tools/investigate_renderer.py --counts 1000 10000 --output docs/rendering-r1-baseline.json
uv run --extra gpu-prototype python tools/investigate_renderer.py --counts 100000 500000 1000000 3000000 --backends planar-gl --output docs/rendering-r1-scale.json
uv run --extra gpu-prototype python -m pytest
uv run python tools/probe_rendering.py --qt --output docs/production-capabilities.json
uv run python tools/benchmark_production.py --counts 1000 10000 100000 500000 1000000 3000000 5000000 --output docs/production-performance.json
```

The [decision document](docs/RENDERER_DECISION.md) records the exact protocol,
memory accounting, candidate comparison, limitations and additional commands.
Confirm the reported OpenGL device before attributing results to the RTX.

In the restricted agent workspace, uv's global cache and pytest's default
Windows temporary directory were inaccessible. Verification used the existing
project environment with writable local directories:

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
New-Item -ItemType Directory -Path '.test-tmp' -Force | Out-Null
uv run python -m pytest --basetemp .test-tmp/manual
```

The standard commands above are the intended user entry points. The Python
launcher workaround in the previous README was unnecessary in this execution;
checks ran with Python 3.12.10.

## Desktop controls

The application starts in **Navigate** mode, with a central viewport, menu bar,
compact toolbar, scrollable sidebar and status bar. The sidebar contains brush,
curvature and representation controls; controls affect future placements. Existing
paint changes only through Clear or the explicit Rebuild operation.

| Input / action | Result |
| --- | --- |
| Paint toolbar / `b` | Select or toggle Paint / Navigate |
| Paint: left click or drag | Place a dab or continuous spatially sampled stroke |
| Navigate: left drag | Orbit; movement beyond four pixels prevents click placement |
| Navigate: left click | Place one requested Gaussian/group on release |
| Middle drag | Pan; terminate painting |
| Right drag / wheel | Zoom; terminate painting |
| `1` / `2` / `3` | Mesh only / Gaussians only / combined |
| `a` | Reversible fixed-global-orientation display comparison of stored primitives |
| `m` | Toggle combined / Gaussians-only display |
| `p` / `c` | Inspect surface hit and normal / clear inspection |
| `r` / Home | Reset camera |
| `s` / `t` | Sphere / torus, with unsaved-work prompt |
| `o` / Ctrl+I | Import mesh |
| Ctrl+N / Ctrl+O | New project / open native project |
| Ctrl+S / Ctrl+Shift+S | Save / Save As |
| Ctrl+E | Export mathematical Gaussians |
| `x` | Clear all placements after confirmation |
| `q` / Ctrl+Q | Close with unsaved-work prompt |
| F1 | Controls help |

Painting stops when the pointer leaves the viewport, focus changes, a dialog
opens, camera gestures start, or brush/mode settings change. Hold-still events do
not create duplicate dabs. GUI controls occupy separate Qt widgets and cannot
paint. Changing meshes clears mesh-bound placements. Invalid mesh/project imports
preserve the active painting. There is no undo, redo or eraser.

The title's `*` and status bar track unsaved mesh/painting/settings changes. New,
Open, mesh replacement and Exit offer Save / Discard / Cancel. Clear has its own
confirmation. The status bar shows final primitive count, original placement count,
interaction/save state, limitations, and the most recent measured VTK render CPU
event duration. That timing is not synchronized GPU frame time or FPS.

## Brush and construction strategies

Size is the requested tangential standard deviation `su` in mesh world units.
`sv = size * aspect_ratio`; thickness is a dimensionless ratio times the smaller
requested tangent scale. Default size is 2.5% of mesh bounding-box diagonal,
with a size control range of 0.1%–10%. Colour is RGB in [0,1], peak opacity is
independent of size, and default sampling density is 2. Adaptation supports
minimum tangent scale `1e-5 * diagonal` and maximum `0.1 * diagonal`.

| Construction strategy | Stored final representation |
| --- | --- |
| Fixed orientation | Global identity orientation, original requested dimensions |
| Surface aligned | Interpolated-normal tangent frame, original requested dimensions |
| Curvature adaptive | Principal frame, independent constrained tangent dimensions |
| Curvature adaptive subdivision | Bounded child group with local principal frames and constrained dimensions |

The strategy selector and adaptation/subdivision checkboxes describe the same
construction choice. Inactive curvature/budget controls are disabled. Default
limits are **16 children** and **depth 4**, with hard configurable ceilings of
64 children and depth 8. The application initializes tolerance to 0.2% of the
mesh diagonal. Lower tolerance can require more children than these limits allow.

**Rebuild existing from original placements** explicitly replaces final primitives
using the selected strategy and each original placement's saved dimensions,
colour, opacity and adaptation settings. Current brush/tolerance edits apply to
new placements. Fixed/aligned/adaptive rebuilds use identical original centres;
subdivision changes final counts and child centres. The `a` display comparison
changes rendered orientation only; saving/exporting still uses stored mathematical
primitives. Rebuild is the operation for changing the mathematical strategy.

## Curvature mathematics and approximations

A NumPy-only estimator fits the symmetric shape operator `S = -dn` from local
vertex-normal differences and projected edge displacements. It uses the one-ring,
extending to two rings for small neighbourhoods, rejecting rank-deficient,
ill-conditioned, opposing-normal and high-residual fits. With outward normals,
a sphere of radius `r` has signed curvatures `-1/r`. These are smooth local
estimates; sharp creases and noisy/non-manifold features are not smooth surfaces.

World-space symmetric tensors are cached per vertex. At a hit, barycentric tensor
interpolation is projected into the local tangent plane and eigendecomposed.
Principal eigenvectors are never directly interpolated. Nearly equal eigenvalues
(within 1% relative separation, or absolute `1e-12`) are replaced by their mean
with a deterministic arbitrary tangent frame. Other directions have deterministic
signs and a right-handed frame `R=[d1,d2,n]`.

For requested tangent standard deviations and local principal curvatures:

```text
max_scale_i = sqrt(2 * delta / abs(kappa_i)) / 3
s_i = min(requested_s_i, max_scale_i)
rectangular_error = 4.5 * (abs(kappa_1)*su**2 + abs(kappa_2)*sv**2)
```

Zero curvature imposes no curvature cap. Both tangents are reduced further when
the rectangular estimate exceeds `delta`; saddle curvatures cannot cancel.
Normal thickness is capped at 10% of the smaller effective tangent. A scale-floor
violation is recorded as unsatisfied tolerance. Unavailable curvature uses a safe
arbitrary tangent frame and explicitly records that error is unknown. These are
local quadratic estimates, **not global geometric error guarantees**.

Subdivision splits the largest curvature-weighted error contribution first.
A child scales that tangent by 0.7 and offsets by ±0.9 of its parent's requested
standard deviation. Since `0.9 + 3*0.7 = 3`, nominal outer support is retained
before projection/adaptation, with overlapping child profiles. Dimensions are
transported through a tangent variance tensor into each child's principal frame.

Child projection intersects a parent-normal line with a bounded, edge-connected
local mesh neighbourhood. A cached static locator prunes candidates, and bounded
Dijkstra traversal cannot cross ambiguous non-manifold edges or opposing faces.
Multiple separated intersections and invalid projections are rejected. Projection
failure keeps the constrained candidate. Child count/depth exhaustion keeps valid
constrained leaves and records incomplete footprint coverage. The unsplit original
parent is never rendered alongside children.

Child opacity uses the original Gaussian envelope converted to optical depth,
normalized by overlapping child basis functions at child centres. This reduces
unintended opacity accumulation but does not exactly preserve the original image
or Gaussian distribution. Tight tolerances and small budgets can leave substantial
coverage gaps, including near the requested centre; smaller requested sizes or
larger budgets may be needed. Low estimated error alone does not imply good coverage.

Without subdivision, stroke spacing uses the effective ellipse radius along brush
motion divided by sampling density. With subdivision it uses connected 1.5-sigma
child interval coverage through the original centre, capped by requested extent;
central gaps use a conservative individual extent. Child count does not itself
multiply stroke density. Surface hits are re-picked along at-most-one-pixel screen
segments, refined in world distance; centres are never interpolated off the mesh.
Misses, connected-region changes, opposing normals, large and mostly normal jumps
break continuity. Chord spacing is approximate, not geodesic. Folded/subpixel
occlusions and sparse input remain limitations.

## Native projects and Gaussian export

The desktop now defaults to **`.gpaint` version 2**, a ZIP64 container with a JSON
manifest and typed float64 numerical arrays. It preserves all data listed below,
including original requests, child ranges and stable identifiers. IO streams in
bounded chunks; one million complete placements passed an exact round trip.
**`.npz`** is the default complete Gaussian export, with orientation/scales and
metadata sufficient to reconstruct covariance. There is no pickle. Legacy JSON
remains supported. See [format/limit details](docs/PRODUCTION_RENDERER.md).

**Native `.gpaint.json`**, format `gaussianpaintbrush-project`, version 1:

- Embedded prepared vertices and triangle indices; the original mesh file is not needed.
- Ordered placement groups with original requested Gaussian, construction strategy,
  adaptation settings, final immutable primitives and limitation messages.
- Centres, orientations, tangent/normal standard deviations, RGB, opacity, triangle
  IDs, barycentric weights, reference normals, curvature values/reliability and group IDs.
- Current brush, adaptation, construction, visibility and display-comparison settings.
- Camera pose, projection, parallel scale and view angle.

Orientation and scales are authoritative; covariance is derived. Loading preserves
final primitives without regenerating them. JSON float64 values round-trip within
`rtol=atol=1e-12` in deterministic tests. Loading validates all data and prepares
new render resources before replacing active work. Saves write/fsync a sibling
temporary file and atomically replace the destination; filesystem/hardware crash
durability beyond that is not guaranteed. No pickle, executable serialization,
actors or GUI objects are stored.

**Gaussian-only JSON export**, format `gaussianpaintbrush-gaussians`, version 1,
contains actual final primitives, including children, independently of native
saving. Every record includes `centre`, `orientation`, `scales`, derived
`covariance`, `colour`, `opacity` and `group_id`. Metadata explains:

- Right-handed mesh world coordinates, unchanged mesh units.
- Column frame convention: `x_world = centre + R @ x_local`.
- Positive standard deviations, with `Sigma = R @ diag(scales**2) @ R.T`.
- RGB display values in [0,1] without colour-space conversion; peak alpha in [0,1].
- Gaussian count. This custom format is **not standard 3DGS interchange**.

## Rendering and measured performance

The default is the integrated OpenGL renderer described in
[docs/PRODUCTION_RENDERER.md](docs/PRODUCTION_RENDERER.md), with GPU-generated
quads, analytic opacity, GPU ordering, shared mesh depth and persistent compact
buffers. Authoritative float64 data is separate from float32 rendering data.
Normal thickness is retained mathematically and not visualized by planar surfels.

**The rest of this section records the historical legacy renderer**, available
through `--renderer legacy`; it is not the current default. R1's isolated
prototype uses 64-byte surfel records plus four-byte ordering indices instead of
40,540 bytes per primitive of dense CPU geometry. Its three-million benchmark
submits all instances without opacity/size culling; per-primitive visibility counts
are not instrumented. No native million-Gaussian round trip has been verified.

Each Gaussian retains a finite, positive-definite 3D covariance but is visualized
as an oriented planar 25×25 grid spanning rectangular ±3 standard deviations.
RGBA samples use Gaussian falloff; VTK interpolates between them. All patches
share one non-pickable actor and growing NumPy/VTK buffers. They are not
camera-facing sprites. Normal thickness is not directly visualized.

A rendering-only `0.02 * min(su,sv)` normal bias leaves stored centres/covariances
unchanged. Mesh depth can occlude patches. Standard translucent compositing is
approximate; edge-on visibility, curved-surface clipping and transparency ordering
remain limitations. Prepared geometry is static and has no actor transforms.

Profiling identified repeated VTK connectivity exports and per-triangle projection
work. Prepared connectivity, manifold adjacency/costs, curvature tensors, scaled
triangle bases and a static locator are now cached. Projection is batched;
Gaussian geometry/RGBA generation is vectorized in bounded 128-sample chunks with
cached normalized falloff. Placement groups insert collectively; Qt render
requests coalesce within one event-loop turn. No valid samples are dropped.

[Recorded measurements](docs/performance.json) on Windows 11, Python 3.12.10,
AMD Radeon 610M, 800×600 and 1,000 deterministic sphere samples:

| Measurement | Result |
| --- | --- |
| Original geometry-generator median, 5 repeats | 45.1 ms |
| Vectorized generator, same buffers/output | 30.0 ms |
| Full batch insertion, one observation | 40.2 ms |
| Alignment update median | 25.7 ms |
| Mesh preparation including new curvature caches | 680.8 ms |
| 16-child placement median | 51.8 ms |

These are targeted observations, not sustained FPS or a practical count limit.
The 16-child example records incomplete coverage. Memory/draw work still grows
by 625 vertices/576 quads per primitive; transparency and fine sampling can slow
interaction. Native JSON can become large. Reproduce with:

```powershell
uv run python tools/benchmark.py --output docs/performance.json
```

## Verification and manual acceptance

The A–F baseline had **159 passing tests** and ended with **205 passing tests**;
its changed-file report is [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).
The rendering R1 baseline was **205 passed** and ended with **214 passed**.
The integrated implementation's last full suite is **264 passed in 53.16 s**;
the subsequent save-limit guard and regression test passed the 15-test binary
suite. The complete 265-test suite was not rerun after that final small change.
See the current report for exact verification boundaries. R1's nine tests verify compact
rendering attributes and actual GPU pixels, depth, alpha, perspective, buffer
growth, resource release and Qt embedding/resize. PyOpenGL is now required for the
default renderer. All original tests remain. A–F tests cover signed curvature/directions,
rectangular adaptation, scale floors, child projection/limits/opacity/provenance,
directional/group sampling, persistence/export and transactional load safety,
explicit rebuilds, Qt controls/focus/shortcuts/save guards and render coalescing.

Numerical-only checks do not import VTK/PyVista:

```powershell
uv run python -m pytest tests/test_geometry.py tests/test_gaussian.py tests/test_painting.py tests/test_curvature.py
```

Scripted Qt and offscreen framebuffer tests do not certify physical desktop input.
Manual acceptance still required:

1. Exercise camera orbit/pan/zoom, clicks, slow/fast painting, stationary holds,
   pointer exit/re-entry and focus changes on sphere, torus and a complex local mesh.
2. Change every brush/curvature control and colour dialog; confirm old primitives
   remain unchanged and disabled controls follow strategy. Try tight tolerances,
   budget limits and unavailable curvature; inspect both error and coverage.
3. Paint with the mesh hidden; compare all four strategies with fixed cameras.
   Inspect transparency, clipping and driver-specific depth flicker.
4. Exercise native New/Open/Save/Save As/Import/Export/Exit dialogs, overwrite,
   Save/Discard/Cancel, invalid files and permission errors with important work saved.
5. Resize at multiple Windows scaling settings and inspect sidebar scrolling.
   Test sustained high-count responsiveness and large-mesh preprocessing/loading.

Sharp-feature estimation, mesh repair, guaranteed outward normals, animated mesh
binding, Linux validation, undo/redo, erasing and full coverage metrics remain
unimplemented. The integrated implementation now provides GPU ordering, context
lifecycle handling, synchronized benchmarks and scalable storage/persistence.
The target RTX renderer benchmarks and physical desktop acceptance remain
outstanding. The evaluation smoke tests exercised the production renderer
offscreen on an RTX 4060 Ti.

## Experimental evaluation

Run an offline comparison of all four construction strategies or evaluate a
saved native project. Each run writes the configuration, summary CSV, detailed
JSON, and PNG/PDF figures. The CPU metrics measure surface coverage and
sampled distances to the actual reference triangles. The optional GPU pass
measures multi-view silhouette IoU.

```powershell
uv run python -m gaussianpaintbrush.evaluation synthetic --output results/smoke --datasets plane sphere --resolution 24 --budgets 24 --evaluation-samples 1200
uv run python -m gaussianpaintbrush.evaluation project .\painted.gpaint --output results/painted
```

The [final evaluation guide](docs/FINAL_EVALUATION.md) documents the boundary
audit, optional curvature quantiles and sign strata, isolated subdivision,
five-seed repeatability, production-renderer silhouettes, and the completed
Stanford Bunny experiment. It includes the measured results, figure commands,
and the scope of the final evaluation. The original
methodology and full sweep are described in the [evaluation guide](docs/EVALUATION.md).

## Repository structure

- `geometry.py`, `gaussian.py`: pure numerical geometry and immutable Gaussian records.
- `evaluation/`: offline datasets, sampling, geometry metrics, GPU silhouette measurements and reporting.
- `curvature.py`: NumPy curvature tensors and adaptive scale constraints.
- `construction.py`: original requests, placement groups and bounded subdivision.
- `painting.py`: validated brush settings and spatial stroke sampler.
- `mesh.py`: preparation, cached geometry/connectivity/curvature, picking and local projection.
- `project.py`: validation, atomic native JSON and mathematical export.
- `renderer.py`: oriented opacity patches and reusable batched geometry buffers.
- `storage.py`: compact authoritative Gaussian and placement arrays.
- `gpu_renderer.py`, `gpu_shaders.py`, `gpu_sort.py`: primary GPU surfel backend.
- `project_binary.py`: streamed numerical projects and NPZ export.
- `app.py`: reusable state/interaction controller; standalone regression harness retained for original tests.
- `desktop.py`: normal application entry point's Qt shell and embedded viewport.
- `tests/`: numerical, persistence, rendering and scripted desktop checks.
- `tools/benchmark.py`, `docs/`: reproducible targeted benchmark and implementation report.
- `tools/probe_rendering.py`, `tools/investigate_renderer.py`, `tools/rendering_prototypes.py`:
  isolated R1 backend investigation, framebuffer experiments and scale benchmarks.

Package modules are under `src/gaussianpaintbrush/`. No commits or pushes are automatic.
