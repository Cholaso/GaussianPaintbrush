# R1 rendering architecture decision — 2026-12-06

Select **OpenGL 4.3+ instanced planar Gaussian surfels in VTK's existing context**
for continued development. Retain VTK/PyVistaQt for mesh rendering, camera and
picking. Use persistent compact buffers, GPU quad expansion, analytic fragment
opacity, shared fragment depth and ordered premultiplied alpha.

This is an R1 investigation and working isolated prototype. **The application
renderer has not been migrated.** Geometry, Qt embedding and rendering at three
million submitted primitives were demonstrated; target RTX performance and an
efficient GPU ordering implementation remain unresolved. Stop at this stable R1
boundary before replacing authoritative storage or the production renderer.
R2–R7 remain pending; the CPU sorter must not become the production scaling path.

## Environment and original implementation

Read AGENTS.md, SPECIFICATION.md, RENDERER_MIGRATION.md, README.md, dependency files,
renderer/controller/desktop/storage/persistence code and relevant tests.
SCOPE_REVISION.md is absent. The migration supersedes older requirements to retain
tessellated rendering. The user's initially untracked migration file is preserved.

[Installed capability probe](rendering-capabilities.json): Windows 11, Python
3.12.10, Ryzen 9 8940HX, 33,463,431,168 bytes physical RAM (about 12.6 GB free at
probe time), VTK 9.7.2, PyVista 0.49.3, PyVistaQt 0.14.1, PySide6 6.12.1 and NumPy
2.5.5. NVIDIA reports an RTX 5080 Laptop GPU, driver 621.24, 16,303 MiB total VRAM.
**The benchmark OpenGL context actually uses Radeon 610M**, OpenGL 4.6, driver
25.10.38.251128. NVIDIA availability does not prove a GL context uses it. No RTX
timings are claimed. Torch, gsplat and moderngl were absent; nvcc/cl were not on
PATH (their presence elsewhere was not investigated).

The original `renderer.py` uses **625 float64 vertices and 576 quads per Gaussian**,
with CPU-sampled uint8 RGBA. Points/colours/connectivity/offsets cost **40,540 bytes
per capacity slot**, plus an eight-byte terminal offset, excluding VTK/GPU copies
and temporaries. One million slots would require 40.54 GB in these CPU arrays
alone: an extrapolation, not an allocation test. CPU capacity doubles on growth,
but changed whole VTK arrays do not imply incremental GPU transfer.

The controller stores Python Gaussian objects and placement groups. Each Gaussian
owns four float64 arrays and other individually allocated metadata. Tracemalloc
observed approximately 1.08 KB/record at 10,000 records, excluding placements;
construction timing with tracemalloc includes its overhead. Covariance is derived.
Existing mesh caches, NumPy construction, subdivision and stroke logic remain.

Native v1 JSON constructs whole-project nested lists/dictionaries; loading builds
them plus immutable records and staged rendering resources. Export also builds a
complete record list. Million-scale storage/serialization therefore need R2/R5
work. No native format or persistence implementation changed in R1, and no
million-record save/load/export has been verified.

## Backend selection

| Candidate | Evidence | Disposition |
| --- | --- | --- |
| Installed vtkPointGaussianMapper | GPU anisotropic scales, wxyz rotation and Gaussian fragment falloff work. It projects 3D covariance and uses constant centre depth across each splat. Input mutation rebuilds buffers; mixed-colour overlap lacks per-primitive ordering. | Reject as primary planar renderer. A separately labelled volumetric mode could be reconsidered. |
| Custom OpenGL instanced surfels | Actual VTK-context/Qt framebuffer tests pass for perspective geometry, mesh depth and sorted alpha. Compact persistent buffers render three million primitives. | Select for continued development, with GPU ordering and ownership gates. |
| gsplat 3DGS | Efficient tiled GPU sorting/compositing, but volumetric covariance projection differs from planar intersections. | Does not preserve the preferred surface semantics. |
| gsplat 2DGS | Oriented ray-splat intersections and tiled ordering fit. Windows builds are documented; the CUDA stack, binary compatibility and mesh-depth interop are untested here. | Retain as alternative if GL ordering cannot meet budget. |

The [VTK API](https://vtk.org/doc/nightly/html/classvtkPointGaussianMapper.html)
alone is insufficient evidence. The [9.7.2 implementation](https://raw.githubusercontent.com/Kitware/VTK/v9.7.2/Rendering/OpenGL2/vtkOpenGLPointGaussianMapper.cxx)
selects covariance shaders and rebuilds buffers following input changes. Upstream
[vertex](https://raw.githubusercontent.com/Kitware/VTK/master/Rendering/OpenGL2/glsl/vtkPointGaussianVS.glsl)
and [geometry](https://raw.githubusercontent.com/Kitware/VTK/master/Rendering/OpenGL2/glsl/vtkPointGaussianGS.glsl)
shaders use a perspective Jacobian and centre NDC depth. These shader links track
upstream main; installed framebuffer experiments independently confirm the
relevant behavior. Fragment-opacity customization alone cannot supply the missing
oriented surface geometry. Emissive/additive mode defaults on and was explicitly
disabled for comparison. No external depth sorter was added to VTK.

[gsplat's API](https://docs.gsplat.studio/main/apis/rasterization.html) distinguishes
3D covariance projection from 2D ray-plane intersection and provides tile ordering.
Inputs use wxyz quaternions, linear scales and direct opacity. The high-level API
has no opaque mesh-depth input. One expected/median Gaussian depth cannot split
transparent layers correctly around a mesh; fragment-aware depth integration is
necessary. Persistent CUDA attributes could avoid repeated host transfer, but
frame-dependent tile scratch memory, output transfer and depth interop still need
measurement. With VTK on AMD and CUDA on NVIDIA, same-adapter interop is unproven.

[Windows installation](https://github.com/nerfstudio-project/gsplat/blob/main/docs/INSTALL_WIN.md)
offers version-specific binaries or MSVC/CUDA builds, including JIT compilation.
[Current package configuration](https://github.com/nerfstudio-project/gsplat/blob/main/setup.py)
allows Python 3.12 and requires PyTorch >=2.7. A matching Windows CPython 3.12 /
PyTorch / CUDA / Blackwell binary combination was **not verified**. Old CUDA 11.8
wheel examples are not proof of RTX compatibility. NVIDIA lists RTX 5080 under
[compute capability 12.0](https://developer.nvidia.com/cuda/gpus); binaries need
compatible cubin/PTX under its [Blackwell rules](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html).
gsplat is [Apache-2.0](https://github.com/nerfstudio-project/gsplat/blob/main/LICENSE);
bundled kernels/dependencies would also require notice review. No CUDA stack or
third-party rasterizer implementation was installed/copied.

## Prototype semantics and resource ownership

`tools/rendering_prototypes.py` is outside the production package. Its **64-byte**
derived float32 record consists of four vec4s: centre, `su*R[:,0]`, `sv*R[:,1]`,
RGB/peak alpha. Unused components are padding. The caller retains authoritative
float64 geometry. No quaternion conversion is needed for this tangent-basis
layout; R columns are local axes in world coordinates. VTK comparison quaternions
use active local-to-world **wxyz**. Normal thickness remains mathematical data and
is not drawn by the planar renderer.

Four GPU-generated vertices form two world-space triangles over **[-3,3]²** local
standard deviations. Perspective-correct interpolation of q evaluates
`opacity*exp(-dot(q,q)/2)` per fragment. Hardware near-plane/viewport clipping
preserves crossing quads; exactly edge-on surfels degenerate. There is no footprint
inflation, low-pass filter, rendering displacement or source-data modification.

LEQUAL depth testing uses the opaque VTK mesh's existing framebuffer depth.
Gaussian depth writes are disabled. Premultiplied RGB blends back-to-front using
ONE / ONE_MINUS_SRC_ALPHA. Stable **CPU centre-depth sorting** runs only after
camera/data changes and uploads indices, without reuploading attributes.
Centre ordering approximates intersecting/large splats; it is not exact per-pixel
ordering or order-independent transparency. There is no early-transmittance exit.

Append uploads only new records. Capacity growth copies old attributes on the
GPU; headroom append avoids that copy. Order storage adds **four bytes/slot**.
CPU centres support the diagnostic sorter. The prototype checks the device's
SSBO block limit (2,147,483,647 bytes here); production needs paging on devices
with smaller limits and separate budgets for sort/visibility scratch buffers.

The prototype draws on the renderer's EndEvent into its current framebuffer.
It restores program, VAO, generic/indexed SSBO bindings, blend state, depth
enable/function/mask and face culling. It neither owns nor reads back mesh depth.
Release is explicit, idempotent and precedes context destruction; changed contexts
are detected to prevent deletion of another context's object IDs. An initial Qt
experiment exposed context replacement during native widget realization;
initializing resources afterward fixed initialization/resize tests. Production
still requires lifecycle hooks and a deliberate render-pass boundary. Depth
peeling, FXAA, translucent meshes, multiple viewports/stereo, context recreation
and HUD pass ordering are not certified by this observer prototype.

## Framebuffer evidence

[Raw experiments](rendering-r1-semantics.json) use 201×201 pixels, black background,
no MSAA or approximate OIT. A black z=0 plane crosses a white anisotropic surfel
tilted 60 degrees about y:

| Measurement | Planar OpenGL | Installed VTK comparison |
| --- | --- | --- |
| Maximum isolated opacity error | 0.00186 | 0.00186 |
| Behind-plane / in-front sample | 0 / 0.4863 | 0.4863 / 0.4863 |
| Red/blue centre, expected (0.375,0,0.25) | (0.3765,0,0.2510) | (0.5020,0,0.1255), unsorted |
| Near-plane crossing lit pixels | 1,043 | 0 |
| Partially outside viewport lit pixels | 3,266 | 0 |
| Exactly edge-on lit pixels | 0 | 60 (normal thickness projected) |

VTK's centre-based frustum rejection loses the partial-viewport footprint. These
are results for the installed configuration, not every possible VTK customization.

![Oriented depth hides the left half](rendering-r1-images/planar-gl-mesh-crossing.png)
![Centre depth retains both halves](rendering-r1-images/vtk-anisotropic-mesh-crossing.png)

Nine focused tests cover source precision/tangential covariance, analytic alpha,
anisotropy, camera reversal, partial mesh occlusion, clipping, independent CPU
ray-plane references for perspective pixels (`atol=.004`), append-growth readback,
resource deletion and QtInteractor initialization/resize. These framebuffer tests
do not certify physical desktop input or a completed application migration.

## Measured costs and limits

Raw [baseline](rendering-r1-baseline.json), [scaling](rendering-r1-scale.json) and
[construction](rendering-r1-construction.json) results ran on **Radeon 610M**.
Rendering protocol: 1920×1080 offscreen, three warm-up frames, twelve static then
twelve moving frames, +2 degrees azimuth/frame. Perspective camera: (0,0,3), target
origin, 45-degree vertical view. `glFinish` completes every timed frame; the custom
GPU query surrounds only its draw after sorting. The legacy query spans VTK and
submission gaps and is labelled stream elapsed, not pure GPU execution. No
intentional VSync limiter; driver override unknown. These short R1 measurements
(including raw p95/p99) diagnose bottlenecks rather than establish sustained FPS.

Seed 5115 generates outward-oriented analytic sphere surfels with su=.004,
sv=.002, alpha=.65, roughly 2.61×1.30 pixels per standard deviation near the front.
The overlap scene concentrates centres on a spherical cap. Timing scenes omit the
mesh and submit both sphere sides, with no opacity/size culling. These analytic
sphere samples have no valid triangle associations and are not native projects.
Counts are actual submitted instances, while visible/culled counts remain null:
per-primitive fragment visibility is not instrumented. Nonblack framebuffer counts
are recorded outside timing; three-million scenes cover more than a million
pixels. No lower rendering resolution or invisible-storage shortcut was used.

| Renderer / scene | Count | Static median ms | Moving median ms |
| --- | ---: | ---: | ---: |
| Legacy / sphere | 1,000 | 1.45 | 1.45 |
| Prototype / sphere | 1,000 | 1.49 | 1.58 |
| Legacy / sphere | 10,000 | 25.05 | 25.20 |
| Prototype / sphere | 10,000 | 1.96 | 2.57 |
| Legacy / overlap | 10,000 | 30.79 | 30.61 |
| Prototype / overlap | 10,000 | 2.43 | 3.15 |
| Prototype / sphere | 100,000 | 4.16 | 12.50 |
| Prototype / sphere | 500,000 | 17.32 | 59.62 |
| Prototype / sphere | 1,000,000 | 56.37 | 146.69 |
| Prototype / overlap | 1,000,000 | 100.68 | 185.61 |
| Prototype / sphere | 3,000,000 | 153.37 | 459.56 |
| Prototype / overlap | 3,000,000 | 289.16 | 580.06 |

Legacy CPU insertion took 34.16 ms / 329.60 ms at 1,000 / 10,000 sphere records.
Its 10,000-slot CPU geometry occupies 405,400,008 bytes. A 512 MiB initial geometry
budget guards larger legacy runs; the subsequent append doubles capacity to
20,000 slots (810,800,008 bytes). Million-patch allocation was not attempted.
Legacy transparency differs from the sorted prototype, so this is not a complete
quality-matched comparison.

Prototype GPU buffer requests are **68 MB at one million / 204 MB at three
million**, before spare capacity/scratch/driver overhead. These are allocation
size accounting, not measured driver VRAM or total process memory. Growth doubles
capacity and temporarily retains old buffers. Sphere initial completed upload:
32.49 / 91.56 ms. Appending 1,000 transfers **64,000 attribute bytes**: growth took
19.83 / 56.19 ms; subsequent headroom append took 1.24 / 0.45 ms. Sorting adds a
separate index upload and drawing cost, recorded in first-frame-after-append
latency. Camera movement spent **87.88 / 302.18 ms in CPU sorting**, compared to
54.02 / 149.16 ms in the draw. CPU sorting alone exceeds the 60/30 FPS budgets.

Unchanged construction profiling at 1,000 samples: mesh preparation 572.4 ms,
vectorized dense generation 23.94 ms, insertion 34.92 ms, alignment rewrite
20.81 ms, 16-child placement 42.53 ms. The latter records limited footprint
coverage; rendering changes do not repair that separate geometry issue.

Verified benchmark maximum: **3,000,000 rendered prototype primitives**, plus two
subsequent 1,000-record append checks. This establishes neither complete
million-record authoritative storage/persistence nor application paint throughput.
Five/ten-million runs, long-duration testing, process-memory/VRAM telemetry and
save/load measurements are deferred behind the ordering/device gates.

## Exact next work and stable boundary

1. Verify an RTX-owned VTK **and Qt** context, then repeat semantic/performance
   probes. Windows offers per-app GPU preferences under System > Display >
   Graphics ([Microsoft](https://support.microsoft.com/en-us/windows/hardware/display-graphics/optimizations-for-windowed-games-in-windows-11)).
   Assign the Python executable used by uv, restart, and verify the GL renderer;
   nvidia-smi alone is insufficient. No machine preferences changed during R1.
2. Prototype GPU culling/compaction and GPU ordering in the same context, with
   measured parallel sorting, bounded scratch memory and indirect drawing. Keep
   centre-order limitations explicit. If maintainable GL ordering misses budget,
   reconsider gsplat 2DGS together with a concrete opaque-mesh-depth prototype.
3. R2: authoritative float64 array storage, stable IDs, all original provenance,
   batch mutations/change tracking and backend contract. Retain immutable records
   as construction/interchange adapters; avoid per-row objects in rendering paths.
4. R3: persistent buffers, culling, ordering, update/removal/replacement/clear and
   lifecycle/error handling. Small semantic scenes must pass before activation.
5. R4: deliberate render-pass integration, context lifecycle, visibility/camera,
   picking, coalesced painting, comparisons and staged failed-load safety. Verify
   HUD/AA behavior and physical desktop interaction.
6. R5: versioned numerical container/binary export preserving float64 mathematics,
   all provenance and v1 import; chunk/stream without pickle. Actually round-trip
   one million complete records before claiming persistence support.
7. R6/R7: sustained tests at all prescribed counts/scenes, 5–10 million where
   feasible, GPU/process memory, cleanup and save/load/export costs; complete
   automated/manual verification and report targets actually achieved.

## Reproduction and verification

Only **optional PyOpenGL 3.1.10** was added using uv, under `gpu-prototype` in
pyproject.toml/uv.lock. Normal application imports do not require it. No CUDA,
PyTorch or native compilation dependency was introduced.

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.uv-cache'
uv sync --locked --extra gpu-prototype
uv run --extra gpu-prototype python tools/probe_rendering.py --output docs/rendering-capabilities.json
uv run --extra gpu-prototype python tools/investigate_renderer.py --counts --images docs/rendering-r1-images --output docs/rendering-r1-semantics.json
uv run --extra gpu-prototype python tools/investigate_renderer.py --counts 1000 10000 --frames 12 --output docs/rendering-r1-baseline.json
uv run --extra gpu-prototype python tools/investigate_renderer.py --counts 100000 500000 1000000 3000000 --backends planar-gl --frames 12 --output docs/rendering-r1-scale.json
uv run python tools/benchmark.py --output docs/rendering-r1-construction.json
uv run --extra gpu-prototype python -m pytest --basetemp .test-tmp/r1-verification
uv run python -m gaussianpaintbrush
```

Increase --frames for sustained evaluation. Larger counts and an explicit legacy
CPU-buffer budget are supported. Existing launch/test commands are preserved.
Baseline: **205 passed**. Final with prototype extra: **214 passed in 37.43 s**,
including all original tests and nine new investigation tests. Without the extra,
GPU-specific tests explicitly skip; the numerical packing test still runs.

Changed: three investigation tools, one test module, decision/JSON/PNG evidence,
README.md, SPECIFICATION.md, pyproject.toml and uv.lock. Production geometry,
renderer, controller, desktop and persistence source modules are unchanged.
