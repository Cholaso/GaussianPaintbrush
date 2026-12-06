# Integrated GPU renderer — current functional draft

The default application now uses the production GPU path. R2–R5 implementation,
scale benchmarks and automated integration checks are in place. This is a stable
functional draft; physical desktop acceptance and RTX-specific performance
validation remain outstanding. The session ended at the user's request.

## Run

```powershell
uv sync --locked
uv run python -m gaussianpaintbrush
```

Desktop OpenGL 4.3 is required. `--renderer legacy` selects the original
compatibility renderer, with a 1 GiB geometry allocation guard. PyOpenGL 3.1.10 is
now a runtime dependency. No CUDA, PyTorch or native compiler is required.

## Implemented architecture

- `storage.py`: authoritative float64 array records, amortized allocation, stable
  identifiers, bounded object adapters/change tracking, original requests, child
  ranges, settings and interned limitation messages. Geometry algorithms remain
  independent of OpenGL and unchanged by this migration.
- `renderer.py`: backend boundary and retained legacy implementation. The original
  renderer used 625 vertices/576 quads and 40,540 CPU geometry bytes per Gaussian.
- `gpu_renderer.py`, `gpu_shaders.py`: persistent GPU attributes, GPU-generated
  oriented quads, analytic opacity, conservative homogeneous frustum/near-plane
  tests, degenerate/zero-alpha rejection and indirect drawing. Optional size and
  opacity approximation thresholds default to zero. Culled records remain saved.
- `gpu_sort.py`: stable 32-bit GPU radix sort, eight four-bit passes, local bit-mask
  ranks and hierarchical exclusive scans. No CPU depth sort or order readback.
- The existing VTK opaque mesh, shared camera/depth, picking, Qt controls,
  strategies, subdivision and spatial painting remain operational. A discarded
  two-vertex VTK prop supplies conservative bounds and a callback in the
  translucent pass, before text overlays. GL state is restored afterward.
- Qt requests OpenGL 4.3 before native window creation. Resources initialize in
  the realized context and release before context destruction; CPU render caches
  allow reconstruction. Runtime upload failures retain mathematical placements
  and trigger complete resynchronization on the next insertion.

The mathematical frame uses columns `R=[u,v,n]` in world coordinates. Rendering
stores scaled tangent vectors, not quaternions. Four generated vertices cover
rectangular `[-3,3]^2` local standard deviations; perspective-correct fragment
coordinates evaluate `alpha=peak*exp(-dot(q,q)/2)`. Normal thickness remains in the
mathematical covariance/export but is not rendered by planar surfels. A small
render-only normal bias, `0.02*min(su,sv)`, preserves the previous mesh-depth policy.
Float64 local origins avoid loss from large global translations before float32
GPU conversion; mathematical data is never changed to fit the renderer.

GPU centre-depth ordering is an approximation for intersecting or long splats.
Back-to-front premultiplied alpha uses ONE / ONE_MINUS_SRC_ALPHA, with LEQUAL mesh
depth testing and Gaussian depth writes disabled. It is neither additive blending
nor exact per-pixel order-independent transparency. This is not 3DGS training or
reconstruction. The R1 [decision and rejected alternatives](RENDERER_DECISION.md)
remain historical evidence for choosing this architecture.

## Memory and incremental updates

Authoritative records use 242 bytes each, with another 242-byte original record
per placement, 15-byte placement settings and eight-byte range offsets. For one
primitive per placement this is 507 bytes/primitive plus the terminal offset,
before spare capacity and mesh caches. Subdivision shares each original request.
Only bounded recent immutable objects are cached, not millions of Python objects.

Derived attributes use 64 bytes/slot in a texture buffer. Order keys/IDs and radix
scratch bring the main GPU buffers to approximately 84.25 bytes/slot, plus small
scan/counter allocations. Capacity growth can double these allocations and copy
old attributes on the GPU. CPU render cache uses 64 bytes/slot. Camera changes
upload matrices/counters, not unchanged Gaussian attributes. Disjoint updates
upload dirty ranges; painting batches append collectively. Device buffer/dispatch
limits are queried and enforced.

## Persistence and export

The desktop now defaults to **`.gpaint` version 2**: ZIP64, a JSON manifest and
typed little-endian NPY arrays. It preserves embedded mesh, all Gaussian fields,
original placements, child relationships, stable IDs, settings, camera and
limitation messages. Data streams in bounded chunks; loading adopts array buffers
without another whole-collection copy. Saves flush/fsync a sibling temporary file
and replace the destination atomically. Failed loads preserve active work.

Current format limits are 8 GiB numerical payload and 16 MiB manifest; saves
preflight the same limits as loads. Object arrays/pickle, invalid layouts,
corrupted archives, unsupported versions and invalid mathematical/surface
associations are rejected. Existing v1 `.gpaint.json` import/save remains supported;
JSON writing now streams placement/export records. Large legacy JSON loading and
per-record conversion remain slower than the numerical format.

Default **`.npz` export** contains float64 centres, orientation matrices, linear
standard deviations, RGB, direct peak opacity, group IDs, stable IDs and UTF-8 JSON
metadata in a uint8 array. Covariance reconstructs as
`R @ diag(scales**2) @ R.T`. No SH coefficients, opacity logits or standard 3DGS
compatibility are claimed. JSON export remains available.

## Actual verification

- Baseline for this implementation: **214 passed**.
- Last complete suite: **264 passed in 53.16 s**.
- After adding save-limit preflight and its regression test: binary persistence
  suite **15 passed in 4.50 s**. The complete 265-test suite was not rerun after
  that final small change because the user requested session closure.
- Original tests are preserved. Added checks cover array fidelity/IDs, GPU radix
  correctness and stable ties, analytic/perspective pixels, partial mesh depth,
  clipping, edge-on surfels, torus geometry, large translations, text pass order,
  incremental growth/updates, resource deletion, Qt initialization/resize,
  transient upload recovery and binary corruption/atomic-write safety.
- A scripted [desktop capture](production-desktop.png) was inspected. It does not
  certify physical mouse interaction, every file dialog or all Windows DPI modes.

The [main benchmark](production-performance.json) uses real mesh-triangle and
barycentric associations, complete original placements, 1920×1080, three warm-up
frames, 60 static and 60 moving frames (+2 degrees azimuth/frame), and `glFinish`
completion timing. Two scenes cover distributed sphere samples and concentrated
overlap. All tested records were submitted, with zero frustum culls in these
timing scenes; this is not an invisible-storage or reduced-resolution benchmark.
Interactive statistics use asynchronous timing/counter queries. GPU draw time
excludes sorting/mesh; CPU submission time is not GPU time. Buffer accounting
excludes driver overhead. Offscreen driver VSync overrides are unknown.

**All measurements ran on Radeon 610M**, not RTX 5080. The [capability record](production-capabilities.json)
confirms AMD in both the standalone and Qt contexts. Representative medians:

| Distributed sphere count | Static ms | Moving ms |
| ---: | ---: | ---: |
| 10,000 | 1.87 | 2.36 |
| 100,000 | 3.79 | 5.62 |
| 500,000 | 24.59 | 32.07 |
| 1,000,000 | 51.85 | 69.56 |
| 3,000,000 | 156.91 | 208.32 |
| 5,000,000 | 259.50 | 361.97 |
| 10,000,000 stress, 12 frames | 524.81 | 738.47 |

The [10-million stress run](production-stress-10m.json) passed both scenes,
including growth/headroom appends. It maintained 5,070,000,008 bytes of complete
mathematical/placement arrays; observed working set before growth was about
7.17 GB and process-lifetime peak reached 9.77 GB. GPU buffers after doubling
capacity occupied about 1.685 GB. These results establish stability, not RTX FPS.

**One million complete placements** actually saved/reloaded with a matching
SHA-256 over all mathematical arrays, relationships, mesh and settings. Native
file: 507,162,261 bytes; save 2.60 s; load 3.25 s. Complete NPZ export:
168,002,652 bytes, 0.28 s, all attributes checked. The application opened the
project, rendered it and painted another valid placement. Its first paint after
reload took 319.6 ms including allocation growth; ordinary headroom renderer
appends were about 1–4 ms. Rendering and sorting add display latency. Large growth
events remain expensive; five-million renderer growth reached 892 ms.

The [radix microbenchmark](gpu-sort.json) verifies stable reference equality and
completed sorting around 12.24 ms at one million / 42.32 ms at three million,
compared with R1 CPU sorting around 88 / 302 ms. Overall frame targets are
reported separately: the Radeon does not meet the requested large-scene targets.

## Remaining release checks and bottlenecks

Verify the RTX context, rerun longer target-hardware benchmarks, and perform the
manual desktop checks in README. Windows per-app GPU preference must target the
**actual process executable**, reported by the probe; here it is the base
`Python312/python.exe`, not the virtual-environment redirector. No system GPU
preferences were changed. Target FPS is unverified until the GL device reports RTX.

Rendering remains sensitive to overdraw/bandwidth; the current radix pipeline
sorts all records, including rejected candidates, before drawing accepted ones.
It has no tiled early-transmittance exit. Large allocation growth and explicit
geometry rebuilds can stall. VTK depth peeling/weighted OIT are disabled; mixed
translucent meshes, FXAA, stereo/multiple viewports and Linux are not certified.
Geometry subdivision coverage limitations are unchanged and are not concealed by
rendering. No performance, manual acceptance or 10-million native round trip is
claimed beyond the measurements above.

Reproduce with `tools/benchmark_production.py`, `tools/benchmark_gpu_sort.py` and
`tools/probe_rendering.py --qt`. Changed implementation files are `storage.py`,
`gpu_renderer.py`, `gpu_shaders.py`, `gpu_sort.py`, `project_binary.py`, the
renderer/controller/desktop/project integration, pyproject.toml and uv.lock, with
focused tests and recorded JSON evidence. No commit or push was made.
