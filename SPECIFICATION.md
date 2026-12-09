# Surface-Aligned Gaussian Paintbrush — revised specification

COMP 5115 Geometry Processing. This revision supersedes the original Phase 1-only
execution scope. Milestones A–F below describe the implemented geometry/desktop
foundation. The active rendering task is governed by
[RENDERER_MIGRATION.md](RENDERER_MIGRATION.md), which takes precedence over older
rendering, storage and dependency constraints here. The separate experimental
evaluation framework is described below and in the
[evaluation guide](docs/EVALUATION.md).

The integrated rendering migration now uses compact OpenGL instanced planar
surfels by default, with GPU opacity/ordering/culling, incremental buffers, shared
mesh depth, float64 array-backed authoritative data and version 2 numerical
projects. Legacy rendering/JSON remain compatible. See the
[current implementation report](docs/PRODUCTION_RENDERER.md) and historical
[R1 architecture decision](docs/RENDERER_DECISION.md).
Ten-million-record rendering/storage and one-million-record native round trips
were actually tested. Physical desktop acceptance and target RTX performance
remain unverified: the active measured device is Radeon 610M. Target FPS remains
an objective, not a claimed result. Mathematical geometry algorithms are unchanged.

## Objectives and constraints

Paint mathematical, flattened Gaussian primitives onto an existing triangle mesh.
Demonstrate surface alignment, curvature adaptation, subdivision, and controlled
comparisons. SuGaR (Guédon and Lepetit, CVPR 2024) and 2D Gaussian Splatting
(Huang et al., SIGGRAPH 2024) motivate the geometry; this is not a reproduction of
those systems. No reconstruction from photographs, learned attributes, training,
neural rendering, differentiable rasterization, or full 3DGS/SuGaR optimization.

Priorities, in order: mathematical correctness, preservation of working features,
geometric fidelity, reliable persistence, responsiveness, usability,
maintainability, and visual presentation. Reuse the existing numerical geometry,
mesh picking and stroke sampler. Immutable Gaussian records and the batched VTK
renderer remain the current implementation; the rendering migration authorizes
their incremental replacement with scalable storage and a GPU backend.
Avoid an uncontrolled rewrite, unnecessary dependencies, and unrelated features.

Native Windows, PowerShell, Python 3.12, uv. pyproject.toml and uv.lock are the
authoritative dependency sources. Install justified packages with uv add; do not
create other environments or requirements.txt. Preserve these commands:

    uv run python -m gaussianpaintbrush
    uv run python -m pytest

NumPy numerical code should remain independent of PyVista/VTK where practical.
Use PySide6 and PyVistaQt.QtInteractor for the redesigned desktop shell after
checking compatibility. No browser UI, Electron, JavaScript framework, or server.
Do not commit or push automatically.

## Surface geometry and Gaussian mathematics

Use one world coordinate system, V: N×3 vertices and F: M×3 triangle indices.
Triangulate imported polygonal surfaces, compute consistent normalized vertex
normals without splitting vertices, and preserve prepared triangle IDs. Reject
invalid/degenerate triangles explicitly. Procedural sphere and torus must work
offline. Import supported local polygonal formats. Prepared meshes are static.

Pick the nearest valid mesh intersection, ignoring Gaussian/debug geometry. The
mesh remains available for picking when hidden. Misses must not create samples.
Validate barycentric coordinates w, sum(w)=1 and w>=0 within floating tolerance;
w @ triangle must reconstruct the hit. Normalize barycentric vertex-normal blends,
falling back to a valid face normal when necessary. Reject undefined normals.

Frame columns R=[u,v,n] must satisfy R.T @ R≈I, det(R)≈+1, and R[:,2]≈n.
A stable tangent basis may use the Cartesian axis least aligned with n.

Each Gaussian retains centre mu, proper orientation R, positive standard
deviations (su,sv,epsilon), RGB in [0,1], peak opacity in [0,1], triangle index,
barycentric coordinates, reference normal, curvature metadata when available,
and placement-group provenance. Copy/protect mathematical arrays. Covariance is
derived from one authoritative orientation and scales:

    mu = surface_hit
    Sigma = R @ diag(su**2, sv**2, epsilon**2) @ R.T
    G(x) = exp(-0.5 * (x-mu).T @ inverse(Sigma) @ (x-mu))
    alpha(qu,qv) = peak_opacity * exp(-0.5*((qu/su)**2+(qv/sv)**2))

Do not probability-normalize opacity. Covariance must be finite, symmetric and
positive definite. Normal thickness is user adjustable, positive, and much smaller
than both tangential scales; reduce thickness when adaptation shrinks tangents.
Use practical mesh-relative tangent minimum/maximum scales. Report when a minimum
scale prevents satisfying the requested tolerance.

## Principal curvature

Precompute and cache connectivity and per-vertex signed curvature tensors when a
mesh loads. Obtain kappa_1,kappa_2 and corresponding normalized tangent directions
d_1,d_2 at arbitrary barycentric hits. Scalar mean/Gaussian curvature alone is
insufficient. Use a documented defensible estimator: symmetric normal-difference
shape-operator fitting, corrected quadratic fitting (including nonzero gradient),
or an established discrete tensor method. Document sign convention.

Interpolate world-space tensors, project into the hit tangent plane, then solve
the local symmetric eigenproblem. Do not blend ambiguous eigenvectors. Use a
stable arbitrary tangent frame at nearly equal eigenvalues. Keep direction/value
correspondence and right handedness. Handle boundaries, small/rank-deficient
neighbourhoods, zero/negative curvature, saddles, noise, inconsistent normals,
non-manifold and disconnected meshes. Unreliable estimates require a finite,
documented fallback and an unavailable-quality flag. Smooth estimators do not
resolve sharp creases; never claim a bound there.

## Curvature-adaptive anisotropic scales

User requested tangential standard deviations may be independent. For deviation
tolerance delta>0 in mesh world units and finite support q=3:

    z(x,y) ≈ 0.5*(kappa_1*x**2 + kappa_2*y**2)
    error_i = 0.5*abs(kappa_i)*(q*s_i)**2
    max_scale_i = sqrt(2*delta/abs(kappa_i))/q
    effective_s_i = min(requested_s_i,max_scale_i)

Near-zero curvature should not unnecessarily constrain scales. The existing
renderer has rectangular support; additionally enforce the conservative estimate:

    error = 0.5*q**2*(abs(kappa_1)*su**2 + abs(kappa_2)*sv**2)

Reduce both tangents if necessary for the combined tolerance. Use absolute
curvatures on saddles, never cancellation. This is a local quadratic estimate,
not a guaranteed global surface error bound. Missing curvature must not be
reported as verified zero error. Never enlarge thickness to conceal error.

## Bounded directional subdivision

Subdivision is optional, independently controlled from adaptation. Evaluate each
requested placement before inserting rendering data. Trigger only when requested
error exceeds tolerance and constraints significantly reduce the footprint. Use
requested/allowed dimension ratios and error contributions to choose subdivision
primarily along the offending principal direction, or both when necessary.

Use deterministic bounded binary subdivision or an anisotropic grid. Document
child scale/offset/overlap heuristics and opacity policy. Children collectively
approximate the footprint, not exactly the original Gaussian distribution. Avoid
extreme opacity accumulation; alpha compositing is nonlinear. Preserve colour.

Each child must be projected onto a geometrically appropriate local mesh
neighbourhood using cached connectivity/acceleration, and must have its own
triangle, barycentrics, normal, principal frame/curvatures, scales, thickness and
covariance. Do not use the parent's tangent plane as the surface or blindly
inherit its frame. Resolve axis correspondence when transporting anisotropic
scales. Do not project to another component, opposite side of thin geometry, or
an ambiguous/unrelated folded surface. Reject invalid projections.

Generate a complete placement group before batch insertion. Successful children
replace the parent; never render both. Preserve the original request and group
identifier. A projection failure may fall back to a valid constrained parent.
Expose hard maximum children per request, maximum recursion depth if applicable,
and delta. Use conservative defaults; enforce limits before insertion. Record
coverage/tolerance limitations when budgets are exhausted, retaining valid
bounded output. No uncontrolled exponential generation.

## Sampling, construction, and comparison

Preserve clicks and continuous spatial stroke sampling, density control,
stationary duplicate prevention, mesh gaps/component discontinuities, and distinct
painting/navigation gestures. GUI and camera actions must not paint. End strokes
on focus loss, dialogs, mode/settings changes, mesh replacement and pointer exit.

Distinguish requested footprint, stroke spacing, effective tangent scales and
primitive count per group. Without subdivision use effective extent along brush
motion. With subdivision use collective group extent; consider coverage limits.
Do not independently multiply stroke density and child count without accounting
for their combined effect. Accepted centres must remain actual surface hits.

Preserve visibility modes MESH_ONLY, GAUSSIANS_ONLY, COMBINED without modifying
stored painting data. Support construction strategies:

- FIXED_ORIENTATION: global identity orientation, requested dimensions.
- SURFACE_ALIGNED: local normal frame, requested dimensions.
- CURVATURE_ADAPTIVE: principal frame, constrained dimensions, no subdivision.
- CURVATURE_ADAPTIVE_SUBDIVISION: principal frame and constrained children.

Settings affect future placements only. Preserve original requests for explicit,
reproducible rebuild/comparison operations; do not rebuild on every setting event.
Display-only orientation comparison must remain reversible and nondestructive.
Orientation/scale comparisons use identical original centres. Subdivision
comparisons explicitly allow different final counts and child centres.

## Rendering and performance

Preserve oriented Gaussian-opacity patches (not isotropic camera-facing sprites or
uniform-alpha shapes) and three-sigma support. The current renderer uses one
non-pickable batched actor; the selected GPU direction uses compact instanced
surfels without CPU tessellation, behind an independent backend interface.
Rendering depth bias must not change mathematical centres/covariance. Document
planar projection, mesh occlusion, finite support, transparency ordering, and
normal thickness visualization approximations. GPU opacity, visibility processing,
appropriate transparency ordering, incremental uploads and million-scale storage/
persistence must meet RENDERER_MIGRATION.md. This remains a known-mesh painting
application without a 3DGS training/reconstruction pipeline.

Profile before optimizing. Separate costs of preprocessing, picking, projection,
placement, geometry generation/buffer updates, rendering, transparency and GUI.
Prefer cached tensors/connectivity/locators, vectorization, shared/reusable buffers,
batch insertion and coalesced renders. Never rebuild per child or discard valid
samples for frame rate. Any preview quality must be identified. Record reproducible
before/after measurements with hardware, resolution and methodology where feasible;
never fabricate FPS, benchmarks or graphical verification.

## Native projects and mathematical export

Provide New, Open, Save, Save As, Import Mesh, Export Gaussians, and Exit via
conventional file dialogs. Track unsaved changes, and confirm before destructive
operations lose work. Validate loads completely before replacing active data;
failed loads preserve existing work. Handle invalid paths, permissions, corruption,
unsupported versions and numeric data. Use atomic/crash-resistant saves.

Use documented versioned portable JSON (.gpaint.json), containing embedded vertices
and triangles (independent of original mesh files), original placement requests,
final primitives, group relationships, all mathematical attributes and available
curvature metadata, brush/adaptation/representation settings and practical camera
state. Store orientation/scales authoritatively and derive covariance. Do not
serialize actors, GUI resources, pickle or executable objects. Restore exact stored
primitives/counts without regenerating under current defaults. Round trips must
preserve float64 attributes within documented tolerance.

Gaussian-only export is separate from project saving. Export actual final
primitives including children to documented machine-readable JSON or NPZ, with
centre[3], orientation[3,3], scales[3], covariance[3,3], colour[3] and opacity.
Metadata describes coordinates, world units, column rotation convention, standard
deviations, covariance convention, colour range, peak opacity and count. Verify
covariance consistency. Do not claim standard 3DGS compatibility or fabricate SH
coefficients. Visualization mesh export does not satisfy this requirement.

## Desktop interface

Conventional Qt main window: menu bar, compact toolbar with standard icons and
tooltips, large central embedded VTK viewport, scrollable/grouped sidebar and
status bar. Resizing must remain usable; remove obsolete viewport widgets once
replacement controls work. Restrained cohesive appearance, accessible contrast,
consistent spacing and legible typography take priority over decoration.

Menus: File operations above; Edit/Clear (undo/redo only if implemented);
View/three visibility modes and Reset camera; Tools/Paint, Navigate and strategy;
Help/Controls and About. Standard Ctrl+O/Ctrl+S shortcuts. Toolbar offers open or
import, save, export, paint/navigation and clear. No nonfunctional actions.

Brush group: size(s), normal thickness, standard colour picker, peak opacity,
sampling density, live numeric values and sliders where practical; label world
units versus dimensionless ratios. Curvature group: adaptation/subdivision
toggles, delta, maximum children/depth; disable inactive controls with explanatory
tooltips. Representation group: visibility, strategy and explicit comparison/
rebuild. Status: final count, original placement count, interaction mode, save
status, meaningful preprocessing/loading feedback; measured performance only.

Focus changes/dialogs must not leave strokes active. Controls/camera must not
paint; preserve mesh picking correctness and release rendering resources on close.

## Verification and execution milestones

Run the existing suite before edits and preserve tests. Add deterministic tests:

- Curvature: plane (0,0), sphere (magnitudes 1/r), cylinder (0,1/r), saddle
  (opposing signs), identifiable direction correspondence, orthonormal frames,
  interpolation, boundaries/degeneracy/unavailable fallback.
- Adaptation: flat preservation, monotonic curvature/tolerance effects,
  anisotropy, both axes, negative curvature, finite positive covariance,
  scale-floor limitation, thickness.
- Subdivision: unnecessary split prevention, directional/biaxial splits,
  child surface associations/local frames, deterministic results, hard count/depth,
  parent replacement, invalid projection fallback, disabled behaviour/counts.
- Sampling/state: effective directional spacing, group coverage, stationary
  suppression, painting/camera/visibility compatibility, immutable old samples.
- Persistence: empty/populated/subdivided round trips, mesh/settings restoration,
  covariance export, corrupted/version/nonfinite rejection, failed-load safety.
- GUI: controller tests where practical and graphical smoke tests where supported.
  Numerical tests alone do not certify physical desktop interaction.

Implement sequentially, retaining a working repository at each milestone:

A. Inspect baseline, run tests, revise scope, identify constraints, profile baseline.
B. Cached principal curvature, anisotropic adaptation, numerical tests.
C. Bounded subdivision/projection, curvature-aware sampling, batch insertion/tests.
D. Versioned saving/loading/export and persistence tests.
E. Qt shell, migrated/new controls, interaction verification.
F. Profile integration, address measured bottlenecks, full tests, documentation.

Do not advance with unresolved critical defects. If execution cannot reliably
complete all milestones, finish the current milestone and document exact remaining
work at a stable boundary. Preserve placement provenance for controlled
experimental comparisons. Alignment angular error uses
acos(clip(abs(dot(R[:,2],reference_normal)),0,1)); comparison to construction normals
verifies consistency rather than independently proving reconstruction quality.

## Experimental evaluation framework

The offline evaluation uses the production construction, persistence and
prepared meshes. It compares all four construction strategies on identical
original requests and independent area-uniform validation points. It supports
both equal original-placement budgets and approximately equal final Gaussian
counts. Saved native projects can be evaluated as stored and rebuilt from
their original requests.

Coverage is the sample fraction within at least one three-sigma tangent
ellipse that satisfies an independent plane-distance tolerance and an
orientation-invariant normal-angle tolerance. Distance and angular criteria
stay fixed during construction tolerance sweeps. Sampled geometric deviation
uses closest points on the actual triangle surface, with equal-Gaussian and
footprint-area weighting. Optional offscreen silhouette comparisons use the
production GPU renderer with shared, deterministic camera settings. Results
record coverage, sampled deviations, rendered silhouette IoU where available,
counts, wall times and provenance. Rendering throughput continues to use the
production benchmark tools.

The framework exports configurations, tabular and detailed results, and
PNG/PDF plots. It has passing regression tests and includes offline procedural
datasets and a local Stanford Bunny loader. Full experiments require the
configuration and local inputs documented in the [evaluation guide](docs/EVALUATION.md).

Update README with actual status, installation/launch/test commands, controls,
formats, architecture, methods, approximations, measured results, verified versus
manual checks, limitations and next milestone. Final report must identify changed
files, dependencies, methods/policies/fallbacks, baseline/final results and exact
remaining work. No final academic report or fabricated references/results.
