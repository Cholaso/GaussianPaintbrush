# TASK: High-Performance GPU Gaussian Rendering Architecture Migration

## 1. Repository Context

Project: GaussianPaintbrush.

Read AGENTS.md, SPECIFICATION.md, SCOPE_REVISION.md if present, README.md, pyproject.toml, and the relevant existing source code and tests.

The repository currently implements an interactive desktop Gaussian surface painting application using Python, NumPy, PyVista, VTK, and a Qt-based interface.

Existing functionality includes:

- Triangle mesh loading and visualization.
- Surface picking.
- Barycentric coordinates.
- Interpolated surface normals.
- Surface-aligned Gaussian construction.
- Principal curvature estimation.
- Curvature-adaptive anisotropic scaling.
- Curvature-driven Gaussian subdivision.
- Continuous surface painting.
- Multiple construction strategies.
- Representation visibility controls.
- Project saving and loading.
- Gaussian export.
- Desktop GUI.

Inspect the actual implementation and verify the current repository state before making changes.

The current rendering architecture has significant scalability limitations. Previous inspection indicated that each Gaussian is represented by a densely tessellated planar patch, approximately 25 × 25 vertices per Gaussian. Verify this against the current code.

The developer requires a rendering architecture substantially closer to modern Gaussian Splatting implementations, capable of maintaining and interactively rendering millions of Gaussian primitives.

This is a dedicated rendering and scalability task.

## 2. Primary Objective

Replace the existing tessellated Gaussian rendering architecture with a compact, GPU-accelerated Gaussian rendering pipeline.

The resulting application must:

- Maintain millions of mathematical Gaussian primitives.
- Render large Gaussian collections interactively.
- Evaluate Gaussian opacity on the GPU.
- Preserve anisotropic Gaussian dimensions.
- Preserve surface-aligned orientation.
- Preserve curvature-adaptive geometry.
- Support efficient incremental painting updates.
- Preserve existing mesh visualization and interaction.
- Preserve existing project persistence and export functionality.
- Preserve the existing Qt interface wherever possible.

The Gaussian mathematical representation must be authoritative.

Rendering resources must be derived from mathematical Gaussian data rather than acting as the authoritative representation.

Do not merely reduce the existing tessellation resolution and describe the result as a modern Gaussian Splatting renderer.

## 3. Target Hardware and Environment

Primary development hardware:

- NVIDIA GeForce RTX 5080 Laptop GPU.
- 16 GB GPU memory.
- AMD Ryzen 9 8940HX.
- 32 GB system memory.
- Windows 11.
- Python 3.12.
- uv dependency management.

The primary target is native Windows desktop execution.

Preserve the existing application entry point:

    uv run python -m gaussianpaintbrush

Preserve the existing test workflow:

    uv run python -m pytest

Linux compatibility is desirable where practical.

Do not introduce web-based interfaces.

Additional GPU-related dependencies are now permitted when technically justified.

The previous restriction against CUDA-specific dependencies may be reconsidered for an optional accelerated rendering backend, but do not introduce CUDA, PyTorch, or native compilation requirements unnecessarily.

## 4. Architectural Requirements

Separate the application into logically independent layers:

1. Mathematical Gaussian storage.
2. Geometry processing and Gaussian construction.
3. Gaussian rendering backend.
4. Mesh rendering and picking.
5. Application controller.
6. Qt user interface.
7. Persistence and export.

Preserve existing implementations wherever their architecture remains appropriate.

Introduce a clear rendering backend interface.

The backend should support operations equivalent to:

    initialize()
    replace_gaussians(data)
    append_gaussians(data)
    update_gaussians(indices, data)
    remove_gaussians(indices)
    clear()
    set_camera(camera)
    set_mesh_visibility(visible)
    set_gaussian_visibility(visible)
    render()
    get_statistics()
    release_resources()

These method names are advisory. Adapt them to the actual repository architecture.

Avoid unnecessary abstraction beyond what is required to decouple Gaussian rendering from application logic.

The rendering backend must not need to reconstruct Gaussian mathematical parameters from rendered polygon geometry.

## 5. Backend Investigation

Before implementing the new renderer, investigate and compare feasible rendering backends.

### Candidate A: VTK Anisotropic Gaussian Mapper

Investigate the installed version of vtkPointGaussianMapper.

Relevant functionality may include:

- Anisotropic Gaussian rendering.
- Per-point scale arrays.
- Per-point rotation arrays.
- Per-point opacity.
- Per-point colour.
- Custom splat shader code.
- GPU-based rendering.

Verify the actual API and implementation available in the installed VTK version.

Determine whether it correctly supports:

- World-space anisotropic orientation.
- Flattened surface-aligned Gaussians.
- Gaussian opacity evaluation.
- Appropriate transparency compositing.
- Mesh occlusion.
- Incremental updates.
- Large Gaussian collections.

Do not assume that a Gaussian mapper satisfies the required semantics merely because its API exposes Gaussian rendering.

Specifically investigate whether its projection and depth behaviour are compatible with the intended surface representation.

### Candidate B: Custom OpenGL Gaussian Renderer

Investigate a compact GPU renderer using OpenGL, integrated with the existing Qt desktop application.

Possible techniques include:

- Instanced rendering.
- Shader storage buffer objects.
- GPU-resident Gaussian parameter arrays.
- Vertex shader transformation.
- Fragment shader Gaussian evaluation.
- GPU compute shaders.
- Visibility culling.
- GPU depth sorting.
- Indirect drawing.

Use existing Qt/OpenGL integration where appropriate.

Avoid CPU-side expansion of Gaussians into dense polygon meshes.

If integrating with VTK's OpenGL context, ensure graphics resource ownership and context state are handled correctly.

### Candidate C: Dedicated Gaussian Rasterization Backend

Investigate existing accelerated Gaussian rendering libraries, including gsplat.

Consider both volumetric 3DGS rasterization and oriented planar 2DGS rasterization.

Relevant documentation:

    https://docs.gsplat.studio/

    https://vtk.org/doc/nightly/html/classvtkPointGaussianMapper.html

Determine:

- Windows installation compatibility.
- Python version compatibility.
- GPU architecture compatibility.
- Runtime dependencies.
- Camera integration.
- Mesh depth compositing.
- Data transfer overhead.
- GPU memory requirements.
- Incremental rendering feasibility.
- Performance potential.
- Licensing requirements.

Do not assume a dedicated rasterizer can be integrated simply by passing the Gaussian collection to its rendering function.

Mesh and Gaussian rendering must share consistent camera and occlusion semantics.

### 5.1 Backend Selection

Select the backend that offers the best combination of:

1. Geometric correctness.
2. Million-Gaussian scalability.
3. Integration reliability.
4. GPU efficiency.
5. Maintainability.
6. Dependency complexity.

Produce a concise technical decision document explaining the selected approach and rejected alternatives.

If necessary, implement small isolated backend prototypes before selecting an architecture.

Do not spend excessive effort optimizing a backend that cannot satisfy the required rendering semantics.

Do not automatically select a custom CUDA implementation when an existing suitable renderer is available.

## 6. Mathematical Gaussian Representation

Preserve the existing mathematical model:

    mu: Gaussian centre

    R: orthonormal orientation matrix

    s1: first tangential standard deviation

    s2: second tangential standard deviation

    epsilon: normal standard deviation

    colour: RGB

    opacity: peak opacity

    Sigma = R @ diag(s1**2, s2**2, epsilon**2) @ R.T

Preserve:

- Triangle associations.
- Barycentric coordinates.
- Reference surface normals.
- Principal curvature metadata.
- Original requested placement information.
- Subdivision relationships.
- Construction strategy information.

Do not modify mathematical Gaussian parameters solely to simplify rendering.

The renderer may derive a compact GPU representation using:

- Centre.
- Quaternion or tangent basis.
- Scale parameters.
- Colour.
- Opacity.

A complete covariance matrix does not need to be stored redundantly when it can be reconstructed efficiently.

If quaternion conversion is used, explicitly document the component ordering and rotation convention.

The GPU representation must preserve the effective orientation and dimensions of each Gaussian.

## 7. Scalable CPU-Side Storage

Investigate whether the existing application stores large Gaussian collections as Python objects containing numerous individually allocated NumPy arrays.

If this representation creates unacceptable memory or computational overhead at million-Gaussian counts, introduce scalable array-backed storage.

Prefer contiguous NumPy arrays or another appropriate packed numerical representation.

Suggested logical arrays:

    centres: float32[N, 3]

    orientations: float32[N, 4]

    scales: float32[N, 3]

    colours: float32[N, 3]

    opacities: float32[N]

    triangle_indices: integer[N]

    barycentric_coordinates: float32[N, 3]

    placement_ids: integer[N]

Additional metadata may be stored in appropriate separate arrays.

The primary rendering attributes should require approximately tens of bytes per Gaussian rather than kilobytes of polygon geometry.

A straightforward representation containing 14 float32 rendering attributes requires 56 bytes per Gaussian before alignment and additional metadata.

Use appropriate numerical precision for mathematical construction.

Do not unnecessarily reduce the precision of existing authoritative geometry processing data.

Distinguish authoritative storage precision from GPU rendering precision.

### 7.1 Collection Growth

Support efficient incremental collection growth.

Use capacity-managed arrays, chunked storage, or equivalent amortized allocation techniques.

Avoid repeatedly concatenating or copying the entire Gaussian collection for each individual placement.

Avoid creating millions of Python objects in rendering-critical paths.

Maintain stable identifiers and placement relationships where required.

The collection must support:

- Batch insertion.
- Incremental updates.
- Clearing.
- Representation reconstruction.
- Serialization.
- Export.

Performance optimizations must not silently discard mathematical Gaussian data.

## 8. GPU-Resident Representation

Maintain compact Gaussian rendering attributes in GPU-accessible buffers.

Prefer persistent GPU resources.

Do not recreate the complete GPU representation after every mouse event.

Do not upload all Gaussian data again when only a small number of Gaussians have been added.

Use:

- Incremental buffer updates.
- Capacity-managed GPU allocation.
- Batched uploads.
- Dirty ranges or equivalent change tracking.
- Efficient resource reuse.

When subdivision produces multiple children, upload the resulting batch collectively.

Camera movement must not require re-uploading unchanged Gaussian attributes.

Camera-dependent projection and sorting should be performed using appropriate GPU or otherwise efficiently implemented processing.

Avoid unnecessary GPU-to-CPU readback during interactive rendering.

## 9. Gaussian Rendering Semantics

The existing project constructs surface-aligned, flattened anisotropic Gaussian primitives.

Preserve this geometric intent.

The application is conceptually closer to oriented Gaussian surfel rendering than an arbitrary volumetric radiance field.

Do not replace the existing representation with isotropic camera-facing point sprites.

Camera-facing bounding geometry is acceptable only if the actual projected Gaussian contribution correctly incorporates the mathematical world-space orientation and anisotropic covariance, or evaluates the intended oriented surfel intersection.

### 9.1 Preferred Surface Rendering Semantics

For a Gaussian with tangent directions d1 and d2:

    x(u, v) = mu + u*d1 + v*d2

    G(u, v) =
        exp(-0.5 * ((u/s1)**2 + (v/s2)**2))

    alpha(u, v) = opacity * G(u, v)

Evaluate Gaussian opacity on the GPU.

Do not approximate the function through densely tessellated vertex-opacity interpolation.

One acceptable implementation is an oriented instanced quad with normalized local tangent coordinates and a fragment shader evaluating:

    float weight = exp(-0.5 * dot(q, q));

    float alpha = peakOpacity * weight;

where q represents local coordinates measured in standard deviations.

Another acceptable implementation is perspective-correct ray-splat intersection as used in oriented Gaussian surfel rendering.

Use an appropriate finite Gaussian support.

Document the support convention.

### 9.2 Volumetric Gaussian Rendering

If using a conventional 3DGS renderer, compute the projected anisotropic Gaussian consistently from its 3D covariance.

Conceptually:

    Sigma_camera = W @ Sigma_world @ W.T

    Sigma_screen = J @ Sigma_camera @ J.T

where W represents the camera-space rotational transform and J is the local projection Jacobian.

Evaluate screen-space opacity using the resulting projected covariance.

Account for perspective projection, numerical degeneracy, near-plane clipping, and minimum projected footprint where appropriate.

Do not describe volumetric covariance projection and planar Gaussian surfel rendering as mathematically identical.

If both rendering approaches are supported, expose their distinction explicitly.

The existing curvature-adaptive geometry must remain meaningful in the selected rendering mode.

### 9.3 Normal Thickness

Preserve normal thickness in the mathematical representation.

If the selected renderer represents planar surfels, document that normal thickness is not directly rendered.

If the selected renderer supports volumetric anisotropic Gaussians, use the actual normal-direction standard deviation.

Do not artificially inflate Gaussian thickness to conceal surface approximation errors.

## 10. Modern Rendering Pipeline

Implement or leverage modern Gaussian rendering techniques appropriate to the selected backend.

### 10.1 Visibility Culling

Avoid processing unnecessary Gaussian primitives.

Implement or leverage:

- Frustum culling.
- Near-plane rejection.
- Viewport intersection checks.
- Rejection of invalid projected footprints.
- Configurable projected-size culling.
- Configurable negligible-opacity rejection.

Culling must be rendering-only.

Culled Gaussians must remain in the mathematical collection and saved project.

Do not delete Gaussians because they are temporarily invisible.

Provide a high-quality rendering configuration where optional approximation thresholds can be reduced or disabled.

### 10.2 Projection and Bounding Geometry

Compute the required rendering footprint from the mathematical Gaussian.

Use minimal bounding geometry.

Acceptable representations include:

- One oriented quad per Gaussian.
- One GPU-generated screen-space bounding quad.
- One instanced primitive.
- A dedicated tile-based splatting kernel.

Do not generate hundreds of polygons per Gaussian.

Avoid CPU-side geometry expansion whenever the selected backend supports compact GPU-side expansion.

### 10.3 Depth Ordering

Gaussian transparency requires an appropriate compositing order.

Investigate suitable methods:

- GPU radix sorting.
- GPU global depth sorting.
- Tile-local depth sorting.
- Dedicated Gaussian rasterizer ordering.
- Other documented transparency algorithms.

Prefer GPU-side sorting for large dynamic collections.

CPU sorting may be acceptable as an intermediate implementation but must be evaluated against the performance targets.

Do not perform expensive sorting when neither camera state nor relevant Gaussian data has changed.

A global centre-depth sort is an approximation and may produce errors for intersecting or elongated Gaussian primitives.

Document the ordering approximation used.

Do not claim order-independent transparency is exact Gaussian alpha compositing unless justified.

### 10.4 Alpha Compositing

Use physically and mathematically consistent alpha compositing.

For front-to-back compositing:

    T_0 = 1

    C = sum(T_i * alpha_i * colour_i)

    T_(i+1) = T_i * (1 - alpha_i)

Where appropriate, terminate processing once remaining transmittance becomes negligible.

A conventional back-to-front premultiplied-alpha implementation is also acceptable if mathematically appropriate for the selected backend.

Avoid additive blending as the default unless explicitly providing a separate visualization mode.

Preserve correct behaviour for overlapping Gaussians of different colours and opacities.

Avoid incorrect dark fringes caused by inconsistent premultiplied-alpha handling.

### 10.5 Tiled Rasterization

If using a dedicated tile-based rasterizer:

- Determine Gaussian screen-space bounds.
- Assign visible Gaussians to overlapping tiles.
- Sort contributing Gaussians appropriately.
- Evaluate and composite relevant Gaussian contributions.
- Leverage GPU parallelism.

Do not implement a full tile-based compute rasterizer from scratch if the selected backend already provides an efficient equivalent.

### 10.6 Adaptive Quality

If necessary, introduce explicit rendering quality presets:

    QUALITY

    BALANCED

    PERFORMANCE

Possible differences include:

- Projected-size culling thresholds.
- Opacity rejection thresholds.
- Rendering resolution.
- Sorting frequency.
- Other documented rendering approximations.

All quality settings must preserve the complete mathematical Gaussian collection.

Do not silently change geometric Gaussian parameters.

Do not silently omit Gaussians from persistence or export.

Quality presets are optional until the core renderer is functional.

## 11. Mesh Rendering and Occlusion

The application must retain:

- Mesh-only display.
- Gaussians-only display.
- Combined mesh and Gaussians display.
- Surface picking.
- Interactive camera navigation.

Gaussian rendering and mesh rendering must use consistent:

- Camera transforms.
- Projection matrices.
- Viewport dimensions.
- Depth conventions.
- Coordinate systems.

When the mesh is visible, Gaussian contributions behind opaque mesh surfaces must be occluded appropriately.

Do not render the Gaussian image as an unconditional overlay on top of the mesh.

If using a separate GPU rasterizer, investigate correct mesh depth integration or equivalent compositing.

A single expected-depth image from a Gaussian renderer may be insufficient for exact compositing against opaque mesh geometry.

Document any approximation used.

Preserve depth testing where necessary.

Avoid global disabling of depth testing.

Do not use excessive rendering-only Gaussian displacement.

Surface picking must continue to target the underlying mesh independently of Gaussian rendering resources.

## 12. Incremental Painting Integration

The renderer must efficiently support continuous painting.

Preserve:

- Single-click placement.
- Continuous brush strokes.
- Curvature-adaptive Gaussian construction.
- Gaussian subdivision.
- Brush settings.
- Existing placement provenance.
- Stationary-cursor duplicate prevention.

During painting:

1. Construct the mathematical Gaussian batch.
2. Insert it into authoritative storage.
3. Update only affected GPU buffers where practical.
4. Schedule rendering updates.
5. Update application statistics.

Do not rebuild the entire Gaussian collection for each new placement.

Do not trigger a full render independently for every subdivision child.

Coalesce rendering updates where appropriate.

Maintain responsive camera interaction while a large Gaussian collection exists.

Do not silently discard painting events or generated Gaussians to achieve target frame rates.

If expensive geometry processing requires queued work, ensure work is bounded, cancellable where appropriate, and does not corrupt project state.

## 13. Curvature and Subdivision Scope

Do not redesign the curvature adaptation or subdivision algorithms during this renderer migration unless an interface change is necessary.

The developer has reported:

- Curvature-adaptive construction is functional but laggy.
- Subdivision may produce undesirable striped coverage patterns.

Treat these as separate geometry processing concerns.

Measure their computational costs independently from rendering.

The rendering migration must not conceal geometric coverage problems through artificial blending, excessive Gaussian enlargement, or opacity manipulation.

Do not introduce additional footprint-validation algorithms during this task.

Preserve sufficient information for subsequent subdivision improvements.

## 14. Persistence at Million-Gaussian Scale

The application must support persistent storage of millions of Gaussian primitives.

Inspect the current native project format and serialization implementation.

If the existing format relies on large JSON arrays or individual object dictionaries, determine whether it remains practical at target collection sizes.

Introduce an efficient versioned binary or compressed numerical project format if justified.

Possible approaches:

- NumPy NPZ with a documented metadata manifest.
- A ZIP-based project container containing numerical arrays and structured metadata.
- Another portable array-oriented format.

Preserve:

- Mesh data.
- Mathematical Gaussian attributes.
- Placement groups.
- Subdivision provenance.
- Construction settings.
- Brush settings.
- Representation settings.
- Camera state where supported.

Maintain backward compatibility with existing saved projects where practical.

If introducing a new project format version, implement a documented migration path.

Do not use pickle or executable serialization.

Save and load operations must avoid unnecessary duplication of the complete collection in memory.

Use chunked or streaming operations where necessary.

Provide meaningful progress reporting for large operations.

Ensure a failed load does not destroy the current project.

Ensure saving a large project does not silently truncate data.

### 14.1 Export

Preserve existing Gaussian export capabilities.

Ensure exported Gaussian data represents all mathematical Gaussians, including those temporarily culled from rendering.

For million-Gaussian collections, provide an efficient binary export format.

Preserve:

- Centres.
- Orientations.
- Scales.
- Colours.
- Opacities.
- Covariance conventions.
- Coordinate system metadata.

If covariance matrices are omitted from a compact format, ensure they can be reconstructed unambiguously from exported attributes.

Optional standard 3DGS-compatible PLY export is acceptable if the relevant conventions are implemented and verified.

Document:

- Quaternion ordering.
- Logarithmic versus linear scales.
- Opacity logits versus direct opacity.
- RGB versus spherical harmonic coefficient conventions.
- Coordinate conventions.

Do not claim compatibility with external renderers without testing or clearly identifying unverified compatibility.

## 15. User Interface Integration

Preserve the existing Qt interface.

Do not redesign the application's appearance during this task.

Add only controls necessary for the rendering migration, such as:

- Rendering backend selection, if multiple usable backends exist.
- Rendering quality.
- Performance statistics.
- Optional debugging overlays.

Display useful measured statistics:

    Total mathematical Gaussians.

    GPU-resident Gaussians.

    Visible Gaussians, when measurable.

    Culled Gaussians, when measurable.

    CPU frame time.

    GPU frame time, when measurable.

    Actual rendered FPS.

    Estimated or measured Gaussian buffer memory.

    Placement processing time.

Clearly distinguish CPU submission time from completed GPU rendering time.

Do not label CPU-side render invocation latency as GPU frame time.

Do not display hardcoded or fabricated performance values.

Avoid updating statistics widgets at excessive frequencies.

## 16. Performance Benchmarks

Implement a reproducible benchmarking facility.

Do not require manually painting millions of Gaussians to test scalability.

Generate deterministic synthetic surface-aligned Gaussian datasets using procedural meshes and reproducible sampling.

Benchmark at:

    1,000

    10,000

    100,000

    500,000

    1,000,000

    3,000,000

    5,000,000

    10,000,000, where resources permit

Use at least two scene types:

A. Surface-distributed Gaussians approximating a sphere, torus, or other procedural mesh.

B. A stress scene containing significant Gaussian overlap and transparency complexity.

Include both static and moving camera benchmarks.

Include incremental insertion benchmarks while an existing large collection is resident.

Avoid creating trivial benchmark scenes where most Gaussians are invisible or have negligible opacity.

Report total, visible, and culled Gaussian counts where measurable.

Do not count a scene containing millions of stored but unrendered Gaussians as proof of million-splat rendering performance.

### 16.1 Benchmark Protocol

Use a reproducible viewport resolution, preferably:

    1920 x 1080

Record:

- GPU model.
- CPU model.
- Available system and GPU memory.
- GPU driver version where available.
- Rendering backend.
- Rendering quality.
- Viewport resolution.
- Gaussian count.
- Approximate projected splat sizes.
- Visible fraction.
- Camera path.
- Warm-up procedure.
- Measurement duration.
- VSync or frame-rate limiting state.

Measure:

- Average FPS.
- Median frame time.
- 95th-percentile frame time.
- 99th-percentile frame time.
- GPU frame time where available.
- CPU processing time.
- Initial GPU upload time.
- Incremental upload time.
- Gaussian insertion latency.
- CPU memory consumption.
- GPU memory consumption or justified estimate.
- Save time.
- Load time.
- Project file size.

Use GPU timing queries or synchronization-aware measurement where appropriate.

Avoid reporting asynchronous submission timing as completed rendering time.

Do not fabricate hardware-specific benchmark results.

### 16.2 Performance Targets

On the primary target RTX 5080 Laptop GPU, aim for:

    10,000 Gaussians:
        120 FPS or greater.

    100,000 Gaussians:
        120 FPS or greater.

    500,000 Gaussians:
        60 FPS or greater.

    1,000,000 Gaussians:
        60 FPS or greater.

    3,000,000 Gaussians:
        30 FPS or greater.

    5,000,000 Gaussians:
        30 FPS or greater.

    10,000,000 Gaussians:
        Stress-test stability and memory behaviour.

These are engineering objectives, not assumptions about achievable performance.

Evaluate targets using documented representative scenes and quality settings.

If a performance target cannot be achieved, identify the measured bottleneck and report actual performance.

Do not silently compromise geometric correctness or benchmark validity to meet a numerical target.

## 17. Testing Requirements

Run the existing test suite before modifications.

Preserve existing mathematical, painting, persistence, and application tests.

Add focused tests for the new rendering architecture.

### 17.1 Mathematical Representation

Verify:

- Gaussian centres remain unchanged.
- Orientation is preserved.
- Anisotropic dimensions are preserved.
- Covariance consistency is preserved.
- Quaternion conversion is correct.
- Colour and opacity are preserved.
- Curvature adaptation remains mathematically meaningful.

### 17.2 Rendering Correctness

Test deterministic scenes containing:

- One isolated Gaussian.
- Multiple overlapping Gaussians.
- Gaussians with different colours.
- Gaussians with different opacities.
- Highly anisotropic Gaussians.
- Surface-aligned Gaussians on a sphere.
- Surface-aligned Gaussians on a torus.
- Gaussians viewed edge-on.
- Gaussians intersecting the near clipping plane.
- Gaussians partially outside the viewport.
- Gaussians behind opaque mesh surfaces.

Verify:

- Gaussian opacity decreases appropriately away from the centre.
- Orientation remains geometrically correct under camera motion.
- Effective dimensions agree with mathematical dimensions.
- Mesh occlusion behaves correctly.
- Transparency behaviour is consistent.
- No invalid GPU values or rendering crashes occur.

Use image-based regression tests where practical.

Do not rely exclusively on tests that confirm GPU objects were successfully created.

### 17.3 Large Collection Tests

Verify:

- Efficient large collection allocation.
- Incremental insertion.
- GPU buffer growth.
- Resource cleanup.
- Clearing large collections.
- Accurate Gaussian counts.
- Preservation of data during rendering culling.
- Large project saving and loading.
- Export of complete collections.
- Repeated loading and clearing without excessive resource leaks.

At minimum, provide a reproducible manual or automated test capable of constructing, saving, loading, and rendering a one-million-Gaussian collection.

Provide additional multi-million-Gaussian tests where hardware resources permit.

### 17.4 Compatibility

Verify existing functionality remains operational:

- Mesh loading.
- Mesh switching.
- Surface picking.
- Continuous painting.
- Gaussian subdivision.
- Curvature adaptation.
- Representation switching.
- Save and load.
- Export.
- Camera navigation.
- Qt interface interactions.

If graphical testing is unavailable, explicitly identify unverified graphical requirements.

## 18. Implementation Milestones

Execute this migration incrementally.

### Milestone R1: Baseline and Technical Investigation

- Inspect current architecture.
- Run baseline tests.
- Inspect existing Gaussian storage.
- Inspect existing rendering implementation.
- Measure current rendering and insertion costs.
- Investigate candidate rendering backends.
- Prototype critical rendering semantics.
- Select an architecture.
- Document the decision.

### Milestone R2: Compact Storage and Backend Interface

- Introduce scalable Gaussian storage where necessary.
- Define renderer integration boundaries.
- Preserve existing mathematical functionality.
- Implement batch insertion.
- Implement change tracking.
- Add storage tests.

### Milestone R3: GPU Gaussian Rendering

- Implement the selected GPU backend.
- Evaluate Gaussian opacity on the GPU.
- Eliminate dense per-Gaussian tessellation.
- Implement world-space anisotropic rendering.
- Implement appropriate visibility processing.
- Implement appropriate depth ordering and alpha compositing.
- Verify small deterministic scenes.

### Milestone R4: Application Integration

- Integrate the renderer into the existing Qt application.
- Preserve camera synchronization.
- Preserve mesh visibility and occlusion.
- Preserve mesh picking.
- Integrate incremental painting.
- Preserve construction strategies.
- Verify application state management.

### Milestone R5: Million-Gaussian Persistence

- Evaluate existing persistence scalability.
- Implement efficient large-project serialization where necessary.
- Preserve backward compatibility.
- Implement complete binary export where necessary.
- Verify large collection round trips.

### Milestone R6: Performance Scaling

- Benchmark increasing Gaussian counts.
- Identify measured bottlenecks.
- Optimize incremental uploads.
- Optimize projection, culling, sorting, and compositing.
- Optimize resource management.
- Evaluate performance targets.

### Milestone R7: Verification and Documentation

- Run complete automated tests.
- Perform available graphical tests.
- Perform scalability benchmarks.
- Document architecture.
- Document rendering semantics and limitations.
- Document hardware requirements.
- Document persistence changes.
- Document actual performance results.

Maintain a stable implementation boundary at the end of each milestone.

Do not simultaneously replace unrelated geometry processing and application subsystems.

If the complete migration cannot be implemented reliably within the current execution, finish the current milestone and document the exact remaining work.

Do not automatically commit or push changes.

## 19. Acceptance Criteria

The migration is considered functionally complete when:

1. The application launches using its existing entry point.

2. Dense per-Gaussian polygon tessellation is no longer required by the primary renderer.

3. Gaussian opacity is evaluated using an appropriate GPU rendering implementation.

4. Surface-aligned anisotropic Gaussian orientation is preserved.

5. Curvature-adaptive effective dimensions remain correct.

6. Existing painting functionality remains operational.

7. New Gaussians can be inserted incrementally.

8. The existing mesh renderer and surface picking remain functional.

9. Combined mesh and Gaussian rendering has appropriate occlusion behaviour.

10. Gaussian transparency behaves consistently.

11. The application can maintain at least one million mathematical Gaussian primitives.

12. The application can render a representative million-Gaussian scene.

13. The application can save and reload the complete million-Gaussian collection without data loss.

14. Rendering-only culling does not alter saved or exported Gaussian data.

15. Multi-million-Gaussian scalability has been tested where resources permit.

16. Existing tests continue passing.

17. New functionality has focused tests.

18. Actual performance measurements are documented.

19. Remaining performance limitations are explicitly identified.

The performance objectives in Section 16 are optimization targets and must be reported separately from functional acceptance.

Do not claim successful million-Gaussian support based solely on theoretical memory calculations.

## 20. Final Report

Report:

- Original rendering architecture.
- Selected rendering backend.
- Backend selection rationale.
- Mathematical rendering semantics.
- CPU storage architecture.
- GPU storage architecture.
- Gaussian memory footprint.
- Rendering pipeline.
- Depth ordering methodology.
- Transparency compositing methodology.
- Mesh occlusion methodology.
- Incremental update strategy.
- Persistence changes.
- Dependency changes.
- Baseline test results.
- Final test results.
- Actual benchmark results.
- Verified maximum Gaussian count.
- Known rendering limitations.
- Remaining performance bottlenecks.
- Remaining implementation work.

Update SPECIFICATION.md and README.md to reflect the new architecture and scalability objectives.

Do not misrepresent the application as implementing the full training or reconstruction pipeline of 3D Gaussian Splatting.

Begin by inspecting the repository, running baseline tests, and investigating the available rendering backends.