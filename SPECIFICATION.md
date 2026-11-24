# PROJECT: Surface-Aligned Gaussian Paintbrush

## 1. Agent Instructions

Act as a software development agent implementing a geometry processing research demonstration for a graduate-level computer science course (COMP 5115).

Implement code directly in the current repository. Do not merely describe an implementation or provide code snippets in the conversation.

Before modifying the repository:

- Inspect the existing directory structure and files.
- Inspect the available Python environment.
- Preserve existing relevant work.
- Determine whether the repository is empty or partially implemented.
- If COMP5115_Project_Proposal.pdf is present, treat it as the authoritative project specification.
- Resolve minor implementation decisions independently using the simplest technically sound approach.
- Do not silently change the mathematical methodology or technology stack specified below.

Prioritize, in descending order:

1. Mathematical correctness.
2. Functional correctness.
3. Simplicity.
4. Testability.
5. Maintainability.
6. Interactive performance.
7. Visual presentation.

Avoid overengineering, unnecessary abstraction, speculative features, and excessive dependencies.

The developer must be able to understand, explain, and independently modify the implementation.

## 2. Project Context

The project is inspired by the following research:

- Guédon and Lepetit, "SuGaR: Surface-Aligned Gaussian Splatting for Efficient 3D Mesh Reconstruction and High-Quality Mesh Rendering", CVPR 2024.
- Huang et al., "2D Gaussian Splatting for Geometrically Accurate Radiance Fields", SIGGRAPH 2024.

Conventional 3D Gaussian Splatting represents scenes using collections of anisotropic Gaussian primitives without explicitly requiring a continuous geometric surface.

SuGaR encourages Gaussians to align with underlying scene surfaces and establishes relationships between Gaussian primitives and triangle meshes.

2D Gaussian Splatting represents surfaces using oriented Gaussian disks.

This project isolates and demonstrates the geometric principles underlying surface alignment using an existing triangle mesh as known surface geometry.

This project is NOT a reproduction of either paper.

The application does not reconstruct geometry from photographs, optimize Gaussians from training images, or implement the complete rendering pipelines described in the papers.

## 3. Primary Objective

Develop a standalone interactive desktop application that allows a user to paint Gaussian primitives directly onto an existing triangle mesh.

Each Gaussian must:

- Be centred at a point on the mesh surface.
- Have a local coordinate frame derived from the surface normal.
- Have an anisotropic covariance matrix.
- Have substantially greater extent along its tangent directions than along its normal direction.
- Be rendered using a spatially varying Gaussian opacity profile.

The resulting collection of primitives should visually demonstrate how surface-aligned Gaussians can approximate curved geometric surfaces.

A secondary objective is to compare surface-aligned Gaussians against Gaussians sharing a fixed global orientation.

## 4. Technology Constraints

Required implementation technologies:

- Python
- NumPy
- PyVista
- VTK

Use standard Python libraries where appropriate.

PyVista should provide the primary visualization environment. Use VTK directly when PyVista's abstractions are insufficient.

Additional dependencies require a concrete technical justification.

Do not introduce:

- PyTorch
- TensorFlow
- CUDA-specific computation
- Neural network training
- Differentiable rasterization
- Structure from Motion
- COLMAP
- Web-based visualization frameworks
- A separate backend server
- Full SuGaR or 3DGS implementations

The application must operate without specialized GPU computing infrastructure. Standard graphics acceleration through VTK is acceptable.

Prefer compatibility with Windows and Linux.

## 5. Mathematical Specification

### 5.1 Mesh Representation

Represent the input surface as a triangle mesh:

M = (V, F)

where:

- V is an N x 3 array of vertex positions.
- F is an M x 3 array of triangle vertex indices.

Triangulate imported polygonal meshes when necessary.

Compute normalized vertex normals before enabling surface painting.

Retain the relationship between triangle indices, vertex positions, and vertex normals.

All subsequent geometric computations must use a consistent coordinate system.

### 5.2 Surface Picking

Given a mouse position in the rendering viewport:

1. Construct or obtain the corresponding camera picking ray.
2. Determine the nearest valid intersection with the target triangle mesh.
3. Identify the intersected triangle.
4. Obtain its three vertices.
5. Compute the barycentric coordinates of the intersection.

VTK picking functionality may be used instead of implementing a custom ray-triangle intersection accelerator.

The picking operation must target the underlying mesh, not previously rendered Gaussian primitives.

Represent a successful intersection using:

- Triangle index
- Intersection position
- Barycentric coordinates
- Interpolated surface normal

Return an explicit no-hit result when the ray does not intersect the mesh.

### 5.3 Barycentric Coordinates

Given triangle vertices v1, v2, v3 and intersection point p:

p = alpha * v1 + beta * v2 + gamma * v3

subject to:

alpha + beta + gamma = 1

For an interior intersection:

alpha >= 0
beta >= 0
gamma >= 0

Allow small floating-point tolerances.

Implement barycentric coordinate computation as an independently testable numerical function.

Handle degenerate triangles without producing NaN or infinite values.

### 5.4 Surface Normal Interpolation

Given normalized vertex normals n1, n2, n3:

n_raw = alpha * n1 + beta * n2 + gamma * n3

n = n_raw / ||n_raw||

Use the interpolated normal rather than the triangle face normal under ordinary conditions.

If the interpolated normal is numerically invalid, use a valid normalized face normal as a fallback. Reject the intersection if no valid normal can be obtained.

### 5.5 Local Coordinate Frame

Construct a right-handed orthonormal frame consisting of:

- u: first tangent direction
- v: second tangent direction
- n: normalized surface normal

One acceptable construction:

1. Select the Cartesian basis vector a that is least aligned with n.
2. Compute u = normalize(cross(a, n)).
3. Compute v = normalize(cross(n, u)).

Construct R using these vectors as columns:

R = column_stack(u, v, n)

Required invariants:

transpose(R) @ R ≈ identity(3)

det(R) ≈ 1

dot(u, n) ≈ 0

dot(v, n) ≈ 0

cross(u, v) ≈ n

The third column of R must correspond to the surface normal.

Implement this computation independently from visualization code.

### 5.6 Gaussian Representation

Each Gaussian primitive must contain sufficient information to recover:

- Centre mu: shape (3,)
- Orientation matrix R: shape (3, 3)
- Tangential standard deviations su and sv
- Normal standard deviation epsilon
- Colour: RGB
- Peak opacity
- Associated mesh triangle index
- Barycentric coordinates
- Reference surface normal

Storing the triangle index and barycentric coordinates is useful for evaluation and possible future mesh-binding extensions. Dynamic mesh binding is not currently required.

Define the Gaussian centre:

mu = p

Define the local covariance:

D = diag(su**2, sv**2, epsilon**2)

Define the world-space covariance:

Sigma = R @ D @ transpose(R)

Constraints:

su > 0

sv > 0

epsilon > 0

epsilon << min(su, sv)

Use isotropic tangent-plane scaling initially:

su = sv = brush_size

Use a configurable internal thickness ratio, initially:

epsilon = 0.05 * brush_size

The thickness ratio is an implementation default, not a research-derived constant.

The covariance matrix must be symmetric positive definite within numerical tolerance.

Avoid independently mutable redundant representations that could cause R, scale parameters, and Sigma to become inconsistent. Sigma may be computed on demand.

### 5.7 Gaussian Opacity

The mathematical spatial Gaussian is:

G(x) = exp(-0.5 * transpose(x - mu) @ inverse(Sigma) @ (x - mu))

For simplified tangent-plane rendering, use local coordinates q = (qu, qv):

G(q) = exp(-0.5 * ((qu / su)**2 + (qv / sv)**2))

The rendered opacity is:

opacity(q) = peak_opacity * G(q)

The Gaussian must have maximum opacity at its centre and smoothly decreasing opacity away from its centre.

A finite rendering support of approximately three standard deviations is acceptable.

Do not normalize the Gaussian as a probability density. Peak opacity must remain independently controllable.

## 6. Gaussian Visualization

Implement a simplified visualization of flattened, oriented Gaussian primitives.

A practical initial method is to render oriented planar patches with spatially varying Gaussian alpha values.

Potential implementations include:

- Textured oriented quads with Gaussian alpha textures.
- Batched oriented polygons with sampled Gaussian opacity.
- An equivalent VTK-supported shader-based approach.

Select the simplest method that actually produces a spatial Gaussian opacity profile.

The rendered patch must be transformed by the Gaussian's tangent directions and scaled according to su and sv.

Do not use camera-facing billboards as the final representation because their orientation would depend on the camera rather than the surface geometry.

Do not treat uniformly coloured, uniformly transparent spheres, ellipsoids, or disks as the completed Gaussian rendering implementation.

Such geometry may be used temporarily for debugging orientation.

The rendering implementation may approximate 3D Gaussian projection and compositing. Document these approximations explicitly.

The planar rendering approximation does not directly visualize epsilon, but epsilon must remain part of the mathematical covariance representation.

Anticipate:

- Transparent primitive ordering.
- Alpha blending.
- Depth testing.
- Mesh occlusion.
- Z-fighting between the mesh and Gaussian patches.
- Visibility from different camera orientations.

Any rendering-only depth bias must not modify the stored Gaussian centre or mathematical covariance.

Do not implement a complete 3DGS rasterizer to solve these issues.

Avoid creating one independent VTK actor per Gaussian in the final implementation if a straightforward batched representation is available.

## 7. Interactive Application Requirements

The completed application must support:

### 7.1 Mesh Operations

- Load and display triangle meshes.
- Support procedural sphere and torus meshes.
- Support loading external mesh files.
- Provide interactive camera rotation, zooming, and panning.
- Compute or obtain vertex normals.
- Reset the camera.
- Clear existing Gaussian primitives when changing meshes to prevent stale mesh associations.

The application must launch successfully with a procedural mesh without requiring external datasets or network access.

### 7.2 Painting

Support placing individual Gaussians and continuous painting through mouse interaction.

During a brush stroke:

1. Obtain a valid surface intersection.
2. Compute barycentric coordinates.
3. Interpolate the surface normal.
4. Construct the local coordinate frame.
5. Construct the Gaussian primitive.
6. Add it to the Gaussian collection.
7. Update the visualization.

Continuous painting must use spatial sampling rather than creating a Gaussian on every rendered frame.

Brush density should control spacing between successive samples.

Do not create an unbounded number of duplicate Gaussians when the mouse remains stationary.

Do not connect unrelated surface intersections when the cursor leaves the mesh or crosses disconnected surfaces.

Painting and camera navigation must not conflict. Use separate interaction modes or distinct input gestures.

### 7.3 Brush Parameters

Expose user-adjustable controls for:

- Gaussian size
- Colour
- Peak opacity
- Sampling density

Brush parameter changes should affect subsequently created Gaussians.

Existing primitives must preserve their original properties unless an explicit operation changes them.

Normal thickness may initially remain an internal parameter.

### 7.4 Representation Modes

Support:

- Mesh only
- Gaussians only
- Mesh and Gaussians simultaneously

Representation switching must not destroy Gaussian data or modify its geometric properties.

The underlying mesh must remain available for geometric operations when its visible representation is hidden.

### 7.5 Alignment Comparison

Implement two Gaussian orientation modes:

SURFACE_ALIGNED:

R is constructed from the interpolated surface normal.

FIXED_ORIENTATION:

R = identity(3)

The fixed-orientation baseline uses the same global orientation for every Gaussian.

Both methods must use identical:

- Gaussian centres
- Scale parameters
- Colours
- Peak opacities
- Sampling distributions

Prefer allowing existing painted samples to be displayed using either orientation method. This permits a controlled comparison without requiring the user to reproduce an identical brush stroke manually.

Preserve the original reference surface normal independently from the current orientation mode.

Changing alignment modes must not alter Gaussian centres or other unrelated attributes.

### 7.6 Basic Utility Operations

Provide a clear-all operation.

Display the current Gaussian count.

Undo, redo, erasing, project serialization, and advanced brush tools are optional and must not delay the core implementation.

## 8. Suggested Architecture

Use a small modular architecture separating geometry, data, interaction, and rendering.

Suggested repository structure:

    project/
        main.py
        requirements.txt
        README.md
        src/
            __init__.py
            geometry.py
            mesh.py
            gaussian.py
            painting.py
            renderer.py
            app.py
        tests/
            test_geometry.py
            test_gaussian.py
            test_painting.py

This structure is advisory. Adapt it if existing repository conventions justify a different organization.

Responsibilities:

geometry.py:

- Vector normalization.
- Barycentric coordinate computation.
- Normal interpolation.
- Orthonormal frame construction.
- Covariance computation.
- Numerical geometry utilities.

mesh.py:

- Mesh loading.
- Procedural mesh generation.
- Triangulation.
- Vertex normal computation.
- Surface picking integration.
- Mesh validation.

gaussian.py:

- Gaussian data representation.
- Gaussian collection management.
- Orientation modes.
- Covariance derivation.

painting.py:

- Brush settings.
- Stroke state.
- Spatial sampling.
- Gaussian creation.
- Interaction-independent painting logic.

renderer.py:

- Mesh rendering.
- Gaussian rendering.
- Representation visibility.
- Rendering resource management.

app.py:

- Application state.
- PyVista/VTK interaction.
- User interface.
- Event handling.
- Coordination of other modules.

main.py:

- Application entry point.

Keep numerical geometry functions independent of VTK and PyVista when practical.

Use Python type hints for important interfaces.

Use dataclasses where they provide a straightforward representation of structured state.

Avoid elaborate inheritance hierarchies, dependency injection frameworks, global mutable state, and premature abstraction.

## 9. Evaluation Requirements

The project will eventually be evaluated using:

- A procedural sphere.
- A procedural torus.
- A geometrically complex reference mesh, preferably the Stanford Bunny.

### 9.1 Alignment Accuracy

For each Gaussian, compare its normal direction with the reference interpolated surface normal.

Let:

ng = R[:, 2]

ns = reference_surface_normal

Define orientation-independent angular error:

error_degrees = degrees(arccos(clip(abs(dot(ng, ns)), 0, 1)))

Assume ng and ns are normalized.

Report mean, median, maximum, and optionally standard deviation of angular error.

The absolute value accounts for the fact that a Gaussian covariance has no intrinsic positive or negative normal direction.

Compare surface-aligned and fixed-orientation placement using identical Gaussian samples.

Recognize that near-zero error against the same interpolated normals used to construct R primarily verifies implementation correctness. It does not independently establish surface reconstruction quality.

Analytic normals on procedural meshes may additionally be used to evaluate normal estimation error.

### 9.2 Visual Comparison

Compare both orientation modes using:

- Identical mesh geometry.
- Identical Gaussian centres.
- Identical Gaussian scales and opacities.
- Identical camera poses.
- Identical rendering settings.

Focus particularly on curved regions.

Do not claim photorealistic reconstruction quality.

### 9.3 Performance

Eventually measure:

- Gaussian count.
- Rendering frame time.
- Frames per second.
- Gaussian insertion and visualization update time.

Use reproducible sample distributions when benchmarking.

Document hardware, rendering resolution, and measurement methodology.

Do not invent benchmark results or report unmeasured performance.

## 10. Implementation Phases

Phase 1 — Environment and mesh interaction:

- Repository setup.
- Python dependencies.
- Procedural meshes.
- Mesh loading.
- Interactive visualization.
- Surface picking.
- Barycentric coordinates.
- Interpolated surface normals.
- Geometry unit tests.

Phase 2 — Gaussian generation and rendering:

- Gaussian data model.
- Orthonormal local coordinate frames.
- Covariance matrices.
- Single Gaussian placement.
- Simplified Gaussian-opacity rendering.
- Alignment verification.

Phase 3 — Interactive painting:

- Continuous brush strokes.
- Spatial sampling.
- Brush parameter controls.
- Representation switching.
- Fixed-orientation comparison.
- Gaussian rendering improvements.

Phase 4 — Evaluation:

- Controlled visual comparisons.
- Alignment measurements.
- Rendering performance measurements.
- Documentation.
- Demonstration preparation.

Optional extensions after completion:

- More advanced Gaussian rendering.
- Improved brush controls.
- Binding Gaussians to triangles so they follow mesh deformation.

Optional extensions must not displace required functionality.

## 11. Current Implementation Task

For the current execution, implement Phase 1 completely and establish the numerical foundation for Phase 2.

Do not attempt to complete all project phases in one execution.

Required deliverables for this execution:

1. A functional Python project with documented dependencies.
2. A runnable desktop application.
3. A procedural sphere displayed on application launch.
4. A procedural torus that can be selected or loaded.
5. Support for importing external triangle meshes.
6. Functional interactive camera navigation.
7. Surface picking that identifies the intersected triangle and intersection position.
8. Computation of barycentric coordinates.
9. Interpolation and normalization of vertex normals.
10. Visual debugging markers showing the picked position and interpolated normal.
11. Pure numerical functions for constructing an orthonormal local frame and Gaussian covariance.
12. A basic Gaussian data model.
13. Automated numerical tests.
14. A README containing installation, execution, testing, controls, and current implementation status.

If all required deliverables are complete and verified, optionally implement single-click placement of a basic surface-aligned Gaussian as an initial vertical slice.

Do not spend significant time on visual styling, continuous painting, advanced rendering, or evaluation infrastructure during this execution.

## 12. Acceptance Criteria

The initial implementation is complete when:

- The project launches using a documented command.
- A sphere is visible without downloading external assets.
- The user can navigate the scene.
- Clicking a visible triangle correctly identifies a point on that triangle.
- Clicking empty space does not create an invalid intersection.
- Barycentric coordinates reconstruct the picked position within numerical tolerance.
- Interpolated normals have unit length.
- Surface picking remains correct after camera rotation and zooming.
- Constructed coordinate frames are orthonormal and right-handed.
- The third frame axis agrees with the interpolated surface normal.
- Gaussian covariance matrices are symmetric positive definite.
- The minimum covariance eigenvalue corresponds to the normal-direction thickness when epsilon is smaller than both tangent scales.
- Numerical tests pass.
- Expected failures are handled without crashing the application.

Include tests covering:

- Known barycentric coordinates.
- Triangle vertices and edge points.
- Degenerate triangles.
- Normal interpolation.
- Zero-length or otherwise invalid normals.
- Local frame construction for axis-aligned and arbitrary normals.
- Covariance symmetry.
- Covariance eigenvalues.
- Covariance orientation.
- Invalid scale parameters.

Use deterministic test cases.

If the execution environment cannot open an interactive graphical window, complete and test the non-graphical functionality, attempt appropriate smoke tests, and explicitly identify the graphical functionality that requires manual verification.

Never report a graphical test as passed unless it was actually performed.

## 13. Documentation Requirements

The README must contain:

- Project objective.
- Explanation of its relationship to SuGaR and 2D Gaussian Splatting.
- Explicit distinction between this demonstration and full Gaussian Splatting reconstruction.
- Installation instructions.
- Execution instructions.
- Test instructions.
- Application controls.
- Repository structure.
- Implemented functionality.
- Known limitations.
- Remaining implementation phases.

Comments should explain nontrivial geometric reasoning and VTK integration decisions.

Avoid comments that merely restate obvious Python operations.

Do not generate a final academic report at this stage.

Do not fabricate academic references, experimental results, or verification claims.

## 14. Execution and Reporting

Proceed with actual repository implementation.

After implementation:

1. Run the available automated tests.
2. Correct discovered errors where practical.
3. Inspect the resulting code for inconsistencies with the mathematical specification.
4. Update the README to reflect actual functionality.
5. Report the files created or modified.
6. Report the commands required to install dependencies, launch the application, and run tests.
7. Report which acceptance criteria were verified.
8. Report which acceptance criteria remain unverified.
9. Identify known limitations and implementation decisions.
10. Identify the next concrete development milestone.

Do not declare the full project complete when only the initial milestone has been implemented.

Begin by inspecting the repository and environment, then proceed with implementation.