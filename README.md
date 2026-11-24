# Surface-Aligned Gaussian Paintbrush

COMP 5115 Geometry Processing. This desktop demonstration will let a user paint
flattened Gaussian primitives onto a known triangle mesh, with tangent frames
derived from interpolated surface normals.

The geometric motivation comes from Guédon and Lepetit's **SuGaR** (CVPR 2024)
and Huang et al.'s **2D Gaussian Splatting** (SIGGRAPH 2024). This project isolates
surface alignment on existing meshes. It does not reconstruct scenes from
photographs, train a model, or reproduce either paper's rendering pipeline.

## Current milestone

Implemented: Phase 1 and the numerical foundations for Phase 2, as requested in
[Section 11 of the specification](SPECIFICATION.md#11-current-implementation-task).

- Desktop PyVista/VTK mesh viewer with a procedural sphere on launch.
- Procedural torus selection and local surface mesh import.
- Camera rotation, panning, zooming, and reset.
- Mesh-restricted nearest-cell picking, with explicit no-hit results.
- Triangle ID, intersection position, barycentric coordinates, and normalized
  interpolated normal displayed for the current selection.
- Red position marker and green normal arrow; both are excluded from picking.
- Independent NumPy functions for barycentric coordinates, face normals, normal
  interpolation, right-handed local frames, and Gaussian covariance.
- A basic Gaussian record containing centre, orientation, scales, RGB colour,
  peak opacity, triangle association, barycentric weights, and reference normal.
- Deterministic numerical tests and offscreen VTK integration tests.

Gaussian placement and rendering are not implemented at this milestone.

## Environment and installation

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```powershell
uv sync --locked
```

This uses the existing project environment (or creates the project environment
on a fresh checkout) and installs the development group, including pytest.
Do not create a second environment. Dependency declarations and resolved versions
are maintained in [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

| Dependency | Purpose |
| --- | --- |
| NumPy | Numerical geometry and covariance calculations |
| PyVista | Desktop mesh visualization and procedural surfaces |
| VTK | Triangle picking, rendering, and native camera interaction |
| pytest (development) | Automated numerical and integration tests |

No dependencies were added for this milestone. Future justified dependency
changes should use `uv add PACKAGE` or `uv add --dev PACKAGE`.

If PowerShell cannot find a WinGet-installed uv, open a new terminal after
installation. On the development machine, this session also needed:

```powershell
$env:Path = "$env:LOCALAPPDATA\Microsoft\WinGet\Links;$env:Path"
```

## Run

```powershell
uv run gaussianpaintbrush
uv run gaussianpaintbrush --shape torus
uv run gaussianpaintbrush --mesh "C:\path\to\mesh.obj"
```

The equivalent Python entry point is:

```powershell
uv run python -m gaussianpaintbrush
```

The default sphere and torus require no external assets or network access.
Local OBJ, PLY, STL, and VTP imports are covered by automated roundtrip tests.
Other polygonal formats supported by PyVista readers may also work. Volume data
and multiblock scenes are rejected because this application expects a surface.

## Controls

| Input | Action |
| --- | --- |
| Left click on mesh | Inspect the nearest triangle under the cursor |
| Left click on empty space | Clear the selection and report no hit |
| Left drag | Rotate camera |
| Middle drag | Pan camera |
| Mouse wheel or right drag | Zoom camera |
| `p` | Inspect the surface at the current cursor position |
| `r` | Reset camera (PyVista control) |
| `s` | Select procedural sphere |
| `t` | Select procedural torus |
| `o` | Open local surface mesh using a native Tk file dialog |
| `c` | Clear debugging markers |
| `q` | Close the window (PyVista control) |

Click detection allows four pixels of movement. A larger movement at any point
in a left-button gesture makes it a camera drag, even if the cursor returns to
its starting position. Hovering alone does not select anything. Selection
replaces the previous markers; it does not accumulate painted samples.

The file dialog uses Python's standard-library tkinter, when available. If the
Python installation lacks Tk/Tcl support, use `--mesh PATH`. Invalid imports
report an error in the viewer and preserve the current mesh. A failed import
at launch leaves the default sphere available. Mesh changes clear selections.

## Numerical conventions

All geometry uses the prepared mesh's coordinates, without actor transforms.
Imported polygons are triangulated, and vertex normals are recomputed without
splitting vertices. Triangle IDs refer to the prepared mesh, not necessarily
the polygon/cell numbering in the original file. VTK's picking actor uses that
same dataset, keeping cell IDs, vertices, and normals consistent.

Barycentric coordinates reconstruct the picked position. The numerical function
also supports exterior coplanar points; surface hits reject weights outside
`[-1e-7, 1 + 1e-7]`. Degenerate and nearly collinear triangles raise `ValueError`,
using an area threshold relative to edge scale. Off-plane points beyond `1e-7`
edge scales are rejected. Small, well-shaped triangles remain valid. An import
containing invalid triangles is rejected with the offending triangle ID.

The normal is the normalized barycentric blend of the three vertex normals.
If those normals are undefined or their blend cancels, the hit uses the valid
triangle face normal. A hit without either valid normal is rejected.

The local frame selects the Cartesian axis least aligned with the normal,
then constructs `u = normalize(cross(axis, n))` and `v = cross(n, u)`.
Its columns are `R = [u, v, n]`, with `R.T @ R = I` and `det(R) = +1`.

Covariance is derived as `R @ diag(su**2, sv**2, epsilon**2) @ R.T`.
The function validates a proper rotation, positive finite scales, and numerical
positive definiteness. The Gaussian record additionally requires a thinner
normal scale than either tangent scale. For initial Phase 2 placement, use
`su = sv = brush_size` and `epsilon = 0.05 * brush_size`, as specified.
Gaussian arrays are copied and marked read-only, and covariance is computed
on demand, avoiding independently mutable redundant covariance data.

## Test

```powershell
uv run pytest -q
```

To run only the numerical foundation, without importing PyVista or VTK:

```powershell
uv run pytest -q tests/test_geometry.py tests/test_gaussian.py
```

The complete suite also tests procedural surfaces, triangulation, imported
files, invalid inputs, normal fallback, and offscreen rendering/picking. Camera
changes and synthetic VTK click, drag, pan, and wheel events exercise the
integration. Offscreen tests require a working VTK graphics context even though
they do not open an interactive window.

Development verification used Python 3.12.9, uv 0.13.9, NumPy 2.5.5,
PyVista 0.49.3, VTK 9.7.2, and pytest 9.2.0 on Windows. The final automated run
passed all **106 tests in 4.08 seconds**. Dependency synchronization and both
command-line entry points also succeeded. No rendering performance measurements
were made.

### Manual verification still required

Automated offscreen tests do not certify an interactive desktop session. Run
the application and verify:

1. The sphere, controls, position marker, and normal arrow look correct.
2. Physical mouse rotation, pan, zoom, reset, click picking, and empty-space
   clicks work, including after camera movement and on the torus.
3. The `o` file dialog opens, cancellation is harmless, and a chosen mesh loads.
4. Keyboard controls and display scaling behave correctly on the target desktop.

## Repository structure

- [src/gaussianpaintbrush/__init__.py](src/gaussianpaintbrush/__init__.py): console entry point.
- [src/gaussianpaintbrush/__main__.py](src/gaussianpaintbrush/__main__.py): module entry point.
- [src/gaussianpaintbrush/geometry.py](src/gaussianpaintbrush/geometry.py): NumPy-only geometry.
- [src/gaussianpaintbrush/gaussian.py](src/gaussianpaintbrush/gaussian.py): basic Gaussian data model.
- [src/gaussianpaintbrush/mesh.py](src/gaussianpaintbrush/mesh.py): mesh preparation, import, hit validation, and VTK picking.
- [src/gaussianpaintbrush/app.py](src/gaussianpaintbrush/app.py): viewer, controls, and debugging markers.
- [tests/](tests/): numerical, mesh, and offscreen application tests.
- [SPECIFICATION.md](SPECIFICATION.md): mathematical requirements and milestone scope.
- [AGENTS.md](AGENTS.md): repository development instructions.

## Limitations and remaining phases

- This is a mesh inspector and numerical foundation, not a finished paintbrush.
- Imported normals are smoothed across shared vertices. Sharp-edge handling,
  mesh repair, and guaranteed outward orientation for arbitrary open or
  nonmanifold meshes are not provided. Normals follow consistently processed
  triangle winding; invalid normals use the local face fallback.
- Debug markers use standard depth testing and may be occluded by geometry.
- Geometry is static; modifying the prepared dataset or transforming its actor
  after preparation is unsupported.
- Desktop appearance, physical input, and file-dialog behavior need the manual
  checks above. Linux has not been tested.

**Next milestone, Phase 2:** single-click Gaussian creation from validated hits,
surface-oriented patches with spatially varying Gaussian opacity, and alignment
verification. A uniform transparent sphere or disk will not count as Gaussian
rendering.

**Phase 3:** continuous strokes, spatial sampling, brush parameters, representation
switching, and controlled fixed-orientation comparison.

**Phase 4:** controlled visual comparisons, alignment statistics, reproducible
performance measurements, and demonstration documentation.

These remaining phases have not been implemented in the current milestone.
