# Surface-Aligned Gaussian Paintbrush

COMP 5115 Geometry Processing. Click a triangle mesh to place a flattened
Gaussian. Rotate the camera or hide the mesh to see how each patch follows
the local tangent plane.

The geometric motivation comes from Guédon and Lepetit's **SuGaR** (CVPR 2024)
and Huang et al.'s **2D Gaussian Splatting** (SIGGRAPH 2024). This project isolates
surface alignment on existing meshes. It does not reconstruct scenes from
photographs, train a model, or reproduce either paper's rendering pipeline.

## Current milestone

Phase 2 adds single-click placement and Gaussian-opacity rendering to the
Phase 1 mesh inspector.

- Desktop PyVista/VTK mesh viewer with a procedural sphere on launch.
- Procedural torus selection and local surface mesh import.
- Camera rotation, panning, zooming, and reset.
- Mesh-restricted nearest-cell picking, with explicit no-hit results.
- Triangle ID, intersection position, barycentric coordinates, and normalized
  interpolated normal displayed for the current selection.
- Red position marker and green normal arrow; both are excluded from picking.
- Independent NumPy functions for barycentric coordinates, face normals, normal
  interpolation, right-handed local frames, and Gaussian covariance.
- Persistent surface-aligned samples with a live count, clear-all control,
  and mesh visibility toggle. A successful mesh change starts a fresh collection.
- One VTK actor renders all Gaussian patches with per-vertex RGBA.
- Deterministic numerical tests and offscreen VTK integration tests.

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
| Left click on mesh | Place one Gaussian at the nearest intersection |
| Left click on empty space | Clear the selection and keep existing Gaussians |
| Left drag | Rotate camera |
| Middle drag | Pan camera |
| Mouse wheel or right drag | Zoom camera |
| `p` | Inspect the surface at the current cursor position |
| `r` | Reset camera (PyVista control) |
| `s` | Select procedural sphere |
| `t` | Select procedural torus |
| `o` | Open local surface mesh using a native Tk file dialog |
| `c` | Clear debugging markers |
| `x` | Clear all Gaussians |
| `m` | Hide or show the mesh, including its triangle edges |
| `q` | Close the window (PyVista control) |

Click detection allows four pixels of movement. A larger movement at any point
in a left-button gesture makes it a camera drag, even if the cursor returns to
its starting position. Placement happens on button release. Holding still or
dragging the camera leaves the count unchanged. Use `p` to inspect a point
without painting, including its position marker and normal arrow. Both picking
gestures work over existing patches and with the mesh hidden. The picker can
temporarily access the hidden surface actor during its synchronous pick,
before the next frame is drawn.

The file dialog uses Python's standard-library tkinter, when available. If the
Python installation lacks Tk/Tcl support, use `--mesh PATH`. Invalid imports
report an error in the viewer and preserve the current mesh. A failed import
at launch leaves the default sphere available. Mesh changes clear selections
and paint, and show the new mesh.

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
normal scale than either tangent scale. Placement sets `su = sv = brush_size`,
where the brush size is 2.5% of the active mesh's bounding-box diagonal.
The normal standard deviation is `epsilon = 0.05 * brush_size`.
Gaussian arrays are copied and marked read-only, and covariance is computed
on demand, avoiding independently mutable redundant covariance data.

## Gaussian rendering

Each hit supplies the exact centre, triangle ID, barycentric weights, and
reference normal. The renderer maps a shared 25 × 25 grid through the stored
tangent axes. Its vertices span ±3 standard deviations along each axis,
with four intervals per standard deviation and a vertex at the centre.
The default orange colour has a peak opacity of 0.85. Each vertex receives
8-bit RGBA with alpha sampled from
`peak_opacity * exp(-0.5 * ((qu/su)**2 + (qv/sv)**2))`. VTK interpolates
these values across unlit polygons. Orbiting changes their apparent width.

Only the drawn vertices receive an offset of `0.02 * min(su, sv)` along the
normal to reduce z-fighting. The stored centre stays at the intersection.
The opaque mesh writes depth and occludes patches behind it. Visible patches
use VTK's translucent polygon pass for blending, including overlapping clicks.
All patches share one non-pickable actor. Inserting a sample appends its mesh
to the batch, copying the current geometry on each insertion.

The patch is planar. Its 3D covariance retains the normal thickness, while
its drawing has zero thickness and becomes edge-on at grazing angles.
Curved surfaces can cut through the patch or leave part of it above the mesh,
especially around the torus's inner rim. The finite grid, 8-bit alpha and
standard VTK blending approximate the opacity field and its composition.

## Test

```powershell
uv run pytest
```

To run only the numerical foundation, without importing PyVista or VTK:

```powershell
uv run pytest -q tests/test_geometry.py tests/test_gaussian.py
```

The complete suite covers mesh import, hit validation, Gaussian construction,
covariance, mesh-relative size, patch orientation, opacity and collection
lifecycle. Synthetic VTK events exercise click, drag, pan, and zoom. A
framebuffer test measures the painted intensity profile, overlap, foreshortening
and occlusion against a known background. These tests require a working VTK
graphics context. On Windows with Python 3.12.9, the Phase 1 baseline passed
106 tests and the Phase 2 suite passed 117. The native module entry point also
opened and closed a viewer window. Offscreen images of both procedural meshes
showed accumulated orange patches with the surface visible and hidden.

### Manual verification still required

Automated offscreen tests do not certify an interactive desktop session. Run
the application and verify:

1. Place a few overlapping samples on the sphere. Check that each physical
   click adds one, dragging rotates, and the soft spots stay attached as you orbit.
2. Hide the mesh with `m`, place another sample, restore the mesh, and check
   the count. Use `p` to inspect the local normal and `x` to clear the paint.
3. Switch to the torus with `t`. Place samples on the inner rim and orbit
   slowly to inspect clipping and depth flicker on the target graphics driver.

## Repository structure

- [src/gaussianpaintbrush/__init__.py](src/gaussianpaintbrush/__init__.py): console entry point.
- [src/gaussianpaintbrush/__main__.py](src/gaussianpaintbrush/__main__.py): module entry point.
- [src/gaussianpaintbrush/geometry.py](src/gaussianpaintbrush/geometry.py): NumPy-only geometry.
- [src/gaussianpaintbrush/gaussian.py](src/gaussianpaintbrush/gaussian.py): Gaussian records, placement from hits, and tangent opacity.
- [src/gaussianpaintbrush/renderer.py](src/gaussianpaintbrush/renderer.py): world-space patch construction and batched VTK rendering.
- [src/gaussianpaintbrush/mesh.py](src/gaussianpaintbrush/mesh.py): mesh preparation, import, hit validation, and VTK picking.
- [src/gaussianpaintbrush/app.py](src/gaussianpaintbrush/app.py): viewer, placement collection, controls, and debugging markers.
- [tests/](tests/): numerical, mesh, and offscreen application tests.
- [SPECIFICATION.md](SPECIFICATION.md): mathematical requirements and milestone scope.
- [AGENTS.md](AGENTS.md): repository development instructions.

## Limitations and remaining phases

- Phase 2 supports individual clicks. Insertion and rendering performance for
  large sample counts have yet to be measured.
- Imported normals are smoothed across shared vertices. Sharp-edge handling,
  mesh repair, and guaranteed outward orientation for arbitrary open or
  nonmanifold meshes are not provided. Normals follow consistently processed
  triangle winding; invalid normals use the local face fallback.
- Debug markers use standard depth testing and may be occluded by geometry.
- Geometry is static; modifying the prepared dataset or transforming its actor
  after preparation is unsupported.
- Desktop appearance, physical input, and file-dialog behavior need the manual
  checks above. Linux has not been tested.

**Next milestone, Phase 3:** continuous strokes, spatial sampling, brush parameters, representation
switching, and controlled fixed-orientation comparison.

**Phase 4:** controlled visual comparisons, alignment statistics, reproducible
performance measurements, and demonstration documentation.

These remaining phases have not been implemented in the current milestone.
