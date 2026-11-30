"""Prepared triangle surfaces and mesh-restricted VTK picking."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import ArrayLike, NDArray
from vtkmodules.vtkRenderingCore import vtkCellPicker
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

from .geometry import (
    FloatArray, barycentric_coordinates, face_normal, finite_array, interpolate_normal,
)


@dataclass(frozen=True, eq=False)
class SurfaceHit:
    triangle_index: int
    position: FloatArray
    barycentric: FloatArray
    normal: FloatArray


class SurfaceMesh:
    """Own a prepared PolyData; VTK cell IDs are exactly triangle row IDs.

    Do not mutate the prepared dataset or apply actor transforms. All geometry
    and picking use these same world coordinates and topology.
    """

    def __init__(self, data: pv.PolyData):
        if not isinstance(data, pv.PolyData):
            raise ValueError("Expected a polygonal surface mesh, not a volume or scene.")
        if data.n_points == 0 or not np.all(np.isfinite(data.points)):
            raise ValueError("Mesh must contain finite vertex positions.")
        surface = data.triangulate(pass_verts=False, pass_lines=False, inplace=False)
        if surface.n_cells == 0 or not surface.is_all_triangles:
            raise ValueError("Mesh contains no triangle surface.")
        # Keep static prepared coordinates in float64 so repeated stroke picks
        # do not convert the entire vertex array from float32 for each hit.
        surface.points = np.asarray(surface.points, dtype=np.float64)
        triangles = surface.faces.reshape(-1, 4)[:, 1:]
        # Reject invalid surfaces before sending them to normal computation.
        # The scale-relative check also works on tiny meshes.
        for index, triangle in enumerate(surface.points[triangles]):
            try:
                face_normal(triangle)
            except ValueError as error:
                raise ValueError(f"Invalid triangle {index}: {error}") from error
        # Force recomputation rather than trusting stale normals from a file.
        for attributes in (surface.point_data, surface.cell_data):
            if "Normals" in attributes:
                del attributes["Normals"]
        self.data = surface.compute_normals(
            point_normals=True, cell_normals=True, split_vertices=False,
            consistent_normals=True, auto_orient_normals=False, inplace=False,
        )
        normals = np.asarray(self.data.point_data["Normals"], dtype=np.float64)
        lengths = np.linalg.norm(normals, axis=1)
        if not np.all(np.isfinite(lengths)):
            raise ValueError("Mesh normal computation produced nonfinite normals.")
        valid = lengths > 1e-12
        normals[valid] /= lengths[valid, None]
        # Undefined normals (e.g. unused vertices) stay zero. A hit involving
        # them uses the face-normal fallback instead of returning invalid data.
        normals[~valid] = 0
        self.data.point_data["Normals"] = normals
        # Cache connected regions once; a stroke must not bridge separate shells.
        parent = np.arange(self.data.n_points)

        def root(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for a, b, c in self.triangles:
            parent[root(b)] = root(a)
            parent[root(c)] = root(a)
        self.triangle_regions = np.array([root(t[0]) for t in self.triangles])

    @property
    def vertices(self) -> FloatArray:
        return np.asarray(self.data.points, dtype=np.float64)

    @property
    def triangles(self) -> NDArray[np.int64]:
        return np.asarray(self.data.faces.reshape(-1, 4)[:, 1:], dtype=np.int64)

    @property
    def vertex_normals(self) -> FloatArray:
        return np.asarray(self.data.point_data["Normals"], dtype=np.float64)

    def hit(self, triangle_index: int, position: ArrayLike) -> SurfaceHit | None:
        """Validate a picked cell/point; malformed intersections are no-hit."""
        if not isinstance(triangle_index, (int, np.integer)):
            return None
        if triangle_index < 0 or triangle_index >= self.data.n_cells:
            return None
        indices = self.triangles[triangle_index]
        triangle = self.vertices[indices]
        try:
            point = finite_array(position, (3,))
            weights = barycentric_coordinates(point, triangle)
            if np.any(weights < -1e-7) or np.any(weights > 1 + 1e-7):
                return None
            normal = interpolate_normal(
                self.vertex_normals[indices], weights, face_normal(triangle)
            )
        except ValueError:
            return None
        return SurfaceHit(triangle_index, point.copy(), weights, normal)


def procedural_mesh(name: str = "sphere") -> SurfaceMesh:
    if name == "sphere":
        data = pv.Sphere(radius=1.0, theta_resolution=48, phi_resolution=48)
    elif name == "torus":
        data = pv.ParametricTorus(
            ringradius=1.0, crosssectionradius=0.35, u_res=64, v_res=32
        )
    else:
        raise ValueError(f"Unknown procedural mesh: {name}")
    return SurfaceMesh(data)


def load_mesh(path: str | Path) -> SurfaceMesh:
    """Load a local surface file; no downloads or dataset dependencies."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise ValueError(f"Mesh file does not exist: {path}")
    try:
        data = pv.read(path)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise ValueError(f"Could not read mesh '{path.name}': {error}") from error
    return SurfaceMesh(data)


class SurfacePicker:
    def __init__(self, surface: SurfaceMesh, actor: pv.Actor):
        self.surface = surface
        self.actor = actor
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(1e-6)
        # Only the underlying surface can intercept a pick.
        self.picker.PickFromListOn()
        self.picker.InitializePickList()
        self.picker.AddPickList(actor)
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(surface.data)
        self.locator.BuildLocator()
        self.picker.AddLocator(self.locator)

    def pick(self, x: float, y: float, renderer: pv.Renderer) -> SurfaceHit | None:
        if not np.all(np.isfinite([x, y])):
            return None
        # vtkCellPicker skips hidden props. Expose the mesh only during the
        # synchronous CPU pick; no frame is drawn with this temporary state.
        visible = self.actor.visibility
        try:
            if not visible:
                self.actor.visibility = True
            picked = self.picker.Pick(float(x), float(y), 0, renderer)
        finally:
            if not visible:
                self.actor.visibility = False
        if not picked:
            return None
        if self.picker.GetActor() != self.actor:
            return None
        return self.surface.hit(self.picker.GetCellId(), self.picker.GetPickPosition())
