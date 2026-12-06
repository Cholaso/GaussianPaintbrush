"""Prepared triangle surfaces and mesh-restricted VTK picking."""

from dataclasses import dataclass
from pathlib import Path
import heapq

import numpy as np
import pyvista as pv
from numpy.typing import ArrayLike, NDArray
from vtkmodules.vtkRenderingCore import vtkCellPicker
from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

from .curvature import CurvatureField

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
        if not np.isfinite(self.data.length) or self.data.length <= 0:
            raise ValueError("Mesh extent must be finite and positive.")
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
        # PyVista's .faces accessor exports VTK connectivity each time. Cache
        # prepared indices once; picking and local projection are hot paths.
        self._triangles = np.array(self.data.faces.reshape(-1,4)[:,1:],dtype=np.int64)
        self._triangles.setflags(write=False)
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
        self.curvature = CurvatureField(self.vertices, self.triangles, self.vertex_normals)
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(self.data)
        self.locator.BuildLocator()
        # Only cross manifold edges. Vertex-only connections and ambiguous
        # non-manifold junctions are not a safe route for child projection.
        edge_cells = {}
        for index, (a, b, c) in enumerate(self.triangles):
            for edge in ((a,b), (b,c), (c,a)):
                edge_cells.setdefault(tuple(sorted(edge)), []).append(index)
        adjacent = [[] for _ in self.triangles]
        for cells in edge_cells.values():
            if len(cells) == 2:
                a, b = cells
                adjacent[a].append(b)
                adjacent[b].append(a)
        self.triangle_neighbours = tuple(tuple(sorted(row)) for row in adjacent)
        self.triangle_centres = self.vertices[self.triangles].mean(axis=1)
        self.face_normals = np.asarray(self.data.cell_data["Normals"])
        self.triangle_neighbour_costs = tuple(tuple(float(np.linalg.norm(
            self.triangle_centres[index]-self.triangle_centres[other])) for other in row)
            for index,row in enumerate(self.triangle_neighbours))
        geometry = self.vertices[self.triangles]
        self._origins = geometry[:,0]
        edges = geometry[:,1:] - self._origins[:,None,:]
        self._edge_scales = np.max(np.abs(edges),axis=(1,2))
        self._first,self._second = (edges/self._edge_scales[:,None,None]).transpose(1,0,2)
        self._crosses = np.cross(self._first,self._second)
        self._cross_squares = np.einsum("ij,ij->i",self._crosses,self._crosses)

    def curvature_at(self, hit: SurfaceHit):
        return self.curvature.at(self.triangles[hit.triangle_index], hit.barycentric, hit.normal)

    def project_local(self, target, parent: SurfaceHit, radius: float) -> SurfaceHit | None:
        """Intersect a parent-normal line with a bounded local manifold patch.

        Locator bounds prune triangles; an edge-connected Dijkstra neighbourhood
        prevents nearest-point snapping across thin shells/folds. Opposing faces,
        long geodesic detours, multiple separated intersections and excessive
        projection distances are rejected conservatively.
        """
        from vtkmodules.vtkCommonCore import vtkIdList
        target = finite_array(target, (3,))
        if not np.isfinite(radius) or radius <= 0:
            return None
        ids = vtkIdList()
        bounds = np.column_stack((target-radius, target+radius)).ravel()
        self.locator.FindCellsWithinBounds(bounds, ids)
        candidates = {ids.GetId(i) for i in range(ids.GetNumberOfIds())}
        start = parent.triangle_index
        initial = float(np.linalg.norm(self.triangle_centres[start] - parent.position))
        # Account for coarse triangles without admitting arbitrarily remote folds.
        edge_allowance = float(np.max(np.linalg.norm(
            self.vertices[self.triangles[start]] - parent.position, axis=1)))
        budget = 2 * radius + edge_allowance
        queue = [(initial, start)]
        distances = {start: initial}
        local = []
        visited = 0
        while queue and visited < 4096:
            distance, index = heapq.heappop(queue)
            if distance != distances[index] or distance > budget:
                continue
            visited += 1
            if self.face_normals[index] @ parent.normal < 0.25:
                continue
            if index in candidates:
                local.append(index)
            for neighbour,edge_cost in zip(self.triangle_neighbours[index],self.triangle_neighbour_costs[index]):
                cost = distance + edge_cost
                if cost < distances.get(neighbour, np.inf) and cost <= budget:
                    distances[neighbour] = cost
                    heapq.heappush(queue, (cost, neighbour))
        if not local or (visited >= 4096 and queue):
            return None
        # Batched version of the cross-product barycentric formula. Mesh
        # degeneracy was already checked at preparation; use cached scaled bases.
        local = np.array(sorted(local),dtype=int)
        normals = self.face_normals[local]
        step = np.einsum("ij,ij->i",normals,self._origins[local]-target)/(normals@parent.normal)
        points = target+step[:,None]*parent.normal
        delta = (points-self._origins[local])/self._edge_scales[local,None]
        beta = np.einsum("ij,ij->i",np.cross(delta,self._second[local]),self._crosses[local])/self._cross_squares[local]
        gamma = np.einsum("ij,ij->i",np.cross(self._first[local],delta),self._crosses[local])/self._cross_squares[local]
        weights = np.column_stack((1-beta-gamma,beta,gamma))
        accepted = ((abs(step) <= radius) & np.all(weights >= -1e-7,axis=1)
                    & np.all(weights <= 1+1e-7,axis=1))
        points,local,step = points[accepted],local[accepted],step[accepted]
        if not len(local):
            return None
        best = int(np.argmin(abs(step)))
        if np.any(np.linalg.norm(points-points[best],axis=1) > 1e-6*self.data.length):
            return None
        hit = self.hit(int(local[best]),points[best])
        return hit if hit is not None and hit.normal @ parent.normal > .25 else None

    @property
    def vertices(self) -> FloatArray:
        return np.asarray(self.data.points, dtype=np.float64)

    @property
    def triangles(self) -> NDArray[np.int64]:
        return self._triangles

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
        self.locator = surface.locator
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
