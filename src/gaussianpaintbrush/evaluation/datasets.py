"""Offline reference meshes and explicit coordinate transforms."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pyvista as pv

from ..mesh import SurfaceMesh, load_mesh


PROCEDURAL = ("plane", "sphere", "cylinder", "torus")


@dataclass
class Dataset:
    surface: SurfaceMesh
    metadata: dict


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def mesh_statistics(surface):
    dimensions = np.ptp(surface.vertices, axis=0)
    triangles = surface.vertices[surface.triangles]
    first, second = (triangles[:, 1:] - triangles[:, :1]).transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(first, second), axis=1) / 2
    return {
        "vertices": len(surface.vertices), "triangles": len(triangles),
        "surface_area": float(area.sum()), "bounds_dimensions": dimensions.tolist(),
        "bounds_diagonal": float(np.linalg.norm(dimensions)),
    }


def mesh_digest(surface):
    digest = hashlib.sha256()
    digest.update(np.asarray(surface.vertices, dtype="<f8").tobytes())
    digest.update(np.asarray(surface.triangles, dtype="<i8").tobytes())
    return digest.hexdigest()


def _grid(points, wrap_first=False, wrap_second=False):
    rows, columns, _ = points.shape
    i, j = np.indices((rows - (not wrap_first), columns - (not wrap_second)))
    a = i * columns + j
    b = ((i + 1) % rows) * columns + j
    c = ((i + 1) % rows) * columns + ((j + 1) % columns)
    d = i * columns + ((j + 1) % columns)
    faces = np.stack([a, b, c, a, c, d], axis=-1).reshape(-1, 3)
    return pv.PolyData.from_regular_faces(points.reshape(-1, 3), faces)


def procedural_data(name, resolution):
    if type(resolution) is not int or resolution < 8:
        raise ValueError("Procedural resolution must be an integer of at least 8.")
    r = resolution
    circle = np.linspace(0, 2 * np.pi, r, endpoint=False)
    if name == "plane":
        x, y = np.meshgrid(np.linspace(-1, 1, r + 1), np.linspace(-1, 1, r + 1), indexing="ij")
        return _grid(np.stack((x, y, np.zeros_like(x)), axis=-1)), {"x": r, "y": r}
    if name == "sphere":
        return pv.Sphere(radius=1, theta_resolution=r, phi_resolution=r), {"theta": r, "phi": r}
    if name == "cylinder":
        theta, z = np.meshgrid(circle, np.linspace(-1, 1, r // 2 + 1), indexing="ij")
        return _grid(np.stack((np.cos(theta), np.sin(theta), z), axis=-1), wrap_first=True), {
            "azimuth": r, "height": r // 2, "caps": False,
        }
    if name == "torus":
        theta, phi = np.meshgrid(circle, np.linspace(0, 2 * np.pi, r // 2, endpoint=False), indexing="ij")
        radius = 1 + .35 * np.cos(phi)
        return _grid(np.stack((radius * np.cos(theta), radius * np.sin(theta), .35 * np.sin(phi)),
                              axis=-1), wrap_first=True, wrap_second=True), {"major": r, "minor": r // 2}
    raise ValueError(f"Unknown procedural dataset: {name}")


def load_dataset(name, resolution=64, bunny_path=None):
    if name == "bunny":
        if bunny_path is None or not Path(bunny_path).is_file():
            raise ValueError("The bunny dataset requires a local polygonal mesh via --bunny.")
        source = {"kind": "local_mesh", "path": str(bunny_path), "file_sha256": file_digest(bunny_path)}
        return prepare_dataset(name, load_mesh(bunny_path), source, normalize=True)
    data, mesh_resolution = procedural_data(name, resolution)
    return prepare_dataset(name, SurfaceMesh(data), {"kind": "procedural"}, mesh_resolution, normalize=True)


def prepare_dataset(name, surface, source, resolution=None, *, normalize=False):
    original = mesh_statistics(surface)
    origin = np.zeros(3)
    scale = 1.
    if normalize:
        origin = surface.vertices.min(axis=0) + np.asarray(original["bounds_dimensions"]) / 2
        scale = original["bounds_diagonal"]
        data = pv.PolyData.from_regular_faces((surface.vertices - origin) / scale, surface.triangles)
        surface = SurfaceMesh(data)
    return Dataset(surface, {
        "name": name, "source": source, "mesh_resolution": resolution, "original": original,
        "evaluated": mesh_statistics(surface), "mesh_sha256": mesh_digest(surface),
        "normalization": {"enabled": normalize, "origin": origin.tolist(), "scale_divisor": scale},
    })
