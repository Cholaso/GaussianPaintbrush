import numpy as np
import pyvista as pv
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.mesh import SurfaceMesh, load_mesh, procedural_mesh


@pytest.fixture(scope="module")
def sphere():
    return procedural_mesh("sphere")


@pytest.mark.parametrize("name", ["sphere", "torus"])
def test_procedural_triangle_mesh_and_normals(name):
    surface = procedural_mesh(name)
    assert surface.data.is_all_triangles
    assert surface.triangles.shape == (surface.data.n_cells, 3)
    assert surface.vertex_normals.shape == surface.vertices.shape
    assert_allclose(np.linalg.norm(surface.vertex_normals, axis=1), 1, atol=1e-12)
    assert np.all(surface.triangles >= 0)
    assert np.all(surface.triangles < len(surface.vertices))


def test_sphere_normals_approximately_radial(sphere):
    radial = sphere.vertices / np.linalg.norm(sphere.vertices, axis=1)[:, None]
    assert np.min(np.sum(radial * sphere.vertex_normals, axis=1)) > 0.995


def test_quad_is_triangulated_without_mutating_input():
    source = pv.Plane(i_resolution=1, j_resolution=1)
    source.point_data["Normals"] = np.tile([1., 0., 0.], (source.n_points, 1))
    surface = SurfaceMesh(source)
    assert source.n_cells == 1
    assert surface.data.n_cells == 2
    assert surface.data.is_all_triangles
    assert_allclose(surface.vertex_normals, np.tile([0, 0, 1], (4, 1)))
    assert_allclose(source.point_data["Normals"][:, 0], 1)


@pytest.mark.parametrize("extension", ["obj", "ply", "stl", "vtp"])
def test_external_mesh_roundtrip(tmp_path, extension):
    path = tmp_path / f"surface.{extension}"
    pv.Sphere(theta_resolution=8, phi_resolution=8).save(path)
    surface = load_mesh(path)
    assert surface.data.is_all_triangles
    assert surface.data.n_cells > 0
    assert_allclose(np.linalg.norm(surface.vertex_normals, axis=1), 1, atol=1e-12)


def test_hit_reconstructs_point_and_interpolates(sphere):
    triangle_index = 71
    weights = np.array([0.2, 0.3, 0.5])
    indices = sphere.triangles[triangle_index]
    position = weights @ sphere.vertices[indices]
    hit = sphere.hit(triangle_index, position)
    assert hit is not None
    assert hit.triangle_index == triangle_index
    assert_allclose(hit.barycentric, weights, atol=1e-12)
    assert_allclose(hit.position, weights @ sphere.vertices[indices])
    blended = weights @ sphere.vertex_normals[indices]
    assert_allclose(hit.normal, blended / np.linalg.norm(blended))


def test_hit_falls_back_to_face_normal():
    surface = SurfaceMesh(pv.Triangle())
    surface.data.point_data["Normals"][:] = 0
    hit = surface.hit(0, surface.vertices[surface.triangles[0]].mean(axis=0))
    assert hit is not None
    assert_allclose(hit.normal, surface.data.cell_data["Normals"][0])


@pytest.mark.parametrize("index,point", [
    (-1, [0, 0, 0]), (1000000, [0, 0, 0]), (0.5, [0, 0, 0]),
    (0, [np.nan, 0, 0]), (0, [100, 100, 100]), (0, [0, 0]),
])
def test_invalid_hit_is_none(sphere, index, point):
    assert sphere.hit(index, point) is None


def test_coplanar_exterior_hit_rejected():
    surface = SurfaceMesh(pv.Triangle())
    triangle = surface.vertices[surface.triangles[0]]
    assert surface.hit(0, np.array([-1, 1, 1]) @ triangle) is None


@pytest.mark.parametrize("data", [
    pv.PolyData(), pv.PolyData([[0., 0., 0.]]), pv.ImageData(),
    pv.PolyData([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]], [3, 0, 1, 2]),
    pv.PolyData([[0., 0., 0.], [np.nan, 0., 0.], [0., 1., 0.]], [3, 0, 1, 2]),
])
def test_invalid_mesh_rejected(data):
    with pytest.raises(ValueError):
        SurfaceMesh(data)


def test_missing_and_unsupported_file_rejected(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        load_mesh(tmp_path / "missing.obj")
    path = tmp_path / "unsupported.xyzabc"
    path.write_text("not a mesh", encoding="utf-8")
    with pytest.raises(ValueError, match="Could not read"):
        load_mesh(path)


def test_unknown_procedural_shape_rejected():
    with pytest.raises(ValueError):
        procedural_mesh("cube")
