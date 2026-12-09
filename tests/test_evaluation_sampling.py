import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pyvista as pv
import pytest

from gaussianpaintbrush.evaluation.datasets import PROCEDURAL, load_dataset, procedural_data
from gaussianpaintbrush.evaluation.sampling import SurfaceSampler
from gaussianpaintbrush.mesh import SurfaceMesh


def test_area_sampling_barycentrics_normals_and_seed():
    vertices = [[0., 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [5, 0, 0], [3, 2, 0]]
    surface = SurfaceMesh(pv.PolyData.from_regular_faces(np.array(vertices), np.array([[0, 1, 2], [3, 4, 5]])))
    sampler = SurfaceSampler(surface)
    assert_allclose(sampler.uniform_probabilities, [.2, .8])
    samples = sampler.sample(25000, np.random.default_rng(5))
    assert abs(np.mean(samples.triangles == 1) - .8) < .01
    assert np.all(samples.barycentric >= 0)
    assert_allclose(samples.barycentric.sum(axis=1), 1)
    assert_allclose(samples.barycentric.mean(axis=0), [1/3] * 3, atol=.005)
    assert_allclose(samples.positions, np.einsum("ni,nij->nj", samples.barycentric,
                                                surface.vertices[surface.triangles[samples.triangles]]))
    assert_allclose(samples.normals, np.broadcast_to([0, 0, 1], samples.normals.shape))
    repeated = sampler.sample(50, np.random.default_rng(5))
    assert_array_equal(samples.positions[:50], repeated.positions)
    assert not np.array_equal(samples.positions[:50], sampler.sample(50, np.random.default_rng(6)).positions)


def test_curvature_mixture_keeps_flat_area_and_increases_curved_area():
    plane, _ = procedural_data("plane", 12)
    sphere, _ = procedural_data("sphere", 12)
    sphere.translate([0, 0, 4], inplace=True)
    surface = SurfaceMesh(plane + sphere)
    sampler = SurfaceSampler(surface)
    flat = np.isclose(sampler.triangles[:, :, 2], 0).all(axis=1)
    assert flat.any() and (~flat).any()
    uniform = sampler.uniform_probabilities
    biased = sampler.probabilities(.75)
    assert_allclose(biased[flat], .25 * uniform[flat])
    assert biased[~flat].sum() > uniform[~flat].sum()
    samples = sampler.sample(10000, np.random.default_rng(7), probabilities=biased)
    assert abs(flat[samples.triangles].mean() - biased[flat].sum()) < .01
    only_plane = SurfaceSampler(SurfaceMesh(plane))
    assert_array_equal(only_plane.probabilities(.75), only_plane.uniform_probabilities)
    with pytest.raises(ValueError, match="mixture"):
        sampler.probabilities(1.)


@pytest.mark.parametrize("name", PROCEDURAL)
def test_procedural_meshes_are_repeatable_and_normalized(name):
    first, second = (load_dataset(name, 16) for _ in range(2))
    assert first.metadata == second.metadata
    assert first.metadata["evaluated"]["bounds_diagonal"] == pytest.approx(1)
    original, evaluated = first.metadata["original"], first.metadata["evaluated"]
    assert evaluated["surface_area"] == pytest.approx(original["surface_area"] / original["bounds_diagonal"]**2)
    assert evaluated["vertices"] >= 100
    assert evaluated["triangles"] >= 200


def test_bunny_loader_uses_a_local_file(tmp_path):
    mesh, _ = procedural_data("sphere", 12)
    path = tmp_path / "local-import-fixture.ply"
    mesh.save(path)
    data = load_dataset("bunny", bunny_path=path)
    assert data.metadata["source"]["kind"] == "local_mesh"
    assert len(data.metadata["source"]["file_sha256"]) == 64
    assert data.metadata["evaluated"]["triangles"] == mesh.n_cells
    with pytest.raises(ValueError, match="local polygonal mesh"):
        load_dataset("bunny")


def test_dimensionless_gaussian_curvature_distinguishes_torus_saddle_regions():
    torus = load_dataset("torus", 32)
    sampler = SurfaceSampler(torus.surface)
    points = sampler.sample(3000, np.random.default_rng(43))
    magnitude, signed = sampler.curvature_fields(points)
    radial = np.linalg.norm(points.positions[:, :2], axis=1) * torus.metadata["normalization"]["scale_divisor"]
    assert np.all(signed[radial < .9] < 0)
    assert np.all(signed[radial > 1.1] > 0)
    assert np.all(magnitude > 0)


def test_empty_and_degenerate_surfaces_are_explicitly_rejected():
    with pytest.raises(ValueError, match="finite vertex positions"):
        SurfaceMesh(pv.PolyData())
    data = pv.PolyData.from_regular_faces(np.array([[0., 0, 0], [1, 0, 0], [2, 0, 0]]), np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="Invalid triangle"):
        SurfaceMesh(data)
