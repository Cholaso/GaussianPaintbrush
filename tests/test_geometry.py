import numpy as np
import pytest
from numpy.testing import assert_allclose

from gaussianpaintbrush.geometry import (
    barycentric_coordinates, face_normal, gaussian_covariance, interpolate_normal,
    local_frame, normalize,
)


@pytest.mark.parametrize("weights", [
    [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.5, 0],
    [0, 0.2, 0.8], [0.4, 0, 0.6], [0.2, 0.3, 0.5],
])
@pytest.mark.parametrize("scale", [1e-9, 1, 1e9])
def test_barycentric_reconstructs_vertices_edges_and_interior(weights, scale):
    triangle = scale * np.array([[1, -2, 3], [3, -1, 4], [2, 1, 2]], dtype=float)
    point = np.array(weights) @ triangle
    actual = barycentric_coordinates(point, triangle)
    assert_allclose(actual, weights, atol=1e-14)
    assert_allclose(actual.sum(), 1, atol=1e-14)
    assert_allclose(actual @ triangle, point, atol=1e-14 * scale)


def test_exterior_point_has_negative_weight():
    assert_allclose(
        barycentric_coordinates([2, 0, 0], [[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        [-1, 2, 0],
    )


@pytest.mark.parametrize("triangle", [
    [[0, 0, 0]] * 3,
    [[0, 0, 0], [1, 0, 0], [2, 0, 0]],
    [[0, 0, 0], [0, 0, 0], [0, 1, 0]],
    [[0, 0, 0], [1, 0, 0], [2, 1e-15, 0]],
    [[0, 0, 0], [np.nan, 0, 0], [0, 1, 0]],
])
def test_degenerate_triangles_fail_explicitly(triangle):
    with pytest.raises(ValueError):
        barycentric_coordinates([0, 0, 0], triangle)
    with pytest.raises(ValueError):
        face_normal(triangle)


@pytest.mark.parametrize("point", [[0, 0, 1], [np.inf, 0, 0], [0, 0]])
def test_invalid_point_rejected(point):
    with pytest.raises(ValueError):
        barycentric_coordinates(point, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])


def test_interpolation_uses_vertex_normals_and_renormalizes():
    normals = np.eye(3)
    result = interpolate_normal(normals, [0.2, 0.3, 0.5], [0, 0, -1])
    assert_allclose(result, normalize([0.2, 0.3, 0.5]))
    assert_allclose(np.linalg.norm(result), 1)
    assert_allclose(interpolate_normal(normals, [0, 1, 0]), [0, 1, 0])


@pytest.mark.parametrize("normals,weights", [
    ([[1, 0, 0], [-1, 0, 0], [0, 1, 0]], [0.5, 0.5, 0]),
    (np.zeros((3, 3)), [0.2, 0.3, 0.5]),
    ([[np.nan, 0, 0], [0, 0, 1], [0, 0, 1]], [0.2, 0.3, 0.5]),
])
def test_invalid_interpolated_normal_uses_face_fallback(normals, weights):
    assert_allclose(interpolate_normal(normals, weights, [0, 0, 3]), [0, 0, 1])
    with pytest.raises(ValueError):
        interpolate_normal(normals, weights)
    with pytest.raises(ValueError):
        interpolate_normal(normals, weights, [0, 0, 0])


def test_invalid_barycentric_weights_are_not_hidden_by_normal_fallback():
    with pytest.raises(ValueError):
        interpolate_normal(np.eye(3), [0, 0, 0], [0, 0, 1])


@pytest.mark.parametrize("normal", [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 2, 3], [-0.8, 0.1, 0.2], [1e-15, 1, 1e-15],
    [1e250, -2e250, 1e250], [1e-250, 2e-250, 1e-250],
])
def test_frame_invariants(normal):
    rotation = local_frame(normal)
    u, v, n = rotation.T
    assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-14)
    assert_allclose(np.linalg.det(rotation), 1, atol=1e-14)
    assert_allclose(n, normalize(normal), atol=1e-14)
    assert_allclose(np.cross(u, v), n, atol=1e-14)
    assert_allclose([u @ n, v @ n], 0, atol=1e-14)


@pytest.mark.parametrize("normal", [[0, 0, 0], [np.nan, 0, 1], [0, np.inf, 1], [1, 0]])
def test_invalid_normal_rejected(normal):
    with pytest.raises(ValueError):
        normalize(normal)
    with pytest.raises(ValueError):
        local_frame(normal)


def test_covariance_symmetry_eigenvalues_and_orientation():
    rotation = local_frame([1, 2, -3])
    scales = np.array([0.4, 0.2, 0.01])
    covariance = gaussian_covariance(rotation, *scales)
    assert_allclose(covariance, covariance.T, atol=1e-15)
    values, vectors = np.linalg.eigh(covariance)
    assert np.all(values > 0)
    assert_allclose(values, np.sort(scales**2), rtol=1e-12)
    # Check each principal direction, not just unordered eigenvalues.
    for axis, variance in zip(rotation.T, scales**2):
        assert_allclose(covariance @ axis, variance * axis, atol=1e-15)
    assert_allclose(abs(vectors[:, 0] @ rotation[:, 2]), 1, atol=1e-12)


@pytest.mark.parametrize("scales", [
    [0, 1, 0.01], [1, -1, 0.01], [1, 1, 0], [1, 1, np.inf],
    [np.nan, 1, 0.01], [1e200, 1, 0.01], [1, 1, 1e-200],
])
def test_invalid_scales_rejected(scales):
    with pytest.raises(ValueError):
        gaussian_covariance(np.eye(3), *scales)


@pytest.mark.parametrize("orientation", [np.zeros((3, 3)), np.diag([1, 1, -1]), np.eye(2)])
def test_invalid_rotation_rejected(orientation):
    with pytest.raises(ValueError):
        gaussian_covariance(orientation, 1, 1, 0.05)
