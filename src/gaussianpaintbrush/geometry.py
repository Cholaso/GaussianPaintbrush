"""Numerical geometry in mesh/world coordinates; no visualization dependencies."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def finite_array(value: ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    """Convert and validate a finite array with an exact shape."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"Expected a finite array of shape {shape}.")
    return array


def normalize(vector: ArrayLike) -> FloatArray:
    """Normalize a nonzero 3-vector without overflowing its squared length."""
    vector = finite_array(vector, (3,))
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        raise ValueError("Cannot normalize a zero vector.")
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def _triangle_basis(triangle: ArrayLike) -> tuple[FloatArray, float, FloatArray, FloatArray]:
    triangle = finite_array(triangle, (3, 3))
    with np.errstate(over="ignore", invalid="ignore"):
        edges = triangle[1:] - triangle[0]
    scale = float(np.max(np.abs(edges)))
    if not np.isfinite(scale) or scale == 0:
        raise ValueError("Degenerate or numerically unrepresentable triangle.")
    first, second = edges / scale
    cross = np.cross(first, second)
    # Relative to edge scale, so small but well-shaped triangles remain valid.
    if np.linalg.norm(cross) <= 1e-12:
        raise ValueError("Degenerate or nearly collinear triangle.")
    return triangle[0], scale, first, second


def face_normal(triangle: ArrayLike) -> FloatArray:
    """Return the unit normal consistent with the triangle's winding."""
    _, _, first, second = _triangle_basis(triangle)
    return normalize(np.cross(first, second))


def barycentric_coordinates(point: ArrayLike, triangle: ArrayLike) -> FloatArray:
    """Return (alpha, beta, gamma); exterior coplanar points may have negatives.

    Reject degenerate triangles and points farther than 1e-7 edge scales from
    the triangle plane. Cross products avoid subtracting nearly equal Gram
    matrix terms. Errors are explicit ValueErrors, never NaN coordinates.
    """
    point = finite_array(point, (3,))
    origin, scale, first, second = _triangle_basis(triangle)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = (point - origin) / scale
    if not np.all(np.isfinite(delta)):
        raise ValueError("Point is numerically unrepresentable in this triangle.")
    cross = np.cross(first, second)
    if abs(np.dot(delta, normalize(cross))) > 1e-7:
        raise ValueError("Point does not lie on the triangle plane.")
    denominator = np.dot(cross, cross)
    beta = np.dot(np.cross(delta, second), cross) / denominator
    gamma = np.dot(np.cross(first, delta), cross) / denominator
    return finite_array([1 - beta - gamma, beta, gamma], (3,))


def interpolate_normal(
    vertex_normals: ArrayLike,
    barycentric: ArrayLike,
    fallback_normal: ArrayLike | None = None,
) -> FloatArray:
    """Normalize the barycentric blend of unit vertex normals.

    Invalid or cancelling vertex normals use the face-normal fallback. Invalid
    barycentric weights are programmer errors and are never hidden by fallback.
    """
    weights = finite_array(barycentric, (3,))
    if not np.isclose(weights.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError("Barycentric weights must sum to one.")
    try:
        normals = finite_array(vertex_normals, (3, 3))
        lengths = np.linalg.norm(normals, axis=1)
        if not np.allclose(lengths, 1, atol=1e-6, rtol=0):
            raise ValueError("Vertex normals must have unit length.")
        blended = weights @ normals
        if np.linalg.norm(blended) <= 1e-12:
            raise ValueError("Interpolated normal cancels to zero.")
        return normalize(blended)
    except ValueError:
        if fallback_normal is None:
            raise ValueError("No valid interpolated or fallback normal.") from None
        return normalize(fallback_normal)


def local_frame(normal: ArrayLike) -> FloatArray:
    """Construct right-handed R=[u,v,n], with its third axis along normal."""
    n = normalize(normal)
    auxiliary = np.eye(3)[np.argmin(np.abs(n))]
    u = normalize(np.cross(auxiliary, n))
    v = normalize(np.cross(n, u))
    return np.column_stack((u, v, n))


def gaussian_covariance(
    orientation: ArrayLike, su: float, sv: float, epsilon: float
) -> FloatArray:
    """Compute R diag(su**2,sv**2,epsilon**2) R.T for a proper rotation.

    Reject scales whose covariance cannot be represented as positive definite
    in float64, as well as nonpositive/nonfinite scales.
    """
    rotation = finite_array(orientation, (3, 3))
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0):
        raise ValueError("Orientation must be orthonormal.")
    if not np.isclose(np.linalg.det(rotation), 1, atol=1e-10, rtol=0):
        raise ValueError("Orientation must be right-handed.")
    scales = finite_array([su, sv, epsilon], (3,))
    if np.any(scales <= 0):
        raise ValueError("Gaussian standard deviations must be positive.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        variances = scales**2
        covariance = (rotation * variances) @ rotation.T
    if not np.all(np.isfinite(covariance)) or np.any(variances == 0):
        raise ValueError("Scale squares must be finite and representably positive.")
    covariance = covariance * 0.5 + covariance.T * 0.5
    if np.linalg.eigvalsh(covariance)[0] <= 0:
        raise ValueError("Covariance is not numerically positive definite.")
    return covariance
