"""Cached symmetric normal-difference curvature tensors; NumPy only.

Sign convention S=-dn: outward sphere normals have curvature -1/r. Fits use
unit-length tangent displacements and inverse edge-length normal differences.
This is a smooth-surface estimate, not an estimator for sharp creases.
"""

from dataclasses import dataclass

import numpy as np

from .geometry import FloatArray, finite_array, local_frame


@dataclass(frozen=True)
class CurvatureSample:
    values: FloatArray
    frame: FloatArray
    reliable: bool


class CurvatureField:
    def __init__(self, vertices, triangles, normals):
        vertices = np.asarray(vertices, dtype=np.float64)
        triangles = np.asarray(triangles, dtype=np.int64)
        normals = finite_array(normals, vertices.shape)
        neighbours = [set() for _ in vertices]
        for a, b, c in triangles:
            neighbours[a].update((int(b), int(c)))
            neighbours[b].update((int(a), int(c)))
            neighbours[c].update((int(a), int(b)))
        self.neighbours = tuple(tuple(sorted(row)) for row in neighbours)
        self.tensors = np.zeros((len(vertices), 3, 3))
        self.reliable = np.zeros(len(vertices), dtype=bool)
        for index, adjacent in enumerate(self.neighbours):
            if np.linalg.norm(normals[index]) < 0.99:
                continue
            ring = set(adjacent)
            if len(ring) < 6:
                for neighbour in adjacent:
                    ring.update(self.neighbours[neighbour])
            ring.discard(index)
            ids = np.array(sorted(ring), dtype=int)
            if len(ids) < 3:
                continue
            basis = local_frame(normals[index])[:, :2]
            displacement = (vertices[ids] - vertices[index]) @ basis
            lengths = np.linalg.norm(displacement, axis=1)
            # Never infer smooth curvature across opposite/inconsistent normals.
            usable = (lengths > 0) & (normals[ids] @ normals[index] > 0.25)
            if np.count_nonzero(usable) < 3:
                continue
            lengths = lengths[usable]
            xy = displacement[usable] / lengths[:, None]
            dn = -(normals[ids[usable]] - normals[index]) @ basis / lengths[:, None]
            # Enforce symmetry during least squares, rather than symmetrizing an
            # unconstrained nonsymmetric fit: dn=(a*x+b*y, b*x+c*y).
            design = np.zeros((2 * len(xy), 3))
            design[0::2, :2] = xy
            design[1::2, 1:] = xy
            try:
                abc, _, rank, singular = np.linalg.lstsq(design, dn.ravel(), rcond=1e-8)
            except np.linalg.LinAlgError:
                continue
            residual = np.linalg.norm(design @ abc - dn.ravel())
            if (rank < 3 or singular[-1] < singular[0] * 1e-6
                    or residual > 0.75 * np.linalg.norm(dn) + 1e-12
                    or not np.all(np.isfinite(abc))):
                continue
            a, b, c = abc
            self.tensors[index] = basis @ np.array([[a, b], [b, c]]) @ basis.T
            self.reliable[index] = True

    def at(self, indices, weights, normal) -> CurvatureSample:
        weights = finite_array(weights, (3,))
        basis = local_frame(normal)
        active = weights > 1e-10
        reliable = bool(np.all(self.reliable[np.asarray(indices)[active]]))
        if not reliable:
            # Unknown is flagged, never presented as a verified flat surface.
            return CurvatureSample(np.zeros(2), basis, False)
        tensor = np.einsum("i,ijk->jk", weights, self.tensors[indices])
        tangent = basis[:, :2]
        local = tangent.T @ tensor @ tangent
        values, vectors = np.linalg.eigh((local + local.T) / 2)
        # Nearly isotropic directions are ill-conditioned. Replace the tiny
        # anisotropy (<=1%) by its mean and choose the deterministic tangent frame.
        if abs(values[1] - values[0]) <= max(1e-12, 0.01 * np.max(np.abs(values))):
            return CurvatureSample(np.full(2, values.mean()), basis, True)
        direction = tangent @ vectors[:, 0]
        # Resolve the sign deterministically; second direction enforces det=+1.
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        frame = np.column_stack((direction, np.cross(basis[:, 2], direction), basis[:, 2]))
        return CurvatureSample(values, frame, True)


@dataclass(frozen=True)
class AdaptationSettings:
    tolerance: float = 0.005
    max_children: int = 16
    max_depth: int = 4

    def __post_init__(self):
        if not np.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("Geometric tolerance must be finite and positive.")
        for name, low, high in (("max_children", 1, 64), ("max_depth", 0, 8)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{name} must be an integer in [{low}, {high}].")


@dataclass(frozen=True)
class ScaleResult:
    su: float
    sv: float
    epsilon: float
    estimated_error: float
    tolerance_satisfied: bool


def adaptive_scales(su, sv, epsilon, curvatures, tolerance, minimum, maximum) -> ScaleResult:
    """Constrain three-sigma rectangular support using absolute curvatures."""
    parameters = finite_array([su, sv, epsilon, tolerance, minimum, maximum], (6,))
    if np.any(parameters <= 0) or minimum > maximum:
        raise ValueError("Scales, limits and tolerance must be positive and ordered.")
    k = np.abs(finite_array(curvatures, (2,)))
    scales = np.minimum([su, sv], maximum)
    nonzero = k > 0  # division only where needed; exact planes have no upper bound
    caps = np.full(2, np.inf)
    caps[nonzero] = np.sqrt(2 * tolerance / k[nonzero]) / 3
    scales = np.minimum(scales, caps)
    error = 4.5 * np.dot(k, scales**2)
    if error > tolerance:
        scales *= np.sqrt(tolerance / error)
    scales = np.maximum(scales, minimum)
    error = float(4.5 * np.dot(k, scales**2))
    thickness = min(epsilon, 0.1 * min(scales))
    return ScaleResult(float(scales[0]), float(scales[1]), float(thickness),
                       error, error <= tolerance * (1 + 1e-10))
