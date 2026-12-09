"""Area-uniform and curvature-biased sampling on a prepared triangle surface."""

from dataclasses import dataclass

import numpy as np

from ..mesh import SurfaceHit


@dataclass(frozen=True)
class SurfaceSamples:
    triangles: np.ndarray
    barycentric: np.ndarray
    positions: np.ndarray
    normals: np.ndarray

    def __len__(self):
        return len(self.triangles)

    def hits(self):
        for triangle, point, weights, normal in zip(
            self.triangles, self.positions, self.barycentric, self.normals
        ):
            yield SurfaceHit(int(triangle), point, weights, normal)


class SurfaceSampler:
    def __init__(self, surface):
        self.surface = surface
        self.triangles = surface.vertices[surface.triangles]
        first, second = (self.triangles[:, 1:] - self.triangles[:, :1]).transpose(1, 0, 2)
        crosses = np.cross(first, second)
        double_areas = np.linalg.norm(crosses, axis=1)
        if not np.isfinite(double_areas.sum()) or np.any(double_areas <= 0):
            raise ValueError("Sampling requires finite triangles with positive surface area.")
        self.face_normals = crosses / double_areas[:, None]
        self.uniform_probabilities = double_areas / double_areas.sum()

    def _samples(self, ids, weights):
        points = np.einsum("ni,nij->nj", weights, self.triangles[ids])
        normals = np.einsum("ni,nij->nj", weights, self.surface.vertex_normals[self.surface.triangles[ids]])
        lengths = np.linalg.norm(normals, axis=1)
        valid = lengths > 1e-12
        normals[valid] /= lengths[valid, None]
        normals[~valid] = self.face_normals[ids[~valid]]
        return SurfaceSamples(ids, weights, points, normals)

    def probabilities(self, curvature_mix=0.):
        if not np.isfinite(curvature_mix) or not 0 <= curvature_mix < 1:
            raise ValueError("Curvature mixture must be in [0, 1).")
        if curvature_mix == 0:
            return self.uniform_probabilities
        centroids = self._samples(np.arange(len(self.triangles)), np.full((len(self.triangles), 3), 1 / 3))
        intensity = self.curvature_intensity(centroids)
        # Flat and unavailable estimates contribute only to the uniform component.
        biased = self.uniform_probabilities * np.where(intensity > 1e-10, intensity, 0)
        if not biased.sum():
            return self.uniform_probabilities
        return (1 - curvature_mix) * self.uniform_probabilities + curvature_mix * biased / biased.sum()

    def sample(self, count, rng, *, probabilities=None):
        if type(count) is not int or count <= 0:
            raise ValueError("Surface sample count must be a positive integer.")
        probabilities = self.uniform_probabilities if probabilities is None else np.asarray(probabilities)
        if (probabilities.shape != self.uniform_probabilities.shape
                or np.any(probabilities < 0) or not np.isclose(probabilities.sum(), 1)):
            raise ValueError("Expected one normalized sampling probability per triangle.")
        cumulative = np.cumsum(probabilities)
        cumulative[-1] = 1.
        # One row per request keeps smaller budgets exact prefixes of larger ones.
        choice, first, second = rng.random((count, 3)).T
        ids = np.searchsorted(cumulative, choice, side="right")
        root = np.sqrt(first)
        return self._samples(ids, np.column_stack((1 - root, root * (1 - second), root * second)))

    def curvature_intensity(self, samples):
        """Return diag * max(|k1|, |k2|), with NaN for unreliable estimates."""
        return self.curvature_fields(samples)[0]

    def curvature_fields(self, samples):
        """Return dimensionless principal magnitude and signed Gaussian curvature."""
        principal = np.full((len(samples), 2), np.nan)
        for index, hit in enumerate(samples.hits()):
            curvature = self.surface.curvature_at(hit)
            if curvature.reliable:
                principal[index] = curvature.values
        diagonal = self.surface.data.length
        return np.max(np.abs(principal), axis=1) * diagonal, np.prod(principal * diagonal, axis=1)
