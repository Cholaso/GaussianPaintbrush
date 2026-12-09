from dataclasses import replace

import numpy as np
import pytest

from gaussianpaintbrush.evaluation.coverage import CoverageSettings
from gaussianpaintbrush.evaluation.datasets import load_dataset
from gaussianpaintbrush.evaluation.deviation import measure_deviation
from gaussianpaintbrush.painting import BrushSettings
from gaussianpaintbrush.storage import GaussianStore


def measure(surface, *gaussians, **options):
    store = GaussianStore()
    store.extend(gaussians)
    return measure_deviation(surface, store.records, CoverageSettings(), np.random.default_rng(13), **options)


def at_origin(surface):
    triangle = np.argmin(np.linalg.norm(surface.triangle_centres, axis=1))
    return surface.hit(int(triangle), surface.triangle_centres[triangle])


def test_coplanar_distance_near_zero_and_empty_deviation_undefined():
    plane = load_dataset("plane", 12).surface
    gaussian = BrushSettings(.03).gaussian(at_origin(plane))
    result = measure(plane, gaussian)
    assert result["footprint_samples"] == 32
    assert result["equal_gaussian"]["world"]["max_sampled"] < 1e-14
    assert result["footprint_area"]["normal_compatible_fraction"] == 1.
    empty = measure(plane)
    assert empty["status"] == "empty" and empty["footprint_area"] is None


def test_sphere_footprint_distance_matches_continuous_sphere_within_facet_error():
    sphere = load_dataset("sphere", 64).surface
    pole = int(np.argmax(sphere.vertices[:, 2]))
    triangle = int(np.flatnonzero((sphere.triangles == pole).any(axis=1))[0])
    point = sphere.vertices[pole]
    radius = point[2]
    gaussian = BrushSettings(.045).gaussian(sphere.hit(triangle, point))
    count = 400
    result = measure(sphere, gaussian, samples_per_gaussian=count)
    radial = np.random.default_rng(13).random((count, 2))[:, 0]
    analytic = np.sqrt(radius**2 + radial * (3 * gaussian.su)**2) - radius
    world = result["equal_gaussian"]["world"]
    assert world["mean"] == pytest.approx(analytic.mean(), abs=.0006)
    assert world["max_sampled"] == pytest.approx(analytic.max(), abs=.0006)
    assert result["equal_gaussian"]["normalized"]["mean"] == pytest.approx(world["mean"] / sphere.data.length)


def test_equal_ellipses_share_samples_and_large_footprints_weight_more():
    plane = load_dataset("plane", 12).surface
    large = BrushSettings(.2).gaussian(at_origin(plane))
    rotated = replace(large, orientation=large.orientation @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
    first, second = (measure(plane, gaussian)["equal_gaussian"]["world"] for gaussian in (large, rotated))
    assert first == pytest.approx(second, abs=1e-14)
    small = replace(large, su=.01, sv=.01, epsilon=.0005)
    weighted = measure(plane, large, small, small)
    assert weighted["footprint_area"]["world"]["mean"] > weighted["equal_gaussian"]["world"]["mean"]
    subset = measure(plane, large, small, small, samples_per_gaussian=4, max_gaussians=2)
    assert subset == measure(plane, large, small, small, samples_per_gaussian=4, max_gaussians=2)
    assert subset["gaussians_evaluated"] == 2 and subset["footprint_samples"] == 8
