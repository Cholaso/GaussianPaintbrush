from dataclasses import replace

import numpy as np
import pytest

from gaussianpaintbrush.evaluation.coverage import CoverageSettings
from gaussianpaintbrush.evaluation.datasets import load_dataset
from gaussianpaintbrush.evaluation.deviation import measure_deviation
from gaussianpaintbrush.evaluation.validation import nearest_hit
from gaussianpaintbrush.geometry import local_frame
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


@pytest.mark.parametrize(("edge_clearance", "size"), ((.2, .03), (.10, .04), (.015, .18)))
def test_planar_boundary_distance_matches_clipping_an_independent_uniform_disk(edge_clearance, size):
    plane = load_dataset("plane", 12).surface
    upper = plane.vertices.max(axis=0)
    gaussian = BrushSettings(size).gaussian(nearest_hit(plane, [upper[0] - edge_clearance, 0., 0.]))
    count = 1600
    result = measure(plane, gaussian, samples_per_gaussian=count)["footprint_area"]
    u, v = np.random.default_rng(13).random((count, 2)).T
    angle = 2 * np.pi * v
    offsets = (3 * size * np.sqrt(u))[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    xy = (gaussian.centre + offsets @ local_frame([0, 0, 1])[:, :2].T)[:, :2]
    clipped = np.clip(xy, -upper[:2], upper[:2])
    expected = np.linalg.norm(xy - clipped, axis=1)
    rms = np.sqrt(np.mean(expected**2))
    assert result["world"]["rms"] == pytest.approx(rms, abs=1e-14)
    assert result["tangential_residual"]["world"]["rms"] == pytest.approx(rms, abs=1e-14)
    assert result["normal_displacement"]["world"]["rms"] < 1e-14
    assert result["boundary_associated"]["sample_count"] == np.count_nonzero(expected)
    if rms:
        assert result["boundary_associated"]["squared_distance_fraction"] == pytest.approx(1.)


def test_open_cylinder_axial_overspill_is_tangential():
    cylinder = load_dataset("cylinder", 64).surface
    radius, height = cylinder.vertices.max(axis=0)[[0, 2]]
    middle, end = (measure(cylinder, BrushSettings(.045).gaussian(nearest_hit(cylinder, [radius, 0., z])),
                           samples_per_gaussian=1000)["equal_gaussian"] for z in (0., height - .02))
    assert middle["boundary_associated"]["sample_fraction"] == 0
    assert end["boundary_associated"]["sample_fraction"] > .3
    assert end["tangential_residual"]["world"]["rms"] > middle["tangential_residual"]["world"]["rms"] + .02
    for result in (middle, end):
        squared = sum(result[key]["world"]["rms"]**2 for key in ("normal_displacement", "tangential_residual"))
        assert squared == pytest.approx(result["world"]["rms"]**2, abs=1e-12)
