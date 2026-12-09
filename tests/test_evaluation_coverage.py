from dataclasses import replace

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from gaussianpaintbrush.evaluation.coverage import CoverageSettings, classify_coverage, coverage_summary
from gaussianpaintbrush.evaluation.datasets import load_dataset
from gaussianpaintbrush.evaluation.sampling import SurfaceSampler, SurfaceSamples
from gaussianpaintbrush.gaussian import ConstructionStrategy
from gaussianpaintbrush.geometry import local_frame
from gaussianpaintbrush.painting import BrushSettings
from gaussianpaintbrush.storage import GaussianStore


@pytest.fixture
def plane():
    return load_dataset("plane", 12).surface


def samples(points, normals=None):
    points = np.array(points, dtype=float).reshape(-1, 3)
    if normals is None:
        normals = np.broadcast_to([0., 0, 1], points.shape)
    return SurfaceSamples(np.zeros(len(points), dtype=int), np.zeros_like(points), points, np.asarray(normals))


def records(*gaussians):
    store = GaussianStore()
    store.extend(gaussians)
    return store.records


def test_empty_representation_and_complete_planar_coverage(plane):
    reference = SurfaceSampler(plane).sample(200, np.random.default_rng(3))
    gaussian = BrushSettings(1).gaussian(next(reference.hits()))
    settings = CoverageSettings()
    assert_array_equal(classify_coverage(reference, records(), settings, 1), 0)
    assert_array_equal(classify_coverage(reference, records(gaussian), settings, 1), 3)
    with pytest.raises(ValueError, match="at least one"):
        classify_coverage(samples([]), records(), settings, 1)


def test_joint_constraints_and_orientation_invariant_normals(plane):
    hit = next(SurfaceSampler(plane).sample(1, np.random.default_rng(7)).hits())
    gaussian = replace(BrushSettings(.08).gaussian(hit), centre=np.zeros(3), orientation=np.eye(3))
    reference = samples([[0, 0, 0], [0, 0, .02], [0, 0, 0], [1, 0, 0]],
                        [[0, 0, -1], [0, 0, 1], [1, 0, 0], [0, 0, 1]])
    settings = CoverageSettings(distance_fraction=.01)
    assert_array_equal(classify_coverage(reference, records(gaussian), settings, 1), [3, 1, 2, 0])
    wrong_normal = replace(gaussian, strategy=ConstructionStrategy.FIXED_ORIENTATION,
                           orientation=local_frame([1, 0, 0]))
    far = replace(gaussian, centre=np.array([0, 0, .02]))
    assert_array_equal(classify_coverage(samples([[0, 0, 0]]), records(wrong_normal, far), settings, 1), [2])


def test_anisotropy_and_distant_large_footprint(plane):
    hit = next(SurfaceSampler(plane).sample(1, np.random.default_rng(1)).hits())
    long = replace(BrushSettings(.1).gaussian(hit), centre=np.array([4., 0, 0]),
                   orientation=np.eye(3), su=2, sv=.03)
    reference = samples([[0, .01, 0], [0, .09, 0], [0, 0, .25]])
    assert_array_equal(classify_coverage(reference, records(long), CoverageSettings(), 1), [3, 0, 1])


def test_hierarchy_matches_exhaustive_for_rotated_anisotropic_ellipses(plane):
    rng = np.random.default_rng(44)
    normals = rng.normal(size=(1200, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    reference = samples(rng.normal(size=normals.shape), normals)
    hit = next(SurfaceSampler(plane).sample(1, rng).hits())
    gaussian = BrushSettings(.1).gaussian(hit)
    gaussians = records(*(replace(gaussian, strategy=ConstructionStrategy.FIXED_ORIENTATION,
                                  orientation=local_frame(normal), centre=rng.normal(size=3),
                                  su=rng.uniform(.01, .5), sv=rng.uniform(.01, .5))
                          for normal in normals[:45]))
    for tolerance in (.01, .2):
        settings = CoverageSettings(distance_fraction=tolerance, normal_angle_deg=60)
        assert_array_equal(classify_coverage(reference, gaussians, settings, 1),
                           classify_coverage(reference, gaussians, settings, 1, brute_force=True))


def test_curvature_bins_and_cumulative_coverage_summary():
    summary = coverage_summary(np.array([1, 2, 3, 0, 3]), np.array([0, 1, 2, 3, np.nan]), (1., 2.))
    assert summary["footprint_only"] == .8
    assert summary["with_distance"] == .6
    assert summary["coverage"] == .4
    assert [row["samples"] for row in summary["by_curvature"]] == [1, 1, 2, 1]
    assert summary["by_curvature"][-1]["all_constraints"] == 1
