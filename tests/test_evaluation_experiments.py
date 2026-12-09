from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from gaussianpaintbrush.construction import PlacementRequest, construct_group
from gaussianpaintbrush.curvature import AdaptationSettings
from gaussianpaintbrush.evaluation.coverage import CoverageSettings
from gaussianpaintbrush.evaluation.datasets import load_dataset
from gaussianpaintbrush.evaluation.experiments import ExperimentConfig, closest_prefix, rebuild, run_experiment
from gaussianpaintbrush.evaluation.sampling import SurfaceSampler
from gaussianpaintbrush.evaluation.silhouette import SilhouetteSettings, camera_views, compare_masks
from gaussianpaintbrush.gaussian import ConstructionStrategy
from gaussianpaintbrush.painting import BrushSettings
from gaussianpaintbrush.project import ProjectData, save_project


def test_mask_iou_missing_excess_and_degenerate_cases():
    reference = np.array([[1, 1], [0, 0]], dtype=bool)
    identical = compare_masks(reference, reference)
    assert identical["iou"] == 1 and identical["missing_fraction"] == identical["excess_fraction"] == 0
    opposite = compare_masks(reference, ~reference)
    assert opposite["iou"] == 0 and opposite["missing_fraction"] == opposite["excess_fraction"] == 1
    overlap = compare_masks(reference, [[1, 0], [1, 0]])
    assert overlap["iou"] == pytest.approx(1 / 3)
    assert overlap["missing_fraction"] == overlap["excess_fraction"] == .5
    assert compare_masks([[0]], [[0]])["iou"] is None
    assert compare_masks([[0]], [[1]])["excess_fraction"] is None
    assert compare_masks([[0]], [[1]])["iou"] == 0


def test_camera_views_repeatable_and_valid_for_one_planar_view():
    plane = load_dataset("plane", 12).surface
    settings = SilhouetteSettings(views=1)
    views = camera_views(plane, settings)
    assert views == camera_views(plane, settings)
    camera = views[0]
    assert camera["position"][2] != camera["target"][2]
    assert 0 < camera["clipping_range"][0] < camera["clipping_range"][1]


def test_rebuilding_changes_only_strategy_and_explicit_tolerance_on_requests():
    surface = load_dataset("sphere", 12).surface
    original = next(SurfaceSampler(surface).sample(1, np.random.default_rng(19)).hits())
    brush = BrushSettings(.045, (.2, .4, .6), opacity=.35, aspect_ratio=1.4)
    request = PlacementRequest(brush.gaussian(original), adaptation=AdaptationSettings(.007, 8, 3))
    originals = []
    for strategy in ConstructionStrategy:
        built, elapsed = rebuild(surface, iter((request,)), strategy, .003, placement_limit=1)
        group = built[0]
        originals.append(built.originals.records)
        assert group.request.strategy == strategy
        assert group.request.adaptation == AdaptationSettings(.003, 8, 3)
        assert elapsed[0] == 0 and elapsed[1] >= elapsed[0]
        assert group.gaussians[0].colour == brush.colour
    for records in originals[1:]:
        assert_array_equal(records, originals[0])
    assert request.adaptation.tolerance == .007


def test_equal_final_prefix_keeps_whole_groups_and_breaks_ties_low():
    offsets = np.array([0, 5, 11, 17])
    assert [closest_prefix(offsets, target) for target in (1, 5, 8, 9, 11, 99)] == [1, 1, 1, 2, 2, 3]
    assert closest_prefix(np.array([0]), 5) == 0


def _numerical_rows(report):
    return [{key: value for key, value in row.items() if key != "timings_seconds"} for row in report["runs"]]


def test_experiment_sweep_is_reproducible_and_writes_auditable_outputs(tmp_path):
    config = ExperimentConfig(
        datasets=("sphere",), resolution=12, budgets=(3,), final_budgets=(6,),
        placement_sampling=("uniform", "curvature"), tolerance_fractions=(.002, .01),
        coverage=CoverageSettings(distance_fraction=.007), evaluation_samples=90, footprint_samples=4,
        max_children=4, max_deviation_gaussians=4, figures=False, coverage_export=True,
    )
    first, second = (run_experiment(config, tmp_path / name) for name in ("one", "two"))
    assert _numerical_rows(first) == _numerical_rows(second)
    assert len(first["runs"]) == 24
    for mode in ("uniform", "curvature"):
        rows = [row for row in first["runs"] if row["placement_sampling"] == mode]
        equal_placement = [row for row in rows if row["comparison"] == "equal_placements"]
        assert len({row["original_requests_sha256"] for row in equal_placement}) == 1
        assert {row["original_placements"] for row in equal_placement} == {3}
        for row in rows:
            if row["comparison"] == "equal_final":
                assert row["final_target_signed_error"] == row["final_gaussians"] - 6
            assert row["coverage_parameters"]["distance_fraction"] == .007
            assert row["coverage"]["samples"] == 90
    assert first["datasets"][0]["evaluation_points_sha256"] == second["datasets"][0]["evaluation_points_sha256"]
    configuration = json.loads((tmp_path / "one" / "config.json").read_text())
    assert configuration["random_streams"]["reference"] != configuration["random_streams"]["uniform_placements"]
    assert (tmp_path / "one" / "summary.csv").exists()
    stored = json.loads((tmp_path / "one" / "results.json").read_text())
    assert _numerical_rows(stored) == _numerical_rows(first)
    row = stored["runs"][0]
    with np.load(tmp_path / "one" / row["artifacts"]["coverage_samples"]) as points:
        assert points["classification"].shape == (90,)
        assert (points["classification"] == 3).mean() == row["coverage"]["coverage"]


@pytest.mark.parametrize("extension", (".gpaint", ".gpaint.json"))
def test_saved_native_projects_preserve_bytes_and_evaluate_original_requests(tmp_path, extension):
    surface = load_dataset("plane", 12).surface
    brush = BrushSettings(.04, opacity=.4)
    requests = [PlacementRequest(replace(brush.gaussian(hit), group_id=index),
                                 adaptation=AdaptationSettings(.001 + index * .002))
                for index, hit in enumerate(SurfaceSampler(surface).sample(2, np.random.default_rng(13)).hits())]
    groups = [construct_group(surface, request) for request in requests]
    source = tmp_path / ("painted" + extension)
    save_project(source, ProjectData(surface, groups, brush, ConstructionStrategy.SURFACE_ALIGNED, AdaptationSettings()))
    original = source.read_bytes()
    configuration = ExperimentConfig(project=str(source), datasets=(), budgets=(), evaluation_samples=40,
                                     footprint_samples=4, figures=False)
    report = run_experiment(configuration, tmp_path / "manual")
    saved, *comparisons = report["runs"]
    assert saved["strategy"] == "saved representation" and saved["timings_seconds"]["construction"] is None
    assert len(comparisons) == 4
    assert all(row["experiment_kind"] == "manual" for row in report["runs"])
    assert all(row["original_requests_sha256"] == saved["original_requests_sha256"] for row in comparisons)
    assert comparisons[-1]["adaptation_tolerance_world_range"] == [.001, .003]
    assert report["datasets"][0]["dataset"]["normalization"]["enabled"] is False
    assert source.read_bytes() == original


def test_empty_native_project_does_not_report_zero_deviation(tmp_path):
    surface = load_dataset("plane", 12).surface
    source = tmp_path / "empty.gpaint"
    save_project(source, ProjectData(surface, [], BrushSettings(.04),
                                    ConstructionStrategy.SURFACE_ALIGNED, AdaptationSettings()))
    config = ExperimentConfig(project=str(source), datasets=(), budgets=(), evaluation_samples=10, figures=False)
    report = run_experiment(config, tmp_path / "manual")
    assert len(report["runs"]) == 5
    for row in report["runs"]:
        assert row["coverage"]["coverage"] == 0
        assert row["deviation"]["equal_gaussian"] is None
