import json
from statistics import stdev

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from gaussianpaintbrush.evaluation.__main__ import _replay
from gaussianpaintbrush.evaluation.datasets import load_dataset
from gaussianpaintbrush.evaluation.experiments import ExperimentConfig, run_experiment
from gaussianpaintbrush.evaluation.local import LocalConfig, run_local, sample_local_region
from gaussianpaintbrush.evaluation.sampling import SurfaceSampler
from gaussianpaintbrush.evaluation.validation import nearest_hit, repeat_experiment
from gaussianpaintbrush.gaussian import ConstructionStrategy
from gaussianpaintbrush.painting import BrushSettings


def test_local_region_is_area_sampled_from_the_requested_neighbourhood():
    plane = load_dataset("plane", 12).surface
    sampler = SurfaceSampler(plane)
    original = BrushSettings(.04, aspect_ratio=2).gaussian(nearest_hit(plane, [0., 0., 0.]))
    samples = sample_local_region(sampler, original, 3., 5000, np.random.default_rng(27))
    local = (samples.positions - original.centre) @ original.orientation
    radius_squared = (local[:, 0] / original.su)**2 + (local[:, 1] / original.sv)**2
    assert radius_squared.max() <= 9.
    assert (radius_squared <= 1.).mean() == pytest.approx(1/9, abs=.013)
    again = sample_local_region(sampler, original, 3., 5000, np.random.default_rng(27))
    assert_array_equal(again.positions, samples.positions)


def test_local_comparison_uses_same_denominators_and_respects_caps(tmp_path):
    config = LocalConfig(datasets=("sphere",), resolution=16, size_fractions=(.065,), tolerance_fractions=(.002,),
                         child_budgets=(2, 4), depth_budgets=(1, 2), evaluation_samples=160, footprint_samples=8)
    report = run_local(config, tmp_path / "local")
    baseline, *children = report["runs"]
    assert baseline["final_gaussians"] == 1 and baseline["projection_attempts"] == 0
    assert len(children) == 4
    for row in children:
        assert row["final_gaussians"] <= min(row["max_children"], 2**row["max_depth"])
        assert row["region_coverage"]["samples"] == baseline["region_coverage"]["samples"] == 160
        assert row["centre_coverage"]["samples"] == baseline["centre_coverage"]["samples"]
        assert 0 <= row["projection_failures"] <= row["projection_attempts"]
        assert row["budget_limited"]
    assert (tmp_path / "local/figures/local-footprint-gaps.pdf").is_file()


def test_portable_config_round_trip_from_another_working_directory(tmp_path, monkeypatch):
    benchmark = tmp_path / "input" / "benchmark.json"
    benchmark.parent.mkdir()
    benchmark.write_text("{}", encoding="utf-8")
    config = ExperimentConfig(datasets=("plane",), resolution=8, budgets=(1,), evaluation_samples=10,
                              footprint_samples=2, benchmark=str(benchmark), figures=False,
                              strategies=(ConstructionStrategy.SURFACE_ALIGNED,))
    directory = tmp_path / "results" / "run"
    run_experiment(config, directory)
    config_file = directory / "config.json"
    data = json.loads(config_file.read_text())
    assert data["benchmark"] == "../../input/benchmark.json"
    monkeypatch.chdir(benchmark.parent)
    recovered = _replay(config_file)
    assert recovered.benchmark == str(benchmark)
    report = run_experiment(recovered, tmp_path / "replayed")
    assert report["associated_rendering_benchmark"]["sha256"]
    assert "git_dirty" in report["environment"]


def test_repetitions_group_measurements_by_design_and_report_sample_standard_deviation(tmp_path):
    config = ExperimentConfig(datasets=("sphere",), resolution=8, budgets=(2,), evaluation_samples=40,
                              footprint_samples=2, strategies=(ConstructionStrategy.SURFACE_ALIGNED,), figures=False)
    report = repeat_experiment(config, [15, 16, 17], tmp_path / "repeat")
    case, = report["cases"]
    assert [row["seed"] for row in case["measurements"]] == [15, 16, 17]
    values = [row["coverage"] for row in case["measurements"]]
    assert case["summary"]["coverage"]["mean"] == pytest.approx(np.mean(values))
    assert case["summary"]["coverage"]["sample_std"] == pytest.approx(stdev(values))
    runs = [json.loads((tmp_path / "repeat" / f"seed-{seed}" / "results.json").read_text()) for seed in (15, 16, 17)]
    assert len({run["datasets"][0]["evaluation_points_sha256"] for run in runs}) == 3
    assert len({run["runs"][0]["original_requests_sha256"] for run in runs}) == 3
