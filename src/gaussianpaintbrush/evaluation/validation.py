"""Controlled boundary cases and fixed-design seed repetitions."""

import csv
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkGenericCell

from ..painting import BrushSettings
from ..storage import GaussianStore
from .coverage import CoverageSettings
from .datasets import load_dataset
from .deviation import boundary_topology, measure_deviation
from .experiments import run_experiment
from .reporting import environment_metadata, write_json


def nearest_hit(surface, target):
    point = [0., 0., 0.]
    cell, sub, squared = reference(-1), reference(0), reference(0.)
    surface.locator.FindClosestPoint(target, point, vtkGenericCell(), cell, sub, squared)
    hit = surface.hit(int(cell), point)
    if hit is None:
        raise RuntimeError("Could not anchor the evaluation placement on the reference mesh.")
    return hit


def boundary_validation(output, *, seed=5115, samples=4096):
    environment = environment_metadata()
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    plane, cylinder = (load_dataset(name, 64).surface for name in ("plane", "cylinder"))
    half_width = float(plane.vertices[:, 0].max())
    radius, height = map(float, cylinder.vertices.max(axis=0)[[0, 2]])
    cases = (
        ("plane_interior", plane, [0, 0, 0], .04),
        ("plane_intersects_edge", plane, [half_width - .10, 0, 0], .04),
        ("plane_large_overspill", plane, [half_width - .03, 0, 0], .08),
        ("cylinder_midwall", cylinder, [radius, 0, 0], .045),
        ("cylinder_overspills_open_end", cylinder, [radius, 0, height - .02], .045),
    )
    settings = CoverageSettings()
    report = {"schema_version": 1, "environment": environment, "seed": seed, "resolution": 64,
              "samples_per_case": samples, "coverage_parameters": asdict(settings), "cases": []}
    topologies = {surface: boundary_topology(surface) for surface in (plane, cylinder)}
    for name, surface, target, size in cases:
        hit = nearest_hit(surface, target)
        store = GaussianStore()
        store.extend((BrushSettings(size * surface.data.length).gaussian(hit),))
        deviation = measure_deviation(surface, store.records, settings, np.random.default_rng(seed),
                                      samples_per_gaussian=samples, topology=topologies[surface])
        report["cases"].append({"case": name, "centre": hit.position.tolist(), "sigma_over_diagonal": size,
                                "deviation": deviation})
    write_json(directory / "results.json", report)
    return report


def repeat_experiment(config, seeds, output, *, progress=None):
    if (len(set(seeds)) < 2 or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or seed < 0 for seed in seeds)):
        raise ValueError("Repeatability requires at least two distinct nonnegative integer seeds.")
    if config.project:
        raise ValueError("The repeatability design requires synthetic placement requests.")
    environment = environment_metadata()
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    metrics = {
        "coverage": lambda row: row["coverage"]["coverage"],
        "rms_over_diagonal": lambda row: row["deviation"]["footprint_area"]["normalized"]["rms"],
        "original_placements": lambda row: row["original_placements"],
        "final_gaussians": lambda row: row["final_gaussians"],
        "construction_seconds": lambda row: row["timings_seconds"]["construction"],
        "mean_silhouette_iou": lambda row: row["silhouette"].get("mean_iou"),
    }
    keys = ("dataset", "placement_sampling", "comparison", "target_count", "strategy",
            "construction_tolerance_fraction")
    groups = {}
    individual = []
    for seed in seeds:
        report = run_experiment(replace(config, seed=seed, figures=False), directory / f"seed-{seed}",
                                progress=(lambda name: progress(f"{name} · seed {seed}")) if progress else None)
        for row in report["runs"]:
            key = tuple(row[name] for name in keys)
            observation = {"seed": seed, "run_id": row["id"], **{name: value(row) for name, value in metrics.items()}}
            groups.setdefault(key, []).append(observation)
            individual.append({**dict(zip(keys, key)), **observation})
    cases = []
    for key, observations in groups.items():
        summary = {}
        for name in metrics:
            values = [row[name] for row in observations if row[name] is not None]
            summary[name] = {"n": len(values), "mean": mean(values) if values else None,
                             "sample_std": stdev(values) if len(values) > 1 else None}
        cases.append({**dict(zip(keys, key)), "measurements": observations, "summary": summary})
    with (directory / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(individual[0]))
        writer.writeheader()
        writer.writerows(individual)
    report = {"schema_version": 1, "environment": environment, "seeds": list(seeds), "cases": cases}
    write_json(directory / "results.json", report)
    return report
