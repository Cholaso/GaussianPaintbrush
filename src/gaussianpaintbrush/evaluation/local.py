"""Isolated placements and coverage of their requested mesh footprints."""

import csv
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from ..construction import PlacementRequest, construct_group
from ..curvature import AdaptationSettings
from ..gaussian import ConstructionStrategy
from ..painting import BrushSettings
from ..storage import GaussianStore
from .coverage import CoverageSettings, SampleTree, classify_coverage, summarize_coverage
from .datasets import load_dataset
from .deviation import boundary_topology, measure_deviation
from .reporting import environment_metadata, write_json
from .sampling import SurfaceSampler, SurfaceSamples
from .validation import nearest_hit


SITES = {
    "sphere": (("equator", (1., 0., 0.)),),
    "cylinder": (("midwall", (1., 0., 0.)),),
    "torus": (("outer rim", (1.35, 0., 0.)), ("inner rim", (.65, 0., 0.))),
}
STRATEGIES = (ConstructionStrategy.CURVATURE_ADAPTIVE, ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION)


@dataclass(frozen=True)
class LocalConfig:
    datasets: tuple[str, ...] = tuple(SITES)
    resolution: int = 64
    size_fractions: tuple[float, ...] = (.03, .065)
    tolerance_fractions: tuple[float, ...] = (.002, .008)
    child_budgets: tuple[int, ...] = (4, 16)
    depth_budgets: tuple[int, ...] = (1, 4)
    seed: int = 5115
    evaluation_samples: int = 2400
    footprint_samples: int = 128
    coverage: CoverageSettings = field(default_factory=CoverageSettings)

    def __post_init__(self):
        if not self.datasets or set(self.datasets) - SITES.keys() or len(set(self.datasets)) != len(self.datasets):
            raise ValueError("Select distinct local meshes from sphere, cylinder and torus.")
        for name in ("size_fractions", "tolerance_fractions", "child_budgets", "depth_budgets"):
            values = getattr(self, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be nonempty and contain distinct values.")
        if any(not np.isfinite(x) or x <= 0 for x in (*self.size_fractions, *self.tolerance_fractions)):
            raise ValueError("Local sizes and tolerances must be finite and positive.")
        for children, depth in product(self.child_budgets, self.depth_budgets):
            AdaptationSettings(max_children=children, max_depth=depth)
        if any(type(x) is not int or x < 1 for x in (self.evaluation_samples, self.footprint_samples)):
            raise ValueError("Local sample counts must be positive integers.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Random seed must be a nonnegative integer.")


def _region_coordinates(samples, original):
    local = (samples.positions - original.centre) @ original.orientation
    radius = np.linalg.norm(local[:, :2] / [original.su, original.sv], axis=1)
    return local, radius


def sample_local_region(sampler, original, support_sigma, count, rng):
    """Uniform area on the same-facing mesh inside the requested elliptic cylinder."""
    surface = sampler.surface
    axes = original.orientation
    normal = axes[:, 2]
    semiaxes = support_sigma * np.array([original.su, original.sv])
    height = float(semiaxes.max())
    extent = np.linalg.norm(axes[:, :2] * semiaxes, axis=1) + height * np.abs(normal)
    triangles = sampler.triangles
    lower, upper = original.centre - extent, original.centre + extent
    same_region = surface.triangle_regions == surface.triangle_regions[original.triangle_index]
    candidates = same_region & ((triangles.max(axis=1) >= lower) & (triangles.min(axis=1) <= upper)).all(axis=1)
    probabilities = sampler.uniform_probabilities * candidates
    probabilities /= probabilities.sum()
    batches = {name: [] for name in SurfaceSamples.__dataclass_fields__}
    remaining = count
    for _ in range(128):
        trial = sampler.sample(min(max(256, 3 * remaining), 32768), rng, probabilities=probabilities)
        local, radius = _region_coordinates(trial, original)
        inside = (radius <= support_sigma) & (np.abs(local[:, 2]) <= height) & (trial.normals @ normal >= .5)
        ids = np.flatnonzero(inside)[:remaining]
        for name, values in batches.items():
            values.append(getattr(trial, name)[ids])
        remaining -= len(ids)
        if remaining == 0:
            return SurfaceSamples(**{name: np.concatenate(values) for name, values in batches.items()})
    raise RuntimeError("Could not draw the requested number of local reference samples.")


class _ProjectionCounter:
    def __init__(self, surface):
        self.surface = surface
        self.attempts = self.failures = 0

    def __getattr__(self, name):
        return getattr(self.surface, name)

    def project_local(self, *args):
        hit = self.surface.project_local(*args)
        self.attempts += 1
        self.failures += hit is None
        return hit


def run_local(config, output, *, progress=None):
    environment = environment_metadata()
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", {"schema_version": 1, **asdict(config)})
    report = {"schema_version": 1, "environment": environment, "datasets": [], "sites": [], "runs": []}
    visual_cases = []
    maximum_size, minimum_tolerance = max(config.size_fractions), min(config.tolerance_fractions)
    largest_budget = (max(config.child_budgets), max(config.depth_budgets))
    for dataset in config.datasets:
        if progress:
            progress(dataset)
        reference_dataset = load_dataset(dataset, config.resolution)
        surface = reference_dataset.surface
        report["datasets"].append(reference_dataset.metadata)
        diagonal = surface.data.length
        topology = boundary_topology(surface)
        sampler = SurfaceSampler(surface)
        for site, target in SITES[dataset]:
            transform = reference_dataset.metadata["normalization"]
            hit = nearest_hit(surface, (np.asarray(target) - transform["origin"]) / transform["scale_divisor"])
            site_index = len(report["sites"])
            curvature = surface.curvature_at(hit)
            report["sites"].append({"dataset": dataset, "site": site, "original_centre": hit.position.tolist(),
                                    "triangle": hit.triangle_index, "barycentric": hit.barycentric.tolist(),
                                    "principal_curvatures": curvature.values.tolist() if curvature.reliable else None})
            visual = {"dataset": dataset, "site": site, "panels": []}
            for size_index, size in enumerate(config.size_fractions):
                original = BrushSettings(size * diagonal).gaussian(hit)
                samples = sample_local_region(sampler, original, config.coverage.support_sigma,
                                              config.evaluation_samples,
                                              np.random.default_rng([config.seed, 1, site_index, size_index]))
                coordinates, radii = _region_coordinates(samples, original)
                tree = SampleTree(samples.positions)
                for tolerance in config.tolerance_fractions:
                    for strategy in STRATEGIES:
                        # Child and depth caps only affect the subdivision strategy.
                        budgets = (largest_budget,) if strategy == STRATEGIES[0] else product(
                            config.child_budgets, config.depth_budgets)
                        for children, depth in budgets:
                            request = PlacementRequest(original, strategy, AdaptationSettings(tolerance * diagonal,
                                                                                             children, depth))
                            proxy = _ProjectionCounter(surface)
                            start = perf_counter()
                            group = construct_group(proxy, request)
                            elapsed = perf_counter() - start
                            store = GaussianStore()
                            store.extend(group.gaussians)
                            records = store.records
                            codes = classify_coverage(samples, records, config.coverage, diagonal, tree=tree)
                            centre = summarize_coverage(codes[radii <= 1.])
                            centre_sample = SurfaceSamples(np.array([hit.triangle_index]), hit.barycentric[None, :],
                                                           hit.position[None, :], hit.normal[None, :])
                            centre_code = classify_coverage(centre_sample, records, config.coverage, diagonal,
                                                            brute_force=True)[0]
                            deviation = measure_deviation(
                                surface, records, config.coverage, np.random.default_rng([config.seed, 2, site_index]),
                                samples_per_gaussian=config.footprint_samples, max_gaussians=None, topology=topology)
                            report["runs"].append({
                                "dataset": dataset, "site": site, "strategy": strategy.value,
                                "size_fraction": size, "tolerance_fraction": tolerance, "max_children": children,
                                "max_depth": depth, "final_gaussians": len(records), "construction_seconds": elapsed,
                                "projection_attempts": proxy.attempts, "projection_failures": proxy.failures,
                                "budget_limited": any(text.startswith("Subdivision budget") for text in group.limitations),
                                "limitations": list(group.limitations), "region_coverage": summarize_coverage(codes),
                                "centre_coverage": centre, "original_centre_classification": int(centre_code),
                                "deviation": deviation,
                            })
                            if (size, tolerance, (children, depth)) == (maximum_size, minimum_tolerance, largest_budget):
                                visual["panels"].append((strategy.value, original, coordinates, codes, records.copy()))
            visual_cases.append(visual)
    write_json(directory / "results.json", report)
    rows = []
    for run in report["runs"]:
        row = {key: value for key, value in run.items() if not isinstance(value, (dict, list))}
        for name in ("region_coverage", "centre_coverage"):
            row[name] = run[name]["all_constraints"]
            row[name + "_samples"] = run[name]["samples"]
        row["area_weighted_rms_over_diagonal"] = run["deviation"]["footprint_area"]["normalized"]["rms"]
        rows.append(row)
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    from .local_figures import generate_local_figures

    generate_local_figures(report, visual_cases, config, directory / "figures")
    return report
