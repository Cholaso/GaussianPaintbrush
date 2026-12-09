"""Controlled rebuilds, independent measurements and run provenance."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import islice
import json
from os.path import relpath
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np

from ..construction import PlacementRequest, construct_group
from ..curvature import AdaptationSettings
from ..gaussian import ConstructionStrategy
from ..painting import BrushSettings
from ..project import load_project
from ..storage import GAUSSIAN_DTYPE, STRATEGIES, PlacementStore
from .coverage import CoverageSettings, SampleTree, classify_coverage, coverage_summary, quantile_edges
from .datasets import PROCEDURAL, file_digest, load_dataset, prepare_dataset
from .deviation import boundary_topology, measure_deviation
from .reporting import environment_metadata, generate_figures, write_json, write_summary
from .sampling import SurfaceSampler
from .silhouette import GpuSilhouettes, SilhouetteSettings, camera_views


ADAPTIVE = {ConstructionStrategy.CURVATURE_ADAPTIVE, ConstructionStrategy.CURVATURE_ADAPTIVE_SUBDIVISION}
STREAMS = {"uniform_placements": 0, "curvature_placements": 0, "reference": 1, "footprints": 2}


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: tuple[str, ...] = ("plane", "sphere")
    bunny: str | None = None
    project: str | None = None
    resolution: int = 64
    budgets: tuple[int, ...] = (24,)
    final_budgets: tuple[int, ...] = ()
    strategies: tuple[ConstructionStrategy, ...] = tuple(ConstructionStrategy)
    placement_sampling: tuple[str, ...] = ("uniform",)
    curvature_mix: float = .65
    tolerance_fractions: tuple[float, ...] = ()
    seed: int = 5115
    evaluation_samples: int = 2000
    footprint_samples: int = 24
    max_deviation_gaussians: int | None = 256
    curvature_edges: tuple[float, ...] = (.25, 2., 5.)
    curvature_quantiles: int = 0
    gaussian_curvature_sign: bool = False
    gaussian_curvature_epsilon: float = 1e-6
    # Brush size is a diagonal fraction. Other brush fields are dimensionless.
    brush: BrushSettings = field(default_factory=lambda: BrushSettings(.045))
    max_children: int = 16
    max_depth: int = 4
    coverage: CoverageSettings = field(default_factory=CoverageSettings)
    silhouette: SilhouetteSettings | None = None
    coverage_export: bool = False
    silhouette_export: bool = False
    saved_only: bool = False
    benchmark: str | None = None
    figures: bool = True

    def __post_init__(self):
        if self.project is None and (not self.datasets or not (self.budgets or self.final_budgets)):
            raise ValueError("Synthetic experiments need datasets and at least one placement or final budget.")
        if self.saved_only and not self.project:
            raise ValueError("Saved-only evaluation requires a native project.")
        if self.silhouette_export and self.silhouette is None:
            raise ValueError("Silhouette images require GPU silhouette evaluation.")
        if set(self.datasets) - {*PROCEDURAL, "bunny"}:
            raise ValueError("Unknown reference dataset.")
        if not self.placement_sampling or set(self.placement_sampling) - {"uniform", "curvature"}:
            raise ValueError("Select uniform or curvature sampling, or both.")
        for name in ("budgets", "final_budgets", "evaluation_samples", "footprint_samples"):
            values = getattr(self, name)
            values = values if isinstance(values, (tuple, list)) else (values,)
            if any(type(value) is not int or value < 1 for value in values):
                raise ValueError(f"{name} must contain positive integers.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Random seed must be a nonnegative integer.")
        if not np.isfinite(self.curvature_mix) or not 0 <= self.curvature_mix < 1:
            raise ValueError("Curvature mixture must be in [0, 1).")
        if any(not np.isfinite(x) or x <= 0 for x in (*self.tolerance_fractions, *self.curvature_edges)):
            raise ValueError("Curvature bin edges and construction tolerance fractions must be positive.")
        if tuple(self.curvature_edges) != tuple(sorted(set(self.curvature_edges))):
            raise ValueError("Curvature bin edges must be strictly increasing.")
        if type(self.curvature_quantiles) is not int or not (self.curvature_quantiles == 0
                                                            or 2 <= self.curvature_quantiles <= 100):
            raise ValueError("Use zero (fixed bins) or between 2 and 100 curvature quantiles.")
        if not np.isfinite(self.gaussian_curvature_epsilon) or self.gaussian_curvature_epsilon < 0:
            raise ValueError("Gaussian curvature sign threshold must be finite and nonnegative.")
        AdaptationSettings(max_children=self.max_children, max_depth=self.max_depth)
        if self.max_deviation_gaussians is not None and (
            type(self.max_deviation_gaussians) is not int or self.max_deviation_gaussians < 1
        ):
            raise ValueError("Maximum evaluated Gaussians must be a positive integer or None.")


def _rng(config, name):
    return np.random.default_rng(np.random.SeedSequence([config.seed, STREAMS[name]]))


def _manual_requests(groups):
    for original, row in zip(groups.originals, groups.metadata):
        yield PlacementRequest(original, STRATEGIES[row["strategy"]], AdaptationSettings(
            float(row["tolerance"]), int(row["max_children"]), int(row["max_depth"]),
        ))


def rebuild(surface, requests, strategy, tolerance=None, *, placement_limit, final_target=0, min_originals=0):
    """Rebuild one shared request prefix through the production constructor."""
    groups = PlacementStore()
    elapsed = [0.]
    started = perf_counter()
    for request in islice(requests, placement_limit):
        adaptation = request.adaptation if tolerance is None else replace(request.adaptation, tolerance=tolerance)
        groups.append(construct_group(surface, replace(request, strategy=strategy, adaptation=adaptation)))
        elapsed.append(perf_counter() - started)
        # placement_limit bounds how many requests may be needed to reach the
        # target. The calling runner can reuse this prefix for every sub-budget.
        if final_target and len(groups.gaussians) >= final_target and len(groups) >= min_originals:
            break
    return groups, elapsed


def closest_prefix(offsets, target):
    """Closest nonempty complete-group prefix; break ties toward fewer primitives."""
    if len(offsets) == 1:
        return 0
    right = min(int(np.searchsorted(offsets, target)), len(offsets) - 1)
    left = max(1, right - 1)
    return left if abs(offsets[left] - target) <= abs(offsets[right] - target) else right


def _request_hash(originals, count):
    # The packed storage identifier can change on loading or rebuilding. Hash
    # the original mathematical records and provenance before that field.
    digest = sha256()
    width = GAUSSIAN_DTYPE.fields["identifier"][1]
    for start in range(0, count, 65536):
        records = originals.records[start:min(start + 65536, count)]
        digest.update(records.view(np.uint8).reshape(len(records), -1)[:, :width].tobytes())
    return digest.hexdigest()


def _construction_summary(groups, placements):
    metadata = groups.metadata[:placements]
    limitations = Counter()
    for key, count in enumerate(np.bincount(metadata["limitation_set"])):
        if count:
            for message in groups.limitation_sets[key]:
                limitations[message] += int(count)
    adaptive_ids = [STRATEGIES.index(strategy) for strategy in ADAPTIVE]
    adaptive = metadata[np.isin(metadata["strategy"], adaptive_ids)]
    return {
        "limitations_by_placement": dict(limitations),
        "adaptation_tolerance_world_range": (
            [float(adaptive["tolerance"].min()), float(adaptive["tolerance"].max())] if len(adaptive) else None
        ),
        "request_strategy_counts": {
            strategy.value: int(np.count_nonzero(metadata["strategy"] == index))
            for index, strategy in enumerate(STRATEGIES)
        },
    }


def _evaluate(surface, samples, tree, strata, topology, groups, placements, config, gpu, directory, run_id):
    timings = {}
    records = groups.gaussians.records[:groups.offsets[placements]]
    started = perf_counter()
    codes = classify_coverage(samples, records, config.coverage, surface.data.length, tree=tree)
    curvature, edges, gaussian_curvature = strata
    coverage = coverage_summary(codes, curvature, edges, gaussian_curvature=gaussian_curvature,
                                sign_epsilon=config.gaussian_curvature_epsilon)
    timings["coverage"] = perf_counter() - started
    artifacts = {}
    if config.coverage_export:
        relative = f"coverage/{run_id}.npz"
        path = directory / relative
        path.parent.mkdir(exist_ok=True)
        signed = {} if gaussian_curvature is None else {"gaussian_curvature": gaussian_curvature}
        np.savez_compressed(path, position=samples.positions, triangle=samples.triangles,
                            barycentric=samples.barycentric, normal=samples.normals,
                            curvature_intensity=curvature, classification=codes, **signed)
        artifacts["coverage_samples"] = relative
    started = perf_counter()
    deviation = measure_deviation(surface, records, config.coverage, _rng(config, "footprints"),
                                  samples_per_gaussian=config.footprint_samples,
                                  max_gaussians=config.max_deviation_gaussians, topology=topology)
    timings["deviation"] = perf_counter() - started
    silhouette = gpu if isinstance(gpu, dict) else None
    timings["silhouette"] = None
    if silhouette is None:
        started = perf_counter()
        relative = f"silhouettes/{run_id}"
        try:
            silhouette = gpu.evaluate(records, directory / relative if config.silhouette_export else None)
        except (RuntimeError, ValueError, OSError) as error:
            silhouette = {"status": "error", "reason": str(error)}
        if silhouette["status"] == "measured" and config.silhouette_export:
            artifacts["silhouette_images"] = relative
        timings["silhouette"] = perf_counter() - started
    world_distance = config.coverage.distance_fraction * surface.data.length
    return {
        "original_placements": placements, "final_gaussians": len(records),
        "original_requests_sha256": _request_hash(groups.originals, placements),
        "coverage": coverage, "deviation": deviation, "silhouette": silhouette, "artifacts": artifacts,
        "coverage_parameters": {**asdict(config.coverage), "distance_world": world_distance,
                                "normal_agreement": "orientation-invariant"},
        "timings_seconds": timings, **_construction_summary(groups, placements),
    }


def _compare_dataset(dataset, config, directory, results, project=None):
    surface, info = dataset.surface, dataset.metadata
    metadata = {"dataset": info, "timings_seconds": {}, "project_settings": None}
    start = perf_counter()
    sampler = SurfaceSampler(surface)
    samples = sampler.sample(config.evaluation_samples, _rng(config, "reference"))
    curvature, gaussian_curvature = sampler.curvature_fields(samples)
    edges = quantile_edges(curvature, config.curvature_quantiles) if config.curvature_quantiles else config.curvature_edges
    strata = curvature, edges, gaussian_curvature if config.gaussian_curvature_sign else None
    topology = boundary_topology(surface)
    tree = SampleTree(samples.positions)
    metadata["curvature_stratification"] = {
        "mode": "quantile" if config.curvature_quantiles else "fixed", "edges": list(edges),
        "requested_quantiles": config.curvature_quantiles or None,
        "gaussian_curvature_sign_epsilon": config.gaussian_curvature_epsilon if config.gaussian_curvature_sign else None,
    }
    metadata["evaluation_points_sha256"] = sha256(samples.positions.tobytes()).hexdigest()
    metadata["timings_seconds"]["evaluation_setup"] = perf_counter() - start
    kind = "manual" if project else "synthetic"

    with ExitStack() as stack:
        gpu = {"status": "disabled"}
        if config.silhouette is not None:
            metadata["cameras"] = camera_views(surface, config.silhouette)
            start = perf_counter()
            try:
                gpu = stack.enter_context(GpuSilhouettes(surface, config.silhouette))
            except Exception as error:
                gpu = {"status": "unsupported", "reason": f"{type(error).__name__}: {error}"}
            metadata["timings_seconds"]["silhouette_reference_setup"] = perf_counter() - start

        def record(groups, placements, mode, protocol, target, strategy, tolerance=None, construction=None):
            run_id = f"run-{len(results) + 1:05d}"
            row = _evaluate(surface, samples, tree, strata, topology, groups, placements,
                            config, gpu, directory, run_id)
            row.update(id=run_id, experiment_kind=kind, dataset=info["name"], placement_sampling=mode,
                       comparison=protocol, target_count=target, strategy=strategy,
                       construction_tolerance_fraction=tolerance)
            times = row["timings_seconds"]
            times["construction"] = construction
            times["evaluation"] = sum(value for key, value in times.items()
                                      if key != "construction" and value is not None)
            times["construction_and_evaluation"] = times["evaluation"] + (construction or 0.)
            if protocol == "equal_final":
                row["final_target_signed_error"] = row["final_gaussians"] - target
            results.append(row)

        if project:
            native = project.groups if isinstance(project.groups, PlacementStore) else PlacementStore.from_groups(project.groups)
            metadata["project_settings"] = {
                "brush": asdict(project.brush), "adaptation": asdict(project.adaptation),
                "strategy": project.strategy, "display_alignment": project.alignment,
                "display_representation": project.representation, "camera": project.camera,
            }
            record(native, len(native), "painted", "saved", None, "saved representation")
            if config.saved_only:
                return metadata
            source_count = len(native)
            budgets = config.budgets or (() if config.final_budgets else (source_count,))
            sources = [("painted", lambda: _manual_requests(native))]
        else:
            budgets = config.budgets
            source_count = max((*budgets, *config.final_budgets))
            sources = []
            for mode in dict.fromkeys(config.placement_sampling):
                start = perf_counter()
                probabilities = sampler.probabilities(config.curvature_mix if mode == "curvature" else 0.)
                hits = sampler.sample(source_count, _rng(config, mode + "_placements"),
                                      probabilities=probabilities).hits()
                brush = replace(config.brush, size=config.brush.size * surface.data.length)
                settings = AdaptationSettings(.005 * surface.data.length, config.max_children, config.max_depth)
                requests = [PlacementRequest(replace(brush.gaussian(hit), group_id=index), adaptation=settings)
                            for index, hit in enumerate(hits)]
                sources.append((mode, lambda requests=requests: iter(requests)))
                metadata["timings_seconds"][mode + "_placement_setup"] = perf_counter() - start
        if any(budget > source_count for budget in budgets):
            raise ValueError(f"Requested placement budget exceeds {source_count} available originals.")
        largest = min(source_count, max((*budgets, *config.final_budgets)))
        for mode, requests in sources:
            for strategy in dict.fromkeys(config.strategies):
                strategy = ConstructionStrategy(strategy)
                fractions = config.tolerance_fractions or ((None,) if project else (.005,))
                for fraction in dict.fromkeys(fractions if strategy in ADAPTIVE else (None,)):
                    tolerance = None if fraction is None else fraction * surface.data.length
                    groups, construction = rebuild(surface, requests(), strategy, tolerance, placement_limit=largest,
                                                   min_originals=max(budgets, default=0),
                                                   final_target=max(config.final_budgets, default=0))
                    for budget in dict.fromkeys(budgets):
                        record(groups, budget, mode, "equal_placements", budget, strategy.value,
                               fraction, construction[budget])
                    for target in dict.fromkeys(config.final_budgets):
                        prefix = closest_prefix(groups.offsets, target)
                        record(groups, prefix, mode, "equal_final", target, strategy.value,
                               fraction, construction[prefix])
    return metadata


def run_experiment(config, output, *, progress=None):
    started = perf_counter()
    directory = Path(output)
    report = {"schema_version": 1, "environment": environment_metadata(), "datasets": [], "runs": []}
    directory.mkdir(parents=True, exist_ok=False)
    configuration = {"schema_version": 1, **asdict(config), "random_streams": STREAMS,
                     "default_synthetic_construction_tolerance_fraction": .005}
    configuration["input_path_base"] = "config_directory"
    for field_name in ("bunny", "project", "benchmark"):
        source = configuration[field_name]
        if source is not None:
            try:
                configuration[field_name] = Path(relpath(source, directory)).as_posix()
            except ValueError:  # Windows paths on different drives cannot be relativized.
                configuration[field_name] = str(Path(source).resolve())
    write_json(directory / "config.json", configuration)
    if config.benchmark:
        path = Path(config.benchmark)
        json.loads(path.read_text(encoding="utf-8-sig"))
        copyfile(path, directory / "rendering-benchmark.json")
        report["associated_rendering_benchmark"] = {
            "source": str(path.resolve()), "sha256": file_digest(path), "artifact": "rendering-benchmark.json",
        }
    start = perf_counter()
    project = load_project(config.project) if config.project else None
    if project:
        report["native_project_load_seconds"] = perf_counter() - start
    names = (Path(config.project).name,) if project else dict.fromkeys(config.datasets)
    for name in names:
        if progress is not None:
            progress(name)
        start = perf_counter()
        if project:
            path = Path(config.project)
            dataset = prepare_dataset(name, project.surface, {
                "kind": "native_project", "path": str(path.resolve()), "file_sha256": file_digest(path),
            })
        else:
            dataset = load_dataset(name, config.resolution, config.bunny)
        load_seconds = perf_counter() - start
        entry = _compare_dataset(dataset, config, directory, report["runs"], project)
        entry["timings_seconds"]["mesh_load_and_prepare"] = load_seconds
        report["datasets"].append(entry)
    write_summary(directory / "summary.csv", report["runs"])
    # Keep numerical results even if a later figure export fails.
    report["total_runtime_seconds"] = perf_counter() - started
    write_json(directory / "results.json", report)
    if config.figures:
        report["figures"] = generate_figures(report, directory / "figures")
        report["total_runtime_seconds"] = perf_counter() - started
        write_json(directory / "results.json", report)
    return report
