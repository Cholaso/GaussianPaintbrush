"""Command-line entry point for datasets, measurement and figure regeneration."""

import argparse
from dataclasses import fields
import json
from pathlib import Path

from ..gaussian import ConstructionStrategy
from ..mesh import SurfaceMesh
from ..painting import BrushSettings
from .coverage import CoverageSettings
from .datasets import PROCEDURAL, prepare_dataset, procedural_data
from .experiments import ExperimentConfig, run_experiment
from .reporting import generate_figures, write_json
from .silhouette import SilhouetteSettings


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    synthetic = commands.add_parser("synthetic", help="Measure generated placement requests.")
    synthetic.add_argument("--datasets", nargs="+", choices=(*PROCEDURAL, "bunny"), default=("plane", "sphere"))
    synthetic.add_argument("--bunny", type=Path, help="Local Stanford Bunny mesh.")
    synthetic.add_argument("--resolution", type=int, default=64)
    synthetic.add_argument("--sampling", nargs="+", choices=("uniform", "curvature"), default=("uniform",))
    synthetic.add_argument("--curvature-mix", type=float, default=.65)
    synthetic.add_argument("--size", type=float, default=.045, help="Brush sigma u as a mesh-diagonal fraction.")
    synthetic.add_argument("--aspect-ratio", type=float, default=1.)
    synthetic.add_argument("--colour", type=float, nargs=3, default=BrushSettings(.045).colour)
    synthetic.add_argument("--opacity", type=float, default=.85)
    synthetic.add_argument("--thickness-ratio", type=float, default=.05)
    synthetic.add_argument("--max-children", type=int, default=16)
    synthetic.add_argument("--max-depth", type=int, default=4)
    project = commands.add_parser("project", help="Measure saved native primitives and optionally rebuild requests.")
    project.add_argument("source", type=Path)
    project.add_argument("--saved-only", action="store_true")
    for command in (synthetic, project):
        command.add_argument("--output", required=True, type=Path, help="Create a new output directory.")
        command.add_argument("--budgets", type=int, nargs="+", default=(24,) if command is synthetic else ())
        command.add_argument("--final-budgets", type=int, nargs="+", default=())
        command.add_argument("--final-only", action="store_true", help="Run only matched-final-count rebuilds.")
        command.add_argument("--strategies", nargs="+", choices=[item.name for item in ConstructionStrategy],
                             default=[item.name for item in ConstructionStrategy])
        command.add_argument("--tolerances", type=float, nargs="+", default=(), metavar="DIAGONAL_FRACTION",
                             help="Sweep these construction tolerances on both adaptive strategies.")
        command.add_argument("--seed", type=int, default=5115)
        command.add_argument("--evaluation-samples", type=int, default=2000)
        command.add_argument("--footprint-samples", type=int, default=24)
        command.add_argument("--max-deviation-gaussians", type=int, default=256, help="Use 0 to measure all.")
        command.add_argument("--curvature-bins", nargs="+", type=float, default=(.25, 2., 5.))
        command.add_argument("--support-sigma", type=float, default=3.)
        command.add_argument("--distance-fraction", type=float, default=.005, help="Coverage mesh-diagonal tolerance.")
        command.add_argument("--normal-angle", type=float, default=30., help="Orientation-invariant angle in degrees.")
        command.add_argument("--export-coverage", action="store_true")
        command.add_argument("--gpu-silhouette", action="store_true")
        command.add_argument("--views", type=int, default=8)
        command.add_argument("--image-size", type=int, nargs=2, default=(384, 384), metavar=("WIDTH", "HEIGHT"))
        command.add_argument("--silhouette-threshold", type=float, default=.05)
        command.add_argument("--view-margin", type=float, default=.25)
        command.add_argument("--export-silhouettes", action="store_true")
        command.add_argument("--benchmark", type=Path, help="Associate existing rendering benchmark JSON.")
        command.add_argument("--no-figures", action="store_true")
    datasets = commands.add_parser("datasets", help="Write deterministic procedural meshes and metadata.")
    datasets.add_argument("--output", required=True, type=Path)
    datasets.add_argument("--datasets", choices=PROCEDURAL, nargs="+", default=PROCEDURAL)
    datasets.add_argument("--resolution", type=int, default=64)
    figures = commands.add_parser("figures", help="Regenerate figures from an existing results JSON.")
    figures.add_argument("results", type=Path)
    figures.add_argument("--output", required=True, type=Path)
    replay = commands.add_parser("replay", help="Run an existing configuration into a new directory.")
    replay.add_argument("config", type=Path)
    replay.add_argument("--output", required=True, type=Path)
    return parser


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _replay(path):
    data = _read_json(path)
    if data["schema_version"] != 1:
        raise ValueError("Unsupported evaluation configuration version.")
    values = {field.name: data[field.name] for field in fields(ExperimentConfig)}
    values["strategies"] = tuple(ConstructionStrategy(value) for value in values["strategies"])
    values["brush"] = BrushSettings(**values["brush"])
    values["coverage"] = CoverageSettings(**values["coverage"])
    if values["silhouette"]:
        values["silhouette"] = SilhouetteSettings(**values["silhouette"])
    return ExperimentConfig(**values)


def _config(args):
    synthetic = args.command == "synthetic"
    if args.final_only and not args.final_budgets:
        raise ValueError("--final-only requires --final-budgets.")
    silhouette = SilhouetteSettings(args.views, *args.image_size, args.silhouette_threshold,
                                    args.view_margin) if args.gpu_silhouette else None
    options = {
        "budgets": () if args.final_only else args.budgets, "final_budgets": args.final_budgets,
        "strategies": tuple(ConstructionStrategy[name] for name in args.strategies),
        "coverage": CoverageSettings(args.support_sigma, args.distance_fraction, args.normal_angle),
        "silhouette": silhouette, "tolerance_fractions": args.tolerances,
        "seed": args.seed, "evaluation_samples": args.evaluation_samples, "footprint_samples": args.footprint_samples,
        "max_deviation_gaussians": None if args.max_deviation_gaussians == 0 else args.max_deviation_gaussians,
        "curvature_edges": args.curvature_bins, "coverage_export": args.export_coverage,
        "silhouette_export": args.export_silhouettes, "figures": not args.no_figures,
        "benchmark": str(args.benchmark.resolve()) if args.benchmark else None,
    }
    if synthetic:
        return ExperimentConfig(
            **options, datasets=args.datasets, bunny=str(args.bunny.resolve()) if args.bunny else None,
            resolution=args.resolution, placement_sampling=args.sampling, curvature_mix=args.curvature_mix,
            max_children=args.max_children, max_depth=args.max_depth,
            brush=BrushSettings(args.size, args.colour, args.opacity, thickness_ratio=args.thickness_ratio,
                                aspect_ratio=args.aspect_ratio),
        )
    return ExperimentConfig(**options, project=str(args.source.resolve()), datasets=(), saved_only=args.saved_only)


def _generate_datasets(args):
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = []
    for name in dict.fromkeys(args.datasets):
        data, resolution = procedural_data(name, args.resolution)
        dataset = prepare_dataset(name, SurfaceMesh(data), {"kind": "procedural"}, resolution, normalize=True)
        mesh_name = name + ".vtp"
        dataset.surface.data.save(args.output / mesh_name)
        metadata.append({**dataset.metadata, "file": mesh_name, "file_coordinates": "evaluated"})
    write_json(args.output / "datasets.json", {"schema_version": 1, "datasets": metadata})
    print(f"Wrote {len(metadata)} reference meshes to {args.output}")


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "datasets":
            _generate_datasets(args)
        elif args.command == "figures":
            figures = generate_figures(_read_json(args.results), args.output)
            print(f"Wrote {len(figures)} figure files to {args.output}")
        else:
            config = _replay(args.config) if args.command == "replay" else _config(args)
            report = run_experiment(config, args.output, progress=lambda name: print(f"Evaluating {name}", flush=True))
            print(f"Wrote {len(report['runs'])} measured configurations to {args.output}")
            if config.silhouette is not None:
                for status, reason in dict.fromkeys(
                    (row["silhouette"]["status"], row["silhouette"].get("reason")) for row in report["runs"]
                ):
                    if status != "measured":
                        print(f"GPU silhouette {status}: {reason}")
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        parser.exit(2, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
