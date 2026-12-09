"""Machine-readable exports and headless publication figures."""

from collections import defaultdict
import csv
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import subprocess
import sys


def write_json(path, data):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def environment_metadata():
    packages = {}
    for package in ("gaussianpaintbrush", "numpy", "vtk", "pyvista", "pyopengl", "matplotlib", "pillow"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    try:
        git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"],
                             cwd=Path(__file__).resolve().parents[3], text=True, capture_output=True,
                             timeout=5, check=False)
        commit = git.stdout.strip() if not git.returncode else None
    except (OSError, subprocess.TimeoutExpired):
        commit = None
    return {
        "python": sys.version, "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor() or None, "logical_cpus": os.cpu_count(),
        "packages": packages, "git_commit": commit,
    }


def write_summary(path, runs):
    base = ("id", "experiment_kind", "dataset", "placement_sampling", "comparison", "target_count", "strategy",
            "construction_tolerance_fraction", "original_placements", "final_gaussians", "final_target_signed_error",
            "original_requests_sha256")
    rows = []
    for run in runs:
        row = {key: run.get(key) for key in base}
        row.update({f"{key}_seconds": value for key, value in run["timings_seconds"].items()})
        coverage = run["coverage"]
        for key in ("samples", "footprint_only", "with_distance", "all_constraints"):
            row["coverage_" + key] = coverage[key]
        deviation = run["deviation"]
        row["deviation_gaussians_evaluated"] = deviation["gaussians_evaluated"]
        row["deviation_footprint_samples"] = deviation["footprint_samples"]
        row["deviation_status"] = deviation["status"]
        for weighting in ("equal_gaussian", "footprint_area"):
            for units in ("world", "normalized"):
                for stat in ("mean", "rms", "median", "p95", "p99", "max_sampled"):
                    results = deviation[weighting]
                    row[f"deviation_{weighting}_{units}_{stat}"] = results[units][stat] if results else None
        silhouette = run["silhouette"]
        row.update(silhouette_status=silhouette["status"], silhouette_mean_iou=silhouette.get("mean_iou"),
                   silhouette_std_iou=silhouette.get("std_iou"), silhouette_min_iou=silhouette.get("min_iou"))
        rows.append(row)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else base)
        writer.writeheader()
        writer.writerows(rows)


STRATEGY_COLOURS = {
    "fixed orientation": "#626d7c", "surface aligned": "#0072b2", "curvature adaptive": "#00875d",
    "curvature adaptive subdivision": "#d55e00", "saved representation": "#8e589e",
}
MARKERS = {"equal_placements": "o", "equal_final": "s", "saved": "^"}
PROTOCOLS = {"equal_placements": "Equal original placements", "equal_final": "Matched final count",
             "saved": "Saved project"}


def generate_figures(report, directory):
    # Import only when figures are requested. This keeps CPU measurements free
    # from any display or plotting backend initialization.
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def coverage(run):
        return run["coverage"]["coverage"]

    def deviation(run):
        values = run["deviation"]["equal_gaussian"]
        return values["normalized"]["p95"] if values else None

    def tolerance(run):
        return run["construction_tolerance_fraction"]

    def final_count(run):
        return run["final_gaussians"]

    def strategy(run):
        return run["strategy"]

    def curvature(run):
        data = []
        for row in run["coverage"]["by_curvature"]:
            if row.get("unreliable"):
                label = "Unavailable"
            elif row["upper"] is None:
                label = f"≥{row['lower']:g}"
            else:
                label = f"{row['lower']:g}–{row['upper']:g}"
            if row["samples"]:
                data.append((label, row["all_constraints"]))
        return data

    # Each symbol is one run (or one run-bin). Facets preserve dataset and
    # placement protocol, so different settings are never averaged together.
    specs = (
        ("coverage-by-strategy", "Construction strategy", "Surface coverage", strategy, coverage, "", "%"),
        ("deviation-by-strategy", "Construction strategy", "P95 deviation / mesh diagonal",
         strategy, deviation, "", "%"),
        ("coverage-vs-final-count", "Final Gaussian count", "Surface coverage", final_count, coverage, "log", "%"),
        ("deviation-vs-final-count", "Final Gaussian count", "P95 deviation / mesh diagonal",
         final_count, deviation, "log", "%"),
        ("coverage-vs-deviation", "P95 deviation / mesh diagonal", "Surface coverage",
         deviation, coverage, "%", "%"),
        ("tolerance-vs-deviation", "Construction tolerance / mesh diagonal", "P95 deviation / mesh diagonal",
         tolerance, deviation, "log%", "%"),
        ("tolerance-vs-final-count", "Construction tolerance / mesh diagonal", "Final Gaussian count",
         tolerance, final_count, "log%", "log"),
        ("construction-time-vs-placements", "Original placement count", "Construction time (s)",
         lambda row: row["original_placements"], lambda row: row["timings_seconds"]["construction"], "log", ""),
        ("silhouette-by-strategy", "Construction strategy", "Mean silhouette IoU", strategy,
         lambda row: row["silhouette"].get("mean_iou"), "", "%"),
        ("coverage-by-curvature", "Mesh diagonal × max(|κ₁|, |κ₂|)", "Surface coverage", None, None, "", "%"),
    )

    outputs = []
    for filename, xlabel, ylabel, x_value, y_value, xformat, yformat in specs:
        facets = defaultdict(list)
        for run in report["runs"]:
            values = curvature(run) if x_value is None else [(x_value(run), y_value(run))]
            for x, y in values:
                if x is None or y is None or (xformat.startswith("log") and x <= 0) or (yformat == "log" and y <= 0):
                    continue
                key = (run["experiment_kind"], run["dataset"], run["placement_sampling"])
                facets[key].append((run, x, y))
        if not facets:
            continue
        # Separate manual and synthetic figures even when a combined report is supplied.
        for kind in dict.fromkeys(key[0] for key in facets):
            panels = [(key, values) for key, values in facets.items() if key[0] == kind]
            columns = min(2, len(panels))
            rows = (len(panels) + columns - 1) // columns
            figure = Figure(figsize=(6 * columns, 3.2 * rows + 1.15))
            FigureCanvasAgg(figure)
            figure.subplots_adjust(left=.11, right=.97, top=.92, bottom=1.05 / figure.get_figheight(),
                                   hspace=.58, wspace=.30)
            strategies, protocols = set(), set()
            for index, ((_, dataset, sampling), points) in enumerate(panels, start=1):
                ax = figure.add_subplot(rows, columns, index)
                ax.set_title(f"{dataset} · {sampling}", loc="left", fontsize=11)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.grid(axis="y", alpha=.22, zorder=0)
                x_names = []
                if isinstance(points[0][1], str):
                    present = dict.fromkeys(x for _, x, _ in points)
                    order = STRATEGY_COLOURS if x_value is strategy else sorted(
                        present, key=lambda x: float(x.lstrip("≥").split("–")[0]) if x != "Unavailable" else float("inf")
                    )
                    x_names = [name for name in order if name in present]
                    labels = [name.replace("curvature adaptive", "curv. adaptive").replace(" subdivision", "\nsubdivision")
                              for name in x_names] if x_value is strategy else x_names
                    ax.set_xticks(range(len(x_names)), labels, fontsize=8)
                for axis, fmt, scale in ((ax.xaxis, xformat, ax.set_xscale), (ax.yaxis, yformat, ax.set_yscale)):
                    if fmt.startswith("log"):
                        scale("log")
                    if fmt.endswith("%"):
                        axis.set_major_formatter(PercentFormatter(xmax=1))
                if xformat == "%":
                    ax.set_xlim(left=0)
                if ylabel in ("Surface coverage", "Mean silhouette IoU"):
                    ax.set_ylim(0, 1.02)
                elif yformat == "%":
                    ax.set_ylim(bottom=0)
                series = defaultdict(list)
                for run, x, y in points:
                    name, protocol = run["strategy"], run["comparison"]
                    series[name, protocol].append((x_names.index(x) if x_names else x, y))
                for (name, protocol), coordinates in series.items():
                    strategies.add(name)
                    protocols.add(protocol)
                    x, y = zip(*coordinates)
                    ax.scatter(x, y, color=STRATEGY_COLOURS[name], marker=MARKERS[protocol],
                               alpha=.7, s=24, edgecolors="none", zorder=2)
            handles = [Line2D([], [], color=colour, lw=4, label=name) for name, colour in STRATEGY_COLOURS.items()
                       if name in strategies]
            handles += [Line2D([], [], marker=MARKERS[protocol], color="#444444", linestyle="none",
                               label=label) for protocol, label in PROTOCOLS.items() if protocol in protocols]
            figure.legend(handles=handles, loc="lower center", ncols=min(3, len(handles)), fontsize=8, frameon=False)
            for suffix in ("png", "pdf"):
                path = directory / f"{kind}-{filename}.{suffix}"
                figure.savefig(path, dpi=240, bbox_inches="tight")
                outputs.append(path.name)
            figure.clear()
    return outputs
