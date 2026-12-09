"""Figures for the measured local coverage and uncovered gaps."""

from collections import defaultdict

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter

from .reporting import STRATEGY_COLOURS


def generate_local_figures(report, examples, config, directory):
    directory.mkdir(exist_ok=True)

    def save(figure, name):
        FigureCanvasAgg(figure)
        for suffix in ("png", "pdf"):
            figure.savefig(directory / f"{name}.{suffix}", dpi=240)
        figure.clear()

    figure = Figure(figsize=(7.2, 2.65 * len(examples) + .7), layout="constrained")
    axes = figure.subplots(len(examples), 2, squeeze=False)
    angles = np.linspace(0, 2 * np.pi, 181)
    circle = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    for row, example in zip(axes, examples):
        for ax, (strategy, original, coords, codes, records) in zip(row, example["panels"]):
            tangent = original.orientation[:, :2]
            scale = np.array([original.su, original.sv])
            covered = codes == 3
            for mask, color in ((covered, "#0072b2"), (~covered, "#e69f00")):
                xy = coords[mask, :2] / scale
                ax.scatter(*xy.T, c=color, s=4, alpha=.65, linewidths=0, rasterized=True)
            for radius, style in ((config.coverage.support_sigma, "-"), (1., ":")):
                ax.plot(*(radius * circle).T, color="#353535", ls=style, lw=.9)
            for gaussian in records:
                centre = (gaussian["centre"] - original.centre) @ tangent / scale
                factors = config.coverage.support_sigma * np.array([gaussian["su"], gaussian["sv"]])
                contour = centre + (circle * factors) @ gaussian["orientation"][:, :2].T @ tangent / scale
                ax.plot(*contour.T, color="#202020", lw=.55, alpha=.7)
                ax.scatter(*centre, c="#202020", s=6, zorder=4)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{example['dataset'].title()}, {example['site']}\n"
                         f"{strategy.capitalize()} ({len(records)})", fontsize=9)
    figure.suptitle(f"Original tangent coordinates (requested σ)\n"
                    f"Size {max(config.size_fractions):.1%} · tolerance {min(config.tolerance_fractions):.1%} of diagonal",
                    fontsize=10)
    figure.legend(handles=[
        Line2D([], [], color="#0072b2", marker="o", ls="none", label="Covered surface sample"),
        Line2D([], [], color="#e69f00", marker="o", ls="none", label="Uncovered surface sample"),
    ], loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(figure, "local-footprint-gaps")

    figure = Figure(figsize=(7.5, 2.25 * len(examples) + .7), layout="constrained")
    axes = figure.subplots(len(examples), 2, squeeze=False, sharex=True, sharey=True)
    limits = max(config.child_budgets), max(config.depth_budgets)
    symbols = ("o", "s", "^", "D")
    sizes = {size: symbols[index % len(symbols)] for index, size in enumerate(config.size_fractions)}
    for row, example in zip(axes, examples):
        cases = [run for run in report["runs"] if (run["dataset"], run["site"]) == (example["dataset"], example["site"])
                 and (run["max_children"], run["max_depth"]) == limits]
        for ax, metric, label in zip(row, ("region_coverage", "centre_coverage"), ("Requested region", "Centre (1 sigma)")):
            series = defaultdict(list)
            for run in cases:
                fraction = run[metric]["all_constraints"]
                if fraction is not None:
                    series[run["strategy"], run["size_fraction"]].append((run["tolerance_fraction"], fraction))
            for (strategy, size), observations in series.items():
                x, y = zip(*sorted(observations))
                ax.plot(x, y, marker=sizes[size], color=STRATEGY_COLOURS[strategy], lw=1, ms=4)
            ax.set_title(f"{example['dataset'].title()}, {example['site']} · {label}", loc="left", fontsize=9)
            ax.set_xscale("log")
            ax.set_ylim(-.02, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(axis="y", alpha=.25)
    for ax in axes[-1]:
        tolerances = sorted(config.tolerance_fractions)
        ax.set_xticks(tolerances, [f"{tolerance:.2%}" for tolerance in tolerances])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Construction tolerance / diagonal", fontsize=9)
    figure.supylabel("Covered fraction of reference area", fontsize=9)
    figure.suptitle(f"Subdivision cap of {limits[0]} children and depth {limits[1]}", fontsize=10)
    figure.legend(handles=[
        Line2D([], [], color=STRATEGY_COLOURS[name], label=name.capitalize()) for name in
        ("curvature adaptive", "curvature adaptive subdivision")
    ] + [
        Line2D([], [], color="#353535", marker=marker, ls="none", label=f"σ / diagonal = {size:.1%}")
        for size, marker in sizes.items()
    ], loc="outside lower center", ncols=2, frameon=False, fontsize=8)
    save(figure, "local-footprint-preservation")
