"""Render the complete exploratory S-Tier learning curves and signed map differences."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


def draw(report, output):
    source = json.loads(report.read_bytes())
    if source["replays"] != 180 or source["pairs"] != 90 or len(source["levels"]) != 5:
        raise ValueError("complete audited development matrix required")
    levels = source["levels"]
    pct = [5, 10, 25, 50, 100]
    maps = sorted(levels["5"]["maps"])
    if len(maps) != 6:
        raise ValueError("expected six maps")
    output.mkdir(parents=True, exist_ok=False)
    matrix = []
    with (output / "source.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["map", "training_series_pct", "graph", "mlp", "graph_minus_mlp"])
        for name in [*maps, "Mean"]:
            row = []
            for x in pct:
                group = levels[str(x)]
                test = (group["metrics"] if name == "Mean" else group["maps"][name])["test"]
                row.append(test["gap"] * 1000)
                writer.writerow([name, x, test["graph"], test["mlp"], test["gap"]])
            matrix.append(row)
    with mpl.rc_context({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#223344", "text.color": "#223344",
                         "axes.edgecolor": "#53616e", "svg.fonttype": "none", "svg.hashsalt": "ct-scale"}):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                    gridspec_kw=dict(width_ratios=[1, 1.24]))
        fig.subplots_adjust(left=.09, bottom=.18, right=.99, top=.80, wspace=.48)
        ax.set_title("A   Cross-map reconstruction", loc="left", weight="bold", fontsize=9, pad=21)
        ax.text(0, 1.044, "Mean loss across six maps · lower is better",
                fontsize=7, transform=ax.transAxes)
        ax.grid(axis="y", color="#dee4e8", lw=.6)
        for key, label, color, style in [("graph", "Graph + GRU", "#006891", "o-"),
                                          ("mlp", "MLP + GRU", "#ad4800", "s--")]:
            y = [levels[str(x)]["metrics"]["test"][key] for x in pct]
            ax.plot(pct, y, style, label=label, color=color, lw=1.4, ms=4, markeredgewidth=.8,
                    markerfacecolor="white" if key == "mlp" else color)
        ax.set_xscale("log", base=10)
        ax.set_xticks(pct, list(map(str, pct)))
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Source training series (%, log scale)")
        ax.set_ylabel("Reconstruction loss")
        ax.legend(loc="upper right", frameon=False, fontsize=7)
        bx.set_title("B   Loss difference by held-out map", loc="left", weight="bold", fontsize=9, pad=21)
        bx.text(0, 1.044, "Graph − MLP (×1,000) · negative favors graph",
                fontsize=7, transform=bx.transAxes)
        palette = LinearSegmentedColormap.from_list("signed", ["#006891", "#f5f6f7", "#ad4800"])
        bound = np.max(np.abs(matrix))
        bx.imshow(matrix, cmap=palette, vmin=-bound, vmax=bound, aspect="auto", interpolation="none")
        bx.set_xticks(range(5), list(map(str, pct)))
        bx.set_yticks(range(7), [k.split("_")[-1].capitalize() for k in maps] + ["Mean"])
        bx.tick_params(length=0, labelsize=7.5)
        bx.spines[:].set_visible(False)
        bx.axhline(5.5, color="#526878", lw=.9)
        bx.set_xlabel("Source training series (%)")
        for i, row in enumerate(matrix):
            for j, v in enumerate(row):
                bx.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                        weight="bold" if i == 6 else "normal",
                        color="white" if abs(v) > .7 * bound else "#142638")
        svg = output / "curves.svg"
        fig.savefig(svg, metadata={"Date": None})
        svg.write_bytes(b"\n".join(line.rstrip() for line in svg.read_bytes().splitlines()) + b"\n")
        fig.savefig(output / "curves.png", dpi=300)
        plt.close(fig)
    manifest = dict(matplotlib=mpl.__version__, report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                    width_inches=7.2, height_inches=3, dpi=300, note="Exploratory, equal series, maps and seeds")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.report, args.output)
