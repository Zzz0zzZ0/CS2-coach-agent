"""Generate publication-grade vector figures (Fig 2 & Fig 3) from frozen dev/confirm results.

Strictly reads CSV/Parquet files under output/tagnet/topo_utility/ without retraining
or hardcoding metrics. Outputs both PDF (vector) and high-DPI PNG under docs/paper_fow/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CONFIRM_DIR = Path("output/tagnet/topo_utility/confirm_2026")
DEV_DIR = Path("output/tagnet/topo_utility/dev/causal_v1")
FIG_DIR = Path("docs/paper_fow/figures")

MAPS = ("de_ancient", "de_anubis", "de_dust2", "de_inferno", "de_mirage", "de_nuke")
MAP_LABELS = {
    "de_ancient": "Ancient",
    "de_anubis": "Anubis",
    "de_dust2": "Dust2",
    "de_inferno": "Inferno",
    "de_mirage": "Mirage",
    "de_nuke": "Nuke*",
}

# Okabe-Ito colorblind-safe palette
C_2025 = "#0072B2"
C_2026 = "#D55E00"
MODEL_STYLE = {
    "tok_u3d": ("tok_u3d (CatBoost)", "#7F7F7F", "^", "--"),
    "m2": ("M2 (Direct Trans.)", "#0072B2", "s", "-."),
    "m3_aux_only": ("M3-aux-only (LUPI)", "#009E73", "o", "-"),
    "m3": ("M3 (Explicit Belief)", "#D55E00", "D", "-"),
}


def _configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _lookup(df: pd.DataFrame, *, part: str, scope: str, arm: str, metric: str, seed: str = "ens"):
    sub = df[(df.part == part) & (df.scope.astype(str) == str(scope)) & (df.arm == arm) & (df.metric == metric) & (df.seed.astype(str) == str(seed))]
    if len(sub) != 1:
        raise ValueError(f"Expected 1 row for ({part}, {scope}, {arm}, {metric}, {seed}), got {len(sub)}")
    r = sub.iloc[0]
    return float(r["estimate"]), float(r["lo"]), float(r["hi"])


def _first_match(dfs: list[pd.DataFrame], *, part: str, scope: str, arm: str, metric: str):
    for df in dfs:
        sub = df[(df.part == part) & (df.scope.astype(str) == str(scope)) & (df.arm == arm) & (df.metric == metric) & (df.seed.astype(str) == "ens")]
        if len(sub) == 1:
            r = sub.iloc[0]
            return float(r["estimate"]), float(r["lo"]), float(r["hi"])
    raise ValueError(f"No matching row for ({part}, {scope}, {arm}, {metric})")


def build_fig2():
    """Fig 2: 2025 Dev vs 2026 Confirm Paired Contrast Forest Plot (2x2)."""
    dev_aux40 = pd.read_csv(DEV_DIR / "aux40_pairs_v1/scores.csv")
    dev_t4_40 = pd.read_csv(DEV_DIR / "t4_40_aux_v1/scores.csv")
    dev_fair40 = pd.read_csv(DEV_DIR / "fair40_v1/scores.csv")
    dev_40_dfs = [dev_aux40, dev_t4_40, dev_fair40]
    dev_55_dfs = [pd.read_csv(DEV_DIR / "t4_55_prox_v2/scores.csv")]

    conf_40 = pd.read_csv(CONFIRM_DIR / "scores_40.csv")
    conf_55 = pd.read_csv(CONFIRM_DIR / "scores_55.csv")

    panels = [
        {
            "title": "(a) t = 40s: Belief CE Contrast (← Better)",
            "metric": "ce",
            "xlabel": "Δ Belief CE (Lower is better)",
            "dev": dev_40_dfs,
            "conf": [conf_40],
            "contrasts": [
                ("M3-aux-only − tok_u3d (6-Map)", "m3_aux_only-tok_u3d", "6"),
                ("M3-aux-only − tok_u3d (5-Map ex-Nuke)", "m3_aux_only-tok_u3d", "5"),
                ("M3-aux-only − M2 (6-Map)", "m3_aux_only-m2", "6"),
                ("M3 − M3-aux-only (6-Map)", "m3-m3_aux_only", "6"),
            ],
        },
        {
            "title": "(b) t = 55s: Belief CE Contrast (← Better)",
            "metric": "ce",
            "xlabel": "Δ Belief CE (Lower is better)",
            "dev": dev_55_dfs,
            "conf": [conf_55],
            "contrasts": [
                ("M3 − tok_u3d (6-Map)", "m3-tok_u3d", "6"),
                ("M3 − tok_u3d (5-Map ex-Nuke)", "m3-tok_u3d", "5"),
                ("M3-aux-only − tok_u3d (6-Map)", "m3_aux_only-tok_u3d", "6"),
                ("M3 − M3-aux-only (6-Map)", "m3-m3_aux_only", "6"),
            ],
        },
        {
            "title": "(c) t = 40s: Risk AUROC Contrast (Better →)",
            "metric": "auc",
            "xlabel": "Δ Risk AUROC (Higher is better)",
            "dev": dev_40_dfs,
            "conf": [conf_40],
            "contrasts": [
                ("M3-aux-only − M2 (6-Map)", "m3_aux_only-m2", "6"),
                ("M3-aux-only − M2 (5-Map ex-Nuke)", "m3_aux_only-m2", "5"),
                ("M3 − M3-aux-only (6-Map)", "m3-m3_aux_only", "6"),
                ("M3-aux-only − tok_u3d (6-Map)", "m3_aux_only-tok_u3d", "6"),
                ("M3-aux-only − tok_u3d_plus (6-Map)", "m3_aux_only-tok_u3d_plus", "6"),
            ],
        },
        {
            "title": "(d) t = 55s: Risk AUROC Contrast (Better →)",
            "metric": "auc",
            "xlabel": "Δ Risk AUROC (Higher is better)",
            "dev": dev_55_dfs,
            "conf": [conf_55],
            "contrasts": [
                ("M3-aux-only − M2 (6-Map)", "m3_aux_only-m2", "6"),
                ("M3-aux-only − M2 (5-Map ex-Nuke)", "m3_aux_only-m2", "5"),
                ("M3 − M3-aux-only (6-Map)", "m3-m3_aux_only", "6"),
                ("M3-aux-only − tok_u3d (6-Map)", "m3_aux_only-tok_u3d", "6"),
                ("M3-aux-only − tok_u3d_plus (6-Map)", "m3_aux_only-tok_u3d_plus", "6"),
            ],
        },
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6), constrained_layout=False)
    fig.subplots_adjust(left=0.21, right=0.98, top=0.88, bottom=0.10, wspace=0.68, hspace=0.40)

    for ax, spec in zip(axes.flat, panels):
        n = len(spec["contrasts"])
        y_pos = np.arange(n)[::-1].astype(float)
        offset = 0.14

        vals_for_lim = [0.0]
        for row_idx, (label, arm, scope) in enumerate(spec["contrasts"]):
            y = y_pos[row_idx]
            d_est, d_lo, d_hi = _first_match(spec["dev"], part="all", scope=scope, arm=arm, metric=spec["metric"])
            c_est, c_lo, c_hi = _first_match(spec["conf"], part="all", scope=scope, arm=arm, metric=spec["metric"])
            vals_for_lim.extend([d_lo, d_hi, c_lo, c_hi])

            ax.errorbar(
                d_est,
                y + offset,
                xerr=[[d_est - d_lo], [d_hi - d_est]],
                fmt="o",
                color=C_2025,
                markersize=5.5,
                elinewidth=1.6,
                capsize=3.0,
                label="2025 Exploratory Dev (21 events)" if (ax is axes[0, 0] and row_idx == 0) else None,
                zorder=3,
            )
            ax.errorbar(
                c_est,
                y - offset,
                xerr=[[c_est - c_lo], [c_hi - c_est]],
                fmt="s",
                color=C_2026,
                markersize=5.2,
                elinewidth=1.6,
                capsize=3.0,
                label="2026 Protocol A Confirm (20 events)" if (ax is axes[0, 0] and row_idx == 0) else None,
                zorder=4,
            )

        ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([c[0] for c in spec["contrasts"]])
        ax.set_ylim(-0.6, n - 0.4)
        lo_x, hi_x = min(vals_for_lim), max(vals_for_lim)
        pad = 0.10 * max(hi_x - lo_x, 0.005)
        ax.set_xlim(lo_x - pad, hi_x + pad)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.set_title(spec["title"], pad=8)
        ax.set_xlabel(spec["xlabel"])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.965),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )
    fig.suptitle(
        "Cross-Year Reproducibility: Paired 3-Seed Ensemble Contrasts with 95% Event-Cluster Bootstrap CIs",
        y=0.99,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.text(
        0.56,
        0.015,
        "Note: 10,000 event-cluster bootstrap draws (seed=61473, series inverse-window weighted). Zero-spanning CIs indicate no clear difference detected (not statistical equivalence).",
        ha="center",
        fontsize=8.2,
        color="#444444",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / "fig2_forest_2025_vs_2026.pdf"
    png_path = FIG_DIR / "fig2_forest_2025_vs_2026.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def _weighted_classwise_reliability(pred_df: pd.DataFrame, model: str, n_bins: int = 10):
    """Compute equal-across-map, inverse-match-weighted classwise reliability bin curves."""
    counts = pred_df[["A", "B", "other"]].to_numpy(dtype=np.float64)
    y_true = counts / counts.sum(axis=1, keepdims=True)
    probs = pred_df[[f"{model}_ens_p0", f"{model}_ens_p1", f"{model}_ens_p2"]].to_numpy(dtype=np.float64)
    maps = pred_df["map_name"].to_numpy()

    # Match ladder_stats.py weight normalization: 1/match_size within map, scaled so each map has total weight 1
    w_raw = 1.0 / pred_df.groupby("match_id")["match_id"].transform("size").to_numpy(dtype=np.float64)
    w_norm = np.zeros_like(w_raw)
    for mp in MAPS:
        mask = maps == mp
        w_norm[mask] = w_raw[mask] / w_raw[mask].sum()

    bin_w = np.zeros(n_bins, dtype=np.float64)
    bin_wp = np.zeros(n_bins, dtype=np.float64)
    bin_wy = np.zeros(n_bins, dtype=np.float64)

    for j in range(3):
        pj = probs[:, j]
        yj = y_true[:, j]
        b = np.minimum(n_bins - 1, np.maximum(0, (pj * n_bins).astype(np.int64)))
        np.add.at(bin_w, b, w_norm)
        np.add.at(bin_wp, b, w_norm * pj)
        np.add.at(bin_wy, b, w_norm * yj)

    tot_w = bin_w.sum()
    valid = bin_w > (0.005 * tot_w)  # hide extreme sparse noise tail (<0.5% mass) if tiny
    conf = bin_wp[valid] / bin_w[valid]
    acc = bin_wy[valid] / bin_w[valid]
    return conf, acc


def build_fig3():
    """Fig 3: 2026 Calibration Reliability Diagrams & Per-Map Belief CE Breakdown (2x2)."""
    pred_40 = pd.read_parquet(CONFIRM_DIR / "pred_40.parquet")
    pred_55 = pd.read_parquet(CONFIRM_DIR / "pred_55.parquet")
    scores_40 = pd.read_csv(CONFIRM_DIR / "scores_40.csv")
    scores_55 = pd.read_csv(CONFIRM_DIR / "scores_55.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.5), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.13, wspace=0.22, hspace=0.35)

    models = ("tok_u3d", "m2", "m3_aux_only", "m3")

    # Top row: Reliability Diagrams
    for ax, pred_df, sc_df, title in (
        (axes[0, 0], pred_40, scores_40, "(a) t = 40s (2026): Belief Calibration (6-Map)"),
        (axes[0, 1], pred_55, scores_55, "(b) t = 55s (2026): Belief Calibration (6-Map)"),
    ):
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#333333", linewidth=1.1, label="Perfect calibration")
        for m in models:
            label_base, color, marker, ls = MODEL_STYLE[m]
            ece, _, _ = _lookup(sc_df, part="all", scope="6", arm=m, metric="ece")
            conf, acc = _weighted_classwise_reliability(pred_df, m)
            ax.plot(
                conf,
                acc,
                marker=marker,
                linestyle=ls,
                color=color,
                linewidth=1.6,
                markersize=4.8,
                label=f"{label_base} (ECE={ece:.4f})",
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Mean Predicted Class Probability")
        ax.set_ylabel("Empirical Opponent Mass Fraction")
        ax.set_title(title, pad=8)
        ax.grid(linestyle=":", alpha=0.45)
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    # Bottom row: Per-Map Belief CE Breakdown
    x = np.arange(len(MAPS), dtype=np.float64)
    width = 0.19
    offsets = (-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width)

    for ax, sc_df, title in (
        (axes[1, 0], scores_40, "(c) t = 40s (2026): Per-Map Belief CE (↓ Better)"),
        (axes[1, 1], scores_55, "(d) t = 55s (2026): Per-Map Belief CE (↓ Better)"),
    ):
        ax.axvspan(4.5, 5.5, color="#F3E5AB", alpha=0.35, zorder=0)
        ymax = 0.0
        for off, m in zip(offsets, models):
            label_base, color, _, _ = MODEL_STYLE[m]
            vals = [_lookup(sc_df, part="all", scope=mp, arm=m, metric="ce")[0] for mp in MAPS]
            ymax = max(ymax, max(vals))
            ax.bar(x + off, vals, width=width * 0.94, color=color, edgecolor="white", linewidth=0.5, label=label_base, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels([MAP_LABELS[mp] for mp in MAPS])
        ax.set_ylim(0.0, ymax * 1.15)
        ax.set_ylabel("Belief Cross-Entropy ↓")
        ax.set_title(title, pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
        ax.text(
            5.0,
            ymax * 1.07,
            "Vertical layers\n(transfer gap)",
            ha="center",
            va="top",
            fontsize=7.6,
            color="#664400",
            fontweight="bold",
        )

    bar_handles, bar_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        bar_handles,
        bar_labels,
        loc="lower center",
        bbox_to_anchor=(0.525, 0.042),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.6,
    )
    fig.text(
        0.525,
        0.012,
        "Note: Reliability curves pool weighted class probabilities over all 6 maps; legend values report exact 6-map macro classwise ECE from scores_{40,55}.csv. *Nuke is vertically layered.",
        ha="center",
        fontsize=8.0,
        color="#444444",
    )

    fig.suptitle(
        "2026 Protocol A Confirmation: Classwise Calibration & Per-Map Zero-Shot Transfer",
        y=0.975,
        fontsize=11.5,
        fontweight="bold",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / "fig3_calibration_and_permap_2026.pdf"
    png_path = FIG_DIR / "fig3_calibration_and_permap_2026.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def main():
    _configure_style()
    f2_pdf, f2_png = build_fig2()
    f3_pdf, f3_png = build_fig3()
    print(f"Generated: {f2_pdf}, {f2_png}")
    print(f"Generated: {f3_pdf}, {f3_png}")


if __name__ == "__main__":
    main()
