"""Generate plain-Chinese visual charts for the 2-page face-to-face meeting handout.

Strictly reads frozen 2025 dev and 2026 confirmation CSVs; writes only
docs/paper_fow/figures/brief_zh_fig{1,2}.png without altering paper figures.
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
MAP_LABELS_ZH = ["Ancient", "Anubis", "Dust2", "Inferno", "Mirage", "Nuke\n(双层)"]


def _setup_zh():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.6,
            "legend.fontsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _lookup(dfs: list[pd.DataFrame], *, part: str, scope: str, arm: str, metric: str):
    for df in dfs:
        sub = df[
            (df.part == part)
            & (df.scope.astype(str) == str(scope))
            & (df.arm == arm)
            & (df.metric == metric)
            & (df.seed.astype(str) == "ens")
        ]
        if len(sub) == 1:
            r = sub.iloc[0]
            return float(r["estimate"]), float(r["lo"]), float(r["hi"])
    raise ValueError(f"Missing row: ({part}, {scope}, {arm}, {metric})")


def build_zh_fig1():
    """Fig 1 (ZH): 2025 Dev vs 2026 Confirm paired differences with 95% CIs."""
    dev_40 = [
        pd.read_csv(DEV_DIR / "aux40_pairs_v1/scores.csv"),
        pd.read_csv(DEV_DIR / "t4_40_aux_v1/scores.csv"),
        pd.read_csv(DEV_DIR / "fair40_v1/scores.csv"),
    ]
    dev_55 = [pd.read_csv(DEV_DIR / "t4_55_prox_v2/scores.csv")]
    conf_40 = [pd.read_csv(CONFIRM_DIR / "scores_40.csv")]
    conf_55 = [pd.read_csv(CONFIRM_DIR / "scores_55.csv")]

    panels = [
        {
            "title": "猜对手分布误差变化（越往左越准 ←）",
            "xlabel": "交叉熵变化 ΔCE（负值代表更准）",
            "metric": "ce",
            "items": [
                ("40秒：序列模型 vs 表格模型（全6图）", "m3_aux_only-tok_u3d", "6", dev_40, conf_40),
                ("40秒：序列模型 vs 表格模型（5平面图）", "m3_aux_only-tok_u3d", "5", dev_40, conf_40),
                ("55秒：序列模型 vs 表格模型（全6图）", "m3-tok_u3d", "6", dev_55, conf_55),
                ("55秒：序列模型 vs 表格模型（5平面图）", "m3-tok_u3d", "5", dev_55, conf_55),
            ],
        },
        {
            "title": "预测交火风险准度变化（越往右越准 →）",
            "xlabel": "风险排序准度变化 ΔAUROC（正值代表更准）",
            "metric": "auc",
            "items": [
                ("40秒：训练期加辅助 vs 直接硬学", "m3_aux_only-m2", "6", dev_40, conf_40),
                ("55秒：训练期加辅助 vs 直接硬学", "m3_aux_only-m2", "6", dev_55, conf_55),
                ("40秒：显式连线概率 vs 不连线", "m3-m3_aux_only", "6", dev_40, conf_40),
                ("55秒：显式连线概率 vs 不连线", "m3-m3_aux_only", "6", dev_55, conf_55),
            ],
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.65), constrained_layout=False)
    fig.subplots_adjust(left=0.255, right=0.985, top=0.77, bottom=0.17, wspace=0.74)

    for ax, spec in zip(axes, panels):
        n = len(spec["items"])
        ys = np.arange(n)[::-1].astype(float)
        off = 0.14
        xs = [0.0]
        for i, (label, arm, scope, d_dfs, c_dfs) in enumerate(spec["items"]):
            y = ys[i]
            de, dl, dh = _lookup(d_dfs, part="all", scope=scope, arm=arm, metric=spec["metric"])
            ce, cl, ch = _lookup(c_dfs, part="all", scope=scope, arm=arm, metric=spec["metric"])
            xs.extend([dl, dh, cl, ch])

            ax.errorbar(
                de,
                y + off,
                xerr=[[de - dl], [dh - de]],
                fmt="o",
                color="#0072B2",
                markersize=5.8,
                elinewidth=1.8,
                capsize=3.2,
                label="2025 探索验证集（21场大赛）" if (ax is axes[0] and i == 0) else None,
                zorder=3,
            )
            ax.errorbar(
                ce,
                y - off,
                xerr=[[ce - cl], [ch - ce]],
                fmt="s",
                color="#D55E00",
                markersize=5.4,
                elinewidth=1.8,
                capsize=3.2,
                label="2026 封存盲测集（20场新大赛）" if (ax is axes[0] and i == 0) else None,
                zorder=4,
            )

        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.1, zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([x[0] for x in spec["items"]])
        ax.set_ylim(-0.55, n - 0.45)
        lo_x, hi_x = min(xs), max(xs)
        pad = 0.12 * max(hi_x - lo_x, 0.005)
        ax.set_xlim(lo_x - pad, hi_x + pad)
        if spec["metric"] == "auc":
            ax.set_xticks([-0.002, 0.002, 0.006, 0.010, 0.014])
            ax.set_xticklabels(["-0.002", "+0.002", "+0.006", "+0.010", "+0.014"])
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_title(spec["title"], pad=8)
        ax.set_xlabel(spec["xlabel"])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.97),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / "brief_zh_fig1.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def build_zh_fig2():
    """Fig 2 (ZH): 2026 Per-Map Error (55s) & Overall Probability Calibration ECE."""
    conf_40 = [pd.read_csv(CONFIRM_DIR / "scores_40.csv")]
    conf_55 = [pd.read_csv(CONFIRM_DIR / "scores_55.csv")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.65), constrained_layout=False)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.77, bottom=0.17, wspace=0.23)

    # Left: 2026 55s per-map Belief CE (CatBoost vs M3)
    x = np.arange(len(MAPS), dtype=float)
    w = 0.34
    tree_ce = [_lookup(conf_55, part="all", scope=mp, arm="tok_u3d", metric="ce")[0] for mp in MAPS]
    seq_ce = [_lookup(conf_55, part="all", scope=mp, arm="m3", metric="ce")[0] for mp in MAPS]

    ax1.axvspan(4.52, 5.48, color="#FEF3C7", alpha=0.75, zorder=0)
    ax1.bar(x - w / 2, tree_ce, width=w * 0.92, color="#94A3B8", label="传统表格模型 (CatBoost)", zorder=3)
    ax1.bar(x + w / 2, seq_ce, width=w * 0.92, color="#0D9488", label="本文序列模型 (M3)", zorder=3)

    ymax1 = max(max(tree_ce), max(seq_ce))
    ax1.set_ylim(0.0, ymax1 * 1.18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(MAP_LABELS_ZH)
    ax1.set_ylabel("猜敌情误差（交叉熵 ↓）")
    ax1.set_title("2026 新大赛 55 秒：6 张地图逐图误差（越低越准 ↓）", pad=24)
    ax1.grid(axis="y", linestyle=":", alpha=0.5, zorder=1)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.0,
    )
    ax1.text(2.0, ymax1 * 1.12, "5 张平面图整体误差显著更低（均值 -0.047）", ha="center", va="top", fontsize=8.1, color="#0F766E", fontweight="bold")
    ax1.text(5.0, ymax1 * 1.12, "双层立体图\n仍落后树模型", ha="center", va="top", fontsize=7.9, color="#92400E", fontweight="bold")

    # Right: 2026 40s & 55s Classwise ECE (6-Map)
    models = [
        ("tok_u3d", "表格基线", "#94A3B8"),
        ("m2", "无辅助序列", "#3B82F6"),
        ("m3_aux_only", "训练期辅助", "#10B981"),
        ("m3", "显式连线", "#D97706"),
    ]
    gx = np.array([0.0, 1.0])
    bw = 0.18
    offs = (-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw)

    ymax2 = 0.0
    for (arm, name, col), off in zip(models, offs):
        v40 = _lookup(conf_40, part="all", scope="6", arm=arm, metric="ece")[0]
        v55 = _lookup(conf_55, part="all", scope="6", arm=arm, metric="ece")[0]
        vals = [v40, v55]
        ymax2 = max(ymax2, max(vals))
        bars = ax2.bar(gx + off, vals, width=bw * 0.92, color=col, label=name, zorder=3)
        for rect, val in zip(bars, vals):
            ax2.text(
                rect.get_x() + rect.get_width() / 2,
                val + 0.0018,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#1E293B",
            )

    ax2.set_ylim(0.0, ymax2 * 1.16)
    ax2.set_xticks(gx)
    ax2.set_xticklabels(["开局 40 秒", "开局 55 秒"])
    ax2.set_ylabel("预测概率校准误差 (ECE ↓)")
    ax2.set_title("2026 新大赛：预测置信度靠谱度（越低越好 ↓）", pad=24)
    ax2.grid(axis="y", linestyle=":", alpha=0.5, zorder=1)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=7.6,
    )

    out = FIG_DIR / "brief_zh_fig2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    _setup_zh()
    p1 = build_zh_fig1()
    p2 = build_zh_fig2()
    print(f"Generated: {p1}, {p2}")


if __name__ == "__main__":
    main()
