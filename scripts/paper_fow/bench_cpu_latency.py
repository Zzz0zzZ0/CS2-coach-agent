"""Benchmark frozen-model CPU inference latency, throughput, and parameter complexity.

Strictly read-only over frozen 2023-2024 weights (FROZEN_2026_MANIFEST.json) and
exported 2026 de_mirage fold tensors (confirm_2026). Does not retrain or modify outputs.
"""

from __future__ import annotations

import io
import json
import os
import platform
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier

from scripts.async_ct import train_belief as train
from scripts.async_ct.belief_nets import count_parameters
from scripts.async_ct.freeze_catboost import CatPrep
from scripts.async_ct.stream import batch as make_batch
from scripts.async_ct.token_summary import extract_token_summary
from scripts.topo_utility.common import MAPS, load

MANIFEST_PATH = Path("docs/exploration/FROZEN_2026_MANIFEST.json")
CONFIRM_DIR = Path("output/tagnet/topo_utility/confirm_2026")
OUT_JSON = Path("docs/paper_fow/latency_summary.json")
OUT_MD = Path("docs/paper_fow/LATENCY_AND_FIGURES.md")

TARGET_MAP = "de_mirage"
TARGET_FOLD = MAPS.index(TARGET_MAP)
BENCH_SEED = 0

NET_MODELS = {
    40: ("m1", "m2", "m3_nodist", "m3_aux_only", "m3"),
    55: ("m2", "m3_aux_only", "m3"),
}
TREE_MODELS = ("tok_u3d", "tok_u3d_plus")

ONLINE_WARMUP = 50
ONLINE_RUNS = 300
BATCH_SIZE_NET = 256
BATCH_WINDOW_CAP = 1024
BATCH_WARMUP = 2
BATCH_PASSES = 3


def _load_net_pair(t: int, model_name: str, manifest: dict):
    key = f"f{TARGET_FOLD}_{model_name}_{BENCH_SEED}"
    zp = Path(manifest["nets"][str(t)][key]["path"])
    zip_kb = zp.stat().st_size / 1024.0
    with zipfile.ZipFile(zp) as z:
        heads = torch.load(io.BytesIO(z.read("heads.pt")), map_location="cpu", weights_only=True)
    if model_name in ("m1", "m2"):
        bm = train.build_model(model_name, 96, 3, 4, 0.1, encoding="prox_v2")
        bm.load_state_dict(heads["belief"])
        bm.eval()
        rm = train.build_model(model_name, 96, 3, 4, 0.1, encoding="prox_v2")
        rm.load_state_dict(heads["risk"])
        rm.eval()
        p_single = int(count_parameters(bm))
        p_total = int(p_single + count_parameters(rm))
        return [bm, rm], p_single, p_total, zip_kb
    jm = train.build_model(model_name, 96, 3, 4, 0.1, encoding="prox_v2")
    jm.load_state_dict(heads["joint"])
    jm.eval()
    p_total = int(count_parameters(jm))
    return [jm], p_total, p_total, zip_kb


@torch.inference_mode()
def _bench_neural(t: int, model_name: str, manifest: dict, tokens: np.ndarray, offsets: np.ndarray, idx_pool: np.ndarray) -> dict:
    models, p_single, p_total, zip_kb = _load_net_pair(t, model_name, manifest)
    cpu = torch.device("cpu")

    def _run_slice(sub_idx: np.ndarray):
        x_np, m_np = make_batch(tokens, offsets, sub_idx)
        xt = torch.as_tensor(x_np, dtype=torch.float32, device=cpu)
        mt = torch.as_tensor(m_np, dtype=torch.bool, device=cpu)
        for mod in models:
            _ = mod(xt, mt)

    # Online single-window latency (batch_size = 1, including batch padding prep)
    for k in range(ONLINE_WARMUP):
        _run_slice(idx_pool[k % len(idx_pool) : (k % len(idx_pool)) + 1])

    lat_ms = []
    for k in range(ONLINE_RUNS):
        j = k % len(idx_pool)
        sub = idx_pool[j : j + 1]
        t0 = time.perf_counter_ns()
        _run_slice(sub)
        lat_ms.append((time.perf_counter_ns() - t0) / 1e6)

    # Batch throughput over up to 1,024 windows in mini-batches of 256
    sub_batch = idx_pool[: min(BATCH_WINDOW_CAP, len(idx_pool))]
    n_win = len(sub_batch)
    for _ in range(BATCH_WARMUP):
        for s in range(0, n_win, BATCH_SIZE_NET):
            _run_slice(sub_batch[s : s + BATCH_SIZE_NET])

    pass_sec = []
    for _ in range(BATCH_PASSES):
        t0 = time.perf_counter_ns()
        for s in range(0, n_win, BATCH_SIZE_NET):
            _run_slice(sub_batch[s : s + BATCH_SIZE_NET])
        pass_sec.append((time.perf_counter_ns() - t0) / 1e9)

    med_sec = float(np.median(pass_sec))
    return {
        "horizon": t,
        "model": model_name,
        "kind": "neural",
        "deploy_networks_per_seed": len(models),
        "params_single_net": p_single,
        "params_deploy_total": p_total,
        "zip_size_kb": round(zip_kb, 1),
        "online_median_ms": round(float(np.median(lat_ms)), 3),
        "online_p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "online_mean_ms": round(float(np.mean(lat_ms)), 3),
        "batch_ms_per_window": round((med_sec * 1000.0) / n_win, 4),
        "batch_windows_per_sec": round(n_win / med_sec, 1),
        "n_batch_windows": n_win,
    }


def _load_cat_fold(t: int, arm: str, manifest: dict):
    key = f"t{t}_{arm}_{TARGET_MAP}"
    zp = Path(manifest["catboost"]["archives"][key]["path"])
    zip_kb = zp.stat().st_size / 1024.0
    loaded = {}
    total_trees = 0
    with zipfile.ZipFile(zp) as z:
        with np.load(io.BytesIO(z.read("prep.npz"))) as d:
            prep = CatPrep.from_dict(d)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for head in ("belief", "two0", "two1", "risk"):
                member = f"s{BENCH_SEED}_{head}.cbm"
                p = td_path / member
                p.write_bytes(z.read(member))
                clf = CatBoostClassifier()
                clf.load_model(str(p))
                loaded[head] = clf
                total_trees += int(clf.tree_count_)
    return prep, loaded, total_trees, zip_kb


def _bench_tree(
    t: int,
    arm: str,
    manifest: dict,
    tokens: np.ndarray,
    offsets: np.ndarray,
    base_mat: np.ndarray,
    idx_pool: np.ndarray,
) -> dict:
    prep, loaded, total_trees, zip_kb = _load_cat_fold(t, arm, manifest)

    def _run_window_single(win_idx: int):
        s_off = offsets[win_idx : win_idx + 2]
        local_off = np.array([0, int(s_off[1] - s_off[0])], dtype=np.int64)
        tok = extract_token_summary(tokens[int(s_off[0]) : int(s_off[1])], local_off)
        raw = tok if arm == "tok_u3d" else np.c_[base_mat[win_idx : win_idx + 1], tok]
        x = prep.transform(raw)
        _ = loaded["belief"].predict_proba(x, thread_count=2)
        _ = loaded["two0"].predict_proba(x, thread_count=2)
        _ = loaded["two1"].predict_proba(x, thread_count=2)
        _ = loaded["risk"].predict_proba(x, thread_count=2)

    def _run_batch(sub_idx: np.ndarray):
        # Extract per-window token summaries for the contiguous or indexed slice
        parts = []
        for wi in sub_idx:
            a, b = int(offsets[wi]), int(offsets[wi + 1])
            parts.append((a, b))
        sub_tok = np.concatenate([tokens[a:b] for a, b in parts], axis=0)
        lens = np.array([b - a for a, b in parts], dtype=np.int64)
        sub_off = np.concatenate([[0], np.cumsum(lens)])
        tok = extract_token_summary(sub_tok, sub_off)
        raw = tok if arm == "tok_u3d" else np.c_[base_mat[sub_idx], tok]
        x = prep.transform(raw)
        _ = loaded["belief"].predict_proba(x, thread_count=2)
        _ = loaded["two0"].predict_proba(x, thread_count=2)
        _ = loaded["two1"].predict_proba(x, thread_count=2)
        _ = loaded["risk"].predict_proba(x, thread_count=2)

    for k in range(ONLINE_WARMUP):
        _run_window_single(int(idx_pool[k % len(idx_pool)]))

    lat_ms = []
    for k in range(ONLINE_RUNS):
        wi = int(idx_pool[k % len(idx_pool)])
        t0 = time.perf_counter_ns()
        _run_window_single(wi)
        lat_ms.append((time.perf_counter_ns() - t0) / 1e6)

    sub_batch = idx_pool[: min(BATCH_WINDOW_CAP, len(idx_pool))]
    n_win = len(sub_batch)
    for _ in range(BATCH_WARMUP):
        _run_batch(sub_batch)

    pass_sec = []
    for _ in range(BATCH_PASSES):
        t0 = time.perf_counter_ns()
        _run_batch(sub_batch)
        pass_sec.append((time.perf_counter_ns() - t0) / 1e9)

    med_sec = float(np.median(pass_sec))
    return {
        "horizon": t,
        "model": arm,
        "kind": "catboost",
        "deploy_models_per_seed": 4,
        "total_trees_per_seed": total_trees,
        "input_dim": int(prep.out_dim),
        "zip_size_kb": round(zip_kb, 1),
        "online_median_ms": round(float(np.median(lat_ms)), 3),
        "online_p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
        "online_mean_ms": round(float(np.mean(lat_ms)), 3),
        "batch_ms_per_window": round((med_sec * 1000.0) / n_win, 4),
        "batch_windows_per_sec": round(n_win / med_sec, 1),
        "n_batch_windows": n_win,
    }


def _write_markdown(summary: dict, out_md: Path):
    hw = summary["hardware"]
    lines = [
        "# CPU Inference Latency, Complexity & Publication Figures Summary",
        "",
        "## 1. Frozen-Model CPU Inference Benchmark",
        "",
        f"- **Hardware / Runtime**: `{hw['processor']}`, `{hw['cpu_count']}` logical CPUs, PyTorch CPU `{hw['torch_version']}` (`torch.get_num_threads() = {hw['torch_num_threads']}`), CatBoost `{hw['catboost_version']}` (`thread_count = 2`).",
        f"- **Benchmark Protocol**: Single-seed (`seed = 0`) deployed serving on frozen `de_mirage` fold (`fold = {TARGET_FOLD}`, real `2026` test windows after zeroing raw `XYZ` cols `8:11`). Online latency uses `batch_size = 1` (`{ONLINE_WARMUP}` warmup + `{ONLINE_RUNS}` timed calls, including batch/feature extraction overhead); batch throughput passes `{BATCH_WINDOW_CAP}` windows (`batch_size = {BATCH_SIZE_NET}` for neural, `{BATCH_WINDOW_CAP}` for CatBoost). *Note: 3-seed probability ensembles scale linearly (`3x` sequential or parallel across seeds).*",
        "",
        "| Horizon | Model | Complexity (Deploy / Seed) | Archive (KB) | Online `bs=1` Median / P95 (ms) | Batch `ms/win` | Throughput (`win/s`) |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for r in summary["rows"]:
        if r["kind"] == "neural":
            if r["deploy_networks_per_seed"] == 2:
                comp = f"`{r['params_deploy_total']:,}` params (`2 x {r['params_single_net']:,}`)"
            else:
                comp = f"`{r['params_deploy_total']:,}` params (`1` net)"
        else:
            comp = f"`{r['total_trees_per_seed']}` trees (`4` heads, `{r['input_dim']}` dims)"
        lines.append(
            f"| `{r['horizon']}s` | `{r['model']}` | {comp} | `{r['zip_size_kb']:.1f}` | "
            f"`{r['online_median_ms']:.2f} / {r['online_p95_ms']:.2f}` | `{r['batch_ms_per_window']:.3f}` | `{r['batch_windows_per_sec']:.1f}` |"
        )
    lines.extend(["", "## 2. Publication Figures", ""])
    lines.append("- Figures generated by `scripts/paper_fow/make_figures.py` directly from frozen score CSVs and `2026` prediction parquets.")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf8")


def main():
    import catboost

    manifest = load(MANIFEST_PATH)
    rows = []

    for t in (40, 55):
        t_dir = CONFIRM_DIR / str(t)
        u_dir = CONFIRM_DIR / f"{t}_u3d"
        meta = pd.read_parquet(t_dir / "meta.parquet")
        tokens = np.load(u_dir / "tokens.npy").copy()
        tokens[:, 8:11] = 0.0
        off = np.load(t_dir / "offsets.npy")
        with np.load(t_dir / "baseline.npz") as b:
            base_mat = np.c_[b["base"], b["pub"], b["local"]]
        idx_pool = np.flatnonzero(meta.map_name.to_numpy() == TARGET_MAP).astype(np.int64)

        for m in NET_MODELS[t]:
            res = _bench_neural(t, m, manifest, tokens, off, idx_pool)
            rows.append(res)
            print(f"[bench t={t}] {m}: online_med={res['online_median_ms']:.2f}ms, batch={res['batch_ms_per_window']:.3f}ms/win", flush=True)

        for arm in TREE_MODELS:
            res = _bench_tree(t, arm, manifest, tokens, off, base_mat, idx_pool)
            rows.append(res)
            print(f"[bench t={t}] {arm}: online_med={res['online_median_ms']:.2f}ms, batch={res['batch_ms_per_window']:.3f}ms/win", flush=True)

    summary = {
        "hardware": {
            "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "catboost_version": catboost.__version__,
            "target_map": TARGET_MAP,
            "target_fold": TARGET_FOLD,
            "bench_seed": BENCH_SEED,
        },
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    _write_markdown(summary, OUT_MD)
    print(f"Saved {OUT_JSON} and {OUT_MD}", flush=True)


if __name__ == "__main__":
    main()
