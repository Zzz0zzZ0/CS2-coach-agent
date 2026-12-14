"""Train and evaluate asynchronous topological belief networks on causal_v1 streams."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from scripts.topo_utility.common import DEV, MAPS, load, require, save
from .belief_nets import (
    AsyncTransDirect,
    AsyncTransPrivBelief,
    EventSetDirect,
    count_parameters,
)
from .stream import batch as make_batch

ROOT = DEV / "causal_v1"


def _binary_auc(y_true, y_score) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = int((y_true == 1).sum())
    neg = len(y_true) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    ranks = np.empty(len(y_score), dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    s = y_score[order]
    _, idx, counts = np.unique(s, return_index=True, return_counts=True)
    for start, cnt in zip(idx, counts):
        if cnt > 1:
            ranks[order[start : start + cnt]] = ranks[order[start : start + cnt]].mean()
    return float((ranks[y_true == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(
    model_name: str, d_model: int, n_layers: int, n_heads: int, dropout: float, encoding: str = "log1p", extra_dim: int = 0
):
    if model_name == "m1":
        return EventSetDirect(d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout, encoding=encoding)
    if model_name == "m2":
        return AsyncTransDirect(d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout, encoding=encoding)
    if model_name in ("m3", "m3_aux_only"):
        return AsyncTransPrivBelief(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout, use_dist_head=True,
            encoding=encoding, aux_only=model_name == "m3_aux_only"
        )
    if model_name == "m3_aux_only_plus":
        if extra_dim <= 0:
            raise ValueError("m3_aux_only_plus requires extra_dim > 0")
        return AsyncTransPrivBelief(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout, use_dist_head=True,
            encoding=encoding, aux_only=True, extra_dim=extra_dim
        )
    if model_name == "m3_nodist":
        return AsyncTransPrivBelief(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, dropout=dropout, use_dist_head=False, encoding=encoding
        )
    if model_name == "m3_decoupled":
        return AsyncTransPrivBelief(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            use_dist_head=True,
            detach_bottleneck=True,
            encoding=encoding,
        )
    raise ValueError(f"Unknown model: {model_name}")


def _to_device(arr, device, dtype=torch.float32):
    return torch.as_tensor(arr, dtype=dtype, device=device)


def build_padded_store(tokens: np.ndarray, offsets: np.ndarray):
    """Pre-pad variable-length sequences once in CPU RAM for fast batch slicing."""
    lengths = np.diff(offsets).astype(np.int64)
    n = len(lengths)
    max_len = int(lengths.max())
    padded_x = np.zeros((n, max_len, tokens.shape[1]), dtype=np.float32)
    padded_m = np.zeros((n, max_len), dtype=bool)
    pos = np.arange(max_len, dtype=np.int64)[None, :]
    padded_m[:] = pos < lengths[:, None]
    padded_x[padded_m] = tokens
    return padded_x, padded_m, lengths


def slice_padded(store, indices):
    padded_x, padded_m, lengths = store
    idx = np.asarray(indices, dtype=np.int64)
    cur_len = int(lengths[idx].max())
    return padded_x[idx, :cur_len], padded_m[idx, :cur_len]


def _fetch_batch(tokens_or_store, offsets, sub):
    if offsets is None:
        return slice_padded(tokens_or_store, sub)
    return make_batch(tokens_or_store, offsets, sub)


def _compute_losses(out, yb, yc, yr, yd, ydv, task: str, use_dist: bool):
    belief_ce = -(yb * F.log_softmax(out["belief_logits"], dim=-1)).sum(dim=-1).mean()
    cluster_bce = F.binary_cross_entropy_with_logits(out["cluster_logits"], yc)
    risk_loss = F.binary_cross_entropy_with_logits(out["risk_logit"], yr)
    dist_loss = torch.zeros((), device=yr.device)
    if use_dist and "pred_log_dist" in out:
        safe_slot = out["slot"].clamp(0, 4)
        tgt = torch.gather(yd, 1, safe_slot)
        tgt_ok = torch.gather(ydv, 1, safe_slot) & out["latest_ct_mask"]
        if tgt_ok.any():
            dist_loss = F.smooth_l1_loss(out["pred_log_dist"][tgt_ok], tgt[tgt_ok], beta=0.25)

    if task == "belief":
        loss = belief_ce + 0.5 * cluster_bce
    elif task == "risk":
        loss = risk_loss
    elif task == "joint":
        loss = risk_loss + 1.0 * belief_ce + 0.5 * cluster_bce + (0.5 * dist_loss if use_dist else 0.0)
    else:
        raise ValueError(task)
    return loss, belief_ce.detach(), cluster_bce.detach(), risk_loss.detach(), dist_loss.detach()


@torch.inference_mode()
def predict_indices(model, tokens, offsets, indices, batch_size: int, device: torch.device, extra=None):
    model.eval()
    n = len(indices)
    belief_p = np.zeros((n, 3), dtype=np.float64)
    cluster_p = np.zeros((n, 2), dtype=np.float64)
    risk_p = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        sub = indices[start : start + batch_size]
        x_np, m_np = _fetch_batch(tokens, offsets, sub)
        if extra is not None:
            out = model(
                _to_device(x_np, device),
                torch.as_tensor(m_np, dtype=torch.bool, device=device),
                extra=_to_device(extra[sub], device),
            )
        else:
            out = model(_to_device(x_np, device), torch.as_tensor(m_np, dtype=torch.bool, device=device))
        end = start + len(sub)
        bp = torch.softmax(out["belief_logits"], dim=-1).cpu().numpy().astype(np.float64)
        belief_p[start:end] = bp / bp.sum(axis=1, keepdims=True)
        cluster_p[start:end] = torch.sigmoid(out["cluster_logits"]).cpu().numpy().astype(np.float64)
        risk_p[start:end] = torch.sigmoid(out["risk_logit"]).cpu().numpy().astype(np.float64)
    return belief_p, cluster_p, risk_p


@torch.inference_mode()
def eval_split(model, tokens, offsets, indices, supervision, batch_size: int, device: torch.device, use_dist: bool, extra=None):
    model.eval()
    yb_all = supervision["belief"]
    yc_all = supervision["cluster"].astype(np.float32)
    yr_all = supervision["risk"].astype(np.float32)
    ed = supervision["enemy_distance"]
    ydv_all = np.isfinite(ed)
    yd_all = np.log1p(np.where(ydv_all, ed, 0.0) / 1000.0).astype(np.float32)

    tot_n = 0
    sums = np.zeros(4, dtype=np.float64)  # ce, cluster, risk, dist
    for start in range(0, len(indices), batch_size):
        sub = indices[start : start + batch_size]
        x_np, m_np = _fetch_batch(tokens, offsets, sub)
        if extra is not None:
            out = model(
                _to_device(x_np, device),
                torch.as_tensor(m_np, dtype=torch.bool, device=device),
                extra=_to_device(extra[sub], device),
            )
        else:
            out = model(_to_device(x_np, device), torch.as_tensor(m_np, dtype=torch.bool, device=device))
        _, b_ce, c_bce, r_loss, d_loss = _compute_losses(
            out,
            _to_device(yb_all[sub], device),
            _to_device(yc_all[sub], device),
            _to_device(yr_all[sub], device),
            _to_device(yd_all[sub], device),
            torch.as_tensor(ydv_all[sub], dtype=torch.bool, device=device),
            task="joint",
            use_dist=use_dist,
        )
        k = len(sub)
        tot_n += k
        sums += np.array([b_ce.item(), c_bce.item(), r_loss.item(), d_loss.item()]) * k
    b_ce, c_bce, r_loss, d_loss = sums / max(tot_n, 1)
    joint = r_loss + 1.0 * b_ce + 0.5 * c_bce + (0.5 * d_loss if use_dist else 0.0)
    return {
        "belief_ce": float(b_ce),
        "cluster_bce": float(c_bce),
        "risk_loss": float(r_loss),
        "dist_huber": float(d_loss),
        "joint_loss": float(joint),
    }


def train_single_head(
    model_name: str,
    task: str,
    tr_idx,
    va_idx,
    tokens,
    offsets,
    supervision,
    args,
    seed: int,
    device: torch.device,
    extra=None,
):
    set_seed(seed + (1000 if task == "risk" else 0))
    encoding = getattr(args, "encoding", "log1p")
    extra_dim = 0 if extra is None else int(extra.shape[1])
    model = build_model(
        model_name, args.d_model, args.n_layers, args.n_heads, args.dropout, encoding=encoding, extra_dim=extra_dim
    ).to(device)
    use_dist = model_name in ("m3", "m3_decoupled", "m3_aux_only", "m3_aux_only_plus")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = (len(tr_idx)+args.batch_size-1)//args.batch_size
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1/steps, total_iters=max(1,steps-1))
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1,(args.epochs-1)*steps))

    yb_all = supervision["belief"]
    yc_all = supervision["cluster"].astype(np.float32)
    yr_all = supervision["risk"].astype(np.float32)
    ed = supervision["enemy_distance"]
    ydv_all = np.isfinite(ed)
    yd_all = np.log1p(np.where(ydv_all, ed, 0.0) / 1000.0).astype(np.float32)

    select_key = {"belief": "belief_ce", "risk": "risk_loss", "joint": "joint_loss"}[task]
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    best_metrics = None
    decoupled = model_name == "m3_decoupled" and task == "joint"
    best_belief_val = float("inf")
    best_belief_state = None
    best_risk_val = float("inf")
    best_risk_state = None
    history = []

    rng = np.random.default_rng(seed + (2000 if task == "risk" else 0))
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(tr_idx)
        for start in range(0, len(perm), args.batch_size):
            used_lr = opt.param_groups[0]["lr"]
            sub = perm[start : start + args.batch_size]
            x_np, m_np = _fetch_batch(tokens, offsets, sub)
            opt.zero_grad(set_to_none=True)
            if extra is not None:
                out = model(
                    _to_device(x_np, device),
                    torch.as_tensor(m_np, dtype=torch.bool, device=device),
                    extra=_to_device(extra[sub], device),
                )
            else:
                out = model(_to_device(x_np, device), torch.as_tensor(m_np, dtype=torch.bool, device=device))
            loss, _, _, _, _ = _compute_losses(
                out,
                _to_device(yb_all[sub], device),
                _to_device(yc_all[sub], device),
                _to_device(yr_all[sub], device),
                _to_device(yd_all[sub], device),
                torch.as_tensor(ydv_all[sub], dtype=torch.bool, device=device),
                task=task,
                use_dist=use_dist,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            (warmup if epoch == 1 else cosine).step()

        va_m = (
            eval_split(model, tokens, offsets, va_idx, supervision, args.batch_size, device, use_dist, extra=extra)
            if extra is not None
            else eval_split(model, tokens, offsets, va_idx, supervision, args.batch_size, device, use_dist)
        )
        history.append({"epoch": epoch, "last_lr": used_lr, **va_m})
        if va_m[select_key] < best_val:
            best_val = va_m[select_key]
            best_epoch = epoch
            best_metrics = va_m
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if decoupled:
            if va_m["belief_ce"] < best_belief_val:
                best_belief_val = va_m["belief_ce"]
                best_belief_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if va_m["risk_loss"] < best_risk_val:
                best_risk_val = va_m["risk_loss"]
                best_risk_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if decoupled:
        model.load_state_dict(best_belief_state)
        model._decoupled_risk_state = best_risk_state
    else:
        model.load_state_dict(best_state)
    return model, {
        "params": count_parameters(model),
        "best_epoch": best_epoch,
        "best_val_belief_ce_epoch": min(history,key=lambda x:x["belief_ce"])["epoch"],
        "best_val_risk_loss_epoch": min(history,key=lambda x:x["risk_loss"])["epoch"],
        "best_val": best_metrics,
        "history": history,
    }


def train_fold(t: int, model_name: str, fold: str, seed: int, tokens, offsets, meta, split, supervision, args, device):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"t{t}_{model_name}_s{seed}_{fold}.parquet"
    json_path = out_dir / f"t{t}_{model_name}_s{seed}_{fold}.json"
    if pq_path.exists() and json_path.exists() and not args.overwrite:
        return json.loads(json_path.read_text(encoding="utf8"))

    tr = np.asarray(split[fold]["train"], dtype=np.int64)
    va = np.asarray(split[fold]["validation"], dtype=np.int64)
    te = np.asarray(split[fold]["development"], dtype=np.int64)
    ids = np.r_[va, te]

    t0 = time.perf_counter()
    if model_name in ("m1", "m2"):
        b_model, b_info = train_single_head(
            model_name, "belief", tr, va, tokens, offsets, supervision, args, seed, device
        )
        r_model, r_info = train_single_head(
            model_name, "risk", tr, va, tokens, offsets, supervision, args, seed, device
        )
        belief_p, cluster_p, _ = predict_indices(b_model, tokens, offsets, ids, args.batch_size, device)
        _, _, risk_p = predict_indices(r_model, tokens, offsets, ids, args.batch_size, device)
        info = {
            "params_per_head": b_info["params"],
            "belief_head": b_info,
            "risk_head": r_info,
        }
    else:
        j_model, j_info = train_single_head(
            model_name, "joint", tr, va, tokens, offsets, supervision, args, seed, device
        )
        belief_p, cluster_p, risk_p = predict_indices(j_model, tokens, offsets, ids, args.batch_size, device)
        if hasattr(j_model, "_decoupled_risk_state"):
            j_model.load_state_dict(j_model._decoupled_risk_state)
            _, _, risk_p = predict_indices(j_model, tokens, offsets, ids, args.batch_size, device)
        info = {"params": j_info["params"], "joint_head": j_info}
    elapsed = time.perf_counter() - t0

    result = meta.iloc[ids].copy()
    result["fold"] = fold
    result["risk"] = supervision["risk"][ids]
    result[["A", "B", "other"]] = supervision["counts"][ids]
    result[f"{model_name}_risk"] = risk_p
    for j in range(3):
        result[f"{model_name}_p{j}"] = belief_p[:, j]
        if j < 2:
            result[f"{model_name}_two{j}"] = cluster_p[:, j]
    require(np.isfinite(result.select_dtypes("number")).all().all(), "non-finite predictions")
    result.to_parquet(pq_path, index=False)

    # Quick dev summary for logging only (not used for selection)
    dev_mask = result["year"].to_numpy() == 2025
    q_mask = dev_mask & result["quiet"].to_numpy()
    y_b = result[["A", "B", "other"]].to_numpy()
    y_b = y_b / y_b.sum(1, keepdims=True)
    dev_ce = float(-(y_b[dev_mask] * np.log(belief_p[dev_mask].clip(1e-15))).sum(1).mean())
    q_ce = float(-(y_b[q_mask] * np.log(belief_p[q_mask].clip(1e-15))).sum(1).mean())
    dev_auc = _binary_auc(result["risk"].to_numpy()[dev_mask], risk_p[dev_mask])
    q_auc = _binary_auc(result["risk"].to_numpy()[q_mask], risk_p[q_mask])

    receipt = {
        "t": t,
        "model": model_name,
        "encoding": getattr(args, "encoding", "log1p"),
        "tokens_path": str(getattr(args, "tokens_path", "") or (ROOT / str(t) / "tokens.npy")),
        "fold": fold,
        "seed": seed,
        "elapsed_sec": round(elapsed, 2),
        "dev_unweighted": {"belief_ce": round(dev_ce, 5), "risk_auc": round(dev_auc, 5)},
        "quiet_unweighted": {"belief_ce": round(q_ce, 5), "risk_auc": round(q_auc, 5)},
        **info,
    }
    json_path.write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(
        f"[t={t} {model_name} s={seed} {fold}] {elapsed:.1f}s | dev CE={dev_ce:.4f} AUC={dev_auc:.4f} | quiet CE={q_ce:.4f} AUC={q_auc:.4f}",
        flush=True,
    )
    return receipt


def summarize_outputs(t: int, models, seeds, folds_run, out_dir: Path):
    """Aggregate completed 6-fold runs with 10,000-cluster bootstrap vs CatBoost/Linear baselines."""
    if set(folds_run) != set(MAPS):
        return
    from .ladder_stats import evaluate

    cat_local = pd.read_parquet(ROOT / "cat" / f"pred{t}.parquet")
    lin_local = pd.read_parquet(ROOT / "linear" / f"pred{t}.parquet")
    tok_path = ROOT / "cat_tokens" / f"pred{t}.parquet"
    cat_tok = pd.read_parquet(tok_path) if tok_path.exists() else None

    for seed in seeds:
        merged = pd.DataFrame()
        base_cols = None
        trained_arms = []
        for m in models:
            paths = [out_dir / f"t{t}_{m}_s{seed}_{f}.parquet" for f in MAPS]
            if not all(p.exists() for p in paths):
                continue
            df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
            df.to_parquet(out_dir / f"pred{t}_{m}_s{seed}.parquet", index=False)
            if base_cols is None:
                merged = df.copy()
                base_cols = df.loc[:, :"other"]
            else:
                pd.testing.assert_frame_equal(df.loc[:, :"other"], base_cols)
                for suf in ("_risk", "_p0", "_p1", "_p2", "_two0", "_two1"):
                    merged[m + suf] = df[m + suf].to_numpy()
            trained_arms.append(m)

        if not trained_arms:
            continue

        # Align with existing baselines
        pd.testing.assert_frame_equal(base_cols, cat_local.loc[:, :"other"])
        ref_arms = ["cat_local", "lin_local"]
        for src_name, f_src, src_col in (("cat_local", cat_local, "local"), ("lin_local", lin_local, "local")):
            for suf in ("_risk", "_p0", "_p1", "_p2", "_two0", "_two1"):
                merged[src_name + suf] = f_src[src_col + suf].to_numpy()
        if cat_tok is not None:
            pd.testing.assert_frame_equal(base_cols, cat_tok.loc[:, :"other"])
            for arm_src in ("tok_only", "tok_plus"):
                for suf in ("_risk", "_p0", "_p1", "_p2", "_two0", "_two1"):
                    merged[arm_src + suf] = cat_tok[arm_src + suf].to_numpy()
            ref_arms.extend(["tok_only", "tok_plus"])

        all_arms = ref_arms + trained_arms
        metrics, paired = [], []
        for part in ("all", "quiet", "validation"):
            dev = merged[merged.year.lt(2025) if part == "validation" else merged.year.eq(2025)]
            if part == "quiet":
                dev = dev[dev.quiet]
            events = np.unique(dev.event_id)
            n = len(events)
            draws = np.ones((1, n))
            if part != "validation":
                draws = np.vstack([draws, np.random.default_rng(61473).multinomial(n, np.full(n, 1 / n), 10000)])
            per = [evaluate(dev[dev.fold == name], events, draws, all_arms) for name in MAPS]
            data = {}
            for arm in all_arms:
                data[arm] = {}
                for k in per[0][arm]:
                    vals = np.stack([v[arm][k] for v in per])
                    data[arm][k] = vals
                    metrics.append([t, seed, part, arm, k, vals[:, 0].mean(), vals[:-1, 0].mean(), *vals[:, 0]])
            if part == "validation":
                continue
            for num in (6, 5):
                pairs_to_test = []
                for m in trained_arms:
                    pairs_to_test.append(("cat_local", m))
                    if "tok_only" in ref_arms:
                        pairs_to_test.append(("tok_only", m))
                    if "tok_plus" in ref_arms:
                        pairs_to_test.append(("tok_plus", m))
                for a, b in [
                    ("m1", "m2"),
                    ("m2", "m3"),
                    ("m2", "m3_aux_only"),
                    ("m3_aux_only", "m3"),
                    ("m1", "m3"),
                    ("m3_nodist", "m3"),
                    ("m2", "m3_decoupled"),
                    ("m3", "m3_decoupled"),
                    ("m1", "m3_decoupled"),
                ]:
                    if a in trained_arms and b in trained_arms:
                        pairs_to_test.append((a, b))
                for a, b in pairs_to_test:
                    for k in data[b]:
                        d = (data[b][k][:num] - data[a][k][:num]).mean(0)
                        sample = d[1:][np.isfinite(d[1:])]
                        require(len(sample) >= 9500, f"insufficient draws {t} {part} {num} {k}")
                        paired.append([t, seed, part, num, b + "-" + a, k, d[0], *np.quantile(sample, [0.025, 0.975]), len(sample)])

        pd.DataFrame(metrics, columns="t seed part arm metric six five ".split() + list(MAPS)).to_csv(
            out_dir / f"metrics_t{t}_s{seed}.csv", index=False
        )
        pd.DataFrame(paired, columns="t seed part maps comparison metric delta lo hi valid".split()).to_csv(
            out_dir / f"paired_t{t}_s{seed}.csv", index=False
        )
        print(f"Saved metrics_t{t}_s{seed}.csv & paired_t{t}_s{seed}.csv", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--t", type=int, choices=[40, 55], default=40)
    p.add_argument("--models", type=str, default="m1,m2,m3")
    p.add_argument("--folds", type=str, default="all")
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--encoding", choices=["log1p", "prox", "prox_v2"], default="log1p")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out-dir", type=Path, default=ROOT / "neural_pilot_v1")
    p.add_argument("--tokens-path", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip-summary", action="store_true")
    p.add_argument("--summary-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    folds_run = list(MAPS) if args.folds == "all" else [f.strip() for f in args.folds.split(",") if f.strip()]

    if not args.summary_only:
        if args.device == "cpu":
            torch.set_num_threads(args.threads)
        device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

        src = ROOT / str(args.t)
        tok_path = args.tokens_path if args.tokens_path is not None else (src / "tokens.npy")
        tokens = np.load(tok_path)
        offsets = np.load(src / "offsets.npy")
        store = build_padded_store(tokens, offsets)
        del tokens
        meta = pd.read_parquet(src / "meta.parquet")
        split = load(src / "folds.json")
        supervision = np.load(src / "privileged.npz")

        for seed in seeds:
            for fold in folds_run:
                for m in models:
                    train_fold(args.t, m, fold, seed, store, None, meta, split, supervision, args, device)

    if not args.skip_summary:
        summarize_outputs(args.t, models, seeds, folds_run, Path(args.out_dir))


if __name__ == "__main__":
    main()
