"""Scale-free continuous topology & timing summaries from public async tokens."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import MAPS, load, require, save
from .export_v1 import ROOT
from .ladder_stats import evaluate
from .stream import BLOOM, KILL, STATE, TAU, THROW, TYPES

SMOKE_CODE = TYPES.index("smoke")
MOLO_CODE = TYPES.index("molotov")
SM_CODES = (MOLO_CODE, SMOKE_CODE)


def _group_stats(rows, values, n, masks=None):
    """Return min, mean, max per row (NaN where empty) and count."""
    if masks is not None:
        rows = rows[masks]
        values = values[masks]
    finite = np.isfinite(values)
    rows = rows[finite]
    values = values[finite]
    cnt = np.bincount(rows, minlength=n)
    out_min = np.full(n, np.nan, dtype=np.float64)
    out_max = np.full(n, np.nan, dtype=np.float64)
    out_mean = np.full(n, np.nan, dtype=np.float64)
    if len(rows) == 0:
        return out_min, out_mean, out_max, cnt
    sums = np.bincount(rows, weights=values, minlength=n)
    nz = cnt > 0
    out_mean[nz] = sums[nz] / cnt[nz]
    tmp_min = np.full(n, np.inf, dtype=np.float64)
    tmp_max = np.full(n, -np.inf, dtype=np.float64)
    np.minimum.at(tmp_min, rows, values)
    np.maximum.at(tmp_max, rows, values)
    out_min[nz] = tmp_min[nz]
    out_max[nz] = tmp_max[nz]
    return out_min, out_mean, out_max, cnt


def _weighted_mean(rows, values, weights, valid, n):
    rows = rows[valid]
    values = values[valid]
    weights = weights[valid]
    out = np.full(n, np.nan, dtype=np.float64)
    if len(rows) == 0:
        return out
    w_sum = np.bincount(rows, weights=weights, minlength=n)
    vw_sum = np.bincount(rows, weights=values * weights, minlength=n)
    nz = w_sum > 1e-12
    out[nz] = vw_sum[nz] / w_sum[nz]
    return out


def _bloom_group_features(rows, sub_idx, x, n):
    """Continuous temporal & normalized topological features for WORLD_BLOOM subset."""
    r = rows[sub_idx]
    age = x[sub_idx, 3].astype(np.float64)
    dists = x[sub_idx, 13:18].astype(np.float64)  # A, B, ct, t, nearest
    w8 = np.exp(-np.clip(age, 0.0, 60.0) / 8.0)

    cnt = np.bincount(r, minlength=n).astype(np.float64)
    c5 = np.bincount(r[age <= 5.0], minlength=n).astype(np.float64)
    c10 = np.bincount(r[age <= 10.0], minlength=n).astype(np.float64)
    c22 = np.bincount(r[age <= 22.0], minlength=n).astype(np.float64)

    min_age, mean_age, _, _ = _group_stats(r, age, n)
    mean_age2 = _group_stats(r, age * age, n)[1]
    std_age = np.where(cnt > 1, np.sqrt(np.maximum(mean_age2 - mean_age ** 2, 0.0)), np.where(cnt == 1, 0.0, np.nan))

    # Rapid consecutive bloom bursts (gap <= 4.0s within same window)
    burst = np.zeros(n, dtype=np.float64)
    if len(r) > 1:
        order = np.lexsort((age, r))
        ro = r[order]
        ao = age[order]
        same_win = ro[1:] == ro[:-1]
        close_dt = (ao[1:] - ao[:-1]) <= 4.0
        np.add.at(burst, ro[1:][same_win & close_dt], 1.0)

    feats = [cnt, c5, c10, c22, burst, min_age, mean_age, std_age]
    mins = []
    for k in range(5):  # A, B, ct, t, nearest
        dk = dists[:, k]
        vk = dk >= 0.0
        d_min, d_mean, _, _ = _group_stats(r, dk, n, vk)
        d_w = _weighted_mean(r, dk, w8, vk, n)
        feats.extend([d_min, d_mean, d_w])
        if k in (0, 1, 4):
            mins.append((k, d_min))

    # Asymmetry: min_A - min_B
    feats.append(mins[0][1] - mins[1][1])

    # Recent <= 5s min distance to A, B, nearest
    recent = age <= 5.0
    for k in (0, 1, 4):
        dk = dists[:, k]
        vk = recent & (dk >= 0.0)
        feats.append(_group_stats(r, dk, n, vk)[0])

    return np.column_stack(feats)


def extract_token_summary(tokens, offsets):
    """Extract map-scale-free continuous topology/timing summaries from public tokens only.

    Strictly avoids raw coordinates (cols 8, 9, 10) and raw CT slot identity (col 4).
    """
    tokens = np.asarray(tokens)
    offsets = np.asarray(offsets)
    n = len(offsets) - 1
    lengths = np.diff(offsets)
    rows = np.repeat(np.arange(n, dtype=np.int64), lengths)

    kind = tokens[:, 0].astype(np.int64)
    sub = tokens[:, 1].astype(np.int64)
    age = tokens[:, 3].astype(np.float64)
    alive = tokens[:, 5].astype(np.float64)
    ct_dead = tokens[:, 6].astype(np.float64)
    t_dead = tokens[:, 7].astype(np.float64)
    dist = tokens[:, 13:18].astype(np.float64)  # A, B, ct, t, nearest

    blocks = []

    # 1. WORLD_BLOOM: all, smoke, molotov
    is_bloom = kind == BLOOM
    for mask in (is_bloom, is_bloom & (sub == SMOKE_CODE), is_bloom & (sub == MOLO_CODE)):
        blocks.append(_bloom_group_features(rows, np.flatnonzero(mask), tokens, n))

    # Zone counts for bloom smoke/molotov (used for world - own_throw proxy diffs)
    b_idx = np.flatnonzero(is_bloom)
    rb = rows[b_idx]
    ab = age[b_idx]
    db = dist[b_idx, :2]
    db_valid = (db >= 0.0).all(axis=1)
    zb = np.where(db_valid & (np.where(db_valid[:, None], db, np.inf).min(1) <= TAU),
                  np.where(db_valid[:, None], db, np.inf).argmin(1), 2)
    b_all = np.bincount(rb, minlength=n).astype(np.float64)
    b_5 = np.bincount(rb[ab <= 5.0], minlength=n).astype(np.float64)
    b_10 = np.bincount(rb[ab <= 10.0], minlength=n).astype(np.float64)
    b_zA = np.bincount(rb[zb == 0], minlength=n).astype(np.float64)
    b_zB = np.bincount(rb[zb == 1], minlength=n).astype(np.float64)
    b_zA_10 = np.bincount(rb[(zb == 0) & (ab <= 10.0)], minlength=n).astype(np.float64)
    b_zB_10 = np.bincount(rb[(zb == 1) & (ab <= 10.0)], minlength=n).astype(np.float64)

    # 2. CT_THROW: all & smoke/molotov
    is_throw = kind == THROW
    is_throw_sm = is_throw & np.isin(sub, SM_CODES)
    for mask in (is_throw, is_throw_sm):
        idx = np.flatnonzero(mask)
        rt = rows[idx]
        at = age[idx]
        dt = dist[idx, :2]
        wt = np.exp(-np.clip(at, 0.0, 60.0) / 8.0)
        c_all = np.bincount(rt, minlength=n).astype(np.float64)
        c_5 = np.bincount(rt[at <= 5.0], minlength=n).astype(np.float64)
        c_10 = np.bincount(rt[at <= 10.0], minlength=n).astype(np.float64)
        min_at = _group_stats(rt, at, n)[0]
        dA_min = _group_stats(rt, dt[:, 0], n, dt[:, 0] >= 0.0)[0]
        dB_min = _group_stats(rt, dt[:, 1], n, dt[:, 1] >= 0.0)[0]
        dA_w = _weighted_mean(rt, dt[:, 0], wt, dt[:, 0] >= 0.0, n)
        dB_w = _weighted_mean(rt, dt[:, 1], wt, dt[:, 1] >= 0.0, n)
        blocks.append(np.column_stack([c_all, c_5, c_10, min_at, dA_min, dB_min, dA_w, dB_w]))

    # Diff between world blooms and own smoke/molotov throws
    ot_idx = np.flatnonzero(is_throw_sm)
    rot = rows[ot_idx]
    aot = age[ot_idx]
    dot = dist[ot_idx, :2]
    dot_valid = (dot >= 0.0).all(axis=1)
    zot = np.where(dot_valid & (np.where(dot_valid[:, None], dot, np.inf).min(1) <= TAU),
                   np.where(dot_valid[:, None], dot, np.inf).argmin(1), 2)
    o_all = np.bincount(rot, minlength=n).astype(np.float64)
    o_5 = np.bincount(rot[aot <= 5.0], minlength=n).astype(np.float64)
    o_10 = np.bincount(rot[aot <= 10.0], minlength=n).astype(np.float64)
    o_zA = np.bincount(rot[zot == 0], minlength=n).astype(np.float64)
    o_zB = np.bincount(rot[zot == 1], minlength=n).astype(np.float64)
    o_zA_10 = np.bincount(rot[(zot == 0) & (aot <= 10.0)], minlength=n).astype(np.float64)
    o_zB_10 = np.bincount(rot[(zot == 1) & (aot <= 10.0)], minlength=n).astype(np.float64)
    blocks.append(np.column_stack([
        b_all - o_all, b_5 - o_5, b_10 - o_10,
        b_zA - o_zA, b_zB - o_zB,
        b_zA_10 - o_zA_10, b_zB_10 - o_zB_10,
    ]))

    # 3. PUBLIC_KILL
    k_idx = np.flatnonzero(kind == KILL)
    rk = rows[k_idx]
    ak = age[k_idx]
    sk = sub[k_idx]  # 1 = CT victim
    ct_dead_tot = np.zeros(n, dtype=np.float64)
    t_dead_tot = np.zeros(n, dtype=np.float64)
    if len(k_idx) > 0:
        np.maximum.at(ct_dead_tot, rk, ct_dead[k_idx])
        np.maximum.at(t_dead_tot, rk, t_dead[k_idx])
    last_kill_age = _group_stats(rk, ak, n)[0]
    ctk_mask = sk == 1
    ctk_idx = k_idx[ctk_mask]
    rctk = rows[ctk_idx]
    actk = age[ctk_idx]
    last_ct_dead_age = _group_stats(rctk, actk, n)[0]
    # Distances of latest CT victim per round
    last_ct_dists = np.full((n, 4), np.nan, dtype=np.float64)
    if len(ctk_idx) > 0:
        # Tokens are sorted by (id, timestamp); latest CT kill for each row is last in order
        order_ct = np.lexsort((-actk, rctk))
        rctk_s = rctk[order_ct]
        ctk_s = ctk_idx[order_ct]
        last_pos = np.r_[np.flatnonzero(rctk_s[1:] != rctk_s[:-1]), len(rctk_s) - 1]
        sel_rows = rctk_s[last_pos]
        sel_toks = dist[ctk_s[last_pos], :4]
        last_ct_dists[sel_rows] = np.where(sel_toks >= 0.0, sel_toks, np.nan)
    blocks.append(np.column_stack([ct_dead_tot, t_dead_tot, last_kill_age, last_ct_dead_age, last_ct_dists]))

    # 4. CT_STATE (slot-agnostic): current live frame & previous frame delta
    s_idx = np.flatnonzero((kind == STATE) & (alive > 0.5))
    rs = rows[s_idx]
    ags = age[s_idx]
    ds = dist[s_idx, :4]  # A, B, ct, t
    cur_m = ags == 0.0
    cur_r = rs[cur_m]
    cur_d = ds[cur_m]
    n_live = np.bincount(cur_r, minlength=n).astype(np.float64)
    cur_v = (cur_d >= 0.0).all(axis=1)
    n_live_valid = np.bincount(cur_r[cur_v], minlength=n).astype(np.float64)

    cur_means = []
    cur_feats = [n_live, n_live_valid]
    for k in range(4):
        dk = cur_d[:, k]
        vk = dk >= 0.0
        dmin, dmean, dmax, _ = _group_stats(cur_r, dk, n, vk)
        cur_feats.extend([dmin, dmean, dmax])
        cur_means.append(dmean)

    # Previous CT frame: minimum positive age per round
    prev_cand = np.flatnonzero(~cur_m)
    min_prev_age = _group_stats(rs[prev_cand], ags[prev_cand], n)[0]
    is_prev = (~cur_m) & (np.abs(ags - min_prev_age[rs]) < 1e-4)
    prev_r = rs[is_prev]
    prev_d = ds[is_prev]
    for k in range(4):
        pmean = _group_stats(prev_r, prev_d[:, k], n, prev_d[:, k] >= 0.0)[1]
        cur_feats.append(cur_means[k] - pmean)

    blocks.append(np.column_stack(cur_feats))

    out = np.hstack(blocks)
    out = np.where(np.isfinite(out), out, np.nan)
    return out


def fit_cat(x, y, test, seed=42):
    m = CatBoostClassifier(
        iterations=60,
        depth=4,
        learning_rate=0.1,
        l2_leaf_reg=5,
        random_seed=seed,
        task_type="CPU",
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    if y.ndim == 2:
        row, cls = np.nonzero(y)
        m.fit(x[row], cls, sample_weight=y[row, cls])
        return m.predict_proba(test, thread_count=2)
    m.fit(x, y)
    return m.predict_proba(test, thread_count=2)[:, 1]


def run_baselines(out_dir=ROOT / "cat_tokens"):
    out_dir.mkdir(parents=True, exist_ok=True)
    for t in (40, 55):
        src = ROOT / str(t)
        meta = pd.read_parquet(src / "meta.parquet")
        split = load(src / "folds.json")
        supervision = np.load(src / "privileged.npz")
        features = np.load(src / "baseline.npz")
        tokens = np.load(src / "tokens.npy", mmap_mode="r")
        offsets = np.load(src / "offsets.npy", mmap_mode="r")

        tok_feats = extract_token_summary(tokens, offsets)
        require(tok_feats.shape[0] == len(meta), "row count mismatch")
        base_local = np.c_[features["base"], features["pub"], features["local"]]
        arms = {
            "tok_only": tok_feats,
            "tok_plus": np.c_[base_local, tok_feats],
        }
        print(f"t={t} tok_only={tok_feats.shape} tok_plus={arms['tok_plus'].shape}", flush=True)

        paths = []
        for name in MAPS:
            path = out_dir / f"{t}_{name}.parquet"
            paths.append(path)
            if path.exists():
                continue
            tr, va, te = [np.array(split[name][k]) for k in ("train", "validation", "development")]
            ids = np.r_[va, te]
            result = meta.iloc[ids].copy()
            result["fold"] = name
            result["risk"] = supervision["risk"][ids]
            result[["A", "B", "other"]] = supervision["counts"][ids]
            for arm, mat in arms.items():
                # Ensure no all-NaN column in train fold
                valid_cols = np.isfinite(mat[tr]).any(axis=0)
                sub_mat = mat[:, valid_cols]
                fill = SimpleImputer(strategy="median", add_indicator=True).fit(sub_mat[tr])
                train_x = fill.transform(sub_mat[tr])
                scaler = StandardScaler().fit(train_x)
                x = scaler.transform(train_x)
                test_x = scaler.transform(fill.transform(sub_mat[ids]))
                result[arm + "_risk"] = fit_cat(x, supervision["risk"][tr], test_x)
                p = fit_cat(x, supervision["belief"][tr], test_x)
                for j in range(3):
                    result[arm + "_p" + str(j)] = p[:, j]
                    if j < 2:
                        result[arm + "_two" + str(j)] = fit_cat(x, supervision["cluster"][tr, j], test_x)
            require(np.isfinite(result.select_dtypes("number")).all().all(), "invalid score")
            result.to_parquet(path, index=False)
            print(f"cat_tokens t={t} fold={name} done", flush=True)
        pd.concat([pd.read_parquet(p) for p in paths]).to_parquet(out_dir / f"pred{t}.parquet", index=False)


def compare_baselines(out_dir=ROOT / "cat_tokens"):
    metrics, paired = [], []
    new_arms = ("tok_only", "tok_plus")
    for t in (40, 55):
        f_new = pd.read_parquet(out_dir / f"pred{t}.parquet")
        f_cat = pd.read_parquet(ROOT / "cat" / f"pred{t}.parquet")
        f_lin = pd.read_parquet(ROOT / "linear" / f"pred{t}.parquet")
        pd.testing.assert_frame_equal(f_new.loc[:, :"other"], f_cat.loc[:, :"other"])
        pd.testing.assert_frame_equal(f_new.loc[:, :"other"], f_lin.loc[:, :"other"])

        # Combine needed columns for paired evaluation
        merged = f_new.copy()
        for src_name, f_src in (("cat_local", f_cat), ("lin_local", f_lin)):
            for suffix in ("_risk", "_p0", "_p1", "_p2", "_two0", "_two1"):
                merged[src_name + suffix] = f_src["local" + suffix].to_numpy()
        all_arms = ("cat_local", "lin_local", "tok_only", "tok_plus")

        for part in ("all", "quiet", "validation"):
            dev = merged[merged.year.lt(2025) if part == "validation" else merged.year.eq(2025)]
            if part == "quiet":
                dev = dev[dev.quiet]
            events = np.unique(dev.event_id)
            n = len(events)
            draws = np.ones((1, n))
            if part != "validation":
                require(dev.rid.is_unique and dev.fold.eq(dev.map_name).all(), "folds")
                draws = np.vstack([draws, np.random.default_rng(61473).multinomial(n, np.full(n, 1 / n), 10000)])
            per = []
            for name in MAPS:
                g = dev[dev.fold == name]
                per.append(evaluate(g, events, draws, all_arms))
            data = {}
            for arm in all_arms:
                data[arm] = {}
                for k in per[0][arm]:
                    vals = np.stack([v[arm][k] for v in per])
                    data[arm][k] = vals
                    if arm in new_arms or arm == "cat_local":
                        metrics.append([t, part, arm, k, vals[:, 0].mean(), vals[:-1, 0].mean(), *vals[:, 0]])
            if part == "validation":
                continue
            for num in (6, 5):
                for a, b in [("cat_local", "tok_only"), ("cat_local", "tok_plus"),
                             ("lin_local", "tok_plus"), ("tok_only", "tok_plus")]:
                    for k in data[b]:
                        d = (data[b][k][:num] - data[a][k][:num]).mean(0)
                        sample = d[1:][np.isfinite(d[1:])]
                        require(len(sample) >= 9500, f"insufficient draws {t} {part} {num} {k}")
                        paired.append([t, part, num, b + "-" + a, k, d[0], *np.quantile(sample, [0.025, 0.975]), len(sample)])
            print(f"evaluated t={t} part={part}", flush=True)

    pd.DataFrame(metrics, columns="t part arm metric six five ".split() + list(MAPS)).to_csv(
        out_dir / "metrics.csv", index=False
    )
    pd.DataFrame(paired, columns="t part maps comparison metric delta lo hi valid".split()).to_csv(
        out_dir / "paired.csv", index=False
    )


if __name__ == "__main__":
    require(MAPS[-1] == "de_nuke", "map order")
    with threadpool_limits(1):
        run_baselines()
        compare_baselines()
