"""Export unified 3D distance tokens (removing Nuke-only |dz|>110 -> -1 clipping) without altering original 40/."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from scripts.topo_utility.common import DEV, MAPS, load, require, save, sha
from .export_v1 import ROOT
from .ladder_stats import evaluate
from .stream import topology
from .token_summary import extract_token_summary, fit_cat


def build_unified_3d(src_dir: Path = ROOT / "40", dst_dir: Path = ROOT / "40_u3d"):
    dst_dir.mkdir(parents=True, exist_ok=True)
    out_path = dst_dir / "tokens.npy"
    rec_path = dst_dir / "receipt.json"
    if out_path.exists() and rec_path.exists():
        print(f"Already exists: {out_path}")
        return np.load(out_path, mmap_mode="r"), load(rec_path)

    require(not out_path.exists(), "partial export")
    sources = ("tokens.npy", "privileged.npz")
    hashes = {k: sha(src_dir / k) for k in sources}
    orig = np.load(src_dir / "tokens.npy")
    offsets = np.load(src_dir / "offsets.npy")
    meta = pd.read_parquet(src_dir / "meta.parquet")
    anchors = {name: load(DEV / "static" / f"{name}.json")["anchors"] for name in MAPS}

    lengths = np.diff(offsets)
    require(set(meta.year.unique()) == {2023, 2024, 2025}, "development only")
    require(len(meta) == len(lengths) and offsets[0] == 0 and offsets[-1] == len(orig)
            and lengths.min() > 0 and set(meta.map_name) == set(MAPS), "token alignment")
    rows = np.repeat(np.arange(len(meta), dtype=np.int64), lengths)
    map_names = meta["map_name"].to_numpy()[rows]

    new_tok = orig.copy()
    max_diff_non_nuke = 0.0
    max_diff_ct_t = 0.0
    per_map = {}

    for name in MAPS:
        sel = np.flatnonzero(map_names == name)
        sub = orig[sel]
        xyz = np.where(sub[:, 11:12] > 0.5, sub[:, 8:11].astype(np.float64), np.nan)
        xyz[sub[:, 12] <= 0.5, 2] = np.nan
        d = topology(xyz, anchors[name], nuke=False)
        d_f = np.where(np.isfinite(d), d, -1.0).astype(np.float32)

        ct_t_diff = float(np.abs(d_f[:, 2:4] - sub[:, 15:17]).max())
        max_diff_ct_t = max(max_diff_ct_t, ct_t_diff)

        if name != "de_nuke":
            diff = float(np.abs(d_f[:, :2] - sub[:, 13:15]).max())
            max_diff_non_nuke = max(max_diff_non_nuke, diff)
            require(diff < 1e-6, f"Unexpected non-Nuke diff on {name}: {diff}")
        else:
            new_tok[sel, 13:15] = d_f[:, :2]
            xy_ok = new_tok[sel, 11] > 0.5
            va = new_tok[sel, 13] >= 0
            vb = new_tok[sel, 14] >= 0
            require(int((xy_ok & (va ^ vb)).sum()) == 0, "One-sided invalid A/B still exists on Nuke")
            per_map["de_nuke_changed_A"] = int((np.abs(d_f[:, 0] - sub[:, 13]) > 1e-6).sum())
            per_map["de_nuke_changed_B"] = int((np.abs(d_f[:, 1] - sub[:, 14]) > 1e-6).sum())

        per_map[name] = len(sel)

    require(np.isfinite(new_tok).all(), "Non-finite entries in unified tokens")
    unchanged = [j for j in range(orig.shape[1]) if j not in (13, 14)]
    other = max(float(abs(orig[:, j] - new_tok[:, j]).max()) for j in unchanged)
    non_nuke = map_names != "de_nuke"
    require(other == max_diff_non_nuke == 0 and np.array_equal(orig[non_nuke], new_tok[non_nuke]),
            "only Nuke A/B columns may change")
    np.save(out_path, new_tok)
    require(all(sha(src_dir / k) == hashes[k] for k in sources), "source changed")

    receipt = {
        "source_sha256": hashes, "output_sha256": sha(out_path),
        "years": sorted(map(int, meta.year.unique())), "max_diff_non_ab": other,
        "windows": len(meta), "length_mean": float(lengths.mean()),
        "length_p99": float(np.percentile(lengths, 99)), "length_max": int(lengths.max()),
        "source": str(src_dir / "tokens.npy"),
        "rows": int(new_tok.shape[0]),
        "max_diff_non_nuke": max_diff_non_nuke,
        "max_diff_ct_t_all_maps": max_diff_ct_t,
        "per_map": per_map,
    }
    save(rec_path, receipt)
    print("Saved unified 3D tokens:", receipt, flush=True)
    return new_tok, receipt


def check_nuke_catboost_u3d(src_dir: Path = ROOT / "40", u3d_dir: Path = ROOT / "40_u3d"):
    """Verify CatBoost tok_only on de_nuke under unified 3D tokens (read-only benchmark)."""
    tokens_u3d = np.load(u3d_dir / "tokens.npy", mmap_mode="r")
    offsets = np.load(src_dir / "offsets.npy", mmap_mode="r")
    meta = pd.read_parquet(src_dir / "meta.parquet")
    split = load(src_dir / "folds.json")
    sup = np.load(src_dir / "privileged.npz")
    cat_old = pd.read_parquet(ROOT / "cat_tokens" / "40_de_nuke.parquet")

    tok_feats = extract_token_summary(tokens_u3d, offsets)
    tr, va, te = [np.array(split["de_nuke"][k]) for k in ("train", "validation", "development")]
    ids = np.r_[va, te]

    valid_cols = np.isfinite(tok_feats[tr]).any(axis=0)
    sub_mat = tok_feats[:, valid_cols]
    fill = SimpleImputer(strategy="median", add_indicator=True).fit(sub_mat[tr])
    train_x = fill.transform(sub_mat[tr])
    scaler = StandardScaler().fit(train_x)
    x = scaler.transform(train_x)
    test_x = scaler.transform(fill.transform(sub_mat[ids]))

    res = meta.iloc[ids].copy()
    res["fold"] = "de_nuke"
    res["risk"] = sup["risk"][ids]
    res[["A", "B", "other"]] = sup["counts"][ids]
    res["tok_u3d_risk"] = fit_cat(x, sup["risk"][tr], test_x)
    p = fit_cat(x, sup["belief"][tr], test_x)
    for j in range(3):
        res[f"tok_u3d_p{j}"] = p[:, j]
        if j < 2:
            res[f"tok_u3d_two{j}"] = fit_cat(x, sup["cluster"][tr, j], test_x)
    for suf in ("_risk", "_p0", "_p1", "_p2", "_two0", "_two1"):
        res["tok_old" + suf] = cat_old["tok_only" + suf].to_numpy(dtype=np.float64)

    for part in ("all", "quiet"):
        sub = res[res.year.eq(2025)]
        if part == "quiet":
            sub = sub[sub.quiet]
        ev = np.unique(sub.event_id)
        draws = np.ones((1, len(ev)))
        ev_res = evaluate(sub, ev, draws, ["tok_old", "tok_u3d"])
        for a in ("tok_old", "tok_u3d"):
            m = {k: float(v[0]) for k, v in ev_res[a].items()}
            print(
                f"CatBoost de_nuke {part:5s} {a:8s}: CE={m['ce']:.4f} ECE={m['ece']:.4f} A2={m['two0']:.4f} B2={m['two1']:.4f} AUC={m['auc']:.4f}"
            )


if __name__ == "__main__":
    build_unified_3d()
    check_nuke_catboost_u3d()
