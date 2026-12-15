"""Gated, zero-retrain Protocol A evaluation pipeline for the sealed 2026 confirmation cohort.

CP2 only permits `manifest` (read-only over 2023-2025 frozen artifacts and assets).
All 2026 operations (`export_2026`, `evaluate_2026`, `run`) fail closed unless all 7
dual-review unseal conditions pass in output/handoff/STATE.json and Git.
"""
import argparse
import io
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.topo_utility.common import DEV, KEY, MAPS, load, require, sha

ROOT = DEV / "causal_v1"
CONFIRM = Path("output/tagnet/topo_utility/confirm_2026")
MANIFEST_PATH = Path("docs/exploration/FROZEN_2026_MANIFEST.json")
PREREG_PATH = Path("docs/exploration/CONFIRM_2026_PREREG.md")
STATE_PATH = Path("output/handoff/STATE.json")

SEEDS = (0, 1, 42)
NET_MODELS = {
    40: ("m1", "m2", "m3_nodist", "m3_aux_only", "m3"),
    55: ("m2", "m3_aux_only", "m3"),
}
TREE_MODELS = ("tok_u3d", "tok_u3d_plus")
NET_CONFIG = dict(
    d_model=96,
    n_layers=3,
    n_heads=4,
    dropout=0.1,
    encoding="prox_v2",
)
BOOTSTRAP_SEED = 61473
BOOTSTRAP_DRAWS = 10000
SUFFIX = ("p0", "p1", "p2", "two0", "two1", "risk")

PAIRS = {
    40: (
        ("m3_aux_only", "tok_u3d"),
        ("m3", "tok_u3d"),
        ("m3_aux_only", "m2"),
        ("m3", "m3_aux_only"),
        ("m3", "m2"),
        ("m3_aux_only", "m3_nodist"),
        ("m3", "m3_nodist"),
        ("m2", "m1"),
        ("m3_aux_only", "tok_u3d_plus"),
        ("m3", "tok_u3d_plus"),
        ("tok_u3d_plus", "tok_u3d"),
        ("m1", "tok_u3d"),
    ),
    55: (
        ("m3_aux_only", "tok_u3d"),
        ("m3", "tok_u3d"),
        ("m3_aux_only", "m2"),
        ("m3", "m3_aux_only"),
        ("m3", "m2"),
        ("m3_aux_only", "tok_u3d_plus"),
        ("m3", "tok_u3d_plus"),
        ("tok_u3d_plus", "tok_u3d"),
    ),
}


def _net_zip_path(t: int, model: str, fold_idx: int, seed: int) -> Path:
    if t == 40 and model == "m3_aux_only":
        return ROOT / "t4_40_aux_v1" / "returns" / f"f{fold_idx}_{model}_{seed}.zip"
    if t == 40:
        return ROOT / "t4_40_prox_v2" / "returns" / f"f{fold_idx}_{model}_{seed}.zip"
    if t == 55:
        return ROOT / "t4_55_prox_v2" / "returns" / f"f{fold_idx}_{model}_{seed}.zip"
    raise ValueError(f"Unsupported horizon/model: t={t}, model={model}")


def _cat_zip_path(t: int, arm: str, map_name: str) -> Path:
    return ROOT / "frozen_cat_v1" / f"t{t}_{arm}_{map_name}.zip"


def build_frozen_manifest(out_path: Path = MANIFEST_PATH) -> dict:
    """Record SHA-256 checksums of all frozen 2023-2024 artifacts and shared assets (zero 2026 access)."""
    manifest = {
        "protocol": "Protocol A (zero-retrain cross-year inference on 2026)",
        "net_config": NET_CONFIG,
        "seeds": list(SEEDS),
        "bootstrap": {"draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        "models": {str(t): list(NET_MODELS[t]) + list(TREE_MODELS) for t in (40, 55)},
        "nets": {},
        "catboost": {},
        "assets": {},
        "exclusions": {},
        "dev_index": {},
    }

    for t in (40, 55):
        manifest["nets"][str(t)] = {}
        for m in NET_MODELS[t]:
            for i, map_name in enumerate(MAPS):
                for s in SEEDS:
                    zp = _net_zip_path(t, m, i, s)
                    require(zp.is_file(), f"missing neural zip: {zp}")
                    with zipfile.ZipFile(zp) as z:
                        require(sorted(z.namelist()) == ["heads.pt", "pred.npz", "receipt.json"], str(zp))
                        rec = json.loads(z.read("receipt.json"))
                    key = f"f{i}_{m}_{s}"
                    manifest["nets"][str(t)][key] = {
                        "path": zp.as_posix(),
                        "sha256": sha(zp),
                        "map_name": map_name,
                        "seed": s,
                        "params": rec["joint"]["params"] if "joint" in rec else rec["belief"]["params"],
                    }

    cat_manifest_path = ROOT / "frozen_cat_v1" / "manifest.json"
    require(cat_manifest_path.is_file(), f"missing {cat_manifest_path}")
    cat_meta = load(cat_manifest_path)
    manifest["catboost"]["manifest_sha256"] = sha(cat_manifest_path)
    manifest["catboost"]["max_parity_diff_overall"] = float(cat_meta["max_parity_diff_overall"])
    manifest["catboost"]["archives"] = {}
    for t in (40, 55):
        for arm in TREE_MODELS:
            for map_name in MAPS:
                key = f"t{t}_{arm}_{map_name}"
                zp = _cat_zip_path(t, arm, map_name)
                require(zp.is_file(), f"missing CatBoost zip: {zp}")
                digest = sha(zp)
                require(cat_meta["archives"][key]["sha256"] == digest, f"CatBoost manifest mismatch: {key}")
                manifest["catboost"]["archives"][key] = {
                    "path": zp.as_posix(),
                    "sha256": digest,
                    "raw_dim": cat_meta["archives"][key]["raw_dim"],
                    "out_dim": cat_meta["archives"][key]["out_dim"],
                    "parity_2025_max_diff": cat_meta["archives"][key]["parity_2025_max_diff"],
                }

    for map_name in MAPS:
        p = DEV / "static" / f"{map_name}.json"
        require(p.is_file(), f"missing static asset: {p}")
        manifest["assets"][map_name] = {"path": p.as_posix(), "sha256": sha(p)}

    sel_path = Path("datasets/selections/ct_v2_stier.json")
    require(sel_path.is_file(), f"missing {sel_path}")
    sel = load(sel_path)
    manifest["exclusions"]["ct_v2_stier.json"] = {"path": sel_path.as_posix(), "sha256": sha(sel_path)}
    for src_file, digest in sel["excluded_series_sources"].items():
        sp = Path(src_file)
        require(sp.is_file() and sha(sp) == digest, f"excluded source mismatch: {src_file}")
        manifest["exclusions"][src_file] = {"path": sp.as_posix(), "sha256": digest}

    dev_idx = DEV / "ready" / "index.csv"
    require(dev_idx.is_file(), f"missing {dev_idx}")
    manifest["dev_index"] = {"path": dev_idx.as_posix(), "sha256": sha(dev_idx)}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(
        f"Manifest written: {out_path} | nets={sum(len(v) for v in manifest['nets'].values())} "
        f"| cat={len(manifest['catboost']['archives'])} | max_cat_parity={manifest['catboost']['max_parity_diff_overall']:.3e}",
        flush=True,
    )
    return manifest


def _git_status_for_gate(repo_root: Path = Path(".")) -> tuple[str, str]:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
    diff = subprocess.check_output(
        [
            "git",
            "diff",
            "HEAD",
            "--",
            "scripts/",
            "docs/exploration/CONFIRM_2026_PREREG.md",
            "docs/exploration/FROZEN_2026_MANIFEST.json",
        ],
        cwd=repo_root,
        text=True,
    ).strip()
    return head, diff


def verify_unseal_gate(
    state_path: Path = STATE_PATH,
    prereg_path: Path = PREREG_PATH,
    manifest_path: Path = MANIFEST_PATH,
    repo_root: Path = Path("."),
) -> dict:
    """Fail-closed 7-condition gate guarding all 2026 data reads."""
    if not state_path.is_file():
        raise PermissionError(f"Missing handoff state: {state_path}")
    state = json.loads(state_path.read_text(encoding="utf8"))

    if state.get("user_authorized_dual_review_unseal") is not True:
        raise PermissionError("Gate failed: user_authorized_dual_review_unseal != true")
    if state.get("agy_prereg_approved") is not True:
        raise PermissionError("Gate failed: agy_prereg_approved != true")
    if state.get("gpt_prereg_approved") is not True:
        raise PermissionError("Gate failed: gpt_prereg_approved != true")
    if state.get("allow_unseal_2026") is not True:
        raise PermissionError("Gate failed: allow_unseal_2026 != true")

    rev_str = state.get("review_path")
    if not rev_str or not Path(rev_str).is_file():
        raise PermissionError(f"Gate failed: review_path missing ({rev_str})")
    lines = [ln.strip() for ln in Path(rev_str).read_text(encoding="utf8").splitlines() if ln.strip()]
    if not lines or lines[0] != "VERDICT: APPROVE":
        raise PermissionError(f"Gate failed: review verdict is not VERDICT: APPROVE ({lines[:1]})")

    if not prereg_path.is_file() or not manifest_path.is_file():
        raise PermissionError("Gate failed: missing prereg or manifest file")
    prereg_sha = sha(prereg_path)
    if prereg_sha != state.get("prereg_sha256"):
        raise PermissionError("Gate failed: prereg_sha256 mismatch")

    head, dirty = _git_status_for_gate(repo_root)
    if head != state.get("frozen_git_sha"):
        raise PermissionError(f"Gate failed: HEAD {head} != frozen_git_sha {state.get('frozen_git_sha')}")
    if dirty:
        raise PermissionError("Gate failed: uncommitted changes in scripts/ or frozen prereg/manifest")

    return state


def _verify_frozen_assets(manifest: dict):
    for map_name, info in manifest["assets"].items():
        p = Path(info["path"])
        require(p.is_file() and sha(p) == info["sha256"], f"Asset checksum mismatch: {map_name}")
    for key, info in manifest["exclusions"].items():
        p = Path(info["path"])
        require(p.is_file() and sha(p) == info["sha256"], f"Exclusion checksum mismatch: {key}")
    dev_idx_info = manifest["dev_index"]
    require(sha(Path(dev_idx_info["path"])) == dev_idx_info["sha256"], "Dev index checksum mismatch")


def validate_horizon_support(t: int, meta: pd.DataFrame, risk: np.ndarray) -> dict:
    """Fail closed before inference if any horizon x part (all/quiet) x map lacks rows or binary risk support."""
    r_arr = np.asarray(risk, dtype=np.int64)
    if len(meta) == 0 or len(meta) != len(r_arr):
        raise ValueError(f"Preflight abort: t={t} invalid row/risk length ({len(meta)} vs {len(r_arr)})")
    if set(meta["year"].unique()) != {2026}:
        raise ValueError(f"Preflight abort: t={t} non-2026 years {sorted(map(int, meta['year'].unique()))}")
    if not set(np.unique(r_arr)).issubset({0, 1}):
        raise ValueError(f"Preflight abort: t={t} non-binary risk labels {np.unique(r_arr).tolist()}")

    map_col = meta["map_name"].to_numpy()
    quiet_col = meta["quiet"].to_numpy(dtype=bool)
    support = {}
    for part, mask in (("all", np.ones(len(meta), dtype=bool)), ("quiet", quiet_col)):
        part_stats = {}
        for name in MAPS:
            sel = mask & (map_col == name)
            n_map = int(sel.sum())
            if n_map == 0:
                raise ValueError(f"Preflight abort: t={t} part={part} missing map {name}")
            pos = int((r_arr[sel] == 1).sum())
            neg = int((r_arr[sel] == 0).sum())
            if pos == 0 or neg == 0:
                raise ValueError(
                    f"Preflight abort: t={t} part={part} map={name} lacks binary risk support (pos={pos}, neg={neg})"
                )
            part_stats[name] = {"n": n_map, "pos": pos, "neg": neg}
        support[part] = part_stats
    return support


def preflight_exported_2026(dest: Path = CONFIRM) -> dict:
    """Validate exported 40s and 55s cohorts on disk across all 6 maps and all/quiet subsets."""
    support = {}
    for t in (40, 55):
        t_dir = dest / str(t)
        meta_path = t_dir / "meta.parquet"
        priv_path = t_dir / "privileged.npz"
        if not meta_path.is_file() or not priv_path.is_file():
            raise ValueError(f"Preflight abort: missing exported files for t={t} under {t_dir}")
        meta = pd.read_parquet(meta_path)
        with np.load(priv_path) as y:
            risk = y["risk"]
        support[str(t)] = validate_horizon_support(t, meta, risk)
    return support


def export_2026(
    source: Path = Path("output/stier_v1"),
    dest: Path = CONFIRM,
    manifest_path: Path = MANIFEST_PATH,
    state_path: Path = STATE_PATH,
    prereg_path: Path = PREREG_PATH,
) -> dict:
    """Export year==2026 cohorts and unified 3D + baseline features (strictly gated)."""
    verify_unseal_gate(state_path=state_path, prereg_path=prereg_path, manifest_path=manifest_path)
    from scripts.topo_utility.cohort import XYZ, cohort
    from scripts.topo_utility.dynamic import plant_audit, spatial
    from scripts.topo_utility.geometry import SCALE, surface_ids, tables as nav_tables
    from scripts.topo_utility.utility import TYPES, origins, positions, timeseries
    from .stream import encode_map, topology, COLUMNS

    manifest = load(manifest_path)
    _verify_frozen_assets(manifest)
    dest.mkdir(parents=True, exist_ok=True)
    receipt_path = dest / "export_receipt.json"
    if receipt_path.exists():
        preflight_exported_2026(dest)
        return load(receipt_path)

    # Isolate year == 2026 strictly using parquet filters
    maps_cols = ["map_uid", "match_id", "map_name", "event_id", "year", "legal", "ambiguous", "team1_slug", "team2_slug"]
    maps_df = pd.read_parquet(source / "maps.parquet", columns=maps_cols, filters=[("year", "==", 2026)])
    require(len(maps_df) > 0 and set(maps_df.year.unique()) == {2026}, "expected non-empty 2026 maps")
    require(not maps_df.map_uid.duplicated().any(), "duplicate 2026 map_uid")
    require(maps_df.groupby("match_id").event_id.nunique().max() == 1, "event/series overlap in 2026")
    uids = sorted(maps_df.map_uid.unique().tolist())

    # Zero overlap with 2023-2025 development index
    dev_idx = pd.read_csv(manifest["dev_index"]["path"])
    for field in ("map_uid", "match_id", "event_id"):
        a = set(maps_df[field].astype(str))
        b = set(dev_idx[field].astype(str))
        require(a.isdisjoint(b), f"2026 vs 2023-2025 overlap on {field}")

    uid_filter = [("map_uid", "in", uids)]
    rounds_all = pd.read_parquet(
        source / "rounds.parquet",
        columns=["map_uid", "real_round", "freeze_end", "end", "ct_n", "t_n", "ct_eq", "bomb_plant", "bomb_site", "reason"],
        filters=uid_filter,
    )
    rounds_base = rounds_all[["map_uid", "real_round", "freeze_end", "end", "ct_n", "t_n", "ct_eq"]].copy()
    slots_df = pd.read_parquet(source / "round_slots.parquet", columns=["map_uid", "real_round", "slot", "steamid", "side"], filters=uid_filter)
    pos_all = pd.read_parquet(
        source / "positions.parquet",
        columns=["map_uid", "real_round", "steamid", "side", "X", "Y", "Z", "t", "alive", "year"],
        filters=[("map_uid", "in", uids), ("t", "in", [10, 15, 20, 30, 40, 55, 70])],
    )
    require(set(pos_all.year.unique()) == {2026}, "non-2026 year in filtered positions")
    pos_early = pos_all[pos_all.t.isin([10, 15, 20])].copy()
    pos_late_raw = pos_all[pos_all.t.isin([30, 40, 55, 70])].copy()

    events_all = pd.read_parquet(
        source / "events.parquet",
        columns=["map_uid", "real_round", "type", "seq", "time", "post_end", "a_slot", "v_slot", "ax", "ay", "vx", "vy", "site"],
        filters=uid_filter,
    )
    events_kill_end = events_all[events_all.type.isin(["kill", "end"])][
        ["map_uid", "real_round", "type", "seq", "time", "post_end", "a_slot", "v_slot", "ax", "ay", "vx", "vy"]
    ].copy()
    events_plant = events_all[events_all.type == "plant"][["map_uid", "real_round", "time", "post_end", "site"]].copy()
    round_bomb = pd.read_parquet(source / "round_bomb.parquet", columns=["map_uid", "real_round", "plant_tick", "site"], filters=uid_filter)

    util_all = pd.read_parquet(
        source / "utility.parquet",
        columns=["map_uid", "real_round", "type", "slot", "steamid", "t_throw", "t_start", "t_end", "x0", "y0", "x", "y", "z"],
        filters=uid_filter,
    )

    base_tables = {
        "maps": maps_df,
        "rounds": rounds_base,
        "round_slots": slots_df,
        "positions": pos_early,
        "events": events_kill_end,
    }
    rows, frames, slots, ledger = cohort(base_tables)
    ledger.to_csv(dest / "cohort_ledger.csv")
    require(set(rows.year.unique()) == {2026}, "eligible rows must be 2026")

    # Assign contiguous rid == row across rows, frames, slots (parity with audit_observability + ladder)
    rows["rid"] = np.arange(len(rows), dtype=np.int64)
    rows["row"] = rows["rid"]
    row_map = rows[KEY + ["rid"]]
    frames = frames.drop(columns=["row"]).merge(row_map, on=KEY, validate="m:1").rename(columns={"rid": "row"})
    slots = slots.drop(columns=["row"]).merge(row_map, on=KEY, validate="m:1").rename(columns={"rid": "row"})

    # Plant audit & clocks
    dyn_tables = {
        "rounds": rounds_all[["map_uid", "real_round", "bomb_plant", "bomb_site", "reason"]].merge(rows[KEY], on=KEY, validate="1:1"),
        "round_bomb": round_bomb.merge(rows[KEY], on=KEY, how="inner", validate="1:1"),
        "events": events_plant.merge(rows[KEY], on=KEY, how="inner", validate="m:1"),
    }
    plant, exact_plant, p_audit = plant_audit(rows, dyn_tables)

    # Own throws & world blooms
    world_u = util_all[util_all.type.isin(["smoke", "molotov"])][KEY + ["type", "t_start", "x", "y", "z"]].copy()
    own_u = util_all.loc[util_all.t_throw >= 0, KEY + ["type", "slot", "steamid", "t_throw", "x0", "y0"]].merge(
        slots[slots.side == "ct"][KEY + ["steamid", "slot"]], on=KEY + ["steamid", "slot"], validate="m:1"
    )
    own_u = own_u.sort_values(["x0", "y0"]).drop_duplicates(KEY + ["slot", "type", "t_throw"])

    early = frames.assign(rid=frames["row"])
    late = pos_late_raw.merge(slots[KEY + ["steamid", "side", "row", "slot"]], on=KEY + ["steamid", "side"], how="inner", validate="m:1")
    late = late.assign(rid=late["row"])

    kills = events_kill_end[(events_kill_end.type == "kill") & (events_kill_end.time >= 0) & (~events_kill_end.post_end)].merge(
        rows[KEY + ["rid", "freeze_end", "end"]], on=KEY, validate="m:1"
    )
    require(((kills.time * 64 % 1 == 0) & (kills.freeze_end + kills.time * 64 <= kills.end)).all(), "kills alignment")
    for role in ("a", "v"):
        cols_role = slots[["row", "slot", "side"]].rename(columns={"row": "rid", "slot": f"{role}_slot", "side": role})
        kills = kills.merge(cols_role, on=["rid", f"{role}_slot"], how="left", validate="m:1")

    r_idx = rows.set_index("rid").copy()
    r_idx["plant"] = plant.to_numpy()
    p_all = late.copy()
    p_all["bad"] = p_all.alive & ~np.isfinite(p_all[XYZ]).all(axis=1)
    deaths = kills[kills.v.notna()].set_index(["rid", "v_slot"]).time
    require(deaths.index.is_unique, "duplicate deaths")
    p_all["mismatch"] = p_all.alive.eq(deaths.reindex(pd.MultiIndex.from_frame(p_all[["rid", "slot"]])).to_numpy() <= p_all.t.to_numpy())

    anchors = {m: load(Path(manifest["assets"][m]["path"]))["anchors"] for m in MAPS}
    static_assets = {m: load(Path(manifest["assets"][m]["path"])) for m in MAPS}

    def _public_kills(prior_df, valid_df, t):
        k = prior_df.merge(valid_df[["rid"]].assign(i=np.arange(len(valid_df))), on="rid")
        mat = np.zeros((len(valid_df), 2, 5))
        for j, side in enumerate(("ct", "t")):
            f = k[k.v == side].sort_values(["i", "time"])
            mat[f.i, j, f.groupby("i").cumcount()] = t - f.time + 1
        count = (mat > 0).sum(2)
        last = np.where(mat > 0, mat, np.inf).min((1, 2))
        trajectory = [(mat >= t - s + 1).sum(2) for s in (10, 20, 30, 40) if s < t]
        return np.column_stack([count, np.where(np.isfinite(last), last - 1, 0), mat.reshape(len(valid_df), -1), *trajectory])

    def _nav(valid_df, ct_pos, live_mask):
        nav = np.full((*live_mask.shape, 2), np.nan)
        for name, ids in valid_df.groupby("map_name").indices.items():
            costs = nav_tables(static_assets[name], name)[4][:, 2:]
            idx, _ = surface_ids(static_assets[name], ct_pos[ids][live_mask[ids]])
            temp = nav[ids]
            temp[live_mask[ids]] = np.where(idx[:, None] >= 0, costs[idx], np.nan)
            nav[ids] = temp
        ok = np.isfinite(nav)
        nav = np.where(ok, nav, 0.0)
        return np.column_stack([ok.sum(1), nav.sum(1) / ok.sum(1).clip(1), np.where(ok, nav, 100.0).min(1)])

    export_summary = {"cohort_eligible_rows": int(len(rows)), "plant_audit": p_audit, "horizons": {}}

    for t in (40, 55):
        current = p_all[p_all.t == t]
        group = current.groupby(["rid", "side"]).alive.agg(["sum", "size"])
        complete = (group["size"].eq(5) & group["sum"].gt(0)).groupby(level=0).sum().eq(2)
        risk_rids = r_idx[
            (r_idx.end > r_idx.freeze_end + 64 * t)
            & ~r_idx.plant.le(t)
            & r_idx.index.isin(complete[complete].index)
            & ~r_idx.index.isin(current.rid[current.bad])
        ]
        q = current[current.rid.isin(risk_rids.index)]
        f_fut = kills[kills.rid.isin(risk_rids.index) & kills.time.gt(t) & kills.time.le(t + 15)]
        unknown = set(f_fut.rid[f_fut.v.isna() | (f_fut.v.eq("ct") & f_fut.a.isna())])
        yes = set(f_fut.loc[f_fut.v.eq("ct") & f_fut.a.eq("t"), "rid"])
        bad = set(q.rid[q.mismatch])
        prior = kills[kills.time.le(t) & kills.rid.isin(risk_rids.index)]
        bad.update(prior.rid[prior.v.isna()])
        good = set(risk_rids.index) - unknown - bad
        future = p_all[(p_all.t == t + 15) & p_all.rid.isin(good) & (p_all.side == "ct")]
        verify = future.groupby("rid").size().eq(5)
        checked = set(verify[verify].index) & set(r_idx.index[r_idx.end >= r_idx.freeze_end + 64 * (t + 15)])
        conflicts = set(future.rid[future.mismatch]) & checked
        good -= conflicts

        good_sorted = sorted(good)
        valid = rows[rows.rid.isin(good_sorted)].sort_values("rid").reset_index(drop=True).copy()
        valid["row"] = valid.rid
        valid["risk"] = valid.rid.isin(yes).astype(int)
        valid["quiet"] = ~valid.rid.isin(prior.rid)
        n = len(valid)
        support_t = validate_horizon_support(t, valid, valid["risk"].to_numpy())

        cur_t = p_all[(p_all.t == t) & p_all.rid.isin(valid.rid)].sort_values(["rid", "slot"])
        def _side(k):
            h = cur_t[cur_t.side == k]
            np.testing.assert_array_equal(h.rid.to_numpy(), np.repeat(valid.rid.to_numpy(), 5))
            return h[XYZ].to_numpy().reshape(n, 5, 3), h.alive.to_numpy().reshape(n, 5)
        ct, live = _side("ct")
        enemy, mask = _side("t")

        # Baseline tables
        history = [positions(h[h.t == s], valid, anchors) for h in (early, late) for s in sorted(h.t.unique()) if s <= t]
        a_own = own_u[own_u.t_throw <= t].merge(valid[KEY + ["map_name"]].assign(i=np.arange(n)), on=KEY)
        a_own["kind"] = pd.Categorical(a_own.type, categories=TYPES).codes.astype(int)
        base = np.column_stack([*history, _nav(valid, ct, live), timeseries(a_own, n, t, 0), origins(a_own, n, t, anchors)])
        pub = _public_kills(prior, valid, t)
        require(not pub[valid.quiet].any(), f"silent history leaked at t={t}")

        # Async stream & privileged ground truth
        state_ct = pd.concat(
            [p.loc[p.side.eq("ct") & p.t.le(t) & p.rid.isin(valid.rid), ["rid", "slot", "t", "alive", "X", "Y", "Z"]] for p in (early, late)],
            ignore_index=True,
        )
        roster = state_ct[state_ct.t.eq(10)][["rid", "slot"]].sort_values(["rid", "slot"])
        require(len(roster) == n * 5, f"CT slots mismatch t={t}")
        roster["anon"] = roster.groupby("rid").cumcount()
        def _renum(df, col):
            tmp = df.merge(roster.rename(columns={"slot": col}), on=["rid", col], how="left", validate="m:1")
            tmp[col] = tmp.pop("anon").fillna(-1).astype(int)
            return tmp
        state_ct = _renum(state_ct, "slot")
        a_own_s = a_own.copy()
        a_own_s["rid"] = valid.rid.to_numpy()[a_own_s.i]
        a_own_s = _renum(a_own_s, "slot")
        k_s = _renum(prior.loc[prior.rid.isin(valid.rid), ["rid", "time", "v", "v_slot", "vx", "vy"]], "v_slot")
        require((a_own_s.slot >= 0).all() and (k_s.loc[k_s.v == "ct", "v_slot"] >= 0).all(), "anon CT")
        w_s = world_u.merge(valid[KEY + ["rid"]], on=KEY)

        bins = np.zeros((n, 3), int)
        summaries = np.zeros((3, n, 18))
        ids_list, blocks = [], []
        for name, idx in valid.groupby("map_name").indices.items():
            a = anchors[name]
            lut = pd.Series(np.arange(len(idx)), index=valid.rid.to_numpy()[idx])
            def _restrict(f):
                sub = f[f.rid.isin(lut.index)].copy()
                sub["i"] = sub.rid.map(lut)
                return sub
            idx_local, x_blk, summary_blk = encode_map(len(idx), t, name, a, *map(_restrict, (state_ct, a_own_s, w_s, k_s)))
            ids_list.append(idx[idx_local])
            blocks.append(x_blk)
            summaries[:, idx] = summary_blk
            z = topology(enemy[idx].reshape(-1, 3), a, name == "de_nuke")[:, :2]
            reg = np.where(z.min(1) <= 0.38, z.argmin(1), 2).reshape(-1, 5)
            bins[idx] = (np.eye(3)[reg] * mask[idx, :, None]).sum(1)

        d_pair = np.linalg.norm(ct[:, :, None] - enemy[:, None], axis=-1)
        nearest = np.where(mask[:, None], d_pair, np.inf).min(2)
        nearest[~live] = np.nan
        ids_cat = np.concatenate(ids_list)
        tokens_raw = np.concatenate(blocks)[ids_cat.argsort(kind="stable")]
        lengths = np.bincount(ids_cat, minlength=n)
        offsets = np.r_[0, lengths.cumsum()]
        require(np.isfinite(tokens_raw).all() and tokens_raw.shape[1] == len(COLUMNS) and lengths.min() > 0, "tokens")

        # Save raw causal_v1/t equivalent AND unified 3D t_u3d
        t_dir = dest / str(t)
        u_dir = dest / f"{t}_u3d"
        t_dir.mkdir(parents=True, exist_ok=True)
        u_dir.mkdir(parents=True, exist_ok=True)
        meta = valid[["rid", "map_name", "match_id", "event_id", "year", "quiet"]].copy()
        local_sum = summaries[0]
        meta["local"] = local_sum.any(1)
        meta["full"] = summaries[1].any(1)
        meta.to_parquet(t_dir / "meta.parquet", index=False)
        np.save(t_dir / "tokens.npy", tokens_raw)
        np.save(t_dir / "offsets.npy", offsets)
        np.save(t_dir / "rid.npy", valid.rid.to_numpy())
        np.savez(t_dir / "baseline.npz", base=base, pub=pub, local=local_sum)
        np.savez(
            t_dir / "privileged.npz",
            counts=bins,
            belief=bins / bins.sum(1, keepdims=True),
            cluster=bins[:, :2] >= 2,
            enemy_distance=nearest,
            risk=valid.risk.to_numpy(),
        )

        # Build unified 3D tokens (removing Nuke-only |dz|>110 -> -1 clipping)
        row_ids = np.repeat(np.arange(n, dtype=np.int64), lengths)
        map_names = meta["map_name"].to_numpy()[row_ids]
        u3d_tok = tokens_raw.copy()
        max_diff_non_nuke = 0.0
        for name in MAPS:
            sel = np.flatnonzero(map_names == name)
            sub = tokens_raw[sel]
            xyz = np.where(sub[:, 11:12] > 0.5, sub[:, 8:11].astype(np.float64), np.nan)
            xyz[sub[:, 12] <= 0.5, 2] = np.nan
            d = topology(xyz, anchors[name], nuke=False)
            d_f = np.where(np.isfinite(d), d, -1.0).astype(np.float32)
            if name != "de_nuke":
                max_diff_non_nuke = max(max_diff_non_nuke, float(np.abs(d_f[:, :2] - sub[:, 13:15]).max()))
            else:
                u3d_tok[sel, 13:15] = d_f[:, :2]
                xy_ok = u3d_tok[sel, 11] > 0.5
                require(int((xy_ok & ((u3d_tok[sel, 13] >= 0) ^ (u3d_tok[sel, 14] >= 0))).sum()) == 0, "Nuke A/B")
        require(max_diff_non_nuke < 1e-6 and np.isfinite(u3d_tok).all(), "u3d integrity")
        np.save(u_dir / "tokens.npy", u3d_tok)

        exp_extra = {40: 146, 55: 163}[t]
        actual_extra = int(base.shape[1] + pub.shape[1] + local_sum.shape[1])
        require(actual_extra == exp_extra, f"extra dim mismatch t={t}: {actual_extra} != {exp_extra}")
        export_summary["horizons"][str(t)] = {
            "windows": int(n),
            "quiet_windows": int(valid.quiet.sum()),
            "risk_positives": int(valid.risk.sum()),
            "events": int(valid.event_id.nunique()),
            "extra_dim": actual_extra,
            "per_map_windows": valid.map_name.value_counts().to_dict(),
            "support": support_t,
            "u3d_sha256": sha(u_dir / "tokens.npy"),
            "baseline_sha256": sha(t_dir / "baseline.npz"),
            "privileged_sha256": sha(t_dir / "privileged.npz"),
        }

    preflight_exported_2026(dest)
    receipt_path.write_text(json.dumps(export_summary, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return export_summary


def summarize_paired_scores(rows: pd.DataFrame, models, pairs, out_csv: Path, *, min_valid: int = 9500) -> pd.DataFrame:
    """Compute exact 6-map, 5-map, and per-map event-cluster bootstrap metrics (seed=61473, 10k draws)."""
    from .fair40 import diagnostics, interval
    from .ladder_stats import evaluate

    events = np.unique(rows.event_id)
    n = len(events)
    require(n >= 2, f"insufficient events: {n}")
    draws = np.vstack([np.ones(n), np.random.default_rng(BOOTSTRAP_SEED).multinomial(n, np.full(n, 1 / n), BOOTSTRAP_DRAWS)])
    stats = []
    groups = {"all": rows, "quiet": rows[rows.quiet]}
    for part, g in groups.items():
        seeds = (*SEEDS, "ens")
        arms = [f"{a}_{s}" for a in models for s in seeds]
        bymap, sizes, rates = [], [], []
        for name in MAPS:
            h = g[g.map_name == name]
            sizes.append(len(h))
            e = np.searchsorted(events, h.event_id)
            w = 1 / h.groupby("match_id").match_id.transform("size").to_numpy()
            mass = draws @ np.bincount(e, weights=w, minlength=n)
            rates.append((draws @ np.bincount(e, weights=w * h.risk, minlength=n)) / mass)
            bymap.append(evaluate(h, events, draws, arms))
            diagnostics(h, e, w, draws, mass, bymap[-1])
        scopes = [("6", slice(None)), ("5", slice(5)), *((m, [i]) for i, m in enumerate(MAPS))]

        def record(arm, seed, metric, values):
            for scope, idx in scopes:
                stats.append([part, scope, int(np.sum(np.array(sizes)[idx])), arm, seed, metric, *interval(values[idx].mean(0))])

        record("observed", "data", "rate", np.stack(rates))
        for metric in bymap[0][arms[0]]:
            scores = {(a, s): np.stack([d[f"{a}_{s}"][metric] for d in bymap]) for a in models for s in seeds}
            for a in models:
                scores[a, "mean"] = np.mean([scores[a, s] for s in SEEDS], axis=0)
            for (a, s), values in scores.items():
                record(a, s, metric, values)
                for left, right in pairs:
                    if a == left and right in models:
                        record(f"{left}-{right}", s, metric, values - scores[right, s])
    result = pd.DataFrame(stats, columns="part scope n arm seed metric estimate lo hi valid".split())
    sparse = result.valid < min_valid
    result.loc[sparse, ["lo", "hi"]] = np.nan
    result.to_csv(out_csv, index=False)
    return result


def evaluate_2026(
    dest: Path = CONFIRM,
    manifest_path: Path = MANIFEST_PATH,
    state_path: Path = STATE_PATH,
    prereg_path: Path = PREREG_PATH,
) -> dict:
    """Protocol A zero-retrain CPU inference + 10,000-cluster bootstrap on frozen 2026 cohort."""
    verify_unseal_gate(state_path=state_path, prereg_path=prereg_path, manifest_path=manifest_path)
    manifest = load(manifest_path)
    _verify_frozen_assets(manifest)
    export_receipt = load(dest / "export_receipt.json")
    support_all = preflight_exported_2026(dest)

    import torch
    from . import train_belief as train
    from .freeze_catboost import predict_cat_fold
    from .token_summary import extract_token_summary

    confirm_receipt = {
        "protocol": "Protocol A (zero-retrain CPU)",
        "preflight_support": support_all,
        "horizons": {},
    }
    cpu = torch.device("cpu")

    for t in (40, 55):
        t_dir = dest / str(t)
        u_dir = dest / f"{t}_u3d"
        meta = pd.read_parquet(t_dir / "meta.parquet")
        require(set(meta.year.unique()) == {2026}, f"non-2026 in meta t={t}")
        tokens = np.load(u_dir / "tokens.npy").copy()
        tokens[:, 8:11] = 0.0  # Explicitly zero raw XYZ columns before any inference
        off = np.load(t_dir / "offsets.npy")
        with np.load(t_dir / "baseline.npz") as b:
            base_mat = np.c_[b["base"], b["pub"], b["local"]]
        with np.load(t_dir / "privileged.npz") as y:
            counts, risk = y["counts"], y["risk"]

        # Map each 2026 window cleanly to its target map's leave-map-out 2023-2024 fold
        rows = meta.copy()
        rows[["A", "B", "other"]] = counts
        rows["risk"] = risk
        rows["id"] = np.arange(len(rows), dtype=np.int64)
        rows = rows.set_index("rid")

        predictions = {}
        net_models = NET_MODELS[t]
        for m in net_models:
            ensemble = []
            for s in SEEDS:
                vals = np.full((len(meta), 6), np.nan, dtype=np.float64)
                for i, map_name in enumerate(MAPS):
                    idx = np.flatnonzero(meta.map_name.to_numpy() == map_name)
                    key = f"f{i}_{m}_{s}"
                    info = manifest["nets"][str(t)][key]
                    zp = Path(info["path"])
                    require(sha(zp) == info["sha256"], f"Neural zip checksum mismatch: {key}")
                    with zipfile.ZipFile(zp) as z:
                        heads = torch.load(io.BytesIO(z.read("heads.pt")), map_location="cpu", weights_only=True)
                    if m in ("m1", "m2"):
                        bm = train.build_model(m, 96, 3, 4, 0.1, encoding="prox_v2")
                        bm.load_state_dict(heads["belief"])
                        b, c, _ = train.predict_indices(bm, tokens, off, idx, 256, cpu)
                        rm = train.build_model(m, 96, 3, 4, 0.1, encoding="prox_v2")
                        rm.load_state_dict(heads["risk"])
                        _, _, r = train.predict_indices(rm, tokens, off, idx, 256, cpu)
                    else:
                        jm = train.build_model(m, 96, 3, 4, 0.1, encoding="prox_v2")
                        jm.load_state_dict(heads["joint"])
                        b, c, r = train.predict_indices(jm, tokens, off, idx, 256, cpu)
                    vals[idx] = np.c_[b, c, r]
                require(np.isfinite(vals).all() and ((vals >= 0.0) & (vals <= 1.0)).all(), f"invalid net pred {t} {m} {s}")
                ensemble.append(vals)
                for j, k in enumerate(SUFFIX):
                    predictions[f"{m}_{s}_{k}"] = vals[:, j]
            ens_vals = np.mean(ensemble, axis=0)
            for j, k in enumerate(SUFFIX):
                predictions[f"{m}_ens_{k}"] = ens_vals[:, j]
            print(f"[2026 t={t}] neural {m} done ({len(meta)} rows)", flush=True)

        # CatBoost frozen 2023-2024 inference using persisted preprocessors + .cbm trees
        tok = extract_token_summary(tokens, off)
        mats = {"tok_u3d": tok, "tok_u3d_plus": np.c_[base_mat, tok]}
        for arm in TREE_MODELS:
            mat = mats[arm]
            per_seed = {s: np.full((len(meta), 6), np.nan, dtype=np.float64) for s in SEEDS}
            for map_name in MAPS:
                idx = np.flatnonzero(meta.map_name.to_numpy() == map_name)
                key = f"t{t}_{arm}_{map_name}"
                info = manifest["catboost"]["archives"][key]
                zp = Path(info["path"])
                require(sha(zp) == info["sha256"], f"CatBoost zip checksum mismatch: {key}")
                out_map = predict_cat_fold(zp, mat[idx], seeds=SEEDS)
                for s in SEEDS:
                    per_seed[s][idx] = out_map[s]
            ens_list = []
            for s in SEEDS:
                v = per_seed[s]
                require(np.isfinite(v).all() and ((v >= 0.0) & (v <= 1.0)).all(), f"invalid cat pred {t} {arm} {s}")
                ens_list.append(v)
                for j, k in enumerate(SUFFIX):
                    predictions[f"{arm}_{s}_{k}"] = v[:, j]
            ens_arr = np.mean(ens_list, axis=0)
            for j, k in enumerate(SUFFIX):
                predictions[f"{arm}_ens_{k}"] = ens_arr[:, j]
            print(f"[2026 t={t}] tree {arm} done ({len(meta)} rows)", flush=True)

        for col, arr in predictions.items():
            rows[col] = arr
        rows = rows.sort_index()
        rows.to_parquet(dest / f"pred_{t}.parquet")

        all_models = (*net_models, *TREE_MODELS)
        scores_df = summarize_paired_scores(rows, all_models, PAIRS[t], dest / f"scores_{t}.csv")
        prim = scores_df[scores_df.part.isin(["all", "quiet"]) & scores_df.scope.isin(["5", "6"])]
        confirm_receipt["horizons"][str(t)] = {
            "n_all": int(len(rows)),
            "n_quiet": int(rows.quiet.sum()),
            "n_events": int(rows.event_id.nunique()),
            "primary_min_valid_draws": int(prim.valid.min()),
            "export": export_receipt["horizons"][str(t)],
        }

    (dest / "confirm_receipt.json").write_text(json.dumps(confirm_receipt, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return confirm_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("manifest", "run"))
    args = parser.parse_args()
    if args.action == "manifest":
        build_frozen_manifest()
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            export_2026()
            evaluate_2026()


if __name__ == "__main__":
    main()
