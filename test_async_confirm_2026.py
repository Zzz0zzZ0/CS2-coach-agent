"""Tests for CatPrep exact sklearn parity, fail-closed 7-condition 2026 gate, and synthetic confirm stats."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from scripts.topo_utility.common import MAPS, sha
from scripts.async_ct import confirm_2026 as cfg


def test_cat_prep_exact_sklearn_parity():
    pytest.importorskip("sklearn")
    pytest.importorskip("catboost")
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from scripts.async_ct.freeze_catboost import CatPrep

    rng = np.random.default_rng(123)
    raw = rng.normal(5.0, 10.0, size=(60, 40)).astype(np.float64)
    # Column 3 all-NaN in train, cols 7, 15, 29 partially NaN, col 11 constant zero-variance
    raw[:35, 3] = np.nan
    raw[:12, 7] = np.nan
    raw[15:25, 15] = np.nan
    raw[2:9, 29] = np.nan
    raw[:, 11] = 4.2

    tr = np.arange(0, 35)
    te = np.arange(35, 60)

    # Exact reference sklearn transform from fair40.py
    sub = raw[:, np.isfinite(raw[tr]).any(0)]
    imp = SimpleImputer(strategy="median", add_indicator=True)
    scale = StandardScaler()
    x_tr_ref = scale.fit_transform(imp.fit_transform(sub[tr]))
    x_te_ref = scale.transform(imp.transform(sub[te]))

    prep = CatPrep.fit(raw[tr])
    np.testing.assert_allclose(prep.transform(raw[tr]), x_tr_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prep.transform(raw[te]), x_te_ref, rtol=1e-12, atol=1e-12)

    # Unseen NaN in test col without train missingness + roundtrip serialization
    unseen = raw[te].copy()
    unseen[0, 0] = np.nan
    reloaded = CatPrep.from_dict(prep.to_dict())
    out_unseen = reloaded.transform(unseen)
    assert np.isfinite(out_unseen).all()
    np.testing.assert_allclose(out_unseen[1:], x_te_ref[1:], rtol=1e-12, atol=1e-12)


def test_unseal_gate_fail_closed(monkeypatch, tmp_path):
    prereg = tmp_path / "PREREG.md"
    prereg.write_text("# Frozen 2026 Preregistration\n", encoding="utf8")
    manifest = tmp_path / "MANIFEST.json"
    manifest.write_text("{}\n", encoding="utf8")
    review = tmp_path / "stage_2_review.md"
    review.write_text("VERDICT: APPROVE\nProceed cleanly.\n", encoding="utf8")

    frozen_sha = "abc123frozen"
    base_state = {
        "user_authorized_dual_review_unseal": True,
        "agy_prereg_approved": True,
        "gpt_prereg_approved": True,
        "allow_unseal_2026": True,
        "review_path": str(review),
        "frozen_git_sha": frozen_sha,
        "prereg_sha256": sha(prereg),
    }

    git_state = {"head": frozen_sha, "dirty": ""}
    monkeypatch.setattr(cfg, "_git_status_for_gate", lambda repo_root=Path("."): (git_state["head"], git_state["dirty"]))

    state_file = tmp_path / "STATE.json"
    state_file.write_text(json.dumps(base_state), encoding="utf8")
    # All 7 pass
    loaded = cfg.verify_unseal_gate(state_path=state_file, prereg_path=prereg, manifest_path=manifest, repo_root=tmp_path)
    assert loaded["allow_unseal_2026"] is True

    # Each individual bool flipped to False must fail closed
    for key in ("user_authorized_dual_review_unseal", "agy_prereg_approved", "gpt_prereg_approved", "allow_unseal_2026"):
        bad = dict(base_state, **{key: False})
        state_file.write_text(json.dumps(bad), encoding="utf8")
        with pytest.raises(PermissionError, match=key):
            cfg.verify_unseal_gate(state_path=state_file, prereg_path=prereg, manifest_path=manifest, repo_root=tmp_path)

    # REVISE / STOP_FOR_USER verdict must fail closed
    state_file.write_text(json.dumps(base_state), encoding="utf8")
    review.write_text("VERDICT: REVISE\nNeeds work.\n", encoding="utf8")
    with pytest.raises(PermissionError, match="VERDICT: APPROVE"):
        cfg.verify_unseal_gate(state_path=state_file, prereg_path=prereg, manifest_path=manifest, repo_root=tmp_path)
    review.write_text("VERDICT: APPROVE\n", encoding="utf8")

    # Prereg edited after approval must fail closed
    prereg.write_text("# Tampered Preregistration\n", encoding="utf8")
    with pytest.raises(PermissionError, match="prereg_sha256"):
        cfg.verify_unseal_gate(state_path=state_file, prereg_path=prereg, manifest_path=manifest, repo_root=tmp_path)
    prereg.write_text("# Frozen 2026 Preregistration\n", encoding="utf8")

    # Git HEAD mismatch or dirty script must fail closed
    git_state["head"] = "other_sha"
    with pytest.raises(PermissionError, match="HEAD"):
        cfg.verify_unseal_gate(state_path=state_file, prereg_path=prereg, manifest_path=manifest, repo_root=tmp_path)
    git_state["head"] = frozen_sha
    git_state["dirty"] = "scripts/async_ct/confirm_2026.py"
    with pytest.raises(PermissionError, match="uncommitted"):
        cfg.verify_unseal_gate(state_path=state_file, prereg_path=prereg, manifest_path=manifest, repo_root=tmp_path)


def test_confirm_bootstrap_synthetic(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("catboost")
    monkeypatch.setattr(cfg, "BOOTSTRAP_DRAWS", 50)
    rng = np.random.default_rng(2026)
    records = []
    rid = 0
    for ev_i in range(6):
        ev = f"E{900 + ev_i}"
        for m_idx, map_name in enumerate(MAPS):
            for k in range(8):
                rid += 1
                a = int(rng.integers(0, 4))
                b = int(rng.integers(0, 5 - a))
                o = max(1, 5 - a - b)
                risk = int(rng.random() < 0.35)
                row = {
                    "rid": rid,
                    "map_name": map_name,
                    "match_id": str(ev_i * 10 + m_idx),
                    "event_id": ev,
                    "year": 2026,
                    "quiet": bool(k % 2 == 0),
                    "A": a,
                    "B": b,
                    "other": o,
                    "risk": risk,
                }
                for mod in ("m3_aux_only", "tok_u3d"):
                    ens_p, ens_r, ens_c = [], [], []
                    for s in cfg.SEEDS:
                        p = rng.dirichlet([2.0, 2.0, 2.0])
                        row[f"{mod}_{s}_p0"], row[f"{mod}_{s}_p1"], row[f"{mod}_{s}_p2"] = p
                        c0, c1, rk = rng.uniform(0.1, 0.9, size=3)
                        row[f"{mod}_{s}_two0"], row[f"{mod}_{s}_two1"], row[f"{mod}_{s}_risk"] = c0, c1, rk
                        ens_p.append(p)
                        ens_c.append((c0, c1))
                        ens_r.append(rk)
                    mp = np.mean(ens_p, axis=0)
                    mc = np.mean(ens_c, axis=0)
                    row[f"{mod}_ens_p0"], row[f"{mod}_ens_p1"], row[f"{mod}_ens_p2"] = mp
                    row[f"{mod}_ens_two0"], row[f"{mod}_ens_two1"] = mc
                    row[f"{mod}_ens_risk"] = float(np.mean(ens_r))
                records.append(row)
    df = pd.DataFrame(records).set_index("rid")
    out_csv = tmp_path / "scores.csv"
    res = cfg.summarize_paired_scores(df, ("m3_aux_only", "tok_u3d"), (("m3_aux_only", "tok_u3d"),), out_csv, min_valid=10)
    assert out_csv.is_file()
    assert {"all", "quiet"} <= set(res.part)
    assert {"6", "5", *MAPS} <= set(res.scope.astype(str))
    assert "m3_aux_only-tok_u3d" in set(res.arm)


def _write_synthetic_export(root: Path, bad_fn=None):
    rows = []
    rid = 0
    for map_name in MAPS:
        for quiet in (False, True):
            for risk_val in (0, 1):
                rid += 1
                rows.append({"rid": rid, "map_name": map_name, "match_id": str(rid), "event_id": "E999", "year": 2026, "quiet": quiet, "risk": risk_val})
    base_df = pd.DataFrame(rows)
    for t in (40, 55):
        t_dir = root / str(t)
        t_dir.mkdir(parents=True, exist_ok=True)
        df = base_df.copy()
        if bad_fn is not None:
            df = bad_fn(t, df)
        df.drop(columns=["risk"]).to_parquet(t_dir / "meta.parquet", index=False)
        np.savez(t_dir / "privileged.npz", risk=df["risk"].to_numpy(dtype=np.int64))
    (root / "export_receipt.json").write_text(json.dumps({"horizons": {"40": {}, "55": {}}}), encoding="utf8")


def test_preflight_support_aborts_before_inference(tmp_path, monkeypatch):
    # 1. Valid synthetic export passes both 40s and 55s across all + quiet
    valid_dir = tmp_path / "valid"
    _write_synthetic_export(valid_dir)
    sup = cfg.preflight_exported_2026(valid_dir)
    assert set(sup) == {"40", "55"}
    for t_str in ("40", "55"):
        for part in ("all", "quiet"):
            assert set(sup[t_str][part]) == set(MAPS)

    # 2. Missing map in t=55 all -> abort
    miss_all = tmp_path / "miss_all"
    _write_synthetic_export(miss_all, lambda t, d: d[d.map_name != "de_nuke"] if t == 55 else d)
    with pytest.raises(ValueError, match="Preflight abort: t=55 part=all missing map de_nuke"):
        cfg.preflight_exported_2026(miss_all)

    # 3. Missing map in t=40 quiet -> abort
    miss_quiet = tmp_path / "miss_quiet"
    _write_synthetic_export(miss_quiet, lambda t, d: d.assign(quiet=np.where((t == 40) & (d.map_name == "de_anubis"), False, d.quiet)))
    with pytest.raises(ValueError, match="Preflight abort: t=40 part=quiet missing map de_anubis"):
        cfg.preflight_exported_2026(miss_quiet)

    # 4. Single-class risk in t=55 quiet (all 0 on de_dust2 while all still has pos & neg) -> abort
    one_quiet = tmp_path / "one_quiet"
    _write_synthetic_export(one_quiet, lambda t, d: d.assign(risk=np.where((t == 55) & (d.map_name == "de_dust2") & d.quiet, 0, d.risk)))
    with pytest.raises(ValueError, match="Preflight abort: t=55 part=quiet map=de_dust2 lacks binary risk support"):
        cfg.preflight_exported_2026(one_quiet)

    # 5. Single-class risk in t=40 all -> abort
    one_all = tmp_path / "one_all"
    _write_synthetic_export(one_all, lambda t, d: d.assign(risk=np.where((t == 40) & (d.map_name == "de_mirage"), 1, d.risk)))
    with pytest.raises(ValueError, match="Preflight abort: t=40 part=all map=de_mirage lacks binary risk support"):
        cfg.preflight_exported_2026(one_all)

    # 6. Both reused export_2026 receipt path AND evaluate_2026 abort BEFORE any inference or pred_40 output
    monkeypatch.setattr(cfg, "verify_unseal_gate", lambda **kwargs: {"allow_unseal_2026": True})
    monkeypatch.setattr(cfg, "_verify_frozen_assets", lambda manifest: None)
    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps({"assets": {}, "exclusions": {}, "dev_index": {"path": "x", "sha256": "y"}}), encoding="utf8")

    with pytest.raises(ValueError, match="Preflight abort: t=55 part=quiet map=de_dust2"):
        cfg.export_2026(dest=one_quiet, manifest_path=manifest_p)
    with pytest.raises(ValueError, match="Preflight abort: t=55 part=quiet map=de_dust2"):
        cfg.evaluate_2026(dest=one_quiet, manifest_path=manifest_p)
    assert not (one_quiet / "pred_40.parquet").exists()
