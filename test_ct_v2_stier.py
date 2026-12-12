"""Regression checks for S-Tier research intake, no local matches required."""
import numpy as np
import pandas as pd
import pytest

from scripts.prepare_ct_v2_stier import (
    CFG, PLAN, KEY, align, cohort, digest, features, folds, read,
)
from scripts.audit_ct_v2_stier_ticks import extract


def fixture():
    maps, rounds, slots, rows = [], [], [], []
    for i in range(3):
        uid = f"{100 + i}_de_mirage"
        maps.append(dict(map_uid=uid, match_id=str(100 + i), map_name="de_mirage", event_id="E1",
                         year=2024, legal=True, ambiguous=False, team1_slug="a", team2_slug="b"))
        key = dict(map_uid=uid, real_round=1)
        rounds.append(dict(**key, part_path="sample", part_round_num=1, freeze_end=64,
                           end=2200, ct_n=5))
        for j in range(5):
            player = dict(**key, steamid=str(j + 1))
            slots.append(dict(**player, slot=j))
            for t in CFG["seconds"]:
                rows.append(dict(**player, X=float(j), Y=0., Z=0., t=t,
                                 alive=not (j == 4 and t == 20), place="Mid"))
    return tuple(map(pd.DataFrame, (maps, rounds, slots, rows)))


def test_blocked_series_and_plant_fields():
    maps, rounds, slots, rows = fixture()
    maps.loc[1, ["team1_slug", "team2_slug"]] = ["falcons", "furia"]
    old = {"100", "furia_falcons_existing_local"}
    pool, _ = cohort(maps, rounds, old)
    assert pool.match_id.tolist() == ["102"]
    bad = {name: "bombsite_b" for name in CFG["prohibited"]}
    altered, _ = cohort(maps.assign(**bad), rounds.assign(**bad), old)
    pd.testing.assert_frame_equal(pool, altered)
    meta, clean, _ = align(pool, slots, rows, CFG["seconds"])
    _, noisy, _ = align(altered, slots, rows.assign(**bad).sample(frac=1, random_state=5), CFG["seconds"])
    pd.testing.assert_frame_equal(clean, noisy)
    assert not set(meta.columns) & set(bad)


def test_alignment_missing_swapped_dead_and_unknown():
    maps, rounds, slots, rows = fixture()
    pool, _ = cohort(maps, rounds, set())
    with pytest.raises(ValueError, match="duplicate observation"):
        align(pool, slots, pd.concat([rows, rows.iloc[[0]]]), CFG["seconds"])
    rows.loc[15, "steamid"] = "foreign"
    rows.loc[30, "place"] = None
    rows.loc[~rows.alive, "X"] = 9000
    meta, frame, rejected = align(pool, slots, rows.iloc[1:], CFG["seconds"])
    assert len(meta) == 1 and rejected["roster_or_frame"] == 2
    x = features(frame, len(meta))
    assert not x["region_known"][0, 0, 0] and not x["region"][0, 0, 0].any()
    assert not x["node_mask"][0, 2, 4] and not x["pair_mask"][0, 2, 4].any()
    assert not x["xyz"][0, 2, 4].any()


def test_split_excludes_entire_series():
    meta = pd.DataFrame([dict(map_name=m, match_id=f"{i}-{j}", event_id=f"E{j}")
                         for i, m in enumerate(CFG["maps"]) for j in range(6)])
    meta.loc[6, "match_id"] = meta.loc[0, "match_id"]
    for f in folds(meta):
        tr, va, te = (meta.loc[f[k]] for k in ("train", "validation", "test"))
        assert not set(te.match_id) & set(pd.concat([tr, va]).match_id)
        assert not set(tr.event_id) & set(va.event_id)


def test_raw_tick_alignment_and_outcome_invariance():
    maps, rounds, slots, _ = fixture()
    pool, _ = cohort(maps.iloc[:1], rounds.iloc[:1], set())
    ticks = pd.DataFrame([dict(tick=64 + 64 * t, round_num=1, steamid=i, X=i, Y=t, Z=0,
                               side="ct", health=100, place="Mid", current_equip_value=1000)
                          for t in CFG["pilot"]["seconds"] for i in range(1, 6)])
    _, _, original = extract(pool, slots, ticks)
    _, _, altered = extract(pool, slots, ticks.assign(bomb_site="A", prev_round_attack_site="B")
                            .sample(frac=1, random_state=42))
    for name in original:
        np.testing.assert_array_equal(original[name], altered[name])
    assert not original["ground_known"].any()
    with pytest.raises(ValueError):
        extract(pool, slots, ticks.iloc[1:])


def test_stier_receipts():
    clean, pilot = (read(f"datasets/evaluation/ct_v2_stier_{k}.json") for k in ("clean", "pilot"))
    assert digest(PLAN) == clean["protocol_sha256"] == pilot["protocol_sha256"]
    assert sum(f["test"] for f in clean["folds"].values()) == clean["windows"] == 30394
    assert pilot["matched_rows"] == pilot["windows"] * 15
    cross = clean["site_audit"]["original_vs_event"]
    assert cross["bombsite_a"]["B"] + cross["bombsite_b"]["A"] == 29625
