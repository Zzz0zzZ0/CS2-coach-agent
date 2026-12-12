"""Offline S-Tier intake. Three real observations, separate from the five-frame study."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.ct_feature_service import REGIONS
from scripts.audit_ct_v2_p0 import ROOT, check, digest, read, write

PLAN = Path("datasets/selections/ct_v2_stier.json")
CFG = read(PLAN)
SOURCE = ROOT / "output/stier_v1"
KEY = ["map_uid", "real_round"]
PLAYER = KEY + ["steamid"]
XYZ = ["X", "Y", "Z"]
ROUND_COLUMNS = KEY + ["part_path", "part_round_num", "freeze_end", "end", "ct_n"]
MAP_COLUMNS = ["map_uid", "match_id", "map_name", "event_id", "year", "legal", "ambiguous",
               "team1_slug", "team2_slug"]
POSITION_COLUMNS = PLAYER + ["t", "alive", "place"] + XYZ


def source(table, columns, filters=None):
    name = table + ".parquet"
    path = SOURCE / name
    check(digest(path) == CFG["clean"][name], name)
    return pd.read_parquet(path, columns=columns, filters=filters)


def site_audit():
    # Deliberately isolated. Neither the join nor any selection here is used in intake.
    rounds = source("rounds", KEY + ["bomb_site", "freeze_end", "end"])
    bomb = source("round_bomb", KEY + ["site", "plant_tick"])
    both = rounds.merge(bomb, on=KEY, validate="one_to_one")
    live = both[both.plant_tick.between(both.freeze_end, both.end) & both.site.isin(["A", "B"])]
    cross = pd.crosstab(live.bomb_site, live.site)
    return dict(rounds=len(rounds), joined=len(both), in_round_ab=len(live),
                original_vs_event=cross.to_dict(orient="index"),
                note="Disagreement only. Neither field is ground truth or used in model inputs.")


def cohort(maps, rounds, old):
    maps = maps[MAP_COLUMNS].copy()
    rounds = rounds[ROUND_COLUMNS].copy()
    check(not maps.map_uid.duplicated().any() and not rounds.duplicated(KEY).any(), "duplicate key")
    check(maps[["match_id", "event_id"]].notna().all().all(), "missing match or event")
    maps["match_id"] = maps.match_id.astype(str)
    alias = "furia_falcons_existing_local"
    check(all(x.isdigit() or x == alias for x in old), "unresolved V1 alias")
    block = set(old)
    if alias in old:
        teams = ["furia", "falcons"]
        block.update(maps.loc[maps.team1_slug.isin(teams) & maps.team2_slug.isin(teams), "match_id"])
    flags = {}
    for reason, mask in [
        ("other_year", ~maps.year.isin(CFG["years"])),
        ("other_map", ~maps.map_name.isin(CFG["maps"])),
        ("old_or_alias_pair", maps.match_id.isin(block)),
        ("unreliable_map", ~maps.legal.eq(True) | ~maps.ambiguous.eq(False)),
    ]:
        rejected = mask.reindex(maps.index).fillna(True)
        flags[reason] = int(rejected.sum())
        maps = maps.loc[~rejected]
    check(maps.match_id.str.isnumeric().all(), "invalid match id")
    pool = rounds.merge(maps, on="map_uid", validate="many_to_one")
    ok = pool.ct_n.eq(5) & pool.freeze_end.ge(0) & (pool.end > pool.freeze_end + 64 * 20)
    flags["short_or_ct_count_rounds"] = int((~ok).sum())
    return pool.loc[ok].reset_index(drop=True), flags


def align(pool, slots, positions, seconds):
    """Require exactly the CT roster in each frame. Never substitute the nearest observation."""
    slots = slots[PLAYER + ["slot"]].merge(pool[KEY], on=KEY, validate="many_to_one")
    positions = positions[POSITION_COLUMNS].merge(pool[KEY], on=KEY, validate="many_to_one")
    check(not slots.duplicated(PLAYER).any() and not slots.duplicated(KEY + ["slot"]).any(),
          "duplicate identity or slot")
    check(not positions.duplicated(PLAYER + ["t"]).any(), "duplicate observation")
    counts = slots.groupby(KEY).size()
    joined = positions.merge(slots, on=PLAYER, how="left", validate="many_to_one")
    joined["invalid"] = (joined.slot.isna() | joined.steamid.isna() | joined.alive.isna()
                         | ~joined.t.isin(seconds) | (joined.alive & ~np.isfinite(joined[XYZ]).all(axis=1)))
    group = joined.groupby(KEY)
    valid = (group.size().eq(5 * len(seconds)) & ~group.invalid.any() & counts.eq(5))
    idx = pd.MultiIndex.from_frame(pool[KEY])
    valid = valid.reindex(idx, fill_value=False).to_numpy(dtype=bool)
    rows = joined.merge(pool.loc[valid, KEY], on=KEY, validate="many_to_one")
    rows = rows.sort_values(KEY + ["t", "slot"]).reset_index(drop=True)
    meta = pool.loc[valid].sort_values(KEY).reset_index(drop=True)
    shape = (len(meta), len(seconds), 5)
    check(len(meta) > 0, "empty cohort")
    alive = rows.alive.to_numpy(dtype=bool).reshape(shape)
    check((rows.t.to_numpy().reshape(shape) == np.array(seconds)[None, :, None]).all(), "time order")
    ids = rows.steamid.to_numpy().reshape(shape)
    check((ids == ids[:, :1]).all(), "track order")
    keep = alive.any(2).all(1) & ~(alive[:, 1:] & ~alive[:, :-1]).any((1, 2))
    rejected = dict(roster_or_frame=int((~valid).sum()), no_live_or_revived=int((~keep).sum()))
    return (meta.loc[keep].reset_index(drop=True),
            rows.loc[np.repeat(keep, len(seconds) * 5)].reset_index(drop=True), rejected)


def features(rows, n):
    shape = (n, len(CFG["seconds"]), 5)
    alive = rows.alive.to_numpy(dtype=bool).reshape(shape)
    xyz = rows[XYZ].to_numpy(dtype=np.float32).reshape(shape + (3,))
    xyz[~alive] = 0
    known = rows.place.fillna("").str.strip().ne("").to_numpy().reshape(shape) & alive
    region = rows.place.map(dict(zip(REGIONS, range(5)))).fillna(4).to_numpy(dtype=int).reshape(shape)
    onehot = np.eye(5, dtype=np.float32)[region] * known[..., None]
    pairs = alive[..., None] & alive[..., None, :] & ~np.eye(5, dtype=bool)
    distance = np.linalg.norm(xyz[..., None, :] - xyz[..., None, :, :], axis=-1) / 5000
    check(np.isfinite(distance).all(), "invalid distance")
    return dict(xyz=xyz, region=onehot, region_known=known, node_mask=alive, pair_mask=pairs,
                distance=distance * pairs)


def folds(meta):
    result = []
    for name in CFG["maps"]:
        target = meta.map_name.eq(name)
        source_rows = meta[~meta.match_id.isin(meta.loc[target, "match_id"])]
        # Entire events for validation, assigned independently of performance.
        events = sorted(source_rows.event_id.unique())
        validation = source_rows.event_id.isin(events[::5])
        train, val, test = source_rows[~validation], source_rows[validation], meta[target]
        check(min(map(len, (train, val, test))) > 0, name)
        check(not set(train.match_id) & set(val.match_id), "series leakage")
        result.append(dict(name="G4__" + name, train=train.index.tolist(),
                           validation=val.index.tolist(), test=test.index.tolist()))
    check(Counter(i for f in result for i in f["test"]) == Counter(range(len(meta))), "coverage")
    return result


def prepare(out):
    out.mkdir(parents=True, exist_ok=False)
    old = set()
    for path, sha in CFG["excluded_series_sources"].items():
        check(digest(path) == sha, path)
        old.update(pd.read_csv(ROOT / path, dtype=str).series)
    maps, rounds = source("maps", MAP_COLUMNS), source("rounds", ROUND_COLUMNS)
    pool, flags = cohort(maps, rounds, old)
    # Challenge both the selection and the columns delivered to every downstream transform.
    poisoned = {k: "invalid" for k in CFG["prohibited"]}
    challenge, extra = cohort(maps.assign(**poisoned), rounds.assign(**poisoned), old)
    pd.testing.assert_frame_equal(pool, challenge, check_exact=True)
    check(flags == extra, "outcome-dependent filtering")
    slots = source("round_slots", PLAYER + ["slot"], [("side", "=", "ct")])
    pos = source("positions", POSITION_COLUMNS, [("side", "=", "ct"), ("year", "in", CFG["years"]),
                 ("map_name", "in", CFG["maps"]), ("t", "in", CFG["seconds"])])
    meta, rows, rejected = align(pool, slots, pos, CFG["seconds"])
    data = features(rows, len(meta))
    meta = meta[KEY + ["match_id", "map_name", "year", "event_id"]]
    meta.to_csv(out / "index.csv", index=False, lineterminator="\n")
    np.savez_compressed(out / "features.npz", **data)
    split = folds(meta)
    write(out / "folds.json", split)
    report = dict(stage=CFG["stage"], protocol_sha256=digest(PLAN), seconds=CFG["seconds"],
                  maps=meta.map_uid.nunique(), series=meta.match_id.nunique(), events=meta.event_id.nunique(),
                  eligible_before_alignment=len(pool), windows=len(meta), exclusions={**flags, **rejected},
                  any_dead=int((~data["node_mask"]).any((1, 2)).sum()),
                  unknown_live_places=int((data["node_mask"] & ~data["region_known"]).sum()),
                  folds={f["name"]: {k: len(f[k]) for k in ("train", "validation", "test")} for f in split},
                  files={name: digest(out / name) for name in ("features.npz", "index.csv", "folds.json")},
                  prohibited_field_injection="identical cohort and downstream metadata",
                  site_audit=site_audit())
    write(out / "report.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output.resolve())
