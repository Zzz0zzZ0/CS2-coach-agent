"""Build and audit the development cohort without fitting any transform."""
from pathlib import Path

import numpy as np
import pandas as pd

from .common import COLUMNS, KEY, MAPS, YEARS, load, require, sha

XYZ = ["X", "Y", "Z"]


def validate(tables):
    for key, fields in COLUMNS.items():
        df = tables[key]
        require(list(df.columns) == fields.split(), "unexpected fields: " + key)
        if "year" in df:
            require(df.year.isin(YEARS).all(), "forbidden year")
    m = tables["maps"]
    ids = ["event_id", "match_id", "map_uid"]
    require(m[ids].notna().all().all() and all(m[c].astype(str).str.strip().ne("").all() for c in ids),
            "missing identifier")
    require(m.match_id.astype(str).str.fullmatch("[1-9][0-9]*").all(), "series alias")
    require(m.event_id.str.fullmatch("E[0-9]+").all(), "event alias")
    require(not m.map_uid.duplicated().any(), "duplicate map")
    require(m.groupby("match_id").event_id.nunique().max() == 1 and
            m.groupby("event_id").year.nunique().max() == 1, "event or series overlap")
    for key, extra in [("rounds", []), ("positions", ["steamid", "t"]), ("events", ["seq"]),
                       ("round_slots", ["steamid"]), ("round_slots", ["slot"])]:
        f = tables[key]
        require(f.map_uid.isin(m.map_uid).all() and not f.duplicated(KEY + extra).any(),
                "orphan or duplicate: " + key)
    p = tables["positions"]
    require(p.t.isin([10, 15, 20]).all() and
            (p.year == p.map_uid.map(m.set_index("map_uid").year)).all(), "frame mismatch")
    require(tables["events"].type.isin(["kill", "end"]).all(), "forbidden events")


def read_snapshot(folder):
    hashes = load(folder / "manifest.json")
    tables = {}
    for name in COLUMNS:
        path = folder / (name + ".parquet")
        require(sha(path) == hashes[name], "snapshot mismatch")
        tables[name] = pd.read_parquet(path)
    validate(tables)
    return tables


def exclude_v1(m):
    blocked = set()
    cfg = load(Path("datasets/selections/ct_v2_stier.json"))
    for source, checksum in cfg["excluded_series_sources"].items():
        require(sha(Path(source)) == checksum, "V1 manifest")
        blocked.update(pd.read_csv(source, dtype=str).series)
    require(all(x.isdigit() or x == "furia_falcons_existing_local" for x in blocked), "unknown alias")
    teams = ["furia", "falcons"]
    blocked.update(m.loc[m.team1_slug.isin(teams) & m.team2_slug.isin(teams), "match_id"].astype(str))
    return m.match_id.astype(str).isin(blocked)


def cohort(tables):
    m = tables["maps"].copy()
    m["old"] = exclude_v1(m)
    m = m[m.map_name.isin(MAPS)]
    pool = tables["rounds"].merge(m, on="map_uid", validate="many_to_one").sort_values(KEY)
    pool["reason"] = np.select([pool.old, ~pool.legal.eq(True) | ~pool.ambiguous.eq(False),
                                (pool.ct_n != 5) | (pool.t_n != 5),
                                ~((pool.freeze_end >= 0) & (pool.end > pool.freeze_end + 1280))],
                               ["v1", "map_quality", "not_5v5", "short"], default="candidate")
    sub = pool[pool.reason == "candidate"].copy()
    sub["row"] = np.arange(len(sub))
    slots = tables["round_slots"].merge(sub[KEY + ["row"]], on=KEY)
    frames = tables["positions"].merge(sub[KEY + ["row"]], on=KEY)
    frames = frames.merge(slots[["row", "side", "steamid", "slot"]],
                          on=["row", "side", "steamid"], how="left", validate="many_to_one")
    frames.sort_values(["row", "t", "side", "slot"], inplace=True)
    valid = (frames.slot.notna() & frames.alive.notna() & frames.side.isin(["ct", "t"]) &
             (~frames.alive | np.isfinite(frames[XYZ]).all(axis=1)))
    n = valid.groupby([frames.row, frames.side, frames.t]).sum()
    good = n.eq(5).groupby(level=0).sum().eq(6)
    resurrect = frames.alive.astype(int).groupby([frames.row, frames.slot]).diff().gt(0)
    ct = frames[frames.side == "ct"].groupby(["row", "t"]).alive.any().groupby(level=0).all()
    require(slots.slot.between(0, 9).all() and slots.steamid.notna().all(), "invalid slot")
    roster = slots.groupby("row").size().eq(10)
    keep = sub.row.isin(good[good].index) & sub.row.isin(roster[roster].index)
    sub["reason"] = np.select([~keep, sub.row.isin(frames.row[resurrect]), ~sub.row.isin(ct[ct].index)],
                              ["roster_or_frame", "resurrection", "no_ct"], default="eligible")
    pool.loc[sub.index, "reason"] = sub.reason
    rows = sub[sub.reason == "eligible"].copy().reset_index(drop=True)
    frames = frames[frames.row.isin(rows.row)].copy()
    require(len(frames) == 30 * len(rows), "inconsistent frame counts")
    ledger = pool.groupby(["year", "map_name", "reason"]).size().unstack(fill_value=0)
    return rows, frames, slots[slots.row.isin(rows.row)], ledger


def folds(rows):
    require(rows.year.isin(YEARS).all() and rows.index.is_unique, "forbidden year or index")
    labeled = rows.y15.isin([0, 1])
    result = {}
    for name in MAPS:
        past = rows.year.isin([2023, 2024])
        target = rows.map_name.eq(name)
        series = rows.loc[past & target, "match_id"]
        source = past & ~target & ~rows.match_id.isin(series)
        va_events = sorted(rows.loc[source, "event_id"].unique())[::5]
        va = rows.event_id.isin(va_events)
        parts = {"train": rows[source & ~va & labeled], "validation": rows[source & va & labeled],
                 "development": rows[target & rows.year.eq(2025) & labeled]}
        for key, part in parts.items():
            require(len(part) and part.y15.nunique() == 2, "missing classes: " + key)
            for other in parts.values():
                if other is not part:
                    for field in ["event_id", "match_id", "map_uid"]:
                        require(set(part[field]).isdisjoint(other[field]), "split overlap")
        result[name] = {k: v.index.tolist() for k, v in parts.items()}
    return result
