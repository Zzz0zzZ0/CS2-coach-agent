"""Read-only eligibility audit. No feature export, sample selection by outcome or model calls."""
import json
from unittest.mock import patch
import pandas as pd
from scripts import prepare_ct_v2_stier as s


def counts(df):
    return dict(events=df.event_id.nunique(), series=df.match_id.nunique(), windows=len(df))


def inventory():
    years = [2025, 2026]
    dev = s.ROOT / "output/tagnet/ct_v2/stier_01/clean_02"
    s.check(s.digest(dev/"index.csv") == s.read(dev/"report.json")["files"]["index.csv"], "dev")
    prior = pd.read_csv(dev/"index.csv", dtype=str)
    old = set()
    for path, sha in s.CFG["excluded_series_sources"].items():
        s.check(s.digest(path) == sha, path)
        old.update(pd.read_csv(path, dtype=str).series)
    maps = s.source("maps", s.MAP_COLUMNS)
    rounds = s.source("rounds", s.ROUND_COLUMNS)
    raw = maps[maps.year.isin(years) & maps.map_name.isin(s.CFG["maps"])]
    with patch.dict(s.CFG, years=years):
        pool, flags = s.cohort(maps, rounds, old)
        poison = dict.fromkeys(s.CFG["prohibited"] + ["site","plant_tick"], "invalid")
        alt, other = s.cohort(maps.assign(**poison), rounds.assign(**poison), old)
        pd.testing.assert_frame_equal(pool, alt, check_exact=True)
        s.check(flags==other, "forbidden filter")
    slots = s.source("round_slots", s.PLAYER+["slot"], [("side","=","ct")])
    pos = s.source("positions", s.POSITION_COLUMNS, [("side","=","ct"),("year","in",years),
                   ("map_name","in",s.CFG["maps"]),("t","in",s.CFG["seconds"])])
    meta, rows, rejected = s.align(pool, slots, pos, s.CFG["seconds"])
    s.check(not set(poison).intersection(set(rows.columns)|set(meta.columns)), "forbidden field")
    def overlap(df):
        ids = set(df.match_id.astype(str))
        return dict(v1=len(ids & old), development=len(ids & set(prior.match_id)),
                    development_events=len(set(df.event_id) & set(prior.event_id)))
    result = dict(raw_overlap=overlap(raw), retained_overlap=overlap(meta), flags=flags,
                  alignment=rejected, before_alignment=len(pool), forbidden_injection="identical",
                  plan_sha256=s.digest(s.PLAN), overall=counts(meta), periods={})
    for key, data in [("combined", meta)] + [(str(y), meta[meta.year==y]) for y in years]:
        result["periods"][key] = {m:counts(data[data.map_name==m]) for m in s.CFG["maps"]}
    return result


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
