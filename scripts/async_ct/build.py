"""Offline projection. Only this process sees the privileged tables."""
import hashlib
import io
import tarfile
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from scripts.topo_utility.common import DEV, KEY, YEARS, load, require, save, sha
from scripts.topo_utility.cohort import folds
from scripts.topo_utility.d1 import HASH

OUT = DEV / "async_v1"
XYZ = ["X", "Y", "Z"]


def read(folder, name, columns=None):
    root = DEV / folder
    path = root / (name + ".parquet")
    require(sha(path) == load(root/"manifest.json")[name], name)
    return pd.read_parquet(path, columns=columns)


def position(p):
    require(not p.duplicated(["rid", "tick", "slot"]).any(), "duplicate position")
    p = p[["rid", "tick", "slot", "alive", *XYZ]].copy()
    p["valid"] = p.alive & np.isfinite(p[XYZ]).all(axis=1)
    p.loc[~p.valid, XYZ] = np.nan
    return p.assign(available=p.tick).sort_values(["rid", "tick", "slot"])


def dense(rows, ct):
    start = perf_counter()
    ref = load(Path("datasets/evaluation/ct_v2_stier_pilot.json"))
    path = Path("output/tagnet/ct_v2/stier_01/prefix.tar")
    require(sha(path) == ref["archive_prefix_sha256"], "prefix")
    with tarfile.open(path) as archive:
        member = next(m for m in archive if m.name.endswith("/ticks.parquet"))
        data = archive.extractfile(member).read()
    require(hashlib.sha256(data).hexdigest() == ref["tick_sha256"], "ticks")
    raw = pd.read_parquet(io.BytesIO(data), columns=[
        "tick", "steamid", "side", "round_num", "health", *XYZ])
    r = rows[rows.map_uid == ref["map_uid"]].copy()
    # Source round_num and real_round have different origins.
    clocks = raw.groupby("tick").round_num.first()
    r["round_num"] = r.freeze_end.map(clocks)
    require(r.round_num.notna().all() and r.round_num.is_unique, "raw clock")
    p = raw[raw.side == "ct"].merge(r, on="round_num", validate="m:1")
    p = p[p.tick.between(p.freeze_end, p.end-1)].copy()
    p["steamid"] = p.steamid.astype(str)
    p = p.merge(ct, on=["rid", "steamid"], how="left", validate="m:1")
    require(p.slot.notna().all() and p.health.notna().all(), "raw slot")
    result = position(p.assign(alive=p.health > 0))
    return result, dict(raw_rows=len(raw), member_bytes=len(data), rounds=len(r),
                        expected=int(5*(r.end-r.freeze_end).sum()),
                        seconds=round(perf_counter()-start, 3))


def supervision(p, rows):
    # Three disjoint spatial bins plus dead. No inferred bomb site.
    x = p[(p.side == "t") & (p.t == 20)].copy()
    require(x.groupby("rid").size().eq(5).sum() == len(rows), "T support")
    require(np.isfinite(x.loc[x.alive, XYZ]).all().all(), "T coordinates")
    x["region"] = "other"
    for name, g in x.groupby("map_name"):
        path = DEV/"static"/(name+".json")
        require(sha(path) == load(DEV/"ready/manifest.json")["assets"][name], "anchors")
        anchors = load(path)["anchors"]
        d = np.stack([np.linalg.norm(g[XYZ].to_numpy()[:, None] -
                      np.asarray(anchors[s]), axis=-1).min(1) for s in ("A", "B")], axis=1)
        x.loc[g.index, "region"] = np.where(d.min(1) <= 1000,
                                            np.where(d[:, 0] <= d[:, 1], "A", "B"), "other")
    x.loc[~x.alive, "region"] = "dead"
    return rows[["rid", "y15"]].join(pd.crosstab(x.rid, x.region), on="rid")


def main():
    root = DEV/"ready"
    require(sha(root/"manifest.json") == HASH, "cohort")
    receipt = load(root/"manifest.json")
    for name in ("index.csv", "folds.json"):
        require(sha(root/name) == receipt["files"][name], name)
    idx = pd.read_csv(root/"index.csv")
    require(folds(idx) == load(root/"folds.json"), "fold mismatch")
    rows = idx.rename(columns={"index": "rid"}).merge(
        read("snapshot", "rounds", KEY+["freeze_end", "end"]), on=KEY, validate="1:1")
    require(len(rows) == len(idx) and rows.rid.is_unique, "round mismatch")
    slots = read("snapshot", "round_slots").merge(rows[KEY+["rid"]], on=KEY)
    ct = slots.loc[slots.side == "ct", ["rid", "steamid", "slot"]]
    require(ct.groupby("rid").slot.nunique().eq(5).sum() == len(rows), "roster")
    high, stats = dense(rows, ct)
    print(stats, len(high), flush=True)
    frames = []
    for folder in ("snapshot", "dynamic_snapshot"):
        p = read(folder, "positions")
        require(p.year.isin(YEARS).all(), "year")
        p = p.merge(rows[KEY+["rid", "freeze_end", "year", "map_name"]], on=KEY+["year"])
        if folder == "snapshot":
            labels = supervision(p, rows)
        p = p[p.side == "ct"].merge(ct, on=["rid", "steamid"], how="left", validate="m:1")
        require(p.slot.notna().all(), "slot")
        frames.append(position(p.assign(tick=p.freeze_end + 64*p.t)))
    sparse = pd.concat(frames, ignore_index=True)
    check = sparse[sparse.rid.isin(high.rid.unique()) & (sparse.tick <
                   sparse.rid.map(rows.set_index("rid").end))]
    pairs = check.merge(high, on=["rid", "tick", "slot"], validate="1:1")
    stats.update(overlap=len(pairs), requested=len(check))
    require(len(pairs) > 0 and pairs.alive_x.eq(pairs.alive_y).all(), "alive mismatch")
    for k in XYZ:
        np.testing.assert_allclose(pairs[k+"_x"], pairs[k+"_y"], atol=.01, rtol=0)
    u = read("utility_snapshot", "events", KEY+["steamid", "slot", "t_throw", "type", "x0", "y0"])
    u = u[u.t_throw >= 0].merge(rows[KEY+["rid", "freeze_end"]], on=KEY).merge(
        ct, on=["rid", "steamid", "slot"], validate="m:1")
    require((u.t_throw*64 % 1 == 0).all(), "off grid")
    u["tick"] = u.freeze_end + (u.t_throw*64).astype(int)
    u = u.sort_values(["x0", "y0"]).drop_duplicates(["rid", "tick", "slot", "type"])
    events = u[["rid", "slot", "type", "tick", "x0", "y0"]].assign(available=u.tick)
    OUT.mkdir()
    public = OUT/"inputs"
    public.mkdir()
    report = dict(dense=stats, files={})
    for name, frame in [("inputs/high", high), ("inputs/sparse", sparse),
                        ("inputs/events", events), ("inputs/rounds", rows[["rid", "freeze_end", "map_name"]]),
                        ("labels20", labels)]:
        path = OUT/(name+".parquet")
        frame.to_parquet(path, index=False)
        report["files"][name] = dict(rows=len(frame), bytes=path.stat().st_size, sha=sha(path))
    save(OUT/"receipt.json", report)
    print(report)


if __name__ == "__main__":
    main()
