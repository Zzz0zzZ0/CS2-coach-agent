"""Pre-plant information gap by landmark time, development only."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import DEV, KEY, MAPS, require, save, load, sha
from .cohort import read_snapshot, cohort, folds, XYZ
from .d1 import ROOT, HASH, auc
from .d1_stats import interval

TIMES = (20, 30, 40, 55, 70)


def plant_audit(rows, tables):
    r = rows[KEY+["freeze_end","end"]].merge(tables["rounds"], on=KEY, validate="1:1").merge(
        tables["round_bomb"], on=KEY, how="left", validate="1:1")
    p = tables["events"].merge(rows[KEY+["freeze_end", "end"]], on=KEY, validate="m:1")
    p["tick"] = p.freeze_end + p.time*64
    require(p.post_end.eq(p.tick > p.end).all(), "plant time mismatch")
    live = p[(p.time >= 0) & ~p.post_end]
    g = live.groupby(KEY).agg(event=("tick", "min"), n=("tick", "size"), place=("site", "first"))
    r = r.join(g, on=KEY)
    for k in ["plant_tick", "bomb_plant"]:
        r[k] = r[k].where(r[k].between(r.freeze_end, r.end))
    times = r[["event", "plant_tick", "bomb_plant"]]
    exact = r.n.eq(1) & r.event.eq(r.plant_tick) & r.event.eq(r.bomb_plant)
    agreed = exact & r.site.isin(["A", "B"]) & r.place.eq(r.site)
    old = r.bomb_site.map({"bombsite_a": "A", "bombsite_b": "B"})
    any_time = times.notna().any(axis=1)
    report = dict(records=len(p), negative=int((p.time < 0).sum()), post=int(p.post_end.sum()),
                  multiple=int((r.n > 1).sum()), any_time=int(any_time.sum()), exact=int(exact.sum()),
                  round_only=int((r.bomb_plant.notna() & r.event.isna() & r.plant_tick.isna()).sum()),
                  missing_terminal=int((~any_time & r.reason.isin(["bomb_exploded","bomb_defused"])).sum()),
                  site_count=int(agreed.sum()), site_wrong=int((agreed & old.ne(r.site)).sum()),
                  cross=pd.crosstab(old[agreed],r.site[agreed]).to_dict())
    require(not report["missing_terminal"], "unresolved plant phase")
    # Each decision only checks whether any clock has already fired.
    return (times.min(axis=1)-r.freeze_end)/64, exact, report


def future(kills, rows, t):
    f = kills[kills.time.gt(t) & kills.time.le(t+15)]
    y = pd.Series(0, index=rows.row)
    y.loc[f.row[~f.known]] = -1
    y.loc[f.row[f.enemy]] = 1
    return rows.row.map(y)


def spatial(pos, alive, anchors):
    cols = [alive.sum(1)]
    for k in ("ct", "t", "A", "B"):
        d = np.linalg.norm(pos[:, :, None]-np.asarray(anchors[k]), axis=-1).min(2)
        cols.extend([np.where(alive, d, np.inf).min(1), np.where(alive,d,0).sum(1)/alive.sum(1),
                     np.where(alive, d, -np.inf).max(1)])
    pair = np.linalg.norm(pos[:, :, None]-pos[:, None], axis=-1)
    ok = alive[:, :, None] & alive[:, None, :]
    cols.extend([np.where(ok,pair,0).max((1,2)), np.where(ok,pair,0).sum((1,2))/ok.sum((1,2))])
    return np.column_stack(cols)


def design(frames, valid, anchors):
    from .information import relative
    sides = []
    for side in ("ct", "t"):
        f = frames[frames.side.eq(side) & frames.row.isin(valid.row)].sort_values(["row","slot"])
        np.testing.assert_array_equal(f.row, np.repeat(valid.row, 5))
        sides.extend([f[XYZ].to_numpy().reshape(-1,5,3), f.alive.to_numpy().reshape(-1,5)])
    ct, a, t, b = sides
    mats = []
    for pos, alive in ((ct,a),(t,b)):
        x = np.empty((len(valid),15))
        for name, ind in valid.groupby("map_name").indices.items():
            x[ind] = spatial(pos[ind], alive[ind], anchors[name])
        mats.append(x)
    distances = relative(*(v[:,None] for v in sides))
    return {"ct":mats[0], "oracle":np.column_stack(mats+[distances])}


def run(strict=False, visitor=None, times=TIMES):
    require(sha(ROOT/"manifest.json") == HASH, "D0")
    receipt = load(ROOT/"manifest.json")
    require(load(DEV/"snapshot/manifest.json") == receipt["snapshot"], "source")
    base = read_snapshot(DEV/"snapshot")
    rows, frames, slots, _ = cohort(base)
    idx = pd.read_csv(ROOT/"index.csv")
    require(sha(ROOT/"index.csv") == receipt["files"]["index.csv"] and rows[KEY].equals(idx[KEY]), "keys")
    folder = DEV/"dynamic_snapshot"
    extra, anchors = {}, {}
    for name, digest in load(folder/"manifest.json").items():
        path = folder/(name+".parquet")
        require(sha(path) == digest, "snapshot")
        extra[name] = pd.read_parquet(path)
    for m in MAPS:
        path = DEV/"static"/(m+".json")
        require(sha(path) == receipt["assets"][m], "assets")
        anchors[m] = load(path)["anchors"]
    plant, exact, audit = plant_audit(rows, extra)
    altered = dict(extra)
    altered["rounds"] = extra["rounds"].assign(bomb_site="corrupt")
    for name in ["events","round_bomb"]:
        altered[name] = extra[name].assign(site="corrupt")
    check, same, _ = plant_audit(rows, altered)
    pd.testing.assert_series_equal(plant, check)
    pd.testing.assert_series_equal(exact, same)
    print(audit, flush=True)
    kills = base["events"].query("type == 'kill' and time >= 0 and not post_end").merge(rows[KEY+["row"]], on=KEY)
    for k in ("a","v"):
        kills = kills.merge(slots[["row","slot","side"]].rename(columns={"slot":k+"_slot","side":k}),
                            on=["row",k+"_slot"],how="left",validate="m:1")
    kills["known"] = kills.a.notna() & kills.v.notna()
    kills["enemy"] = kills.known & kills.a.ne(kills.v)
    first = rows.row.map(kills[kills.enemy].groupby("row").time.min())
    deaths = kills[kills.v.notna()].set_index(["row","v_slot"]).time
    require(deaths.index.is_unique, "duplicate death")
    require(not extra["positions"].duplicated(KEY+["steamid","t"]).any(), "duplicates")
    late = extra.pop("positions").merge(slots[KEY+["steamid","side","row","slot"]],
                                        on=KEY+["steamid","side"],validate="m:1",how="left")
    require(late.slot.notna().all() and late.year.isin([2023,2024,2025]).all(), "late positions")
    dev = rows.year.eq(2025)
    report = dict(audit=audit, times={})
    for name, values in [("first",first),("plant",plant[exact])]:
        report[name] = [int(((values > l) & (values <= h) & dev).sum())
                        for l,h in zip([-1,20,30,40,55,70,90],[20,30,40,55,70,90,np.inf])]
    print(report["first"],report["plant"],flush=True)
    predictions = {}
    for t in times:
        f = frames[frames.t == t] if t == 20 else late[late.t == t]
        y = future(kills,rows,t)
        if t == 20:
            np.testing.assert_array_equal(y, idx.y15)
        side = f.groupby(["row","side"]).alive.agg(["sum","size"])
        live = side["sum"].unstack().reindex(rows.row).set_axis(rows.index)
        complete = side["size"].unstack().eq(5).sum(axis=1).eq(2)
        eligible = (rows.end > rows.freeze_end+64*t) & ~plant.le(t)
        bad = f.row[f.alive & ~np.isfinite(f[XYZ]).all(axis=1)]
        ok = eligible & rows.row.isin(complete[complete].index) & ~rows.row.isin(bad) & live.gt(0).all(1)
        use = ok & y.ge(0)
        # Only the retrospective sensitivity pass uses agreement over the whole round.
        checked = f[f.row.isin(rows.row[use])]
        death = deaths.reindex(pd.MultiIndex.from_frame(checked[["row","slot"]])).to_numpy()
        mismatch = checked.alive.to_numpy() != ~(death <= t)
        unknown_deaths = kills[kills.v.isna() & kills.time.le(t)].groupby("row").size()
        missing = checked.row[mismatch & ~np.isfinite(death)].value_counts()
        conflict = rows.row.isin(checked.row[mismatch & np.isfinite(death)]) | (
            rows.row.map(missing).fillna(0) != rows.row.map(unknown_deaths).fillna(0))
        conflicts = sorted(rows.loc[use & conflict, "map_uid"].unique().tolist())
        count = int((use & conflict).sum())
        if strict:
            use &= (plant.isna() | exact) & ~conflict
        valid = rows[use].copy().assign(y15=y[use]).reset_index(drop=True)
        split = folds(rows.assign(y15=y.where(use,-1)))
        lookup = np.full(len(rows),-1)
        lookup[use] = np.arange(len(valid))
        if visitor is not None:
            visitor(t, rows, valid, split, lookup, frames, late, anchors)
            continue
        x = design(f,valid,anchors)
        info = dict(at_risk=int((eligible & dev).sum()), n=int((use & dev).sum()),
                    bad_frame=int((dev & eligible & ~ok).sum()), unknown=int((dev & ok & y.lt(0)).sum()),
                    full=int((dev & use & live.eq(5).all(1)).sum()),
                    ct=float(live.ct[dev & use].mean()), t=float(live.t[dev & use].mean()),
                    prior=int((dev & use & first.le(t)).sum()), rate=float(y[dev & use].mean()), maps={})
        pairs = {}
        for m in MAPS:
            tr, te = [lookup[split[m][p]] for p in ("train","development")]
            require(min(tr.min(),te.min()) >= 0, "invalid indices")
            scores = []
            info["maps"][m] = {}
            for arm, mat in x.items():
                model = make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                model.fit(mat[tr], valid.y15.iloc[tr])
                p = model.predict_proba(mat[te])[:,1]
                scores.append(p)
                predictions[f"{t}_{m}_{arm}"] = p
                info["maps"][m][arm] = auc(valid.iloc[te],p)
            pairs[m] = scores
        info["stats"] = interval(valid[valid.year.eq(2025)],pairs)
        info["clock_conflicts"] = count
        info["affected_maps"] = conflicts
        info["unassigned_deaths"] = int((mismatch & ~np.isfinite(death)).sum())
        info["source_n"] = int((use & ~dev).sum())
        info["means"] = [float(np.mean([v[k] for v in info["maps"].values()])) for k in x]
        report["times"][t] = info
        print(t,info["n"],info["means"],info["stats"]["interval"],flush=True)
    if visitor is not None:
        return
    out = DEV/("dynamic_strict" if strict else "dynamic")
    out.mkdir(exist_ok=False)
    save(out/"report.json",report)
    np.savez(out/"scores.npz",**predictions)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    run(parser.parse_args().strict)
