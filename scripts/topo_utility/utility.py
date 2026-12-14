"""Paired CPU timing pilot. Never select actions by future effect or duration."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .common import DEV, KEY, MAPS, load, require, save, sha
from .dynamic import run, spatial, XYZ
from .d1_stats import interval, metrics

TYPES = ("flash", "he", "molotov", "smoke")
TIMES = (40, 55, 70)
OUT = DEV/"utility_pilot"


def actions():
    root = DEV/"utility_snapshot"
    path = root/"events.parquet"
    require(sha(path) == load(root/"manifest.json")["events"], "utility receipt")
    u = pd.read_parquet(path)
    slots = pd.read_parquet(DEV/"snapshot/round_slots.parquet")
    keys = KEY+["slot","steamid"]
    u = u.merge(slots[keys+["side"]], on=keys, how="left", validate="m:1")
    require(set(u.type) == set(TYPES), "utility type")
    report = {}
    for k,g in u.groupby("type"):
        start, end = g.t_start, g.t_end
        # Descriptive fixed-grid capture of recorded lifetimes, not a model feature.
        active = (start >= 0) & (start <= 70)
        next_grid = np.ceil(start/15)*15
        report[k] = dict(n=len(g), unknown=int(g.side.isna().sum()),
                         negative=int((g.t_throw < 0).sum()),
                         invalid_time=int((~np.isfinite(g[["t_throw","t_start","t_end"]]).all(axis=1) |
                                           (g.t_throw > start) | (start > end)).sum()),
                         invalid_origin=int((~np.isfinite(g[["x0","y0"]]).all(axis=1)).sum()),
                         off_tick=int((g.t_throw*64%1 != 0).sum()),
                         delay=float((start-g.t_throw).median()), duration=float((end-start).median()),
                         over10=int(((start-g.t_throw)>10).sum()),
                         capture15=float((next_grid[active] < end[active]).mean()))
    fire = u[u.side.eq("ct") & u.type.eq("molotov") & u.t_start.between(0,70)]
    report["fire_ct"] = dict(n=len(fire), coverage={
        str(g): float((np.ceil(fire.t_start/g)*g < fire.t_end).mean()) for g in (1,5,15)})
    ct = u[u.side.eq("ct") & u.t_throw.ge(0)][KEY+["slot","type","t_throw","x0","y0"]]
    ct = ct.sort_values(["x0","y0"]).drop_duplicates(KEY+["slot","type","t_throw"])
    report["ct"] = len(ct)
    return ct, report


def timeseries(u, n, t, width):
    """Right-closed trailing bins. Exact and coarse use the same cutoff and event count."""
    seen = u[u.t_throw.between(0, t)]
    age = t-seen.t_throw.to_numpy(dtype="d")
    if width:
        age = np.floor(age/width)*width
    idx = seen.i.to_numpy()*4+seen.kind.to_numpy()
    last = np.full(n*4, np.inf)
    np.minimum.at(last, idx, age)
    arrays = [np.bincount(idx, minlength=n*4), np.exp(-last/5)]
    for scale in (2, 8, 20):
        arrays.append(np.bincount(idx, weights=np.exp(-age/scale), minlength=n*4))
    return np.column_stack([a.reshape(n,4) for a in arrays]).astype("f")


def origins(u, n, t, anchors):
    seen = u[u.t_throw.between(0,t) & np.isfinite(u.x0) & np.isfinite(u.y0)]
    values = np.zeros((n, 4, 2))
    for name, g in seen.groupby("map_name"):
        for j, site in enumerate(("A","B")):
            delta = g[["x0","y0"]].to_numpy()[:,None,:]-np.asarray(anchors[name][site])[None,:,:2]
            d = np.linalg.norm(delta, axis=-1).min(1)
            np.add.at(values[:,:,j], (g.i, g.kind), np.exp(-(t-g.t_throw)/8-d/1000))
    return values.reshape(n,-1).astype("f")


def positions(f, valid, anchors):
    f = f[f.side.eq("ct") & f.row.isin(valid.row)].sort_values(["row","slot"])
    # Missing earlier snapshots never cause an observation to be dropped.
    mat = np.full((len(valid),15), np.nan, dtype="f")
    group = f.groupby("row").alive.agg(["size","sum"])
    ok = valid.row.isin(group.index[(group["size"] == 5) & (group["sum"] > 0)])
    sub = valid[ok].reset_index(drop=True)
    f = f[f.row.isin(sub.row)]
    np.testing.assert_array_equal(f.row, np.repeat(sub.row,5))
    p = f[XYZ].to_numpy().reshape(-1,5,3)
    a = f.alive.to_numpy().reshape(-1,5)
    for name, ids in sub.groupby("map_name").indices.items():
        mat[np.flatnonzero(ok)[ids]] = spatial(p[ids],a[ids],anchors[name])
    return mat


def fit(x, y, tr, va, te):
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(iterations=60, depth=4, learning_rate=.10, l2_leaf_reg=5,
                               task_type="CPU", thread_count=2, random_seed=42, verbose=False,
                               allow_writing_files=False)
    model.fit(x[tr],y[tr])
    def pred(ids,n):
        return model.predict_proba(x[ids],ntree_end=n,thread_count=2)[:,1]
    best = min(range(10,61,10),key=lambda n: log_loss(y[va],pred(va,n)))
    return pred(te,best),best


def pilot():
    ct, audit = actions()
    print(audit,flush=True)
    OUT.mkdir(exist_ok=False)
    save(OUT/"audit.json",audit)
    report = {}
    def visit(t, rows, valid, split, lookup, frames, late, anchors):
        u = ct.merge(valid[KEY+["map_name"]].assign(i=np.arange(len(valid))), on=KEY, validate="m:1")
        u["kind"] = pd.Categorical(u.type,categories=TYPES).codes.astype(int)
        blocks = [positions(f[f.t == s],valid,anchors) for f in (frames,late)
                  for s in sorted(f.t.unique()) if s <= t]
        history = np.column_stack(blocks)
        exact = timeseries(u,len(valid),t,0)
        x = dict(current=blocks[-1], history=history, count=np.c_[history,exact[:,:4]],
                 bin15=np.c_[history,timeseries(u,len(valid),t,15)],
                 bin5=np.c_[history,timeseries(u,len(valid),t,5)],
                 exact=np.c_[history,exact], origin=np.c_[history,exact,origins(u,len(valid),t,anchors)])
        scores, result = {}, {}
        for m in MAPS:
            tr, va, te = [lookup[split[m][k]] for k in ("train","validation","development")]
            require(min(tr.min(),va.min(),te.min()) >= 0, "fold mismatch")
            result[m] = {}
            for arm,mat in x.items():
                p,n = fit(mat,valid.y15.to_numpy(),tr,va,te)
                scores[m+"_"+arm] = p
                result[m][arm] = dict(trees=n,**metrics(valid.iloc[te],p))
            print(t,m,[round(v["auc"],4) for v in result[m].values()],flush=True)
        np.savez(OUT/f"scores_{t}.npz",**scores)
        dev = valid[valid.year == 2025]
        comparisons = {}
        for a,b in [("current","history"),("history","count"),("history","exact"),
                    ("bin15","exact"),("bin5","exact"),("exact","origin")]:
            comparisons[b+"-"+a] = interval(dev,{m:(scores[m+"_"+a],scores[m+"_"+b]) for m in MAPS})
        report[t] = dict(n=len(dev),maps=result,stats=comparisons)
        save(OUT/f"t{t}.json",report[t])
    run(visitor=visit,times=TIMES)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    if parser.parse_args().audit_only:
        print(actions()[1])
    else:
        pilot()
