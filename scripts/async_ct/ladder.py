"""Fixed CPU information ladder. Run once on the isolated development snapshots."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import DEV, KEY, MAPS, load, save, require, sha
from scripts.topo_utility.cohort import folds
from scripts.topo_utility.d1 import HASH
from scripts.topo_utility.dynamic import design
from scripts.topo_utility.geometry import SCALE, surface_ids, tables
from scripts.topo_utility.utility import TYPES, positions, timeseries, origins
from .audit_observability import read, targets

OUT = DEV/"ladder_v1"
WORLD = KEY + ["type", "t_start", "x", "y", "z"]
XYZ = ["X","Y","Z"]


def project(u, t):
    x = u[WORLD]
    return x[x.type.isin(["smoke","molotov"]) & (x.t_start+1 <= t)].copy()


def region(x, name, anchors):
    ds = []
    for site in ("A","B"):
        delta = x[...,None,:] - np.asarray(anchors[name][site])
        d = np.linalg.norm(delta*SCALE, axis=-1)
        if name == "de_nuke":
            d = np.where(abs(delta[...,2]) <= 110, d, np.inf)
        ds.append(d.min(-1))
    d = np.stack(ds, -1)
    return np.where(d.min(-1) <= 1000, d.argmin(-1), 2)


def world(u, t, rows, ct, alive, anchors):
    z = project(u, t).merge(rows[KEY+["map_name"]].assign(i=np.arange(len(rows))), on=KEY, validate="m:1")
    xyz = z[["x","y","z"]].to_numpy(dtype=float)
    require(np.isfinite(xyz).all(), "invalid effect")
    i = z.i.to_numpy()
    delta = xyz[:,None] - ct[i]
    d = np.linalg.norm(delta*SCALE, axis=-1)
    allowed = alive[i] & ((z.map_name.to_numpy()[:,None] != "de_nuke") | (abs(delta[:,:,2]) <= 110))
    nearest = np.where(allowed, d, np.inf).min(1)
    age = t-z.t_start.to_numpy()
    smoke = z.type.eq("smoke").to_numpy()
    zone = np.zeros(len(z), int)
    for name, ids in z.groupby("map_name").indices.items():
        zone[ids] = region(xyz[ids], name, anchors)
    # Nominal age indicator only. Older messages stay in history.
    weight = np.column_stack([np.ones(len(i)), np.exp(-age/8),
                              age <= np.where(smoke, 22., 7.)])
    out = []
    for mask in (nearest <= 1500, np.ones(len(z), bool)):
        mat = np.zeros((len(rows), 2, 3, 3))
        np.add.at(mat, (i[mask], smoke[mask].astype(int), zone[mask]), weight[mask])
        out.append(mat.reshape(len(rows), -1))
    return out


def public(prior, rows, t):
    k = prior.merge(rows[["rid"]].assign(i=np.arange(len(rows))), on="rid")
    mat = np.zeros((len(rows), 2, 5))
    for j, side in enumerate(("ct","t")):
        f = k[k.v == side].sort_values(["i","time"])
        mat[f.i, j, f.groupby("i").cumcount()] = t-f.time+1
    # Ordered death ages encode the side sequence without arbitrary same-tick ordering.
    count = (mat > 0).sum(2)
    last = np.where(mat > 0, mat, np.inf).min((1,2))
    trajectory = [(mat >= t-s+1).sum(2) for s in (10,20,30,40) if s < t]
    return np.column_stack([count, np.where(np.isfinite(last), last-1, 0),
                            mat.reshape(len(rows), -1), *trajectory])


def utility():
    path = DEV/"utility_snapshot/events.parquet"
    require(sha(path) == load(path.parent/"manifest.json")["events"], "utility receipt")
    u = pd.read_parquet(path, columns=WORLD, filters=[("type","in",["smoke","molotov"])])
    own = pd.read_parquet(path, columns=KEY+["type","slot","steamid","t_throw","x0","y0"])
    # Separate coordinate diagnostic, never returned to the anonymous encoder.
    diag = pd.read_parquet(path, columns=KEY+["type","steamid","t_throw","x0","y0","x","y"],
                           filters=[("type","in",["smoke","molotov"])])
    diag["shift"] = np.hypot(diag.x-diag.x0, diag.y-diag.y0)
    diag["t"] = diag.t_throw.round()
    near = diag[(diag.t-diag.t_throw).abs() <= .125].merge(read("snapshot","positions"),
                on=KEY+["steamid","t"], validate="m:1").query("alive")
    near["start"] = np.hypot(near.X-near.x0, near.Y-near.y0)
    near["effect"] = np.hypot(near.X-near.x, near.Y-near.y)
    print(diag.groupby("type")["shift"].agg(["size","median","min"]))
    print(near.groupby("type")[["start","effect"]].agg(["size","median"]), flush=True)
    slots = read("snapshot","round_slots")
    keys = KEY+["steamid","slot"]
    own = own[own.t_throw >= 0].merge(slots[slots.side=="ct"][keys], on=keys, validate="m:1")
    own = own.sort_values(["x0","y0"]).drop_duplicates(KEY+["slot","type","t_throw"])
    require(len(own)==667917, "CT actions")
    return own, u


def navigation(rows, ct, alive):
    nav = np.full((*alive.shape,2), np.nan)
    for name, ids in rows.groupby("map_name").indices.items():
        asset = load(DEV/"static"/(name+".json"))
        costs = tables(asset, name)[4][:,2:]
        idx, _ = surface_ids(asset, ct[ids][alive[ids]])
        temp = nav[ids]
        temp[alive[ids]] = np.where(idx[:,None]>=0, costs[idx], np.nan)
        nav[ids] = temp
    ok = np.isfinite(nav)
    nav = np.where(ok, nav, 0.)
    return np.column_stack([ok.sum(1), nav.sum(1)/ok.sum(1).clip(1),
                            np.where(ok, nav, 100.).min(1)])


def soft_fit(x, y, test):
    # One unit of mass per window, including windows with fewer than five survivors.
    x = np.column_stack([x, np.ones(len(x))])
    def objective(flat):
        w = flat.reshape(-1,3)
        logp = log_softmax(x @ w, axis=1)
        grad = x.T @ (np.exp(logp)-y)
        grad[:-1] += w[:-1]
        return -(logp*y).sum()+.5*(w[:-1]**2).sum(), grad.ravel()
    opt = minimize(objective, np.zeros(x.shape[1]*3), method="L-BFGS-B", jac=True,
                   options={"maxiter":3000,"ftol":1e-9})
    require(opt.success, opt.message)
    w = opt.x.reshape(-1,3)
    return np.exp(log_softmax(test @ w[:-1]+w[-1], axis=1))


def binary(x, y, test):
    m = LogisticRegression(C=1., max_iter=3000, tol=1e-6).fit(x,y)
    require(m.n_iter_.max() < 3000, "convergence")
    return m.predict_proba(test)[:,1]


def run(consumer=None):
    root = DEV/"ready"
    require(sha(root/"manifest.json") == HASH, "manifest")
    receipt = load(root/"manifest.json")
    require(sha(root/"index.csv")==receipt["files"]["index.csv"], "index")
    idx = pd.read_csv(root/"index.csv").rename(columns={"index":"rid"})
    require(np.array_equal(idx.rid, np.arange(len(idx))), "ids")
    rows = idx.merge(read("snapshot","rounds"), on=KEY, validate="1:1")
    anchors = {}
    for name in MAPS:
        path = DEV/"static"/(name+".json")
        require(sha(path)==receipt["assets"][name], "asset")
        anchors[name] = load(path)["anchors"]
    own, u = utility()
    early = read("snapshot","positions").merge(read("snapshot","round_slots"),
                on=KEY+["steamid","side"],validate="m:1").merge(rows[KEY+["rid"]],on=KEY)
    if consumer is None:
        OUT.mkdir(exist_ok=True)
        require(set(OUT.iterdir()) <= {OUT/"pred40.parquet"}, "output already populated")

    def visit(t, good, yes, prior, late):
        if consumer is None and (OUT/f"pred{t}.parquet").exists():
            return
        valid = rows[rows.rid.isin(good)].reset_index(drop=True).copy()
        valid["row"] = valid.rid
        valid["risk"] = valid.rid.isin(yes).astype(int)
        valid["quiet"] = ~valid.rid.isin(prior.rid)
        n = len(valid)
        require(n == {40:56517,55:46776}[t] and valid.risk.sum() == {40:18815,55:17232}[t], "audit")
        split = folds(idx.assign(y15=np.where(idx.rid.isin(good),idx.rid.isin(yes).astype(int),-1)))
        lookup = pd.Series(valid.index,index=valid.rid)
        f = late[(late.t==t) & late.rid.isin(good)].sort_values(["rid","slot"]).assign(
            row=lambda a:a.rid)
        def side(k):
            h = f[f.side==k]
            np.testing.assert_array_equal(h.rid,np.repeat(valid.rid,5))
            return h[XYZ].to_numpy().reshape(n,5,3), h.alive.to_numpy().reshape(n,5)
        ct, live = side("ct")
        enemy, mask = side("t")
        counts = np.zeros((n,3), int)
        for name, ids in valid.groupby("map_name").indices.items():
            label = region(enemy[ids], name, anchors)
            counts[ids] = (np.eye(3)[label]*mask[ids,:,None]).sum(1)
        frac = counts/counts.sum(1,keepdims=True)
        valid[["A","B","other"]] = counts
        history = [positions(h[h.t==s].assign(row=lambda x:x.rid),valid,anchors)
                   for h in (early,late) for s in sorted(h.t.unique()) if s <= t]
        a = own[own.t_throw<=t].merge(valid[KEY+["map_name"]].assign(i=np.arange(n)),on=KEY)
        a["kind"] = pd.Categorical(a.type,categories=TYPES).codes.astype(int)
        base = np.column_stack([*history, navigation(valid,ct,live), timeseries(a,n,t,0), origins(a,n,t,anchors)])
        print("missing history", (~np.isfinite(base)).any(1).sum(), flush=True)
        pub = public(prior, valid, t)
        require(not pub[valid.quiet].any(), "silent history")
        if consumer is not None:
            consumer(t,valid,split,lookup,early,late,prior,a,u,anchors,ct,live,enemy,mask,
                     base,pub,design(f,valid,anchors)["oracle"][:,15:])
            return
        local, full = world(u,t,valid,ct,live,anchors)
        valid["local"] = local.any(1)
        valid["full"] = full.any(1)
        mats = {"A":base,"B1":np.c_[base,pub],"local":np.c_[base,pub,local],
                "map":np.c_[base,pub,full],"C":np.c_[base,design(f,valid,anchors)["oracle"][:,15:]]}
        records = []
        for name in MAPS:
            tr,va,te = [lookup.loc[split[name][k]].to_numpy() for k in ("train","validation","development")]
            print(t,name,len(tr),len(va),len(te),counts[te].sum(0),flush=True)
            ids = np.r_[va,te]
            result = valid.iloc[ids][["rid","year","event_id","match_id","map_name","quiet",
                     "risk","A","B","other","local","full"]].copy()
            result["fold"] = name
            pred = {}
            for arm, mat in mats.items():
                fill = SimpleImputer(strategy="median",add_indicator=True).fit(mat[tr])
                x = fill.transform(mat[tr])
                scale = StandardScaler().fit(x)
                x = scale.transform(x)
                test = scale.transform(fill.transform(mat[ids]))
                pred[arm+"_risk"] = binary(x,valid.risk.to_numpy()[tr],test)
                if arm != "C":
                    p = soft_fit(x,frac[tr],test)
                    for j in range(3):
                        pred[arm+"_p"+str(j)] = p[:,j]
                        if j < 2:
                            pred[arm+"_two"+str(j)] = binary(x,counts[tr,j]>=2,test)
            records.append(result.assign(**pred))
        pd.concat(records).to_parquet(OUT/f"pred{t}.parquet",index=False)
    targets(rows,visit)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
