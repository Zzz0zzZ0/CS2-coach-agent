"""Offline export only. Stream features and privileged supervision are separate files."""
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import DEV, MAPS, KEY, require, save
from .ladder import run
from .stream import encode_map, topology, zone, batch, scale, COLUMNS

ROOT = DEV/"causal_v1"


def export(t,valid,split,lookup,early,late,prior,own,world,anchors,ct,live,enemy,mask,base,pub,oracle):
    dest = ROOT/str(t)
    dest.mkdir(parents=True,exist_ok=True)
    require(not any(dest.iterdir()),"output exists")
    n = len(valid)
    meta = valid[["rid","map_name","match_id","event_id","year","quiet"]].copy()
    own = own.copy()
    own["rid"] = valid.rid.to_numpy()[own.i]
    w = world.merge(valid[KEY+["rid"]],on=KEY)
    keys = ["rid","slot","t","alive","X","Y","Z"]
    state = pd.concat([p.loc[p.side.eq("ct") & p.t.le(t) & p.rid.isin(valid.rid),keys]
                       for p in (early,late)],ignore_index=True)
    roster = state[state.t.eq(10)][["rid","slot"]].sort_values(["rid","slot"])
    require(len(roster)==n*5, "CT slots")
    roster["anon"] = roster.groupby("rid").cumcount()
    def renumber(df,col):
        tmp = df.merge(roster.rename(columns={"slot":col}),on=["rid",col],how="left",validate="m:1")
        tmp[col] = tmp.pop("anon").fillna(-1).astype(int)
        return tmp
    state = renumber(state,"slot")
    own = renumber(own,"slot")
    kills = renumber(prior.loc[prior.rid.isin(valid.rid),["rid","time","v","v_slot","vx","vy"]],"v_slot")
    require((own.slot>=0).all() and (kills.loc[kills.v=="ct","v_slot"]>=0).all(),"anonymous CT")
    bins = np.zeros((n,3),int)
    summaries = np.zeros((3,n,18))
    ids,blocks = [],[]
    for name,idx in valid.groupby("map_name").indices.items():
        a = anchors[name]
        lut = pd.Series(np.arange(len(idx)),index=valid.rid.to_numpy()[idx])
        def restrict(f):
            sub = f[f.rid.isin(lut.index)].copy()
            sub["i"] = sub.rid.map(lut)
            return sub
        i,x,summary = encode_map(len(idx),t,name,a,*map(restrict,(state,own,w,kills)))
        ids.append(idx[i])
        blocks.append(x)
        summaries[:,idx] = summary
        z = zone(topology(enemy[idx].reshape(-1,3),a,name=="de_nuke")).reshape(-1,5)
        bins[idx] = (np.eye(3)[z]*mask[idx,:,None]).sum(1)
        src = idx[valid.year.to_numpy()[idx]<2025]
        print(t,name,round(scale(a),2),bins[src].sum(0),flush=True)
    # Original CT slot order sorted ascending, same as anonymous indices.
    d = np.linalg.norm(ct[:,:,None]-enemy[:,None],axis=-1)
    nearest = np.where(mask[:,None],d,np.inf).min(2)
    nearest[~live] = np.nan
    np.savez(dest/"privileged.npz",counts=bins,belief=bins/bins.sum(1,keepdims=True),
             cluster=bins[:,:2]>=2,enemy_distance=nearest,risk=valid.risk.to_numpy(),oracle=oracle)
    ids = np.concatenate(ids)
    tokens = np.concatenate(blocks)[ids.argsort(kind="stable")]
    lengths = np.bincount(ids,minlength=n)
    offsets = np.r_[0,lengths.cumsum()]
    require(np.isfinite(tokens).all() and tokens.shape[1]==len(COLUMNS),"tokens")
    np.save(dest/"tokens.npy",tokens)
    np.save(dest/"offsets.npy",offsets)
    np.save(dest/"rid.npy",valid.rid.to_numpy())
    local,full,retro = summaries
    np.savez(dest/"baseline.npz",base=base,pub=pub,local=local)
    np.savez(dest/"controls.npz",full=full,retro=retro)
    meta["local"] = local.any(1)
    meta["full"] = full.any(1)
    meta.to_parquet(dest/"meta.parquet",index=False)
    save(dest/"folds.json",{m:{k:lookup.loc[indices].tolist() for k,indices in parts.items()}
                              for m,parts in split.items()})
    rng = np.random.default_rng(42)
    durations = []
    for _ in range(101):
        subset = rng.choice(n,128,replace=False)
        start = perf_counter()
        batch(tokens,offsets,subset)
        durations.append((perf_counter()-start)*1000)
    info = dict(columns=COLUMNS,lengths=np.percentile(lengths,[50,95,100]).tolist(),
                batch_ms=np.percentile(durations[1:],[50,95]).tolist(),
                events=[int(a[:,::3].sum()) for a in summaries])
    print(info,flush=True)
    save(dest/"receipt.json",info)


if __name__ == "__main__":
    with threadpool_limits(1):
        run(export)
