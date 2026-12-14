"""Causal stream v1. No model, archive, labels or data paths required at inference."""
import numpy as np
import pandas as pd

SCALE = np.array([1.,1.,3.5])
TAU = .38
GRID = np.array([10,15,20,30,40,55])
STATE, THROW, BLOOM, KILL = range(4)
TYPES = ("flash","he","molotov","smoke")
COLUMNS = ("kind","subtype","timestamp","age","slot","alive","ct_dead","t_dead",
           "x","y","z","xy_valid","z_valid","A","B","ct","t","nearest","near_valid","frame_age")


def scale(a):
    return np.median(np.linalg.norm((np.asarray(a["A"])[:,None]-a["B"])*SCALE,axis=-1))


def topology(x, a, nuke):
    """XY-only where no Z exists. Missing coordinates never represent a real point."""
    s = scale(a)
    xy = np.isfinite(x[:,:2]).all(1)
    z = np.isfinite(x[:,2])
    ds = []
    for k in ("A","B","ct","t"):
        diff = x[:,None]-a[k]
        dist = np.linalg.norm(np.nan_to_num(diff)*SCALE,axis=-1)
        if nuke and k in ("A","B"):
            dist[abs(diff[:,:,2])>110] = np.inf
        ds.append(dist.min(1)/s)
    out = np.stack(ds,axis=1)
    out[~xy] = np.inf
    return out


def zone(d):
    return np.where(d[:,:2].min(1)<=TAU,d[:,:2].argmin(1),2)


def nearest(points, ct, alive, nuke):
    diff = points[:,None]-ct
    ok = alive & np.isfinite(ct).all(2) & np.isfinite(points[:,:2]).all(1)[:,None]
    if nuke:
        ok &= ~(abs(diff[:,:,2])>110)
    return np.where(ok,np.linalg.norm(np.nan_to_num(diff)*SCALE,axis=-1),np.inf).min(1)


def anonymous(world, t):
    cols = ["i","type","t_start","x","y","z"]
    w = world.loc[:,cols]
    return w[w.type.isin(["smoke","molotov"]) & (w.t_start+1<=t)].copy()


def visible(i, timestamp, xyz, frames, death, nuke):
    # frames [round, grid, anonymous CT, XYZ], dead/missing entries are NaN.
    j = GRID.searchsorted(timestamp,side="right")-1
    ct = frames[i,j.clip(0)]
    live = (j[:,None]>=0) & (death[i]>timestamp[:,None])
    d = nearest(xyz,ct,live,nuke)
    return d, np.where(j>=0,timestamp-GRID[j],-1.)


def bloom_summary(i, kind, age, distances, n):
    smoke = kind==TYPES.index("smoke")
    w = np.column_stack([np.ones(len(i)),np.exp(-age/8),age<=np.where(smoke,22.,7.)])
    x = np.zeros((n,2,3,3))
    np.add.at(x,(i,smoke.astype(int),zone(distances)),w)
    return x.reshape(n,-1)


def encode_map(n,t,name,a,state,own,world,kills):
    """Per-map dense round indices. Return deployable tokens and separate offline controls."""
    nuke = name=="de_nuke"
    size = scale(a)
    state = state[state.t.le(t)].sort_values(["i","t","slot"])
    own = own[own.t_throw.le(t)]
    w = anonymous(world,t)
    kills = kills[kills.time.le(t)].sort_values(["i","time","v"])
    frames = np.full((n,len(GRID),5,3),np.nan,dtype="f")
    s = state[state.alive]
    frames[s.i,GRID.searchsorted(s.t),s.slot] = s[["X","Y","Z"]].to_numpy()
    death = np.full((n,5),np.inf)
    dead = kills[kills.v=="ct"]
    death[dead.i,dead.v_slot] = dead.time
    chunks = []
    def add(i,kind,when,xyz,sub=0,slot=-1,alive=0,dc=0,dt=0):
        i = np.asarray(i,dtype=int)
        when = np.asarray(when,dtype=float)
        d = topology(xyz,a,nuke)
        near,lag = visible(i,when,xyz,frames,death,nuke)
        xy = np.isfinite(xyz[:,:2]).all(1)
        z = np.isfinite(xyz[:,2])
        fields = [kind,sub,when,t-when,slot,alive,dc,dt,*np.nan_to_num(xyz).T,xy,z,
                  *np.where(np.isfinite(d),d,-1).T,np.where(np.isfinite(near),near/size,-1),
                  np.isfinite(near),lag]
        arr = np.column_stack([np.broadcast_to(v,(len(i),)) for v in fields]).astype("f")
        keep = near<=1500 if kind==BLOOM else np.ones(len(i),bool)
        chunks.append((i[keep],arr[keep]))
        return near,d

    add(state.i,STATE,state.t,np.where(state.alive.to_numpy()[:,None],
        state[["X","Y","Z"]].to_numpy(),np.nan),slot=state.slot,alive=state.alive)
    add(own.i,THROW,own.t_throw,np.c_[own.x0,own.y0,np.full(len(own),np.nan)],
        pd.Categorical(own.type,categories=TYPES).codes,own.slot)
    ct = kills.v.eq("ct")
    # Victim XY only. Counts include all events at this timestamp.
    cumulative = kills.assign(dc=ct.astype(int),dt=(~ct).astype(int)).groupby(
        ["i","time"])[["dc","dt"]].sum().groupby(level=0).cumsum()
    counts = kills.join(cumulative,on=["i","time"])
    add(kills.i,KILL,kills.time,np.c_[kills.vx.where(ct),kills.vy.where(ct),np.full(len(ct),np.nan)],
        ct.astype(int),kills.v_slot.where(ct,-1),dc=counts.dc,dt=counts.dt)
    xyz = w[["x","y","z"]].to_numpy()
    kind = pd.Categorical(w.type,categories=TYPES).codes
    i = w.i.to_numpy()
    near,d = add(i,BLOOM,w.t_start+1,xyz,kind)
    j = GRID.searchsorted(t)
    old = nearest(xyz,frames[i,j],death[i]>t,nuke)<=1500
    summaries = []
    for mask in (near<=1500,np.ones(len(i),bool),old):
        summaries.append(bloom_summary(i[mask],kind[mask],t-w.t_start.to_numpy()[mask],d[mask],n))
    ids = np.concatenate([c[0] for c in chunks])
    tokens = np.concatenate([c[1] for c in chunks])
    order = np.lexsort((tokens[:,4],tokens[:,1],tokens[:,0],tokens[:,2],ids))
    return ids[order],tokens[order],summaries


def batch(tokens, offsets, indices):
    lengths = np.diff(offsets)[indices]
    mask = np.arange(lengths.max())[None,:]<lengths[:,None]
    result = np.zeros((*mask.shape,len(COLUMNS)),dtype="f")
    result[mask] = tokens[(offsets[indices,None]+np.arange(mask.shape[1]))[mask]]
    return result,mask


def load_batch(root, indices):
    """Only public arrays are needed. Indices follow the order in rid.npy."""
    return batch(np.load(root/"tokens.npy",mmap_mode="r"),
                 np.load(root/"offsets.npy",mmap_mode="r"),np.asarray(indices))


def summarize_tokens(tokens,offsets):
    """Recover the deployable B2 block without access to the world table."""
    selected = np.flatnonzero(tokens[:,0]==BLOOM)
    rows = np.searchsorted(offsets,selected,side="right")-1
    x = tokens[selected]
    dist = np.where(x[:,13:15]<0,np.inf,x[:,13:15])
    return bloom_summary(rows,x[:,1],x[:,3].astype(float)+1,dist,len(offsets)-1)
