"""Read-only consistency checks against the isolated development artifacts."""
import numpy as np
import pandas as pd

from scripts.topo_utility.common import DEV, load, require
from .stream import summarize_tokens, load_batch


def verify(t):
    root = DEV/"causal_v1"
    path = root/str(t)
    r = pd.read_parquet(path/"meta.parquet")
    np.testing.assert_array_equal(r.rid,np.load(path/"rid.npy"))
    for name,s in load(path/"folds.json").items():
        for key in ("match_id","event_id","rid"):
            a,b,c = (set(r.iloc[s[k]][key]) for k in ("train","validation","development"))
            require(not (a&b or a&c or b&c), "leakage")
        require(r.iloc[s["development"]].map_name.eq(name).all(), "target")
    controls = ["A_risk","B1_risk","C_risk"]
    def dev(file):
        f = pd.read_parquet(file)
        return f[f.year.eq(2025)].set_index("rid").sort_index()[controls]
    pd.testing.assert_frame_equal(dev(root/"linear"/f"pred{t}.parquet"),
                                  dev(DEV/"ladder_v1"/f"pred{t}.parquet"),atol=1e-6,rtol=0)
    offsets = np.load(path/"offsets.npy")
    x = np.load(path/"tokens.npy",mmap_mode="r")
    block = summarize_tokens(x,offsets)
    target = np.load(path/"baseline.npz")["local"]
    np.testing.assert_allclose(block,target,atol=1e-6,rtol=0)
    np.testing.assert_allclose(x[:,2]+x[:,3],t)
    require(np.isfinite(load_batch(path,np.arange(128))[0]).all(),"invalid batch")
    print(t, "max difference",abs(block-target).max(),"counts",np.bincount(x[:,0].astype(int)))
    labels = np.load(path/"privileged.npz")
    np.testing.assert_allclose(labels["belief"].sum(1),1.)
    print(pd.DataFrame(labels["counts"],columns=["A","B","other"]).join(r)
          .query("year<2025").groupby("map_name")[["A","B","other"]].sum())


if __name__ == "__main__":
    for second in (40,55):
        verify(second)
