"""Fixed classifiers on CPU. Persist per-fold predictions to allow resuming."""
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import MAPS, load, require
from .export_v1 import ROOT
from .ladder import binary, soft_fit


def fit(x,y,test,model):
    if model=="linear":
        return (soft_fit if y.ndim==2 else binary)(x,y,test)
    m = CatBoostClassifier(iterations=60,depth=4,learning_rate=.1,l2_leaf_reg=5,
                           random_seed=42,task_type="CPU",thread_count=2,verbose=False,
                           allow_writing_files=False)
    if y.ndim==2:
        row,cls = np.nonzero(y)
        m.fit(x[row],cls,sample_weight=y[row,cls])
        return m.predict_proba(test,thread_count=2)
    m.fit(x,y)
    return m.predict_proba(test,thread_count=2)[:,1]


def run(model,t):
    src = ROOT/str(t)
    dest = ROOT/model
    dest.mkdir(exist_ok=True)
    meta = pd.read_parquet(src/"meta.parquet")
    split = load(src/"folds.json")
    supervision = np.load(src/"privileged.npz")
    features = np.load(src/"baseline.npz")
    controls = np.load(src/"controls.npz")
    base = features["base"]
    b = np.c_[base,features["pub"]]
    arms = dict(A=base,B1=b,local=np.c_[b,features["local"]],map=np.c_[b,controls["full"]],
                retro=np.c_[b,controls["retro"]],C=np.c_[base,supervision["oracle"]])
    paths = []
    for name in MAPS:
        path = dest/f"{t}_{name}.parquet"
        paths.append(path)
        if path.exists():
            continue
        tr,va,te = [np.array(split[name][k]) for k in ("train","validation","development")]
        ids = np.r_[va,te]
        result = meta.iloc[ids].copy()
        result["fold"] = name
        result["risk"] = supervision["risk"][ids]
        result[["A","B","other"]] = supervision["counts"][ids]
        for arm,mat in arms.items():
            fill = SimpleImputer(strategy="median",add_indicator=True).fit(mat[tr])
            train = fill.transform(mat[tr])
            scale = StandardScaler().fit(train)
            x,test = scale.transform(train),scale.transform(fill.transform(mat[ids]))
            result[arm+"_risk"] = fit(x,supervision["risk"][tr],test,model)
            if arm != "C":
                p = fit(x,supervision["belief"][tr],test,model)
                for j in range(3):
                    result[arm+"_p"+str(j)] = p[:,j]
                    if j<2:
                        result[arm+"_two"+str(j)] = fit(x,supervision["cluster"][tr,j],test,model)
        require(np.isfinite(result.select_dtypes("number")).all().all(),"invalid score")
        result.to_parquet(path,index=False)
        print(model,t,name,flush=True)
    pd.concat([pd.read_parquet(p) for p in paths]).to_parquet(dest/f"pred{t}.parquet",index=False)


if __name__ == "__main__":
    require(sys.argv[1] in ("linear","cat"),"model")
    with threadpool_limits(1):
        for t in (40,55):
            run(sys.argv[1],t)
