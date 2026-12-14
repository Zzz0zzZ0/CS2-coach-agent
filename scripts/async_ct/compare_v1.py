"""Paired development intervals for five and six maps and both model families."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import MAPS, require
from .export_v1 import ROOT
from .ladder_stats import evaluate

ARMS = ("A","B1","local","map","retro","C")


def run():
    metrics,paired,support = [],[],[]
    for t in (40,55):
        frames = {m:pd.read_parquet(ROOT/m/f"pred{t}.parquet") for m in ("linear","cat")}
        pd.testing.assert_frame_equal(*(f.loc[:,:"other"] for f in frames.values()))
        for part in ("all","quiet","validation"):
            data = {}
            for model,f in frames.items():
                dev = f[f.year.lt(2025) if part=="validation" else f.year.eq(2025)]
                if part=="quiet":
                    dev = dev[dev.quiet]
                events = np.unique(dev.event_id)
                n = len(events)
                draws = np.ones((1,n))
                if part!="validation":
                    require(dev.rid.is_unique and dev.fold.eq(dev.map_name).all(),"folds")
                    draws = np.vstack([draws,np.random.default_rng(61473).multinomial(n,np.full(n,1/n),10000)])
                per = []
                for name in MAPS:
                    g = dev[dev.fold==name]
                    if model=="linear":
                        support.append([t,part,name,len(g),g.risk.sum(),*g[["A","B","other"]].sum(),
                                        (g.A>=2).sum(),(g.B>=2).sum(),g.local.sum()])
                    per.append(evaluate(g,events,draws,ARMS))
                for arm in ARMS:
                    scores = data[model+"_"+arm] = {}
                    for k in per[0][arm]:
                        values = np.stack([v[arm][k] for v in per])
                        scores[k] = values
                        metrics.append([t,part,model,arm,k,values[:,0].mean(),values[:-1,0].mean(),*values[:,0]])
            if part=="validation":
                continue
            for num in (6,5):
                def pair(a,b):
                    for k in data[b]:
                        d = (data[b][k][:num]-data[a][k][:num]).mean(0)
                        sample = d[1:][np.isfinite(d[1:])]
                        require(len(sample)>=9500, f"insufficient draws {t} {part} {num} {k}")
                        paired.append([t,part,num,b+"-"+a,k,d[0],*np.quantile(sample,[.025,.975]),len(sample)])
                for model in frames:
                    for a,b in [("A","B1"),("B1","local"),("B1","map"),("local","map"),
                                ("retro","local"),("A","local"),("A","C")]:
                        pair(model+"_"+a,model+"_"+b)
                for arm in ARMS:
                    pair("linear_"+arm,"cat_"+arm)
            print(t,part,len(events),flush=True)
    for x,file,cols in [(metrics,"metrics","t part model arm metric six five "+" ".join(MAPS)),
                        (paired,"paired","t part maps comparison metric delta lo hi valid"),
                        (support,"support","t part name n risk A B other A2 B2 local")]:
        pd.DataFrame(x,columns=cols.split()).to_csv(ROOT/(file+".csv"),index=False,mode="x")


if __name__=="__main__":
    require(MAPS[-1]=="de_nuke","map order")
    with threadpool_limits(1):
        run()
