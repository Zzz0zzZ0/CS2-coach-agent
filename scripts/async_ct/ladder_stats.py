"""Shared draws across all arms and maps. No refitting."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.topo_utility.d1_stats import resampled_auc
from scripts.topo_utility.common import MAPS, require
from .ladder import OUT

ARMS = ("A","B1","local","map","C")


def evaluate(g, events, draws, arms=ARMS):
    e = np.searchsorted(events, g.event_id)
    w = 1/g.groupby("match_id").match_id.transform("size").to_numpy()
    def total(v):
        return draws @ np.bincount(e, weights=w*v, minlength=len(events))
    den = total(np.ones(len(g)))
    counts = g[["A","B","other"]].to_numpy()
    y = counts/counts.sum(1,keepdims=True)
    r = g.risk.to_numpy()
    result = {}
    for arm in arms:
        def auc(truth, pred):
            return resampled_auc(g.assign(y15=truth), pred, events, draws)
        q = g[arm+"_risk"].to_numpy()
        a = result[arm] = dict(auc=auc(r,q), brier=total((q-r)**2)/den,
            loss=total(-np.log(np.where(r,q,1-q).clip(1e-15)))/den)
        if arm == "C":
            continue
        p = g[[arm+"_p"+str(j) for j in range(3)]].to_numpy()
        np.testing.assert_allclose(p.sum(1),1.)
        a["ce"] = total(-(y*np.log(p.clip(1e-15))).sum(1))/den
        a["multi"] = total(1+(p*p-2*p*y).sum(1))/den
        # Classwise ECE: average absolute bin residual mass over three classes.
        ece = np.zeros((len(events),30))
        for j in range(3):
            bins = np.minimum(9,(p[:,j]*10).astype(int))
            np.add.at(ece,(e,10*j+bins),w*(p[:,j]-y[:,j]))
            if j < 2:
                a["two"+str(j)] = auc((counts[:,j]>=2).astype(int),g[arm+"_two"+str(j)].to_numpy())
        a["ece"] = np.abs(draws@ece).sum(1)/(3*den)
    return result


def summarize():
    metrics, pairs, support = [], [], []
    for t in (40,55):
        pred = pd.read_parquet(OUT/f"pred{t}.parquet")
        require(pred.year.isin([2023,2024,2025]).all(), "years")
        for part in ("validation","all","quiet"):
            rows = pred[pred.year.lt(2025) if part=="validation" else pred.year.eq(2025)]
            if part == "quiet":
                rows = rows[rows.quiet]
            if part != "validation":
                require(rows.rid.is_unique and rows.map_name.eq(rows.fold).all(), "development fold")
            events = np.unique(rows.event_id)
            n = len(events)
            draws = np.ones((1,n))
            if part != "validation":
                draws = np.vstack([draws, np.random.default_rng(61473).multinomial(n,np.full(n,1/n),10000)])
            per = []
            for name in MAPS:
                g = rows[rows.fold == name]
                support.append([t,part,name,len(g),g.risk.sum(),*g[["A","B","other"]].sum(),
                                 g.local.sum(),g.full.sum(),g.event_id.nunique()])
                per.append(evaluate(g,events,draws))
            macro = {}
            for arm in ARMS:
                macro[arm] = {}
                for k in per[0][arm]:
                    values = np.stack([m[arm][k] for m in per])
                    avg = values.mean(0)
                    macro[arm][k] = avg
                    metrics.append([t,part,arm,k,avg[0],*values[:,0]])
            if part == "validation":
                continue
            for a,b in [("A","B1"),("B1","local"),("B1","map"),("local","map"),
                        ("A","local"),("A","map"),("A","C")]:
                for k in macro[b]:
                    diff = macro[b][k]-macro[a][k]
                    sample = diff[1:][np.isfinite(diff[1:])]
                    require(len(sample)>=9500, "invalid draws")
                    pairs.append([t,part,b+"-"+a,k,diff[0],*np.quantile(sample,[.025,.975]),len(sample)])
            print(t,part,len(rows),n,flush=True)
    for data,name,cols in [(metrics,"metrics","t part arm metric macro "+" ".join(MAPS)),
                           (support,"support","t part fold n positive A B other local full events"),
                           (pairs,"paired","t part comparison metric delta lo hi valid")]:
        pd.DataFrame(data,columns=cols.split()).to_csv(OUT/(name+".csv"),index=False,mode="x")


if __name__ == "__main__":
    with threadpool_limits(1):
        summarize()
