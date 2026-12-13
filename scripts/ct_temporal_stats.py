"""Paired equal-map estimands and whole-event resampling, with no model or file access."""
import numpy as np


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(meta, dev, folds, old, plan):
    maps = plan["maps"]
    require(set(meta.map_name)==set(maps) and set(meta.year)==set(plan["years"]), "coverage")
    require(set(dev.year)<= {2023,2024}, "development years")
    for data in (meta, dev):
        require(not data[["event_id","match_id","map_name","year"]].isna().any().any(), "null key")
        require(data.groupby("match_id").event_id.nunique().max()==1, "series spans events")
        require(data.groupby("event_id").year.nunique().max()==1, "event spans years")
    require(not set(meta.match_id) & (set(dev.match_id)|set(old)), "series leakage")
    require(not set(meta.event_id) & set(dev.event_id), "event leakage")
    require([f["name"] for f in folds]==["G4__"+m for m in maps], "fold mapping")
    for m, f in zip(maps,folds):
        target = dev.map_name==m
        require(f["test"]==dev.index[target].tolist(), "fold target")
        tr, va = f["train"], f["validation"]
        source = dev.index[~dev.match_id.isin(dev.loc[target,"match_id"])]
        require(sorted(tr+va)==source.tolist() and tr and va, "source includes held out series or map")
        require(not set(dev.loc[tr,"event_id"]) & set(dev.loc[va,"event_id"]), "validation event")
    expected = plan["expected"]
    require((len(meta), meta.match_id.nunique(), meta.event_id.nunique()) ==
            (expected["windows"],expected["series"],expected["events"]), "cohort drift")
    for y, goal in zip(plan["years"],expected["by_year"],strict=True):
        require([int(((meta.year==y)&(meta.map_name==m)).sum()) for m in maps]==goal, "year drift")


def summarize(meta, predictions, plan):
    # Each model tensor is window x seed x component, in manifest order.
    keys = [(a,m) for a,models in plan["arms"].items() for m in models]
    require(set(keys)==set(predictions), "missing model")
    x = np.stack([predictions[k] for k in keys], axis=2)
    require(x.shape==(len(meta),len(plan["seeds"]),len(keys),3) and np.isfinite(x).all()
            and (x>=0).all(), "invalid or missing predictions")
    series = ["year","event_id","map_name","match_id"]
    group = meta.groupby(series,sort=True).ngroup().to_numpy()
    sums = np.zeros((group.max()+1,len(keys),3))
    np.add.at(sums, group, x.mean(1))
    means = sums/np.bincount(group)[:,None,None]
    labels = meta.groupby(series,sort=True).size().reset_index()
    result = {}
    for period in ["all", *plan["years"]]:
        mask = np.ones(len(labels),bool) if period=="all" else labels.year==period
        result[str(period)] = period_report(labels[mask], means[mask], keys, plan)
    return result


def period_report(labels, values, keys, plan):
    events, ei = np.unique(labels.event_id,return_inverse=True)
    maps = plan["maps"]
    mi = np.array([maps.index(m) for m in labels.map_name])
    n = len(events)
    totals = np.zeros((n,len(maps),len(keys),3))
    counts = np.zeros((n,len(maps)))
    np.add.at(totals,(ei,mi),values)
    np.add.at(counts,(ei,mi),1)
    require((counts.sum(0)>0).all(), "empty map")
    opts = plan["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(opts["seed"]))
    remaining, rejected = opts["draws"], 0
    batches = []
    while remaining:
        draw = rng.integers(n,size=(min(remaining,500),n))
        weights = np.eye(n)[draw].sum(1)
        ok = (weights@counts>0).all(1)
        rejected += int((~ok).sum())
        require(rejected<100000, "insufficient event coverage")
        batches.append(weights[ok])
        remaining -= int(ok.sum())
    w = np.vstack([np.ones(n),*batches])
    avg = (w@totals.reshape(n,-1)).reshape(len(w),len(maps),len(keys),3)/(w@counts)[:,:,None,None]
    total = avg.mean(-1)
    require((total>0).all(), "undefined log ratio")
    report = dict(events=n,series_by_map=counts.sum(0).astype(int).tolist(),redraws=rejected,
                  map_order=maps,model_means={f"{a}_{m}":avg[0,:,i].tolist() for i,(a,m) in enumerate(keys)},
                  contrasts={})
    for arm,left,right in plan["contrasts"]:
        i,j = keys.index((arm,left)), keys.index((arm,right))
        logs = np.log(total[:,:,i]/total[:,:,j])
        diffs = avg[:,:,i]-avg[:,:,j]
        stats = np.column_stack([logs.mean(1), np.expm1(logs.mean(1)), diffs.mean(1)])
        ci = np.quantile(stats[1:],[.025,.975],axis=0,method="linear")
        report["contrasts"][f"{arm}_{left}_{right}"] = dict(
            map_log_ratios=logs[0].tolist(), map_differences=diffs[0].tolist(),
            estimates={k:[float(v),float(lo),float(hi)] for k,v,(lo,hi) in zip(
                ["log_ratio","relative","survival","region","distance"],stats[0],ci.T)})
    return report
