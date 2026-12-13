"""CPU diagnostics on frozen A1 or replayed Colab representations."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from app.services.ct_context_retrieval_service import normalize_source, squared_distance
from scripts.analyze_ct_deployment_patterns import fit_patterns
from scripts.evaluate_ct_context_retrieval import load_experiment
from scripts.run_ct_v2_fair import build, check, digest, read, A1, CFG

ROOT = Path("output/tagnet/ct_v2/fair_01")


def variants(z, context, tr):
    def norm(x):
        return normalize_source(x[tr], x)[1]
    s = norm(z)
    e, c, u = [norm(context[k]) for k in ("equipment", "score", "utility")]
    rest = np.column_stack((c, u))
    full = np.column_stack((e, rest))/np.sqrt(3)
    return dict(state=s, full=np.column_stack((s, full))/np.sqrt(2),
                removed=np.column_stack((s/np.sqrt(2), rest/np.sqrt(6))),
                renorm=np.column_stack((s/np.sqrt(2), rest/2)), context=full, equipment=e)


def support(eq, tr, te):
    bounds = np.quantile(eq[tr], [.25, .5, .75])
    bins = np.searchsorted(bounds, eq, side="right")
    valid = bins[te, None] == bins[tr]
    return valid, dict(bounds=bounds.tolist(), source=np.bincount(bins[tr], minlength=4).tolist(),
                       queries=np.bincount(bins[te], minlength=4).tolist(),
                       empty=float((valid.sum(1)==0).mean()), below5=float((valid.sum(1)<5).mean()))


def probes(z, c, d, tr, evaluation):
    check(not set(tr).intersection(evaluation), "probe leakage")
    def avg(x, mask, axes):
        n = mask.sum(axes)
        return np.where(n, (x*mask).sum(axes)/n.clip(1), np.nan)
    x = d["nodes"]
    alive = d["node_mask"]
    region = avg(x[..., :5], alive[..., None], 2)
    targets = dict(equipment=c["equipment"], region=region,
                   pairs=avg(d["edges"][..., 0], d["pair_mask"], (2,3)),
                   motion=avg(x[..., 13:15], d["node_feature_mask"][..., 13:15] & alive[..., None], 2))
    z = (z-z[tr].mean(0))/z[tr].std(0).clip(1e-6)
    results = {}
    for key, y in targets.items():
        y = y.reshape(len(z), -1)
        pred, base = (np.full_like(y[evaluation], np.nan, dtype=float) for _ in range(2))
        for j, col in enumerate(y.T):
            ids = np.asarray(tr)[np.isfinite(col[tr])]
            if len(ids):
                pred[:, j] = Ridge(alpha=1.).fit(z[ids], col[ids]).predict(z[evaluation])
                base[:, j] = col[ids].mean()
        valid = np.isfinite(pred+y[evaluation])
        def score(v):
            return float(np.sqrt(np.mean((v[valid]-y[evaluation][valid])**2)))
        results[key] = dict(n=int(valid.sum()), rmse=score(pred), baseline=score(base))
        if key == "region":
            actual = region[evaluation]
            ok = np.isfinite(actual).all(-1) & ((actual == actual.max(-1, keepdims=True)).sum(-1)==1)
            for label, v in (("error", pred), ("base_error", base)):
                results[key][label] = float((v.reshape(actual.shape).argmax(-1)[ok] !=
                                             actual.argmax(-1)[ok]).mean())
            results[key]["unique_plurality"] = int(ok.sum())
    return results


def compare(a, b):
    both = (a>=0) & (b>=0)
    ari = None
    if min(len(np.unique(a[both])), len(np.unique(b[both]))) >= 2:
        ari = float(adjusted_rand_score(a[both], b[both]))
    return dict(both=int(both.sum()), first=int(((a>=0)&(b<0)).sum()),
                second=int(((a<0)&(b>=0)).sum()), neither=int(((a<0)&(b<0)).sum()), ari=ari)


def analyze(cloud=None):
    cfg = read("datasets/selections/ct_context_pattern_analysis.json")
    _, _, folds, c, _, data = load_experiment(Path(cfg["retrieval_protocol"]))
    check(all(np.isfinite(x).all() for x in c.values()), "unknown context")
    summary = read(ROOT/"summary.json")
    results = []
    for i, name in enumerate(read(A1)["folds"]):
        tr, va, te = [folds[name][k] for k in ("train", "validation", "test")]
        valid, coverage = support(c["equipment"][:, 0], tr, te)
        ok = valid.sum(1)>=5
        for family in ["graph", "mlp"]:
            for drop in ([0, 1] if cloud else [0]):
                labels, rows = {}, []
                for seed in CFG["seeds"]:
                    if cloud:
                        z = torch.load(cloud/f"five_{i}_{seed}_{family}_{drop}.pt",
                                       weights_only=True, map_location="cpu")["z"].numpy()
                    else:
                        job = f"five_{name}_100_{seed}_{family}"
                        pt = ROOT/job/"fixed.pt"
                        check(digest(pt)==summary[job]["selected"]["fixed"]["sha256"], job)
                        model = build("five", family, seed)
                        model.load_state_dict(torch.load(pt, weights_only=True, map_location="cpu"))
                        model.eval()
                        with torch.no_grad():
                            z = model.encode({k:torch.from_numpy(v) for k,v in data.items()})[0].numpy()
                    row = dict(seed=seed, probes=probes(z,c,data,tr,va),
                               probes_te=probes(z,c,data,tr,te), modes={})
                    tops = {}
                    for mode, x in variants(z,c,tr).items():
                        fit = fit_patterns(x[tr], x[te], cfg["clustering"])
                        check(fit["status"]=="fitted", mode)
                        lab = np.where(fit["query_assigned"], fit["query_labels"], -1)
                        labels[mode, seed] = lab
                        dist = squared_distance(x[te], x[tr])
                        tops[mode] = (dist.argmin(1), np.where(valid, dist, np.inf).argmin(1)[ok])
                        row["modes"][mode] = dict(k=fit["k"], silhouette=fit["source_silhouette"],
                            accepted=int((lab>=0).sum()), vs_state=compare(labels["state",seed], lab))
                    for mode, top in tops.items():
                        row["modes"][mode].update(
                            vs_full=compare(labels["full",seed], labels[mode,seed]),
                            changes_vs_full=[int((a!=b).sum()) for a,b in zip(top,tops["full"])],
                            changes_under_match=int((top[0][ok]!=top[1]).sum()))
                    rows.append(row)
                cross = {m:[compare(labels[m,a],labels[m,b]) for a,b in combinations(CFG["seeds"],2)]
                         for m in tops}
                results.append(dict(fold=name, family=family, drop=drop, coverage=coverage,
                                    matched=int(ok.sum()), rows=rows, cross=cross))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--cloud", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        results = analyze(args.cloud)
    with args.output.open("x") as stream:
        json.dump(results, stream, allow_nan=False)
