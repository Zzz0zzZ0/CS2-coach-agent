"""Paired event bootstrap via exact weighted positive-negative event pair matrices."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .d1 import auc


def metrics(r, p):
    y = r.y15.to_numpy()
    w = 1/r.groupby("match_id").match_id.transform("size").to_numpy()
    q = np.clip(p.astype(float), 1e-7, 1-1e-7)
    return dict(n=len(r), positive=float(y.mean()), auc=auc(r, p),
                unweighted=float(roc_auc_score(y, p)),
                ap=float(average_precision_score(y, p, sample_weight=w)),
                brier=float(np.average((p-y)**2, weights=w)),
                loss=float(np.average(-y*np.log(q)-(1-y)*np.log1p(-q), weights=w)))


def resampled_auc(r, score, events, counts):
    y = r.y15.to_numpy()
    e = np.searchsorted(events, r.event_id.to_numpy())
    w = 1/r.groupby("match_id").match_id.transform("size").to_numpy()
    score = np.asarray(score)
    n = len(events)
    pair = np.zeros((n, n))
    for j in range(n):
        negative = np.flatnonzero((e == j) & (y == 0))
        neg = negative[np.argsort(score[negative])]
        cumulative = np.r_[0., w[neg].cumsum()]
        low = cumulative[np.searchsorted(score[neg], score, side="left")]
        high = cumulative[np.searchsorted(score[neg], score, side="right")]
        pair[:, j] = np.bincount(e, weights=w*y*(low+high)/2, minlength=n)
    pos = counts @ np.bincount(e, weights=w*y, minlength=n)
    neg = counts @ np.bincount(e, weights=w*(1-y), minlength=n)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((counts @ pair)*counts).sum(1)/(pos*neg)


def interval(rows, predictions):
    events = np.unique(rows.event_id)
    n = len(events)
    rng = np.random.Generator(np.random.PCG64(61473))
    draws = rng.multinomial(n, np.full(n, 1/n), size=10000)
    counts = np.vstack([np.ones(n), 1-np.eye(n), draws])
    gaps = []
    for name, (ee, nn) in predictions.items():
        r = rows[rows.map_name == name]
        gap = resampled_auc(r, nn, events, counts)-resampled_auc(r, ee, events, counts)
        np.testing.assert_allclose(gap[0], auc(r, nn)-auc(r, ee), atol=1e-12)
        gaps.append(gap)
    d = np.mean(gaps, axis=0)
    valid = d[n+1:][np.isfinite(d[n+1:])]
    return dict(delta=d[0], valid=len(valid), interval=np.quantile(valid, [.025, .975]).tolist()
                if len(valid) >= 9500 else None, leave_one_out=dict(zip(events, d[1:n+1])))
