"""Single-seed, CPU-only exploratory alternatives. No confirmation data path."""
import copy
import time
import warnings

import numpy as np
import torch
from torch import nn
from sklearn.metrics import log_loss

from .common import DEV, MAPS, KEY, require, save, load, sha
from .d1 import read, summary, OUT, ROOT
from .d1_model import normalize
from .d1_stats import metrics, interval


def risk_labels(first, end):
    """0 continues, 1 first observed opposing kill, 2 round ended, -1 out of risk set."""
    times = np.minimum(first, end)
    bins = np.arange(20, 35, 5) * 64
    left = bins[None, :]
    return np.where(times[:, None] <= left, -1, np.where(times[:, None] > left+320, 0,
                    np.where(first <= end, 1, 2)[:, None]))


def time_targets(rows):
    import pandas as pd
    folder = DEV/"snapshot"
    hashes = load(ROOT/"manifest.json")["snapshot"]
    def table(name):
        path = folder/(name+".parquet")
        require(sha(path) == hashes[name], "snapshot")
        return pd.read_parquet(path)
    source = rows.loc[(rows.year < 2025) & rows.y15.ge(0), KEY].copy()
    source["idx"] = source.index
    slots = table("round_slots")[KEY+["slot", "side"]].merge(source, on=KEY)
    ev = table("events").merge(source, on=KEY)
    end = ev[ev.type.eq("end")].set_index("idx").time.reindex(source.index).to_numpy()*64
    k = ev[ev.type.eq("kill") & ev.time.gt(20) & ev.time.le(35) & ~ev.post_end]
    for v in ("a", "v"):
        k = k.merge(slots[["idx", "slot", "side"]].rename(columns={"slot": v+"_slot", "side": v}),
                    on=["idx", v+"_slot"], validate="many_to_one")
    first = k[k.a != k.v].groupby("idx").time.min().reindex(source.index, fill_value=np.inf)
    require(np.isfinite(end).all() and (end > 1280).all(), "end clock")
    targets = np.full((len(rows), 3), -1)
    targets[source.index] = risk_labels(first.to_numpy()*64, end)
    np.testing.assert_array_equal((targets[source.index] == 1).any(1), rows.y15[source.index])
    return targets


def incidence(p):
    survive = np.cumprod(np.column_stack([np.ones(len(p)), p[:, :-1, 0]]), axis=1)
    return (survive*p[:, :, 1]).sum(1)


def design(raw):
    a = raw["alive"]
    pieces = [raw["node_e"], raw["node_n"], np.where(a[..., None], raw["common"], np.nan)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for arm in "en":
            # Per-player nearest and farthest reachable teammate.
            edge = raw["edge_"+arm][..., 0]
            pieces.extend([fn(edge, axis=-1, keepdims=True) for fn in (np.nanmin, np.nanmax)])
        players = np.concatenate(pieces, -1)
        extra = players[..., 16:]
        stats = [fn(extra, axis=2) for fn in (np.nanmean, np.nanmax, np.nanstd)]
        stats.append(np.isfinite(raw["node_n"][..., :4]).all(-1).sum(2, keepdims=True))
        block = np.concatenate(stats, axis=-1)
        tab = np.column_stack([summary(raw, "e"), summary(raw, "n")[:, 3:],
                               block.reshape(len(a), -1), np.diff(block, axis=1).reshape(len(a), -1)])
    return players, tab.astype("f")


class Sets(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.player = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 24), nn.ReLU())
        self.temporal = nn.Sequential(nn.Conv1d(73, 48, 3), nn.ReLU(), nn.Flatten(), nn.Linear(48, 1))

    def forward(self, x, alive):
        h = self.player(x)
        ok = alive.unsqueeze(-1)
        n = ok.sum(2)
        mean = h.masked_fill(~ok, 0).sum(2)/n.clamp_min(1)
        peak = h.masked_fill(~ok, -torch.inf).amax(2).masked_fill(n == 0, 0)
        var = (h-mean.unsqueeze(2)).square().masked_fill(~ok, 0).sum(2)/n.clamp_min(1)
        pooled = torch.cat([mean, peak, (var+1e-6).sqrt(), n/5], -1).masked_fill(n == 0, 0)
        return self.temporal(pooled.transpose(1, 2)).flatten()


def sets(players, raw, tr, va, te):
    torch.manual_seed(42)
    med, mu, sd = normalize(players, tr)
    ids = np.r_[tr, va, te]
    f = players[ids]
    valid = np.isfinite(f)
    x = torch.from_numpy(np.concatenate([(np.where(valid, f, med)-mu)/sd.clip(1e-6), valid], -1))
    a = torch.from_numpy(raw["alive"][ids])
    y = torch.from_numpy(raw["y"][ids])
    model = Sets(x.size(-1))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    history = []
    val = slice(len(tr), len(tr)+len(va))
    for epoch in range(12):
        for b in torch.randperm(len(tr)).split(512):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[b], a[b]), y[b])
            loss.backward()
            opt.step()
        with torch.no_grad():
            score = nn.functional.binary_cross_entropy_with_logits(model(x[val], a[val]), y[val]).item()
            if not history or score < min(history):
                best = copy.deepcopy(model.state_dict())
            history.append(score)
    model.load_state_dict(best)
    with torch.no_grad():
        return model(x[val.stop:], a[val.stop:]).sigmoid().numpy(), int(np.argmin(history)+1)


def trees(x, y, tr, va, te, targets=None):
    from catboost import CatBoostClassifier
    hazard = targets is not None
    if hazard:
        i, t = np.where(targets[tr] >= 0)
        train = np.column_stack([x[np.asarray(tr)[i]], t]).astype("f")
        label = targets[tr][i, t]
    else:
        train, label = x[tr], y[tr]
    clf = CatBoostClassifier(iterations=100, depth=5, learning_rate=.08, l2_leaf_reg=5,
                             random_seed=42, task_type="CPU", thread_count=2, verbose=False,
                             allow_writing_files=False)
    clf.fit(train, label)
    def predict(ids, n):
        if not hazard:
            return clf.predict_proba(x[ids], ntree_end=n, thread_count=2)[:, 1]
        expanded = np.column_stack([np.repeat(x[ids], 3, axis=0), np.tile(np.arange(3), len(ids))])
        p = clf.predict_proba(expanded.astype("f"), ntree_end=n, thread_count=2)
        return incidence(p.reshape(len(ids), 3, -1))
    n = min(range(10, 101, 10), key=lambda j: log_loss(y[va], predict(va, j)))
    return predict(te, n), n


def main():
    torch.set_num_threads(2)
    rows, raw, split = read()
    targets = time_targets(rows)
    players, tab = design(raw)
    out = DEV/"pilots"
    out.mkdir(exist_ok=False)
    scores, report = {}, {}
    with np.load(OUT/"baseline.npz") as ref:
        for m in MAPS:
            tr, va, te = [split[m][k] for k in ("train", "validation", "development")]
            assert (targets[te] == -1).all()
            report[m] = {}
            for key in ("linear_NN", "cat", "sets", "hazard"):
                start = time.monotonic()
                if key == "linear_NN":
                    p, n = ref[m+"_linear_NN"], 0
                elif key == "sets":
                    p, n = sets(players, raw, tr, va, te)
                else:
                    p, n = trees(tab, raw["y"], tr, va, te, targets if key == "hazard" else None)
                scores[m+"_"+key] = p
                result = metrics(rows.loc[te], p)
                report[m][key] = dict(**result, selected=n, seconds=time.monotonic()-start)
                print(m, key, n, round(result["auc"], 6), flush=True)
    np.savez(out/"scores.npz", **scores)
    dev = rows[(rows.year == 2025) & (rows.y15 >= 0)]
    comparisons = {}
    for first, second in [("linear_NN", k) for k in ("cat", "sets", "hazard")] + [("cat", "hazard")]:
        result = interval(dev, {m: (scores[m+"_"+first], scores[m+"_"+second]) for m in MAPS})
        comparisons[second+"-"+first] = result
        print(second, first, result["delta"], result["interval"])
    save(out/"report.json", dict(maps=report, comparisons=comparisons,
                                source_risk_counts=[np.bincount(t[t >= 0], minlength=3).tolist()
                                                    for t in targets.T]))


if __name__ == "__main__":
    main()
