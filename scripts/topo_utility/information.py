"""Offline information ablation on the existing D0 development cohort."""
import numpy as np

from .cohort import XYZ, cohort, read_snapshot
from .common import DEV, MAPS, KEY, load, require, save, sha
from .d1 import ROOT, read
from .d1_stats import interval, metrics
from .geometry import features

ARMS = ("ct", "t", "both", "relative")


def relative(c, a, t, b):
    """Symmetric nearest-opponent geometry; distances only, no event data."""
    require(a.any(-1).all() and b.any(-1).all(), "empty side")
    valid = a[..., :, None] & b[..., None, :]
    delta = np.where(a[..., None], c, 0)[..., :, None, :] - np.where(
        b[..., None], t, 0)[..., None, :, :]
    d = np.linalg.norm(delta, axis=-1)
    masked = np.where(valid, d, np.inf)
    values = [masked.min((-1, -2)), np.where(valid, d, 0).sum((-1, -2))/valid.sum((-1, -2))]
    for axis, alive in [(-1, a), (-2, b)]:
        nearest = np.where(alive, masked.min(axis), 0)
        values.extend([nearest.sum(-1)/alive.sum(-1), nearest.max(-1)])
    block = np.stack(values, axis=-1)
    return np.column_stack([block.reshape(len(a), -1), np.diff(block, axis=1).reshape(len(a), -1)]).astype("f")


def matrices(rows, raw):
    from .pilots import design
    receipt = load(ROOT/"manifest.json")
    require(load(DEV/"snapshot/manifest.json") == receipt["snapshot"], "different source")
    pool, frames, _, _ = cohort(read_snapshot(DEV/"snapshot"))
    for k in KEY + ["year", "map_name"]:
        np.testing.assert_array_equal(rows[k], pool[k])
    sides = {}
    for side in ("ct", "t"):
        f = frames[frames.side == side]
        np.testing.assert_array_equal(f.row, np.repeat(pool.row, 15))
        np.testing.assert_array_equal(f.t.to_numpy().reshape(-1, 15),
                                      np.tile(np.repeat([10, 15, 20], 5), (len(pool), 1)))
        sides[side] = f[XYZ].to_numpy().reshape(-1, 3, 5, 3), f.alive.to_numpy().reshape(-1, 3, 5)
    np.testing.assert_array_equal(sides["ct"][1], raw["alive"])
    ct = design(raw)[1]
    t = np.empty_like(ct)
    for m in MAPS:
        path = DEV/"static"/(m+".json")
        require(sha(path) == receipt["assets"][m], "map asset mismatch")
        idx = rows.index[rows.map_name == m]
        other, _ = features(load(path), m, *(v[idx] for v in sides["t"]))
        t[idx] = design(other)[1]
    both = np.column_stack([ct, t])
    rel = relative(*sides["ct"], *sides["t"])
    return dict(ct=ct, t=t, both=both, relative=np.column_stack([both, rel]))


def main():
    from .pilots import trees
    rows, raw, split = read()
    x = matrices(rows, raw)
    out = DEV/"information"
    out.mkdir(exist_ok=False)
    print({k: v.shape for k, v in x.items()}, flush=True)
    scores, report = {}, {}
    with np.load(DEV/"pilots/scores.npz") as prior:
        for m in MAPS:
            tr, va, te = [split[m][k] for k in ("train", "validation", "development")]
            r = rows.loc[te]
            report[m] = {}
            for key in ARMS:
                p, n = trees(x[key], raw["y"], tr, va, te)
                if key == "ct":
                    np.testing.assert_array_equal(p, prior[m+"_cat"])
                scores[m+"_"+key] = p
                result = dict(selected=n, all=metrics(r, p),
                              no_prior=metrics(r[r.no_prior], p[r.no_prior.to_numpy()]))
                report[m][key] = result
                print(m, key, n, round(result["all"]["auc"], 6), flush=True)
    np.savez(out/"scores.npz", **scores)
    dev = rows[(rows.year == 2025) & (rows.y15 >= 0)]
    pairs = [("ct", "t"), ("ct", "both"), ("t", "both"), ("both", "relative"), ("ct", "relative")]
    stats = {}
    for first, second in pairs:
        result = interval(dev, {m: (scores[m+"_"+first], scores[m+"_"+second]) for m in MAPS})
        stats[second+"-"+first] = result
        print(second, first, result["delta"], result["interval"])
    save(out/"report.json", dict(maps=report, comparisons=stats))


if __name__ == "__main__":
    main()
