"""CPU 40s controlled CatBoost comparisons and paired event diagnostics."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import MAPS, load, require
from .export_v1 import ROOT
from .stream import STATE, BLOOM, THROW, KILL
from .token_summary import extract_token_summary, fit_cat, _group_stats, SMOKE_CODE, MOLO_CODE
from .t4_review_v2 import collect, SUFFIX, SEEDS
from .ladder_stats import evaluate

SRC = ROOT / "40"
OUT = ROOT / "fair40_v1"
CATS = ("tok_u3d", "tok_u3d_plus", "tok_u3d_ratio")


def ratios(x, offsets):
    n = len(offsets) - 1
    rows = np.repeat(np.arange(n), np.diff(offsets))
    kind, sub = x[:, :2].T
    ct, t, near = x[:, 15:18].T
    den = ct + t
    valid = (ct >= 0) & (t >= 0) & (den > 1e-6)
    live = (kind == STATE) & (x[:, 5] > .5)
    bloom = kind == BLOOM
    cols = []
    for group in (live & (x[:, 3] == 0), live & (x[:, 3] > 0), kind == THROW,
                  kind == KILL, bloom, bloom & (sub == SMOKE_CODE), bloom & (sub == MOLO_CODE)):
        for value in (ct, near):
            ok = group & valid & (value >= 0)
            cols.extend(_group_stats(rows[ok], value[ok] / den[ok], n)[:3])
    return np.column_stack(cols)


def fit(src=SRC, out=OUT, cats=CATS):
    out.mkdir(exist_ok=True)
    x = np.load(ROOT / f"{src.name}_u3d/tokens.npy", mmap_mode="r")
    off = np.load(src / "offsets.npy")
    y = np.load(src / "privileged.npz")
    b = np.load(src / "baseline.npz")
    folds = load(src / "folds.json")
    tok = extract_token_summary(x, off)
    print(tok.shape, [b[k].shape for k in ("base", "pub", "local")], flush=True)
    for arm in cats:
        mat = tok
        if arm == CATS[1]:
            mat = np.c_[b["base"], b["pub"], b["local"], tok]
        if arm == CATS[2]:
            mat = np.c_[tok, ratios(x, off)]
        for name in MAPS:
            path = out / f"{arm}_{name}.parquet"
            if path.exists():
                continue
            tr, te = [np.array(folds[name][k]) for k in ("train", "development")]
            sub = mat[:, np.isfinite(mat[tr]).any(0)]
            imp = SimpleImputer(strategy="median", add_indicator=True)
            scale = StandardScaler()
            a = scale.fit_transform(imp.fit_transform(sub[tr]))
            z = scale.transform(imp.transform(sub[te]))
            pred = pd.DataFrame(index=te)
            for seed in SEEDS:
                def predict(label):
                    return fit_cat(a, label[tr], z, seed)
                vals = np.c_[predict(y["belief"]), predict(y["cluster"][:, 0]),
                             predict(y["cluster"][:, 1]), predict(y["risk"])]
                require(np.isfinite(vals).all(), "cat predictions")
                pred[[f"{arm}_{seed}_{k}" for k in SUFFIX]] = vals
            pred.to_parquet(path)
            print(arm, name, flush=True)


def aligned():
    rows = collect(replay_dir=OUT)
    x = np.load(ROOT / "40_u3d/tokens.npy", mmap_mode="r")
    off = np.load(SRC / "offsets.npy")
    rows["blooms"] = np.add.reduceat((x[:, 0] == BLOOM).astype(int), off[:-1])[rows.id]
    return join_cat(rows)


def join_cat(rows, out=OUT, cats=CATS):
    require(rows.index.is_unique and rows.id.is_unique, "duplicate windows")
    for arm in cats:
        cat = pd.concat([pd.read_parquet(out / f"{arm}_{name}.parquet") for name in MAPS],
                        verify_integrity=True)
        np.testing.assert_array_equal(np.sort(cat.index), np.sort(rows.id))
        for k in SUFFIX:
            cat[f"{arm}_ens_{k}"] = cat[[f"{arm}_{s}_{k}" for s in SEEDS]].mean(axis=1)
        rows = rows.join(cat, on="id", validate="1:1")
    return rows


def interval(v):
    ok = v[1:][np.isfinite(v[1:])]
    return [v[0], *np.quantile(ok, [.025, .975]), len(ok)]


def diagnostics(h, e, w, draws, mass, scores):
    """Risk ECE and additive belief CE contributions, for interpretation only."""
    y = h[["A", "B", "other"]].to_numpy()
    y = y / y.sum(1, keepdims=True)
    for arm, metrics in scores.items():
        q = h[arm + "_risk"].to_numpy()
        residual = np.zeros((draws.shape[1], 10))
        np.add.at(residual, (e, np.minimum(9, (q*10).astype(int))), w*(q-h.risk.to_numpy()))
        metrics["risk_ece"] = np.abs(draws @ residual).sum(1) / mass
        for j, label in enumerate(("A", "B", "other")):
            term = -y[:, j] * np.log(h[f"{arm}_p{j}"].to_numpy().clip(1e-15))
            metrics["ce_" + label] = (draws @ np.bincount(e, weights=w*term, minlength=len(residual))) / mass


def summarize(rows, dest=OUT, aux=False, *, models=None, pairs=None):
    if models is None:
        models = ("m3", "m2", "m3_aux_only") if aux else ("m3", "m2", "m3_nodist", *CATS)
    if pairs is None:
        pairs = [("m3", m) for m in models[1:]]
        if aux:
            pairs.append(("m3_aux_only", "m2"))
    events = np.unique(rows.event_id)
    n = len(events)
    require(n == 21 and MAPS[-1] == "de_nuke", "cohort")
    draws = np.vstack([np.ones(n), np.random.default_rng(61473).multinomial(n, np.full(n, 1/n), 10000)])
    stats = []
    groups = dict(all=rows, quiet=rows[rows.quiet])
    if not aux:
        groups.update(killed=rows[~rows.quiet], zero=rows[rows.blooms == 0],
                      few=rows[rows.blooms.between(1, 2)], many=rows[rows.blooms >= 3])
    for part, g in groups.items():
        full = part in ("all", "quiet")
        active = models if full else models[:3]
        seeds = (*SEEDS, "ens") if full else ("ens",)
        arms = [f"{a}_{s}" for a in active for s in seeds]
        bymap, sizes, rates = [], [], []
        for name in MAPS:
            h = g[g.map_name == name]
            sizes.append(len(h))
            e = np.searchsorted(events, h.event_id)
            w = 1 / h.groupby("match_id").match_id.transform("size").to_numpy()
            mass = draws @ np.bincount(e, weights=w, minlength=n)
            rates.append((draws @ np.bincount(e, weights=w*h.risk, minlength=n)) / mass)
            bymap.append(evaluate(h, events, draws, arms))
            diagnostics(h, e, w, draws, mass, bymap[-1])
        scopes = [("6", slice(None)), ("5", slice(5)), *((m, [i]) for i, m in enumerate(MAPS))]
        def record(arm, seed, metric, values):
            for scope, idx in scopes:
                stats.append([part, scope, np.sum(np.array(sizes)[idx]), arm, seed, metric,
                              *interval(values[idx].mean(0))])
        record("observed", "data", "rate", np.stack(rates))
        for metric in bymap[0][arms[0]]:
            scores = {(a, s): np.stack([d[f"{a}_{s}"][metric] for d in bymap])
                      for a in active for s in seeds}
            if full:
                for a in active:
                    scores[a, "mean"] = np.mean([scores[a, s] for s in SEEDS], axis=0)
            for (a, s), values in scores.items():
                record(a, s, metric, values)
                for left, right in pairs:
                    if a == left and right in active:
                        record(left+"-"+right, s, metric, values-scores[right, s])
        print(part, sizes, flush=True)
    result = pd.DataFrame(stats, columns="part scope n arm seed metric estimate lo hi valid".split())
    primary = result.part.isin(["all", "quiet"]) & result.scope.isin(["5", "6"])
    require(result.loc[primary, "valid"].min() >= 9500, "primary draws")
    # Sparse exploratory slices can lose a class in event resamples.
    sparse = result.valid < 9500
    print("Insufficient support (CI suppressed):", result.loc[sparse, ["part","scope","metric","valid"]].drop_duplicates())
    result.loc[sparse, ["lo", "hi"]] = np.nan
    result.to_csv(dest / "scores.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        fit()
        summarize(aligned())
