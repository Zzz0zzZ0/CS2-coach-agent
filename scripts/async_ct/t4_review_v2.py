"""Local CPU replay, alignment and 10,000-cluster paired evaluation for 40s prox_v2 T4 matrix."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import MAPS, require, sha
from .ladder_stats import evaluate
from .t4_bundle_v2 import CONFIG, MODELS, OUT, ROOT, train, unpack

SEEDS = (0, 1, 42)
PAIRS = (
    ("m3", "m2"),
    ("m3", "m3_nodist"),
    ("m2", "m1"),
    ("m3", "tok_only"),
    ("m3", "cat_local"),
    ("m3", "tok_plus"),
    ("m3_nodist", "m2"),
    ("m1", "tok_only"),
)
SUFFIX = ("p0", "p1", "p2", "two0", "two1", "risk")


def import_results(paths, folder_root=OUT, models=MODELS):
    expected_names = {f"f{i}_{m}_{s}.zip" for i in range(6) for m in models for s in SEEDS}
    folder = folder_root / "returns"
    folder.mkdir(exist_ok=True)
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            require(archive.testzip() is None, f"damaged archive {path}")
            for name in archive.namelist():
                require(name in expected_names, f"unexpected member {name}")
                item = folder / name
                data = archive.read(name)
                if item.exists():
                    require(item.read_bytes() == data, f"different receipt {name}")
                else:
                    with item.open("xb") as dest:
                        dest.write(data)
    present = {p.name for p in folder.glob("*.zip")}
    require(present == expected_names, f"missing runs: {sorted(expected_names - present)}")


def collect(folder_root=OUT, models=MODELS, replay_dir=OUT, replay_name="replay.csv", t=40):
    digest = sha(folder_root / "data.zip")
    x, off, folds, sup = unpack(folder_root / "data.zip", digest, {40: 56517, 55: 46776}[t])
    meta = pd.read_parquet(ROOT / str(t) / "meta.parquet")
    rows = meta[meta.year.eq(2025)].copy()
    cols = ["A", "B", "other"]
    rows[cols] = sup["counts"][rows.index]
    rows["risk"] = sup["risk"][rows.index]
    rows["id"] = rows.index
    rows = rows.set_index("rid").sort_index()
    legacy = (("cat_tokens", ("tok_only", "tok_plus")), ("cat", ("local",)))
    for folder, arms in (legacy if t == 40 else ()):
        f = pd.read_parquet(ROOT / folder / "pred40.parquet")
        f = f[f.year.eq(2025)].set_index("rid").sort_index()
        pd.testing.assert_frame_equal(
            rows[cols + ["risk", "quiet", "event_id", "match_id", "map_name"]],
            f[cols + ["risk", "quiet", "event_id", "match_id", "map_name"]],
        )
        for a in arms:
            for k in SUFFIX:
                rows[("cat_local" if a == "local" else a) + "_" + k] = f[a + "_" + k]

    receipts, predictions = [], {}
    for m in models:
        ensemble = []
        for s in SEEDS:
            values = np.full((len(meta), 6), np.nan)
            for i, fold in enumerate(folds):
                key = f"f{i}_{m}_{s}"
                with zipfile.ZipFile(folder_root / "returns" / (key + ".zip")) as z:
                    require(sorted(z.namelist()) == ["heads.pt", "pred.npz", "receipt.json"], key)
                    rec = json.loads(z.read("receipt.json"))
                    require(
                        (rec["seed"], rec["model"], rec["fold"], rec["config"], rec["digest"])
                        == (s, m, i, CONFIG, digest)
                        and "T4" in rec["device"],
                        key,
                    )
                    pred = np.load(io.BytesIO(z.read("pred.npz")))
                    ids = pred["ids"]
                    np.testing.assert_array_equal(ids, fold["development"])
                    values[ids] = np.c_[pred["b"], pred["c"], pred["r"]]
                    heads = torch.load(io.BytesIO(z.read("heads.pt")), map_location="cpu", weights_only=True)
                    for task in (("belief", "risk") if m in ("m1", "m2") else ("joint",)):
                        h = rec[task]
                        metric = dict(belief="belief_ce", risk="risk_loss", joint="joint_loss")[task]
                        require(
                            len(h["history"]) == 20
                            and h["best_epoch"] == min(h["history"], key=lambda a: a[metric])["epoch"],
                            key,
                        )
                        model = train.build_model(m, 96, 3, 4, 0.1, encoding="prox_v2")
                        model.load_state_dict(heads[task])
                        b, c, r = train.predict_indices(model, x, off, ids[:16], 16, torch.device("cpu"))
                        sl = {"belief": slice(0, 5), "risk": slice(5, 6), "joint": slice(None)}[task]
                        err = abs(np.c_[b, c, r][:, sl] - values[ids[:16], sl]).max()
                        require(err < 1e-4, "CPU replay " + key)
                        receipts.append([key, task, h["params"], h["best_epoch"], err, rec["seconds"], rec["peak_mb"]])
            v = values[rows.id]
            require(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all(), m)
            ensemble.append(v)
            for j, k in enumerate(SUFFIX):
                predictions[f"{m}_{s}_{k}"] = v[:, j]
        for j, k in enumerate(SUFFIX):
            predictions[f"{m}_ens_{k}"] = np.mean(ensemble, axis=0)[:, j]
    pd.DataFrame(receipts, columns="run task params epoch error run_seconds peak_mb".split()).to_csv(
        replay_dir / replay_name, index=False
    )
    return pd.concat([rows, pd.DataFrame(predictions, index=rows.index)], axis=1)


def stats(rows):
    metrics, pairs = [], []
    arms = ("tok_only", "tok_plus", "cat_local") + tuple(f"{m}_{s}" for m in MODELS for s in (*SEEDS, "ens"))
    for part, g in (("all", rows), ("quiet", rows[rows.quiet])):
        events = np.unique(g.event_id)
        n = len(events)
        draws = np.vstack([np.ones(n), np.random.default_rng(61473).multinomial(n, np.full(n, 1 / n), 10000)])
        bymap = [evaluate(g[g.map_name == name], events, draws, arms) for name in MAPS]
        for k in bymap[0]["tok_only"]:
            scores = {a: np.stack([v[a][k] for v in bymap]) for a in arms}
            for m in MODELS:
                scores[m + "_mean"] = np.mean([scores[f"{m}_{s}"] for s in SEEDS], axis=0)
            for a, v in scores.items():
                seed_scores = [scores[a[:-4] + str(s)] for s in SEEDS] if a.endswith("_mean") else [v]
                for num in (6, 5):
                    sample = [u[:num, 0].mean() for u in seed_scores]
                    metrics.append([part, num, a, k, v[:num, 0].mean(), min(sample), max(sample), *v[:, 0]])
            for a, b in PAIRS:
                for s in (*SEEDS, "mean", "ens"):
                    diff = scores[f"{a}_{s}"] - scores[f"{b}_{s}" if b in MODELS else b]
                    for num in (6, 5):
                        d = diff[:num].mean(0)
                        ok = d[1:][np.isfinite(d[1:])]
                        require(len(ok) >= 9500, "bootstrap")
                        pairs.append([part, num, a + "-" + b, s, k, d[0], *np.quantile(ok, [0.025, 0.975]), len(ok)])
    pd.DataFrame(metrics, columns="part maps arm metric score minimum maximum".split() + list(MAPS)).to_csv(
        OUT / "metrics.csv", index=False
    )
    pd.DataFrame(pairs, columns="part maps pair seed metric delta lo hi valid".split()).to_csv(
        OUT / "paired.csv", index=False
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        import_results([Path(p) for p in sys.argv[1:]])
    with threadpool_limits(1):
        stats(collect())
