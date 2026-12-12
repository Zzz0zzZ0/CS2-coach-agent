"""Check the paired S-Tier learning curves. Partial mode never writes a final receipt."""
import argparse
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.run_ct_v2_scale import (
    BUDGET, CFG, DATA, PLAN, ROOT, ScaleModel, check, components, digest, load_data, read,
    subset, torch, v1,
)

PARTS = ("survival", "region", "distance")
METRICS = ("test", "validation", *PARTS)


def check_fit(result, fold, train, ids, arrays):
    history = np.asarray(result["history"], dtype=float)
    check(history.shape == (CFG["epochs"], 3) and np.isfinite(history).all(), "epoch history")
    np.testing.assert_array_equal(history[:, 0], np.arange(1, CFG["epochs"] + 1))
    best = np.argmin(history[:, 2])
    check(result["epoch"] == best + 1 and result["validation"] == history[best, 2], "selection")
    check(result["train_windows"] == len(train) and result["train_series"] == len(set(ids[train])),
          "training counts")
    np.testing.assert_array_equal(arrays["train"], train)
    np.testing.assert_array_equal(arrays["indices"], fold["test"])
    parts = arrays["parts"]
    check(parts.shape == (len(fold["test"]), 3) and parts.dtype == np.float32 and
          np.isfinite(parts).all() and (parts >= 0).all(), "component table")
    # Independently aggregate in series order, without using the runner's weights().
    _, group, counts = np.unique(ids[fold["test"]], return_inverse=True, return_counts=True)

    def equal_series(x):
        return float(np.mean(np.bincount(group, weights=x) / counts))

    score = equal_series(parts.mean(1))
    np.testing.assert_allclose(score, result["test"], atol=1e-10, rtol=0)
    values = {name: equal_series(parts[:, j]) / 3 for j, name in enumerate(PARTS)}
    np.testing.assert_allclose(sum(values.values()), score, atol=1e-7, rtol=0)
    return dict(test=score, validation=result["validation"], **values)


@torch.no_grad()
def replay(folder, family, fold, result, data, ids, expected):
    from scripts.run_ct_v2_scale import weights

    model = ScaleModel(family).cuda().eval()
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True, map_location="cpu"))
    check(sum(p.numel() for p in model.parameters()) == result["parameters"], "parameter count")
    for part in ("validation", "test"):
        indices = fold[part]
        rows = []
        for ix in torch.as_tensor(indices, device="cuda").split(CFG["batch"]):
            rows.append(components(model, {key: val[ix] for key, val in data.items()})[0])
        values = torch.cat(rows).cpu().numpy()
        if part == "test":
            np.testing.assert_array_equal(values, expected)
        else:
            score = weights(ids[indices]) @ values.mean(1)
            np.testing.assert_allclose(score, result["validation"], atol=1e-10, rtol=0)


def paired(rows):
    out = {}
    for key in METRICS:
        graph, mlp = (mean(row[family][key] for row in rows) for family in CFG["families"])
        out[key] = dict(graph=graph, mlp=mlp, gap=graph - mlp)
    return out


def aggregate(rows, folds):
    grid = Counter(product(folds, CFG["seeds"]))
    check(Counter((r["fold"], r["seed"]) for r in rows) == grid, "unbalanced pairs")
    by_map = {f: paired([r for r in rows if r["fold"] == f]) for f in folds}
    by_seed = {s: paired([r for r in rows if r["seed"] == s]) for s in CFG["seeds"]}
    # A rectangular map x seed grid permits the same mean in either order.
    metrics = paired(rows)
    return dict(metrics=metrics, maps=by_map, seeds=by_seed,
                graph_lower_maps=sum(x["test"]["gap"] < 0 for x in by_map.values()),
                train_windows_mean=mean(r["windows"] for r in rows),
                train_series_mean=mean(r["series"] for r in rows))


def audit(folder, partial=False):
    config = read(folder / "config.json")
    budget = read(BUDGET)
    check(config == {**budget["pilot_config"], "pilot": False, "budget": digest(BUDGET)}, "run config")
    check(config["plan"] == digest(PLAN) and config["code"] == digest("scripts/run_ct_v2_scale.py")
          and config["base"] == digest(Path(v1.__file__)), "protocol or code changed")
    check(digest(DATA / "report.json") == CFG["source_sha256"], "intake receipt")
    for name, sha in read(DATA / "report.json")["files"].items():
        check(digest(DATA / name) == sha, name)
    with (DATA / "index.csv").open() as stream:
        ids = np.array([r["match_id"] for r in csv.DictReader(stream)])
    splits = read(DATA / "folds.json")
    folds = {f["name"]: f for f in splits}
    grid = list(product(CFG["percent"], folds, CFG["seeds"]))
    jobs = [f"{name}_{pct}_{seed}_{family}" for pct, name, seed in grid for family in CFG["families"]]
    summary = read(folder / "summary.json")
    check(len(jobs) == budget["planned"] and list(summary) == jobs[:len(summary)], "missing or extra jobs")
    if not partial:
        status = read(folder / "status.json")
        check(len(summary) == status["completed"] == status["planned"] == len(jobs), "not finished")
        check(config["gpu"] == torch.cuda.get_device_name() and config["torch"] == str(torch.__version__)
              and config["numpy"] == np.__version__, "replay environment")
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.35)
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        torch.backends.cudnn.rnn.fp32_precision = "tf32"
        data, _, _ = load_data()

    previous, rows, levels = {}, [], {}
    for pct, name, seed in grid:
        fold = folds[name]
        train = subset(fold, ids, seed, pct)
        check(previous.get((name, seed), set()) < set(train), "non-nested training windows")
        previous[name, seed] = set(train)
        row = dict(percent=pct, fold=name, seed=seed, windows=len(train), series=len(set(ids[train])))
        for family in CFG["families"]:
            job = f"{name}_{pct}_{seed}_{family}"
            if job not in summary:
                continue
            sub = folder / job
            result = read(sub / "result.json")
            check(summary[job] == {k: v for k, v in result.items() if k != "history"}, job)
            check(result["checkpoint"] == digest(sub / "best.pt") and
                  result["evaluation"] == digest(sub / "evaluation.npz"), job)
            with np.load(sub / "evaluation.npz") as arrays:
                scores = check_fit(result, fold, train, ids, arrays)
                if not partial:
                    replay(sub, family, fold, result, data, ids, arrays["parts"])
            row[family] = dict(**scores, selected_epoch=result["epoch"], seconds=result["seconds"])
        if all(family in row for family in CFG["families"]):
            rows.append(row)

    for pct in CFG["percent"]:
        group = [r for r in rows if r["percent"] == pct]
        if len(group) == len(folds) * len(CFG["seeds"]):
            levels[pct] = aggregate(group, folds)
    report = dict(scope=CFG["role"], protocol_sha256=config["plan"], budget_sha256=config["budget"],
                  fits=len(summary), pairs=len(rows), replays=0 if partial else len(summary),
                  units="graph minus MLP. Contributions divided by three. Equal series within map, equal maps and seeds.",
                  levels=levels, records=rows)
    if not partial:
        report.update(summary_sha256=digest(folder / "summary.json"), seconds=status["seconds"],
                      max_reserved_mib=max(r["reserved_mib"] for r in summary.values()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--partial", action="store_true")
    mode.add_argument("--output", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    result = audit(args.folder.resolve(), args.partial)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(result["fits"], "fits,", result["pairs"], "pairs,", result["replays"], "GPU replays")
    for pct, level in result["levels"].items():
        print(pct, level["metrics"]["test"], level["graph_lower_maps"], "maps with lower graph loss")
