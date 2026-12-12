"""Check all paired training receipts and optionally replay selected weights."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from scripts import run_ct_v2_fair as run
from scripts.run_ct_v2_fair import CFG, check, read, digest, scale, v1


def verify_schedule(r, budget):
    task = r["task"]
    period, steps = run.thresholds(task, r["training_windows"], False)
    check(steps == r["fixed_steps"] and budget == r["time_budget"], "budget")
    history = r["history"]
    check(all(a["step"] < b["step"] and a["seconds"] < b["seconds"]
              for a, b in zip(history, history[1:])), "history order")
    expected = {"fixed": list(range(period, steps + 1, period))}
    if task == "three":
        expected["early"] = list(range(period, CFG[task]["early"] + 1, period))
    if budget:
        expected["timed"] = []
    check(set(r["selected"]) == set(expected), "arms")
    arms = {}
    for key, wanted in expected.items():
        entries = [x for x in history if key in x["keys"]]
        if key == "timed":
            n = CFG["time_checks"]
            check(len(entries) == n and all(e["seconds"] >= budget * i / n
                                           for i, e in enumerate(entries, 1)), "time checkpoints")
        else:
            check([e["step"] for e in entries] == wanted, "step checkpoints")
        best = min(entries, key=lambda x: x["val"])
        check(all(best[k] == r["selected"][key][k] for k in ("step", "val")), "source minimum")
        arms[key] = entries[-1]
    check(arms["fixed"]["seconds"] == r["fixed_seconds"], "training duration")
    return arms


def inputs(task):
    if task == "five":
        _, index = v1.load_inputs(run.DEV, run.FOLDS)
        return np.array([x["series"] for x in index]), [
            f for f in read(run.FOLDS / "folds.json") if f["task"] == "G4"]
    with (scale.DATA / "index.csv").open() as stream:
        ids = np.array([x["match_id"] for x in csv.DictReader(stream)])
    return ids, read(scale.DATA / "folds.json")


def summarize(rows):
    cells = defaultdict(lambda: defaultdict(list))
    for row in rows:
        cells[row["task"], row["percent"], row["arm"]][row["family"]].append(row)
    report = {}
    for (task, pct, arm), models in cells.items():
        costs, pairs = {}, {}
        for family, values in models.items():
            values.sort(key=lambda x: (x["fold"], x["seed"]))
            check(len(values) == 18, "incomplete condition")
            costs[family] = {k: float(np.mean([v[k] for v in values])) for k in (
                "parameters", "step_ms", "windows_s", "encoder_ms", "allocated_mib", "reserved_mib",
                "seconds", "steps", "selected_step", "val", "test")}
            costs[family]["max_overrun"] = max(v["overrun"] for v in values)
        for family, values in models.items():
            if family == "graph":
                continue
            graph = models["graph"]
            check([(x["fold"], x["seed"]) for x in graph] ==
                  [(x["fold"], x["seed"]) for x in values], "pairing")
            delta = np.array([g["test"] - c["test"] for g, c in zip(graph, values)])
            maps = delta.reshape(6, 3).mean(1)
            parts = np.mean([np.subtract(g["parts"], c["parts"]) for g, c in zip(graph, values)], axis=0)
            names = v1.GROUPS if task == "five" else ("survival", "region", "pairs")
            gap = costs[family]["parameters"]/costs["graph"]["parameters"] - 1
            pairs[family] = dict(parameter_gap=gap, matched=abs(gap) <= CFG["parameter_tolerance"],
                                 delta=float(delta.mean()), relative=float(delta.mean()/costs[family]["test"]),
                                 map_delta=dict(zip([x["fold"] for x in graph[::3]], maps.tolist())),
                                 graph_wins=int((maps < 0).sum()), components=dict(zip(names, parts.tolist())),
                                 time_misses=sum(max(g["overrun"], c["overrun"]) > CFG["time_tolerance"]
                                                 for g, c in zip(graph, values)))
        report[f"{task}_{pct}_{arm}"] = dict(means=costs, graph_minus=pairs)
    return report


def audit(root, partial=False, replay=False):
    budget = read(run.BUDGET)
    env = budget["environment"]
    if replay:
        run.configure()
        check(run.environment() == env, "runtime drift")
    for path, expected in env["inputs"].items():
        check(digest(path) == expected, path)
    check(read(root / "config.json") == dict(env, budget=digest(run.BUDGET)), "config")
    summary = read(root / "summary.json")
    rows, seen = [], set()
    for task in run.TASKS:
        if replay:
            data, ids, folds = run.load(task)
        else:
            ids, folds = inputs(task)
        orders = {}
        for fold, pct, seed, family in run.grid(task, folds, False):
            name = f"{task}_{fold['name']}_{pct}_{seed}_{family}"
            if partial and name not in summary:
                continue
            folder = root / name
            r = read(folder / "result.json")
            check({k: v for k, v in r.items() if k != "history"} == summary[name], name)
            check([r[k] for k in ("task", "fold", "percent", "seed", "family")] ==
                  [task, fold["name"], pct, seed, family], "identity")
            seen.add(name)
            train = scale.subset(fold, ids, seed, pct) if task == "three" else fold["train"]
            check(len(train) == r["training_windows"] and len(set(ids[train])) == r["series"], "source")
            limit = budget["time_seconds"][task] if pct in CFG[task]["time_percent"] else None
            arms = verify_schedule(r, limit)
            group = (fold["name"], pct, seed)
            if group not in orders:
                stream = run.indices(task, train, seed)
                raw = np.concatenate(list(islice(stream, r["fixed_steps"])))
                orders[group] = (sha256(raw.astype("<i8").tobytes()).hexdigest(), len(raw))
            check(orders[group] == (r["order"], r["fixed_windows"]), "sample stream")
            model = run.build(task, family, seed)
            check(sum(p.numel() for p in model.parameters()) == r["parameters"], "parameters")
            if replay:
                model.cuda()
            for key, last in arms.items():
                choice = r["selected"][key]
                pt, file = folder / (key + ".pt"), folder / (key + ".npz")
                check(digest(pt) == choice["sha256"] and digest(file) == choice["evaluation"], name)
                with np.load(file) as archive:
                    parts = archive["parts"]
                    check(np.array_equal(archive["train"], train) and
                          np.array_equal(archive["indices"], fold["test"]), "fold")
                w = scale.weights(ids[fold["test"]])
                check(abs(float(w @ parts.mean(1)) - choice["test"]) < 1e-9, "test score")
                if replay:
                    model.load_state_dict(torch.load(pt, weights_only=True))
                    val, _ = run.evaluate(task, model, data, ids, fold["validation"])
                    _, actual = run.evaluate(task, model, data, ids, fold["test"])
                    check(abs(val - choice["val"]) < 1e-6, "validation replay")
                    np.testing.assert_allclose(actual, parts, rtol=1e-5, atol=1e-6)
                rows.append(dict(task=task, fold=fold["name"], percent=pct, family=family, seed=seed,
                                 arm=key, val=choice["val"], test=choice["test"], parts=(w @ parts).tolist(),
                                 selected_step=choice["step"], steps=last["step"], seconds=last["seconds"],
                                 overrun=last["seconds"]/limit-1 if key == "timed" else 0.,
                                 step_ms=1000*last["seconds"]/last["step"], windows_s=last["windows"]/last["seconds"],
                                 **{k: r[k] for k in ("parameters", "encoder_ms", "allocated_mib", "reserved_mib")}))
            if replay and len(seen) % 10 == 0:
                print(len(seen), len(rows), flush=True)
        if replay:
            del data
    check(seen == set(summary), "unexpected jobs")
    if not partial:
        check(len(rows) == 648 and len(seen) == budget["planned"], "coverage")
    return dict(jobs=len(seen), selections=len(rows), replay=replay, partial=partial,
                budget=digest(run.BUDGET), results={} if partial else summarize(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    result = audit(args.root, args.partial, args.replay)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False)
    print(result["jobs"], result["selections"])
