"""Secondary diagnostics from fixed training histories. Never change model selection."""
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import mean


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def at_budget(history, windows, batch, budget):
    """Use the last observed epoch at or below budget, with no interpolation."""
    steps = ceil(windows / batch)
    epochs = budget // steps
    if not 1 <= epochs <= len(history) or history[epochs - 1][0] != epochs:
        raise ValueError("unobserved epoch")
    return dict(epoch=epochs, updates=epochs * steps, unused=budget - epochs * steps,
                validation=history[epochs - 1][2])


def diagnose(report, directory, plan):
    if checksum(directory / "summary.json") != report["summary_sha256"]:
        raise ValueError("summary mismatch")
    summary = json.loads((directory / "summary.json").read_bytes())
    first = plan["percent"][0]
    base = {(r["fold"], r["seed"]): ceil(r["windows"] / plan["batch"]) * plan["epochs"]
            for r in report["records"] if r["percent"] == first}
    diagnostics = {}
    for pct in plan["percent"]:
        level = report["levels"][str(pct)]
        records = [r for r in report["records"] if r["percent"] == pct]
        if len(records) != len(base) or len(base) != 18:
            raise ValueError("pair count")
        gaps = {k: m["test"]["gap"] for k, m in level["maps"].items()}
        loo = {k: mean(v for other, v in gaps.items() if other != k) for k in gaps}
        matched = []
        for r in records:
            budget = base[r["fold"], r["seed"]]
            item = dict(fold=r["fold"], seed=r["seed"], budget=budget)
            for family in plan["families"]:
                name = f"{r['fold']}_{pct}_{r['seed']}_{family}"
                result = json.loads((directory / name / "result.json").read_bytes())
                history = result.pop("history")
                if result != summary[name] or result["train_windows"] != r["windows"]:
                    raise ValueError(name)
                item[family] = at_budget(history, r["windows"], plan["batch"], budget)
            matched.append(item)
        diagnostics[pct] = dict(
            leave_one_map_out=loo,
            steps_per_100_epochs=mean(ceil(r["windows"] / plan["batch"]) * plan["epochs"] for r in records),
            mean_matched_steps=mean(m["graph"]["updates"] for m in matched),
            max_unused_fraction=max(m["graph"]["unused"] / m["budget"] for m in matched),
            matched_validation={f: mean(m[f]["validation"] for m in matched) for f in plan["families"]},
            observations=matched)
    return dict(scope="Post hoc. Last whole source validation epoch within the 5% update budget per fold and seed. "
                      "Varying unused steps. No target reselection, no claim of equal compute.",
                levels=diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = Path("datasets/selections/ct_v2_scale.json")
    receipt = json.loads(args.report.read_bytes())
    if receipt["protocol_sha256"] != checksum(config) or receipt["replays"] != 180:
        raise ValueError("expected a complete replay with locked plan")
    result = diagnose(receipt, args.folder, json.loads(config.read_bytes()))
    result["report_sha256"] = checksum(args.report)
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
