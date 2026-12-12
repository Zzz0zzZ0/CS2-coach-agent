"""Choose one P1 candidate per family from paired source validation losses only."""
import argparse
from math import isfinite
from pathlib import Path
from statistics import mean

from scripts.audit_ct_v2_p0 import MODELS, SEEDS, check, digest, read, write
from scripts.summarize_ct_v2_counts import VARIANTS

BASE_PARAMS = {"graph_gru": 161685, "mlp_gru": 138957}


def choose(pairs, folds):
    check(set(pairs) == set(VARIANTS), "incomplete candidate set")
    grid = {(f, m, s) for f in folds for m in MODELS for s in SEEDS}
    check(len(grid) == 36, "fold count")
    values = {}
    for variant, rows in pairs.items():
        records = {(r["fold"], r["family"], r["seed"]): r for r in rows}
        check(len(rows) == len(grid) and set(records) == grid, "incomplete or duplicate pairs")
        base = {k: r["a0_val"] for k, r in records.items()}
        check(values.setdefault("a0", base) == base, "inconsistent A0 validation")
        values[variant] = {k: r[variant + "_val"] for k, r in records.items()}
    check(all(isfinite(x) and x >= 0 for v in values.values() for x in v.values()), "invalid loss")
    results = {}
    for model in MODELS:
        scores = {}
        for key, cells in values.items():
            maps = {f: mean(cells[f, model, s] for s in SEEDS) for f in folds}
            scores[key] = dict(validation=mean(maps.values()), folds=maps,
                               parameters=BASE_PARAMS[model] + VARIANTS.get(key, ("", 0))[1])
        minimum = min((r["validation"], r["parameters"]) for r in scores.values())
        best = [k for k, r in scores.items() if (r["validation"], r["parameters"]) == minimum]
        results[model] = dict(best=best, scores=scores)
    return results


def selection():
    pairs, hashes = {}, {}
    reference = read("datasets/selections/ct_v2_a1.json")["folds"]
    for variant in VARIANTS:
        protocol = Path(f"datasets/selections/ct_v2_{variant}.json")
        path = Path(f"datasets/evaluation/ct_v2_{variant}.json")
        report = read(path)
        check(digest(protocol) == report["protocol_sha256"] and read(protocol)["folds"] == reference,
              "incompatible protocol")
        hashes[variant] = digest(path)
        pairs[variant] = report["pairs"]
    return dict(rule="Minimum mean source validation loss by family, ties by fewer parameters. "
                     "Retain unresolved ties. Development only, before P2 controls.",
                files=hashes, families=choose(pairs, reference))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output, selection())
