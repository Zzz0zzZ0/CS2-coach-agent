"""Recompute both probe splits without rewriting either historical P3 report."""
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scripts.analyze_ct_p3 import analyze, read
from scripts.report_ct_p3 import summarize


def report(cloud=None):
    rows = analyze(cloud)
    old = read("datasets/evaluation/ct_v2_p3_" + ("cloud" if cloud else "frozen") + ".json")
    result = {}
    for split, field in (("va", "probes"), ("te", "probes_te")):
        data = [dict(g, rows=[dict(r, probes=r[field]) for r in g["rows"]]) for g in rows]
        result[split] = {k:v["probes"] for k,v in summarize(data).items()}
        if split == "va":
            for k, targets in result[split].items():
                for target, metrics in targets.items():
                    for metric, value in metrics.items():
                        np.testing.assert_allclose(value, old["summary"][k]["probes"][target][metric],
                                                   rtol=1e-6, atol=1e-8)
    result["folds"] = [dict(fold=g["fold"], family=g["family"], drop=g["drop"],
                            seed=r["seed"], va=r["probes"], te=r["probes_te"])
                       for g in rows for r in g["rows"]]
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        output = dict(cloud=report(Path("output/tagnet/ct_v2/p3_cloud01/replayed")), frozen=report())
    with open("datasets/evaluation/ct_v2_p3_splits.json", "x") as stream:
        json.dump(output, stream, allow_nan=False, indent=2)
