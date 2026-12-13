"""Summarize paired P3 diagnostics. Preserve denominators and undefined ARI."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(rows):
    result = {}
    for family, drop in sorted({(x["family"], x["drop"]) for x in rows}):
        group = [x for x in rows if (x["family"],x["drop"]) == (family,drop)]
        runs = [r for x in group for r in x["rows"]]
        if len(group)!=6 or len(runs)!=18:
            raise ValueError("incomplete matrix")
        probes = {k:{metric:mean(r["probes"][k][metric] for r in runs)
                     for metric in p if metric not in ("n","unique_plurality")}
                  for k,p in runs[0]["probes"].items()}
        modes = {}
        for mode in runs[0]["modes"]:
            m = [r["modes"][mode] for r in runs]
            cross = [v["ari"] for x in group for v in x["cross"][mode] if v["ari"] is not None]
            modes[mode] = dict(mean_k=mean(v["k"] for v in m),
                               silhouette=mean(v["silhouette"] for v in m),
                               accepted=sum(v["accepted"] for v in m),
                               change=[sum(v["changes_vs_full"][j] for v in m) for j in range(2)],
                               vs_full={k:sum(v["vs_full"][k] for v in m)
                                        for k in ("both","first","second","neither")},
                               mean_ari=mean(cross) if cross else None, ari_pairs=len(cross))
        result[f"{family}_{drop}"] = dict(probes=probes,modes=modes,
            matched=sum(x["matched"] for x in group)*3, total=sum(sum(x["coverage"]["queries"]) for x in group)*3)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.input.read_bytes())
    with args.output.open("x") as stream:
        json.dump(dict(summary=summarize(rows), folds=rows), stream, indent=2, allow_nan=False)
