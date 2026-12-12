"""Read-only checks of secondary evidence. No new judgments or model selection."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from statistics import mean

import numpy as np
from sklearn.metrics import adjusted_rand_score

from scripts.audit_ct_frozen import BASE, ROOT, check, digest, read


def cells(claim):
    tex = ROOT / "docs/paper/manuscript/supplement.tex"
    line, = [s for s in tex.read_text(encoding="utf-8").splitlines() if f"[claim:C{claim}]" in s]
    return [v.strip() for v in line.split("\\\\")[0].split("&")[1:]]


def report(name):
    return read(f"datasets/evaluation/ct_{name}.json")


def context():
    counts, ids = [], None
    for suffix in ("", "_v2", "_v3"):
        path = BASE / f"ct_independent_context{suffix}/context.json"
        if suffix == "_v3":
            check(digest(path) == report("independent_context_v3_report")["context_sha256"], path)
        rows = read(path)
        keys = [r["id"] for r in rows]
        check(len(set(keys)) == len(rows) == 246 and (ids is None or keys == ids), suffix)
        ids = keys
        missing = []
        for row in rows:
            check([s["second"] for s in row["snapshots"]] == [10, 12, 15, 18, 20], row["id"])
            unknown = [s["second"] for s in row["snapshots"]
                       if None in s["utility"]["recorded_ct_throws"].values()]
            if unknown:
                missing.append((row["map"], row["id"].split(":")[1], unknown))
        counts.append(len(rows) - len(missing))
    check(counts == [166, 226, 245] and missing == [("de_inferno", "20", [12, 15, 18, 20])], missing)
    return counts, rows


def separation():
    """Independent block sums via the centroid variance identity."""
    folds = {f["name"]: f for f in read(BASE / "ct_grouped_confirmation_v7/folds.json")}
    shares = []
    for r in report("context_pattern_report")["models"]:
        if r["task"] != "G4" or r["variant"] != "graph_gru+context":
            continue
        path = BASE / "ct_context_patterns" / r["output_file"]
        check(digest(path) == r["output_sha256"], path)
        with np.load(ROOT / path) as data:
            fold = folds[r["fold"]]
            np.testing.assert_array_equal(data["source_indices"], fold["train"])
            np.testing.assert_array_equal(data["query_indices"], fold["test"])
            centers = data["centers"].astype(float)
            check(centers.shape == (r["k"], 101), path)
            sums = np.add.reduceat(centers.var(axis=0), [0, 64, 69, 71])
            shares.append(sums / sums.sum())
    check(len(shares) == 18, "G4 centroid count")
    expected = report("context_dominance_report")["summary"]["G4"]["graph_gru+context"]
    names = ("state", "equipment", "score", "utility")
    actual = np.mean(shares, axis=0)
    np.testing.assert_allclose(actual, [expected["mean_centroid_separation_shares"][k] for k in names],
                               atol=1e-12, rtol=0)
    return dict(shares=dict(zip(names, actual)), equipment_largest=sum(int(s.argmax() == 1) for s in shares))


def rankings(rows):
    evidence = report("independent_retrieval_report_v3")
    folds = {f["name"]: f["train"] for f in read(BASE / "ct_grouped_confirmation_v7/folds.json")}
    changed, valid = Counter(), Counter()
    for entry in evidence["entries"]:
        file = entry["file"]
        path = BASE / "ct_independent_retrieval_v3" / file
        check(digest(path) == evidence["artifacts_sha256"][file], file)
        with np.load(ROOT / path) as data:
            train = folds["G4__" + entry["map"]]
            np.testing.assert_array_equal(data["source_indices"], train)
            np.testing.assert_array_equal(data["query_indices"],
                                          [i for i, r in enumerate(rows) if r["map"] == entry["map"]])
            ranks = data["candidate_indices"]
            check(np.isin(ranks, [-1, *train]).all() and (ranks[:, :, 1] == -1).all(), file)
            np.testing.assert_array_equal(ranks[:, :, 0], ranks[:, :, 2])
            if entry["method"] == "context_only":
                continue
            first = ranks[:, :, 0, 0]
            policies = data["policies"].tolist()
            base = first[policies.index("base")]
            for key, values in zip(policies, first, strict=True):
                mask = (base >= 0) & (values >= 0)
                valid[key] += int(mask.sum())
                changed[key] += int((values[mask] != base[mask]).sum())
    check(set(valid) == set(evidence["summary"]), "policy coverage")
    for key, row in evidence["summary"].items():
        check((valid[key], changed[key]) == (row["eligible_top1_records"], row["top1_changed_records"]), key)
    for claim, key in enumerate(("base", "ct_equipment", "public_score", "ct_utility",
                                 "own_context_025", "own_context_050", "own_context_075"), 193):
        n, fraction = cells(claim)
        check(valid[key] == int(n) * 20 and fraction == f"{changed[key]}/{valid[key]}", key)
    return {k: [changed[k], valid[k]] for k in valid}


def patterns(rows):
    source = report("independent_context_pattern_report_v3")
    variant = "graph_gru+context"
    groups = defaultdict(dict)
    for row in source["models"]:
        if row["variant"] not in (variant, "context_only"):
            continue
        file = "G4__{map}__{variant}_{seed}.npz".format(**row)
        path = BASE / "ct_independent_context_patterns_v3" / file
        check(digest(path) == source["artifacts_sha256"][file], file)
        with np.load(ROOT / path) as data:
            np.testing.assert_array_equal(data["query_indices"],
                                          [i for i, r in enumerate(rows) if r["map"] == row["map"]])
            check(not np.any(data["accepted"] & ~data["context_known"]), file)
            groups[row["map"]][row["seed"]] = (data["query_indices"], data["accepted"], data["cluster"])
    support = Counter()
    seeds, controls = [], []
    for name, models in groups.items():
        check(set(models) == {None, 0, 1, 42}, name)
        for left, right in combinations(models, 2):
            i, a, x = models[left]
            j, b, y = models[right]
            np.testing.assert_array_equal(i, j)
            common = a & b
            check(len(set(x[common])) >= 2 and len(set(y[common])) >= 2, name)
            value = float(adjusted_rand_score(x[common], y[common]))
            if None in (left, right):
                model, control = (a, b) if right is None else (b, a)
                support.update(both=int(common.sum()), graph_only=int((model & ~control).sum()),
                               context_only=int((control & ~model).sum()), neither=int((~a & ~b).sum()))
                controls.append(value)
            else:
                seeds.append(value)
    summary = source["summary"][variant]
    check(len(seeds) == len(controls) == 18 and sum(support.values()) == 738, support)
    np.testing.assert_allclose([mean(seeds), mean(controls)],
                               [summary["mean_seed_ARI"], summary["mean_ARI_vs_context_only"]], atol=1e-12, rtol=0)
    return dict(acceptance=support, seed_ari=mean(seeds), context_ari=mean(controls))


def pools():
    evidence = report("existing_pool_replay_report")
    def key(row):
        return tuple(row[k] for k in ("subset", "field", "method", "policy"))

    groups = defaultdict(dict)
    for r in evidence["per_query"]:
        group = groups[key(r)]
        check(r["query_id"] not in group, key(r))
        group[r["query_id"]] = r
    counts = {}
    for r in evidence["summary"]:
        group = groups[key(r)]
        size = (len(group), sum(q["rated_candidates"] for q in group.values()))
        field = r["subset"] + "/" + r["field"]
        check(len(group) == r["queries"] and counts.setdefault(field, size) == size, field)
        for component, metric in (("ndcg5_within_rated_pool", "macro_query_ndcg5"),
                                  ("expected_uniform_random_ndcg5", "macro_expected_uniform_random_ndcg5")):
            check(abs(mean(q[component] for q in group.values()) - r[metric]) < 1e-12, key(r))
    check(len(groups) == len(evidence["summary"]), "summary coverage")
    methods = [("graph_gru", "base"), ("mlp_gru", "base"),
               ("graph_gru", "own_context_050"), ("mlp_gru", "own_context_050"),
               ("statistics_sequence", "base"), ("full_input_matching", "base"),
               ("context_only", "context_only"), ("graph_gru", "base")]
    for claim, (method, policy) in enumerate(methods, 160):
        metric = "expected_uniform_random_ndcg5" if claim == 167 else "ndcg5_within_rated_pool"
        values = []
        for subset in ("protocol_complete_numeric", "all_numeric"):
            for field in ("tactical", "structural"):
                group = groups[subset, field, method, policy]
                values.append(format(mean(row[metric] for row in group.values()), ".4f"))
        check(values == cells(claim), (claim, values, cells(claim)))
    return dict(counts=counts, cells=len(groups), rows=len(evidence["per_query"]))


if __name__ == "__main__":
    coverage, rows = context()
    print(json.dumps(dict(coverage=coverage, separation=separation(), turnover=rankings(rows),
                          patterns=patterns(rows), pools=pools()), indent=2))
