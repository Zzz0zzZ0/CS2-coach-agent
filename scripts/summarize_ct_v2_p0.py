"""Aggregate the isolated CUDA diagnostic without changing the V1 endpoint."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.audit_ct_series import audit as series_audit
from scripts.audit_ct_v2_p0 import (CFG, GROUPS, INPUT, MODELS, PLAN, REPORT, RESULT, ROOT, SEEDS,
                                    check, digest, read, verify_components, verify_grid, write)
from scripts.evaluate_ct_independent_confirmation import confirmation_interval


def strata(delta, dead):
    """delta is window x component, averaged over seeds and divided by seven."""
    result = {}
    for key, keep in zip(CFG["strata"], (~dead, dead)):
        result[key] = dict(windows=int(keep.sum()),
                           conditional=delta[keep].mean(0).tolist() if keep.any() else None,
                           weighted=(delta[keep].sum(0) / len(dead)).tolist())
    return result


def diagnostic(a, keep):
    y, logits, bce = (a[k][keep] for k in ("alive", "logits", "cells"))
    pred = logits >= CFG["threshold_logit"]
    return dict(live=int(y.sum()), dead=int((~y).sum()),
                false_death=int((y & ~pred).sum()), missed_death=int((~y & pred).sum()),
                count_mae=float(np.abs(pred.sum(-1) - y.sum(-1)).mean()),
                matched_bce=float(bce.mean(dtype=float)), best_bce=float(a["best"][keep].mean(dtype=float)),
                live_bce_sum=float(bce[y].sum(dtype=float)), dead_bce_sum=float(bce[~y].sum(dtype=float)),
                time_bce=bce.mean((0, 2), dtype=float).tolist())


def summarize(folder):
    receipt, report = read(folder / "receipt.json"), read(REPORT)
    check(receipt["source"] == digest(REPORT) and receipt["plan"] == digest(PLAN), "receipt")
    ref = {r["series"]: r for r in report["per_series"]}
    expected = [r for r in report["per_seed_series"] if r["condition"] in MODELS]
    verify_grid(expected, ref)
    observed, series, seen = [], [], set()
    empty = Counter()
    for name in sorted({r["map"] for r in ref.values()}):
        index = read(RESULT / f"{name}_index.json")
        ids = [r["id"] for r in index]
        check(len(ids) == len(set(ids)) and not seen.intersection(ids), "duplicate windows")
        seen.update(ids)
        runs = {}
        for c in MODELS:
            for seed in SEEDS:
                file = f"{name}_{c}_{seed}.npz"
                check(digest(folder / file) == receipt["files"][file] and
                      digest(RESULT / file) == report["artifacts_sha256"][file], file)
                with np.load(folder / file) as raw, np.load(ROOT / RESULT / file) as frozen:
                    a = dict(raw, loss=frozen["loss"], components=frozen["components"])
                np.testing.assert_array_equal(a["ids"], ids)
                np.testing.assert_array_equal(a["counts"], a["alive"].sum(-1))
                verify_components(a["loss"], a["components"])
                runs[c, seed] = a
        counts = next(iter(runs.values()))["counts"]
        check((counts >= 1).all() and (np.diff(counts, axis=1) <= 0).all(), "survival masks")
        empty["pairs"] += int((counts < 2).all(axis=1).sum())
        for sid in sorted({r["series"] for r in index}):
            with np.load(ROOT / INPUT / sid / "features.npz") as batch:
                for group, cols in (("resources", slice(5, 7)), ("height", slice(8, 10)),
                                    ("motion", slice(13, 15))):
                    mask = batch["node_feature_mask"][..., cols]
                    empty[group] += int((~mask.any(axis=(1, 2, 3))).sum())
        for a in runs.values():
            np.testing.assert_array_equal(a["counts"], counts)
        for key in sorted({r["series"] for r in index}):
            keep = np.array([r["series"] == key for r in index])
            n = int(keep.sum())
            row = dict(series=key, map=name, windows=n)
            check(n == ref[key]["windows"] and ref[key]["map"] == name, key)
            comps = {}
            for c in MODELS:
                losses, details = [], []
                for seed in SEEDS:
                    a = runs[c, seed]
                    loss = float(a["loss"][keep].mean())
                    detail = a["components"][keep]
                    observed.append(dict(series=key, map=name, windows=n, condition=c, seed=seed,
                                         loss=loss, components=detail.mean(0).tolist()))
                    losses.append(loss)
                    details.append(detail)
                row[c] = mean(losses)
                check(abs(row[c] - ref[key][c]) < 1e-12, key)
                comps[c] = np.mean(details, axis=0, dtype=float)
            delta = (comps[MODELS[0]] - comps[MODELS[1]]) / len(GROUPS)
            row["parts"] = delta.mean(0).tolist()
            row["gap"] = row[MODELS[0]] - row[MODELS[1]]
            # Two float32 reductions: seven channels per window and n windows.
            bound = (8 + n) * np.finfo(np.float32).eps * sum(row[c] for c in MODELS)
            row["residual"] = row["gap"] - sum(row["parts"])
            check(abs(row["residual"]) <= bound, key)
            row["strata"] = strata(delta, (counts[keep] < 5).any(1))
            row["diagnostics"] = {c: [diagnostic(runs[c, s], keep) for s in SEEDS] for c in MODELS}
            series.append(row)
    verify_grid(observed, ref)
    check(len(seen) == 246 and len(series) == len(ref) == 12, "cohort")
    def sortkey(r):
        return r["series"], r["condition"], r["seed"]
    check(sorted(observed, key=sortkey) == sorted(expected, key=sortkey), "seed or component mismatch")
    ci = confirmation_interval(series)
    for field in ("pooled_ratio_CI95", "heteroscedastic_log_CI95", "geometric_loss_ratio"):
        np.testing.assert_allclose(ci[field], report["primary"][field], atol=CFG["checks"]["statistics_atol"], rtol=0)
    independent = series_audit()  # also checks the figure CSV
    summary = {}
    for i, g in enumerate(GROUPS):
        summary[g] = dict(mean=mean(r["parts"][i] for r in series),
                          positive=sum(r["parts"][i] > 0 for r in series),
                          maps={m: mean(r["parts"][i] for r in series if r["map"] == m)
                                for m in sorted({r["map"] for r in series})})
    split = {}
    for k in CFG["strata"]:
        rows = [r["strata"][k] for r in series]
        split[k] = dict(windows=sum(r["windows"] for r in rows), series=sum(r["windows"] > 0 for r in rows),
                        weighted=np.mean([r["weighted"] for r in rows], 0).tolist())
    metrics = {}
    for c in MODELS:
        items = [a for r in series for a in r["diagnostics"][c]]
        metrics[c] = {k: sum(a[k] for a in items) for k in ("live", "dead", "false_death", "missed_death")}
        for k in ("count_mae", "matched_bce", "best_bce", "time_bce"):
            metrics[c][k] = np.mean([a[k] for a in items], 0).tolist()
        for k in ("live", "dead"):
            metrics[c][k + "_weighted"] = mean(a[k + "_bce_sum"] / (a["live"] + a["dead"]) / 7 for a in items)
    return dict(role=CFG["role"], plan_sha256=digest(PLAN), source_sha256=digest(REPORT),
                replay_sha256=digest(folder / "receipt.json"), gpu=receipt["gpu"], torch=receipt["torch"],
                files=len(receipt["files"]), seed_rows=len(observed), order=GROUPS, seconds=CFG["seconds"],
                empty_masks=dict(empty), positive_threshold="alive if logit >= 0",
                seeds=SEEDS, ratio=independent["ratio"], pooled=independent["pooled_ci"],
                welch=independent["welch_ci"], gap=mean(r["gap"] for r in series),
                max_abs_residual=max(abs(r["residual"]) for r in series), components=summary,
                strata=split, metrics=metrics, series=series)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, summarize(args.directory.resolve()))
