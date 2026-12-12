"""Paired G4 summaries and a source-only linear probe, independent of the training process."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.audit_ct_frozen import MATRIX, PROTOCOL
from scripts.audit_ct_v2_p0 import (GROUPS, MODELS, ROOT, SEEDS, check, digest, read, verify_components,
                                    write)

PLAN = Path("datasets/selections/ct_v2_a1.json")
PROBE = Path("datasets/selections/ct_v2_a1_probe.json")
MATRIX_PLAN = Path("datasets/selections/ct_reconstruction_matrix.json")
DEV = Path("output/tagnet/ct_deployment_inputs_p1_v03")
SPLIT = Path("output/tagnet/ct_grouped_confirmation_v7")


def probe(source, target, counts, alpha):
    """Predict all five observed counts without fitting preprocessing on query inputs."""
    center, scale = source.mean(0), source.std(0)
    scale[scale < 1e-12] = 1.
    x = (source - center) / scale
    bias = counts.mean(0)
    weights = np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ (counts - bias))
    return (target - center) / scale @ weights + bias


def scores(folder, entry, fold, counts, hashes, alpha):
    stem = entry["condition"] + "_" + str(entry["seed"])
    ckpt = folder / (stem + ".pt")
    source = folder / (stem + "_library.npz")
    test = folder / (stem + "_evaluation.npz")
    check(digest(ckpt) == entry["checkpoint_sha256"], ckpt)
    for path in (source, test, ckpt):
        hashes[path.name] = digest(path)
    if folder.parent == MATRIX:
        protocol = read(PROTOCOL)
        check(hashes[source.name] == protocol["source_library_sha256"][source.as_posix()], source)
        check(hashes[ckpt.name] == protocol["checkpoint_sha256"][ckpt.as_posix()], ckpt)
    tr, te = fold["train"], fold["test"]
    with np.load(ROOT / source) as lib, np.load(ROOT / test) as data:
        np.testing.assert_array_equal(lib["train_indices"], tr)
        np.testing.assert_array_equal(data["test_indices"], te)
        loss, parts = data["loss"], data["components"]
        verify_components(loss, parts)
        np.testing.assert_allclose(loss.mean(), entry["test_loss_window_mean"], rtol=0, atol=1e-7)
        np.testing.assert_allclose(parts.mean(0), [entry["test_components"][k] for k in GROUPS],
                                   rtol=0, atol=1e-7)
        train_z, test_z = lib["embeddings"].astype(float), data["embeddings"].astype(float)
        check(train_z.shape == (len(tr), 64) and test_z.shape == (len(te), 64), stem)
        prediction = probe(train_z, test_z, counts[tr], alpha)
        check(np.isfinite(prediction).all(), stem)
        return dict(total=loss.astype(float), survival=parts[:, 0].astype(float) / 7,
                    other_six=parts[:, 1:].sum(1, dtype=float) / 7,
                    probe_mae=abs(prediction - counts[te]).mean(1),
                    source_mean_mae=abs(counts[tr].mean(0) - counts[te]).mean(1),
                    **{k: parts[:, j].astype(float) / 7 for j, k in enumerate(GROUPS) if j})


def paired_summary(rows):
    """Mean of paired per-series results within map; equal weight to each map."""
    out = {}
    for metric in rows[0]["a0"]:
        by_map = {}
        for name in sorted({r["fold"] for r in rows}):
            group = [r for r in rows if r["fold"] == name]
            summary = {k: mean(r[k][metric] for r in group) for k in ("a0", "a1")}
            summary["delta"] = summary["a1"] - summary["a0"]
            by_map[name] = summary
        overall = {k: mean(d[k] for d in by_map.values()) for k in ("a0", "a1", "delta")}
        out[metric] = dict(**overall, lower_maps=sum(d["delta"] < 0 for d in by_map.values()),
                           maps=by_map)
    return out


def entries(report, names, grid):
    check(report["status"] == "completed" and report["planned_models"] == len(report["models"]),
          "incomplete matrix")
    records = [r for r in report["models"] if r["condition"] in names and r["fold"] in grid]
    keyed = {(r["fold"], r["condition"], r["seed"]): r for r in records}
    check(len(records) == len(keyed) and set(keyed) == set(product(grid, names, SEEDS)), "unpaired fits")
    for r in records:
        check(r["status"] == "completed" and [h["epoch"] for h in r["history"]] == list(range(1, 101)),
              "incomplete epochs")
        best = min(r["history"], key=lambda h: h["validation_loss"])
        check((best["epoch"], best["validation_loss"]) == (r["selected_epoch"], r["validation_loss"]),
              "checkpoint selection")
    return keyed


def probe_strata(rows):
    out = {}
    for key in ("all_alive", "any_dead"):
        present = [r[key] for r in rows if r[key] is not None]
        out[key] = dict(windows=sum(r["windows"] for r in present) // len(SEEDS),
                        series_maps=len(present) // len(SEEDS),
                        absent_maps=sorted({r["fold"] for r in rows} - {r["fold"] for r in present}),
                        metrics=paired_summary(present) if present else None)
    return out


def summarize(directory):
    cfg, old, new = read(PLAN), read(MATRIX / "report.json"), read(directory / "report.json")
    check(old["protocol_sha256"] == digest(MATRIX_PLAN) and new["protocol_sha256"] == digest(PLAN),
          "protocol digest")
    check(old["training"] == new["training"] == cfg["training"] and old["versions"] == new["versions"]
          and old["precision"] == new["precision"], "environment mismatch")
    for path, expected in cfg["input_sha256"].items():
        check(digest(path) == expected, path)
    index = read(DEV / "sample_index.json")
    check(index == read(SPLIT / "sample_index.json"), "window alignment")
    with np.load(ROOT / DEV / "features.npz") as inputs:
        counts = inputs["node_mask"].sum(-1)
    folds = {r["name"]: r for r in read(SPLIT / "folds.json") if r["task"] == "G4"}
    check(set(folds) == set(cfg["folds"]) and len(folds) == 6, "folds")
    test_ids = [i for f in folds.values() for i in f["test"]]
    check(Counter(test_ids) == Counter(range(465)), "G4 test coverage")
    a0 = entries(old, MODELS, folds)
    a1 = entries(new, cfg["conditions"], folds)
    alpha = read(PROBE)["alpha"]
    pairs, series, hashes = [], [], {}
    for (name, family, seed), base in sorted(a0.items()):
        trial = a1[name, family + "_count", seed]
        fold = folds[name]
        ids = fold["test"]
        check(all(index[i]["map"] == name[4:] for i in ids), "test map")
        check(not {index[i]["series"] for i in ids} &
              {index[i]["series"] for i in fold["train"] + fold["validation"]}, "series overlap")
        init_diff = abs(trial["initial_validation_loss"] - base["initial_validation_loss"])
        check(init_diff <= 1e-6 and trial["parameter_count"] - base["parameter_count"] == 64, name)
        meta = dict(fold=name, family=family, seed=seed)
        pairs.append(dict(**meta, init_diff=init_diff, a0_val=base["validation_loss"],
                          a1_val=trial["validation_loss"], a0_epoch=base["selected_epoch"],
                          a1_epoch=trial["selected_epoch"]))
        files = hashes.setdefault(name, {})
        results = {k: scores(directory_ / name, entry, fold, counts, files, alpha)
                   for k, directory_, entry in (("a0", MATRIX, base), ("a1", directory, trial))}
        for sid in sorted({index[i]["series"] for i in ids}):
            select = np.asarray([index[i]["series"] == sid for i in ids])
            row = dict(**meta, series=sid, windows=int(select.sum()))
            for k, values in results.items():
                row[k] = {metric: float(v[select].mean()) for metric, v in values.items()}
            alive = (counts[ids] == 5).all(1)
            for key, mask in (("all_alive", alive), ("any_dead", ~alive)):
                chosen = select & mask
                row[key] = None
                if chosen.any():
                    item = dict(fold=name, windows=int(chosen.sum()))
                    for k, values in results.items():
                        item[k] = {m: float(values[m][chosen].mean())
                                   for m in ("probe_mae", "source_mean_mae")}
                    row[key] = item
            series.append(row)
    summary = {}
    for family in MODELS:
        fits = [r for r in pairs if r["family"] == family]
        rows = [r for r in series if r["family"] == family]
        metrics = paired_summary(rows)
        metrics["probe_strata"] = probe_strata(rows)
        metrics["validation"] = {k: mean(r[k + "_val"] for r in fits) for k in ("a0", "a1")}
        summary[family] = metrics
    return dict(stage="A1 paired G4 development, not independent confirmation",
                protocol_sha256=digest(PLAN), probe_sha256=digest(PROBE), report_sha256=digest(directory / "report.json"),
                probe_direction="lower count MAE means easier linear decoding; direct mask error is zero",
                contrast="A1 minus V1 within family; survival and other six divided by seven",
                summary=summary, pairs=pairs, series=series, files=hashes, elapsed_seconds=new["elapsed_seconds"],
                peak_RAM_MiB=new["process_peak_RAM_MiB"],
                peak_reserved_VRAM_MiB=max(r["peak_reserved_VRAM_MiB"] for r in a1.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, summarize(args.directory.resolve()))
