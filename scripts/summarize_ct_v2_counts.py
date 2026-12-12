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

VARIANTS = {"a1": ("_count", 64), "a2": ("_team", 4160), "a3": ("_attention", 64)}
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


def paired_summary(rows, variant="a1"):
    """Mean of paired per-series results within map; equal weight to each map."""
    out = {}
    for metric in rows[0]["a0"]:
        by_map = {}
        for name in sorted({r["fold"] for r in rows}):
            group = [r for r in rows if r["fold"] == name]
            summary = {k: mean(r[k][metric] for r in group) for k in ("a0", variant)}
            summary["delta"] = summary[variant] - summary["a0"]
            by_map[name] = summary
        overall = {k: mean(d[k] for d in by_map.values()) for k in ("a0", variant, "delta")}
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


def probe_strata(rows, variant="a1"):
    out = {}
    for key in ("all_alive", "any_dead"):
        present = [r[key] for r in rows if r[key] is not None]
        out[key] = dict(windows=sum(r["windows"] for r in present) // len(SEEDS),
                        series_maps=len(present) // len(SEEDS),
                        absent_maps=sorted({r["fold"] for r in rows} - {r["fold"] for r in present}),
                        metrics=paired_summary(present, variant) if present else None)
    return out


def replay(folder, entry, fold, protocol, data, model_class):
    import torch
    from scripts import run_ct_reconstruction as v1

    name = entry["condition"]
    stem = name + "_" + str(entry["seed"])
    state = torch.load(ROOT / folder / (stem + ".pt"), map_location="cpu", weights_only=True)
    check(state["condition"] == name and state["protocol_sha256"] == protocol
          and state["selected_epoch"] == entry["selected_epoch"], stem)
    model = model_class(name).cuda().eval()
    model.load_state_dict(state["state_dict"])
    with torch.no_grad():
        for subset, suffix in (("train", "_library.npz"), ("test", "_evaluation.npz")):
            ids = fold[subset]
            with np.load(ROOT / folder / (stem + suffix)) as stored:
                arrays = dict(stored)
            for start in range(0, len(ids), 16):
                sl = slice(start, start + 16)
                batch = {k: v[ids[sl]] for k, v in data.items()}
                prediction, z = model(batch)
                np.testing.assert_array_equal(z.cpu().numpy(), arrays["embeddings"][sl])
                if subset == "test":
                    loss, parts = v1.reconstruction_loss(prediction, batch, model.permutations)
                    np.testing.assert_array_equal(loss.cpu().numpy(), arrays["loss"][sl])
                    np.testing.assert_array_equal(parts.cpu().numpy(), arrays["components"][sl])


def summarize(directory, variant):
    import torch
    from scripts.run_ct_reconstruction import ReconstructionModel, load_inputs, validate_fold
    from scripts.run_ct_v2_counts import CountModel
    from scripts.run_ct_v2_team import TeamModel
    from scripts.run_ct_v2_attention import AttentionModel
    candidate = {"a1": CountModel, "a2": TeamModel, "a3": AttentionModel}[variant]
    suffix, additional = VARIANTS[variant]
    plan = Path(f"datasets/selections/ct_v2_{variant}.json")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "tf32"
    cfg, old, new = read(plan), read(MATRIX / "report.json"), read(directory / "report.json")
    check(old["protocol_sha256"] == digest(MATRIX_PLAN) and new["protocol_sha256"] == digest(plan),
          "protocol digest")
    check(old["training"] == new["training"] == cfg["training"] and old["versions"] == new["versions"]
          and old["precision"] == new["precision"], "environment mismatch")
    check(new["input_sha256"] == cfg["input_sha256"] and old["loss_groups"] == new["loss_groups"] == GROUPS,
          "inputs or component order")
    check(all(cfg["input_sha256"][k] == v for k, v in old["input_sha256"].items()), "A0 input mismatch")
    check(torch.__version__ == old["versions"]["torch"] and torch.cuda.get_device_name(0) == old["device"]
          == new["device"], "replay device")
    for path, expected in cfg["input_sha256"].items():
        check(digest(path) == expected, path)
    inputs, index = load_inputs(ROOT / DEV, ROOT / SPLIT)
    counts = inputs["node_mask"].sum(-1)
    data = {k: torch.from_numpy(v).cuda() for k, v in inputs.items()}
    folds = {r["name"]: r for r in read(SPLIT / "folds.json") if r["task"] == "G4"}
    check(set(folds) == set(cfg["folds"]) and len(folds) == 6, "folds")
    for fold in folds.values():
        validate_fold(fold, index)
    test_ids = [i for f in folds.values() for i in f["test"]]
    check(Counter(test_ids) == Counter(range(465)), "G4 test coverage")
    a0 = entries(old, MODELS, folds)
    trials = entries(new, cfg["conditions"], folds)
    alpha = read(PROBE)["alpha"]
    pairs, series, hashes = [], [], {}
    for (name, family, seed), base in sorted(a0.items()):
        trial = trials[name, family + suffix, seed]
        fold = folds[name]
        ids = fold["test"]
        check(all(index[i]["map"] == name[4:] for i in ids), "test map")
        check(not {index[i]["series"] for i in ids} &
              {index[i]["series"] for i in fold["train"] + fold["validation"]}, "series overlap")
        init_diff = abs(trial["initial_validation_loss"] - base["initial_validation_loss"])
        check(init_diff <= 1e-6 and trial["parameter_count"] - base["parameter_count"] == additional, name)
        meta = dict(fold=name, family=family, seed=seed)
        pair = dict(**meta, init_diff=init_diff)
        for key, field in (("val", "validation_loss"), ("epoch", "selected_epoch"), ("seconds", "seconds")):
            pair["a0_" + key], pair[variant + "_" + key] = base[field], trial[field]
        pairs.append(pair)
        files = hashes.setdefault(name, {})
        results = {k: scores(directory_ / name, entry, fold, counts, files, alpha)
                   for k, directory_, entry in (("a0", MATRIX, base), (variant, directory, trial))}
        replay(MATRIX / name, base, fold, old["protocol_sha256"], data, ReconstructionModel)
        replay(directory / name, trial, fold, new["protocol_sha256"], data, candidate)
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
        metrics = paired_summary(rows, variant)
        metrics["probe_strata"] = probe_strata(rows, variant)
        val = [{"fold": r["fold"], "a0": dict(loss=r["a0_val"]),
                variant: dict(loss=r[variant + "_val"])} for r in fits]
        metrics["validation"] = paired_summary(val, variant)["loss"]
        metrics["training_seconds"] = {k: sum(r[k + "_seconds"] for r in fits) for k in ("a0", variant)}
        summary[family] = metrics
    return dict(stage=f"{variant.upper()} paired G4 development, not independent confirmation",
                exact_replays=len(a0) + len(trials), baseline_report_sha256=digest(MATRIX / "report.json"),
                protocol_sha256=digest(plan), probe_sha256=digest(PROBE), report_sha256=digest(directory / "report.json"),
                probe_direction="lower count MAE means easier linear decoding; direct mask error is zero",
                contrast=f"{variant.upper()} minus V1 within family; survival and other six divided by seven",
                summary=summary, pairs=pairs, series=series, files=hashes, elapsed_seconds=new["elapsed_seconds"],
                peak_RAM_MiB=new["process_peak_RAM_MiB"],
                peak_reserved_VRAM_MiB=max(r["peak_reserved_VRAM_MiB"] for r in trials.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="a1")
    args = parser.parse_args()
    write(args.output, summarize(args.directory.resolve(), args.variant))
