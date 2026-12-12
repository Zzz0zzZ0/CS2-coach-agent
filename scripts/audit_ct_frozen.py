"""Check the six G4 folds and optionally replay frozen inference in a fresh directory."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = Path("output/tagnet")
REV = "6b882a4095770b0e0730c1c808ee139e5c9cd599"
MATRIX = BASE / "ct_reconstruction_matrix"
RESULT = BASE / "ct_independent_confirmation"
INPUT = BASE / "ct_independent_inputs"
PROTOCOL = Path("datasets/selections/ct_independent_confirmation.json")
PLAN = Path("datasets/selections/ct_independent_analysis.json")


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def digest(path):
    with (ROOT / path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_demos(qa):
    cohort = read("datasets/selections/ct_independent_cohort.json")
    receipt = read("datasets/evaluation/ct_independent_acquisition_report.json")
    selected = {r["match_id"]: r for r in cohort["primary"]}
    alternatives = {r["match_id"]: r for r in cohort["alternates"]}
    for original, replacement in receipt["replacements"].items():
        previous = selected.pop(original)
        new = alternatives[replacement["match_id"]]
        check(original in new["replaceable_primary_match_ids"] and
              all(previous[k] == new[k] for k in ("event_id", "selected_map")), original)
        selected[new["match_id"]] = new
    observed = {r["match_id"]: r["demo_sha256"] for r in qa["demos"]}
    check(len(selected) == len(receipt["files"]) == len(set(observed.values())) == 12, "cohort size")
    check(set(selected) == set(observed) == {r["match_id"] for r in receipt["files"]}, "cohort IDs")
    for r in receipt["files"]:
        mid = r["match_id"]
        check(selected[mid]["selected_map"] == r["map"] and selected[mid]["event_id"] == r["event_id"], mid)
        check(digest(r["demo_path"]) == observed[mid] == r["sha256"], mid)
    return len(observed)


def audit():
    protocol, report = read(PROTOCOL), read(RESULT / "report.json")
    qa = read(INPUT / "report.json")
    check(digest(PROTOCOL) == report["protocol_sha256"] == qa["protocol_sha256"], PROTOCOL)
    check(digest(PLAN) == report["execution_protocol_sha256"], PLAN)
    check(digest(INPUT / "report.json") == report["input_QA_sha256"], INPUT)
    changed = set()
    for records in (protocol["inputs_sha256"], qa["source_sha256"]):
        for name, expected in records.items():
            if digest(name) != expected:
                blob = subprocess.check_output(["git", "show", f"{REV}:{name}"], cwd=ROOT)
                check(hashlib.sha256(blob).hexdigest() == expected, name)
                changed.add(name)
    dev = read(BASE / "ct_deployment_inputs_p1_v03/sample_index.json")
    folds = read(BASE / "ct_grouped_confirmation_v7/folds.json")
    models = read(MATRIX / "report.json")["models"]
    summaries, targets, weights, libraries = {}, [], set(), set()
    for fold in folds:
        if fold["task"] != "G4":
            continue
        name = fold["name"].removeprefix("G4__")
        parts = [fold[k] for k in ("train", "validation", "test")]
        check(all(parts) and all(type(i) is int and 0 <= i < len(dev) for p in parts for i in p), name)
        check(all(len(set(p)) == len(p) for p in parts), name)
        for field in ("series", "id"):
            groups = [{dev[i][field] for i in p} for p in parts]
            check(sum(map(len, groups)) == len(set.union(*groups)), (name, field))
        check({dev[i]["map"] for i in parts[2]} == {name}, name)
        check(all(dev[i]["map"] != name for i in parts[0] + parts[1]), name)
        target = []
        for demo in qa["demos"]:
            if demo["map"] != name:
                continue
            directory = INPUT / demo["match_id"]
            for file, expected in demo["output_sha256"].items():
                check(digest(directory / file) == expected, file)
            rows = read(directory / "sample_index.json")
            check(all(r["map"] == name and r["series"] == demo["match_id"]
                      and r["id"].split(":")[0] == demo["demo_sha256"] for r in rows), name)
            target.extend(rows)
        check(target == read(RESULT / f"{name}_index.json"), name)
        check(len({r["series"] for r in target}) == 2, name)
        targets.extend(target)
        summaries[name] = [len(p) for p in parts] + [len(target)]
        entries = [r for r in models if r["fold"] == fold["name"]]
        check(len(entries) == 18, name)
        for entry in entries:
            stem = f"{entry['condition']}_{entry['seed']}"
            best = min(entry["history"], key=lambda h: h["validation_loss"])
            check(best["epoch"] == entry["selected_epoch"] and
                  best["validation_loss"] == entry["validation_loss"], stem)
            directory = MATRIX / fold["name"]
            model = directory / f"{stem}.pt"
            library = directory / f"{stem}_library.npz"
            check(digest(model) == entry["checkpoint_sha256"] ==
                  protocol["checkpoint_sha256"][model.as_posix()], model)
            check(digest(library) == protocol["source_library_sha256"][library.as_posix()], library)
            with np.load(ROOT / library, allow_pickle=False) as source:
                np.testing.assert_array_equal(source["train_indices"], parts[0])
            with np.load(ROOT / directory / f"{stem}_evaluation.npz", allow_pickle=False) as held:
                np.testing.assert_array_equal(held["test_indices"], parts[2])
            file = f"{name}_{stem}.npz"
            check(digest(RESULT / file) == report["artifacts_sha256"][file], file)
            weights.add(model.as_posix())
            libraries.add(library.as_posix())
    check(len(weights) == len(libraries) == 108 and len(summaries) == 6, "coverage")
    check(weights == set(protocol["checkpoint_sha256"]), "weight coverage")
    check(libraries == set(protocol["source_library_sha256"]), "library coverage")
    check(len(dev) == 465 and len(targets) == 246 and len({r["series"] for r in targets}) == 12, "size")
    check(len({r["id"] for r in dev + targets}) == 711, "duplicate observation")
    for key in ("series", "id"):
        a, b = [{r[key].split(":")[0] for r in group} for group in (dev, targets)]
        check(not a & b, key)
    return dict(folds=summaries, checkpoints=len(weights), libraries=len(libraries),
                historical_sources=sorted(changed), revision=REV)


def replay(out, stats_python):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    archive = subprocess.check_output(["git", "archive", "--format=zip", REV, "app", "scripts", "datasets/selections"], cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        source.extractall(out)
    protocol = read(PROTOCOL)
    for name in list(protocol["inputs_sha256"]) + list(protocol["checkpoint_sha256"]):
        if (out / name).exists():
            continue
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, out / name)
    shutil.copytree(ROOT / INPUT, out / INPUT)
    command = [sys.executable, "-E", "-m", "scripts.evaluate_ct_independent_confirmation"]
    subprocess.run(command, cwd=out, check=True)
    subprocess.run([str(stats_python.resolve()), *command[1:], "--summarize"], cwd=out, check=True)
    published = read("datasets/evaluation/ct_independent_confirmation_report.json")
    fresh = read(out / RESULT / "report.json")
    for key in ("per_seed_series", "per_series"):
        check(fresh[key] == published[key], key)
    for key in ("geometric_loss_ratio", "pooled_ratio_CI95", "heteroscedastic_log_CI95"):
        np.testing.assert_allclose(fresh["primary"][key], published["primary"][key], rtol=0, atol=1e-10)
    files = published["artifacts_sha256"]
    check(len(files) == 108, "prediction coverage")
    for file in files:
        with np.load(ROOT / RESULT / file) as old, np.load(out / RESULT / file) as new:
            for key in ("loss", "components", "embeddings"):
                check(np.isfinite(new[key]).all() and np.array_equal(old[key], new[key]), (file, key))
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path)
    parser.add_argument("--check-demos", action="store_true")
    parser.add_argument("--stats-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    record = audit()
    if args.check_demos:
        record["demos"] = check_demos(read(INPUT / "report.json"))
    if args.replay_dir:
        record["exact_cuda_replays"] = replay(args.replay_dir, args.stats_python)
    print(json.dumps(record, indent=2))
