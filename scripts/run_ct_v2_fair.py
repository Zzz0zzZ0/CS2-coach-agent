"""GPU queue for equal updates, matched capacity and equal training time."""
import argparse
from collections import defaultdict
import hashlib
import math
import os
from pathlib import Path
import time

import numpy as np
import psutil
import torch
from torch import nn

from scripts import run_ct_v2_scale as scale
from scripts.run_ct_v2_counts import CountModel, DEV, FOLDS, v1
from scripts.audit_ct_frozen import ROOT, check, digest, read

PLAN = Path("datasets/selections/ct_v2_fair.json")
BUDGET = Path("datasets/selections/ct_v2_fair_budget.json")
A1 = Path("datasets/selections/ct_v2_a1.json")
CFG = read(PLAN)
TASKS = ("five", "three")


def build(task, family, seed):
    torch.manual_seed(seed)
    base = "graph" if family == "graph" else "mlp"
    net = scale.ScaleModel(base) if task == "three" else CountModel(base + "_gru_count")
    if family == "wide":
        width = CFG[task]["width"]
        net.encoder[0] = nn.Linear(net.encoder[0].in_features, width)
        net.encoder[2] = nn.Linear(width, 64)
    return net


def load(task):
    if task == "three":
        return scale.load_data()
    for path, expected in read(A1)["input_sha256"].items():
        check(digest(path) == expected, path)
    arrays, index = v1.load_inputs(ROOT / DEV, ROOT / FOLDS)
    folds = [f for f in read(FOLDS / "folds.json") if f["task"] == "G4"]
    check([f["name"] for f in folds] == read(A1)["folds"], "G4 order")
    for fold in folds:
        v1.validate_fold(fold, index)
    return ({k: torch.from_numpy(v).cuda() for k, v in arrays.items()},
            np.array([r["series"] for r in index]), folds)


def grid(task, folds, pilot):
    cfg = CFG[task]
    if pilot:
        for family in CFG["families"]:
            yield folds[0], 100, 0, family
        return
    for pct in cfg["percent"]:
        models = CFG["families"] if pct in cfg["wide_percent"] else CFG["families"][:2]
        for i, fold in enumerate(folds):
            for j, seed in enumerate(CFG["seeds"]):
                offset = (i + j) % len(models)
                for family in models[offset:] + models[:offset]:
                    yield fold, pct, seed, family


def indices(task, train, seed):
    """Cycle through all training rows before reshuffling. No dropped tail."""
    batch = CFG[task]["batch"]
    rng = np.random.default_rng(seed)
    tail = np.empty(0, dtype=np.int64)
    while True:
        order = np.concatenate([tail, rng.permutation(train)])
        stop = len(order) if task == "five" else len(order) // batch * batch
        for i in range(0, stop, batch):
            yield order[i:i + batch]
        tail = order[stop:]


def losses(task, model, b):
    if task == "three":
        return scale.components(model, b)[0]
    return v1.reconstruction_loss(model(b)[0], b, model.permutations)[1]


def batch(data, idx):
    return {k: v[idx] for k, v in data.items()}


@torch.no_grad()
def evaluate(task, model, data, ids, ix):
    model.eval()
    rows = [losses(task, model, batch(data, idx))
            for idx in torch.as_tensor(ix, device="cuda").split(CFG[task]["batch"])]
    parts = torch.cat(rows).cpu().numpy()
    check(np.isfinite(parts).all(), "evaluation")
    return float(scale.weights(ids[ix]) @ parts.mean(1)), parts


def update(task, model, opt, data, idx):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = losses(task, model, batch(data, idx)).mean()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), CFG["optimizer"]["clip"], error_if_nonfinite=True)
    opt.step()
    return loss.item()


@torch.no_grad()
def encoder_time(model, b):
    model.eval()
    times = []
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    hook = model.decoder.register_forward_pre_hook(lambda module, args: end.record())
    try:
        for i in range(33):
            start.record()
            model(b)
            torch.cuda.synchronize()
            if i >= 3:
                times.append(start.elapsed_time(end))
    finally:
        hook.remove()
    return float(np.median(times))


def setup(task, family, seed):
    model = build(task, family, seed).cuda()
    opts = CFG["optimizer"]
    return model, torch.optim.AdamW(model.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"])


def thresholds(task, n, pilot):
    if task == "five":
        period = math.ceil(n / CFG[task]["batch"])
        return period, period * (10 if pilot else CFG[task]["epochs"])
    return CFG[task]["validate_every"], 100 if pilot else CFG[task]["steps"]


def fit(folder, task, fold, pct, seed, family, bundle, pilot, limit, progress):
    data, ids, _ = bundle
    train = scale.subset(fold, ids, seed, pct) if task == "three" else fold["train"]
    period, steps = thresholds(task, len(train), pilot)
    size = CFG[task]["batch"]
    initial = torch.as_tensor(train[:size], device="cuda")
    check(len(initial) == size, "short warmup")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    warm, opt = setup(task, family, seed)
    for _ in range(10):
        update(task, warm, opt, data, initial)
    latency = encoder_time(warm, batch(data, initial))
    del warm, opt
    model, opt = setup(task, family, seed)
    stream = indices(task, train, seed)
    best, history = {}, []
    milestones = CFG["time_checks"] if limit else 0
    elapsed, count, total, tick, step = 0., 0, 0., 0, 0
    order = hashlib.sha256()
    started = time.monotonic()
    while step < steps or tick < milestones:
        raw = next(stream)
        idx = torch.as_tensor(raw, device="cuda")
        torch.cuda.synchronize()
        before = time.perf_counter()
        value = update(task, model, opt, data, idx)
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - before
        check(math.isfinite(value), "training loss")
        total += value * len(raw)
        count += len(raw)
        step += 1
        order.update(raw.astype("<i8", copy=False).tobytes())
        if step == steps:
            matched_hash = order.hexdigest()
            matched_seconds, matched_windows = elapsed, count
        keys = []
        if step <= steps and step % period == 0:
            keys.append("fixed")
            if task == "three" and not pilot and step <= CFG[task]["early"]:
                keys.append("early")
        if tick < milestones and elapsed >= limit * (tick + 1) / milestones:
            tick += 1
            keys.append("timed")
        if not keys:
            continue
        score, _ = evaluate(task, model, data, ids, fold["validation"])
        history.append(dict(step=step, seconds=elapsed, windows=count, val=score, keys=keys))
        for k in keys:
            if k not in best or score < best[k]["val"]:
                best[k] = dict(step=step, val=score)
                scale.atomic(folder / (k + ".pt"), model.state_dict())
        progress(step, steps, score)
    result = dict(task=task, fold=fold["name"], percent=pct, seed=seed, family=family,
                  parameters=sum(p.numel() for p in model.parameters()), training_windows=len(train),
                  series=len(set(ids[train])), fixed_steps=steps, fixed_seconds=matched_seconds,
                  fixed_windows=matched_windows, order=matched_hash, encoder_ms=latency,
                  train_seconds=elapsed, total_steps=step, seen=count, time_budget=limit,
                  loss_mean=total / count, history=history, selected=best)
    for key, choice in best.items():
        path = folder / (key + ".pt")
        choice["sha256"] = digest(path)
        if not pilot:
            model.load_state_dict(torch.load(path, weights_only=True))
            test, parts = evaluate(task, model, data, ids, fold["test"])
            target = folder / (key + ".npz")
            np.savez_compressed(target, parts=parts, indices=fold["test"], train=train)
            choice.update(test=test, evaluation=digest(target))
    result.update(seconds=time.monotonic() - started, allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  ram_mib=psutil.Process().memory_info().peak_wset / 2**20)
    scale.atomic(folder / "result.json", result)
    return result


def environment():
    files = [PLAN, A1, scale.PLAN, "scripts/run_ct_v2_fair.py", "scripts/run_ct_v2_scale.py",
             "scripts/run_ct_reconstruction.py", "scripts/run_ct_v2_counts.py"]
    return dict(inputs={str(p).replace(chr(92), "/"): digest(p) for p in files},
                torch=str(torch.__version__), numpy=np.__version__, gpu=torch.cuda.get_device_name())


def configure():
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "tf32"


def run(out, pilot):
    import msvcrt

    configure()
    env = environment()
    if not pilot:
        budget = read(BUDGET)
        check(env == budget["environment"], "pilot environment drift")
        env["budget"] = digest(BUDGET)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    if (out / "config.json").exists():
        check(read(out / "config.json") == env, "configuration drift")
    else:
        check(len(list(out.iterdir())) == 1, "nonempty output")
        scale.atomic(out / "config.json", env)
    start = time.monotonic()
    prior = read(out / "status.json")["seconds"] if (out / "status.json").exists() else 0.
    done = {}
    planned = 6 if pilot else budget["planned"]

    def progress(step, goal, val):
        seconds = prior + time.monotonic() - start
        check(seconds < (600 if pilot else budget["max_seconds"]), "timeout")
        check(psutil.virtual_memory().available > 1024**3 and psutil.disk_usage(str(out)).free > 2 * 1024**3,
              "RAM or disk guard")
        status = dict(completed=len(done), planned=planned, job=name, step=step, fixed_goal=goal,
                      validation=val, seconds=seconds, pid=os.getpid())
        scale.atomic(out / "status.json", status)
        if not step or step % 500 == 0 or step == goal:
            print(status, flush=True)

    for task in TASKS:
        bundle = load(task)
        for fold, pct, seed, family in grid(task, bundle[2], pilot):
            name = f"{task}_{fold['name']}_{pct}_{seed}_{family}"
            folder = out / name
            folder.mkdir(exist_ok=True)
            limit = None if pilot or pct not in CFG[task]["time_percent"] else budget["time_seconds"][task]
            if (folder / "result.json").exists():
                record = read(folder / "result.json")
                for key, choice in record["selected"].items():
                    check(digest(folder / (key + ".pt")) == choice["sha256"], name)
                    if not pilot:
                        check(digest(folder / (key + ".npz")) == choice["evaluation"], name)
            else:
                progress(0, 0, None)
                record = fit(folder, task, fold, pct, seed, family, bundle, pilot, limit, progress)
            done[name] = {k: v for k, v in record.items() if k != "history"}
            scale.atomic(out / "summary.json", done)
            progress(record["total_steps"], record["fixed_steps"], record["selected"]["fixed"]["val"])
        del bundle
    check(len(done) == planned, "job count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.out.resolve(), args.pilot)
