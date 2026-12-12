"""Resumable S-Tier three-observation development learning curves."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from scripts.audit_ct_frozen import ROOT, check, digest, read
from scripts.run_ct_v2_counts import v1

PLAN = Path("datasets/selections/ct_v2_scale.json")
BUDGET = Path("datasets/selections/ct_v2_scale_budget.json")
DATA = ROOT / "output/tagnet/ct_v2/stier_01/clean_02"
CFG = read(PLAN)


class ScaleModel(v1.ReconstructionModel):
    def __init__(self, family):
        with patch.dict(v1.CONDITIONS, {"scale": (family, True, 6, 1)}):
            super().__init__("scale")
        self.decoder = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 120))
        self.direction = nn.Parameter(torch.zeros(64))

    def forward(self, b):
        alive = b["alive"]
        n = len(alive)
        mask = torch.cat([b["known"][..., None].expand(-1, -1, -1, 5), alive[..., None]], -1)
        x = torch.cat([b["region"], alive[..., None], mask, alive[..., None]], -1).flatten(0, 1)
        edge = b["distance"].flatten(0, 1)
        if self.family == "mlp":
            p = self.permutations
            joint = torch.cat([x[:, p].flatten(2), edge[:, p[:, :, None], p[:, None, :]].flatten(2)], -1)
            tracks = self.encoder(joint)
        else:
            valid = alive.flatten(0, 1)
            tracks = self.encoder(x) * valid[..., None]
            for layer in self.layers:
                scores = layer["query"](tracks) @ layer["key"](tracks).transpose(-1, -2) / 8
                scores = scores + layer["edge"](edge[..., None]).squeeze(-1)
                attn = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
                tracks = layer["norm"](tracks + attn @ layer["value"](tracks))
                tracks = layer["ffn_norm"](tracks + layer["ffn"](tracks)) * valid[..., None]
        shift = (~alive).float().mean(-1)[..., None, None] * self.direction
        tracks = (tracks.reshape(n, 3, -1, 64) + shift).transpose(1, 2)
        z = self.gru(tracks.flatten(0, 1))[1][0].reshape(n, -1, 64).mean(1)
        return self.decoder(z).reshape(n, 3, 40), z


def components(model, b):
    pred, z = model(b)
    p = model.permutations
    nodes = pred[:, None, :, :30].reshape(len(z), 1, 3, 5, 6)
    alive = b["alive"][:, :, p].transpose(1, 2)
    known = b["known"][:, :, p].transpose(1, 2)
    target = b["region"][:, :, p].transpose(1, 2)
    i, j = p[:, model.pair_indices[0]], p[:, model.pair_indices[1]]
    distances = b["distance"][:, :, i, j].transpose(1, 2)
    valid = b["pairs"][:, :, i, j].transpose(1, 2)

    def average(x, mask):
        return (x * mask).sum((2, 3)) / mask.sum((2, 3)).clamp_min(1)

    survival = F.binary_cross_entropy_with_logits(nodes[..., 5].expand_as(alive), alive.float(),
                                                  reduction="none").mean((2, 3))
    region = average(-(nodes[..., :5].log_softmax(-1) * target).sum(-1), known)
    pairs = average((pred[:, None, :, 30:] - distances).square(), valid)
    all_parts = torch.stack([survival, region, pairs], -1)
    best = all_parts.mean(-1).argmin(1)
    return all_parts[torch.arange(len(z), device=z.device), best], z


def subset(fold, ids, seed, pct):
    train = fold["train"]
    key = lambda s: hashlib.sha256(f"{fold['name']}:{seed}:{s}".encode()).digest()
    order = sorted({ids[i] for i in train}, key=key)
    chosen = set(order[:math.ceil(len(order) * pct / 100)])
    return [i for i in train if ids[i] in chosen]


def weights(ids):
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return 1. / counts[inv] / len(counts)


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def load_data():
    report = DATA / "report.json"
    check(digest(report) == CFG["source_sha256"], "intake receipt")
    for file, sha in read(report)["files"].items():
        check(digest(DATA / file) == sha, file)
    with (DATA / "index.csv").open() as stream:
        index = list(csv.DictReader(stream))
    ids = np.array([r["match_id"] for r in index])
    folds = read(DATA / "folds.json")
    check(len(folds) == 6 and sorted(i for f in folds for i in f["test"]) == list(range(len(ids))), "coverage")
    for f in folds:
        tr, va, te = (set(ids[f[k]]) for k in ("train", "validation", "test"))
        check(not (tr & va or tr & te or va & te), "series overlap")
        check(all(index[i]["map_name"] == f["name"][4:] for i in f["test"]), "target")
    with np.load(DATA / "features.npz") as src:
        data = {k: torch.from_numpy(src[v]).cuda() for k, v in
                dict(alive="node_mask", known="region_known", pairs="pair_mask",
                     distance="distance", region="region").items()}
    a = data["alive"]
    check(a.shape == (len(ids), 3, 5) and a.any(-1).all(), "timing or empty frame")
    check(torch.equal(data["region"].sum(-1), data["known"].float()) and
          not (data["known"] & ~a).any() and not data["distance"][~data["pairs"]].any(), "invalid masks")
    return data, ids, folds


def fit(folder, family, seed, train, fold, data, ids, pilot, guard, progress):
    started = time.monotonic()
    torch.manual_seed(seed)
    model = ScaleModel(family).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    size = CFG["batch"]
    history, best, epoch_best, elapsed = [], math.inf, 0, 0.
    resume = folder / "resume.pt"
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        atomic(folder / "best.pt", state["selected"])
        history, best, epoch_best, elapsed = (state[k] for k in ("history", "best", "epoch", "elapsed"))
    torch.cuda.reset_peak_memory_stats()

    def batches(indices):
        for idx in torch.as_tensor(indices, device="cuda").split(size):
            yield {k: v[idx] for k, v in data.items()}

    @torch.no_grad()
    def evaluate(indices):
        model.eval()
        values = torch.cat([components(model, b)[0] for b in batches(indices)]).cpu().numpy()
        check(np.isfinite(values).all(), "nonfinite evaluation")
        return float(weights(ids[indices]) @ values.mean(1)), values

    for epoch in range(len(history) + 1, (3 if pilot else CFG["epochs"]) + 1):
        guard()
        model.train()
        total = 0.
        order = np.random.default_rng([seed, epoch]).permutation(train)
        for b in batches(order):
            opt.zero_grad(set_to_none=True)
            parts, _ = components(model, b)
            loss = parts.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["clip"], error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(parts)
        val, _ = evaluate(fold["validation"])
        history.append([epoch, total / len(train), val])
        if val < best:
            best, epoch_best = val, epoch
            atomic(folder / "best.pt", model.state_dict())
        if epoch % 5 == 0 or epoch == CFG["epochs"]:
            atomic(resume, dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history,
                                selected=torch.load(folder / "best.pt", weights_only=True, map_location="cpu"),
                                best=best, epoch=epoch_best, elapsed=elapsed + time.monotonic() - started))
        if epoch == 1 or epoch % 5 == 0 or pilot:
            progress(epoch, val)
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    result = dict(train_windows=len(train), train_series=len(set(ids[train])), epoch=epoch_best,
                  validation=best, history=history, parameters=sum(p.numel() for p in model.parameters()),
                  checkpoint=digest(folder / "best.pt"))
    if not pilot:
        score, values = evaluate(fold["test"])
        np.savez_compressed(folder / "evaluation.npz", indices=fold["test"], parts=values, train=train)
        result.update(test=score, evaluation=digest(folder / "evaluation.npz"))
    result.update(seconds=elapsed + time.monotonic() - started,
                  reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  ram_mib=psutil.Process().memory_info().peak_wset / 2**20)
    atomic(folder / "result.json", result)
    resume.unlink(missing_ok=True)
    return result


def main(out, pilot):
    import msvcrt
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "tf32"
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a+b")
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    config = dict(pilot=pilot, plan=digest(PLAN), code=digest(Path(__file__)), base=digest(Path(v1.__file__)),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), numpy=np.__version__)
    limit = 300
    if not pilot:
        budget = read(BUDGET)
        check(budget["pilot_config"] == {**config, "pilot": True}, "code or environment drift")
        config["budget"] = digest(BUDGET)
        limit = budget["max_seconds"]
    if (out / "config.json").exists():
        check(read(out / "config.json") == config, "run mismatch")
    else:
        check(len(list(out.iterdir())) == 1, "nonempty directory")
        atomic(out / "config.json", config)
    data, ids, folds = load_data()
    jobs = [(f, pct, seed, family) for pct in CFG["percent"] for f in folds
            for seed in CFG["seeds"] for family in CFG["families"]]
    if pilot:
        jobs = [(folds[0], 100, 0, family) for family in CFG["families"]]
    done = {}
    prior = read(out / "status.json")["seconds"] if (out / "status.json").exists() else 0

    def guard():
        check(time.monotonic() - start + prior < limit, "time budget")
        check(psutil.virtual_memory().available > 1024**3 and psutil.disk_usage(str(out)).free > 2 * 1024**3,
              "memory or disk guard")

    def progress(epoch, val):
        status = dict(completed=len(done), planned=len(jobs), job=name, epoch=epoch, val=val,
                      seconds=prior + time.monotonic() - start, pid=os.getpid())
        atomic(out / "status.json", status)
        print(json.dumps(status), flush=True)

    for fold, pct, seed, family in jobs:
        name = f"{fold['name']}_{pct}_{seed}_{family}"
        folder = out / name
        folder.mkdir(exist_ok=True)
        if (folder / "result.json").exists():
            result = read(folder / "result.json")
            check(result["checkpoint"] == digest(folder / "best.pt"), name)
            if not pilot:
                check(result["evaluation"] == digest(folder / "evaluation.npz"), name)
        else:
            result = fit(folder, family, seed, subset(fold, ids, seed, pct), fold, data, ids, pilot, guard, progress)
        done[name] = {k: v for k, v in result.items() if k != "history"}
        atomic(out / "summary.json", done)
        progress(len(result["history"]), result["validation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    main(args.out.resolve(), args.pilot)
