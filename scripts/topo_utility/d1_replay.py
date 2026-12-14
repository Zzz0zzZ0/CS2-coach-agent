"""Verify every Colab result against its D0 source, then evaluate locally on CPU."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from .common import MAPS, require, save, sha
from .d1 import OUT, read
from .d1_model import Graph, digest_arrays, schedule, tensors
from .d1_stats import interval, metrics


def verify(z):
    meta = json.loads(z.read("receipt.json"))
    files = {f"f{i}_{k}.{ext}" for i in range(6) for k in ("EE", "NN") for ext in ("json", "npz")}
    require(set(meta["files"]) == files and sorted(z.namelist()) == sorted(files | {"receipt.json"}),
            "missing, duplicate or unexpected jobs")
    require(meta["payload"] == sha(OUT/"D1.npz") and "T4" in meta["gpu"], "input or hardware mismatch")
    for name, checksum in meta["files"].items():
        require(hashlib.sha256(z.read(name)).hexdigest() == checksum, "checksum "+name)
    return meta


def colab_init(model):
    """Reconstruct uniform draws with one FP32 rounding, avoiding Windows' split mul/add."""
    rng = torch.Generator().manual_seed(42)
    arrays = []
    for name, v in model.state_dict().items():
        if v.ndim == 2:
            fan = v.shape[1]
        if name.startswith("gru."):
            fan = model.gru.hidden_size
        bound = float(np.float32(1/np.sqrt(fan)))
        u = torch.rand(v.shape, generator=rng, dtype=torch.float32).numpy().astype("float64")
        arrays.append((u*(2*bound)-bound).astype("float32"))
    return digest_arrays(arrays)


@torch.inference_mode()
def replay(z):
    meta = verify(z)
    rows, raw, split = read()
    torch.manual_seed(42)
    model = Graph().eval()
    init = colab_init(model)
    params = sum(p.numel() for p in model.parameters())
    results, scores, paired = {}, {}, {}
    for i, name in enumerate(MAPS):
        tr, va, te = [split[name][k] for k in ("train", "validation", "development")]
        r = rows.loc[te]
        order, batches = schedule(i, len(tr))
        entries = results[name] = {}
        for arm in order:
            key = f"f{i}_{arm}"
            info = json.loads(z.read(key+".json"))
            require(info["order"] == order and info["fold"] == i and info["arm"] == arm
                    and info["init"] == init and info["seed"] == 42 and info["params"] == params
                    and info["batches"] == digest_arrays(batches)
                    and info["steps"] == 18*((len(tr)+511)//512), "job mismatch "+key)
            history = info["validation"]
            require(len(history) == 18 and np.isfinite(history).all() and
                    np.argmin(history)+1 == info["selected"], "selection "+key)
            inputs, stats = tensors(raw, arm, tr, va+te)
            with np.load(io.BytesIO(z.read(key+".npz")), allow_pickle=False) as ck:
                for stat, field in zip(stats, ("node", "edge")):
                    np.testing.assert_allclose(ck[field], stat, atol=2e-5, rtol=1e-5)
                for version, epoch in (("best", info["selected"]), ("last", 18)):
                    model.load_state_dict({k: torch.from_numpy(ck[version+"_"+k]) for k in model.state_dict()})
                    logits = torch.cat([model(*args) for args in zip(*(t.split(512) for t in inputs))])
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits[:len(va)], torch.from_numpy(raw["y"][va])).item()
                    diff = abs(loss-history[epoch-1])
                    require(diff <= 1e-5, "CPU validation mismatch "+key)
                    p = logits[len(va):].sigmoid().numpy()
                    scores[key+"_"+version] = p
                    entry = dict(epoch=epoch, val_error=diff, overall=metrics(r, p))
                    for field in ("no_prior", "full_at_20", "high_eq"):
                        entry[field] = metrics(r[r[field]], p[r[field].to_numpy()])
                    entries[arm+"_"+version] = entry
        paired[name] = tuple(scores[f"f{i}_{k}_best"] for k in ("EE", "NN"))
        print(name, {k: round(v["overall"]["auc"], 6) for k, v in entries.items()}, flush=True)
    dev = rows[(rows.year == 2025) & (rows.y15 >= 0)]
    stats = interval(dev, paired)
    with np.load(OUT/"baseline.npz") as z:
        linear = interval(dev, {m: (z[m+"_linear_EE"], z[m+"_linear_NN"]) for m in MAPS})
    wins = sum(x["NN_best"]["overall"]["auc"] > x["EE_best"]["overall"]["auc"] for x in results.values())
    passed = bool(stats["delta"] >= .010 and wins >= 4)
    print(stats, wins, passed)
    return dict(stats=stats, linear=linear, wins=wins, passed=passed, maps=results,
                params=params, groups=meta["groups"]), scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        report, arrays = replay(z)
    report["archive"] = sha(args.archive)
    if args.verify_only:
        with np.load(OUT/"predictions.npz") as original:
            for k, p in arrays.items():
                np.testing.assert_array_equal(original[k], p)
        print("Reproduced all predictions. Linear delta:", report["linear"]["delta"])
    else:
        save(OUT/"report.json", report)
        np.savez(OUT/"predictions.npz", **arrays)
