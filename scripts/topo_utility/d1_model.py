"""Self-contained CPU replay and Colab T4 training code. No target data."""
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def digest_arrays(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def normalize(x, tr):
    train = x[tr].reshape(-1, x.shape[-1])
    median = np.nanmedian(train, axis=0)
    filled = np.where(np.isnan(train), median, train)
    mean = filled.mean(axis=0, dtype=np.float64).astype("f")
    std = filled.std(axis=0, dtype=np.float64).astype("f")
    stats = np.stack([median, mean, std])
    if not np.isfinite(stats).all():
        raise ValueError("invalid source statistics")
    return stats


def tensors(raw, arm, tr, ids, state=None):
    alive = raw["alive"]
    common = np.where(alive[..., None], raw["common"], np.nan)
    node = np.concatenate([raw["node_" + arm[0].lower()], common], axis=-1)
    edge = raw["edge_" + arm[1].lower()]
    if state is None:
        state = [normalize(x, tr) for x in (node, edge)]
    data = []
    for x, (median, mean, std) in zip((node, edge), state):
        x = x[ids]
        ok = np.isfinite(x)
        z = (np.where(ok, x, median) - mean) / np.maximum(std, 1e-6)
        data.append(torch.from_numpy(np.concatenate([z, ok], axis=-1)))
    return (*data, torch.from_numpy(alive[ids])), state


class Graph(nn.Module):
    def __init__(self):
        super().__init__()
        self.node = nn.Linear(22, 64)
        self.edge = nn.Linear(4, 64, bias=False)
        self.update = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 64))
        self.gru = nn.GRU(65, 64, batch_first=True)
        self.head = nn.Linear(64, 1)

    def encode(self, x, e, a):
        h = F.relu(self.node(x)).masked_fill(~a.unsqueeze(-1), 0)
        pair = a[..., :, None] & a[..., None, :] & e[..., 2:].bool().any(-1)
        pair = pair & ~torch.eye(5, dtype=torch.bool, device=a.device)
        msg = F.relu(h.unsqueeze(-3) + self.edge(e)).masked_fill(~pair.unsqueeze(-1), 0)
        pooled = msg.sum(-2) / pair.sum(-1, keepdim=True).clamp_min(1)
        h = (h + self.update(torch.cat((h, pooled), -1))).masked_fill(~a.unsqueeze(-1), 0)
        count = a.sum(-1, keepdim=True)
        seq = torch.cat([h.sum(-2) / count.clamp_min(1), count / 5], -1)
        return self.gru(seq)[0].masked_fill(count == 0, 0)

    def forward(self, x, e, a):
        return self.head(self.encode(x, e, a)[:, -1]).squeeze(-1)


def schedule(fold, size):
    rng = np.random.default_rng(42 + fold)
    order = rng.permutation(["EE", "NN"]).tolist()
    return order, [rng.permutation(size) for _ in range(18)]


def job(raw, fold, arm, tr, va, out, stream):
    order, batches = schedule(fold, len(tr))
    start = time.monotonic()
    (x, e, a), stats = tensors(raw, arm, tr, np.r_[tr, va])
    torch.random.default_generator.manual_seed(42)
    model = Graph()
    init = digest_arrays([v.numpy() for v in model.state_dict().values()])
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001, fused=True)
    x, e, a, y = [v.cuda() for v in (x, e, a, torch.from_numpy(raw["y"][np.r_[tr, va]]))]
    val = slice(len(tr), None)
    history, best, selected = [], float("inf"), None
    steps = 0
    for epoch, perm in enumerate(batches, 1):
        model.train()
        for ids in torch.as_tensor(perm, device="cuda").split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[ids], e[ids], a[ids]), y[ids])
            loss.backward()
            opt.step()
            steps += 1
            yield
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(*args) for args in zip(*(v[val].split(512) for v in (x, e, a)))])
            score = F.binary_cross_entropy_with_logits(logits, y[val]).item()
            if not np.isfinite(score):
                raise ValueError("nonfinite validation")
            history.append(score)
            if score < best:
                best, selected, saved = score, epoch, copy.deepcopy(model.state_dict())
    stream.synchronize()
    name = f"f{fold}_{arm}"
    report = dict(fold=fold, arm=arm, order=order, seed=42, init=init, batches=digest_arrays(batches),
                  steps=steps, params=sum(p.numel() for p in model.parameters()), selected=selected,
                  seconds=time.monotonic()-start, validation=history, precision="FP32")
    weights = {k+"_"+n: v.detach().cpu().numpy() for k, state in
               [("best", saved), ("last", model.state_dict())] for n, v in state.items()}
    np.savez(out / (name+".npz"), node=stats[0], edge=stats[1], **weights)
    (out / (name+".json")).write_text(json.dumps(report))
    print(name, steps, selected, round(report["seconds"], 2), flush=True)


def run(raw, fingerprint):
    gpu = torch.cuda.get_device_name()
    if "T4" not in gpu:
        raise RuntimeError("T4 required")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path("d1_results")
    out.mkdir()
    meta = dict(gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda, payload=fingerprint,
                groups=[])
    for group in [[0], [1, 2, 3, 4, 5]]:
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        streams = {i: torch.cuda.Stream() for i in group}
        for turn in range(2):
            pending = {}
            for i in group:
                tr, va = raw[f"train{i}"], raw[f"validation{i}"]
                arm = schedule(i, len(tr))[0][turn]
                pending[i] = job(raw, i, arm, tr, va, out, streams[i])
            while pending:
                for i in list(pending):
                    with torch.cuda.stream(streams[i]):
                        if next(pending[i], False) is False:
                            del pending[i]
        torch.cuda.synchronize()
        info = dict(folds=group, seconds=time.monotonic()-start, peak=torch.cuda.max_memory_allocated())
        meta["groups"].append(info)
        print(info, flush=True)
    meta["files"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    (out/"receipt.json").write_text(json.dumps(meta))
