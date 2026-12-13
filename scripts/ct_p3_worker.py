"""Portable P3 worker. Dependencies are bundled by build_ct_p3_colab."""
import json
import time
import copy
from pathlib import Path
import numpy as np
import torch


def ablate(b):
    mask = b["node_feature_mask"].clone()
    mask[..., 6] = False
    return dict(b, node_feature_mask=mask)


def plateau(history):
    return len(history) >= 31 and min(history[-15:]) >= .995 * min(history[:-15])


def run_queue(runtime, payload, out, smoke=False, folds=tuple(range(6)), a4=False):
    if not folds or len(set(folds)) != len(folds) or not set(folds) <= set(range(6)):
        raise ValueError("invalid fold assignment")
    out = Path(out)
    out.mkdir(exist_ok=True)
    device = "cpu" if smoke else "cuda"
    torch.set_num_threads(1)
    started = time.monotonic()
    if not smoke:
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    meta = json.loads(str(payload["meta"]))
    for task in (("three",) if a4 else ("five", "three")):
        five = task == "five"
        data = {k.split("_", 1)[1]: torch.as_tensor(payload[k], device=device)
                for k in payload.files if k.startswith(task + "_") and k != task + "_ids"}
        ids = payload[task + "_ids"]
        size = 16 if five else 128
        for i, fold in enumerate(meta[task][:1] if smoke else meta[task]):
            if not smoke and i not in folds:
                continue
            tr = fold["train"]
            for seed in ([0] if smoke else [0, 1, 42]):
                families = ["graph", "mlp"] if five else ["graph", "mlp", "wide"]
                for family in (["a4"] if a4 else families):
                    for drop in ([False, True] if five else [False]):
                        name = f"{task}_{i}_{seed}_{family}_{int(drop)}"
                        path = out / (name + ".pt")
                        if path.exists():
                            continue
                        net = runtime.build(task, family, seed).to(device)
                        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
                        stream = runtime.indices(task, tr, seed)
                        period = (len(tr)+15)//16 if five else 100
                        history, best = [], float("inf")

                        def forward(ix):
                            b = {k: v[ix] for k, v in data.items()}
                            if not five:
                                return runtime.components(net, b)
                            pred, z = net(ablate(b) if drop else b)
                            return runtime.reconstruction_loss(pred, b, net.permutations)[1], z

                        @torch.no_grad()
                        def evaluate(ix):
                            net.eval()
                            a, z = zip(*(forward(ix[j:j+size]) for j in range(0, len(ix), size)))
                            return torch.cat(a).cpu(), torch.cat(z).cpu()

                        for epoch in range(1 if smoke else (100 if five else 155)):
                            net.train()
                            for _ in range(1 if smoke else period):
                                opt.zero_grad(set_to_none=True)
                                forward(next(stream))[0].mean().backward()
                                torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
                                opt.step()
                            va = fold["validation"]
                            val = float(runtime.weights(ids[va]) @ evaluate(va)[0].numpy().mean(1))
                            if not np.isfinite(val):
                                raise ValueError(name)
                            history.append(val)
                            if val < best:
                                best, state = val, copy.deepcopy(net.state_dict())
                            if not five and plateau(history):
                                break
                            if time.monotonic()-started > 18000:
                                raise TimeoutError(name)
                        net.load_state_dict(state)
                        parts, z = evaluate(fold["test"])
                        record = dict(history=history, state={k:v.cpu() for k,v in state.items()},
                                      parts=parts, plateau=not five and plateau(history))
                        if five:
                            record["z"] = evaluate(list(range(len(ids))))[1]
                        torch.save(record, path.with_suffix(".tmp"))
                        path.with_suffix(".tmp").replace(path)
                        print(name, len(history), best, record["plateau"], flush=True)
        del data
    if not smoke and len(list(out.glob("*.pt"))) != (3 if a4 else 21) * len(folds):
        raise ValueError("incomplete queue")
