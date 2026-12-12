"""Frozen V1 confirmation diagnosis. Replay on CUDA, summarize on CPU with SciPy."""
import argparse
from collections import Counter
from pathlib import Path
import json

import numpy as np

from scripts.audit_ct_frozen import INPUT, MATRIX, PROTOCOL, RESULT, ROOT, check, digest, read

PLAN = Path("datasets/selections/ct_v2_p0.json")
REPORT = Path("datasets/evaluation/ct_independent_confirmation_report.json")
CFG = read(PLAN)
MODELS = CFG["conditions"]
SEEDS = CFG["seeds"]
GROUPS = CFG["components"]


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def verify_index(index, expected):
    check(index == expected and len(set(r["id"] for r in index)) == len(index), "window alignment")


def verify_components(loss, components):
    check(loss.dtype == components.dtype == np.float32 and components.shape == (len(loss), 7),
          "loss schema")
    check(np.isfinite(components).all() and (components >= 0).all(), "invalid component")
    np.testing.assert_allclose(loss, components.mean(axis=1, dtype=float),
                               rtol=8 * np.finfo(np.float32).eps, atol=0)


def verify_grid(rows, series):
    keys = Counter((r["series"], r["condition"], r["seed"]) for r in rows)
    check(keys == Counter((s, c, k) for s in series for c in MODELS for k in SEEDS), "seed grid")


def forward(model, data, frozen):
    import torch
    from scripts.run_ct_reconstruction import reconstruction_loss
    outputs = []
    for start in range(0, len(data["nodes"]), 16):
        batch = {k: torch.from_numpy(v[start:start + 16]).cuda() for k, v in data.items()}
        with torch.no_grad():
            pred, z = model(batch)
        # Recover the selected binary target from dBCE/dlogit = (p - target)/25.
        # This uses the frozen loss's actual joint assignment, including ties.
        nodes = pred["nodes"].requires_grad_()
        loss, comp = reconstruction_loss(pred, batch, model.permutations)
        grad, = torch.autograd.grad(comp[:, 0].sum(), nodes)
        logits = nodes.detach()[..., 7]
        selected = logits.sigmoid() - 25 * grad[..., 7]
        torch.testing.assert_close(selected, selected.round(), rtol=0, atol=1e-5)
        alive = selected.round().bool()
        choices = batch["node_mask"][:, :, model.permutations].transpose(1, 2)
        check((choices == alive[:, None]).flatten(2).all(-1).any(1).all().item(), "invalid assignment")
        bce = torch.nn.functional.binary_cross_entropy_with_logits
        cells = bce(logits, alive.float(), reduction="none")
        torch.testing.assert_close(cells.mean((1, 2)), comp[:, 0], rtol=1e-6, atol=1e-7)
        best = bce(logits[:, None].expand_as(choices), choices.float(),
                   reduction="none").mean((2, 3)).min(1).values
        for key, value in (("loss", loss), ("components", comp), ("embeddings", z)):
            np.testing.assert_array_equal(value.detach().cpu().numpy(), frozen[key][start:start+16])
        outputs.append(tuple(x.cpu().numpy() for x in (logits, alive, cells, best)))
    return [np.concatenate(parts) for parts in zip(*outputs)]


def replay(out):
    import torch
    from scripts.run_ct_reconstruction import ReconstructionModel, validate_inputs, GROUPS as order
    protocol, report, qa = read(PROTOCOL), read(REPORT), read(INPUT / "report.json")
    check(digest(PROTOCOL) == report["protocol_sha256"] and
          digest(INPUT / "report.json") == report["input_QA_sha256"], "receipts")
    code = "scripts/run_ct_reconstruction.py"
    check(digest(code) == protocol["inputs_sha256"][code] and list(order) == GROUPS, "model version")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cudnn.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.rnn.fp32_precision = "tf32"
    out.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in sorted({d["map"] for d in qa["demos"]}):
        arrays, index = [], []
        for demo in qa["demos"]:
            if demo["map"] != name:
                continue
            folder = INPUT / demo["match_id"]
            for file in ("features.npz", "sample_index.json"):
                check(digest(folder / file) == demo["output_sha256"][file], file)
            with np.load(ROOT / folder / "features.npz") as a:
                arrays.append(dict(a))
            index.extend(read(folder / "sample_index.json"))
        verify_index(index, read(RESULT / f"{name}_index.json"))
        data = {k: np.concatenate([a[k] for a in arrays]) for k in arrays[0]}
        validate_inputs(data)
        check(len(index) == len(data["nodes"]), name)
        for c in MODELS:
            for seed in SEEDS:
                checkpoint = MATRIX / f"G4__{name}" / f"{c}_{seed}.pt"
                check(digest(checkpoint) == protocol["checkpoint_sha256"][checkpoint.as_posix()], checkpoint)
                state = torch.load(ROOT / checkpoint, map_location="cpu", weights_only=True)
                check(state["condition"] == c, checkpoint)
                model = ReconstructionModel(c).cuda().eval()
                model.load_state_dict(state["state_dict"])
                file = f"{name}_{c}_{seed}.npz"
                check(digest(RESULT / file) == report["artifacts_sha256"][file], file)
                with np.load(ROOT / RESULT / file) as raw:
                    frozen = dict(raw)
                verify_components(frozen["loss"], frozen["components"])
                logits, alive, cells, best = forward(model, data, frozen)
                np.savez_compressed(out / file, logits=logits, alive=alive, cells=cells, best=best,
                                    ids=[r["id"] for r in index], counts=data["node_mask"].sum(-1))
                hashes[file] = digest(out / file)
        print(name, len(index), flush=True)
    check(len(hashes) == 36, "replay count")
    write(out / "receipt.json", dict(files=hashes, torch=str(torch.__version__),
                                     gpu=torch.cuda.get_device_name(), plan=digest(PLAN), source=digest(REPORT)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    replay(args.directory.resolve())
