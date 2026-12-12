"""Build a standalone Colab cell from the frozen A1 model and synthetic data only."""
import argparse
import ast
import hashlib
import inspect
from pathlib import Path


def benchmark():
    import hashlib
    import statistics
    import time
    import warnings

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU before running this cell")
    torch.set_num_threads(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)

    def run(name, size):
        torch.manual_seed(42)
        model = CountModel(name).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        def sample(channels, tag):
            raw = hashlib.shake_256(tag).digest(size * 25 * channels)
            return torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(size, 5, 5, channels)

        xyz = sample(3, b"xyz").double() / 256
        alive = torch.ones(size, 5, 5, dtype=torch.bool)
        alive[::5, 3:, 0] = False
        pair = alive.unsqueeze(-1) & alive.unsqueeze(-2) & ~torch.eye(5, dtype=torch.bool)
        nodes = sample(15, b"nodes").float() / 256
        nodes[..., :5] = F.one_hot(sample(1, b"region").squeeze(-1).long() % 5, 5)
        nodes[..., 7] = alive
        nodes[..., 10:13] = F.one_hot(sample(1, b"ground").squeeze(-1).long() % 3, 3)
        nodes[~alive] = 0
        nodes[:, 0, :, 13:] = 0
        mask = alive.unsqueeze(-1).expand_as(nodes).clone()
        mask[:, 0, :, 13:] = False
        delta = xyz.unsqueeze(-2) - xyz.unsqueeze(-3)
        edges = torch.stack([delta.norm(dim=-1), delta[..., :2].norm(dim=-1), delta[..., 2].abs()], -1)
        batch = dict(nodes=nodes, edges=edges.float() * pair[..., None], node_mask=alive,
                     node_feature_mask=mask, pair_mask=pair)
        key = hashlib.sha256(b"".join(v.numpy().tobytes() for v in batch.values())).hexdigest()[:10]
        batch = {k: v.cuda() for k, v in batch.items()}

        def step():
            opt.zero_grad(set_to_none=True)
            pred, _ = model(batch)
            loss = reconstruction_loss(pred, batch, model.permutations)[0].mean()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            if not torch.isfinite(norm):
                raise RuntimeError("nonfinite gradient")
            opt.step()
            return loss.item()

        torch.cuda.reset_peak_memory_stats()
        for _ in range(10):
            step()
        rates = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(30):
                step()
            torch.cuda.synchronize()
            rates.append(round(30 * size / (time.perf_counter() - start)))
        print(name.split("_")[0], size, key, rates, statistics.median(rates),
              round(torch.cuda.max_memory_allocated() / 2**20), flush=True)

    print("family batch input windows/s median MiB", flush=True)
    for size in (16, 128):
        for name in ("graph_gru_count", "mlp_gru_count"):
            run(name, size)
    print("DONE", flush=True)


def cell():
    root = Path(__file__).resolve().parent

    def definitions(file, names):
        src = (root / file).read_text(encoding="utf8")
        parts = {}
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                key = node.targets[0].id
            elif isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                key = node.name
            else:
                continue
            if key in names:
                parts[key] = ast.get_source_segment(src, node)
        return "\n\n".join(parts[k] for k in names)

    base = definitions("run_ct_reconstruction.py", ["CONDITIONS", "ReconstructionModel", "reconstruction_loss"])
    counts = definitions("run_ct_v2_counts.py", ["BASE", "CountModel"])
    return "\n\n".join(["from itertools import permutations\nimport torch\nfrom torch import nn\n"
                         "from torch.nn import functional as F", base,
                         counts.replace("v1.ReconstructionModel", "ReconstructionModel"),
                         inspect.getsource(benchmark), "benchmark()"]) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    dest = parser.parse_args().output
    content = cell().encode()
    with dest.open("xb") as f:
        f.write(content)
    print(hashlib.sha256(content).hexdigest())
