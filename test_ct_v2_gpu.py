"""CPU-only checks of the exported synthetic GPU benchmark."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from scripts.benchmark_ct_v2_gpu import cell


def test_gpu_cell_receipt():
    src = cell()
    report = json.loads(Path("datasets/evaluation/ct_v2_gpu_benchmark.json").read_bytes())
    assert hashlib.sha256(src.encode()).hexdigest() == report["cell_sha256"]
    assert all(len(row) == 3 and min(row) > 0 for device in report["devices"]
               for row in device["windows_per_second"])


def test_gpu_cell_matches_a1():
    torch = pytest.importorskip("torch")
    from scripts.run_ct_v2_counts import CountModel, v1

    tree = ast.parse(cell())
    # Exercise the exported definitions without starting a GPU benchmark.
    assert ast.unparse(tree.body.pop()) == "benchmark()"
    scope = {}
    exec(compile(tree, "<benchmark>", "exec"), scope)
    alive = torch.ones(2, 5, 5, dtype=torch.bool)
    alive[1, 2:, 0] = False
    batch = dict(nodes=torch.zeros(2, 5, 5, 15), edges=torch.zeros(2, 5, 5, 5, 3),
                 node_mask=alive, node_feature_mask=alive[..., None].expand(-1, -1, -1, 15),
                 pair_mask=alive[..., None] & alive[..., None, :] & ~torch.eye(5, dtype=torch.bool))
    with torch.no_grad():
        for name in ("graph_gru_count", "mlp_gru_count"):
            model = CountModel(name)
            model.count_direction.fill_(.25)
            other = scope["CountModel"](name)
            other.load_state_dict(model.state_dict())
            pred, z = model(batch)
            exported, z_exported = other(batch)
            torch.testing.assert_close(z, z_exported, rtol=0, atol=0)
            torch.testing.assert_close(v1.reconstruction_loss(pred, batch, model.permutations),
                                       scope["reconstruction_loss"](exported, batch, other.permutations),
                                       rtol=0, atol=0)
