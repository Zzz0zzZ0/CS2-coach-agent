"""A3: learn pooling weights over GRU tracks at each observed time."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

from scripts.run_ct_v2_counts import DEV, FOLDS, v1

BASE = {"graph_gru_attention": "graph_gru", "mlp_gru_attention": "mlp_gru"}


class AttentionModel(v1.ReconstructionModel):
    def __init__(self, condition):
        super().__init__(BASE[condition])
        self.scorer = nn.Parameter(torch.zeros(64))

    def encode(self, batch):
        n = len(batch["nodes"])

        def weight(module, inputs, outputs):
            sequences, hidden = outputs
            tracks = sequences.unflatten(0, (n, -1))
            logits = tracks @ self.scorer
            # V1 takes a mean after the GRU. Rescale to implement a weighted sum.
            weights = logits.softmax(dim=1) * tracks.size(1)
            return (tracks * weights[..., None]).flatten(0, 1), hidden

        hook = self.gru.register_forward_hook(weight)
        try:
            return super().encode(batch)
        finally:
            hook.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("run_name")
    args = parser.parse_args()
    cfg = json.loads(args.protocol.read_bytes())
    if not args.run_name.isidentifier() or set(cfg["conditions"]) != set(BASE):
        parser.error("Use a fresh run name and both A3 conditions")
    for key in ("scripts/run_ct_v2_attention.py", "scripts/run_ct_v2_counts.py"):
        if cfg["input_sha256"].get(key) != v1.sha(v1.ROOT / key):
            parser.error(f"Implementation hash mismatch for {key}")
    argv = [sys.argv[0], "--protocol", str(args.protocol), "--input-dir", str(v1.ROOT / DEV),
            "--run-dir", str(v1.ROOT / FOLDS), "--output-dir",
            str(v1.ROOT / "output/tagnet/ct_v2" / args.run_name)]
    with patch.object(sys, "argv", argv), patch.object(v1, "ReconstructionModel", AttentionModel), \
            patch.dict(v1.CONDITIONS, {k: v1.CONDITIONS[v] for k, v in BASE.items()}):
        v1.main()


if __name__ == "__main__":
    main()
