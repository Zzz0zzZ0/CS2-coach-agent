"""A1: zero-initialized team count signal at the input to the frozen-design GRU."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

from scripts import run_ct_reconstruction as v1

BASE = {"graph_gru_count": "graph_gru", "mlp_gru_count": "mlp_gru"}
DEV = Path("output/tagnet/ct_deployment_inputs_p1_v03")
FOLDS = Path("output/tagnet/ct_grouped_confirmation_v7")


class CountModel(v1.ReconstructionModel):
    def __init__(self, condition):
        super().__init__(BASE[condition])
        self.count_direction = nn.Parameter(torch.zeros(64))

    def encode(self, batch):
        # All tracks of a window receive the same fraction at that time.
        # No target, future count or label is passed to the decoder.
        missing = (~batch["node_mask"]).float().mean(-1)

        def inject(module, inputs):
            tracks, = inputs
            x = tracks.unflatten(0, (len(missing), -1))
            shift = missing[:, None, :, None] * self.count_direction
            return ((x + shift).flatten(0, 1),)

        hook = self.gru.register_forward_pre_hook(inject)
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
        parser.error("Use a fresh run name and both A1 conditions")
    if cfg["input_sha256"].get("scripts/run_ct_v2_counts.py") != v1.sha(Path(__file__)):
        parser.error("A1 implementation hash mismatch")
    # Use the unchanged V1 optimizer, guardrails, selection and loss in this process only.
    argv = [sys.argv[0], "--protocol", str(args.protocol), "--input-dir", str(v1.ROOT / DEV),
            "--run-dir", str(v1.ROOT / FOLDS), "--output-dir",
            str(v1.ROOT / "output/tagnet/ct_v2" / args.run_name)]
    with patch.object(sys, "argv", argv), patch.object(v1, "ReconstructionModel", CountModel), \
            patch.dict(v1.CONDITIONS, {k: v1.CONDITIONS[v] for k, v in BASE.items()}):
        v1.main()


if __name__ == "__main__":
    main()
