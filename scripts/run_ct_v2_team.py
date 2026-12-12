"""A2: add a team state that reads mean inputs using the original GRU."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

from scripts.run_ct_v2_counts import DEV, FOLDS, v1

BASE = {"graph_gru_team": "graph_gru", "mlp_gru_team": "mlp_gru"}


class TeamModel(v1.ReconstructionModel):
    def __init__(self, condition):
        super().__init__(BASE[condition])
        self.team_initial = nn.Parameter(torch.zeros(1, 1, 64))
        self.team_projection = nn.Parameter(torch.zeros(64, 64))

    def encode(self, batch):
        n = len(batch["nodes"])
        pooled = []

        def collect(module, inputs):
            tracks, = inputs
            pooled.append(tracks.unflatten(0, (n, -1)).mean(1))

        hook = self.gru.register_forward_pre_hook(collect)
        try:
            _, states = super().encode(batch)
        finally:
            hook.remove()
        initial = self.team_initial.expand(1, n, 64).contiguous()
        team, _ = self.gru(pooled[0], initial)
        states = states + team @ self.team_projection
        return states[:, -1], states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("run_name")
    args = parser.parse_args()
    cfg = json.loads(args.protocol.read_bytes())
    if not args.run_name.isidentifier() or set(cfg["conditions"]) != set(BASE):
        parser.error("Use a fresh run name and both A2 conditions")
    for key in ("scripts/run_ct_v2_team.py", "scripts/run_ct_v2_counts.py"):
        if cfg["input_sha256"].get(key) != v1.sha(v1.ROOT / key):
            parser.error(f"Implementation hash mismatch for {key}")
    argv = [sys.argv[0], "--protocol", str(args.protocol), "--input-dir", str(v1.ROOT / DEV),
            "--run-dir", str(v1.ROOT / FOLDS), "--output-dir",
            str(v1.ROOT / "output/tagnet/ct_v2" / args.run_name)]
    with patch.object(sys, "argv", argv), patch.object(v1, "ReconstructionModel", TeamModel), \
            patch.dict(v1.CONDITIONS, {k: v1.CONDITIONS[v] for k, v in BASE.items()}):
        v1.main()


if __name__ == "__main__":
    main()
