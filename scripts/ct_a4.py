"""A4 three-frame graph. The original scalar bias is retained."""
import torch
from torch import nn
from scripts.run_ct_v2_scale import ScaleModel


class EdgeMessage(ScaleModel):
    def __init__(self):
        super().__init__("graph")
        for layer in self.layers:
            layer["message"] = nn.Linear(1, 64, bias=False)

    def prefix_states(self, b):
        alive = b["alive"]
        n = len(alive)
        known = b["known"] & alive
        mask = torch.cat([known[..., None].expand(-1, -1, -1, 5), alive[..., None]], -1)
        region = b["region"].masked_fill(~known[..., None], 0)
        x = torch.cat([region, alive[..., None], mask, alive[..., None]], -1).flatten(0, 1)
        pairs = b["pairs"] & alive[..., None] & alive[..., None, :]
        edge = b["distance"].masked_fill(~pairs, 0).flatten(0, 1)
        valid = alive.flatten(0, 1)
        tracks = self.encoder(x) * valid[..., None]
        for layer in self.layers:
            scores = layer["query"](tracks) @ layer["key"](tracks).transpose(-1, -2) / 8
            scores = scores + layer["edge"](edge[..., None]).squeeze(-1)
            attn = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
            # A bias-free linear map commutes with the attention-weighted sum.
            message = layer["message"]((attn * edge).sum(-1, keepdim=True))
            tracks = layer["norm"](tracks + attn @ layer["value"](tracks) + message)
            tracks = layer["ffn_norm"](tracks + layer["ffn"](tracks)) * valid[..., None]
        shift = (~alive).float().mean(-1)[..., None, None] * self.direction
        tracks = (tracks.reshape(n, 3, -1, 64) + shift).transpose(1, 2)
        states = self.gru(tracks.flatten(0, 1))[0]
        return states.reshape(n, -1, 3, 64).mean(1)

    def forward(self, b):
        z = self.prefix_states(b)[:, -1]
        return self.decoder(z).reshape(len(z), 3, 40), z


def build_a4(task, family, seed):
    if (task, family) != ("three", "a4"):
        raise ValueError("A4 only")
    torch.manual_seed(seed)
    return EdgeMessage()
