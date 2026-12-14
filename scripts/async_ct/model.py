"""CPU reference replay for one active round. No labels or opponent input."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from scripts.topo_utility.common import DEV, load, require

TYPES = ("flash", "he", "molotov", "smoke")
REGIONS = ("A", "B", "other", "dead")


def query(root, rid, cutoff, dense=False):
    def table(name):
        filters = [("rid", "=", rid)]
        if name != "rounds":
            filters.append(("available", "<=", cutoff))
        return pd.read_parquet(root/(name+".parquet"), filters=filters)

    row, = table("rounds").itertuples(index=False)
    p = table("high") if dense else pd.DataFrame()
    if p.empty:
        p = table("sparse")
    anchors = load(DEV/"static"/(row.map_name+".json"))["anchors"]
    return encode(p, table("events"), row.freeze_end, cutoff, anchors)


def distances(x, anchors):
    return np.stack([np.linalg.norm(x[..., None, :] - np.asarray(anchors[s])[:, :x.shape[-1]],
                                   axis=-1).min(-1)/1000 for s in ("A", "B")], axis=-1)


def encode(p, u, start, cutoff, anchors):
    require(start <= cutoff, "before freeze end")
    p, u = [f[f.available <= cutoff].copy() for f in (p, u)]
    for f in (p, u):
        require((f.tick >= start).all() and (f.available >= f.tick).all(), "invalid clock")
    require(not p.duplicated(["slot", "tick"]).any(), "ambiguous position")
    times = np.unique(np.r_[p.available, u.available, cutoff]).astype(np.int64)
    clock = np.stack([times-start, np.diff(times, prepend=start)], axis=1)/64
    # known, alive, valid, age, anchor distances, fresh observation
    state = np.zeros((len(times), 5, 7))
    for j, (_, g) in enumerate(p.groupby("slot")):
        g = g.sort_values(["available", "tick"])
        # Late old observations cannot replace newer ones. Death is absorbing.
        g = g[g.tick.eq(g.tick.cummax()) | ~g.alive]
        ix = g.available.to_numpy().searchsorted(times, side="right")-1
        seen = ix >= 0
        h = g.iloc[ix[seen]]
        alive = g.alive.cummin().to_numpy()[ix[seen]]
        xyz = h[["X", "Y", "Z"]].to_numpy()
        valid = alive & h.valid.to_numpy() & np.isfinite(xyz).all(1)
        state[seen, j, :4] = np.column_stack([
            np.ones(len(h)), alive, valid, (times[seen]-h.tick.to_numpy())/64])
        state[seen, j, 4:6] = distances(np.where(valid[:, None], xyz, 0), anchors)*valid[:, None]
        state[seen, j, 6] = times[seen] == h.available.to_numpy()
    # Pool unordered simultaneous events after the shared event encoder.
    u = u.sort_values(["available", "tick", "slot", "type", "x0", "y0"])
    xy = u[["x0", "y0"]].to_numpy()
    ok = np.isfinite(xy).all(1)
    kind = np.eye(4)[[TYPES.index(k) for k in u.type]]
    events = np.column_stack([kind, (u.available-u.tick)/64, ok,
                              distances(np.where(ok[:, None], xy, 0), anchors)*ok[:, None]])
    return (*(torch.tensor(x, dtype=torch.float32) for x in (state, events, clock)),
            torch.from_numpy(times.searchsorted(u.available.to_numpy())))


class BeliefRisk(nn.Module):
    def __init__(self):
        super().__init__()
        self.space = nn.Sequential(nn.Linear(7, 16), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(8, 16), nn.SiLU())
        self.memory = nn.GRU(34, 32)
        self.belief = nn.Linear(32, len(REGIONS))
        self.risk = nn.Linear(32 + len(REGIONS), 1)

    def forward(self, state, events, clock, index):
        players = (self.space(state)*state[:, :, :1]).sum(1)
        actions = torch.zeros_like(players).index_add(0, index, self.action(events))
        history, _ = self.memory(torch.cat([players, actions, clock], dim=1))
        h = history[-1]
        prob = self.belief(h).softmax(0)
        return prob, self.risk(torch.cat([h, prob])).sigmoid()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    model = BeliefRisk().eval()
    root = DEV/"async_v1/inputs"
    with torch.inference_mode():
        for row in pd.read_parquet(root/"rounds.parquet").groupby("map_name").head(1).itertuples():
            args = query(root, row.rid, row.freeze_end+1280, dense=True)
            b, risk = model(*args)
            torch.testing.assert_close(b.sum(), torch.tensor(1.))
            require(0 < risk.item() < 1, "invalid risk")
            print(row.map_name, len(args[0]), len(args[1]))
