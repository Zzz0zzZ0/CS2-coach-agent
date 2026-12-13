"""Development-only static distance tables and shared, unscaled features."""
from collections import defaultdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .common import require

SCALE = np.array([1., 1., 3.5])


def graph(areas):
    xyz = np.array([a[1] for a in areas], dtype=float)
    ids = {a[0]: i for i, a in enumerate(areas)}
    require(len(ids) == len(xyz) and np.isfinite(xyz).all(), "invalid nodes")
    edges, lower, upper = {}, defaultdict(list), defaultdict(list)

    def link(i, j, speed):
        cost = max(.05, np.linalg.norm(xyz[i] - xyz[j]) / speed)
        if i != j:
            edges[i, j] = min(cost, edges.get((i, j), np.inf))

    for i, (_, _, neighbors, above, below) in enumerate(areas):
        for uid in neighbors:
            j = ids[uid]
            if xyz[j, 2] - xyz[i, 2] <= 68:
                link(i, j, 250.)
        for ladder in above:
            lower[ladder].append(i)
        for ladder in below:
            upper[ladder].append(i)
    for key in lower.keys() & upper.keys():
        for i in lower[key]:
            for j in upper[key]:
                link(i, j, 120.)
                link(j, i, 120.)
    u, v = zip(*edges)
    g = csr_matrix((list(edges.values()), (u, v)), shape=(len(ids), len(ids)))
    return xyz, g, len(lower.keys() & upper.keys()), len(lower.keys() ^ upper.keys())


def tables(asset, name):
    xyz, g, ladders, unmatched = graph(asset["areas"])
    tree = cKDTree(xyz * SCALE)
    dist = dijkstra(g, directed=True).astype("float32")
    idx, eu, nav = {}, [], []
    stats = dict(ladders=ladders, unmatched_ladder_ids=unmatched, nodes=len(xyz),
                 directed_edges=g.nnz, unreachable_fraction=float(np.isinf(dist).mean()))
    for k in ("ct", "t", "A", "B"):
        points = np.asarray(asset["anchors"][k])
        _, snap = tree.query(points * SCALE)
        j = idx[k] = np.unique(snap)
        err = points - xyz[snap]
        stats[k] = dict(projected=j.tolist(), max_xy=float(np.linalg.norm(err[:, :2], axis=1).max()),
                        max_z=float(abs(err[:, 2]).max()))
        eu.append(np.linalg.norm(xyz[:, None] - xyz[j], axis=-1).min(axis=1) / 250.)
        nav.append((dist[j].min(axis=0) if k in ("ct", "t") else dist[:, j].min(axis=1)))
    require(len(set(np.concatenate(list(idx.values())))) == sum(map(len, idx.values())),
            "collapsed landmark groups")
    if name == "de_nuke":
        require(xyz[idx["A"], 2].min() > xyz[idx["B"], 2].max(), "Nuke levels")
    return tree, xyz, dist, np.stack(eu, axis=-1), np.stack(nav, axis=-1), stats


def transform(costs, alive):
    c, t, a, b = np.moveaxis(costs, -1, 0)
    x = np.stack([t-c, t+c, a-b, np.minimum(a, b)], axis=-1)
    x[~alive] = np.nan
    diff = np.full_like(x, np.nan)
    diff[:, 1:] = np.diff(x, axis=1)
    return np.concatenate([x, diff], axis=-1).astype("float32")


def surface_ids(asset, points):
    """Vectorized zero-XY V8 locator. Return -1 rather than snap across a gap."""
    tree = cKDTree(points[:, :2])
    best = np.full(len(points), np.inf)
    chosen = np.full(len(points), -1, dtype=int)
    order = sorted(range(len(asset["areas"])), key=lambda i: asset["areas"][i][0])
    for i in order:
        corners = np.asarray(asset["surfaces"][i], dtype=float)
        for j in range(1, len(corners) - 1):
            tri = corners[[0, j, j+1]]
            a, b, c = tri
            u, v = b-a, c-a
            det = u[0]*v[1] - u[1]*v[0]
            if abs(det) < 1e-8:
                continue
            low, high = tri[:, :2].min(0), tri[:, :2].max(0)
            near = tree.query_ball_point((low+high)/2, (high-low).max()/2 + 1e-8, p=np.inf)
            if not near:
                continue
            w = points[near] - a
            s = (w[:, 0]*v[1] - w[:, 1]*v[0]) / det
            t = (u[0]*w[:, 1] - u[1]*w[:, 0]) / det
            dz = abs(w[:, 2] - s*u[2] - t*v[2])
            ok = ((s >= -1e-9) & (t >= -1e-9) & (s+t <= 1+1e-9) &
                  (dz <= 64.) & (dz < best[near]))
            take = np.asarray(near)[ok]
            best[take], chosen[take] = dz[ok], i
    return chosen, best


def features(asset, name, pos, alive):
    require(pos.shape == (*alive.shape, 3) and alive.shape[1:] == (3, 5), "expected three CT frames")
    require(np.isfinite(pos[alive]).all() and alive.any(axis=2).all(), "invalid live position")
    tree, xyz, d, eu, nav, stats = tables(asset, name)
    pos = np.where(alive[..., None], pos, 0.)
    _, nearest = tree.query(pos[alive] * SCALE)
    delta = pos[alive] - xyz[nearest]
    stats["legacy_centroid_xy_p95"] = float(np.percentile(np.linalg.norm(delta[:, :2], axis=1), 95))
    idx = np.full(alive.shape, -1, dtype=int)
    idx[alive], dz = surface_ids(asset, pos[alive])
    located = idx >= 0
    require(located.any(), "no usable surfaces")
    stats["surface_abs_z_p95"] = float(np.percentile(dz[np.isfinite(dz)], 95))
    stats["unlocated"] = int((alive & ~located).sum())
    stats["unlocated_by_frame"] = (alive & ~located).sum(axis=(0, 2)).tolist()
    idx[~located] = 0  # placeholder only, masked before returning both representations
    ok = np.isfinite(nav)
    out = {k: transform(np.where(ok, table, np.nan)[idx], located)
           for k, table in [("node_e", eu), ("node_n", nav)]}
    pairs = located[..., :, None] & located[..., None, :] & ~np.eye(5, dtype=bool)
    fwd = d[idx[..., :, None], idx[..., None, :]]
    rev = fwd.swapaxes(-1, -2)
    edge = np.stack([np.minimum(fwd, rev), np.maximum(fwd, rev)], axis=-1)
    straight = np.linalg.norm(xyz[idx][..., :, None, :] - xyz[idx][..., None, :, :], axis=-1) / 250.
    valid = np.isfinite(edge) & pairs[..., None]
    out["edge_n"] = np.where(valid, edge, np.nan)
    out["edge_e"] = np.where(valid, straight[..., None], np.nan).astype("float32")
    stats["live_missing_landmark"] = int((~ok[idx][located]).any(axis=1).sum())
    stats["pairs_missing_direction"] = int((pairs & ~np.isfinite(fwd)).sum())
    stats["live_points"] = int(alive.sum())
    stats["ordered_pairs"] = int(pairs.sum())
    z = pos[..., 2]
    rel = z - z.sum(axis=2, keepdims=True) / alive.sum(axis=2, keepdims=True)
    move = np.zeros_like(pos)
    move[:, 1:] = np.diff(pos, axis=1)
    out["common"] = np.stack([rel, np.linalg.norm(move[..., :2], axis=-1), move[..., 2]], axis=-1).astype("float32")
    out["common"][~alive] = 0.
    out["alive"] = alive
    for prefix in ("node", "edge"):
        require(np.array_equal(np.isnan(out[prefix + "_n"]), np.isnan(out[prefix + "_e"])),
                "nonmatching masks")
    return out, stats
