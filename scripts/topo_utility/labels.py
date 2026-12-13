"""Labels and clock diagnostics. None of this module supplies spatial features."""
import numpy as np
import pandas as pd

from .common import KEY, require


def classify(rows, kills, complete):
    y = pd.Series(0, index=rows, dtype="int8")
    future = kills[(kills.tick > 1280) & (kills.tick <= 2240)]
    unknown = future.a.isna() | future.v.isna()
    y.loc[~y.index.isin(complete)] = -1
    y.loc[future.row[unknown].unique()] = -1
    y.loc[future.row[~unknown & future.a.ne(future.v)].unique()] = 1
    return y


def first_side(kills, rows, anchors):
    future = kills[(kills.tick > 1280) & (kills.tick <= 2880)]
    candidates = future[future.a.ne(future.v) | future.a.isna() | future.v.isna()]
    first = candidates[candidates.tick == candidates.groupby("row").tick.transform("min")]
    first = first[~first.row.duplicated(keep=False)].dropna(subset=["a", "v", "ax", "ay", "vx", "vy"])
    side = pd.Series(-1, index=rows.row, dtype="int8")
    for name, part in first.groupby(first.row.map(rows.set_index("row").map_name)):
        xy = (part[["ax", "ay"]].to_numpy() + part[["vx", "vy"]].to_numpy()) / 2
        distances = []
        for site in ("A", "B"):
            delta = xy[:, None, :] - np.asarray(anchors[name][site])[None, :, :2]
            distances.append(np.linalg.norm(delta, axis=-1).min(axis=1))
        a, b = distances
        side.loc[part.row] = np.select([a < b, b < a], [1, 0], default=-1).astype("int8")
    return side


def labels(rows, frames, slots, events, anchors):
    z = events.merge(rows[KEY + ["row", "freeze_end", "end"]], on=KEY, validate="many_to_one")
    ticks = z.time * 64
    require(np.isfinite(ticks).all() and (ticks % 1 == 0).all(), "off-tick event")
    z["tick"] = ticks.astype("int64")
    require(z.post_end.eq(z.tick + z.freeze_end > z.end).all(), "post-end inconsistency")
    ends = z[z.type == "end"]
    require(not ends.row.duplicated().any() and (ends.freeze_end + ends.tick == ends.end).all(),
            "round end clock")
    raw = z[z.type == "kill"]
    k = raw[(raw.tick >= 0) & ~raw.post_end].drop_duplicates(
        ["row", "tick", "a_slot", "v_slot", "ax", "ay", "vx", "vy"]).copy()
    for key in ["a", "v"]:
        lookup = slots[["row", "slot", "side"]].rename(columns={"slot": key + "_slot", "side": key})
        k = k.merge(lookup, on=["row", key + "_slot"], how="left", validate="many_to_one")
    victims = k[k.v.notna()][["row", "v_slot", "tick"]].rename(columns={"v_slot": "slot"})
    q = frames[["row", "t", "slot", "alive"]].merge(victims, on=["row", "slot"], how="left",
                                                       validate="many_to_one")
    mismatch = q.alive != (q.tick.fillna(np.inf) > q.t * 64)
    # An unresolved victim can explain a missing death, never an early death of a known slot.
    unknown = k[k.v.isna()]
    require((~q.alive[mismatch] & q.tick[mismatch].isna()).all(), "unresolved snapshot/death clock")
    for second in (10, 15, 20):
        missing = q[mismatch & q.t.eq(second)].groupby("row").size()
        expected = unknown[unknown.tick <= second * 64].groupby("row").size()
        require(missing.equals(expected), "unresolved victim count")
    labels = classify(rows.row, k, ends.row)
    rows["y15"] = rows.row.map(labels)
    rows["side_a"] = rows.row.map(first_side(k, rows, anchors))
    rows["no_prior"] = ~rows.row.isin(k.row[k.tick <= 1280])
    rows["full_at_20"] = rows.row.map(frames[frames.t == 20].groupby("row").alive.sum()).eq(10)
    return dict(pre_freeze=int((raw.tick < 0).sum()), post_end=int(raw.post_end.sum()),
                post_end_y15=int((raw.post_end & raw.tick.between(1281, 2240)).sum()),
                missing_end=int(len(rows) - len(ends)), frames=len(q),
                unresolved_victim_frames=int(mismatch.sum()), unknown=int((rows.y15 < 0).sum()))
