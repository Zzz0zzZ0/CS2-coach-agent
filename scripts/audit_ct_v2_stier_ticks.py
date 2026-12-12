"""Read-only pilot on the first official S-Tier raw map. No extraction to source directories."""
import argparse
import hashlib
import io
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from app.services.ct_deployment_service import deployment_sequence
from scripts.prepare_ct_v2_stier import (CFG, KEY, PLAN, PLAYER, POSITION_COLUMNS, ROUND_COLUMNS, XYZ,
                                          align, check, digest, read, source, write)

PILOT = CFG["pilot"]
TICK_COLUMNS = ["tick", "round_num", "steamid", "health", "current_equip_value", "place", "side"] + XYZ


def verified_ticks(folder, part):
    check(digest(folder / "meta.tar") == PILOT["meta_sha256"], "metadata archive")
    check((folder / "prefix.tar").stat().st_size == PILOT["prefix_bytes"], "prefix size")
    path = part.removeprefix("/root/autodl-tmp/cs2/") + "/ticks.parquet"
    root, upload, relative = path.split("/", 2)
    with tarfile.open(folder / "meta.tar") as meta:
        file = meta.extractfile(f"{root}/{upload}/" + relative.split("/")[0] + "/files.csv")
        manifest = pd.read_csv(io.BytesIO(file.read()))
        match = manifest[manifest.path == relative]
        check(len(match) == 1, "raw manifest path")
        expected = match.iloc[0]
    with tarfile.open(folder / "prefix.tar") as raw:
        for item in raw:
            if item.name == path:
                check(item.isfile() and item.size == expected["bytes"], "tick file size")
                payload = raw.extractfile(item).read()
                check(hashlib.sha256(payload).hexdigest() == expected.sha256, "tick checksum")
                return pd.read_parquet(io.BytesIO(payload), columns=TICK_COLUMNS), expected.sha256
    raise ValueError("pilot ticks missing")


def extract(pool, slots, ticks):
    query = pool[KEY + ["freeze_end", "part_round_num"]].merge(
        pd.DataFrame({"t": PILOT["seconds"]}), how="cross")
    query["tick"] = query.freeze_end + 64 * query.t
    ct = ticks.loc[ticks.side == "ct", TICK_COLUMNS].copy()
    ct["steamid"] = ct.steamid.astype(str)
    sampled = query.merge(ct, left_on=["tick", "part_round_num"], right_on=["tick", "round_num"],
                          validate="one_to_many")
    sampled["alive"] = sampled.health > 0
    meta, rows, rejected = align(pool, slots, sampled, PILOT["seconds"])
    check(not any(rejected.values()), rejected)
    fields = PLAYER + ["t"]
    rows = rows.merge(sampled[fields + ["health", "current_equip_value"]], on=fields,
                      validate="one_to_one")
    arrays = []
    for _, group in rows.groupby(KEY, sort=False):
        frames = []
        for t, players in group.groupby("t", sort=True):
            items = [dict(steamid=r.steamid, position=[r.X, r.Y, r.Z], health=r.health,
                          equipment_value=r.current_equip_value, place=r.place)
                     for r in players.sort_values("slot").itertuples()]
            frames.append(dict(second=t, players=items))
        arrays.append(deployment_sequence(frames, []))
    return meta, rows, {k: np.stack([a[k] for a in arrays]) for k in arrays[0]}


def audit(folder, clean, out):
    import torch
    from scripts.run_ct_reconstruction import validate_inputs
    from scripts.run_ct_v2_counts import CountModel

    out.mkdir(parents=True, exist_ok=False)
    report = read(clean / "report.json")
    check(report["protocol_sha256"] == digest(PLAN), "protocol")
    for file, sha in report["files"].items():
        check(digest(clean / file) == sha, file)
    index = pd.read_csv(clean / "index.csv")
    uid = PILOT["map_uid"]
    index = index[index.map_uid == uid]
    check(len(index) > 0, "pilot not in development")
    filters = [("map_uid", "=", uid)]
    pool = index[KEY].merge(source("rounds", ROUND_COLUMNS, filters), on=KEY, validate="one_to_one")
    check(len(pool) == len(index) and pool.part_path.nunique() == 1, "pilot part")
    slots = source("round_slots", PLAYER + ["slot"], filters + [("side", "=", "ct")])
    ticks, sha = verified_ticks(folder, pool.part_path.iloc[0])
    meta, rows, data = extract(pool, slots, ticks)
    check(meta[KEY].equals(index[KEY].reset_index(drop=True)), "pilot order")
    original = source("positions", POSITION_COLUMNS,
                      filters + [("side", "=", "ct"), ("t", "in", CFG["seconds"])])
    keys = PLAYER + ["t"]
    shared = rows[rows.t.isin(CFG["seconds"])][POSITION_COLUMNS].set_index(keys).sort_index()
    ref = original.merge(meta[KEY], on=KEY, validate="many_to_one").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(shared, ref, check_exact=True, check_dtype=False, check_index_type=False)
    with np.load(clean / "features.npz") as common:
        idx = [PILOT["seconds"].index(t) for t in CFG["seconds"]]
        np.testing.assert_array_equal(data["node_mask"][:, idx], common["node_mask"][index.index])
        np.testing.assert_array_equal(data["nodes"][:, idx, :, :5], common["region"][index.index])
        np.testing.assert_allclose(data["edges"][..., 0][:, idx], common["distance"][index.index],
                                   atol=1e-7, rtol=1e-6)
    validate_inputs(data)
    check(not data["ground_known"].any(), "unexpected ground annotation")
    torch.set_num_threads(1)
    batch = {k: torch.from_numpy(data[k]) for k in
             ("nodes", "edges", "node_mask", "node_feature_mask", "pair_mask")}
    with torch.no_grad():
        for family in ("graph_gru_count", "mlp_gru_count"):
            torch.manual_seed(0)
            _, z = CountModel(family).eval()(batch)
            check(z.shape == (len(meta), 64) and torch.isfinite(z).all(), family)
    np.savez_compressed(out / "pilot.npz", **data)
    receipt = dict(scope="Untrained A1 CPU forward only. No selection or performance claim.",
                   protocol_sha256=digest(PLAN), map_uid=uid, windows=len(meta), matched_rows=len(shared),
                   tick_sha256=sha, archive_prefix_sha256=digest(folder / "prefix.tar"),
                   features_sha256=digest(out / "pilot.npz"), clock=PILOT["clock"],
                   ground_known=0, model_forward=["graph_gru_count", "mlp_gru_count"])
    write(out / "report.json", receipt)
    print(receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("clean", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.folder.resolve(), args.clean.resolve(), args.output.resolve())
