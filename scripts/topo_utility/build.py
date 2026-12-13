"""Build local D0 development evidence. No optimizer, models or network calls."""
import argparse
from pathlib import Path

import numpy as np

from .cohort import XYZ, cohort, folds, read_snapshot
from .common import DEV, MAPS, load, require, save, sha
from .geometry import features
from .labels import labels


def build(dest):
    require(dest.resolve().parent == DEV.resolve(), "development outputs only")
    require(not dest.exists(), "use a new output folder")
    tables = read_snapshot(DEV / "snapshot")
    rows, frames, slots, ledger = cohort(tables)
    paths = {name: DEV / "static" / (name + ".json") for name in MAPS}
    assets = {name: load(path) for name, path in paths.items()}
    clock = labels(rows, frames, slots, tables["events"], {k: a["anchors"] for k, a in assets.items()})
    rows["high_eq"] = rows.ct_eq.ge(4000)
    split = folds(rows)
    dest.mkdir()
    ledger.to_csv(dest / "exclusions.csv")
    save(dest / "folds.json", split)
    by_map = {}
    for name, part in rows.groupby("map_name"):
        ct = frames[frames.row.isin(part.row) & frames.side.eq("ct")]
        require(np.array_equal(ct.row.to_numpy(), np.repeat(part.row, 15)), "row alignment")
        pos = ct[XYZ].to_numpy().reshape(-1, 3, 5, 3)
        alive = ct.alive.to_numpy().reshape(-1, 3, 5)
        arrays, stats = features(assets[name], name, pos, alive)
        complete = np.isfinite(arrays["node_n"][..., :4]).all(axis=-1)
        stats["no_complete_node"] = int((~complete.any(axis=(1, 2))).sum())
        stats["no_complete_node_at_20"] = int((~complete[:, 2].any(axis=1)).sum())
        stats["no_edge"] = int((~np.isfinite(arrays["edge_n"]).any(axis=(1, 2, 3, 4))).sum())
        np.savez_compressed(dest / (name + ".npz"), index=part.index.to_numpy(), **arrays)
        by_map[name] = stats
    columns = ["year", "map_name", "event_id", "match_id", "map_uid", "real_round",
               "y15", "side_a", "no_prior", "full_at_20", "ct_eq", "high_eq"]
    rows[columns].to_csv(dest / "index.csv", index_label="index")
    counts = rows.groupby(["year", "map_name", "y15"]).size().unstack(fill_value=0)
    counts.to_csv(dest / "support.csv")
    summary = dict(clock=clock, geometry=by_map, assets={k: sha(v) for k, v in paths.items()},
                   snapshot=load(DEV / "snapshot" / "manifest.json"),
                   files={f.name: sha(f) for f in dest.iterdir()},
                   code={f.name: sha(f) for f in Path(__file__).parent.glob("*.py")})
    save(dest / "manifest.json", summary)
    print(clock)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    build(DEV / parser.parse_args().folder)
