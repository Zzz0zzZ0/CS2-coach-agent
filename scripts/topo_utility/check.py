"""Read-only D0 replay with a counterfactual future. No model inference."""
import argparse

import numpy as np
import pandas as pd

from .common import DEV, MAPS, load, require, sha
from .cohort import XYZ, cohort, folds, read_snapshot
from .geometry import features
from .labels import labels


def verify(folder):
    require(folder.resolve().parent == DEV.resolve(), "development artifacts only")
    manifest = load(folder / "manifest.json")
    for name, expected in manifest["files"].items():
        require(sha(folder / name) == expected, "altered artifact")
    require(manifest["snapshot"] == load(DEV / "snapshot" / "manifest.json"), "wrong snapshot")
    tables = read_snapshot(DEV / "snapshot")
    events = tables["events"]
    tables["events"] = events[(events.type == "end") | (events.time <= 20)].copy()
    rows, frames, slots, _ = cohort(tables)
    expected = pd.read_csv(folder / "index.csv")
    changed = rows.copy()
    anchors = {}
    for name in MAPS:
        path = DEV / "static" / (name + ".json")
        require(sha(path) == manifest["assets"][name], "wrong asset")
        asset = load(path)
        anchors[name] = asset["anchors"]
        part = rows[rows.map_name == name]
        ct = frames[frames.row.isin(part.row) & frames.side.eq("ct")]
        arrays, _ = features(asset, name, ct[XYZ].to_numpy().reshape(-1, 3, 5, 3),
                             ct.alive.to_numpy().reshape(-1, 3, 5))
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            np.testing.assert_array_equal(data["index"], part.index)
            require(set(data.files) == set(arrays) | {"index"}, "unexpected feature channel")
            for key, values in arrays.items():
                np.testing.assert_array_equal(data[key], values)
    labels(changed, frames, slots, tables["events"], anchors)
    labels(rows, frames, slots, events, anchors)
    for key in ("map_uid", "real_round", "year", "map_name", "event_id", "y15", "side_a",
                "no_prior", "full_at_20"):
        np.testing.assert_array_equal(rows[key], expected[key])
    require(folds(rows) == load(folder / "folds.json"), "fold mismatch")
    require((rows.no_prior == changed.no_prior).all() and (changed.y15 == 0).all(), "time cutoff")
    changes = int((changed.y15 != rows.y15).sum())
    require(changes > 0 and changed.side_a.eq(-1).all(), "ineffective future intervention")
    print("changed Y15:", changes, "unchanged input windows:", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    verify(DEV / parser.parse_args().folder)
