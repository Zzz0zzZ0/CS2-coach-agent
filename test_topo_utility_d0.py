"""Synthetic-only D0 tests. No local competition data required."""
import numpy as np
import pandas as pd
import pytest

from scripts.topo_utility.assets import landmarks
from scripts.topo_utility.cohort import folds, read_snapshot, validate
from scripts.topo_utility.common import COLUMNS, MAPS
from scripts.topo_utility.geometry import features, graph, surface_ids
from scripts.topo_utility.isolate import export
from scripts.topo_utility.labels import classify, first_side, labels


def fixture():
    rows = []
    for year, event, uid in [(2024, "E01", "a"), (2025, "E02", "b")]:
        rows.append([uid, "1" if uid == "a" else "2", "de_nuke", event, year, True, False, "x", "y"])
    tables = {n: pd.DataFrame(columns=f.split()) for n, f in COLUMNS.items()}
    tables["maps"] = pd.DataFrame(rows, columns=COLUMNS["maps"].split())
    return tables


@pytest.mark.parametrize("field,value", [("year", 2026), ("match_id", "1"), ("event_id", "E01"),
                                         ("event_id", ""), ("map_uid", "a")])
def test_invalid_split(field, value):
    t = fixture()
    t["maps"].loc[1, field] = value
    with pytest.raises(ValueError):
        validate(t)


def test_no_extra_fields():
    t = fixture()
    t["positions"]["bomb_site"] = "A"
    with pytest.raises(ValueError):
        validate(t)


def test_restricted_export(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    t = fixture()
    t["maps"].loc[1, "year"] = 2026
    for name, table in t.items():
        if name != "maps":
            for i, uid in enumerate(["a", "b"]):
                record = dict.fromkeys(table.columns, 1)
                record.update(map_uid=uid, year=[2024, 2026][i], type="kill", t=10)
                table.loc[i] = record
        table["bomb_site"] = "forbidden"
        table.to_parquet(tmp_path / (name + ".parquet"), index=False)
    dest = tmp_path / "snapshot"
    with duckdb.connect() as db:
        export(db, tmp_path, dest)
    for table in read_snapshot(dest).values():
        assert table.map_uid.tolist() == ["a"]
        assert "bomb_site" not in table
    (dest / "events.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        read_snapshot(dest)


def test_folds_reserve_entire_series_even_when_label_unknown():
    rows = []
    for i, name in enumerate(MAPS):
        for year in (2024, 2025):
            for j in range(6):
                for y in (0, 1):
                    rows.append([year, name, f"{year}-{j}", f"{year}-{i}-{j}", f"{year}-{i}-{j}", y])
    rows.append([2024, MAPS[0], "2024-2", "2024-1-2", "extra", -1])
    r = pd.DataFrame(rows, columns=["year", "map_name", "event_id", "match_id", "map_uid", "y15"])
    for name, split in folds(r).items():
        tr, va, te = [r.loc[split[k]] for k in ("train", "validation", "development")]
        assert set(tr.event_id).isdisjoint(va.event_id)
        assert set(te.map_name) == {name} and set(te.year) == {2025}
        for df in (tr, va):
            assert name not in set(df.map_name) and set(df.year) == {2024}
            assert set(df.match_id).isdisjoint(r[r.map_name == name].match_id)


def test_primary_boundaries_and_unknown():
    k = pd.DataFrame([(0, 1280, "ct", "t"), (1, 1281, "ct", "t"), (2, 2240, "t", "ct"),
                      (3, 2241, "ct", "t"), (4, 1500, "ct", "ct"), (5, 1600, None, "ct"),
                      (6, 1400, None, "ct"), (6, 1800, "ct", "t"), (6, 1800, "ct", "t")],
                     columns=["row", "tick", "a", "v"])
    assert classify(range(8), k, range(6)).tolist() == [0, 1, 1, 0, 0, -1, 1, -1]


def test_side_boundary_and_ties():
    k = pd.DataFrame(dict(row=[0, 1, 2, 2, 3], tick=[2880, 2881, 1500, 1500, 1500],
                          a="ct", v="t", ax=[0, 0, 0, 1, 2], ay=0, vx=0, vy=0))
    r = pd.DataFrame(dict(row=range(4), map_name="m"))
    anchors = {"m": {"A": [[0, 0, 0]], "B": [[2, 0, 0]]}}
    assert first_side(k, r, anchors).tolist() == [1, -1, -1, -1]


def test_post_end_and_pre_freeze():
    rows = pd.DataFrame([["m", 1, 0, 64, 1400, "m"]],
                        columns=["map_uid", "real_round", "row", "freeze_end", "end", "map_name"])
    frames = pd.DataFrame(dict(row=0, slot=[0, 1], t=20, alive=True))
    slots = pd.DataFrame(dict(row=0, slot=[0, 1], side=["ct", "t"]))
    events = pd.DataFrame(dict(map_uid="m", real_round=1, type=["kill", "kill", "end"],
                               time=[-1, 22, 1336/64], post_end=[False, True, False], a_slot=0,
                               v_slot=1, ax=0, ay=0, vx=0, vy=0))
    labels(rows, frames, slots, events, {})
    assert rows.no_prior[0] and rows.y15[0] == 0
    events.loc[2, "time"] -= 1/64
    with pytest.raises(ValueError, match="clock"):
        labels(rows, frames, slots, events, {})


def toy():
    points = [[0, 0, 0], [250, 0, 0], [250, 0, 120], [500, 0, 120]]
    return dict(areas=[[0, points[0], [1], [], []], [1, points[1], [], [1], []],
                        [2, points[2], [3], [], [1]], [3, points[3], [], [], []]],
                anchors={k: [x] for k, x in zip(["ct", "t", "A", "B"], points)},
                surfaces=[[[x-1, -1, z], [x+1, -1, z], [x, 1, z]] for x, _, z in points])


def test_path_and_surface():
    from scipy.sparse.csgraph import dijkstra
    asset = toy()
    _, g, ladders, unmatched = graph(asset["areas"])
    d = dijkstra(g)
    assert (ladders, unmatched) == (1, 0)
    assert d[0, 3] == 3 and np.isinf(d[3, 0]) and d[2, 1] == 1
    points = np.array([[250, 0, 113], [250, 0, 12], [500, 0, 185], [3, 0, 0]])
    assert surface_ids(asset, points)[0].tolist() == [2, 1, -1, -1]
    with pytest.raises(ValueError):
        landmarks("")


def test_dead_permutation_and_prefix():
    alive = np.ones((1, 3, 5), dtype=bool)
    alive[:, :, -1] = False
    pos = np.zeros((1, 3, 5, 3))
    pos[:, :, 1] = [250, 0, 0]
    x, _ = features(toy(), "m", pos, alive)
    pos[:, :, 4] = np.nan
    y, _ = features(toy(), "m", pos, alive)
    for k in x:
        np.testing.assert_equal(x[k], y[k])
    pos[:, 2, 0] = [500, 0, 120]
    z, _ = features(toy(), "m", pos, alive)
    for k in x:
        np.testing.assert_equal(z[k][:, :2], x[k][:, :2])
    p = [1, 4, 3, 0, 2]
    w, _ = features(toy(), "m", pos[:, :, p], alive[:, :, p])
    for k in x:
        expected = z[k][:, :, p]
        if k.startswith("edge"):
            expected = expected[:, :, :, p]
        np.testing.assert_equal(w[k], expected)
