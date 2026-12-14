import pandas as pd
import pytest
torch = pytest.importorskip("torch")

from scripts.async_ct.model import BeliefRisk, encode, query
from scripts.topo_utility.cohort import folds
from scripts.topo_utility.common import MAPS

ANCHORS = {"A": [[0, 0, 0]], "B": [[1000, 0, 0]]}


@pytest.fixture
def streams():
    p = pd.DataFrame([
        [0, 10, 10, True, True, 500, 0, 0],
        [0, 13, 13, False, False, 300, 0, 0],
        [0, 14, 14, True, True, 100, 0, 0],
        [1, 10, 10, True, False, None, 0, 0],
    ], columns="slot tick available alive valid X Y Z".split())
    u = pd.DataFrame([
        [0, "flash", 10, 12, 1, 2],
        [1, "he", 12, 12, None, None],
        [1, "smoke", 11, 15, 4, 5],
    ], columns="slot type tick available x0 y0".split())
    return p, u


def test_prefix(streams):
    p, u = streams
    before = encode(p, u, 10, 12, ANCHORS)
    p.loc[p.available > 12, ["X", "slot"]] = 999
    u.loc[u.available > 12, "type"] = "unseen"
    after = encode(p.iloc[::-1], u.iloc[::-1], 10, 12, ANCHORS)
    for a, b in zip(before, after):
        assert torch.equal(a, b)
    state, events, clock, index = before
    assert len(clock) == 2 and index.tolist() == [1, 1]
    assert events[:, 4:6].tolist() == [[2/64, 1], [0, 0]]
    assert state[-1, 0, 3] == 2/64
    assert state[-1, 1, 2] == 0 and not state[-1, 1, 4:6].any()


def test_death_and_delay(streams):
    p, u = streams
    assert not encode(p, u, 10, 11, ANCHORS)[1].numel()
    state = encode(p, u, 10, 15, ANCHORS)[0]
    assert not state[-1, 0, 1:3].any()
    assert not state[-1, 0, 4:6].any()
    assert not state[:, 2:].any()
    u.loc[0, "available"] = 9
    with pytest.raises(ValueError, match="clock"):
        encode(p, u, 10, 15, ANCHORS)


def test_no_labels_or_dense_rows(tmp_path, streams, monkeypatch):
    p, u = streams
    monkeypatch.setattr("scripts.async_ct.model.load", lambda _: {"anchors": ANCHORS})
    pd.DataFrame([dict(rid=3, freeze_end=10, map_name="de_mirage")]).to_parquet(tmp_path/"rounds.parquet")
    for name, f in [("high", p.assign(rid=4)), ("sparse", p.assign(rid=3)),
                    ("events", u.assign(rid=3))]:
        f.to_parquet(tmp_path/(name+".parquet"))
    net = BeliefRisk()
    for tick in (10, 12):
        args = query(tmp_path, 3, tick, dense=True)
        b, risk = net(*args)
        assert b.shape == (4,) and 0 < risk.item() < 1
        torch.testing.assert_close(b.sum(), torch.tensor(1.))
        (risk - b[0].log()).backward()
        assert all(torch.isfinite(x.grad).all() for x in net.parameters())


def test_empty_history(streams):
    p, u = streams
    args = encode(p.iloc[:0], u.iloc[:0], 10, 11, ANCHORS)
    assert not args[0].any()
    assert torch.isfinite(BeliefRisk()(*args)[1]).all()


def test_split_series():
    rows = pd.DataFrame([dict(year=y, map_name=m, match_id=(y, i), event_id=(y, i),
                              map_uid=(y, i), y15=k)
                         for y in (2023, 2025) for i, m in enumerate(MAPS) for k in range(2)])
    rows = pd.concat([rows, rows.iloc[:2].assign(map_name=MAPS[1])], ignore_index=True)
    split = folds(rows)[MAPS[0]]
    assert not set(split["train"] + split["validation"]).intersection([0, 1, 24, 25])
    rows.loc[0, "year"] = 2000
    with pytest.raises(ValueError, match="year"):
        folds(rows)
