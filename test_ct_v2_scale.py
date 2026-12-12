import csv
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.run_ct_v2_scale import ScaleModel, components, weights, subset, CFG
from scripts.summarize_ct_v2_scale import METRICS, aggregate, check_fit
from scripts.diagnose_ct_v2_scale import at_budget, checksum


def test_learning_curve_receipt_and_figure_table():
    file = Path("datasets/evaluation/ct_v2_scale.json")
    receipt = json.loads(file.read_bytes())
    diag = json.loads(file.with_name("ct_v2_scale_diagnostics.json").read_bytes())
    figures = Path("docs/paper/figures/ct_v2_scale")
    manifest = json.loads((figures / "manifest.json").read_bytes())
    assert checksum(file) == diag["report_sha256"] == manifest["report_sha256"]
    assert receipt["fits"] == receipt["replays"] == 180
    assert len(receipt["records"]) == receipt["pairs"] == 90
    with (figures / "source.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 35
    for pct in CFG["percent"]:
        level = receipt["levels"][str(pct)]
        rows = [r for r in receipt["records"] if r["percent"] == pct]
        calc = aggregate(rows, level["maps"])
        assert json.loads(json.dumps(calc)) == level
        assert len(diag["levels"][str(pct)]["observations"]) == 18
        for r in rows:
            for family in CFG["families"]:
                result = r[family]
                assert sum(result[k] for k in ("region", "distance", "survival")) == pytest.approx(
                    result["test"], abs=1e-7)
        series = {r["map"]: r for r in table if int(r["training_series_pct"]) == pct}
        assert set(series) == set(level["maps"]) | {"Mean"}
        for name, r in series.items():
            expected = (level["metrics"] if name == "Mean" else level["maps"][name])["test"]
            assert dict(graph=float(r["graph"]), mlp=float(r["mlp"]),
                        gap=float(r["graph_minus_mlp"])) == expected


def test_last_whole_epoch_without_future_or_best_selection():
    history = [[1, 1., .3], [2, .8, .4], [3, .2, .1]]
    # 129 windows at batch 128 take two optimizer steps including the partial batch.
    assert at_budget(history, 129, 128, 5) == dict(epoch=2, updates=4, unused=1, validation=.4)
    with pytest.raises(ValueError):
        at_budget(history, 129, 128, 1)


def test_nested_whole_series():
    ids = np.repeat(np.arange(40).astype(str), 3)
    fold = {"name": "G4", "train": list(range(120))}
    previous = set()
    for pct in CFG["percent"]:
        selected = subset(fold, ids, 42, pct)
        assert previous < set(selected)
        assert np.all(np.unique(ids[selected], return_counts=True)[1] == 3)
        previous = set(selected)
    assert len(previous) == len(ids)
    np.testing.assert_allclose(weights(["a", "a", "b"]), [.25, .25, .5])


def test_series_aggregation_earliest_tie_and_index_order():
    ids = np.array(["tr", "a", "a", "b"])
    fold = dict(test=[1, 2, 3])
    history = [[i, .1, .2] for i in range(1, CFG["epochs"] + 1)]
    row = dict(history=history, epoch=1, validation=.2, train_windows=1, train_series=1, test=.5)
    values = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1]], np.float32)
    arrays = dict(train=[0], indices=[1, 2, 3], parts=values)
    result = check_fit(row, fold, [0], ids, arrays)
    assert result["test"] == .5 and result["distance"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="selection"):
        check_fit(dict(row, epoch=2), fold, [0], ids, arrays)
    with pytest.raises(AssertionError):
        check_fit(row, fold, [0], ids, dict(arrays, indices=[2, 1, 3]))
    with pytest.raises(AssertionError):
        check_fit(row, fold, [0], ids, dict(arrays, parts=values * 2))


def test_equal_map_weight_and_complete_pair_grid():
    rows = [dict(fold=f, seed=s, windows=n, series=1, graph=dict.fromkeys(METRICS, loss),
                 mlp=dict.fromkeys(METRICS, .5))
            for f, n, loss in [("a", 50, .25), ("b", 250, .75)] for s in CFG["seeds"]]
    summary = aggregate(rows, ["a", "b"])
    assert summary["metrics"]["test"]["gap"] == 0 and summary["graph_lower_maps"] == 1
    for bad in (rows[:-1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="unbalanced"):
            aggregate(bad, ["a", "b"])


@pytest.mark.parametrize("family", ["graph", "mlp"])
def test_whole_track_permutation(family):
    torch.manual_seed(42)
    model = ScaleModel(family)
    a = torch.ones(2, 3, 5, dtype=torch.bool)
    a[0, 1:, 1:] = False
    p = a[..., None] & a[..., None, :] & ~torch.eye(5, dtype=torch.bool)
    x = torch.rand(2, 3, 5, 3)
    region = torch.nn.functional.one_hot(torch.randint(5, a.shape), 5).float() * a[..., None]
    b = dict(alive=a, known=a, pairs=p, distance=torch.cdist(x, x) * p, region=region)
    parts, z = components(model, b)
    parts.mean().backward()
    assert parts.shape == (2, 3) and model.direction.grad.norm() > 0
    order = [4, 0, 2, 1, 3]
    moved = {k: v[:, :, order][:, :, :, order] if k in ("distance", "pairs") else v[:, :, order]
             for k, v in b.items()}
    torch.testing.assert_close(components(model, moved), (parts, z), atol=1e-6, rtol=1e-5)
