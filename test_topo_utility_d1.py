import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from scripts.topo_utility.d1_model import Graph, normalize, schedule
from scripts.topo_utility.d1 import auc


def test_source_only():
    a = np.arange(60, dtype="f").reshape(10, 3, 2)
    a[0, 0] = np.nan
    ref = normalize(a, [0, 1, 2])
    a[3:] = 999999
    np.testing.assert_array_equal(ref, normalize(a, [0, 1, 2]))


def test_cloud_initialization():
    from scripts.topo_utility.d1_replay import colab_init
    assert colab_init(Graph()) == "9e32c4b1d823fa3bb5f66cb9bbebb400f1c9657fd751637cce22efea9d9bcd6b"


def test_graph():
    torch.manual_seed(42)
    g = Graph()
    x, e = torch.randn(3, 3, 5, 22), torch.randn(3, 3, 5, 5, 4)
    a = torch.ones(3, 3, 5, dtype=torch.bool)
    a[..., -1] = False
    e[..., 2:] = 1
    e[:, :, 0, 1, 2:] = 0
    before = g.encode(x, e, a)
    x[~a] = 99
    e[:, :, 0, 1, :2] = 999
    e[:, :, 4] = 99
    e[:, :, :, 4] = 99
    assert torch.equal(g.encode(x, e, a), before)
    p = [3, 0, 4, 2, 1]
    shuffled = g.encode(x[:, :, p], e[:, :, p][:, :, :, p], a[:, :, p])
    assert (before - shuffled).abs().max() < 1e-6
    e[:, 2, 2, 1, 0] += 10
    changed = g.encode(x, e, a)
    assert torch.equal(changed[:, :2], before[:, :2])
    assert (before[:, 2] - changed[:, 2]).abs().max() > 1e-5
    assert (g.encode(x, e, a & False) == 0).all()
    g(x, e, a).sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in g.parameters())


def test_order_and_tail():
    order, batches = schedule(0, 1025)
    assert sorted(order) == ["EE", "NN"] and len(batches) == 18
    for a, b in zip(batches, schedule(0, 1025)[1]):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.sort(a), np.arange(1025))


def test_weighted_ties():
    rows = pd.DataFrame(dict(y15=[1, 1, 1, 0], match_id=[1, 1, 2, 3]))
    assert auc(rows, [1, 1, 0, 0]) == .75


def test_cluster_weights():
    from scripts.topo_utility.d1_stats import resampled_auc
    from sklearn.metrics import roc_auc_score
    r = pd.DataFrame(dict(y15=[1, 1, 1, 0, 0], match_id=[1, 1, 2, 3, 4],
                          event_id=["a", "a", "b", "b", "c"]))
    p = np.array([1, 0, 0, 0, 1])
    counts = np.array([[1, 1, 1], [2, 1, 0], [3, 0, 0]])
    scores = resampled_auc(r, p, np.array(["a", "b", "c"]), counts)
    assert scores[0] == pytest.approx(auc(r, p))
    assert scores[1] == pytest.approx(roc_auc_score(r.y15, p, sample_weight=[1, 1, 1, 1, 0]))
    assert np.isnan(scores[2])
