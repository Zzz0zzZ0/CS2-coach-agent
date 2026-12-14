import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.topo_utility.pilots import Sets, incidence, risk_labels


def test_intervals_and_competing_end():
    first = np.array([1600, 1601, 1920, 2240, np.inf, np.inf, 1800])
    end = np.array([1600, 3000, 3000, 3000, 1900, 3000, 1500])
    np.testing.assert_array_equal(risk_labels(first, end),
                                  [[1,-1,-1], [0,1,-1], [0,1,-1], [0,0,1],
                                   [0,2,-1], [0,0,0], [2,-1,-1]])


def test_competing_risk_mass():
    p = np.array([[[.4,.1,.5], [.8,.2,0], [0,1,0]]])
    assert incidence(p)[0] == pytest.approx(.1 + .4*.2 + .4*.8)
    assert incidence(np.array([[[.5,.5]]*3]))[0] == pytest.approx(.875)


def test_set_invariance():
    torch.manual_seed(42)
    x = torch.randn(4, 3, 5, 46)
    a = torch.rand(4, 3, 5) > .3
    a[0] = False
    net = Sets(46)
    p = net(x, a)
    assert torch.isfinite(p).all()
    x[~a] = 100
    torch.testing.assert_close(net(x, a), p, atol=1e-6, rtol=0)
    idx = [4, 1, 0, 3, 2]
    torch.testing.assert_close(net(x[:, :, idx], a[:, :, idx]), p, atol=1e-6, rtol=0)
