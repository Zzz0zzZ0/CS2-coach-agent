import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.analyze_ct_p3 import probes, Ridge
from scripts.run_ct_a4 import contract


def test_probe_fit_is_source_only(monkeypatch):
    rng = np.random.default_rng(99)
    z = rng.normal(size=(12,4))
    eq = rng.normal(size=(12,5))
    d = dict(nodes=rng.random((12,5,5,15)), node_mask=np.ones((12,5,5),bool),
             node_feature_mask=np.ones((12,5,5,15),bool), edges=rng.random((12,5,5,5,3)),
             pair_mask=np.ones((12,5,5,5),bool))
    tr, te = list(range(7)), [9,10,11]
    calls = []
    fit = Ridge.fit

    def spy(self, x, y):
        calls.append((x.copy(), y.copy()))
        return fit(self,x,y)
    monkeypatch.setattr(Ridge,"fit",spy)
    first = probes(z,dict(equipment=eq),d,tr,te)
    original = calls.copy()
    calls.clear()
    z[te] += 100
    eq[te] += 100
    d["nodes"][te] += 100
    d["edges"][te] += 100
    second = probes(z,dict(equipment=eq),d,tr,te)
    assert len(original)==45
    for (x,y),(a,b) in zip(original,calls,strict=True):
        assert len(x)==len(tr)
        np.testing.assert_array_equal(x,a)
        np.testing.assert_array_equal(y,b)
    expected = np.sqrt(np.mean((eq[te]-eq[tr].mean(0))**2))
    assert second["equipment"]["baseline"] == pytest.approx(expected)
    assert first["equipment"]["rmse"] != second["equipment"]["rmse"]
    with pytest.raises(ValueError, match="leakage"):
        probes(z,dict(equipment=eq),d,tr,[0])


def test_a4_contract():
    torch.manual_seed(0)
    alive = torch.ones(128,3,5,dtype=torch.bool)
    alive[:,1:,4] = False
    pairs = alive[...,None] & alive[...,None,:] & ~torch.eye(5,dtype=torch.bool)
    xyz = torch.rand(128,3,5,3)
    data = dict(alive=alive, known=alive, pairs=pairs, distance=torch.cdist(xyz,xyz)*pairs,
                region=torch.nn.functional.one_hot(torch.randint(5,alive.shape),5).float()*alive[...,None])
    contract(data,dict(train=list(range(128))))
