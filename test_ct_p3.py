import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.ct_p3_worker import ablate, plateau
from scripts.analyze_ct_p3 import support, variants, compare
from scripts.run_ct_v2_fair import build


@pytest.mark.parametrize("family", ["graph", "mlp"])
def test_no_equipment_path(family):
    torch.set_num_threads(1)
    m = build("five", family, 0).eval()
    b = dict(nodes=torch.rand(2,5,5,15), edges=torch.rand(2,5,5,5,3),
             node_mask=torch.ones(2,5,5,dtype=torch.bool),
             node_feature_mask=torch.ones(2,5,5,15,dtype=torch.bool),
             pair_mask=torch.ones(2,5,5,5,dtype=torch.bool))
    z = m(ablate(b))[1]
    assert b["node_feature_mask"].all()
    b["nodes"][...,6] += 1
    assert torch.equal(m(ablate(b))[1], z)
    assert not torch.equal(m(b)[1], z)


def test_plateau():
    assert not plateau([1.]*30)
    assert plateau([1.]*31)
    assert not plateau([1.]*30+[.99])


def test_fixed_scale():
    x = np.arange(20.).reshape(10,2)
    v = variants(x, dict(equipment=x, score=x, utility=x), list(range(7)))
    np.testing.assert_allclose(np.delete(v["full"], [2,3], axis=1), v["removed"])
    assert not np.allclose(v["renorm"], v["removed"])
    valid, report = support(np.arange(10.), list(range(8)), [8,9])
    assert valid.sum()==4 and report["below5"]==1
    assert compare(np.array([-1,1]),np.array([1,-1]))["ari"] is None
