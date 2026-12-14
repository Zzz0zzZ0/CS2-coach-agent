import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from scripts.topo_utility.utility import origins, timeseries


def fixture():
    return pd.DataFrame(dict(i=[0]*5, kind=[0,0,1,1,2], map_name="m", x0=1., y0=2.,
                             t_throw=[25, 39.5, 40, 40+1/64, -1], t_end=90, x=54.))


@pytest.mark.parametrize("width",[0,5,15])
def test_cutoff(width):
    u = fixture()
    x = timeseries(u,2,40,width)
    np.testing.assert_array_equal(x[0,:4],[2,1,0,0])
    assert not x[1].any()
    np.testing.assert_array_equal(x,timeseries(u.iloc[:3].assign(t_end=45,x=90),2,40,width))
    a = {"m":{"A":[[0,0,0]],"B":[[2,2,0]]}}
    np.testing.assert_array_equal(origins(u,2,40,a),origins(u.iloc[:3].assign(t_end=45,x=90),2,40,a))


def test_bins_preserve_counts_only():
    u = fixture()
    v = u.copy()
    v.loc[1,"t_throw"] = 28
    np.testing.assert_array_equal(timeseries(u,2,40,15),timeseries(v,2,40,15))
    for width in [0,5]:
        assert not np.array_equal(timeseries(u,2,40,width),timeseries(v,2,40,width))
    assert timeseries(u,2,40,15)[0,8] == pytest.approx(1+np.exp(-15/2))
