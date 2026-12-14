import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from scripts.topo_utility.dynamic import plant_audit, spatial, future


def test_clocks_without_sites():
    key = dict(map_uid=["a"]*4, real_round=[1,2,3,4])
    rows = pd.DataFrame(dict(**key, freeze_end=64, end=6400))
    data = dict(rounds=pd.DataFrame(dict(**key, bomb_plant=[1984, np.nan, 2048, 640],
                                         bomb_site="bombsite_b", reason="ct_killed")),
                round_bomb=pd.DataFrame(dict(**key, plant_tick=[1984, 6464, 1984, np.nan],site="A")),
                events=pd.DataFrame(dict(map_uid="a", real_round=[1,2,3,3], time=[30,100,30,-1],
                                         post_end=[False,True,False,False],site="A")))
    clock, exact, audit = plant_audit(rows,data)
    np.testing.assert_equal(clock.to_numpy(), [30, np.nan, 30, 9])
    assert exact.tolist() == [True,False,False,False]
    assert audit["site_wrong"] == audit["negative"] == audit["post"] == audit["round_only"] == 1
    data["rounds"]["bomb_site"] = "unknown"
    pd.testing.assert_series_equal(clock, plant_audit(rows,data)[0])


def test_dynamic_endpoints():
    kills = pd.DataFrame(dict(row=[0,1,2,3,4,4], time=[55,70,71,60,60,62],
                              known=[True,True,True,False,False,True],
                              enemy=[True,True,True,False,False,True]))
    assert future(kills,pd.DataFrame(dict(row=range(5))),55).tolist() == [0,1,0,-1,1]


def test_no_dead_inputs():
    p = np.zeros((1,5,3))
    a = np.array([[True,False,False,False,False]])
    anchors = {k:[[1,1,1]] for k in ("ct","t","A","B")}
    expected = spatial(p,a,anchors)
    p[~a] = np.nan
    np.testing.assert_array_equal(spatial(p,a,anchors),expected)
