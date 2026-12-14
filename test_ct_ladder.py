import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, log_loss

from scripts.async_ct.ladder import WORLD, project, public, region, world, soft_fit
from scripts.async_ct.ladder_stats import evaluate, ARMS
from scripts.topo_utility.common import DEV, load


def test_anonymous_prefix():
    keys = dict(map_uid="a",real_round=1)
    rows = pd.DataFrame([dict(**keys,map_name="de_nuke")])
    anchors = {"de_nuke":{"A":[[0,0,0]],"B":[[0,0,-224]]}}
    ct = np.array([[[0,0,0],[1800,0,0]]])
    live = np.array([[True,False]])
    u = pd.DataFrame([dict(**keys,type=k,t_start=t,x=x,y=0,z=z,slot=2,steamid=42,
                           side="t",x0=3,y0=4,t_throw=5,t_end=50)
                      for k,t,x,z in [("smoke",39,1500,0),("smoke",39.01,0,0),
                                      ("molotov",32,0,-224),("molotov",38,1501,0),
                                      ("he",35,0,0),("flash",35,0,0)]])
    def obs():
        return world(u,40,rows,ct,live,anchors)
    a,b = obs()
    assert list(project(u,40)) == WORLD == ["map_uid","real_round","type","t_start","x","y","z"]
    assert a[:,::3].sum()==1 and b[:,::3].sum()==3
    u.loc[1,["x","y","z","type","t_start"]] = [12,13,14,"molotov",70]
    u[["slot","steamid","side","x0","y0","t_throw","t_end"]] = "redacted"
    for old,new in zip((a,b),obs()):
        np.testing.assert_array_equal(old,new)


def test_nuke_vertical_separation():
    name = "de_nuke"
    anchors = {name:load(DEV/"static/de_nuke.json")["anchors"]}
    a,b = (np.array(anchors[name][s]) for s in ("A","B"))
    assert a[:,2].min()-b[:,2].max() > 220
    xyz = np.array([[412,-540,-348],[412,-540,-600],[412,-540,-474]])
    np.testing.assert_array_equal(region(xyz,name,anchors),[0,1,2])


def test_silent_no_public_events():
    prior = pd.DataFrame({"rid":[3,3],"time":[15,40],"v":["t","ct"]})
    x = public(prior,pd.DataFrame({"rid":[2,3]}),40)
    assert not x[0].any()
    np.testing.assert_array_equal(x[1,:3],[1,1,0])


def test_soft_and_resampling():
    y = np.array([[.6,.2,.2],[.2,.6,.2]])
    p = soft_fit(np.zeros((2,1)),y,np.zeros((1,1)))
    np.testing.assert_allclose(p[0],y.mean(0),atol=1e-5)
    g = pd.DataFrame(dict(A=[3,0,2,0],B=[0,2,0,2],other=[2,3,3,3],
                          event_id=[1,1,2,2],match_id=[1,1,2,3],risk=[0,1,0,1]))
    for arm in ARMS:
        for field in ("risk","two0","two1"):
            g[arm+"_"+field] = [.2,.5,.5,.6]
        for j in range(3):
            g[arm+"_p"+str(j)] = p[0,j]
    out = evaluate(g,np.array([1,2]),np.array([[1,1],[2,1]]))["A"]
    w = [1,1,1,1]
    np.testing.assert_allclose(out["auc"][1],roc_auc_score(g.risk,g.A_risk,sample_weight=w))
    np.testing.assert_allclose(out["loss"][1],log_loss(g.risk,g.A_risk,sample_weight=w))
