import numpy as np
import pandas as pd

from scripts.async_ct.stream import (BLOOM, KILL, COLUMNS, encode_map, load_batch,
                                     summarize_tokens, topology, zone)
from scripts.topo_utility.cohort import folds
from scripts.topo_utility.common import MAPS

ANCHORS = dict(A=[[0,0,0]],B=[[2000,0,-224]],ct=[[500,0,0]],t=[[3000,0,0]])


def build(move=0, start=22, early=2000, z=0, end=50, extra=75, attack=500, dead=38):
    frames = pd.DataFrame(dict(i=0,t=[20,30,40,55],slot=0,alive=True,X=[early,2000,move,extra],Y=0,Z=0))
    own = pd.DataFrame(dict(i=0,t_throw=[14,extra],slot=0,type="smoke",x0=12,y0=23))
    world = pd.DataFrame(dict(i=0,t_start=[start,extra],x=0,y=0,z=z,type="smoke",
                              t_throw=attack,x0=attack,y0=attack,slot=attack,
                              steamid=attack,side=attack,t_end=end))
    kills = pd.DataFrame(dict(i=0,time=[dead,extra],v="ct",v_slot=0,vx=10,vy=20,ax=attack,ay=attack))
    return encode_map(1,40,"de_nuke",ANCHORS,frames,own,world,kills)


def test_no_retrospective_unlock():
    _,x,(local,full,old) = build(dead=47)
    assert not local.any() and full.any() and old.any()
    assert not (x[:,0]==BLOOM).any()
    _,y,(seen,_,retro) = build(move=2000,early=0,dead=47)
    assert seen.any() and not retro.any()
    assert y[y[:,0]==BLOOM,2:4].tolist()==[[23,17]]
    assert not build(early=0,dead=22)[2][0].any()
    assert not build(early=0,z=-224)[2][0].any()
    assert not build(early=0,start=8)[2][0].any()
    assert build(early=1500)[2][0].any()
    assert not build(early=1501)[2][0].any()


def test_future_and_redaction():
    a = build(early=0)[1]
    b = build(early=0,end=-1,extra=89,attack=99)[1]
    np.testing.assert_array_equal(a,b)
    bloom = a[a[:,0]==BLOOM][0]
    assert bloom[4]==-1 and bloom[19]==3
    assert a[a[:,0]==KILL,8:10].tolist()==[[10,20]]
    assert not build(early=0,start=39.01)[2][0].any()
    assert not build(start=39,dead=39)[2][0].any()
    assert build(start=39,dead=45)[2][0].any()


def test_public_only_forward(tmp_path):
    _,x,parts = build(early=0)
    offsets = np.array([0,len(x)])
    np.save(tmp_path/"tokens.npy",x)
    np.save(tmp_path/"offsets.npy",offsets)
    public,valid = load_batch(tmp_path,[0])
    assert public.shape==(1,len(x),len(COLUMNS))
    np.testing.assert_allclose(summarize_tokens(public[valid],offsets),parts[0])
    assert np.isfinite(public[valid] @ np.ones(len(COLUMNS))).all()


def test_scale_and_layer():
    p = np.array([[500.,0,0],[0,0,-224],[2000,0,-224]])
    d = topology(p,ANCHORS,True)
    assert zone(d).tolist()==[0,2,1]
    np.testing.assert_allclose(topology(p*2,{k:np.array(v)*2 for k,v in ANCHORS.items()},False),
                               topology(p,ANCHORS,False))


def test_fold_integrity():
    f = pd.DataFrame([dict(map_name=m,event_id=(year,j),match_id=(year,j),
                           map_uid=(year,j),year=year,y15=k) for j,m in enumerate(MAPS)
                      for year in (2024,2025) for k in (0,1)])
    f.loc[len(f)] = dict(f.iloc[0],map_name=MAPS[1])
    for name,parts in folds(f).items():
        src = f.loc[parts["train"]+parts["validation"]]
        assert set(src.match_id).isdisjoint(f.match_id[f.map_name==name])
        assert set(src.year)=={2024} and set(f.loc[parts["development"]].year)=={2025}
