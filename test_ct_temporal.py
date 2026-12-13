import copy
from types import SimpleNamespace
import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("torch")
from scripts.ct_temporal_stats import validate, summarize
from scripts.confirm_ct_temporal import grid, predict, verified_models, read, PLAN, digest, FROZEN
from scripts.export_ct_case_pack import ranks


def fixture():
    maps = ["a","b"]
    dev = pd.DataFrame([(2023,str(i),str(i),m) for i,m in enumerate(["a","a","b","b"])],
                       columns=["year","event_id","match_id","map_name"])
    folds = [dict(name="G4__a",train=[2],validation=[3],test=[0,1]),
             dict(name="G4__b",train=[0],validation=[1],test=[2,3])]
    rows = [(y,str(e),str(e*10+t),m) for y in [2025,2026] for e in [y*2,y*2+1]
            for t in [0,1] for m in maps for _ in range(1+t)]
    meta = pd.DataFrame(rows,columns=dev.columns)
    plan = dict(maps=maps,years=[2025,2026],seeds=[0,1,42],arms={"fixed":["graph","wide"]},
                contrasts=[["fixed","graph","wide"]],bootstrap=dict(seed=77,draws=500),
                expected=dict(windows=24,series=8,events=4,by_year=[[6,6],[6,6]]))
    return meta,dev,folds,set(),plan


def test_leaks():
    meta,dev,folds,old,p = fixture()
    validate(meta,dev,folds,old,p)
    for key in ["event_id","match_id"]:
        bad = dev.copy()
        bad.loc[0,key] = meta.loc[0,key]
        with pytest.raises(ValueError,match="leakage"):
            validate(meta,bad,folds,old,p)
    with pytest.raises(ValueError,match="series leakage"):
        validate(meta,dev,folds,{meta.loc[0,"match_id"]},p)
    for mutation in [dict(test=[2,3]),dict(train=[0,2]),dict(name="G4__b")]:
        bad = copy.deepcopy(folds)
        bad[0].update(mutation)
        with pytest.raises(ValueError):
            validate(meta,dev,bad,old,p)


def test_shared_bootstrap_and_equal_series():
    meta,_,_,_,p = fixture()
    y = np.ones((len(meta),3,3))
    x = y.copy()
    # Twice as many windows in series 1. Its weight must still be one half.
    x[meta.match_id.str.endswith("1")] *= 3
    preds = {("fixed","graph"):x,("fixed","wide"):y}
    report = summarize(meta,preds,p)
    assert set(report)=={"all","2025","2026"}
    def ci(d):
        return d["all"]["contrasts"]["fixed_graph_wide"]["estimates"]["relative"]
    assert ci(report)==pytest.approx([1,1,1])
    # Correlated event shocks cancel exactly in the paired comparison across maps.
    ratio = np.where(meta.event_id.astype(int)%2==0,2.,.5)
    x[:] = ratio[:,None,None]
    y[meta.map_name=="b"] = x[meta.map_name=="b"]
    x[meta.map_name=="b"] = 1.
    assert ci(summarize(meta,preds,p))==pytest.approx([0,0,0])
    y[:] = 1.
    first = summarize(meta,preds,p)
    assert first==summarize(meta,preds,p)
    assert ci(first)[1]<ci(first)[2]
    with pytest.raises(ValueError,match="missing model"):
        summarize(meta,{},p)


def test_manifest_and_missing_archive(tmp_path):
    assert digest(PLAN)==FROZEN
    plan = read(PLAN)
    grid(plan)
    with pytest.raises(FileNotFoundError):
        verified_models(plan,tmp_path/"missing.zip",{"archive":""})
    plan["weights"][0]["fold"]="G4__de_nuke"
    with pytest.raises(ValueError,match="pairing"):
        grid(plan)
    with pytest.raises(ValueError,match="incomplete grid"):
        grid(dict(plan,weights=plan["weights"][1:]))


def test_only_corresponding_map_forward(monkeypatch):
    import torch
    meta,_,_,_,p = fixture()
    models = []
    for m in p["maps"]:
        for k in p["arms"]["fixed"]:
            for t in p["seeds"]:
                models.append((dict(map=m,fold="G4__"+m,model=k,arm="fixed",seed=t),m))
    def components(m,b):
        assert (b["flag"]==int(m=="b")).all()
        return torch.ones(len(b["flag"]),3),None
    monkeypatch.setattr("scripts.confirm_ct_temporal.scale.components",components)
    arrays = {"flag":(meta.map_name=="b").to_numpy()}
    predict(meta,arrays,models,p)
    with pytest.raises(ValueError,match="missing predictions"):
        predict(meta,arrays,models[:-1],p)


def test_matched_ranking():
    d = np.arange(6)
    r = ranks(d,d,5-d,d!=5)
    assert r==dict(state=[0,1,2],full=[5,4,3],matched=[4,3,2])
    with pytest.raises(ValueError,match="support"):
        ranks(d,d,d,d<4)
