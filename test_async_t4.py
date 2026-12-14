import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.async_ct.t4_bundle import train, unpack, sha, CONFIG


def test_unexpected_archive_member(tmp_path):
    path = tmp_path/"bad.zip"
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("meta.parquet","")
    with pytest.raises(ValueError,match="members"):
        unpack(path,sha(path))
    with pytest.raises(ValueError,match="checksum"):
        unpack(path,"bad")


def test_warmup_and_independent_receipt_epochs(monkeypatch):
    it = iter([(1.,3.,5.),(2.,2.,4.),(3.,1.,6.)])
    def source(*args):
        ce,risk,joint = next(it)
        return dict(belief_ce=ce,risk_loss=risk,joint_loss=joint)
    monkeypatch.setattr(train,"eval_split",source)
    x = np.zeros((8,20),dtype="f")
    x[:,5] = 1
    y = dict(belief=np.full((8,3),1/3),risk=np.zeros(8),cluster=np.zeros((8,2)),
             enemy_distance=np.ones((8,5)))
    cfg = SimpleNamespace(**dict(CONFIG,batch_size=2,epochs=3,d_model=16,n_layers=1))
    _,r = train.train_single_head("m3","joint",np.arange(6),np.arange(6,8),x,np.arange(9),
                                  y,cfg,42,torch.device("cpu"))
    assert (r["best_epoch"],r["best_val_belief_ce_epoch"],r["best_val_risk_loss_epoch"])==(2,1,3)
    a,b,c = [m["last_lr"] for m in r["history"]]
    assert a==pytest.approx(cfg.lr) and a>b>c>0
    json.dumps(r,allow_nan=False)
