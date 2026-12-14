"""Prepare a four-member anonymous data zip and a separate Colab exec program."""
import hashlib
import inspect
import io
import json
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.topo_utility.common import MAPS, require, sha
from . import train_belief as train
from .export_v1 import ROOT
from .stream import COLUMNS, batch

OUT = ROOT/"t4_40_v1"
LABELS = ("counts","belief","cluster","enemy_distance","risk")
MODELS = ("m1","m2","m3","m3_nodist")
CONFIG = dict(d_model=96,n_layers=3,n_heads=4,dropout=.1,epochs=20,batch_size=256,
              lr=.0015,weight_decay=.0001)


def unpack(file, expected):
    if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=expected:
        raise ValueError("package checksum")
    with zipfile.ZipFile(file) as z:
        if sorted(z.namelist())!=["folds.json","offsets.npy","privileged.npz","tokens.npy"]:
            raise ValueError("unexpected members")
        x,off = [np.load(io.BytesIO(z.read(k+".npy"))) for k in ("tokens","offsets")]
        folds = json.loads(z.read("folds.json"))
        with np.load(io.BytesIO(z.read("privileged.npz"))) as a:
            if sorted(a.files)!=sorted(LABELS):
                raise ValueError("supervision fields")
            sup = dict(a)
    n = len(off)-1
    if (n!=56517 or x.shape!=(off[-1],20) or off[0] or np.any(np.diff(off)<=0)
            or np.any(x[:,8:11]) or not np.isfinite(x).all() or any(len(v)!=n for v in sup.values())):
        raise ValueError("bad data")
    return x,off,folds,sup


def launch(file, digest, pilot=True):
    dev = torch.device("cuda")
    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("T4 required")
    tokens,off,folds,sup = unpack(file,digest)
    args = SimpleNamespace(**CONFIG)
    root = Path("returns")
    root.mkdir(exist_ok=True)
    for s in (42,0,1):
        for f in (4,0,1,2,3,5):
            tr,va,te = [np.asarray(folds[f][k]) for k in ("train","validation","development")]
            for kind in MODELS:
                key = f"f{f}_{kind}_{s}"
                smoke = key=="f4_m3_42"
                path = root/(key+".zip")
                if not pilot and not (root/"f4_m3_42.zip").exists():
                    raise RuntimeError("pilot required")
                if smoke!=pilot or path.exists():
                    continue
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                heads,receipt = {},dict(config=CONFIG,seed=s,model=kind,fold=f,digest=digest,
                                        device=torch.cuda.get_device_name(),torch=str(torch.__version__))
                pred = {}
                for task in (("belief","risk") if kind in ("m1","m2") else ("joint",)):
                    model,info = train_single_head(kind,task,tr,va,tokens,off,sup,args,s,dev)
                    receipt[task] = info
                    heads[task] = {k:v.detach().cpu() for k,v in model.state_dict().items()}
                    b,c,r = predict_indices(model,tokens,off,te,args.batch_size,dev)
                    if task!="risk":
                        pred.update(b=b,c=c)
                    if task!="belief":
                        pred.update(r=r)
                    del model
                torch.cuda.synchronize()
                receipt.update(seconds=time.perf_counter()-start,
                               peak_mb=torch.cuda.max_memory_allocated()/2**20)
                if not all(np.isfinite(v).all() for v in pred.values()):
                    raise ValueError("invalid predictions")
                with zipfile.ZipFile(path.with_suffix(".tmp"),"w") as z:
                    buf = io.BytesIO()
                    np.savez(buf,ids=te,**pred)
                    z.writestr("pred.npz",buf.getvalue())
                    buf = io.BytesIO()
                    torch.save(heads,buf)
                    z.writestr("heads.pt",buf.getvalue())
                    z.writestr("receipt.json",json.dumps(receipt,allow_nan=False))
                path.with_suffix(".tmp").replace(path)
                print(key,receipt["seconds"],receipt["peak_mb"],len(tr)*20*len(heads)/receipt["seconds"],
                      flush=True)


def prepare():
    src = ROOT/"40"
    meta = pd.read_parquet(src/"meta.parquet")
    require(meta.year.isin([2023,2024,2025]).all(),"years")
    split = json.loads((src/"folds.json").read_text())
    folds = []
    for name in MAPS:
        part = {k:list(map(int,split[name][k])) for k in ("train","validation","development")}
        tr,va,te = [meta.iloc[v] for v in part.values()]
        require(te.year.eq(2025).all() and te.map_name.eq(name).all(),"development")
        for sub in (tr,va):
            require(sub.year.lt(2025).all() and not sub.match_id.isin(
                meta.match_id[meta.map_name.eq(name)]).any(),"source series")
        for col in ("event_id","match_id","rid"):
            a,b,c = [set(g[col]) for g in (tr,va,te)]
            require(not (a&b or b&c or a&c),"overlap")
        folds.append(part)
    OUT.mkdir(exist_ok=True)
    file = OUT/"data.zip"
    if not file.exists():
        x = np.load(src/"tokens.npy")
        x[:,8:11] = 0
        with zipfile.ZipFile(file,"x",zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            buf = io.BytesIO()
            np.save(buf,x)
            z.writestr("tokens.npy",buf.getvalue())
            z.write(src/"offsets.npy","offsets.npy")
            z.writestr("folds.json",json.dumps(folds))
            buf = io.BytesIO()
            with np.load(src/"privileged.npz") as y:
                np.savez(buf,**{k:y[k] for k in LABELS})
            z.writestr("privileged.npz",buf.getvalue())
    digest = sha(file)
    x,off,idx,sup = unpack(file,digest)
    require(idx==folds,"folds")
    original = np.load(src/"tokens.npy",mmap_mode="r")
    for j in set(range(20))-{8,9,10}:
        np.testing.assert_array_equal(original[:,j],x[:,j])
    np.testing.assert_array_equal(off,np.load(src/"offsets.npy"))
    with np.load(src/"privileged.npz") as y:
        for k in LABELS:
            np.testing.assert_array_equal(y[k],sup[k])
    source = Path(train.__file__).read_text(encoding="utf8")
    code = "\n".join(["import io,json,time,zipfile,hashlib,numpy as np","from pathlib import Path",
        "from types import SimpleNamespace",Path(__file__).with_name("belief_nets.py").read_text(encoding="utf8"),
        f"COLUMNS={COLUMNS!r}\nLABELS={LABELS!r}\nMODELS={MODELS!r}\nCONFIG={CONFIG!r}",
        inspect.getsource(batch),"make_batch=batch",source[source.index("def set_seed"):source.index("def train_fold")],
        inspect.getsource(unpack),inspect.getsource(launch),f"launch('data.zip','{digest}',pilot=PILOT)"])
    for mode in ("pilot","matrix"):
        script = f"PILOT={mode=='pilot'}\n"+code
        compile(script,mode,"exec")
        (OUT/(mode+".py")).write_text(script,encoding="utf8")
    notebook(code,digest)
    print(file,file.stat().st_size,digest)
    for model in MODELS:
        print(model,train.count_parameters(train.build_model(model,96,3,4,.1)))


def notebook(code,digest):
    """Alternative Chrome notebook. The notebook contains code and a digest only."""
    cells = [
        """from google.colab import files, runtime
import torch, hashlib
assert torch.cuda.is_available() and "T4" in torch.cuda.get_device_name()
print(torch.cuda.get_device_name())
uploaded = files.upload()
assert list(uploaded)==["data.zip"]
assert hashlib.sha256(uploaded["data.zip"]).hexdigest()==""" + repr(digest) + """
del uploaded""",
        "PILOT=True\n"+code,
        """# Continue only after checking the pilot throughput and memory.
assert Path('returns/f4_m3_42.zip').is_file()
launch('data.zip',""" + repr(digest) + """,pilot=False)
parts = sorted(Path("returns").glob("*.zip"))
assert len(parts)==72
with zipfile.ZipFile("results.zip","w") as archive:
    for part in parts:
        with zipfile.ZipFile(part) as result:
            assert sorted(result.namelist())==["heads.pt","pred.npz","receipt.json"]
            assert result.testzip() is None
        archive.write(part,part.name)
print(hashlib.sha256(Path('results.zip').read_bytes()).hexdigest())
files.download('results.zip')""",
        "# After the download has completed\nruntime.unassign()",
    ]
    for cell in cells:
        compile(cell,"colab","exec")
    nb = dict(nbformat=4,nbformat_minor=0,metadata={"accelerator":"GPU","colab":{"gpuType":"T4"}},
              cells=[dict(cell_type="code",source=c.splitlines(True),outputs=[],metadata={},
                          execution_count=None) for c in cells])
    (OUT/"belief40.ipynb").write_text(json.dumps(nb),encoding="utf8")


if __name__=="__main__":
    prepare()
