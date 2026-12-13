"""Package locally or replay the returned A4 zip. Never start a GPU job locally."""
import argparse
import inspect
import io
import json
import time
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from scripts import review_ct_p3 as review
from scripts.build_ct_p3_colab import source
from scripts.ct_a4 import EdgeMessage, build_a4
from scripts.run_ct_v2_fair import build, scale, indices, read, check, digest, CFG

P3 = Path("datasets/evaluation/ct_v2_p3_replay.json")
BUNDLE = Path("output/tagnet/ct_v2/p3_cloud01/p3.npz")


def contract(data, fold):
    torch.set_num_threads(1)
    ix = next(indices("three", fold["train"], 0))
    b = {k:v[ix] for k,v in data.items()}
    net = build_a4("three", "a4", 0)
    params = sum(p.numel() for p in net.parameters())
    ref = build("three","graph",0)
    check(params == 108348+128 and abs(params/108381-1)<.05, "capacity")
    with torch.no_grad():
        pred, z = net(b)
        perm = [3,1,4,0,2]
        pb = {k:v[:,:,perm][:,:,:,perm] if k in ("pairs","distance") else v[:,:,perm]
              for k,v in b.items()}
        torch.testing.assert_close(net(pb)[1],z,atol=1e-6,rtol=1e-5)
        check((~b["alive"]).any(), "no dead slots")
        noisy = dict(b, region=b["region"].masked_fill(~b["alive"][...,None],99),
                     known=b["known"] | ~b["alive"], distance=b["distance"].masked_fill(~b["pairs"],99))
        torch.testing.assert_close(net(noisy)[0],pred,rtol=0,atol=0)
        for t in (1,2):
            alt = {k:v.clone() for k,v in b.items()}
            for v in alt.values():
                v[:,t:] = v[:,t:].flip(0)
            torch.testing.assert_close(net.prefix_states(alt)[:,:t],net.prefix_states(b)[:,:t],rtol=0,atol=0)
        zero = build_a4("three","a4",0)
        for layer in zero.layers:
            layer["message"].weight.zero_()
        torch.testing.assert_close(zero(b)[0],ref(b)[0],atol=1e-6,rtol=1e-5)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    times = []
    for _ in range(13):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        scale.components(net,b)[0].mean().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True)
        opt.step()
        times.append(1000*(time.perf_counter()-start))
    check(all(l["message"].weight.grad.abs().sum()>0 for l in net.layers),"gradient")
    print(dict(parameters=params, cpu_median_ms=float(np.median(times[3:]))))


def package(out):
    check(digest(BUNDLE)==read(P3)["payload"], "P3 input")
    out.mkdir(exist_ok=False)
    payload = out/"a4.npz"
    with np.load(BUNDLE) as src:
        folds = json.loads(str(src["meta"]))["three"]
        check(len(folds)==6 and len(CFG["seeds"])==3, "grid")
        arrays = {k:src[k] for k in src.files if k.startswith("three_")}
        np.savez_compressed(payload, meta=json.dumps(dict(three=folds)), **arrays)
    contract({k[6:]:torch.from_numpy(v) for k,v in arrays.items() if k!="three_ids"},folds[0])
    code = "\n".join([source(),inspect.getsource(EdgeMessage),inspect.getsource(build_a4),
                       "runtime.build = build_a4"])
    ns = {}
    exec(code, ns)
    with np.load(payload) as data:
        ns["run_queue"](ns["runtime"], data, out/"smoke", smoke=True, a4=True)
    code += f"""
import io, hashlib, shutil
from google.colab import files
assert 'T4' in torch.cuda.get_device_name()
blob, = files.upload().values()
assert hashlib.sha256(blob).hexdigest() == '{digest(payload)}'
with np.load(io.BytesIO(blob)) as data:
    run_queue(runtime, data, 'a4_results', a4=True)
files.download(shutil.make_archive('a4_results', 'zip', 'a4_results'))
"""
    compile(code, "a4", "exec")
    book = dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator="GPU",
                kernelspec=dict(name="python3", display_name="Python 3")),
                cells=[dict(cell_type="code", metadata={}, execution_count=None,
                            outputs=[], source=code.splitlines(True))])
    (out/"TAGNet_A4.ipynb").write_text(json.dumps(book), encoding="utf8")
    print(digest(payload))


def replay(out, archive):
    torch.set_num_threads(1)
    prior = read(P3)
    check(digest(BUNDLE)==prior["payload"],"input drift")
    rows = []
    with ZipFile(archive) as src, np.load(BUNDLE) as arr, patch.object(review,"build",build_a4):
        check(len(src.namelist())==18, "archive count")
        data = {k[6:]:torch.from_numpy(arr[k]) for k in arr.files if k.startswith("three_") and k!="three_ids"}
        for i,fold in enumerate(json.loads(str(arr["meta"]))["three"]):
            for seed in CFG["seeds"]:
                blob = src.read(f"three_{i}_{seed}_a4_0.pt")
                rec = torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
                row = review.replay("three","a4",seed,0,data,fold,arr["three_ids"],rec)
                delta = {}
                for family in CFG["families"]:
                    base, = [v for v in prior["results"][f"three_{family}_0"]
                             if v["fold"]==i and v["seed"]==seed]
                    delta[family] = dict(test=row["test"]-base["test"],
                        components=np.subtract(row["components"],base["components"]).tolist())
                rows.append(dict(fold=i,seed=seed,delta=delta,**row))
    with (out/"review.json").open("x") as stream:
        json.dump(dict(archive=digest(archive),p3=digest(P3),order=["survival","region","distance"],
                       rows=rows),stream,indent=2,allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--archive",type=Path)
    args = parser.parse_args()
    if args.archive:
        replay(args.out,args.archive)
    else:
        package(args.out)
