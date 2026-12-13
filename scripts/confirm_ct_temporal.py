"""One offline run after A4 CPU review. Never import this module to start inference."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from scripts import prepare_ct_v2_stier as s
from scripts.ct_a4 import build_a4
from scripts.ct_temporal_stats import require, validate, summarize
from scripts.run_ct_v2_fair import build, scale, read, digest

PLAN = Path("datasets/selections/ct_v2_temporal_confirmation.json")
FROZEN = "3aee33aa4b06a93a4918caf86c38835848c664cd8ec841c9f7bff320cdfedb44"
ROOT = Path("output/tagnet/ct_v2")
P3 = ROOT/"p3_cloud01/p3_results.zip"
DEV = ROOT/"stier_01/clean_02"
OUT = ROOT/"temporal_confirmation"


def frozen():
    require(digest(PLAN)==FROZEN, "protocol drift")
    plan = read(PLAN)
    for path, h in plan["inputs"].items():
        require(digest(path)==h,path)
    for path, h in plan["source_lf"].items():
        require(sha256(Path(path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()==h,path)
    return plan


def grid(plan):
    expected = {(m,a,k,t) for m in plan["maps"] for a,models in plan["arms"].items()
                for k in models for t in plan["seeds"]}
    for r in plan["weights"]:
        key = (r["map"],r["arm"],r["model"],r["seed"])
        require(key in expected and r["fold"]=="G4__"+r["map"], "weight pairing")
        expected.remove(key)
    require(not expected,"incomplete grid")


def verified_models(plan, archive, receipt):
    grid(plan)
    require(receipt["archive"]==digest(archive) and
            receipt["p3"]==digest("datasets/evaluation/ct_v2_p3_replay.json"),"A4 replay digest")
    require(sorted((r["fold"],r["seed"]) for r in receipt["rows"])==
            [(i,t) for i in range(6) for t in plan["seeds"]],"A4 replay missing")
    models, manifest = [], []
    with ZipFile(P3) as p3, ZipFile(archive) as a4:
        require(len(a4.namelist())==18,"A4 archive size")
        for r in plan["weights"]:
            member = r["file"]
            plateau = r["arm"]=="plateau"
            edge = r["model"]=="a4"
            blob = (a4 if edge else p3).read(member) if plateau else Path(member).read_bytes()
            h = sha256(blob).hexdigest()
            require((edge and r["sha256"] is None) or h==r["sha256"],member)
            obj = torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
            model = (build_a4 if edge else build)("three",r["model"],r["seed"])
            model.load_state_dict(obj["state"] if plateau else obj, strict=True)
            manifest.append(dict(r,sha256=h))
            models.append((r,model.eval()))
    return models,manifest


def intake(plan):
    old = set()
    for path,h in s.CFG["excluded_series_sources"].items():
        require(digest(path)==h,path)
        old.update(pd.read_csv(path,dtype=str).series)
    maps,rounds = s.source("maps",s.MAP_COLUMNS),s.source("rounds",s.ROUND_COLUMNS)
    with patch.dict(s.CFG, years=plan["years"]):
        pool,_ = s.cohort(maps,rounds,old)
    slots = s.source("round_slots",s.PLAYER+["slot"],[("side","=","ct")])
    pos = s.source("positions",s.POSITION_COLUMNS,[("side","=","ct"),("year","in",plan["years"]),
                   ("map_name","in",plan["maps"]),("t","in",plan["seconds"])])
    meta,rows,_ = s.align(pool,slots,pos,plan["seconds"])
    meta = meta[s.KEY+["match_id","map_name","year","event_id"]]
    require(not meta.duplicated(s.KEY).any(),"duplicate window")
    validate(meta,pd.read_csv(DEV/"index.csv",dtype={"match_id":str}),read(DEV/"folds.json"),old,plan)
    arrays = s.features(rows,len(meta))
    return meta,{k:arrays[v] for k,v in dict(alive="node_mask",known="region_known",pairs="pair_mask",
                                              region="region",distance="distance").items()}


@torch.inference_mode()
def predict(meta, arrays, models, plan):
    data = {k:torch.from_numpy(v) for k,v in arrays.items()}
    preds = {(a,k):np.full((len(meta),len(plan["seeds"]),3),np.nan)
             for a,models_ in plan["arms"].items() for k in models_}
    for r,model in models:
        require(r["fold"]=="G4__"+r["map"],"wrong fold")
        ix = np.flatnonzero(meta.map_name==r["map"])
        dest = preds[r["arm"],r["model"]]
        j = plan["seeds"].index(r["seed"])
        require(len(ix)>0 and np.isnan(dest[ix,j]).all(),"empty or duplicate cell")
        for start in range(0,len(ix),128):
            batch = ix[start:start+128]
            dest[batch,j] = scale.components(model,{k:v[batch] for k,v in data.items()})[0].numpy()
    require(all(np.isfinite(v).all() for v in preds.values()),"missing predictions")
    return preds


def main(archive):
    torch.set_num_threads(1)
    plan = frozen()
    receipt = read(ROOT/"a4_ready/review.json")
    models,manifest = verified_models(plan,archive,receipt)
    OUT.mkdir(exist_ok=False)
    def save(name, obj):
        with (OUT/name).open("x") as stream:
            json.dump(obj,stream,indent=2,allow_nan=False)
    save("binding.json",dict(protocol=FROZEN,archive=receipt["archive"],weights=manifest))
    meta,arrays = intake(plan)
    meta.to_csv(OUT/"index.csv",index=False)
    np.savez_compressed(OUT/"features.npz",**arrays)
    preds = predict(meta,arrays,models,plan)
    np.savez_compressed(OUT/"components.npz",**{"_".join(k):v for k,v in preds.items()})
    save("report.json",dict(protocol=FROZEN,files={p.name:digest(p) for p in OUT.iterdir()},
                            results=summarize(meta,preds,plan)))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-a4-review",type=Path,required=True)
    main(parser.parse_args().after_a4_review)
