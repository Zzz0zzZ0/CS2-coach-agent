"""Build a local, unscored V1 case pack without demo IDs or player names."""
import argparse
import json
from pathlib import Path
import numpy as np

from scripts.analyze_ct_p3 import support
from scripts.evaluate_ct_context_retrieval import load_experiment, model_inputs
from scripts.export_ct_deployment_evidence import observed_tracks
from scripts.run_ct_v2_fair import check, digest, read, DEV
from app.services.ct_context_retrieval_service import normalize_source, context_embedding, squared_distance


def ranks(tr, state, full, valid):
    tr = np.asarray(tr)
    check(valid.sum()>=5,"equipment support")
    result = {}
    for mode,d,mask in [("state",state,np.ones(len(tr),bool)),
                        ("full",full,np.ones(len(tr),bool)),("matched",full,valid)]:
        check(np.isfinite(d).all(),"distance")
        ids = tr[mask][np.lexsort((tr[mask],d[mask]))[:3]]
        check(len(set(ids))==3,"top three")
        result[mode] = ids.tolist()
    return result


def build():
    protocol = Path("datasets/selections/ct_context_retrieval_matrix.json")
    cfg,index,folds,c,evidence,data = load_experiment(protocol)
    check(cfg["seeds"]==[0,1,42] and "graph_gru" in cfg["conditions"], "V1 matrix")
    context = read(Path(cfg["context_dir"])/"context.json")
    raw = {}
    for name,h in read(DEV/"report.json")["raw_input_sha256"].items():
        if name.endswith("_snapshots.json"):
            check(digest(name)==h,name)
            doc = read(name)
            for row in doc["rounds"]:
                if row["side"]=="CT":
                    key = f"{doc['source_demo_sha256']}:{row['round_number']}:CT"
                    check(key not in raw,"duplicate")
                    raw[key] = row["snapshots"]

    cases,windows = [],{}
    def window(i):
        key = f"w{i:04}"
        if key not in windows:
            x = index[i]
            frames = raw[x["id"]]
            ctx = context[i]["snapshots"]
            check(len(frames)==len(ctx)==5 and all(a["tick"]==b["tick"] for a,b in zip(frames,ctx)),
                  "snapshot mismatch")
            tracks = observed_tracks(frames)
            check(len(tracks)==5,"roster")
            windows[key] = dict(map=x["map"],xy=[[point[:2] for point in track] for track in tracks],
                equipment_ct=[v["equipment_total"]["CT"] for v in ctx],
                score_before={k:context[i]["score_before"][k] for k in ("CT","T")},
                throws_ct=[v["utility"]["recorded_ct_throws"] for v in ctx])
        return key

    for name,f in sorted(folds.items()):
        if not name.startswith("G4__"):
            continue
        tr,te = np.asarray(f["train"]),np.asarray(f["test"])
        check(np.array_equal(te,[i for i,x in enumerate(index) if x["map"]==name[4:]]),"query order")
        ctx = context_embedding({k:v[tr] for k,v in c.items()},{k:v[te] for k,v in c.items()})
        check(ctx["source_supported"] and ctx["query_supported"][:3].all(),"unknown context")
        distances = []
        for _,_,s,q,_ in model_inputs(dict(cfg,conditions=["graph_gru"]),f,te,evidence,data,False):
            a,b,_ = normalize_source(s,q)
            distances.append(squared_distance(b[:3],a))
        check(len(distances)==3,"missing seeds")
        state = np.mean(distances,axis=0)
        full = .5*(state+squared_distance(ctx["queries"][:3],ctx["source"]))
        valid,_ = support(c["equipment"][:,0],tr,te)
        for j,i in enumerate(te[:3]):
            top = ranks(tr,state[j],full[j],valid[j])
            check(all(index[t]["series"]!=index[i]["series"] and index[t]["map"]!=index[i]["map"]
                      for group in top.values() for t in group),"candidate leakage")
            cases.append(dict(query=window(i),top3={k:list(map(window,v)) for k,v in top.items()}))
    check(len(cases)==18 and len({r["query"] for r in cases})==18,"coverage")
    return dict(protocol=digest(protocol), seconds=[10,12,15,18,20],
                coordinates="CT slots x observations x XY, native axes relative to live centroid at 10s; null if dead",
                retrieval="V1 graph_gru mean normalized squared distances across 0/1/42; full 50% context; matched full within source first-frame equipment quartile",
                utility="Recorded CT throws, not inventory", cases=cases, windows=windows)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    path = parser.parse_args().output
    serialized = json.dumps(build(),allow_nan=False,indent=2)
    with path.open("x",encoding="utf8") as stream:
        stream.write(serialized)
    path.chmod(0o444)
