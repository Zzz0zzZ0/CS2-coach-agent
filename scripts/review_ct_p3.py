"""Validate the downloaded Colab archive against the local anonymous fold bundle."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch

from scripts.run_ct_v2_fair import CFG, build, scale, v1, check, digest
from scripts.ct_p3_worker import ablate, plateau


@torch.no_grad()
def replay(task, family, seed, drop, data, fold, ids, rec):
    model = build(task, family, seed)
    model.load_state_dict(rec["state"])
    model.eval()
    history = rec["history"]
    check(np.isfinite(history).all(), "validation")
    five = task == "five"
    if five:
        check(len(history)==100 and not rec["plateau"], "five schedule")
    else:
        check(31<=len(history)<=155 and not any(plateau(history[:j]) for j in range(31,len(history))),
              "early stop")
        check(rec["plateau"] == plateau(history) and (rec["plateau"] or len(history)==155), "plateau")
    result = dict(steps=len(history)*(int(np.ceil(len(fold["train"])/16)) if five else 100),
                  selected_check=int(np.argmin(history))+1, plateau=rec["plateau"],
                  best=min(history), last=history[-1])
    for split in ("validation","test"):
        ix = fold[split]
        size = CFG[task]["batch"]
        parts = []
        for j in range(0,len(ix),size):
            rows = ix[j:j+size]
            b = {k:v[rows] for k,v in data.items()}
            if five:
                pred,z = model(ablate(b) if drop else b)
                parts.append(v1.reconstruction_loss(pred,b,model.permutations)[1])
                torch.testing.assert_close(z,rec["z"][rows],atol=1e-4,rtol=1e-4)
            else:
                parts.append(scale.components(model,b)[0])
        actual = torch.cat(parts)
        w = scale.weights(ids[ix])
        score = float(w @ actual.numpy().mean(1))
        if split=="validation":
            check(abs(score-min(history)) < 1e-5, "source best")
        else:
            saved = rec["parts"]
            result["replay_abs"] = abs(score-float(w @ saved.numpy().mean(1)))
            check(result["replay_abs"]<1e-5, "test replay")
            result["components"] = (w @ saved.numpy()).tolist()
            result["test"] = float(w @ saved.numpy().mean(1))
    if five:
        for rows in np.array_split(fold["train"], 12):
            b = {k:v[rows] for k,v in data.items()}
            z = model(ablate(b) if drop else b)[1]
            torch.testing.assert_close(z,rec["z"][rows],atol=1e-4,rtol=1e-4)
    return result


def review(archive, payload, out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=True)
    check(digest(payload)=="2ba954f5fe107080ae9a50ffdd56c9d7b20e83d8db83402e8b4381bd2682f909","payload")
    results = {}
    with ZipFile(archive) as src, np.load(payload) as arr:
        check(len(src.namelist())==126, "archive count")
        for task, folds in json.loads(str(arr["meta"])).items():
            ids = arr[task+"_ids"]
            data = {k.split("_",1)[1]:torch.from_numpy(arr[k]) for k in arr.files
                    if k.startswith(task+"_") and k!=task+"_ids"}
            for family in CFG["families"][:2 if task=="five" else 3]:
                for drop in ([0,1] if task=="five" else [0]):
                    group = []
                    for i,fold in enumerate(folds):
                        for seed in CFG["seeds"]:
                            name = f"{task}_{i}_{seed}_{family}_{drop}.pt"
                            blob = src.read(name)
                            rec = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
                            row = replay(task,family,seed,drop,data,fold,ids,rec)
                            group.append(dict(fold=i,seed=seed,**row))
                            if task=="five":
                                pt = out/name
                                if not pt.exists():
                                    pt.write_bytes(blob)
                                check(pt.read_bytes()==blob, name)
                        print(task,family,drop,i,flush=True)
                    results[f"{task}_{family}_{drop}"] = group
    return dict(archive=digest(archive), payload=digest(payload), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("payload",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    report = review(args.archive,args.payload,args.out)
    with (args.out/"review.json").open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
