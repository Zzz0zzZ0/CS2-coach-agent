"""Create an offline-tested, anonymous Colab bundle from frozen local inputs."""
import csv
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from scripts import run_ct_v2_fair as f, ct_p3_worker as worker
from scripts.run_ct_v2_fair import check, digest, read, scale, v1


def source():
    header = """from itertools import permutations
from types import SimpleNamespace
from unittest.mock import patch
from torch import nn
from torch.nn import functional as F
import torch, numpy as np
"""
    defs = [header, "CONDITIONS="+repr(v1.CONDITIONS), "CFG="+repr(f.CFG),
            "BASE="+repr(dict(graph_gru_count="graph_gru", mlp_gru_count="mlp_gru")),
            inspect.getsource(v1.ReconstructionModel), inspect.getsource(v1.reconstruction_loss),
            "v1=SimpleNamespace(ReconstructionModel=ReconstructionModel, CONDITIONS=CONDITIONS)",
            inspect.getsource(f.CountModel), inspect.getsource(scale.ScaleModel),
            "scale=SimpleNamespace(ScaleModel=ScaleModel)", inspect.getsource(scale.components),
            inspect.getsource(scale.weights), inspect.getsource(f.build), inspect.getsource(f.indices),
            inspect.getsource(worker), "runtime=SimpleNamespace(**globals().copy())"]
    return "\n".join(defs)


def prepare(out):
    out.mkdir(exist_ok=False)
    meta, arrays = {}, {}
    for path, sha in read(f.A1)["input_sha256"].items():
        check(digest(path) == sha, path)
    five, index = v1.load_inputs(f.DEV, f.FOLDS)
    folds = [r for r in read(f.FOLDS/"folds.json") if r["task"] == "G4"]
    for fold in folds:
        v1.validate_fold(fold, index)
    folder = scale.DATA
    check(digest(folder/"report.json") == scale.CFG["source_sha256"], "source")
    for path, sha in read(folder/"report.json")["files"].items():
        check(digest(folder/path) == sha, path)
    with (folder/"index.csv").open() as stream:
        matches = [x["match_id"] for x in csv.DictReader(stream)]
    with np.load(folder/"features.npz") as src:
        three = {k: src[v] for k,v in dict(alive="node_mask", known="region_known", pairs="pair_mask",
                                            distance="distance", region="region").items()}
    for task, rows, ids, data in [("five", folds, [x["series"] for x in index], five),
                                  ("three", read(folder/"folds.json"), matches, three)]:
        check([r["name"] for r in rows] == read(f.A1)["folds"], "map order")
        meta[task] = [{k:r[k] for k in ("train","validation","test")} for r in rows]
        ids = np.unique(ids, return_inverse=True)[1]
        for row in meta[task]:
            groups = [set(ids[ix]) for ix in row.values()]
            check(sum(map(len, groups)) == len(set.union(*groups)), "series leak")
        arrays[task+"_ids"] = ids
        arrays.update({task+"_"+k:v for k,v in data.items()})
    payload = out/"p3.npz"
    np.savez_compressed(payload, meta=json.dumps(meta), **arrays)
    code = source()
    ns = {}
    exec(code, ns)
    with np.load(payload) as data:
        ns["run_queue"](ns["runtime"], data, out/"smoke", True)
    launch = f"""
import io, hashlib, shutil
from google.colab import files, runtime as colab_runtime
assert torch.cuda.is_available(), 'Select GPU first'
blob, = files.upload().values()
assert hashlib.sha256(blob).hexdigest() == '{digest(payload)}'
with np.load(io.BytesIO(blob)) as data:
    run_queue(runtime, data, 'p3_results')
files.download(shutil.make_archive('p3_results', 'zip', 'p3_results'))
"""
    book = dict(nbformat=4, nbformat_minor=0, metadata=dict(accelerator="GPU",
                kernelspec=dict(name="python3", display_name="Python 3")),
                cells=[dict(cell_type="code", metadata={}, execution_count=None,
                            outputs=[], source=(code+launch).splitlines(True))])
    (out/"TAGNet_P3.ipynb").write_text(json.dumps(book), encoding="utf8")
    print(digest(payload), payload.stat().st_size)


if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]))
