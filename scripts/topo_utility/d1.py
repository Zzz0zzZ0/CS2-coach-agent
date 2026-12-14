"""Offline D1 development baselines and anonymous source-only Colab package."""
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .common import DEV, MAPS, load, require, save, sha
from .cohort import folds

ROOT = DEV / "ready"
OUT = DEV / "d1"
HASH = "a289c08e3dc006efbeb690b23f699de92bc093abf49e1317116063c70d157c40"


def read():
    require(sha(ROOT/"manifest.json") == HASH, "D0 receipt")
    for name, h in load(ROOT/"manifest.json")["files"].items():
        require(sha(ROOT/name) == h, name)
    rows = pd.read_csv(ROOT/"index.csv")
    split = folds(rows)
    require(split == load(ROOT/"folds.json"), "D0 fold mismatch")
    raw = {}
    for m in MAPS:
        with np.load(ROOT/(m+".npz")) as z:
            ids = z["index"]
            np.testing.assert_array_equal(rows.index[rows.map_name == m], ids)
            for key in ("node_e", "node_n", "edge_e", "edge_n", "alive", "common"):
                v = z[key]
                if key not in raw:
                    raw[key] = np.empty((len(rows), *v.shape[1:]), v.dtype)
                raw[key][ids] = v
    raw["y"] = rows.y15.to_numpy(dtype="f")
    return rows, raw, split


def auc(r, score, label="y15"):
    w = 1/r.groupby("match_id").match_id.transform("size")
    return float(roc_auc_score(r[label], score, sample_weight=w))


def summary(raw, arm):
    cols = [raw["alive"].sum(-1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for prefix in ("node_", "edge_"):
            a = raw[prefix+arm]
            a = a.reshape(len(a), 3, -1, a.shape[-1])
            for fn in (np.nanmean, np.nanstd, np.nanmin, np.nanmax):
                cols.append(fn(a, axis=2).reshape(len(a), -1))
    return np.column_stack(cols)


def baselines(rows, raw, split):
    counts = raw["alive"].sum(-1)
    features = dict(count=np.c_[counts, 5-counts], economy=np.c_[counts, rows.ct_eq],
                    linear_EE=summary(raw, "e"), linear_NN=summary(raw, "n"))
    report, predictions = {}, {}
    for m in MAPS:
        tr, te = split[m]["train"], split[m]["development"]
        r = rows.loc[te]
        pred = {"prior": np.full(len(te), raw["y"][tr].mean())}
        for key, x in features.items():
            clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                LogisticRegression(C=1, max_iter=2000))
            clf.fit(x[tr], raw["y"][tr])
            pred[key] = clf.predict_proba(x[te])[:, 1]
        report[m] = {k: auc(r, v) for k, v in pred.items()}
        predictions.update({m+"_"+k: v for k, v in pred.items()})
        beta = raw["node_n"][te, 2, :, 2]
        keep = r.side_a.ge(0).to_numpy() & np.isfinite(beta).any(1)
        report[m]["side_beta"] = auc(r[keep], -np.nanmean(beta[keep], axis=1), "side_a")
        report[m]["side_support"] = int(keep.sum())
        print(m, report[m], flush=True)
    np.savez(OUT/"baseline.npz", **predictions)
    save(OUT/"baseline.json", report)


def pack(rows, raw, split):
    from .d1_model import schedule
    ids = np.flatnonzero((rows.year < 2025) & (rows.y15 >= 0))
    ids = np.random.default_rng(42).permutation(ids)
    index = np.full(len(rows), -1, dtype=int)
    index[ids] = np.arange(len(ids))
    arrays = {k: v[ids] for k, v in raw.items()}
    orders = {}
    for i, m in enumerate(MAPS):
        for part in ("train", "validation"):
            indices = index[split[m][part]]
            require((indices >= 0).all(), "non-source row")
            arrays[part+str(i)] = indices
        orders[m] = schedule(i, len(split[m]["train"]))[0]
    save(OUT/"order.json", orders)
    data = OUT/"D1.npz"
    np.savez_compressed(data, **arrays)
    source = Path(__file__).with_name("d1_model.py").read_text(encoding="utf8")
    launch = f"""
import io, shutil
from google.colab import files
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name()
blob, = files.upload().values()
fingerprint = hashlib.sha256(blob).hexdigest()
assert fingerprint == '{sha(data)}'
with np.load(io.BytesIO(blob), allow_pickle=False) as data:
    run(dict(data), fingerprint)
files.download(shutil.make_archive('d1_results', 'zip', 'd1_results'))
"""
    book = dict(nbformat=4, nbformat_minor=0,
                metadata=dict(accelerator="GPU", colab=dict(gpuType="T4"),
                              kernelspec=dict(name="python3", display_name="Python 3")),
                cells=[dict(cell_type="code", metadata={}, outputs=[], execution_count=None,
                            source=(source+launch).splitlines(True))])
    (OUT/"Topo_D1.ipynb").write_text(json.dumps(book), encoding="utf8")
    print(sha(data), data.stat().st_size)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=False)
    args = read()
    baselines(*args)
    pack(*args)
