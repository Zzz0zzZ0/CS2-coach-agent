"""Persist 2023-2024 source-trained CatBoost models and fold preprocessors with exact 2025 parity checks."""
import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import MAPS, load, require, sha
from .export_v1 import ROOT
from .t4_review_v2 import SEEDS, SUFFIX
from .token_summary import extract_token_summary

OUT = ROOT / "frozen_cat_v1"
ARMS = ("tok_u3d", "tok_u3d_plus")
CAT_PARAMS = dict(
    iterations=60,
    depth=4,
    learning_rate=0.1,
    l2_leaf_reg=5,
    task_type="CPU",
    thread_count=2,
    verbose=False,
    allow_writing_files=False,
)


class CatPrep:
    """Pure-NumPy fold-local imputer+indicator+standardizer matching fair40.py sklearn pipeline."""

    def __init__(
        self,
        raw_dim: int,
        valid_cols: np.ndarray,
        imputer_statistics: np.ndarray,
        indicator_features: np.ndarray,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
    ):
        self.raw_dim = int(raw_dim)
        self.valid_cols = np.asarray(valid_cols, dtype=bool)
        self.imputer_statistics = np.asarray(imputer_statistics, dtype=np.float64)
        self.indicator_features = np.asarray(indicator_features, dtype=np.int64)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float64)

    @property
    def out_dim(self) -> int:
        return int(len(self.scaler_mean))

    @classmethod
    def fit(cls, mat_train: np.ndarray) -> "CatPrep":
        if mat_train.ndim != 2:
            raise ValueError(f"Expected 2D train array, got {mat_train.shape}")
        x64 = np.asarray(mat_train, dtype=np.float64)
        raw_dim = x64.shape[1]
        valid_cols = np.isfinite(x64).any(axis=0)
        if not valid_cols.any():
            raise ValueError("No columns with finite values in train split")
        sub = x64[:, valid_cols]
        imp = SimpleImputer(strategy="median", add_indicator=True)
        imp_arr = imp.fit_transform(sub)
        scaler = StandardScaler()
        scaler.fit(imp_arr)
        ind_feats = imp.indicator_.features_ if imp.indicator_ is not None else np.zeros(0, dtype=np.int64)
        return cls(
            raw_dim=raw_dim,
            valid_cols=valid_cols,
            imputer_statistics=imp.statistics_,
            indicator_features=ind_feats,
            scaler_mean=scaler.mean_,
            scaler_scale=scaler.scale_,
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != self.raw_dim:
            raise ValueError(f"Expected shape (*, {self.raw_dim}), got {x.shape}")
        sub = np.asarray(x[:, self.valid_cols], dtype=np.float64)
        fin = np.isfinite(sub)
        filled = np.where(fin, sub, self.imputer_statistics[None, :])
        if len(self.indicator_features) > 0:
            ind = (~fin[:, self.indicator_features]).astype(np.float64)
            arr = np.concatenate([filled, ind], axis=1)
        else:
            arr = filled
        safe_scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        out = (arr - self.scaler_mean[None, :]) / safe_scale
        if not np.isfinite(out).all():
            raise ValueError("Non-finite transformed CatPrep features")
        return out

    def to_dict(self) -> dict:
        return {
            "raw_dim": np.asarray(self.raw_dim, dtype=np.int64),
            "valid_cols": self.valid_cols.astype(bool),
            "imputer_statistics": self.imputer_statistics.astype(np.float64),
            "indicator_features": self.indicator_features.astype(np.int64),
            "scaler_mean": self.scaler_mean.astype(np.float64),
            "scaler_scale": self.scaler_scale.astype(np.float64),
        }

    @classmethod
    def from_dict(cls, d) -> "CatPrep":
        return cls(
            raw_dim=int(np.asarray(d["raw_dim"]).item()),
            valid_cols=np.asarray(d["valid_cols"], dtype=bool),
            imputer_statistics=np.asarray(d["imputer_statistics"], dtype=np.float64),
            indicator_features=np.asarray(d["indicator_features"], dtype=np.int64),
            scaler_mean=np.asarray(d["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(d["scaler_scale"], dtype=np.float64),
        )


def _fit_cat_model(x: np.ndarray, y: np.ndarray, seed: int) -> CatBoostClassifier:
    m = CatBoostClassifier(random_seed=seed, **CAT_PARAMS)
    if y.ndim == 2:
        row, cls = np.nonzero(y)
        m.fit(x[row], cls, sample_weight=y[row, cls])
    else:
        m.fit(x, y)
    return m


def predict_cat_fold(zip_path: Path, raw_mat: np.ndarray, seeds=SEEDS) -> dict:
    """Load persisted CatPrep and 12 .cbm models from zip_path and predict [p0, p1, p2, two0, two1, risk]."""
    with zipfile.ZipFile(zip_path) as z:
        with np.load(io.BytesIO(z.read("prep.npz"))) as d:
            prep = CatPrep.from_dict(d)
        x = prep.transform(raw_mat)
        out = {}
        ensemble = []
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for s in seeds:
                loaded = {}
                for head in ("belief", "two0", "two1", "risk"):
                    member = f"s{s}_{head}.cbm"
                    p = td_path / member
                    p.write_bytes(z.read(member))
                    clf = CatBoostClassifier()
                    clf.load_model(str(p))
                    loaded[head] = clf
                b = loaded["belief"].predict_proba(x, thread_count=2)
                c0 = loaded["two0"].predict_proba(x, thread_count=2)[:, 1]
                c1 = loaded["two1"].predict_proba(x, thread_count=2)[:, 1]
                r = loaded["risk"].predict_proba(x, thread_count=2)[:, 1]
                arr = np.c_[b, c0, c1, r].astype(np.float64)
                require(np.isfinite(arr).all() and ((arr >= 0.0) & (arr <= 1.0)).all(), f"invalid cat preds {zip_path}")
                out[s] = arr
                ensemble.append(arr)
        out["ens"] = np.mean(ensemble, axis=0)
    return out


def fit_and_freeze(horizons=(40, 55), arms=ARMS, out: Path = OUT) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"cat_params": CAT_PARAMS, "seeds": list(SEEDS), "archives": {}}
    max_diff_overall = 0.0

    for t in horizons:
        src = ROOT / str(t)
        u3d_tok_path = ROOT / f"{t}_u3d" / "tokens.npy"
        x = np.load(u3d_tok_path, mmap_mode="r")
        off = np.load(src / "offsets.npy")
        with np.load(src / "privileged.npz") as a:
            yb, yc, yr = a["belief"], a["cluster"], a["risk"]
        with np.load(src / "baseline.npz") as b:
            base_mat = np.c_[b["base"], b["pub"], b["local"]]
        folds = load(src / "folds.json")
        tok = extract_token_summary(x, off)
        tok_plus = np.c_[base_mat, tok]
        mats = {"tok_u3d": tok, "tok_u3d_plus": tok_plus}

        tok_sha = sha(u3d_tok_path)
        base_sha = sha(src / "baseline.npz")
        fair_dir = ROOT / f"fair{t}_v1"

        for arm in arms:
            mat = mats[arm]
            for i, name in enumerate(MAPS):
                key = f"t{t}_{arm}_{name}"
                zip_path = out / f"{key}.zip"
                tr = np.asarray(folds[name]["train"], dtype=np.int64)
                te = np.asarray(folds[name]["development"], dtype=np.int64)

                prep = CatPrep.fit(mat[tr])
                x_tr = prep.transform(mat[tr])

                tmp_zip = zip_path.with_suffix(".tmp")
                with tempfile.TemporaryDirectory() as td:
                    td_path = Path(td)
                    cbm_files = {}
                    for s in SEEDS:
                        for head, target in (
                            ("belief", yb[tr]),
                            ("two0", yc[tr, 0]),
                            ("two1", yc[tr, 1]),
                            ("risk", yr[tr]),
                        ):
                            clf = _fit_cat_model(x_tr, target, s)
                            fname = f"s{s}_{head}.cbm"
                            fpath = td_path / fname
                            clf.save_model(str(fpath))
                            cbm_files[fname] = fpath.read_bytes()

                    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2) as z:
                        buf = io.BytesIO()
                        np.savez(buf, **prep.to_dict())
                        z.writestr("prep.npz", buf.getvalue())
                        for fname, payload in cbm_files.items():
                            z.writestr(fname, payload)
                        rec_draft = {
                            "t": t,
                            "arm": arm,
                            "fold_idx": i,
                            "map_name": name,
                            "raw_dim": int(mat.shape[1]),
                            "out_dim": prep.out_dim,
                            "n_train": int(len(tr)),
                            "tokens_sha256": tok_sha,
                            "baseline_sha256": base_sha,
                            "cat_params": CAT_PARAMS,
                            "seeds": list(SEEDS),
                        }
                        z.writestr("receipt.json", json.dumps(rec_draft, indent=2, sort_keys=True))

                # Immediate disk-reload parity check against existing 2025 fair{t}_v1 parquet
                preds = predict_cat_fold(tmp_zip, mat[te], seeds=SEEDS)
                ref_pq = pd.read_parquet(fair_dir / f"{arm}_{name}.parquet")
                np.testing.assert_array_equal(ref_pq.index.to_numpy(), te)
                fold_max_diff = 0.0
                for s in SEEDS:
                    ref_arr = ref_pq[[f"{arm}_{s}_{k}" for k in SUFFIX]].to_numpy(dtype=np.float64)
                    diff = float(np.abs(preds[s] - ref_arr).max())
                    fold_max_diff = max(fold_max_diff, diff)
                require(fold_max_diff < 1e-7, f"2025 parity failed {key}: max_diff={fold_max_diff}")
                max_diff_overall = max(max_diff_overall, fold_max_diff)

                # Rewrite zip once cleanly with parity_max_diff stamped into receipt.json
                final_tmp = zip_path.with_suffix(".final.tmp")
                with zipfile.ZipFile(tmp_zip, "r") as zin, zipfile.ZipFile(
                    final_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=2
                ) as zout:
                    for item in zin.infolist():
                        if item.filename == "receipt.json":
                            rec = json.loads(zin.read(item.filename))
                            rec["parity_2025_max_diff"] = fold_max_diff
                            zout.writestr("receipt.json", json.dumps(rec, indent=2, sort_keys=True))
                        else:
                            zout.writestr(item.filename, zin.read(item.filename))
                tmp_zip.unlink()
                final_tmp.replace(zip_path)

                manifest["archives"][key] = {
                    "path": str(zip_path.as_posix()),
                    "sha256": sha(zip_path),
                    "raw_dim": int(mat.shape[1]),
                    "out_dim": prep.out_dim,
                    "parity_2025_max_diff": fold_max_diff,
                }
                print(
                    f"[{key}] raw={mat.shape[1]} -> out={prep.out_dim} | 2025 parity max_diff={fold_max_diff:.3e}",
                    flush=True,
                )

    manifest["max_parity_diff_overall"] = max_diff_overall
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf8")
    print(f"Froze {len(manifest['archives'])} archives cleanly; max_diff={max_diff_overall:.3e}", flush=True)
    return manifest


if __name__ == "__main__":
    with threadpool_limits(1):
        fit_and_freeze()
