"""Fold-local static/public feature fusion (m3_aux_only_plus) and controlled CP1 review."""
import argparse
import io
import json
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.topo_utility.common import DEV, MAPS, require, sha

ROOT = DEV / "causal_v1"

SEEDS = (42, 0, 1)
MODEL = "m3_aux_only_plus"
LABELS = ("counts", "belief", "cluster", "enemy_distance", "risk")
CONFIG = dict(
    d_model=96,
    n_layers=3,
    n_heads=4,
    dropout=0.1,
    encoding="prox_v2",
    epochs=20,
    batch_size=256,
    lr=0.0015,
    weight_decay=0.0001,
)


class ExtraFeatureScaler:
    """Fold-local median imputer, missingness indicator, and z-score scaler (zero non-train leakage)."""

    def __init__(
        self,
        raw_dim: int,
        keep_idx: np.ndarray,
        miss_idx: np.ndarray,
        median: np.ndarray,
        mean: np.ndarray,
        scale: np.ndarray,
        clip: float = 10.0,
    ):
        self.raw_dim = int(raw_dim)
        self.keep_idx = np.asarray(keep_idx, dtype=np.int64)
        self.miss_idx = np.asarray(miss_idx, dtype=np.int64)
        self.median = np.asarray(median, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.clip = float(clip)

    @property
    def out_dim(self) -> int:
        return int(len(self.keep_idx) + len(self.miss_idx))

    @classmethod
    def fit(cls, x_train: np.ndarray, clip: float = 10.0) -> "ExtraFeatureScaler":
        if x_train.ndim != 2:
            raise ValueError(f"Expected 2D train array, got shape {x_train.shape}")
        x64 = np.asarray(x_train, dtype=np.float64)
        raw_dim = x64.shape[1]
        keep_idx = np.flatnonzero(np.isfinite(x64).any(axis=0))
        if len(keep_idx) == 0:
            raise ValueError("No columns have any finite values in train split")
        xk = x64[:, keep_idx]
        nonfin = ~np.isfinite(xk)
        miss_idx = np.flatnonzero(nonfin.any(axis=0))
        median = np.nanmedian(np.where(np.isfinite(xk), xk, np.nan), axis=0)
        filled = np.where(np.isfinite(xk), xk, median[None, :])
        mean = filled.mean(axis=0)
        std = filled.std(axis=0)
        scale = np.where(std > 1e-8, std, 1.0)
        return cls(raw_dim, keep_idx, miss_idx, median, mean, scale, clip=clip)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != self.raw_dim:
            raise ValueError(f"Expected shape (*, {self.raw_dim}), got {x.shape}")
        xk = np.asarray(x[:, self.keep_idx], dtype=np.float64)
        finite = np.isfinite(xk)
        filled = np.where(finite, xk, self.median[None, :])
        z = np.clip((filled - self.mean[None, :]) / self.scale[None, :], -self.clip, self.clip).astype(np.float32)
        if len(self.miss_idx) > 0:
            miss_ind = (~finite[:, self.miss_idx]).astype(np.float32)
            out = np.concatenate([z, miss_ind], axis=1)
        else:
            out = z
        if not np.isfinite(out).all():
            raise ValueError("Non-finite transformed extra features")
        return out

    def to_dict(self) -> dict:
        return {
            "raw_dim": np.asarray(self.raw_dim, dtype=np.int64),
            "keep_idx": self.keep_idx.astype(np.int64),
            "miss_idx": self.miss_idx.astype(np.int64),
            "median": self.median.astype(np.float64),
            "mean": self.mean.astype(np.float64),
            "scale": self.scale.astype(np.float64),
            "clip": np.asarray(self.clip, dtype=np.float64),
        }

    @classmethod
    def from_dict(cls, d) -> "ExtraFeatureScaler":
        return cls(
            raw_dim=int(np.asarray(d["raw_dim"]).item()),
            keep_idx=np.asarray(d["keep_idx"], dtype=np.int64),
            miss_idx=np.asarray(d["miss_idx"], dtype=np.int64),
            median=np.asarray(d["median"], dtype=np.float64),
            mean=np.asarray(d["mean"], dtype=np.float64),
            scale=np.asarray(d["scale"], dtype=np.float64),
            clip=float(np.asarray(d["clip"]).item()),
        )


def load_raw_extra(src_dir: Path) -> np.ndarray:
    with np.load(src_dir / "baseline.npz") as b:
        return np.c_[b["base"], b["pub"], b["local"]].astype(np.float32)


def default_dest(t: int) -> Path:
    return ROOT / f"local_{t}_aux_plus_v1"


def train_local(t: int = 40, seeds=SEEDS, dest: Path | None = None):
    import torch
    from . import train_belief as train

    require(t in (40, 55), f"unsupported horizon t={t}")
    require(torch.cuda.is_available(), "CUDA GPU required for local training")
    dev = torch.device("cuda")
    src = ROOT / str(t)
    u3d_tok_path = ROOT / f"{t}_u3d" / "tokens.npy"
    dest = dest or default_dest(t)
    returns_dir = dest / "returns"
    returns_dir.mkdir(parents=True, exist_ok=True)

    tokens = np.load(u3d_tok_path).copy()
    tokens[:, 8:11] = 0.0
    require(np.isfinite(tokens).all(), "non-finite tokens")
    off = np.load(src / "offsets.npy")
    folds = json.loads((src / "folds.json").read_text(encoding="utf8"))
    with np.load(src / "privileged.npz") as y:
        sup = {k: y[k] for k in LABELS}
    raw_extra = load_raw_extra(src)

    n_rows = len(off) - 1
    require(len(raw_extra) == n_rows, "baseline/offsets row mismatch")
    tok_sha = sha(u3d_tok_path)
    base_sha = sha(src / "baseline.npz")

    store = train.build_padded_store(tokens, off)
    del tokens
    args = SimpleNamespace(**CONFIG)

    for s in seeds:
        for i in (4, 0, 1, 2, 3, 5):
            map_name = MAPS[i]
            key = f"f{i}_{MODEL}_{s}"
            path = returns_dir / f"{key}.zip"
            if path.exists():
                continue

            tr = np.asarray(folds[map_name]["train"], dtype=np.int64)
            va = np.asarray(folds[map_name]["validation"], dtype=np.int64)
            te = np.asarray(folds[map_name]["development"], dtype=np.int64)

            scaler = ExtraFeatureScaler.fit(raw_extra[tr])
            extra_fold = np.full((n_rows, scaler.out_dim), np.nan, dtype=np.float32)
            for idx in (tr, va, te):
                extra_fold[idx] = scaler.transform(raw_extra[idx])

            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            model, info = train.train_single_head(
                MODEL, "joint", tr, va, store, None, sup, args, s, dev, extra=extra_fold
            )
            heads = {"joint": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
            b, c, r = train.predict_indices(model, store, None, te, args.batch_size, dev, extra=extra_fold)
            del model
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak_mb = torch.cuda.max_memory_allocated() / 2**20

            require(all(np.isfinite(v).all() for v in (b, c, r)), f"non-finite predictions {key}")
            receipt = dict(
                config=CONFIG,
                seed=s,
                model=MODEL,
                fold=i,
                map_name=map_name,
                t=t,
                raw_extra_dim=int(raw_extra.shape[1]),
                extra_dim=int(scaler.out_dim),
                tokens_sha256=tok_sha,
                baseline_sha256=base_sha,
                device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                seconds=elapsed,
                peak_mb=peak_mb,
                joint=info,
            )

            tmp_path = path.with_suffix(".tmp")
            with zipfile.ZipFile(tmp_path, "w") as z:
                buf = io.BytesIO()
                np.savez(buf, ids=te, b=b, c=c, r=r)
                z.writestr("pred.npz", buf.getvalue())
                buf = io.BytesIO()
                torch.save(heads, buf)
                z.writestr("heads.pt", buf.getvalue())
                buf = io.BytesIO()
                np.savez(buf, **scaler.to_dict())
                z.writestr("prep.npz", buf.getvalue())
                z.writestr("receipt.json", json.dumps(receipt, allow_nan=False))
            tmp_path.replace(path)
            print(
                f"{key} {elapsed:.2f}s {peak_mb:.1f}MB {len(tr) * 20 / elapsed:.1f} wps (extra_dim={scaler.out_dim})",
                flush=True,
            )


def review_local(t: int = 40, dest: Path | None = None):
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits
    from . import train_belief as train
    from .fair40 import join_cat, summarize
    from .t4_review_v2 import SUFFIX, collect

    require(t in (40, 55), f"unsupported horizon t={t}")
    src = ROOT / str(t)
    dest = dest or default_dest(t)
    returns_dir = dest / "returns"
    seeds_eval = (0, 1, 42)
    expected_names = {f"f{i}_{MODEL}_{s}.zip" for i in range(6) for s in seeds_eval}
    present = {p.name for p in returns_dir.glob("*.zip")}
    require(present == expected_names, f"missing runs: {sorted(expected_names - present)}")

    tokens = np.load(ROOT / f"{t}_u3d" / "tokens.npy").copy()
    tokens[:, 8:11] = 0.0
    off = np.load(src / "offsets.npy")
    folds = json.loads((src / "folds.json").read_text(encoding="utf8"))
    raw_extra = load_raw_extra(src)
    meta = pd.read_parquet(src / "meta.parquet")
    with np.load(src / "privileged.npz") as y:
        counts = y["counts"]
        risk = y["risk"]

    tok_sha = sha(ROOT / f"{t}_u3d" / "tokens.npy")
    base_sha = sha(src / "baseline.npz")

    replay_rows = []
    ensemble = []
    predictions = {}
    dev_rows_id = meta.index[meta.year.eq(2025)].to_numpy()

    for s in seeds_eval:
        values = np.full((len(meta), 6), np.nan)
        for i, map_name in enumerate(MAPS):
            key = f"f{i}_{MODEL}_{s}"
            zip_path = returns_dir / f"{key}.zip"
            with zipfile.ZipFile(zip_path) as z:
                require(z.testzip() is None, f"damaged archive {key}")
                require(sorted(z.namelist()) == ["heads.pt", "pred.npz", "prep.npz", "receipt.json"], key)
                rec = json.loads(z.read("receipt.json"))
                require(
                    (rec["seed"], rec["model"], rec["fold"], rec["map_name"], rec["t"], rec["config"])
                    == (s, MODEL, i, map_name, t, CONFIG)
                    and rec["tokens_sha256"] == tok_sha
                    and rec["baseline_sha256"] == base_sha
                    and rec["raw_extra_dim"] == int(raw_extra.shape[1]),
                    key,
                )
                h = rec["joint"]
                require(
                    len(h["history"]) == 20
                    and h["best_epoch"] == min(h["history"], key=lambda a: a["joint_loss"])["epoch"],
                    key,
                )
                pred = np.load(io.BytesIO(z.read("pred.npz")))
                ids = pred["ids"]
                np.testing.assert_array_equal(ids, np.asarray(folds[map_name]["development"], dtype=np.int64))
                values[ids] = np.c_[pred["b"], pred["c"], pred["r"]]

                with np.load(io.BytesIO(z.read("prep.npz"))) as p_npz:
                    scaler = ExtraFeatureScaler.from_dict(p_npz)
                require(scaler.out_dim == rec["extra_dim"], key)
                heads = torch.load(io.BytesIO(z.read("heads.pt")), map_location="cpu", weights_only=True)
                model = train.build_model(MODEL, 96, 3, 4, 0.1, encoding="prox_v2", extra_dim=scaler.out_dim)
                model.load_state_dict(heads["joint"])

                sub_ids = ids[:16]
                extra_sub = np.zeros((len(meta), scaler.out_dim), dtype=np.float32)
                extra_sub[sub_ids] = scaler.transform(raw_extra[sub_ids])
                b, c, r = train.predict_indices(model, tokens, off, sub_ids, 16, torch.device("cpu"), extra=extra_sub)
                err = float(np.abs(np.c_[b, c, r] - values[sub_ids]).max())
                require(err < 1e-4, f"CPU replay {key}: err={err}")
                replay_rows.append([key, "joint", h["params"], h["best_epoch"], scaler.out_dim, err, rec["seconds"], rec["peak_mb"]])

        v = values[dev_rows_id]
        require(np.isfinite(v).all() and ((v >= 0) & (v <= 1)).all(), f"{MODEL}_{s}")
        ensemble.append(v)
        for j, k in enumerate(SUFFIX):
            predictions[f"{MODEL}_{s}_{k}"] = v[:, j]
    for j, k in enumerate(SUFFIX):
        predictions[f"{MODEL}_ens_{k}"] = np.mean(ensemble, axis=0)[:, j]

    pd.DataFrame(
        replay_rows, columns="run task params epoch extra_dim error run_seconds peak_mb".split()
    ).to_csv(dest / "replay.csv", index=False)

    plus_df = meta.iloc[dev_rows_id].copy()
    plus_df[["A", "B", "other"]] = counts[dev_rows_id]
    plus_df["risk"] = risk[dev_rows_id]
    plus_df["id"] = dev_rows_id
    plus_df = plus_df.set_index("rid")
    for col, arr in predictions.items():
        plus_df[col] = arr
    plus_df = plus_df.sort_index()

    with threadpool_limits(1):
        if t == 40:
            base = collect(ROOT / "t4_40_prox_v2", ("m3", "m2", "m3_nodist"), dest, "ref_prox_replay.csv", t=40)
            aux = collect(ROOT / "t4_40_aux_v1", ("m3_aux_only",), dest, "ref_aux_replay.csv", t=40)
            pd.testing.assert_frame_equal(base.loc[:, :"id"], aux.loc[:, :"id"])
            rows = join_cat(
                base.join(aux.filter(regex="^m3_aux_only_"), validate="1:1"),
                out=ROOT / "fair40_v1",
                cats=("tok_u3d", "tok_u3d_plus"),
            )
            models = (MODEL, "m3_aux_only", "m3", "m2", "m3_nodist", "tok_u3d", "tok_u3d_plus")
        else:
            base = collect(ROOT / "t4_55_prox_v2", ("m3", "m2", "m3_aux_only"), dest, "ref_prox_replay.csv", t=55)
            rows = join_cat(base, out=ROOT / "fair55_v1", cats=("tok_u3d", "tok_u3d_plus"))
            models = (MODEL, "m3_aux_only", "m3", "m2", "tok_u3d", "tok_u3d_plus")

        pd.testing.assert_frame_equal(rows.loc[:, :"id"], plus_df.loc[:, :"id"])
        rows = rows.join(plus_df.filter(regex=f"^{MODEL}_"), validate="1:1")
        pairs = [
            (MODEL, "m3_aux_only"),
            (MODEL, "tok_u3d_plus"),
            (MODEL, "tok_u3d"),
            (MODEL, "m2"),
            (MODEL, "m3"),
            ("m3_aux_only", "m2"),
            ("m3", "m3_aux_only"),
        ]
        if t == 40:
            pairs.append((MODEL, "m3_nodist"))
        summarize(rows, dest, aux=True, models=models, pairs=pairs)

    scores = pd.read_csv(dest / "scores.csv")
    row_a = scores[
        (scores.part == "all")
        & (scores.scope.astype(str) == "6")
        & (scores.arm == f"{MODEL}-m3_aux_only")
        & (scores.seed == "ens")
        & (scores.metric == "auc")
    ].iloc[0]
    row_b = scores[
        (scores.part == "all")
        & (scores.scope.astype(str) == "6")
        & (scores.arm == f"{MODEL}-tok_u3d_plus")
        & (scores.seed == "ens")
        & (scores.metric == "auc")
    ].iloc[0]
    cond_a = bool(row_a["lo"] > 0.0)
    cond_b = bool(row_b["estimate"] >= -0.001)
    verdict = {
        "t": t,
        "cond_a_aux_plus_minus_aux": {
            "estimate": float(row_a["estimate"]),
            "lo": float(row_a["lo"]),
            "hi": float(row_a["hi"]),
            "valid": int(row_a["valid"]),
            "pass": cond_a,
        },
        "cond_b_aux_plus_minus_tok_u3d_plus": {
            "estimate": float(row_b["estimate"]),
            "lo": float(row_b["lo"]),
            "hi": float(row_b["hi"]),
            "valid": int(row_b["valid"]),
            "pass": cond_b,
        },
        "gate_pass": bool(cond_a and cond_b),
    }
    (dest / "gate_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf8")
    print("GATE VERDICT:", json.dumps(verdict, indent=2), flush=True)
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "review"))
    parser.add_argument("--t", type=int, default=40, choices=(40, 55))
    args = parser.parse_args()
    if args.action == "train":
        train_local(args.t)
    else:
        review_local(args.t)


if __name__ == "__main__":
    main()
