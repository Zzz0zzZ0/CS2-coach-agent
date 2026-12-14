"""55s isolated CPU baselines and controlled Colab replication."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import require, load, sha
from .export_unified_3d import build_unified_3d
from .fair40 import ROOT, CATS, fit, join_cat, summarize

SRC = ROOT / "55"
U3D = ROOT / "55_u3d"
FAIR = ROOT / "fair55_v1"
DEST = ROOT / "t4_55_prox_v2"
TREES = CATS[:2]
NETS = ("m2", "m3_aux_only", "m3")


def check():
    receipt = load(U3D / "receipt.json")
    require(receipt["windows"] == 46776 and receipt["years"] == [2023, 2024, 2025], "cohort")
    require(receipt["max_diff_non_ab"] == receipt["max_diff_non_nuke"] == 0, "distances")
    require(sha(U3D / "tokens.npy") == receipt["output_sha256"], "tokens")
    for k in ("tokens.npy", "privileged.npz"):
        require(sha(SRC / k) == receipt["source_sha256"][k], k)


def baseline():
    build_unified_3d(SRC, U3D)
    check()
    fit(SRC, FAIR, TREES)
    rows = pd.read_parquet(SRC / "meta.parquet")
    rows = rows[rows.year.eq(2025)].copy()
    rows["id"] = rows.index
    with np.load(SRC / "privileged.npz") as y:
        rows[["A", "B", "other"]] = y["counts"][rows.id]
        rows["risk"] = y["risk"][rows.id]
    rows = join_cat(rows.set_index("rid").sort_index(), FAIR, TREES)
    summarize(rows, FAIR, aux=True, models=TREES, pairs=[TREES[::-1]])


def prepare(*, verify_only=False):
    from .t4_bundle_v2 import prepare as bundle
    check()
    bundle(DEST, NETS, t=55, verify_only=verify_only)


def review(paths):
    from itertools import combinations
    from .t4_review_v2 import collect, import_results
    prepare(verify_only=True)  # Revalidate the anonymous package against local tensors and splits.
    import_results(paths, DEST, NETS)
    rows = join_cat(collect(DEST, NETS, DEST, t=55), FAIR, TREES)
    models = (*NETS, *TREES)
    pairs = [(b, a) if b in NETS or a in TREES else (a, b) for a, b in combinations(models, 2)]
    summarize(rows, DEST, aux=True, models=models, pairs=pairs)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("baseline", "prepare", "review"))
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        if args.action == "review":
            review(args.archives)
        elif args.action == "baseline":
            baseline()
        else:
            prepare()
