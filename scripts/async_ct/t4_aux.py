"""Prepare locally, or verify anonymous T4 returns and run paired comparisons."""
import argparse
from pathlib import Path
from shutil import copyfile

import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.topo_utility.common import sha, require
from .t4_bundle_v2 import ROOT, OUT, prepare
from .t4_review_v2 import collect, import_results
from .fair40 import CATS, join_cat, summarize

DEST = ROOT / "t4_40_aux_v1"
AUX = ("m3_aux_only",)


def compare40():
    """Read the existing receipts without changing either experiment."""
    dest = ROOT / "aux40_pairs_v1"
    dest.mkdir(exist_ok=True)
    base = collect(models=("m3_nodist",), replay_dir=dest, replay_name="reference.csv")
    aux = collect(DEST, AUX, dest)
    pd.testing.assert_frame_equal(base.loc[:, :"id"], aux.loc[:, :"id"])
    rows = join_cat(base.join(aux.filter(regex="^m3_aux_only_"), validate="1:1"), cats=CATS[:2])
    refs = (*CATS[:2], "m3_nodist")
    summarize(rows, dest, aux=True, models=(*AUX, *refs), pairs=[(AUX[0], a) for a in refs])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "review", "compare40"])
    parser.add_argument("archives", nargs="*", type=Path)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    source = OUT / "data.zip"
    target = DEST / "data.zip"
    require(sha(source) == "767876c928ccb75eac08f5e0946a2c777a5d17fc72eb86af1f8debe3cf4645b5", "source digest")
    if args.action == "prepare" and not target.exists():
        copyfile(source, target)
    require(sha(target) == sha(source), "different input")
    if args.action == "compare40":
        return compare40()
    if args.action == "prepare":
        prepare(DEST, AUX)
        return
    import_results(args.archives, DEST, AUX)
    rows = collect(models=("m3", "m2"), replay_dir=DEST, replay_name="reference_replay.csv")
    other = collect(DEST, AUX, DEST)
    pd.testing.assert_frame_equal(rows.loc[:, :"id"], other.loc[:, :"id"])
    summarize(rows.join(other.filter(regex="^m3_aux_only_"), validate="1:1"), DEST, aux=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
