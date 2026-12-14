"""Count indexed tick members only for development events, without fetching data."""
import re
import tarfile
from pathlib import Path

import pandas as pd

from scripts.topo_utility.common import DEV, YEARS, load, require, sha


def main():
    path = Path("output/tagnet/ct_v2/stier_01/meta.tar")
    plan = load(Path("datasets/selections/ct_v2_stier.json"))["pilot"]
    require(sha(path) == plan["meta_sha256"], "archive metadata")
    idx = pd.read_csv(DEV/"ready/index.csv", usecols=["event_id", "year", "map_uid"])
    require(idx.year.isin(YEARS).all(), "year")
    allowed = set(zip(idx.event_id, idx.year))
    found = []
    with tarfile.open(path) as archive:
        for member in archive:
            match = re.search(r"/(E\d+)_[^/]+_(202[345])/files.csv$", member.name)
            if not match or (match[1], int(match[2])) not in allowed:
                continue
            files = pd.read_csv(archive.extractfile(member))
            ticks = files[files.path.str.endswith("/ticks.parquet")].copy()
            ticks["event"] = match[1]
            ticks["year"] = int(match[2])
            ticks["uid"] = ticks.path.str.replace(
                r"^.*/(\d+)/m\d+_(de_\w+)/ticks.parquet$", r"\1_\2", regex=True)
            found.append(ticks[ticks.uid.isin(idx.map_uid)])
    table = pd.concat(found)
    print(table.groupby("year").agg(events=("event", "nunique"), maps=("uid", "nunique"),
                                    members=("path", "size"), bytes=("bytes", "sum")))
    print("eligible maps", idx.map_uid.nunique())


if __name__ == "__main__":
    main()
