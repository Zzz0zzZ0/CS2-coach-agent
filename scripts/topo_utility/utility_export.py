"""Export only events in the pinned D0 development index."""
from pathlib import Path
from .common import DEV, require, save, sha
from .dynamic_export import INDEX_SHA


def export(db, source, dest):
    index = DEV/"ready/index.csv"
    require(sha(index) == INDEX_SHA, "development index")
    db.read_csv(str(index)).create_view("idx")
    db.read_parquet(str(source)).create_view("raw_u")
    dest.mkdir(exist_ok=False)
    path = dest/"events.parquet"
    db.sql("""select map_uid, real_round, type, slot, steamid, t_throw, t_start, t_end, x0,y0,x,y,z
              from raw_u semi join (select map_uid, real_round from idx where year in (2023,2024,2025))
              using(map_uid, real_round)""").write_parquet(str(path))
    save(dest/"manifest.json", dict(events=sha(path)))


if __name__ == "__main__":
    import duckdb
    with duckdb.connect(config={"threads": 2}) as db:
        export(db, Path("output/stier_v1/utility.parquet"), DEV/"utility_snapshot")
