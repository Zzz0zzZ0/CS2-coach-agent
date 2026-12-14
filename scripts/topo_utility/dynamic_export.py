"""Restricted projection for the dynamic development audit."""
from pathlib import Path
from .common import DEV, require, save, sha
INDEX_SHA = "dc09e48993df4372dcd626fd57bb243015070f454a18b720d6a46cb4aee26eb8"


def export(db, source, dest):
    index = DEV/"ready/index.csv"
    require(sha(index) == INDEX_SHA, "development index")
    db.read_csv(str(index)).create_view("idx")
    db.execute("create temp table allowed as select map_uid,real_round,year from idx where year in (2023,2024,2025)")
    dest.mkdir(exist_ok=False)
    hashes = {}
    for name, columns in {
        "positions": "x.year,steamid,side,t,alive,X,Y,Z",
        "rounds": "bomb_plant,bomb_site,reason",
        "round_bomb": "plant_tick,site",
        "events": "time,post_end,site",
    }.items():
        db.read_parquet(str(source/(name+".parquet"))).create_view("raw_"+name)
        join = "map_uid,real_round" + (",year" if name == "positions" else "")
        where = {"positions": "where t in (30,40,55,70)", "events": "where type='plant'"}.get(name, "")
        path = dest/(name+".parquet")
        db.sql(f"""select x.map_uid,x.real_round,{columns} from raw_{name} x
                   semi join allowed using({join}) {where}""").write_parquet(str(path))
        hashes[name] = sha(path)
    save(dest/"manifest.json", hashes)


if __name__ == "__main__":
    import duckdb
    with duckdb.connect(config={"threads": 2}) as db:
        export(db, Path("output/stier_v1"), DEV/"dynamic_snapshot")
