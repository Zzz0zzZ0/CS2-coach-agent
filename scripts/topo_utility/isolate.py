"""Only the restricted export process accesses mixed-year Parquet."""
from pathlib import Path

from .common import COLUMNS, DEV, YEARS, require, save, sha


def export(db, source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name, fields in COLUMNS.items():
        view = f"raw_{name}"
        db.read_parquet(str(source / f"{name}.parquet")).create_view(view)
        if name == "maps":
            db.execute(f"CREATE TEMP TABLE allowed AS SELECT map_uid, year FROM {view} WHERE year IN {YEARS}")
        projection = ", ".join(f'x."{c}"' for c in fields.split())
        join = "map_uid, year" if name in ("maps", "positions") else "map_uid"
        extra = {"positions": "AND t IN (10,15,20)", "events": "AND type IN ('kill','end')"}.get(name, "")
        db.execute(f"""CREATE TEMP VIEW dev_{name} AS
            SELECT {projection} FROM {view} x SEMI JOIN allowed USING ({join})
            WHERE true {extra}""")
        path = dest / f"{name}.parquet"
        db.sql(f"SELECT * FROM dev_{name}").write_parquet(str(path))
        manifest[name] = sha(path)
    require(db.sql("SELECT count(*)=count(DISTINCT map_uid) FROM allowed").fetchall()[0][0],
            "ambiguous development map key")
    save(dest / "manifest.json", manifest)


if __name__ == "__main__":
    import duckdb
    with duckdb.connect(config={"threads": 2}) as connection:
        export(connection, Path("output/stier_v1"), DEV / "snapshot")
