"""Build once offline. Query complete map slices through a read-only SQLite connection."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from app.services.opening_comparison import RULES, VERSION, compare_openings, unique_rounds


def _digest(records):
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()


def build_index(rows, path):
    path = Path(path)
    ordered = unique_rounds(rows)
    if not ordered:
        raise ValueError("No verified records")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=False)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE openings (
            map_name TEXT, map_uid TEXT, number INTEGER, team TEXT, body TEXT NOT NULL,
            PRIMARY KEY(map_name, map_uid, number)) WITHOUT ROWID""")
        db.execute("CREATE TABLE slices (name TEXT PRIMARY KEY, version TEXT, digest TEXT)")
        for name in RULES:
            group = [r for r in ordered if r["map_name"] == name]
            bodies = [json.dumps(r, ensure_ascii=False, sort_keys=True, allow_nan=False) for r in group]
            db.executemany("INSERT INTO openings VALUES (?,?,?,?,?)",
                           [(name, r["map_uid"], r["real_round"], r["team"], body)
                            for r, body in zip(group, bodies, strict=True)])
            db.execute("INSERT INTO slices VALUES (?,?,?)", (name, VERSION, _digest(bodies)))


def _read(path, name):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
        db.execute("BEGIN")
        info = db.execute("SELECT version,digest FROM slices WHERE name=?", (name,)).fetchone()
        bodies = [item[0] for item in db.execute(
            "SELECT body FROM openings WHERE map_name=? ORDER BY map_uid,number", (name,))]
        if not info or info != (VERSION, _digest(bodies)):
            raise ValueError("Changed or incompatible opening index")
        return [json.loads(body) for body in bodies], info[1]


def query_index(current, team, path):
    status, digest, rows = "unavailable", None, []
    if path and Path(path).is_file():
        try:
            rows, digest = _read(Path(path), current[0]["map_name"])
            status = "available"
            # For a renamed upload the digest is the only current match key.
            # Use a known copy to exclude its entire series, or stay local.
            ref = current[0]
            if ref["match_id"] == ref["demo_sha256"]:
                series = {r["match_id"] for r in rows if r["demo_sha256"] == ref["demo_sha256"]}
                if len(series) == 1:
                    rows = [r for r in rows if r["match_id"] not in series]
                else:
                    rows, status = [], "identity_missing"
        except (sqlite3.Error, OSError, ValueError, TypeError):
            status = "invalid"
    return dict(compare_openings(current, rows, team), library_status=status, slice_sha256=digest)
