"""Recount every D2 group directly from aligned records using independent SQLite queries."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from app.services.opening_comparison import compare_openings, summarize, unique_rounds
from scripts.capture_opening_checks import sha256


def load_alignment(folder):
    path = folder / "rounds.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != "aligned-openings-v1" or sha256(path) != manifest["rounds_sha256"]:
        raise ValueError("Stale or corrupted alignment")
    rows = unique_rounds(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    if not rows or any(r.get("started_at") is not None for r in rows):
        raise ValueError("Expected an undated aligned library")
    return rows, manifest["rounds_sha256"]


def recount(db, group, name, clause="1", params=()):
    places = {"de_inferno": ["Banana", "Apartments", "Arch"],
              "de_mirage": ["SnipersNest", "Catwalk", "Connector"]}[name]
    if set(group["conditions"]) != set(places):
        raise ValueError("Wrong condition set")
    for place in places:
        count, matches, hits = db.execute("""
            SELECT count(*), count(distinct series),
                   coalesce(sum((SELECT count(*) FROM json_each(places) WHERE value = ?) >= ?), 0)
            FROM observations WHERE map_name = ? AND aligned AND equip >= 4000 AND """ + clause,
            (place, 2 if place == "Banana" else 1, name, *params)).fetchone()
        if (count, matches, hits) != (group["rounds"], group["matches"], group["conditions"][place]["hits"]):
            raise ValueError(f"Independent count mismatch for {name} {place}")
    return len(places)


def check(folder, output, query=None):
    rows, digest = load_alignment(folder)
    checks = 0
    totals = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE observations AS SELECT json_extract(value,'$.map_name') map_name, "
                   "json_extract(value,'$.match_id') series, json_extract(value,'$.team') team, "
                   "json_extract(value,'$.ct_eq') equip, json_extract(value,'$.aligned') aligned, "
                   "json_extract(value,'$.live_places') places FROM json_each(?)", (json.dumps(rows),))
        for name in ("de_mirage", "de_inferno"):
            summary = summarize([r for r in rows if r["map_name"] == name], name)
            summary.pop("samples")
            checks += recount(db, summary, name)
            totals[name] = summary
        for uid, team in sorted({(r["map_uid"], r["team"]) for r in rows if r["team"]}):
            current = [r for r in rows if r["map_uid"] == uid]
            name, match = current[0]["map_name"], current[0]["match_id"]
            report = compare_openings(current, rows, team)
            if query is not None and query(current, team) != report:
                raise ValueError(f"Index disagrees with aligned records for {uid} {team}")
            checks += recount(db, report["current"], name, "series=? AND team=?", (match, team))
            checks += recount(db, report["history"], name, "series<>? AND team=?", (match, team))
            checks += recount(db, report["peers"], name, "series<>? AND team<>?", (match, team))
    result = dict(count_checks=checks, rounds_sha256=digest, totals=totals)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    check(**vars(parser.parse_args()))
