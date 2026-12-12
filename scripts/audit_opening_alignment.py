"""Read-only D1 alignment of engine captures with pinned clean-v1 records."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

from app.services.metrics_service import _side
from app.services.round_windows import PARSER_VERSION
from scripts.capture_opening_checks import BASELINE, baseline, series_id, sha256

# These aliases are accepted only after the actual lineups match by Steam ID and side.
ALIASES = {"team falcons": "falcons", "pvision": "parivision", "navi": "natus-vincere"}
TABLES = ("maps", "rounds", "round_slots", "positions", "events")


def team_slug(name):
    key = (name or "").strip().casefold()
    return ALIASES.get(key, key)


def align_round(meta, observed, record, slots, positions, events):
    """Separate source disagreement from exclusion by the product's buy threshold."""
    reasons = []
    row = dict(match_id=meta["match_id"], map_name=meta["map_name"], map_uid=meta["map_uid"],
               patch=meta["patch"], real_round=observed["round_number"], reasons=reasons,
               team=None, team_raw=None, ct_eq=None, live_places=[], aligned=False, eligible=False,
               freeze_end=observed["freeze_end_tick"], second=15, tick=None)
    if not record:
        reasons.append("missing_round")
        return row
    if (not meta["legal"] or meta["ambiguous"] or meta["flags"] or not meta["team1_slug"]
            or not meta["team2_slug"] or meta["team1_slug"] == meta["team2_slug"]):
        reasons.append("map_quality")
    if observed["freeze_end_tick"] != record["freeze_end"] or observed["end"] != record["end"]:
        reasons.append("boundary_mismatch")
    if not observed["clock"]["passed"]:
        reasons.extend(observed["clock"]["reasons"] or ["unverified_clock"])
    if observed["status"] != "ok" or observed["freeze_end_tick"] is None:
        reasons.append(observed["reason"] or "unknown_window")
        return row
    row["tick"] = observed["freeze_end_tick"] + 960
    if row["tick"] > observed["end"]:
        reasons.append("early_end")
    if record["ct_n"] != 5 or record["t_n"] != 5 or record["ct_team"] not in (1, 2):
        reasons.append("invalid_roster")
        return row
    team = row["team"] = meta[f"team{record['ct_team']}_slug"]
    by_slot = {s["slot"]: s["steamid"] for s in slots}
    start = {p["steamid"]: p for p in observed["start_players"]}
    sample = {p["steamid"]: p for p in observed["players"]}
    ct = [s for s in slots if s["side"] == "ct"]
    if (len(slots) != 10 or len(by_slot) != 10 or len(ct) != 5 or len(set(by_slot.values())) != 10
            or len(observed["start_players"]) != 10 or len(observed["players"]) != 10
            or set(by_slot.values()) != set(start) or set(start) != set(sample)):
        reasons.append("roster_identity")
        return row
    for s in slots:
        sid = s["steamid"]
        expected_team = record["ct_team"] if s["side"] == "ct" else 3 - record["ct_team"]
        if (s["team"] != expected_team or s["side"] not in ("ct", "t")
                or not sid or not sid.isdigit() or int(sid) == 0 or (start[sid]["health"] or 0) <= 0
                or any(_side(p["team_name"]).lower() != s["side"]
                       or team_slug(p["team_clan_name"]) != meta[f"team{s['team']}_slug"]
                       for p in (start[sid], sample[sid]))):
            reasons.append("team_or_side")
            break
    row["team_raw"] = start[ct[0]["steamid"]]["team_clan_name"]
    values = [s["equip"] for s in ct]
    if any(v is None or not math.isfinite(v) or v < 0 for v in values):
        reasons.append("unknown_equip")
    else:
        row["ct_eq"] = sum(values) / 5
        if row["ct_eq"] != record["ct_eq"]:
            reasons.append("ct_mean_mismatch")
        if any(s["equip"] != start[s["steamid"]]["current_equip_value"] for s in ct):
            reasons.append("freeze_equip_mismatch")
    if any(e["time"] is None or not math.isfinite(e["time"]) or e["post_end"] is None
           for e in events if e["type"] == "kill"):
        reasons.append("unknown_death_time")
    deaths = sorted([e["time"] * 64, by_slot.get(e["v_slot"], "")]
                    for e in events if e["type"] == "kill" and e["post_end"] is False and e["time"] is not None
                    and 0 <= e["time"] <= 15)
    if deaths != observed["deaths"]:
        reasons.append("death_event_mismatch")
    dead = {sid for _, sid in deaths}
    players = {p["steamid"]: p for p in positions}
    if len(positions) != 5 or set(players) != {s["steamid"] for s in ct}:
        reasons.append("ct_position_roster")
    else:
        for sid, p in players.items():
            raw = sample[sid]
            if p["team"] != record["ct_team"] or p["team_slug"] != team or p["map_name"] != meta["map_name"]:
                reasons.append("position_team_or_map")
            if (raw["health"] is None or p["alive"] is not (raw["health"] > 0)
                    or p["alive"] is not (sid not in dead)):
                reasons.append("alive_mismatch")
            if p["alive"]:
                place = p["place"]
                if (place or "").strip().casefold() in ("", "unknown", "none", "nan") or place != raw["last_place_name"]:
                    reasons.append("place_mismatch")
                elif any(raw[k] is None or not math.isfinite(raw[k]) or raw[k] != p[k] for k in "XYZ"):
                    reasons.append("coordinate_mismatch")
                else:
                    row["live_places"].append(place)
    row["live_places"].sort()
    row["aligned"] = not reasons
    if row["ct_eq"] is not None and row["ct_eq"] < 4000:
        reasons.append("low_equip")
    row["reasons"] = sorted(set(reasons))
    row["eligible"] = not reasons
    return row


def read_tables(root, uids):
    import pyarrow.parquet as pq

    with BASELINE.with_name("opening_sources.csv").open(encoding="utf-8") as stream:
        pinned = {Path(r["path"]).name: r["sha256"] for r in csv.DictReader(stream) if r["status"] == "verified"}
    tables = {}
    for name in TABLES:
        path = root / (name + ".parquet")
        if sha256(path) != pinned[path.name]:
            raise ValueError(f"Source hash mismatch: {path.name}")
        filters = [("map_uid", "in", list(uids))]
        if name == "positions":
            filters.extend([("t", "=", 15), ("side", "=", "ct")])
        grouped = defaultdict(list)
        for item in pq.read_table(path, filters=filters).to_pylist():
            grouped[item["map_uid"], item.get("real_round")].append(item)
        tables[name] = grouped
    return tables


def audit(data, captures, output):
    inputs = {}
    for path in sorted(captures.glob("*.json")):
        observed = json.loads(path.read_text(encoding="utf-8"))
        uid = observed["match_id"] + "_" + observed["map_name"]
        if (uid in inputs or observed["version"] != "opening-capture-v2"
                or observed["parser_version"] != PARSER_VERSION):
            raise ValueError(f"Duplicate or incompatible capture: {uid}")
        inputs[uid] = observed
    expected = {series_id(r["file"]) + "_" + r["map"]: (r["sha256"], int(r["rounds"])) for r in baseline()}
    if {uid: (d["demo_sha256"], len(d["rounds"])) for uid, d in inputs.items()} != expected:
        raise ValueError("Expected exactly one capture per baseline Demo")
    tables = read_tables(data, inputs)
    rows = []
    for uid, capture in inputs.items():
        meta, = tables["maps"][uid, None]
        if (not meta["patch"] or meta["patch"] != capture["patch"] or meta["map_name"] != capture["map_name"]
                or meta["match_id"] != capture["match_id"]):
            raise ValueError(f"Unconfirmed map or patch: {uid}")
        observed = capture["rounds"]
        if [r["round_number"] for r in observed] != list(range(1, meta["n_rounds_real"] + 1)):
            raise ValueError(f"Non-contiguous or incomplete capture: {uid}")
        for obs in observed:
            key = uid, obs["round_number"]
            record, = tables["rounds"][key] or [None]
            row = align_round(meta, obs, record, tables["round_slots"][key],
                              tables["positions"][key], tables["events"][key])
            rows.append(dict(row, demo_sha256=capture["demo_sha256"]))
    output.mkdir(parents=True, exist_ok=False)
    with (output / "rounds.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {}
    for name in sorted({r["map_name"] for r in rows}):
        group = [r for r in rows if r["map_name"] == name]
        summary[name] = dict(maps=len({r["map_uid"] for r in group}), rounds=len(group),
                             aligned=sum(r["aligned"] for r in group), eligible=sum(r["eligible"] for r in group),
                             exclusions=Counter(reason for r in group for reason in r["reasons"]))
    print(json.dumps(summary, indent=2))
    manifest = dict(version="aligned-openings-v1", summary=summary, rounds_sha256=sha256(output / "rounds.jsonl"),
                    captures={p.name: sha256(p) for p in sorted(captures.glob("*.json"))})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "captures", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    audit(**vars(parser.parse_args()))
