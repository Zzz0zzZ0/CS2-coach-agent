"""Capture engine-clock and player evidence for a local cross-check of the V2 baseline."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from app.services.opening_timing_service import CLOCK_PROPERTIES, audit_opening_timing
from app.services.parser_service import TacticalDemoParser
from app.services.round_windows import PARSER_VERSION

MAPS = ("de_mirage", "de_inferno")
BASELINE = Path(__file__).resolve().parents[1] / "docs/product_v2/baseline_20261212.csv"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(path, expected):
    digest = sha256(path)
    if digest != expected["sha256"]:
        raise ValueError(f"Demo hash changed: {path.name}")
    loaded = TacticalDemoParser(str(path))
    header = loaded.parser.parse_header()
    ends, start = loaded._completed_rounds()
    if header["map_name"] != expected["map"] or len(ends) != int(expected["rounds"]):
        raise ValueError(f"Map or round count changed: {path.name}")
    roster = loaded.parse_round_rosters(ends, start_tick=start)
    windows, ticks = [], set()
    for number, end in enumerate(ends["tick"], 1):
        freeze = roster[number]["freeze_end_tick"]
        reason = None
        if freeze is None or roster[number]["window_status"] != "complete":
            reason = "uncertain_boundary"
        elif end < freeze + 15 * 64:
            reason = "early_end"
        else:
            ticks.update(freeze + i * 64 for i in range(16))
        windows.append(dict(round_number=number, side="CT", freeze_end_tick=freeze, end=int(end),
                            reason=reason, status="excluded" if reason else "ok"))
    if not ticks:
        raise ValueError(f"No observable windows: {path.name}")
    columns = ["team_name", "team_clan_name", "health", "current_equip_value", "last_place_name", "X", "Y", "Z"]
    frame = loaded.parser.parse_ticks(columns + CLOCK_PROPERTIES, ticks=sorted(ticks))
    clock = audit_opening_timing(windows, frame, through_second=15)
    deaths = loaded._parse_event("player_death")
    if not {"tick", "user_steamid"}.issubset(deaths):
        raise ValueError(f"No death evidence: {path.name}")

    def snapshot(tick):
        data = frame[frame.tick == tick][["steamid", *columns]].copy()
        data["steamid"] = data["steamid"].astype(str)
        # Preserve the original binary values through Python's round-trip JSON encoder.
        return data.astype(object).where(data.notna(), None).to_dict(orient="records")

    for row, timing in zip(windows, clock["rounds"], strict=True):
        row["clock"] = timing
        if row["status"] == "ok":
            freeze = row["freeze_end_tick"]
            row["start_players"] = snapshot(freeze)
            row["players"] = snapshot(freeze + 15 * 64)
            early = deaths[deaths.tick.between(freeze, freeze + 15 * 64)]
            row["deaths"] = sorted((int(tick) - freeze, str(sid))
                                   for tick, sid in zip(early.tick, early.user_steamid))
    return dict(version="opening-capture-v2", parser_version=PARSER_VERSION, demo_sha256=digest,
                map_name=header["map_name"], match_id=series_id(path.name), patch=header.get("patch_version"),
                rounds=windows)


def series_id(filename):
    series = re.findall(r"(?<!\d)\d{7}(?!\d)", filename)
    if len(series) != 1:
        raise ValueError(f"Ambiguous series: {filename}")
    return series[0]


def baseline():
    with BASELINE.open(encoding="utf-8-sig", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["map"] in MAPS]


def main(demos, output):
    output.mkdir(parents=True, exist_ok=False)
    for row in baseline():
        path, = demos.rglob(row["file"])
        data = capture(path, row)
        name = data["match_id"] + "_" + data["map_name"]
        with (output / (name + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False)
        print(name, len(data["rounds"]), sum(r["clock"]["passed"] for r in data["rounds"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(**vars(parser.parse_args()))
