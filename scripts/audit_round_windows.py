"""Compare real Demo parses against a content-addressed pre-fix capture.

Run as python -m scripts.audit_round_windows. Capture once on the baseline
revision, then use --before on the candidate. Outputs contain local match data.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from app.services.metrics_service import calculate_metrics
from app.services.parser_service import TacticalDemoParser

FIELDS = ("kills", "grenades", "flash_blinds", "plants")
COUNTS = ("rounds", "affected_rounds", "early_kills", "early_grenades",
          "early_flash_blinds", "early_plants", "before_round_start", "opening_team_changed")


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit(raw, starts, candidate=None):
    counts = Counter(rounds=len(raw))
    expected, details, issues = [], [], []
    normalized_blinds = 0
    if candidate is not None and len(raw) != len(candidate):
        raise ValueError("Round count changed")
    for row in raw:
        number, freeze, end = row["round_number"], row["freeze_end_tick"], row["end_tick"]
        if freeze is None:
            raise ValueError(f"Unresolved baseline freeze in R{number}")
        start = max((x for x in starts if row["start_tick"] <= x <= freeze), default=None)
        if start is None:
            raise ValueError(f"Missing start in R{number}")
        live = dict(row)
        events = []
        for kind in FIELDS:
            live[kind] = []
            for event in row[kind]:
                # Old pandas output filled absent optional attribution fields
                # with NaN when another flash had multiple candidates.
                candidates = event.get("attacker_candidates")
                if (kind == "flash_blinds" and event.get("attribution") == "nan"
                        and isinstance(candidates, float) and math.isnan(candidates)):
                    event = {k: v for k, v in event.items() if k not in ("attribution", "attacker_candidates")}
                    normalized_blinds += 1
                tick = event["tick"]
                if tick < freeze:
                    counts["early_" + kind] += 1
                    before_start = start is not None and tick < start
                    counts["before_round_start"] += int(before_start)
                    reason = "before_start" if before_start else "before_freeze_end"
                elif tick <= end:
                    live[kind].append(event)
                    reason = "live"
                else:
                    raise ValueError(f"Event after end in R{number}")
                events.append(dict(kind=kind, tick=tick, expected=reason))
        counts["affected_rounds"] += int(any(e["expected"] != "live" for e in events))
        # First-kill flags can legitimately change when the previous opener is excluded.
        first = min((kill["tick"] for kill in live["kills"]), default=None)
        live["kills"] = [dict(kill, is_first_kill=kill["tick"] == first) for kill in live["kills"]]
        if candidate is not None:
            actual = candidate[len(expected)]
            for field in (*FIELDS, "end_tick", "freeze_end_tick", "round_number", "winner", "reason",
                          "participants", "participants_complete", "roster_tick"):
                if live.get(field) != actual.get(field):
                    issues.append(f"R{number}: unexpected {field} change")
            if actual.get("start_tick") != start:
                issues.append(f"R{number}: start mismatch")
            removed = Counter((e["kind"], e["tick"]) for e in events if e["expected"] != "live")
            excluded = Counter((e["kind"], e["event"]["tick"]) for e in actual.get("excluded_events", []))
            if removed != excluded:
                issues.append(f"R{number}: excluded events mismatch")
        expected.append(live)
        details.append(dict(number=number, previous_end=row["start_tick"], start=start,
                            freeze=freeze, end=end, events=events))
    old = calculate_metrics(raw)
    new = calculate_metrics(expected if candidate is None else candidate)
    for row, a, b in zip(details, old["round_summaries"], new["round_summaries"], strict=True):
        keys = ("winner_team", "opening_team", "opening_killer", "kills", "grenades", "flash_blinds", "plants")
        row["before"] = {k: a[k] for k in keys}
        row["after"] = {k: b[k] for k in keys}
        counts["opening_team_changed"] += int(a["opening_team"] != b["opening_team"])
    return dict(counts={k: counts[k] for k in COUNTS}, rounds=details, issues=issues,
                legacy_missing_attributions=normalized_blinds,
                score_before=old["rounds_won_by_team"], score_after=new["rounds_won_by_team"],
                conversions=new["opening_duels_by_team"], plants=new["plants_total"])


def run(demos, baseline, output, before=None):
    output.mkdir(parents=True, exist_ok=False)
    with baseline.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    wanted = {r["sha256"]: r for r in records}
    if not wanted or len(wanted) != len(records):
        raise ValueError("Empty or duplicate baseline")
    paths = defaultdict(list)
    for path in sorted(demos.rglob("*.dem")):
        paths[digest(path)].append(path)
    result = dict(mode="verify" if before else "capture", baseline_sha256=digest(baseline),
                  missing=sorted(wanted.keys() - paths.keys()),
                  extra=[str(p) for sha in paths.keys() - wanted.keys() for p in paths[sha]],
                  duplicates={s: list(map(str, ps)) for s, ps in paths.items() if len(ps) > 1},
                  failures={}, verified=0)
    total = Counter()
    for sha, record in wanted.items():
        if sha not in paths:
            continue
        try:
            parser = TacticalDemoParser(str(paths[sha][0]))
            parsed = parser.parse_to_dict()
            if not parsed.get("rounds") or parsed["map_name"] != record["map"]:
                raise ValueError("Empty parse or unexpected map")
            if before:
                json.dumps(parsed, allow_nan=False)
                source = json.loads((before / f"{sha}.json").read_text(encoding="utf-8"))
                if source["sha256"] != sha:
                    raise ValueError("Wrong source hash")
                report = audit(source["original"], source["starts"], parsed["rounds"])
            else:
                starts = parser._parse_event("round_start")["tick"].astype(int).tolist()
                report = audit(parsed["rounds"], starts)
                report.update(original=parsed["rounds"], starts=starts)
            write(output / f"{sha}.json", dict(sha256=sha, **report))
            if report["issues"]:
                raise ValueError(report["issues"])
            if "2396595_map1" in record["file"]:
                ratios = {team: (v["round_wins"], v["known_outcomes"])
                          for team, v in report["conversions"].items()}
                if ratios != {"MOUZ": (10, 12), "PVISION": (2, 5)} or report["rounds"][11]["after"]["opening_team"] != "MOUZ":
                    raise ValueError("Dust2 opening mismatch")
            if "2398722__" in record["file"]:
                ticks = [e["tick"] for e in report["rounds"][5]["events"]
                         if e["kind"] == "plants" and e["expected"] == "live"]
                if ticks != [37797] or report["plants"] != 6:
                    raise ValueError("Mirage plant mismatch")
            if report["counts"] != {k: int(record[k]) for k in COUNTS}:
                raise ValueError(f"Counts differ: {report['counts']}")
            if report["score_before"] != report["score_after"]:
                raise ValueError("Score changed")
            total.update(report["counts"])
            total["legacy_missing_attributions"] += report["legacy_missing_attributions"]
            total["affected_demos"] += int(report["counts"]["affected_rounds"] > 0)
            result["verified"] += 1
            print(result["verified"], record["file"], flush=True)
        except Exception as exc:
            result["failures"][sha] = repr(exc)
            print(record["file"], repr(exc), flush=True)
    result["totals"] = dict(total)
    result["passed"] = not any(result[k] for k in ("missing", "extra", "duplicates", "failures"))
    write(output / "summary.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--demos", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, default=Path("docs/product_v2/baseline_20261212.csv"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--before", type=Path)
    args = cli.parse_args()
    raise SystemExit(0 if run(**vars(args))["passed"] else 1)
