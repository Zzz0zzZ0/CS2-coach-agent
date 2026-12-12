"""Descriptive frequencies on verified 15-second CT records, independent of retrieval rank."""
from collections import Counter
import math
import re

RULES = {
    "de_mirage": {"SnipersNest": 1, "Catwalk": 1, "Connector": 1},
    "de_inferno": {"Banana": 2, "Apartments": 1, "Arch": 1},
}
VERSION = "ct-openings-15s-v1"


def unique_rounds(rows):
    by_round, identities, hashes = {}, {}, {}
    for row in rows:
        name, uid = row["map_name"], row["map_uid"]
        match, digest = row["match_id"], row["demo_sha256"]
        number = row["real_round"]
        if (name not in RULES or not match or not uid or not re.fullmatch("[0-9a-f]{64}", digest)
                or type(number) is not int or number <= 0 or row["second"] != 15):
            raise ValueError("Invalid round identity or sampling point")
        timestamp = row.get("started_at")
        if timestamp is not None and (type(timestamp) is not int or timestamp <= 0):
            raise ValueError("Expected verified start time in Unix seconds")
        identity = match, name, digest, timestamp
        if (identities.setdefault(uid, identity) != identity or hashes.setdefault(digest, uid) != uid):
            raise ValueError("Conflicting map identity")
        key = uid, number
        if by_round.setdefault(key, row) != row:
            raise ValueError("Conflicting copies of an opening")
        if row["eligible"]:
            places = row["live_places"]
            if (not row["aligned"] or row["reasons"] or not row["team"]
                    or not math.isfinite(row["ct_eq"]) or row["ct_eq"] < 4000
                    or not isinstance(places, list) or len(places) > 5
                    or any(not isinstance(place, str) or not place.strip() for place in places)):
                raise ValueError("Unverified eligible opening")
        elif not row["reasons"]:
            raise ValueError("Excluded opening has no reason")
    return [by_round[key] for key in sorted(by_round)]


def summarize(rows, name):
    available = [row for row in rows if row["eligible"]]
    samples = []
    totals = Counter()
    for row in available:
        counts = Counter(row["live_places"])
        hits = [place for place, minimum in RULES[name].items() if counts[place] >= minimum]
        totals.update(hits)
        samples.append(dict(row, alive=len(row["live_places"]), hits=hits))
    n = len(samples)
    conditions = {place: dict(threshold=minimum, hits=totals[place], pct=round(100 * totals[place] / n, 1) if n else None)
                  for place, minimum in RULES[name].items()}
    return dict(rounds=n, matches=len({r["match_id"] for r in samples}), conditions=conditions,
                excluded=len(rows) - n, reasons=dict(Counter(reason for r in rows for reason in r["reasons"])),
                samples=samples)


def compare_openings(current, history, team):
    current = unique_rounds(current)
    if len({r["map_uid"] for r in current}) != 1 or not team or not any(r["team"] == team for r in current):
        raise ValueError("Select one map instance and a confirmed CT team")
    ref = current[0]
    name, cutoff = ref["map_name"], ref.get("started_at")
    candidates = unique_rounds(r for r in history if r["map_name"] == name
                               and r["match_id"] != ref["match_id"] and r["demo_sha256"] != ref["demo_sha256"]
                               and r["map_uid"] != ref["map_uid"] and r["team"]
                               and not (cutoff and r.get("started_at") and r["started_at"] >= cutoff))
    same = [r for r in candidates if r["team"] == team]
    peers = [r for r in candidates if r["team"] != team]
    dated = bool(cutoff) and all(r.get("started_at") for r in candidates)
    if dated:
        times = {}
        for r in same:
            if r["eligible"]:
                if times.setdefault(r["match_id"], r["started_at"]) != r["started_at"]:
                    raise ValueError("Inconsistent match start time")
        recent = sorted(times, key=times.get, reverse=True)
        if len(recent) > 5 and times[recent[4]] == times[recent[5]]:
            dated = False  # no defensible tie break at the cutoff
        else:
            same = [r for r in same if r["match_id"] in recent[:5]]
    now = summarize([r for r in current if r["team"] == team], name)
    past = summarize(same, name)
    delta = {}
    for place in RULES[name]:
        delta[place] = None
        if dated and now["rounds"] and past["rounds"]:
            delta[place] = round(100 * (now["conditions"][place]["hits"] / now["rounds"]
                                       - past["conditions"][place]["hits"] / past["rounds"]), 1)
    return dict(version=VERSION, team=team, map_name=name, second=15, side="CT",
                scope="previous_matches" if dated else "undated_library",
                current=now, history=past, peers=summarize(peers, name), delta_pp=delta)
