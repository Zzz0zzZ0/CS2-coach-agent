"""Clock-checked current observations, independent of availability of any history."""
import math

from app.services.history_identity import series_key
from app.services.metrics_service import _side
from app.services.opening_comparison import VERSION
from app.services.opening_timing_service import CLOCK_PROPERTIES, audit_opening_timing

ALIASES = {"team falcons": "falcons", "pvision": "parivision", "navi": "natus-vincere"}


def team_slug(name):
    key = (name or "").strip().casefold()
    if key in ("unknown", "none", "nan", "ct", "t", "terrorist", "counterterrorist"):
        return ""
    return ALIASES.get(key, key)


def observe_windows(loaded, ends, roster):
    windows, ticks = [], set()
    for number, end in enumerate(ends, 1):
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
        for row in windows:
            row["clock"] = {"passed": False, "reasons": [row["reason"]]}
        return windows
    columns = ["team_name", "team_clan_name", "health", "current_equip_value", "last_place_name", "X", "Y", "Z"]
    frame = loaded.parser.parse_ticks(columns + CLOCK_PROPERTIES, ticks=sorted(ticks))
    clock = audit_opening_timing(windows, frame, through_second=15)
    deaths = loaded._parse_event("player_death")
    if not {"tick", "user_steamid"}.issubset(deaths):
        raise ValueError("No death evidence")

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
    return windows


def local_round(row, name, match, digest, patch):
    number = row["round_number"]
    reasons = list(row["clock"]["reasons"])
    freeze = row["freeze_end_tick"]
    item = dict(match_id=match, map_name=name, map_uid=f"{match}_{name}", demo_sha256=digest, patch=patch,
                real_round=number, second=15, freeze_end=freeze, tick=freeze+960 if freeze is not None else None,
                live_places=[], ct_eq=None, team=None, team_raw=None, reasons=reasons, aligned=False, eligible=False)
    if row["status"] != "ok" or not row["clock"]["passed"]:
        if not reasons:
            reasons.append(row["reason"] or "unverified_clock")
        return item
    start, sample = row["start_players"], row["players"]
    players = {p["steamid"]: p for p in sample}
    ids = {p["steamid"] for p in start}
    ct = [p for p in start if _side(p["team_name"]) == "CT"]
    if (len(start) != 10 or len(sample) != 10 or len(ids) != 10 or ids != set(players)
            or len(ct) != 5 or sum(_side(p["team_name"]) == "T" for p in start) != 5
            or any(not sid.isdigit() or int(sid) == 0 for sid in ids)):
        reasons.append("roster_identity")
        return item
    for p in start:
        later = players[p["steamid"]]
        if ((p["health"] or 0) <= 0 or _side(p["team_name"]) != _side(later["team_name"])
                or not team_slug(p["team_clan_name"]) or p["team_clan_name"] != later["team_clan_name"]):
            reasons.append("team_or_side")
            return item
    pairs = {(_side(p["team_name"]), team_slug(p["team_clan_name"])) for p in start}
    if len(pairs) != 2 or len({team for _, team in pairs}) != 2:
        reasons.append("ambiguous_team")
        return item
    item.update(team=team_slug(ct[0]["team_clan_name"]), team_raw=ct[0]["team_clan_name"])
    equipment = [p["current_equip_value"] for p in ct]
    if any(v is None or not math.isfinite(v) or v < 0 for v in equipment):
        reasons.append("unknown_equip")
        return item
    item["ct_eq"] = sum(equipment) / 5
    dead = {sid for _, sid in row["deaths"]}
    if not dead.issubset(ids):
        reasons.append("unknown_death_identity")
        return item
    for p in ct:
        sid = p["steamid"]
        later = players[sid]
        if later["health"] is None or (later["health"] > 0) != (sid not in dead):
            reasons.append("alive_mismatch")
            return item
        if sid not in dead:
            place = later["last_place_name"]
            if ((place or "").strip().casefold() in ("", "unknown", "none", "nan")
                    or any(later[k] is None or not math.isfinite(later[k]) for k in "XYZ")):
                reasons.append("unknown_position")
                return item
            item["live_places"].append(place)
    item["live_places"].sort()
    item["aligned"] = True
    if item["ct_eq"] < 4000:
        reasons.append("low_equip")
    item["eligible"] = not reasons
    return item


def current_snapshot(parser, parsed, filename):
    rounds = parsed["rounds"]
    roster = {r["round_number"]: r for r in rounds}
    observed = observe_windows(parser, [r["end_tick"] for r in rounds], roster)
    patch = parser.parser.parse_header().get("patch_version")
    digest = parsed["demo_sha256"]
    match = series_key(filename or parsed["match_id"])
    if not match.isdigit() or len(match) != 7:
        match = digest
    return dict(version=VERSION, rows=[local_round(r, parsed["map_name"], match, digest, patch) for r in observed])
