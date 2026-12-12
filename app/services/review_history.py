"""Read every eligible opening from the local graph, independent of retrieval rank."""
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from app.core.config import settings
from app.services.history_identity import current_identity, independent
from app.services.metrics_service import (_first_kill_index, _roster_teams_by_side, _round_kills,
                                          _side, _text, _valid_combat_kill)
from app.services.round_windows import PARSER_VERSION


def opening(row):
    """Use the same first-combat-kill convention on both sides of the comparison."""
    if row.get("window_status") in ("missing_freeze", "ambiguous_freeze"):
        return None
    kills = [kill for kill in _round_kills(row) if _valid_combat_kill(kill)]
    if not kills:
        return None
    kill = kills[_first_kill_index(kills)]
    team = _text(kill.get("killer_team") or kill.get("attacker_team"))
    side = _side(kill.get("killer_side") or kill.get("attacker_side"))
    roster = _roster_teams_by_side(row)
    if not team or roster.get(side) != team:
        return None
    winner = _side(row.get("winner"))
    return dict(team=team, side=side, tick=kill.get("tick"),
                won=winner == side if winner in roster else None)


def _rounds(db, map_name):
    # Event IDs end with their numeric parser order. Do not sort ties lexically.
    rows = db.execute("""
        SELECT r.node_id, r.match_id, r.round_number, r.properties, k.node_id, k.properties
        FROM nodes r LEFT JOIN edges e ON e.source_id=r.node_id AND e.relation='KILL'
        LEFT JOIN nodes k ON k.node_id=e.target_id AND k.node_type='event' AND k.label='kill'
        WHERE r.node_type='round' AND r.map_name=? COLLATE NOCASE
        ORDER BY r.match_id, CAST(r.round_number AS INTEGER), r.node_id
    """, (map_name,))
    grouped = {}
    for rid, mid, number, props, event_id, event in rows:
        if rid not in grouped:
            grouped[rid] = (mid, int(number), json.loads(props), [])
        if event_id:
            grouped[rid][3].append((int(event_id.rsplit(":", 1)[1]), json.loads(event)))
    for rid, (mid, number, props, events) in grouped.items():
        props["kills"] = [event for _, event in sorted(events, key=lambda x: x[0])]
        yield rid, mid, number, props


def read_openings(graph, match, map_name, dataset_version=None):
    path = getattr(graph, "db_path", None)
    if not path or not Path(path).is_file():
        return "unavailable", []
    identity = current_identity(match)
    version = (match.get("extra_data") or {}).get("parser_version") or match.get("parser_version")
    if not re.fullmatch("[a-f0-9]{64}", identity[1]):
        return "identity_missing", []
    if version != PARSER_VERSION:
        return "version_mismatch", []
    pinned = settings.HISTORY_DATASET_VERSION or dataset_version
    batches = set()
    results = []
    seen = set()
    try:
        with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
            for rid, mid, number, row in _rounds(db, map_name):
                digest, batch = row.get("demo_sha256"), row.get("dataset_version")
                if (not mid or not batch or not digest or row.get("parser_version") != PARSER_VERSION
                        or row.get("window_status") not in ("complete", "freeze_only")
                        or not independent(dict(match_id=mid, demo_sha256=digest), identity)):
                    continue
                batches.add(batch)
                digest = digest.lower()
                key = (digest, number)
                if key in seen:
                    return "duplicate_round", []
                seen.add(key)
                sample = opening(row)
                if sample:
                    results.append(dict(sample, round_number=number, match_id=mid, graph_id=rid,
                                        demo_sha256=digest, dataset_version=batch, parser_version=PARSER_VERSION,
                                        source_id=f"opening:{digest}:{number}"))
    except (sqlite3.Error, OSError, ValueError, TypeError, AttributeError, KeyError, IndexError):
        return "unreadable", []
    if len(batches) > 1 or (pinned and batches and batches != {pinned}):
        return "version_mismatch", []
    return ("available" if results else "no_sample"), results
