"""Shared, fail-closed D0 contract. No confirmation data path."""
from pathlib import Path
import hashlib
import json

DEV = Path("output/tagnet/topo_utility/dev")
MAPS = ("de_ancient", "de_anubis", "de_dust2", "de_inferno", "de_mirage", "de_nuke")
YEARS = (2023, 2024, 2025)
KEY = ["map_uid", "real_round"]
COLUMNS = {
    "maps": "map_uid match_id map_name event_id year legal ambiguous team1_slug team2_slug",
    "rounds": "map_uid real_round freeze_end end ct_n t_n ct_eq",
    "round_slots": "map_uid real_round slot steamid side",
    "positions": "map_uid real_round steamid side X Y Z t alive year",
    "events": "map_uid real_round type seq time post_end a_slot v_slot ax ay vx vy",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load(path):
    return json.loads(path.read_bytes())
