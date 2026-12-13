"""Read only the matching V8 static assets, never the pilot anchors."""
from pathlib import Path
import json
import re

from .common import DEV, MAPS, load, require, save, sha


def landmarks(text):
    points = {k: [] for k in ("ct", "t", "A", "B")}
    for block in re.split(r"^====\d+====\s*$", text, flags=re.M):
        b = dict(re.findall(r"^(\w+) +(.+)$", block, re.M))
        cls = b.get("classname", "").strip('"')
        if cls == "env_cs_place":
            key = {'"BombsiteA"': "A", '"BombsiteB"': "B"}.get(b.get("place_name"))
        elif b.get("enabled") == "true" and b.get("priority") == "0":
            key = {"info_player_counterterrorist": "ct", "info_player_terrorist": "t"}.get(cls)
        else:
            continue
        if key:
            xyz = json.loads(b["origin"])
            require(len(xyz) == 3 and any(xyz), "invalid anchor")
            points[key].append(xyz)
    require(all(points.values()), "missing landmark")
    return points


def main():
    from awpy import NavMesh
    base = Path("output/tagnet/map_semantics_v8/assets")
    ref = load(Path("datasets/evaluation/ct_map_semantics_v8_report.json"))
    out = DEV / "static"
    out.mkdir(parents=True, exist_ok=False)
    for name in MAPS:
        nav = base / "maps" / (name + ".nav")
        entities = base / (name + ".entities.txt")
        hashes = ref["asset_sha256"][name]
        require(sha(nav) == hashes["nav_sha256"] and sha(entities) == hashes["entity_dump_sha256"],
                "static source mismatch")
        mesh = NavMesh(nav)
        pts = landmarks(entities.read_text(encoding="utf8"))
        areas, surfaces = [], []
        for uid in mesh.areas["area_id"].to_list():
            a = mesh.area(uid)
            require(a["hull_index"] == 0, "unexpected hull")
            surfaces.append(a["corners"])
            areas.append([uid, a["centroid"], a["connections"], a["ladders_above"], a["ladders_below"]])
        print(name, len(areas), {k: len(v) for k, v in pts.items()})
        save(out / (name + ".json"), dict(version=ref["steam_info"]["ClientVersion"],
                                         sources=hashes, anchors=pts, areas=areas, surfaces=surfaces))


if __name__ == "__main__":
    main()
