"""Single raw development map only. No archive extraction or downloads."""
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DEV, KEY, require, sha, load


def main():
    ref = load(Path("datasets/evaluation/ct_v2_stier_pilot.json"))
    path = Path("output/tagnet/ct_v2/stier_01/prefix.tar")
    require(sha(path) == ref["archive_prefix_sha256"], "archive mismatch")
    with tarfile.open(path) as src:
        for item in src:
            if item.name.endswith("shots.parquet"):
                shots = pd.read_parquet(io.BytesIO(src.extractfile(item).read()),
                                        columns=["player_steamid","weapon","tick"])
            if item.name.endswith("ticks.parquet"):
                ticks = pd.read_parquet(io.BytesIO(src.extractfile(item).read()),
                                        columns=["tick","steamid","side","health","X","Y"])
                break
    r = pd.read_parquet(DEV/"snapshot/rounds.parquet")
    u = pd.read_parquet(DEV/"utility_snapshot/events.parquet")
    r = r[r.map_uid == ref["map_uid"]]
    u = u.merge(r,on=KEY).reset_index()
    shots["type"] = shots.weapon.map(dict(weapon_flashbang="flash",weapon_smokegrenade="smoke",
                                          weapon_incgrenade="molotov",weapon_molotov="molotov",
                                          weapon_hegrenade="he"))
    shots["steamid"] = shots.player_steamid.astype(str)
    pairs = u.merge(shots,on=["steamid","type"])
    pairs["offset"] = pairs.freeze_end+pairs.t_throw*64-pairs.tick
    near = pairs[pairs.offset.between(0,16)]
    require(not near.duplicated("index").any() and not near.duplicated(["steamid","tick"]).any(),
            "ambiguous action")
    print("events",len(u),"matches",near.offset.value_counts().to_dict())
    live = ticks[ticks.side.eq("ct") & ticks.health.gt(0)].set_index("tick")
    distances = []
    for row in r.itertuples():
        for second in (40,55,70):
            stop = row.freeze_end+second*64
            if stop >= row.end:
                continue
            frames = live.loc[live.index.isin(np.arange(stop-15*64,stop+1,32))]
            for _, part in frames.groupby("steamid"):
                if len(part) != 31 or not part.index.is_unique:
                    continue
                xy = part.sort_index()[["X","Y"]].to_numpy()
                distances.append([np.linalg.norm(np.diff(xy[::step],axis=0),axis=1).sum()
                                  for step in (1,2,10,30)])
    d = np.asarray(distances)
    require(np.isfinite(d).all(), "positions")
    print("intervals",len(d),"retained path",d.sum(0)/d.sum(0)[0])


if __name__ == "__main__":
    main()
