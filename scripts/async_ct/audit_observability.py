"""Read-only development audit. No extraction, mixed-year records or model imports."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.topo_utility.common import DEV, KEY, YEARS, load, require, sha

PREFIX = Path("output/tagnet/ct_v2/stier_01/prefix.tar")


def inventory():
    ref = load(Path("datasets/evaluation/ct_v2_stier_pilot.json"))
    require(sha(PREFIX) == ref["archive_prefix_sha256"], "unexpected archive")
    tables, schemas, lines = {}, {}, []
    with tarfile.open(PREFIX) as src:
        try:
            for m in src:
                path = Path(m.name)
                game = path.parent.name
                key = path.stem
                uid = path.parts[-3] + game[2:]
                row = [game, path.name, m.size, "-", "-", "-"]
                lines.append(row)
                if not m.isfile():
                    continue
                payload = src.extractfile(m).read()
                if path.suffix == ".json":
                    header = json.loads(payload)
                    row[3] = 1
                    fields = {k: (type(v).__name__, int(v is not None), 1) for k, v in header.items()}
                else:
                    if key == "ticks":
                        require(hashlib.sha256(payload).hexdigest() == ref["tick_sha256"], "ticks")
                    table = pq.read_table(io.BytesIO(payload))
                    fields = {f.name: (str(f.type), len(table)-table[f.name].null_count, len(table))
                              for f in table.schema}
                    df = table.to_pandas()
                    tables.setdefault(uid, {})[key] = df
                    time = next(c for c in ("tick", "start_tick", "start") if c in df)
                    t = np.sort(df[time].dropna().unique())
                    row[3:] = [len(df), len(t), float(np.median(np.diff(t)))]
                schemas.setdefault(key, []).append(fields)
        except tarfile.ReadError:
            require(m.name.endswith("/2367123/m1_de_inferno/ticks.parquet") and
                    m.offset_data < PREFIX.stat().st_size < m.offset_data+m.size, "unexpected EOF")
            row[3] = "截断 " + str(PREFIX.stat().st_size-m.offset_data)
    print("|目录|文件|声明字节|行或已存字节|独立时刻|中位间隔 tick|")
    print("|---|---|---:|---:|---:|---:|")
    for row in lines:
        print("|" + "|".join(map(str, row)) + "|")
    for name, pair in schemas.items():
        print("\n**" + name + "**\n")
        groups = {}
        for col in dict.fromkeys(c for fields in pair for c in fields):
            fmt = []
            for fields in pair:
                if col not in fields:
                    fmt.append("缺列")
                    continue
                kind, n, total = fields[col]
                fmt.append(kind + " " + ("100%" if n == total else f"{n}/{total}"))
            tag = fmt[0] if len(set(fmt)) == 1 else " / ".join(fmt)
            groups.setdefault(tag, []).append(col)
        for tag, cols in groups.items():
            print("- `" + tag + "`　" + "、".join("`"+c+"`" for c in cols))
    return tables


def read(folder, name):
    root = DEV/folder
    path = root/(name+".parquet")
    require(sha(path) == load(root/"manifest.json")[name], name)
    return pd.read_parquet(path)


def raw_checks(tables, rows):
    u = read("utility_snapshot", "events").query("type == 'he'").merge(rows, on=KEY, validate="m:1")
    u["dt"] = (u.t_start-u.t_throw)*64
    print("HE", len(u), u.dt.value_counts().head(4).to_dict(),
          u.groupby("event_id").dt.median().value_counts().to_dict(),
          "start=end", (u.t_start == u.t_end).sum())
    print("HE modes by event", u.groupby("event_id").dt.median().head(5).to_dict())
    print("HE past round", ((u.freeze_end+64*u.t_start > u.end) & u.dt.isin([423,424])).sum())
    for uid, raw in tables.items():
        h = u[u.map_uid == uid].copy()
        h["tick"] = h.freeze_end + h.t_throw*64
        h["last"] = h.freeze_end + h.t_start*64
        g = raw["grenades"].query("grenade_type == 'CBaseCSGrenadeProjectile'").copy()
        g["steamid"] = g.thrower_steamid.astype(str)
        track = g.sort_values("tick").groupby(["round_num", "entity_id", "steamid"]).agg(
            attacker_name=("thrower", "first"), tick=("tick", "min"), last=("tick", "max"),
            x0=("X", "first"), y0=("Y", "first"),
            x=("X", "last"), y=("Y", "last"), n=("tick", "nunique")).reset_index()
        j = h.merge(track, on=["steamid", "tick", "last", "x0", "y0", "x", "y"], validate="1:1")
        shots = raw["shots"].query("weapon == 'weapon_hegrenade'").copy()
        shots["steamid"] = shots.player_steamid.astype(str)
        s = j.merge(shots[["steamid", "tick"]], on="steamid", suffixes=("", "_shot"))
        d = raw["damages"].query("weapon == 'hegrenade'").copy()
        # Nullable attacker_steamid is stored as double and loses low bits.
        require(g.groupby("thrower").steamid.nunique().max() == 1, "ambiguous thrower")
        by = ["attacker_name", "round_num"]
        damage = j.merge(d[by+["tick"]].drop_duplicates(), on=by, suffixes=("", "_hurt"))
        damage = damage[damage.tick_hurt.between(damage.tick, damage["last"])]
        print(uid, len(h), len(j), j.dt.value_counts().to_dict(), "continuous", (j.n == j.dt+1).sum(),
              "shots", (s.tick-s.tick_shot).loc[lambda x: x.between(0, 16)].value_counts().to_dict(),
              "last-hurt", (damage["last"]-damage.tick_hurt).value_counts().to_dict())
        b = raw["bomb"].query("event == 'plant'").merge(raw["rounds"], left_on=["round_num","tick"],
                                                        right_on=["round_num","bomb_plant"])
        print(pd.crosstab(b.bombsite, b.bomb_site))
        if "ticks" in raw:
            x = raw["ticks"]
            print("tick gaps", np.unique(np.diff(np.sort(x.tick.unique())), return_counts=True))
            t = x[x.side == "t"]
            print(pd.crosstab(t.spotted, t.health > 0))
            ct = x[x.side == "ct"].sort_values(["steamid", "tick"])
            loss = ct.groupby(["steamid", "round_num"]).health.diff().lt(0)
            print("CT hp drops", loss.sum(), "enemy hurt", len(raw["damages"].query(
                "attacker_side == 't' and victim_side == 'ct'")))
            print("steps", raw["footsteps"].groupby(["player_side", "step"]).size())
            for label, part in [("loss", ct[loss]), ("spot", t[t.spotted & t.health.gt(0)])]:
                obs = part.merge(raw["rounds"][["round_num","freeze_end","end"]], on="round_num")
                obs = obs[obs.tick.between(obs.freeze_end, obs.end)]
                print(label, [(s, obs.round_num[obs.tick <= obs.freeze_end+64*s].nunique())
                              for s in (20,40,55)])


def targets(rows, visitor=None):
    slots = read("snapshot", "round_slots").merge(rows[KEY+["rid"]], on=KEY)
    kills = read("snapshot", "events").query("type == 'kill' and time >= 0 and not post_end")
    kills = kills.merge(rows[KEY+["rid", "freeze_end", "end"]], on=KEY)
    require(((kills.time*64 % 1 == 0) & (kills.freeze_end+kills.time*64 <= kills.end)).all(), "kills")
    for role in ("a", "v"):
        cols = slots[["rid", "slot", "side"]].rename(columns={"slot": role+"_slot", "side": role})
        kills = kills.merge(cols, on=["rid", role+"_slot"], how="left", validate="m:1")
    r = rows.merge(read("dynamic_snapshot", "rounds"), on=KEY).merge(
        read("dynamic_snapshot", "round_bomb"), on=KEY, how="left")
    e = read("dynamic_snapshot", "events").query("time >= 0 and not post_end")
    r = r.merge(e[KEY+["time", "site"]].rename(columns={"site": "es"}), on=KEY, how="left", validate="1:1")
    r["event"] = r.freeze_end + r.time*64
    clocks = r[["event", "plant_tick", "bomb_plant"]].apply(lambda c: c.where(c.between(r.freeze_end, r.end)))
    valid = clocks.notna().all(axis=1) & clocks.nunique(axis=1).eq(1) & r.site.eq(r.es) & r.site.isin(["A","B"])
    print(pd.crosstab(r.bomb_site[valid], r.site[valid]))
    r["plant"] = (clocks.min(axis=1)-r.freeze_end)/64
    r = r.set_index("rid")
    p = read("dynamic_snapshot", "positions")
    require(p.year.isin(YEARS).all(), "year")
    require(not p.duplicated(KEY+["steamid","t"]).any(), "duplicate snapshot")
    p = p.merge(slots, on=KEY+["steamid","side"], validate="m:1")
    p["bad"] = p.alive & ~np.isfinite(p[["X","Y","Z"]]).all(axis=1)
    deaths = kills[kills.v.notna()].set_index(["rid", "v_slot"]).time
    require(deaths.index.is_unique, "duplicate deaths")
    p["mismatch"] = p.alive.eq(deaths.reindex(pd.MultiIndex.from_frame(
        p[["rid","slot"]])).to_numpy() <= p.t.to_numpy())
    for t in (40, 55):
        current = p[p.t == t]
        group = current.groupby(["rid","side"]).alive.agg(["sum","size"])
        complete = (group["size"].eq(5) & group["sum"].gt(0)).groupby(level=0).sum().eq(2)
        risk = r[(r.end > r.freeze_end+64*t) & ~r.plant.le(t) &
                 r.index.isin(complete[complete].index) & ~r.index.isin(current.rid[current.bad])]
        q = current[current.rid.isin(risk.index)]
        f = kills[kills.rid.isin(risk.index) & kills.time.gt(t) & kills.time.le(t+15)]
        unknown = set(f.rid[f.v.isna() | (f.v.eq("ct") & f.a.isna())])
        loss = f[f.v.eq("ct") & f.a.eq("t")]
        yes = set(loss.rid)
        bad = set(q.rid[q.mismatch])
        prior = kills[kills.time.le(t) & kills.rid.isin(risk.index)]
        bad.update(prior.rid[prior.v.isna()])
        unknown.update(bad)
        good = set(risk.index) - unknown
        first = loss[loss.time == loss.groupby("rid").time.transform("min")].copy()
        first = first.join(r.map_name, on="rid")
        first["region"] = "other"
        enemies = q[q.side == "t"].copy().join(r.map_name, on="rid")
        enemies["region"] = np.where(enemies.alive, "other", "dead")
        for frame, xyz in [(first, ["vx","vy"]), (enemies, ["X","Y","Z"])]:
            for name, g in frame.groupby("map_name"):
                anchors = load(DEV/"static"/(name+".json"))["anchors"]
                d = np.stack([np.linalg.norm(g[xyz].to_numpy()[:,None] -
                              np.asarray(anchors[s])[:, :len(xyz)], axis=-1).min(1) for s in ("A","B")], 1)
                near = (d.min(1) <= 1000) & g.region.eq("other").to_numpy()
                frame.loc[g.index[near], "region"] = np.where(d[near,0] <= d[near,1], "A","B")
        ambiguous = set(first.rid[first.rid.duplicated(False) | ~np.isfinite(first[["vx","vy"]]).all(axis=1)])
        belief = enemies[~enemies.rid.isin(bad)]
        future = p[(p.t == t+15) & p.rid.isin(good) & (p.side == "ct")]
        verify = future.groupby("rid").size().eq(5)
        checked = set(verify[verify].index) & set(r.index[r.end >= r.freeze_end+64*(t+15)])
        conflicts = set(future.rid[future.mismatch]) & checked
        print("fully paired", len(checked-conflicts), len((checked-conflicts) & yes))
        print("conflicts", len(conflicts), len(conflicts & yes), len(conflicts & ambiguous))
        good -= conflicts
        if visitor is not None:
            visitor(t, good, yes, prior, p)
            continue
        regions = first[first.rid.isin(good-ambiguous)].region.value_counts()
        print("t", t, "risk", len(risk), "bad current", len(bad), "good", len(good),
              "yes", len(yes & good), "negative", len(good-yes), "zone", regions.to_dict(),
              "excluded zone", len(ambiguous & good), "T", belief.region.value_counts().to_dict(),
              "checked", len(checked), "disagree", len(set(future.rid[future.mismatch]) & checked),
              "prior CT death", prior.loc[prior.v.eq("ct"),"rid"].nunique(),
              "prior T death", prior.loc[prior.v.eq("t"),"rid"].nunique(),
              "early end", (risk.end < risk.freeze_end+64*(t+15)).sum())
        print("2025", len(good & set(r.index[r.year.eq(2025)])),
              len(yes & good & set(r.index[r.year.eq(2025)])))


if __name__ == "__main__":
    tables = inventory()
    print("\n<!-- end inventory -->")
    # Schema only. Never scan a mixed-year row group, dictionary or data page.
    for name in ("events", "positions", "round_bomb", "round_slots", "utility", "rounds"):
        print(name, pq.read_schema(Path("output/stier_v1")/(name+".parquet")).names)
    root = DEV/"ready"
    require(sha(root/"index.csv") == load(root/"manifest.json")["files"]["index.csv"], "index")
    idx = pd.read_csv(root/"index.csv").rename(columns={"index":"rid"})
    require(idx.year.isin(YEARS).all() and len(idx) == 64362, "dev only")
    rows = idx.merge(read("snapshot","rounds"), on=KEY, validate="1:1")
    raw_checks(tables, rows)
    targets(rows)
