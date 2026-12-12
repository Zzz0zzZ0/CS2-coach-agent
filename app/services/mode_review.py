"""Versioned review records shared by the report renderer, verifier and UI."""
from collections import Counter, defaultdict
import re

from app.services.metrics_service import _round_kills, _side, _text, _valid_combat_kill
from app.services.review_history import opening, read_openings

VERSION = "mode-review-v1"
MODES = ("demo_forensic", "tactical_comparison", "player_coaching")
REASONS = {
    "unavailable": "本地图谱不可用，仅列本场。",
    "unreadable": "无法完整读取图谱，仅列本场。",
    "identity_missing": "缺少录像内容哈希，无法排除改名副本，仅列本场。",
    "version_mismatch": "解析口径或数据批次不一致，仅列本场。",
    "duplicate_round": "历史回合重复，暂停对照。",
    "no_sample": "没有符合条件的独立历史回合。",
    "available": "同图、同队、同阵营独立统计。其他队只作参考，不计入差值。",
}


def _losses(metrics, refs, rounds):
    openings = {row['round_number']: opening(row) for row in rounds}
    for row in metrics["round_summaries"]:
        if not row["winner_team"] or row.get("window_status") in ("missing_freeze", "ambiguous_freeze"):
            continue
        goals = [("opening", row["opening_team"], "opening_duels_by_team", "核对首杀后下一次交火与队友支援。")]
        goals.extend(("post_plant", team, "post_plant_by_team", "从下包时刻回看队友能否互相支援。")
                     for team in row["plant_teams"])
        for metric, team, key, action in goals:
            if not team or team == row["winner_team"]:
                continue
            totals = metrics[key][team]
            event = openings[row["round_number"]] or {}
            side = event.get("side", "未知") if metric == "opening" else "T"
            yield dict(refs[row["round_number"]], metric=metric, team=team, side=side,
                       winner=row["winner_team"], action=action, wins=totals["round_wins"],
                       known=totals["known_outcomes"], unknown=totals["unknown_outcomes"])


def _steam(value):
    value = str(value)
    return value if re.fullmatch("[1-9][0-9]{0,19}", value) else None


def _players(rounds, refs):
    players = {}
    for row in rounds:
        roster = [p for p in row.get("participants") or [] if isinstance(p, dict)]
        counts = Counter(_steam(p.get("steamid")) for p in roster)
        ref = refs[row["round_number"]]
        uncertain = row.get("window_status") in ("missing_freeze", "ambiguous_freeze")
        kills = [] if uncertain else [k for k in _round_kills(row) if _valid_combat_kill(k)]
        for p in roster:
            sid, team, side = _steam(p.get("steamid")), _text(p.get("team")), _side(p.get("side"))
            if not sid or counts[sid] != 1 or not team or side not in ("T", "CT"):
                continue
            item = players.setdefault((team, sid), dict(team=team, steamid=sid, name=_text(p.get("name")) or sid,
                metric="combat_involvement", participation=[], involvement=[], unknown=0))
            item["participation"].append(dict(ref, side=side))
            roles = []
            incomplete = uncertain
            for kill in kills:
                for role in ("killer", "victim"):
                    actor = _steam(kill.get(role + "_steamid"))
                    actor_team = _text(kill.get(role + "_team"))
                    actor_side = _side(kill.get(role + "_side"))
                    if actor == sid:
                        if (actor_team and actor_team != team) or (actor_side and actor_side != side):
                            incomplete = True
                        else:
                            roles.append(dict(role=role, tick=kill.get("tick"), steamid=sid))
                    elif not actor and actor_team in ("", team):
                        incomplete = True
            if roles:
                item["involvement"].append(dict(ref, side=side, events=roles))
            elif incomplete:
                item["unknown"] += 1
    for item in sorted(players.values(), key=lambda p: (p["team"], p["name"], p["steamid"])):
        item["participated"] = len(item["participation"])
        item["known"] = item["participated"] - item["unknown"]
        item["count"] = len(item["involvement"])
        item["action"] = ("逐局记录首次交火时队友能否支援，标注可以、不能或看不清。"
                          if item["involvement"] else "本场没有可确认的击杀或死亡记录，先核对参赛回合与身份。")
        yield item


def _summary(samples):
    wins = sum(s["won"] is True for s in samples)
    known = sum(s["won"] is not None for s in samples)
    return dict(wins=wins, known=known, unknown=len(samples)-known, samples=samples,
                rate_pct=round(100*wins/known, 1) if known else None)


def _compare(review, match, refs, graph, offset, batch):
    current = defaultdict(list)
    for row in match["rounds"]:
        sample = opening(row)
        if sample:
            current[sample["team"], sample["side"]].append(dict(sample, **refs[row["round_number"]]))
    status, history = read_openings(graph, match, review["map"], batch)
    review.update(history_status=status, note=REASONS[status])
    sides = {side for _, side in current}
    history = [s for s in history if s["side"] in sides]
    for i, sample in enumerate(history, 1):
        sample["citation"] = f"E{offset+i}"
        outcome = {True: "胜", False: "负", None: "未知"}[sample["won"]]
        review["history_sources"].append(dict(
            source_id=sample["source_id"], metadata=dict(sample, map=review["map"], tactic_type="首杀后转化"),
            content=f"{sample['match_id']} · {sample['team']} {sample['side']} · R{sample['round_number']} "
                    f"首杀 tick {sample['tick']}，本局结果{outcome}。"))
    for (team, side), samples in sorted(current.items()):
        now = _summary(samples)
        same = _summary([s for s in history if s["side"] == side and s["team"] == team])
        peers = _summary([s for s in history if s["side"] == side and s["team"] != team])
        delta = None
        if now["known"] and same["known"]:
            delta = round(100*(now["wins"]/now["known"] - same["wins"]/same["known"]), 1)
        review["items"].append(dict(team=team, side=side, metric="opening", current=now, history=same,
            peers=peers, delta_pp=delta, action="分别回看首杀后取胜与失利的回合，核对下一次交火。"))


def build_review(mode, match, metrics, evidence, graph=None, offset=0, batch=None):
    if mode not in MODES:
        return None
    refs = {}
    by_round = {source["metadata"].get("round_number"): source for source in evidence}
    citations = {by_round[None]["source_id"]: "C1"}
    for i, row in enumerate(metrics["round_summaries"], 2):
        source = by_round[row["round_number"]]
        citations[source["source_id"]] = f"C{i}"
        number = row["round_number"]
        refs[number] = dict(source_id=source["source_id"], citation=f"C{i}", round_number=number)
    review = dict(version=VERSION, mode=mode, map=match["map_name"].lower().removeprefix("de_").title(),
                  current_citations=citations, history_sources=[], items=[])
    if mode == "demo_forensic":
        review.update(items=list(_losses(metrics, refs, match["rounds"])), score=metrics["rounds_won_by_team"],
                      note="转化率按本场同队两侧合计，回合标注事件发生时的阵营。胜负未知的回合不算失利。")
    elif mode == "player_coaching":
        review.update(items=list(_players(match["rounds"], refs)),
                      note="只按名单中的 Steam ID 关联击杀和死亡。缺席或身份无法确认的回合不推断为参赛。")
    else:
        _compare(review, match, refs, graph, offset, batch)
    return review


def _examples(summary):
    examples = []
    for won, label in [(True, "胜"), (False, "负"), (None, "未知")]:
        sample = next((s for s in summary["samples"] if s["won"] is won), None)
        if sample:
            examples.append(f"{label} R{sample['round_number']} [{sample['citation']}]")
    return "、".join(examples)


def render_review(review):
    if not review:
        return ""
    items = review["items"]
    lines = []
    if review["mode"] == "demo_forensic":
        title = "优先复看的失利回合"
        for item in items:
            key = "首杀" if item["metric"] == "opening" else "下包"
            lines.append(f"R{item['round_number']} · {item['team']} {key}后失利，{item['winner']} 获胜。"
                         f"{item['action']} [{item['citation']}]")
        if not items:
            lines.append("没有可确认的首杀后或下包后失利回合。[C1]")
    elif review["mode"] == "player_coaching":
        title = "个人训练 · 首次交火回看"
        lines.append(f"可按队伍和 Steam ID 选择 {len(items)} 名选手。[C1]" if items else
                     "没有可确认的选手身份，无法分配个人任务。[C1]")
        for p in items:
            if p["involvement"]:
                ref = p["involvement"][0]
                lines.append(f"{p['team']} · {p['name']} ({p['steamid']}) 参赛 {p['participated']} 局，"
                             f"有交火记录 {p['count']} 局。先看 R{ref['round_number']} [{ref['citation']}]")
    else:
        title = "战术对照 · 首杀后的回合胜率"
        if not items:
            lines.append("本场没有可核对队伍与阵营的首杀样本。[C1]")
        for item in items:
            now, same, delta = item["current"], item["history"], item["delta_pp"]
            line = (f"{item['team']} · {item['side']} 本场 {now['wins']}/{now['known']}，"
                    f"未知 {now['unknown']}。{_examples(now)}")
            if same["samples"]:
                line += f"。同队历史 {same['wins']}/{same['known']}，未知 {same['unknown']}。{_examples(same)}"
            if delta is not None:
                line += f"。本场相差 {delta:+.1f} 个百分点。"
            else:
                line += "。同条件已知结果不足，不计算差值。"
            lines.append(line)
    return "**" + title + "**\n" + review["note"] + "\n" + "\n".join("- " + line for line in lines) + "\n\n"
