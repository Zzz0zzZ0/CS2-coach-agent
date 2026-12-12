import asyncio
import json
import sqlite3
from types import SimpleNamespace

import pytest

from app.domain.match_models import MatchWebhookPayload
from app.services.analysis_pipeline import AnalysisPipeline
from app.services.graph_rag_service import GraphRAGClient
from app.services.round_windows import PARSER_VERSION
from test_report_verification import source_match


def match(mode="demo_forensic"):
    data = source_match()
    data.update(extra_data={"analysis_mode": mode, "demo_sha256": "a"*64, "parser_version": PARSER_VERSION})
    for row in data["rounds"]:
        for i, p in enumerate(row["participants"], 1):
            p["steamid"] = str(76561198000000000 + i)
        row["participants"][1]["name"] = "A0"
        row["kills"][0].update(killer_steamid="76561198000000001", victim_steamid="76561198000000006")
        row["plants"][0].update(tick=20)
    return data


def analyze(data, graph=None):
    return asyncio.run(AnalysisPipeline(None, None, graph).analyze(MatchWebhookPayload(**data)))


def test_same_demo_different_answers_without_history():
    full, comparison, player = [analyze(match(m)) for m in
                               ("demo_forensic", "tactical_comparison", "player_coaching")]
    assert len({r.analyst_report for r in [full, comparison, player]}) == 3
    assert full.metrics == comparison.metrics == player.metrics
    assert full.current_evidence == comparison.current_evidence == player.current_evidence
    assert [(item["metric"], item["round_number"], item["citation"]) for item in full.review["items"]] == [
        ("opening", 20, "C3"), ("post_plant", 20, "C3")]
    assert all(item["side"] == "T" for item in full.review["items"])
    assert "R20" in full.analyst_report and "[C3]" in full.analyst_report
    assert comparison.review["history_status"] == "unavailable"
    assert comparison.review["items"][0]["delta_pp"] is None
    assert not comparison.review["history_sources"]
    same = [p for p in player.review["items"] if p["name"] == "A0"]
    assert len(same) == 2
    assert same[0]["steamid"] != same[1]["steamid"]
    assert len(same[0]["involvement"]) == 3 and not same[1]["involvement"]
    assert all(p["participated"] == 3 for p in same)
    assert all(r.verification_report["status"] == "pass" for r in (full, comparison, player))


def test_empty_review_and_no_stable_player_do_not_invent_outcomes():
    data = source_match()
    data["rounds"] = data["rounds"][-1:]
    full = analyze(data)
    assert full.review["items"] == []
    assert "没有可确认" in full.analyst_report
    data["extra_data"] = {"analysis_mode": "player_coaching"}
    assert analyze(data).review["items"] == []


async def no_hits(*args, **kwargs):
    return []


def history(tmp_path):
    path = tmp_path / "history.sqlite"
    with sqlite3.connect(path) as db:
        GraphRAGClient._create_schema(db)

        def add(mid, number, team, winner, digest, side="T", map_name="Ancient"):
            rid = f"round:{mid}:{map_name}:{number}"
            opp = "CT" if side == "T" else "T"
            props = dict(winner=winner, participants_complete=True, window_status="complete",
                         participants=[dict(side=side, team=team), dict(side=opp, team="Y")],
                         demo_sha256=digest*64, dataset_version="f"*64, parser_version=PARSER_VERSION)
            kill = dict(killer="One", victim="Two", killer_team=team, victim_team="Y", killer_side=side,
                        victim_side=opp, tick=6, is_first_kill=True)
            eid = f"event:{mid}:{map_name}:{number}:kill:1"
            db.executemany("INSERT INTO nodes VALUES (?,?,?,?,?,?,?)", [
                (rid,"round","Round",map_name,mid,str(number),json.dumps(props)),
                (eid,"event","kill",map_name,mid,str(number),json.dumps(kill))])
            db.execute("INSERT INTO edges VALUES (?,?,?,?)",(rid,"KILL",eid,"{}"))
        for i in range(1, 17):
            add("other", i, "A", "T" if i <= 12 else "CT", "b")
        add("other", 17, "A", "Unknown", "b")
        add("other", 18, "A", "CT", "b", side="CT")
        add("peer", 1, "Z", "CT", "c")
        add("alias", 1, "A", "T", "a")
        add("development-match", 1, "A", "T", "d")
        add("elsewhere", 1, "A", "T", "e", map_name="Nuke")
    return SimpleNamespace(db_path=path, available=lambda: True, retrieve=no_hits)


def test_full_population_is_not_truncated_by_top_k(tmp_path):
    data = match("tactical_comparison")
    graph = history(tmp_path)
    result = analyze(data, graph)
    assert not result.retrieval_evidence
    item = next(i for i in result.review["items"] if i["team"] == "A" and i["side"] == "T")
    assert item["current"]["wins"] == 1 and item["current"]["known"] == 2
    assert item["current"]["unknown"] == 1
    assert item["history"]["known"] == 16 and item["history"]["wins"] == 12
    assert item["history"]["unknown"] == 1 and item["delta_pp"] == -25
    assert item["peers"]["known"] == 1
    assert len(item["history"]["samples"]) == 17
    assert "[E" in result.analyst_report and "[C" in result.analyst_report
    assert result.verification_report["status"] == "pass"
    with sqlite3.connect(graph.db_path) as db:
        db.execute("UPDATE nodes SET properties=json_set(properties,'$.winner','CT') WHERE node_id='round:other:Ancient:1'")
    changed = analyze(data, graph)
    assert changed.review["items"][0]["history"]["wins"] == 11
    assert changed.metrics == result.metrics and changed.current_evidence == result.current_evidence
    from app.agentic.nodes.verify_node import create_verify_node
    stale = dict(result.model_dump(), match=data)
    assert asyncio.run(create_verify_node(graph)(stale))["verification_report"]["status"] == "needs_review"


@pytest.mark.parametrize("field", ["team", "side", "known", "map", "version", "history_id",
                                    "history_text", "parser", "dataset", "citation", "player", "mode", "null_list", "malformed"])
def test_independent_recheck_flags_altered_review(tmp_path, field):
    from app.agentic.nodes.verify_node import create_verify_node

    graph = history(tmp_path)
    data = match("player_coaching" if field == "player" else "tactical_comparison")
    state = dict(analyze(data, graph).model_dump(), match=data)
    review = state["review"]
    if field == "null_list":
        review["history_sources"] = None
    elif field == "malformed":
        state["review"] = "bad"
    elif field == "player":
        review["items"][0]["steamid"] = review["items"][1]["steamid"]
    elif field == "mode":
        state["analysis_mode"] = "demo_forensic"
    elif field in {"map", "version"}:
        review[field] = "other"
    elif field in {"team", "side"}:
        review["items"][0][field] = "other"
    elif field == "known":
        review["items"][0]["history"]["known"] += 1
    elif field == "citation":
        review["items"][0]["current"]["samples"][0]["citation"] = "C1"
    else:
        source = review["history_sources"][0]
        if field in {"history_id", "history_text"}:
            source["source_id" if field == "history_id" else "content"] = "wrong"
        else:
            source["metadata"][field + "_version"] = "other"
    verified = asyncio.run(create_verify_node(graph)(state))["verification_report"]
    assert verified["status"] == "needs_review"
    assert any(c["id"] == "mode_review" and c["status"] == "fail" for c in verified["checks"])


def test_unknown_outcomes_never_produce_percentage_gap(tmp_path):
    graph = history(tmp_path)
    data = match("tactical_comparison")
    data["rounds"] = data["rounds"][-1:]
    row = analyze(data, graph).review["items"][0]
    assert row["current"]["unknown"] == 1 and row["current"]["rate_pct"] is None
    assert row["delta_pp"] is None


def test_incompatible_or_unidentified_sources_do_not_enter_history(tmp_path):
    graph = history(tmp_path)
    data = match("tactical_comparison")
    del data["extra_data"]["demo_sha256"]
    assert analyze(data, graph).review["history_status"] == "identity_missing"
    with sqlite3.connect(graph.db_path) as db:
        db.execute("UPDATE nodes SET properties=json_set(properties,'$.dataset_version','other') WHERE node_id='round:other:Ancient:1'")
    result = analyze(match("tactical_comparison"), graph)
    assert result.review["history_status"] == "version_mismatch"
    assert not result.review["history_sources"]
    assert result.review["items"][0]["current"]["known"] == 2


def test_rebind_reordered_evidence_by_id_and_reserve_retrieval_numbers(tmp_path):
    from app.services.mode_review import build_review

    data = match("tactical_comparison")
    graph = history(tmp_path)
    state = analyze(data, graph).model_dump()
    review = build_review("tactical_comparison", data, state["metrics"],
                          list(reversed(state["current_evidence"])), graph, offset=5)
    assert review["current_citations"] == state["review"]["current_citations"]
    assert review["items"][0]["current"] == state["review"]["items"][0]["current"]
    assert review["history_sources"][0]["metadata"]["citation"] == "E6"
    assert review["items"][0]["history"]["samples"][0]["source_id"] == "opening:" + "b"*64 + ":1"


def test_player_steam_id_with_conflicting_team_is_not_counted():
    data = match("player_coaching")
    data["rounds"][0]["kills"][0]["killer_steamid"] = "76561198000000007"
    result = analyze(data)
    player = next(p for p in result.review["items"] if p["steamid"] == "76561198000000007")
    assert player["unknown"] == 1 and not player["involvement"]
