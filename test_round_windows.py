"""Small synthetic excerpts with independently specified live events."""
import json

import pandas as pd
import pytest

from app.services.metrics_service import calculate_metrics
from app.services.parser_service import TacticalDemoParser


def parse(events):
    class Fixture:
        def parse_header(self):
            return {"map_name": "fixture"}

        def parse_event(self, name, **kwargs):
            return pd.DataFrame(events.get(name, []))

        def parse_ticks(self, *args, **kwargs):
            return pd.DataFrame()

    parser = TacticalDemoParser.__new__(TacticalDemoParser)
    parser.demo_path, parser.parser = "fixture.dem", Fixture()
    return parser.parse_to_dict()["rounds"]


def two_rounds(previous_end, start, freeze, end):
    return {
        "round_start": [{"tick": 1}, {"tick": start}],
        "round_freeze_end": [{"tick": 10}, {"tick": freeze}],
        "round_end": [{"round": 1, "tick": previous_end, "winner": "CT"},
                      {"round": 2, "tick": end, "winner": "T"}],
    }


def test_2396595_dust2_r12_opening():
    data = two_rounds(106167, 106487, 107767, 113945)
    data["player_death"] = [
        {"tick": tick, "attacker_name": team, "attacker_team_clan_name": team,
         "user_name": "opponent", "user_team_clan_name": other}
        for tick, team, other in [(106168, "PVISION", "MOUZ"), (106460, "MOUZ", "PVISION"),
                                  (110363, "MOUZ", "PVISION")]
    ]
    rounds = parse(data)
    assert calculate_metrics(rounds)["round_summaries"][1]["opening_team"] == "MOUZ"
    assert [(k["tick"], k["is_first_kill"]) for k in rounds[1]["kills"]] == [(110363, True)]


def test_2398722_mirage_r6_plant():
    data = two_rounds(33490, 33810, 35090, 40421)
    data["bomb_planted"] = [{"tick": 33587}, {"tick": 37797}]
    rounds = parse(data)
    assert [p["tick"] for p in rounds[1]["plants"]] == [37797]
    assert calculate_metrics(rounds)["plants_total"] == 1


def test_all_events_use_closed_live_interval_and_exclusions_have_reasons():
    events = two_rounds(100, 200, 250, 500)
    for name in ("bomb_planted", "player_death", "smokegrenade_detonate", "player_blind"):
        events[name] = [{"tick": t, "attacker_name": "a", "user_name": "b"}
                        for t in (100, 101, 249, 250, 500)]
    first, second = parse(events)
    for name in ("plants", "kills", "grenades", "flash_blinds"):
        assert [e["tick"] for e in first[name]] == [100]
        assert [e["tick"] for e in second[name]] == [250, 500]
        assert [(e["event"]["tick"], e["reason"]) for e in second["excluded_events"]
                if e["kind"] == name] == [(101, "before_start"), (249, "before_freeze_end")]
    assert second["start_tick"] == 200 and second["previous_end_tick"] == 100


def test_restarted_round_uses_final_start_freeze_and_roster():
    data = two_rounds(100, 200, 250, 500)
    data["round_end"].insert(1, {"tick": 300, "winner": None, "round": 2})
    data["round_start"].append({"tick": 320})
    data["round_freeze_end"].extend([{"tick": 350}, {"tick": 350}])
    data["bomb_planted"] = [{"tick": 260}, {"tick": 420}]
    row = parse(data)[1]
    assert row["start_tick"] == 320
    assert row["freeze_end_tick"] == row["roster_tick"] == 350
    assert [p["tick"] for p in row["plants"]] == [420]


@pytest.mark.parametrize("ticks,reason", [([], "missing_freeze"), ([230, 250], "ambiguous_freeze")])
def test_unresolved_window_quarantines_events_without_dropping_round(ticks, reason):
    data = two_rounds(100, 200, 250, 500)
    data["round_freeze_end"] = [{"tick": t} for t in [10, *ticks]]
    data["bomb_planted"] = [{"tick": 420}]
    row = parse(data)[1]
    assert row["winner"] == "T" and row["window_status"] == reason
    assert row["roster_tick"] is None and not row["plants"]
    assert row["excluded_events"][0]["event"]["tick"] == 420
    assert row["excluded_events"][0]["reason"] == reason


def test_2396940_void_end_and_restart_can_share_a_tick():
    data = two_rounds(32665, 33113, 57207, 66728)
    data["round_end"].insert(1, {"tick": 52961, "winner": None, "round": 2})
    data["round_start"].append({"tick": 52961})
    row = parse(data)[1]
    assert row["start_tick"] == 52961 and row["window_status"] == "complete"


def test_mixed_flash_attribution_is_json_safe(monkeypatch):
    frame = pd.DataFrame([{"tick": 260, "victim": "a"},
                          {"tick": 280, "victim": "b", "attribution": "simultaneous_flash_candidates",
                           "attacker_candidates": [{"name": "one"}, {"name": "two"}]}])
    monkeypatch.setattr(TacticalDemoParser, "_flash_blind_frame", lambda *args: frame)
    rows = parse(two_rounds(100, 200, 250, 500))
    direct, ambiguous = rows[1]["flash_blinds"]
    assert "attribution" not in direct and "attacker_candidates" not in direct
    assert len(ambiguous["attacker_candidates"]) == 2
    json.dumps(rows, allow_nan=False)
