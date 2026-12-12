"""Synthetic input for product opening validation. No private tables required."""
import pandas as pd
import pytest

from scripts.audit_opening_alignment import align_round
from app.services.opening_timing_service import CLOCK_PROPERTIES, audit_opening_timing


def test_seconds_after_15_are_not_required_for_the_product():
    round_info = [{"round_number": 1, "side": "CT", "status": "ok", "freeze_end_tick": 64}]
    clock = pd.DataFrame([{**dict(zip(CLOCK_PROPERTIES, [i, 0, False, False, 0, 0])),
                           "tick": 64 + i * 64} for i in range(16)])
    assert audit_opening_timing(round_info, clock)["passed"] == 0
    assert audit_opening_timing(round_info, clock, through_second=15)["passed"] == 1
    assert audit_opening_timing(round_info, clock.iloc[:-1], through_second=15)["passed"] == 0


def synthetic_round():
    meta = dict(map_uid="1_de_mirage", match_id="1", map_name="de_mirage", patch="100", flags="",
                legal=True, ambiguous=False, team1_slug="falcons", team2_slug="b")
    observed = dict(round_number=1, status="ok", freeze_end_tick=128, end=1100,
                    clock=dict(passed=True), start_players=[], players=[], deaths=[])
    record = dict(freeze_end=128, end=1100, ct_n=5, t_n=5, ct_team=1, ct_eq=4000)
    slots, positions = [], []
    for i in range(10):
        sid, ct = str(100 + i), i < 5
        player = dict(steamid=sid, health=100, team_name="CT" if ct else "TERRORIST", X=1, Y=2, Z=3,
                      team_clan_name="Team Falcons" if ct else "B", current_equip_value=4000,
                      last_place_name="Connector")
        observed["start_players"].append(player.copy())
        observed["players"].append(player)
        slots.append(dict(slot=i, steamid=sid, side="ct" if ct else "t", team=1 if ct else 2, equip=4000))
        if ct:
            positions.append(dict(steamid=sid, team=1, team_slug="falcons", map_name="de_mirage",
                                  place="Connector", X=1, Y=2, Z=3, alive=True))
    return meta, observed, record, slots, positions, []


def test_alignment_at_15_without_twenty_or_bombsite_data():
    args = synthetic_round()
    args[1]["players"][0]["health"] = 0
    args[1]["deaths"] = [[960, "100"]]
    args[4][0].update(alive=False, place=None)
    args[5].append(dict(type="kill", time=15, post_end=False, v_slot=0))
    row = align_round(*args)
    assert row["eligible"] and row["tick"] == 1088
    assert row["live_places"] == ["Connector"] * 4
    assert row["ct_eq"] == 4000 and row["team"] == "falcons"


@pytest.mark.parametrize("reason", ["ct_mean_mismatch", "freeze_equip_mismatch", "place_mismatch",
                                   "alive_mismatch", "death_event_mismatch", "roster_identity",
                                   "boundary_mismatch", "team_or_side", "coordinate_mismatch", "low_equip"])
def test_source_disagreements_and_low_buys_excluded(reason):
    args = synthetic_round()
    _, observed, record, slots, positions, events = args
    if reason == "ct_mean_mismatch":
        record["ct_eq"] = 20000
    elif reason == "freeze_equip_mismatch":
        observed["start_players"][0]["current_equip_value"] = 3950
    elif reason == "place_mismatch":
        positions[0]["place"] = ""
    elif reason == "alive_mismatch":
        observed["players"][0]["health"] = 0
    elif reason == "death_event_mismatch":
        events.append(dict(type="kill", post_end=False, time=14.5, v_slot=2))
    elif reason == "roster_identity":
        slots[0]["steamid"] = slots[1]["steamid"]
    elif reason == "boundary_mismatch":
        record["freeze_end"] += 1
    elif reason == "team_or_side":
        observed["players"][0]["team_clan_name"] = "B"
    elif reason == "coordinate_mismatch":
        positions[0]["X"] += 0.000001
    else:
        slots[0]["equip"] = observed["start_players"][0]["current_equip_value"] = 3995
        record["ct_eq"] = 3999
    row = align_round(*args)
    assert not row["eligible"] and reason in row["reasons"]
    assert row["aligned"] == (reason == "low_equip")
