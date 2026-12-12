import hashlib

import pytest

from app.services.opening_comparison import compare_openings


def sample(match, number=1, team="alpha", places=("Arch",), map_name="de_inferno", **extra):
    return dict(match_id=str(match), map_uid=f"{match}_{map_name}", map_name=map_name,
                demo_sha256=hashlib.sha256(str(match).encode()).hexdigest(),
                team=team, real_round=number, aligned=True, eligible=True, reasons=[],
                second=15, live_places=list(places), ct_eq=4000, tick=998, **extra)


@pytest.mark.parametrize("name,place,n", [
    ("de_inferno", "Banana", 2), ("de_inferno", "Apartments", 1), ("de_inferno", "Arch", 1),
    ("de_mirage", "SnipersNest", 1), ("de_mirage", "Catwalk", 1), ("de_mirage", "Connector", 1),
])
def test_exact_place_and_threshold_once_per_round(name, place, n):
    rows = [sample(1, i, places=[place] * count, map_name=name) for i, count in enumerate((n-1, n, n+1), 1)]
    result = compare_openings(rows, [], "alpha")
    metric = result["current"]["conditions"][place]
    assert metric["hits"] == 2 and metric["threshold"] == n
    assert metric["pct"] == 66.7 and result["current"]["rounds"] == 3
    assert result["history"]["conditions"][place]["pct"] is None
    assert result["delta_pp"][place] is None


def test_library_is_descriptive_without_dates_and_excludes_self_copies():
    current = sample(1)
    others = [sample(1, 2), dict(sample(99), demo_sha256=current["demo_sha256"]),
              sample(2), sample(2), sample(3, team="peer"), sample(4, map_name="de_mirage")]
    result = compare_openings([current], others, "alpha")
    assert result["scope"] == "undated_library"
    assert result["history"]["rounds"] == result["peers"]["rounds"] == 1
    assert result["history"]["matches"] == 1
    assert result["history"]["conditions"]["Arch"]["hits"] == 1
    assert result["delta_pp"]["Arch"] is None
    with pytest.raises(ValueError):
        compare_openings([current], others, "unknown")


def test_last_five_eligible_matches_before_current_are_round_weighted():
    now = [sample(10, started_at=100)]
    past = [sample(i, started_at=i * 10) for i in range(1, 8)]
    past.extend([sample(7, 2, places=[], started_at=70), sample(11, started_at=110),
                 sample(12, team="peer", started_at=110), sample(13, started_at=100)])
    past.append(dict(sample(8, started_at=80), eligible=False, reasons=["early_end"]))
    result = compare_openings(now, past, "alpha")
    assert result["scope"] == "previous_matches"
    assert result["history"]["matches"] == 5 and result["history"]["rounds"] == 6
    assert result["history"]["conditions"]["Arch"]["hits"] == 5
    assert result["peers"]["rounds"] == 0 and result["delta_pp"]["Arch"] == 16.7
    assert {r["match_id"] for r in result["history"]["samples"]} == set("34567")


def test_conflicting_duplicate_does_not_choose_a_winner():
    with pytest.raises(ValueError):
        compare_openings([sample(1)], [sample(2), sample(2, places=[])], "alpha")


def test_short_history_and_missing_times_do_not_fill_to_five():
    current = [sample(8, started_at=80)]
    prior = [sample(1, started_at=10), sample(2, started_at=20)]
    result = compare_openings(current, prior, "alpha")
    assert result["scope"] == "previous_matches" and result["history"]["matches"] == 2
    result = compare_openings(current, prior + [sample(3), sample(9, started_at=90)], "alpha")
    assert result["scope"] == "undated_library" and result["history"]["matches"] == 3
    assert result["delta_pp"]["Arch"] is None


def test_exclusion_reasons_and_zero_denominator():
    rows = [dict(sample(1, n), eligible=False, aligned=False, reasons=[reason])
            for n, reason in enumerate(["early_end", "missing_round", "ambiguous_freeze"], 1)]
    result = compare_openings(rows, [sample(2)], "alpha")
    assert result["current"]["excluded"] == 3
    assert result["current"]["reasons"] == {"early_end": 1, "missing_round": 1, "ambiguous_freeze": 1}
    assert result["current"]["conditions"]["Arch"]["pct"] is None
