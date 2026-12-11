import csv

import pytest

from scripts.audit_round_windows import audit, digest, run


def test_compare_checks_content_even_when_totals_are_identical():
    row = dict(round_number=1, start_tick=0, freeze_end_tick=50, end_tick=100,
               kills=[], grenades=[], flash_blinds=[], plants=[{"tick": 30}, {"tick": 100}])
    observed = dict(row, start_tick=40, plants=[{"tick": 100}],
                    excluded_events=[{"kind": "plants", "event": {"tick": 30}}])
    assert audit([row], [40], [observed])["issues"] == []
    observed["plants"][0]["tick"] = 99
    assert audit([row], [40], [observed])["issues"] == ["R1: unexpected plants change"]


def test_audit_reports_missing_extra_duplicate_and_bad_file(tmp_path, monkeypatch):
    first = tmp_path / "original.dem"
    first.write_bytes(b"fixture")
    (tmp_path / "copy.dem").write_bytes(first.read_bytes())
    (tmp_path / "extra.dem").write_bytes(b"extra")
    baseline = tmp_path / "input.csv"
    with baseline.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([["sha256", "file"], [digest(first), "alias.dem"], ["absent", "lost.dem"]])
    monkeypatch.setattr("scripts.audit_round_windows.TacticalDemoParser.parse_to_dict", lambda self: {})
    out = tmp_path / "audit"
    result = run(tmp_path, baseline, out)
    assert not result["passed"] and result["missing"] == ["absent"]
    assert len(result["duplicates"][digest(first)]) == 2
    assert result["extra"] == [str(tmp_path / "extra.dem")]
    assert digest(first) in result["failures"]
    with pytest.raises(FileExistsError):
        run(tmp_path, baseline, out)
