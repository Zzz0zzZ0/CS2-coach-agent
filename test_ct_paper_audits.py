"""Audit regressions without private Demos, weights, or human response files."""
import json

import pytest

from scripts import audit_ct_frozen as frozen
from scripts import audit_ct_secondary as secondary
from scripts.audit_ct_paper import audit, citation_errors


def test_series_intervals_and_missing_map_after_team_deletion():
    pytest.importorskip("scipy")
    from scripts.audit_ct_series import ROOT, audit as series_audit

    result = series_audit()
    saved = json.loads((ROOT / "datasets/evaluation/ct_series_audit_20261212.json").read_bytes())
    for field in ("pooled_ci", "welch_ci", "ratio", "se", "welch_df"):
        assert result[field] == pytest.approx(saved[field], abs=1e-10)
    checks = result["post_hoc"]
    assert checks["omit_repeated_team"]["PARIVISION"] is None
    assert checks["repeated_labels"] == saved["post_hoc"]["repeated_labels"]
    for field in ("variance_shares", "omit_map", "omit_repeated_team"):
        assert checks[field] == pytest.approx(saved["post_hoc"][field], abs=1e-10)


def test_paper_bindings_and_citation_evidence():
    report = audit()
    assert report["errors"] == []
    dev = report["development"]
    assert dev["equipment_largest"] == dev["fits"] == 18
    assert [round(v * 100, 2) for v in dev["equipment_range"]] == [63.95, 68.41]
    assert round(dev["equipment_mean"] * 100, 2) == 66.55
    assert dev["parameters"]["graph_gru"] == 161685
    assert dev["parameters"]["mlp_gru"] == 138957
    bib = "% [source:E1]\n@article{one,\n}\n% [source:E2]\n@article{two,\n}"
    tex = {"main.tex": r"\cite{one,two} % [claim:C1] [evidence:E1]"}
    sources = [{"identifiers": {"doi": d}} for d in ("10.1234/A", "10.1234/a", "", "")]
    assert citation_errors(bib, tex, sources) == [
        "duplicate DOI: 10.1234/a", "main.tex:1 citation evidence: two"]
    assert citation_errors(bib, {"main.tex": tex["main.tex"].replace("E1]", "E1,E2]")}, []) == []


def test_registered_pool_tables_and_tampered_macro(monkeypatch):
    counts = secondary.pools()
    assert counts["counts"]["protocol_complete_numeric/tactical"] == (3, 17)
    report = secondary.report("existing_pool_replay_report")
    report["per_query"][0]["ndcg5_within_rated_pool"] += 0.01
    monkeypatch.setattr(secondary, "report", lambda name: report)
    with pytest.raises(ValueError):
        secondary.pools()


def test_an_alternate_requires_the_right_series_event_and_map(monkeypatch):
    original = {"match_id": "a", "event_id": 1, "selected_map": "de_mirage"}
    alternate = dict(original, match_id="b", replaceable_primary_match_ids=["a"])
    cohort = {"primary": [original], "alternates": [alternate]}
    receipt = {"replacements": {"a": {"match_id": "b"}}}
    monkeypatch.setattr(frozen, "read", lambda name: cohort if "cohort" in name else receipt)
    for change in (dict(event_id=2), dict(selected_map="de_nuke"), dict(replaceable_primary_match_ids=[])):
        cohort["alternates"] = [dict(alternate, **change)]
        with pytest.raises(ValueError, match="^a$"):
            frozen.check_demos({"demos": []})
