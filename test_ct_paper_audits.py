"""Audit regressions without private Demos, weights, or human response files."""
import pytest

from scripts import audit_ct_frozen as frozen
from scripts import audit_ct_secondary as secondary
from scripts.audit_ct_paper import audit, citation_errors


def test_paper_bindings_and_citation_evidence():
    assert audit()["errors"] == []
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
