import asyncio
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.agentic.nodes.verify_node import create_verify_node
from app.api.routers import webhooks
from app.domain.match_models import MatchWebhookPayload
from app.main import app
from app.services import tasks
from app.services.analysis_pipeline import AnalysisPipeline
from app.services.analysis_runs import AnalysisRunStore
from test_analysis_runs import offline_worker


BASE = {"match_id": "fixture", "map_name": "de_mirage"}


@pytest.mark.parametrize("rounds", [None, [], [{}], [{"round_number": True}], [{"round_number": 0}],
                                    [{"round_number": -1}], [{"round_number": "1"}],
                                    [{"round_number": 1.0}], [{"round_number": 1}] * 2])
def test_webhook_rejects_invalid_identity_before_dispatch(monkeypatch, rounds):
    dispatch = Mock(return_value=Mock(id="should-not-dispatch"))
    monkeypatch.setattr(webhooks.process_webhook_match_task, "delay", dispatch)
    body = BASE if rounds is None else dict(BASE, rounds=rounds)
    response = TestClient(app).post("/api/webhook/match-end", json=body)
    assert response.status_code == 422 and "rounds" in str(response.json()["detail"])
    dispatch.assert_not_called()


def test_empty_rounds_defended_after_deserialization(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    forbidden = Mock(side_effect=AssertionError("must not initialize clients"))
    monkeypatch.setattr(tasks, "get_llm", forbidden)
    payload = MatchWebhookPayload.model_construct(**BASE, rounds=[])
    with pytest.raises(ValueError):
        tasks._run_match_analysis(payload, "empty")
    assert AnalysisRunStore().get("empty")["status"] == "FAILURE"
    forbidden.assert_not_called()
    with pytest.raises(ValueError):
        asyncio.run(AnalysisPipeline(forbidden, None).analyze(payload))
    report = asyncio.run(create_verify_node()({"match": dict(BASE, rounds=[])}))["verification_report"]
    assert report["checks"][0]["reason"] == "empty_rounds"


def test_valid_eventless_round_and_missing_timing_are_distinct(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    offline_worker(monkeypatch)
    payload = MatchWebhookPayload(**BASE, rounds=[{"round_number": 3, "winner": "CT", "kills": []}])
    result = tasks._run_match_analysis(payload, "eventless")
    assert result["status"] == "success"
    verification = result["analysis"]["verification_report"]
    assert verification["input_quality"]["timing"] == "not_provided"
    assert verification["historical_availability"] == "unavailable"
    assert AnalysisRunStore().get("eventless")["result"] == result


def test_unresolved_window_cannot_auto_ingest(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    offline_worker(monkeypatch)
    monkeypatch.setattr(tasks.settings, "AUTO_INGEST_ENABLED", True)
    write = Mock(return_value=Mock(id="should-not-ingest"))
    monkeypatch.setattr(tasks.ingest_knowledge_task, "delay", write)
    payload = MatchWebhookPayload(**BASE, rounds=[{"round_number": 1, "window_status": "ambiguous_freeze"}],
                                  extra_data={"is_high_quality": True, "knowledge_approved": True})
    result = tasks._run_match_analysis(payload, "unknown")
    assert result["status"] == "needs_review"
    assert "verification_not_passed" in result["knowledge_review"]["reasons"]
    write.assert_not_called()


def test_verifier_checks_ticks_against_both_inclusive_boundaries():
    row = dict(round_number=1, start_tick=20, freeze_end_tick=50, end_tick=150,
               plants=[{"tick": 50}], grenades=[{"tick": 150}])
    payload = MatchWebhookPayload(**BASE, rounds=[row])
    for tick, status in [(50, "pass"), (49, "needs_review"), (151, "needs_review")]:
        payload.rounds[0]["plants"][0]["tick"] = tick
        result = asyncio.run(AnalysisPipeline(None, None).analyze(payload))
        assert result.verification_report["status"] == status
        quality = result.verification_report["input_quality"]
        assert quality["conflicting_rounds"] == ([] if tick == 50 else [1])
