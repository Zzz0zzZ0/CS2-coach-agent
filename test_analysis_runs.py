import asyncio
import sqlite3
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.domain.match_models import MatchWebhookPayload
from app.services.analysis_runs import AnalysisRunStore, RunAlreadyStarted
from app.services.analysis_pipeline import AnalysisPipeline
from app.services import tasks
from app.main import app


def payload():
    return MatchWebhookPayload(match_id='history-fixture', map_name='Mirage', rounds=[{
        'round_number': 1, 'winner': 'T', 'kills': [],
    }])


def offline_worker(monkeypatch):
    monkeypatch.setattr(tasks, 'get_llm', lambda: None)
    monkeypatch.setattr(tasks, 'get_kb_client', lambda: None)
    monkeypatch.setattr(tasks, 'get_graph_client', lambda: None)


def test_completed_report_survives_redis_loss_and_duplicate_delivery(monkeypatch, tmp_path):
    offline_worker(monkeypatch)
    monkeypatch.chdir(tmp_path)
    original = tasks._run_match_analysis(payload(), 'saved-task')
    # A duplicate must not even initialize clients, let alone call the model.
    monkeypatch.setattr(tasks, 'get_llm', lambda: pytest.fail('duplicate execution'))
    assert tasks._run_match_analysis(payload(), 'saved-task') == original
    from app.api.routers import tasks as api
    monkeypatch.setattr(api, 'AsyncResult', lambda *a, **kw: pytest.fail('Redis must not be consulted'))
    client = TestClient(app)
    response = client.get('/api/tasks/saved-task').json()
    assert response['storage'] == 'local' and response['status'] == 'SUCCESS'
    assert response['result'] == original
    assert len(response['metadata']['payload_sha256']) == 64
    assert 'input_json' not in response
    assert client.get('/api/tasks').json()['runs'][0]['task_id'] == 'saved-task'
    events = response['events']
    assert [e['node'] for e in events if e['status'] == 'completed'] == [
        'Initialize', 'Supervisor', 'Tools', 'Router', 'Retrieve', 'Critique', 'Analyst', 'Coach', 'Verifier']
    assert all(e['duration_ms'] >= 0 for e in events if e['status'] == 'completed')
    assert [e for e in events if e['node'] == 'Coach'][-1]['details']['selection_source'] == 'deterministic_fallback'
    with sqlite3.connect(settings.ANALYSIS_RUN_DB) as db:
        assert 'history-fixture' in db.execute('SELECT input_json FROM runs').fetchone()[0]


def test_live_events_are_committed_before_node_finishes(monkeypatch, tmp_path):
    import app.agentic.workflow as workflow
    store = AnalysisRunStore()
    assert store.start('live-task', {})
    seen = []
    def factory(llm):
        async def coach(state):
            saved = AnalysisRunStore().get('live-task')
            seen.append(saved['events'][-1])
            assert saved['status'] == 'STARTED'
            await asyncio.sleep(0)
            return {'coach_advice': 'fixture [C1]'}
        return coach
    monkeypatch.setattr(workflow, 'create_coach_node', factory)
    result = asyncio.run(AnalysisPipeline(None, None).analyze(payload(), lambda e: store.event('live-task', e)))
    assert seen[0]['node'] == 'Coach' and seen[0]['status'] == 'started'
    assert result.execution_trace[-1]['node'] == 'Verifier'
    assert result.execution_trace[-1]['status'] == 'completed'


def test_node_failure_retains_partial_trace_and_does_not_replay(monkeypatch, tmp_path):
    import app.agentic.workflow as workflow
    offline_worker(monkeypatch)
    monkeypatch.chdir(tmp_path)
    def factory(llm):
        async def coach(state):
            raise ValueError('SECRET must never reach history')
        return coach
    monkeypatch.setattr(workflow, 'create_coach_node', factory)
    with pytest.raises(ValueError):
        tasks._run_match_analysis(payload(), 'failed-task')
    saved = AnalysisRunStore().get('failed-task')
    assert saved['status'] == 'FAILURE' and saved['error'] == 'ValueError'
    assert saved['events'][-1]['node'] == 'Coach' and saved['events'][-1]['status'] == 'failed'
    assert not any(e['node'] == 'Verifier' for e in saved['events'])
    assert 'SECRET' not in str(saved)
    with pytest.raises(RunAlreadyStarted):
        tasks._run_match_analysis(payload(), 'failed-task')
    assert AnalysisRunStore().get('failed-task') == saved


def test_interrupted_and_concurrent_claims_never_auto_resume():
    from concurrent.futures import ThreadPoolExecutor
    store = AnalysisRunStore()
    # Initialize schema, then race separate connections to the same task ID.
    assert store.start('schema', {})
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(lambda _: AnalysisRunStore().start('same-task', {}), range(2)))
    assert sorted(claims) == [False, True]
    with pytest.raises(RunAlreadyStarted):
        tasks._run_match_analysis(payload(), 'same-task')
    assert store.get('same-task')['status'] == 'STARTED'
    assert store.get('same-task')['events'] == []


def test_parse_failure_is_durable_and_retained_input_is_not_deleted(monkeypatch, tmp_path):
    demo = tmp_path / 'invalid.dem'
    demo.write_bytes(b'not a demo')
    monkeypatch.setattr(tasks, 'TacticalDemoParser', lambda path: Mock(parse_to_dict=lambda: {}))
    monkeypatch.setattr(tasks.parse_and_analyze_demo_task, 'update_state', lambda **kw: None)
    tasks.parse_and_analyze_demo_task.push_request(id='bad-demo')
    try:
        with pytest.raises(ValueError):
            tasks.parse_and_analyze_demo_task.run(str(demo))
    finally:
        tasks.parse_and_analyze_demo_task.pop_request()
    saved = AnalysisRunStore().get('bad-demo')
    assert saved['status'] == 'FAILURE'
    assert len(saved['metadata']['demo_sha256']) == 64
    assert [e['status'] for e in saved['events']] == ['started', 'failed']
    assert demo.exists()


def test_retrieval_attempts_have_separate_durations(monkeypatch):
    import app.agentic.workflow as workflow
    attempts = []
    def factory(llm):
        async def critique(state):
            attempt = len(attempts) + 1
            attempts.append(attempt)
            return {'critique_score': 0 if attempt == 1 else 1, 'retry_count': attempt,
                    'retrieval_available': True, 'retrieval_retry_tasks': ['opening_duel'] if attempt == 1 else []}
        return critique
    monkeypatch.setattr(workflow, 'create_critique_node', factory)
    result = asyncio.run(AnalysisPipeline(None, None).analyze(payload()))
    retrieval = [e for e in result.execution_trace if e['node'] == 'Retrieve']
    assert [(e['attempt'], e['status']) for e in retrieval] == [
        (1, 'started'), (1, 'completed'), (2, 'started'), (2, 'completed')]


def test_history_read_is_noncreating_and_corrupt_storage_returns_503():
    from pathlib import Path
    store = AnalysisRunStore()
    assert store.get('missing') is None and store.recent() == []
    assert not store.path.exists()
    Path(settings.ANALYSIS_RUN_DB).write_text('corrupt')
    response = TestClient(app).get('/api/tasks/unknown')
    assert response.status_code == 503
    assert 'corrupt' not in response.text
    assert TestClient(app).get('/api/tasks?limit=101').status_code == 422


def test_reanalysis_links_by_content_without_rewriting_old_result():
    store = AnalysisRunStore()
    for name, sha in [("old", "a"), ("other", "b"), ("new", "a")]:
        store.start(name, {"source": "demo", "demo_sha256": sha * 64})
        store.save_input(name, {"extra_data": {"parser_version": name}})
        store.finish(name, {"report": name})
    assert store.get("new")["metadata"]["previous_task_id"] == "old"
    assert store.get("new")["metadata"]["parser_version"] == "new"
    assert "previous_task_id" not in store.get("other")["metadata"]
    assert store.get("old")["result"] == {"report": "old"}


def test_suspected_interruption_is_reversible_and_never_replays():
    import time
    store = AnalysisRunStore()
    assert store.start("silent", {})
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE runs SET updated_at=? WHERE id='silent'", (time.time() - 7200,))
    client = TestClient(app)
    assert client.get("/api/tasks/silent").json()["status"] == "STALLED"
    assert client.get("/api/tasks").json()["runs"][0]["status"] == "STALLED"
    assert not store.start("silent", {})
    assert store.get("silent")["status"] == "STARTED"
    with store.heartbeat("silent", interval=0.01):
        deadline = time.monotonic() + 3
        while store.get("silent")["updated_at"] < time.time() - 60 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.get("/api/tasks/silent").json()["status"] == "STARTED"
    store.finish("silent", result={"ok": True})
    assert not store.touch("silent")
    assert client.get("/api/tasks/silent").json()["status"] == "SUCCESS"


def test_untracked_pending_is_not_proof_of_queue_delivery(monkeypatch):
    from app.api.routers import tasks as api
    monkeypatch.setattr(api, "AsyncResult", lambda *a, **kw: Mock(status="PENDING"))
    assert TestClient(app).get("/api/tasks/unknown").json()["status"] == "UNKNOWN"


def test_unclaimed_wait_is_visible_but_does_not_release_ownership():
    store = AnalysisRunStore()
    assert store.reserve_upload("slow", {"source": "demo"})
    assert store.acknowledge_upload("slow")
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE runs SET updated_at=0 WHERE id='slow'")
    client = TestClient(app)
    assert client.get("/api/tasks/slow").json()["status"] == "QUEUE_DELAYED"
    assert store.start("slow", {"source": "demo"})
    assert client.get("/api/tasks/slow").json()["status"] == "STARTED"


def test_only_one_retry_for_failed_saved_input(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    offline_worker(monkeypatch)
    store = AnalysisRunStore()
    client = TestClient(app)
    assert store.start("parent", {"source": "payload"})
    data = payload().model_dump()
    data["extra_data"] = {"knowledge_approved": True}
    store.save_input("parent", data)
    publish = Mock()
    monkeypatch.setattr(tasks.process_webhook_match_task, "apply_async", publish)
    url = "/api/tasks/parent/retry"
    assert client.post(url).status_code == 409
    store.finish("parent", error="RuntimeError")
    parent = store.get("parent")
    response = client.post(url)
    assert response.status_code == 202
    child = response.json()["task_id"]
    assert child != "parent"
    assert client.post(url).status_code == 409
    publish.assert_called_once()
    options = publish.call_args.kwargs
    assert options["task_id"] == child
    assert not options["args"][0]["extra_data"].get("knowledge_approved")
    tasks._run_match_analysis(MatchWebhookPayload(**options["args"][0]), child)
    assert store.get(child)["metadata"]["retry_of"] == "parent"
    assert store.get("parent") == parent
    assert client.post("/api/tasks/" + child + "/retry").status_code == 409
    assert client.post(url).status_code == 409


def test_retry_requires_intact_snapshot_and_protects_unknown_delivery(monkeypatch):
    client = TestClient(app)
    store = AnalysisRunStore()
    publish = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(tasks.process_webhook_match_task, "apply_async", publish)
    for name in ("empty", "corrupt", "valid"):
        store.start(name, {})
        if name != "empty":
            store.save_input(name, payload().model_dump())
        store.finish(name, error="RuntimeError")
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE runs SET input_json='{}' WHERE id='corrupt'")
    for name in ("empty", "corrupt"):
        assert client.post(f"/api/tasks/{name}/retry").status_code == 409
    response = client.post("/api/tasks/valid/retry")
    assert response.status_code == 202
    assert store.get(response.json()["task_id"])["status"] == "DELIVERY_UNKNOWN"
    assert client.post("/api/tasks/valid/retry").status_code == 409
    publish.assert_called_once()
