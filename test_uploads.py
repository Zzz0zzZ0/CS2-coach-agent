from fastapi.testclient import TestClient

from app.api.routers import uploads
from app.main import app
from app.services.analysis_runs import AnalysisRunStore


def test_uploaded_demo_is_scheduled_for_cleanup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def publish(**options):
        captured.update(options)
        assert options["retry"] is False

    monkeypatch.setattr(uploads.parse_and_analyze_demo_task, "apply_async", publish)
    response = TestClient(app).post(
        "/api/upload-demo",
        files={"file": ("match.dem", b"demo", "application/octet-stream")},
        data={"analysis_mode": "demo_forensic"},
    )

    assert response.status_code == 200
    assert captured["kwargs"]["auto_delete"] is True
    assert captured["task_id"] == response.json()["task_id"]
    assert TestClient(app).get("/api/tasks/" + captured["task_id"]).json()["status"] == "QUEUED"


def test_rejected_and_unacknowledged_uploads_have_different_ownership(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    client = TestClient(app)
    files = {"file": ("test.dem", b"demo")}
    attempts = []

    def publish(**options):
        attempts.append(options)
        if len(attempts) == 1:
            raise ConnectionRefusedError()
        raise TimeoutError()

    monkeypatch.setattr(uploads.parse_and_analyze_demo_task, "apply_async", publish)
    assert client.post("/api/upload-demo", files=files).status_code == 503
    assert not list(tmp_path.rglob("*.dem"))
    uncertain = client.post("/api/upload-demo", files=files)
    assert uncertain.status_code == 202
    assert uncertain.json()["task_id"] == attempts[-1]["task_id"]
    assert uncertain.json()["status"] == "delivery_unknown"
    assert client.get("/api/tasks/" + attempts[-1]["task_id"]).json()["status"] == "DELIVERY_UNKNOWN"
    remaining, = tmp_path.rglob("*.dem")
    assert remaining.read_bytes() == b"demo"


def test_oversize_upload_does_not_reach_queue(tmp_path, monkeypatch):
    from app.core.config import settings
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "MAX_DEMO_BYTES", 3)
    response = TestClient(app).post("/api/upload-demo", files={"file": ("test.dem", b"demo")})
    assert response.status_code == 413
    assert not list(tmp_path.rglob("*.dem"))


def test_worker_can_finish_before_publisher_returns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = AnalysisRunStore()

    def publish(task_id, **options):
        assert store.get(task_id)["status"] == "DELIVERY_UNKNOWN"
        assert store.start(task_id, {"source": "demo"})
        assert not store.start(task_id, {})
        store.finish(task_id, result={"ok": True})

    monkeypatch.setattr(uploads.parse_and_analyze_demo_task, "apply_async", publish)
    client = TestClient(app)
    response = client.post("/api/upload-demo", files={"file": ("test.dem", b"demo")})
    task_id = response.json()["task_id"]
    assert client.get("/api/tasks/" + task_id).json()["result"] == {"ok": True}
    assert not store.start(task_id, {})


def test_lost_reply_then_worker_cleanup_and_redelivery(tmp_path, monkeypatch):
    from pathlib import Path
    from unittest.mock import Mock
    from app.services import tasks
    from test_analysis_runs import offline_worker

    monkeypatch.chdir(tmp_path)
    offline_worker(monkeypatch)
    delivery = {}

    def lost_reply(**options):
        delivery.update(options)
        raise TimeoutError()

    parser = Mock()
    parser.return_value.parse_to_dict.return_value = {
        "match_id": "offline", "map_name": "de_mirage", "rounds": [{"round_number": 1, "winner": "CT"}]}
    monkeypatch.setattr(tasks, "TacticalDemoParser", parser)
    worker = tasks.parse_and_analyze_demo_task
    monkeypatch.setattr(worker, "apply_async", lost_reply)
    client = TestClient(app)
    upload = client.post("/api/upload-demo", files={"file": ("saved.dem", b"demo")})
    assert upload.status_code == 202
    staged = Path(delivery["args"][0])
    assert staged.exists()
    worker.push_request(id=upload.json()["task_id"])
    try:
        original = worker.run(*delivery["args"], **delivery["kwargs"])
        assert not staged.exists()
        assert worker.run(*delivery["args"], **delivery["kwargs"]) == original
    finally:
        worker.pop_request()
    parser.assert_called_once()
    saved = client.get("/api/tasks/" + delivery["task_id"]).json()
    assert saved["status"] == "SUCCESS"
    assert saved["result"] == original
    assert len([e for e in saved["events"] if e["node"] == "Coach" and e["status"] == "started"]) == 1


def test_cancel_unknown_blocks_late_worker_and_preserves_replaced_file(tmp_path, monkeypatch):
    from unittest.mock import Mock
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(uploads.parse_and_analyze_demo_task, "apply_async", Mock(side_effect=TimeoutError()))
    client = TestClient(app)
    store = AnalysisRunStore()
    for replaced in (False, True):
        details = client.post("/api/upload-demo", files={"file": ("retry.dem", b"demo")}).json()
        path = tmp_path / "data" / details["temp_filename"]
        task_id = details["task_id"]
        if replaced:
            path.write_bytes(b"replacement")
        url = f"/api/tasks/{task_id}/cancel"
        response = client.post(url)
        assert response.status_code == (409 if replaced else 200)
        if replaced:
            assert path.read_bytes() == b"replacement"
            path.write_bytes(b"demo")
        assert client.post(url).status_code == 200
        assert not path.exists()
        assert not store.start(task_id, {})
        assert store.get(task_id)["status"] == "CANCELLED"
        assert not store.acknowledge_upload(task_id)
        from celery.exceptions import Ignore
        from app.services.tasks import _claim
        import pytest
        with pytest.raises(Ignore):
            _claim(store, task_id, {})


def test_cancel_and_worker_claim_are_mutually_exclusive(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(uploads.parse_and_analyze_demo_task, "apply_async", lambda **kw: None)
    client = TestClient(app)
    store = AnalysisRunStore()
    for order in ("claim", "cancel", "race"):
        details = client.post("/api/upload-demo", files={"file": ("sample.dem", b"demo")}).json()
        task_id = details["task_id"]
        path = tmp_path / "data" / details["temp_filename"]
        url = f"/api/tasks/{task_id}/cancel"
        with ThreadPoolExecutor(max_workers=2) as pool:
            if order == "cancel":
                assert client.post(url).status_code == 200
            claim = pool.submit(store.start, task_id, {})
            if order == "claim":
                assert claim.result()
            response = client.post(url)
        assert response.status_code == (409 if claim.result() else 200)
        assert path.exists() == claim.result()
        assert store.get(task_id)["status"] == ("STARTED" if claim.result() else "CANCELLED")


def test_wrapped_redis_connection_refusal_is_not_lost_reply(tmp_path, monkeypatch):
    from kombu.exceptions import OperationalError
    from redis.exceptions import ConnectionError as RedisConnectionError

    monkeypatch.chdir(tmp_path)

    def refuse(**options):
        try:
            try:
                raise ConnectionRefusedError()
            except ConnectionRefusedError as cause:
                raise RedisConnectionError() from cause
        except RedisConnectionError as cause:
            raise OperationalError() from cause

    monkeypatch.setattr(uploads.parse_and_analyze_demo_task, "apply_async", refuse)
    response = TestClient(app).post("/api/upload-demo", files={"file": ("sample.dem", b"demo")})
    assert response.status_code == 503
    assert not list(tmp_path.rglob("*.dem"))
