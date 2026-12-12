"""Run from the repo root with python -m scripts.check_worker_delivery FILE.dem."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True, timeout=60).strip()


def wait_for(read, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = read()
        if value:
            return value
        time.sleep(0.25)
    raise TimeoutError("Worker smoke check timed out")


def check(demo, work, port):
    root = Path(__file__).resolve().parents[1]
    os.environ.update(
        PYTHONPATH=str(root), PYTHON_DOTENV_DISABLED="1", PYTHONUTF8="1",
        CELERY_BROKER_URL=f"redis://127.0.0.1:{port}/0",
        CELERY_RESULT_BACKEND=f"redis://127.0.0.1:{port}/1",
        ANALYSIS_RUN_DB=str(work / "runs.sqlite"), GRAPH_DB_PATH=str(work / "missing.sqlite"),
        DASHSCOPE_API_KEY="", DASHSCOPE_KEY_FILE=str(work / "no-key"), EMBEDDING_BACKEND="dashscope",
        MILVUS_URI="http://127.0.0.1:1", AUTO_INGEST_ENABLED="false", RAYON_NUM_THREADS="4", RUN_STALE_SECONDS="60",
    )
    # Import only after isolating all settings. The API and worker share the staging directory.
    from fastapi.testclient import TestClient
    from redis import Redis
    from app.main import app
    from app.services.tasks import parse_and_analyze_demo_task as task

    backend = Redis(port=port, host="127.0.0.1", db=1)
    wait_for(lambda: backend.ping(), 10)
    from unittest.mock import patch
    from app.services.analysis_runs import AnalysisRunStore
    store = AnalysisRunStore()
    client = TestClient(app)
    publish = task.apply_async

    def lose_reply(**options):
        publish(**options)
        raise TimeoutError()

    # Publish for real and then suppress the reply before the API sees it.
    with patch.object(task, "apply_async", lose_reply):
        uncertain = client.post("/api/upload-demo", files={"file": ("cancel.dem", b"unclaimed")})
    assert uncertain.status_code == 202
    cancelled = uncertain.json()["task_id"]
    assert client.post(f"/api/tasks/{cancelled}/cancel").status_code == 200
    assert not (Path("data") / uncertain.json()["temp_filename"]).exists()
    with demo.open("rb") as stream:
        response = client.post("/api/upload-demo", files={"file": (demo.name, stream)})
    assert response.status_code == 200, response.text
    details = response.json()
    task_id = details["task_id"]
    path = Path("data") / details["temp_filename"]

    def saved():
        return client.get("/api/tasks/" + task_id).json()

    assert saved()["status"] == "QUEUED" and path.exists()
    assert Redis(port=port, host="127.0.0.1").llen("celery") == 2
    started = time.monotonic()
    with open("worker.log", "wb") as log:
        worker = subprocess.Popen(
            [sys.executable, "-m", "celery", "-A", "app.core.celery_app:celery_app", "worker",
             "--pool=solo", "--concurrency=1", "--loglevel=INFO", "--without-gossip",
             "--without-mingle", "--without-heartbeat"],
            stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            def ready():
                if worker.poll() is not None:
                    raise RuntimeError("Worker exited")
                return task.AsyncResult(task_id).ready()

            wait_for(ready)
            first = saved()
            assert first["status"] == "SUCCESS" and not path.exists(), first.get("error")
            assert first["result"]["knowledge_task_id"] is None
            assert not first["result"]["analysis"].get("model_usage")
            rounds = first["result"]["metrics"]["rounds_total"]
            duration = round(time.monotonic() - started, 2)
            key = task.backend.get_key_for_task(task_id)
            assert backend.pexpire(key, 10)
            wait_for(lambda: not backend.exists(key))
            assert saved() == first
            task.apply_async(args=(str(path), demo.name), kwargs={"auto_delete": True}, task_id=task_id)
            wait_for(ready)
            assert task.AsyncResult(task_id).successful() and saved() == first
            assert store.get(cancelled)["status"] == "CANCELLED" and not store.get(cancelled)["events"]
            # Simulate a post-parse failure without modifying the completed report.
            assert store.start("failed-snapshot", {"source": "payload"})
            store.save_input("failed-snapshot", json.loads(store.read_input(task_id)["input_json"]))
            store.finish("failed-snapshot", error="InjectedFailure")
            retry = client.post("/api/tasks/failed-snapshot/retry")
            assert retry.status_code == 202
            child = retry.json()["task_id"]
            wait_for(lambda: task.AsyncResult(child).ready())
            recovered = store.get(child)
            assert recovered["metadata"]["retry_of"] == "failed-snapshot"
            assert recovered["status"] == "SUCCESS" and recovered["result"]["metrics"] == first["result"]["metrics"]
            assert store.get("failed-snapshot")["status"] == "FAILURE"
            assert client.post("/api/tasks/failed-snapshot/retry").status_code == 409
            # Interrupt only our own solo worker, while it is parsing a second upload.
            with demo.open("rb") as stream:
                second = client.post("/api/upload-demo", files={"file": (demo.name, stream)}).json()
            second_path = Path("data") / second["temp_filename"]
            second_id = second["task_id"]
            wait_for(lambda: store.get(second_id)["status"] == "STARTED", timeout=15)
            worker.terminate()
            worker.wait(timeout=15)
            assert second_path.exists() and store.get(second_id)["status"] == "STARTED"
            assert not store.start(second_id, {})  # No second owner, even after heartbeat loss.
            time.sleep(61)
            assert client.get("/api/tasks/" + second_id).json()["status"] == "STALLED"
            assert saved() == first
            print(json.dumps(dict(demo=demo.name, rounds=rounds, seconds=duration, queued=True, stalled=True,
                                  retry=True, cancelled_late_delivery=True,
                                  cleanup=True, expired_result_recovered=True, duplicate_reused=True)))
        except Exception:
            print(Path("worker.log").read_text("utf-8", errors="replace")[-2000:], file=sys.stderr)
            raise
        finally:
            worker.terminate()
            worker.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    args = parser.parse_args()
    demo = args.demo.resolve(strict=True)
    if demo.suffix.lower() != ".dem" or not demo.is_file():
        parser.error("Expected a .dem file")
    container = docker("run", "--rm", "-d", "--pull=never", "-p", "127.0.0.1::6379",
                       "redis:latest", "redis-server", "--appendonly", "no")
    try:
        port = int(docker("port", container, "6379/tcp").rsplit(":", 1)[1])
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                check(demo, Path(directory), port)
            finally:
                os.chdir(original)
    finally:
        # Collect Celery result handles while their Redis subscriptions are still reachable.
        gc.collect()
        docker("stop", container)


if __name__ == "__main__":
    main()
