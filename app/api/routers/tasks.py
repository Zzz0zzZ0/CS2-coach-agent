import hashlib
import json
import sqlite3
import uuid
import time
from app.core.config import settings
from fastapi import APIRouter, HTTPException, Query, Request
from celery.result import AsyncResult
from app.core.celery_app import celery_app, publish_rejected
from app.services.analysis_runs import AnalysisRunStore
from app.services.opening_comparison import RULES, VERSION, unique_rounds
from app.services.opening_index import query_index
from app.domain.match_models import MatchWebhookPayload
from app.services.tasks import process_webhook_match_task
from app.services.followup_service import answer_question, QuestionKind, QuestionUnavailable, SourceDetail

router = APIRouter()


@router.post("/{task_id}/retry", status_code=202)
def retry_failed_analysis(task_id: str):
    store = AnalysisRunStore()
    child = uuid.uuid4().hex
    try:
        original = store.read_input(task_id)
        if not original:
            raise HTTPException(404, "Unknown task")
        metadata = json.loads(original["metadata"])
        digest = metadata.get("payload_sha256") if isinstance(metadata, dict) else None
        if original["status"] != "FAILURE" or not digest or not original["input_json"]:
            raise HTTPException(409, "Retry requires a failed task with saved input.")
        payload = MatchWebhookPayload.model_validate_json(original["input_json"])
        payload.extra_data.pop("knowledge_approved", None)
        if not store.reserve_retry(child, task_id, digest):
            raise HTTPException(409, "Input changed or retry already submitted. Check history.")
    except ValueError:
        raise HTTPException(409, "Invalid saved input.") from None
    except sqlite3.Error:
        raise HTTPException(503, "Analysis history unavailable") from None

    try:
        process_webhook_match_task.apply_async(args=(payload.model_dump(),), task_id=child, retry=False)
    except Exception as error:
        if publish_rejected(error):
            try:
                if store.acknowledge_upload(child, rejected=True):
                    raise HTTPException(503, "Retry rejected by queue.") from None
            except sqlite3.Error:
                pass
        return {"task_id": child, "status": "DELIVERY_UNKNOWN"}
    try:
        store.acknowledge_upload(child)
    except sqlite3.Error:
        return {"task_id": child, "status": "DELIVERY_UNKNOWN"}
    return {"task_id": child, "status": "QUEUED"}


@router.get("/{task_id}/ct-openings")
def ct_openings(task_id: str, team: str | None = None, condition: str | None = None):
    """Local opt-in. Condition filters detail rows only, never the denominator."""
    if not settings.CT_OPENINGS_ENABLED:
        raise HTTPException(404, "CT openings disabled")
    run = AnalysisRunStore().read_input(task_id)
    if not run or run["status"] != "SUCCESS" or not run["input_json"]:
        raise HTTPException(404, "No completed local input")
    metadata = json.loads(run["metadata"])
    raw = run["input_json"]
    if hashlib.sha256(raw.encode()).hexdigest() != metadata.get("payload_sha256"):
        raise HTTPException(409, "Saved input changed")
    payload = json.loads(raw)
    snapshot = (payload.get("extra_data") or {}).get("ct_openings") or {}
    if metadata.get("source") != "demo" or snapshot.get("version") != VERSION or not snapshot.get("rows"):
        raise HTTPException(404, "Opening observations unavailable")
    try:
        rows = unique_rounds(snapshot["rows"])
        name = payload["map_name"]
        if (any(r["map_name"] != name or r["demo_sha256"] != metadata.get("demo_sha256") for r in rows)
                or [r["real_round"] for r in rows] != [r["round_number"] for r in payload["rounds"]]):
            raise ValueError("Saved round identity mismatch")
    except (KeyError, TypeError, ValueError):
        raise HTTPException(409, "Inconsistent opening records") from None
    teams = sorted({r["team"] for r in rows if r["team"]})
    if condition is not None and condition not in RULES[name]:
        raise HTTPException(422, "Unknown condition for map")
    if team is None:
        return dict(version=VERSION, map_name=name, teams=teams, conditions=RULES[name])
    if team not in teams:
        raise HTTPException(422, "Unknown CT team")
    result = query_index(rows, team, settings.CT_OPENINGS_DB)
    for key in ("current", "history", "peers"):
        if condition:
            result[key]["samples"] = [r for r in result[key]["samples"] if condition in r["hits"]]
    result["detail_condition"] = condition
    result["unassigned_rounds"] = [{"round": r["real_round"], "reasons": r["reasons"]} for r in rows if not r["team"]]
    return result


@router.get("/{task_id}/questions")
def ask_saved_analysis(request: Request, task_id: str, kind: QuestionKind, round_number: int | None = Query(default=None, ge=1),
                       player: str | None = Query(default=None, min_length=1, max_length=100),
                       max_steps: int = Query(default=2, ge=1, le=2), detail: SourceDetail = 'full',
                       expected_payload_sha256: str | None = Query(default=None, pattern=r'^[a-f0-9]{64}$')):
    if set(request.query_params) - {'kind', 'round_number', 'player', 'max_steps', 'detail', 'expected_payload_sha256'}:
        raise HTTPException(status_code=422, detail="Unsupported question parameter")
    try:
        return answer_question(AnalysisRunStore(), task_id, kind, round_number, player, max_steps,
                               detail, expected_payload_sha256)
    except QuestionUnavailable as error:
        raise HTTPException(status_code=error.status_code, detail=str(error)) from None
    except sqlite3.Error:
        raise HTTPException(status_code=503, detail="Analysis history unavailable") from None

def _display_run(run):
    # A late pulse must restore the normal view without re-opening ownership.
    if time.time() - run["updated_at"] > settings.RUN_STALE_SECONDS:
        if run["status"] == "STARTED":
            return {**run, "status": "STALLED"}
        if run["status"] == "QUEUED":
            return {**run, "status": "QUEUE_DELAYED"}
    return run


@router.get("")
def list_analysis_runs(limit: int = Query(default=20, ge=1, le=100)):
    try:
        return {"runs": [_display_run(run) for run in AnalysisRunStore().recent(limit)]}
    except sqlite3.Error:
        raise HTTPException(status_code=503, detail="Analysis history unavailable") from None


@router.get("/{task_id}")
def get_task_status(task_id: str):
    """
    查询 MQ 中的异步任务状态和结果
    """
    try:
        saved = AnalysisRunStore().get(task_id)
    except sqlite3.Error:
        raise HTTPException(status_code=503, detail="Analysis history unavailable") from None
    if saved is not None:
        if settings.CT_OPENINGS_ENABLED and saved["metadata"].get("source") == "demo":
            saved["ct_openings_enabled"] = True
        return _display_run(saved)
    try:
        task_result = AsyncResult(task_id, app=celery_app)
        state = task_result.status
        response = {"task_id": task_id, "status": "UNKNOWN" if state == "PENDING" else state}
        if state == "SUCCESS":
            response["result"] = task_result.result
        elif state == "FAILURE":
            response["error"] = str(task_result.result)
        return response
    except Exception:
        raise HTTPException(503, detail="Task backend unavailable") from None
