import hashlib
import logging
import re
import sqlite3
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.core.celery_app import publish_rejected
from app.core.config import settings
from app.services.analysis_runs import AnalysisRunStore
from app.services.tasks import parse_and_analyze_demo_task

logger = logging.getLogger(__name__)
router = APIRouter()


def _discard(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove staged Demo %s", path.name)


def _stage(file, path):
    limit = settings.MAX_DEMO_BYTES
    if file.size is not None and file.size > limit:
        raise HTTPException(413, "Demo exceeds upload limit.")
    created = False
    try:
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as target:
            created = True
            total = 0
            digest = hashlib.sha256()
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, "Demo exceeds upload limit.")
                target.write(chunk)
                digest.update(chunk)
        return digest.hexdigest()
    except Exception:
        if created:
            _discard(path)
        raise


@router.post("/upload-demo")
def upload_and_analyze_demo(
    file: UploadFile = File(...),
    analysis_mode: str = Form(default="demo_forensic"),
):
    """FastAPI runs synchronous file and queue I/O in its thread pool."""
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".dem"):
        raise HTTPException(400, "Only .dem files are allowed.")

    task_id = uuid.uuid4().hex
    stem = re.sub(r"[^\w-]", "_", filename[:-4])[-64:]
    name = f"{task_id}_{stem}.dem"
    path = Path("data") / name
    try:
        digest = _stage(file, path)
    except OSError:
        raise HTTPException(500, "Failed to save demo file.") from None

    store = AnalysisRunStore()
    try:
        if not store.reserve_upload(task_id, {"source": "demo", "filename": filename,
                                              "staged_name": name, "staged_sha256": digest,
                                              "analysis_mode": analysis_mode}):
            raise HTTPException(409, "Task already exists.")
    except Exception as error:
        _discard(path)
        if isinstance(error, HTTPException):
            raise
        raise HTTPException(503, "Analysis history unavailable.") from None

    response = {"task_id": task_id, "temp_filename": name}
    try:
        parse_and_analyze_demo_task.apply_async(
            args=(str(path), filename),
            kwargs={"auto_delete": True, "analysis_mode": analysis_mode},
            task_id=task_id, retry=False,
        )
    except Exception as error:
        logger.warning("Upload %s publish error: %s", task_id, type(error).__name__)
        if publish_rejected(error):
            try:
                rejected = store.acknowledge_upload(task_id, rejected=True)
            except sqlite3.Error:
                rejected = False
            if rejected:
                _discard(path)
                raise HTTPException(503, "Demo could not be queued.") from None
        # A lost reply can also mean that the worker already owns the file.
        return JSONResponse({**response, "status": "delivery_unknown",
                             "message": "Check task status before resubmitting."}, status_code=202)

    try:
        store.acknowledge_upload(task_id)
    except sqlite3.Error:
        logger.exception("Failed to record queue acknowledgement for %s", task_id)
    return {**response, "status": "processing_in_mq", "message": "Demo submitted."}


@router.post("/tasks/{task_id}/cancel")
def cancel_unclaimed_upload(task_id: str):
    store = AnalysisRunStore()
    try:
        metadata = store.cancel_unclaimed(task_id)
        if metadata is None:
            raise HTTPException(409, "Task already claimed or not cancellable. Refresh task status.")
        name = metadata.get("staged_name")
        if name and not metadata.get("cleanup_complete"):
            if not re.fullmatch(r"[0-9a-f]{32}", task_id) or not re.fullmatch(task_id + r"_[\w-]{0,64}\.dem", name):
                raise HTTPException(409, "Cancelled. Cannot verify staged filename.")
            path = Path("data") / name
            try:
                if path.is_symlink():
                    raise HTTPException(409, "Cancelled. Not removing a link.")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != metadata.get("staged_sha256"):
                        raise HTTPException(409, "Cancelled. File changed and was retained.")
                path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                raise HTTPException(503, "Cancelled. Retry cleanup when file is accessible.") from None
            store.set_metadata(task_id, {"cleanup_complete": True})
        return store.get(task_id)
    except sqlite3.Error:
        raise HTTPException(503, "Analysis history unavailable.") from None
