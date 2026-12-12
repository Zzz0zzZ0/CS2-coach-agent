"""Local analysis history. Reading a run never executes it or contacts Redis/LLMs."""
import hashlib
import json
import logging
import sqlite3
import subprocess
import time
from contextlib import closing, contextmanager
from threading import Event, Thread
from pathlib import Path

from app.core.config import settings


class RunAlreadyStarted(RuntimeError):
    pass


class AnalysisRunStore:
    def __init__(self):
        self.path = (Path(__file__).resolve().parents[2] / settings.ANALYSIS_RUN_DB).resolve()

    def reserve_upload(self, task_id, metadata):
        return self._insert(task_id, metadata, "DELIVERY_UNKNOWN")

    def reserve_retry(self, task_id, parent, digest):
        return self._insert(task_id, {"source": "payload", "retry_of": parent},
                            "DELIVERY_UNKNOWN", expected_digest=digest)

    def cancel_unclaimed(self, task_id):
        """Commit a tombstone before any cleanup. The worker claims the same row."""
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("""UPDATE runs SET status='CANCELLED',updated_at=?
                          WHERE id=? AND status IN ('QUEUED','DELIVERY_UNKNOWN')
                          AND (json_extract(metadata,'$.staged_name') IS NOT NULL
                               OR json_extract(metadata,'$.retry_of') IS NOT NULL)""",
                       (time.time(), task_id))
            row = db.execute("SELECT metadata FROM runs WHERE id=? AND status='CANCELLED'",
                             (task_id,)).fetchone()
            return json.loads(row[0]) if row else None

    def acknowledge_upload(self, task_id, *, rejected=False):
        # A fast worker may already have claimed or completed this task.
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            return db.execute("""UPDATE runs SET status=?, error=?, updated_at=?
                WHERE id=? AND status='DELIVERY_UNKNOWN'""",
                ("FAILURE" if rejected else "QUEUED", "PublishRejected" if rejected else None,
                 time.time(), task_id)).rowcount == 1

    def start(self, task_id, metadata):
        return self._insert(task_id, metadata, "STARTED")

    def _insert(self, task_id, metadata, status, expected_digest=None):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            version = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                cwd=Path(__file__).resolve().parents[2], text=True, timeout=2).strip()
        except (OSError, subprocess.SubprocessError):
            version = 'unknown'
        now = time.time()
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute('''CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, status TEXT,
                created_at REAL, updated_at REAL, code_commit TEXT, metadata TEXT,
                input_json TEXT, result_json TEXT, error TEXT)''')
            db.execute('''CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY,
                run_id TEXT, event_json TEXT)''')
            db.execute('CREATE INDEX IF NOT EXISTS events_by_run ON events(run_id, seq)')
            if expected_digest is not None:
                # Serialize check + reservation across concurrent API requests.
                db.execute("BEGIN IMMEDIATE")
                parent = metadata["retry_of"]
                row = db.execute("SELECT input_json FROM runs WHERE id=? AND status='FAILURE'",
                                 (parent,)).fetchone()
                if not row or not row[0] or hashlib.sha256(row[0].encode()).hexdigest() != expected_digest:
                    return False
                if db.execute("""SELECT 1 FROM runs WHERE json_extract(metadata,'$.retry_of')=?
                               AND status <> 'CANCELLED' AND error IS NOT 'PublishRejected' LIMIT 1""", (parent,)).fetchone():
                    return False
            inserted = db.execute('INSERT OR IGNORE INTO runs VALUES (?,?,?,?,?,?,NULL,NULL,NULL)',
                (task_id, status, now, now, version, json.dumps(metadata))).rowcount == 1
            if inserted or status != "STARTED":
                return inserted
            return db.execute("""UPDATE runs SET status='STARTED', updated_at=?, code_commit=?, metadata=json_patch(metadata, ?)
                WHERE id=? AND status IN ('QUEUED', 'DELIVERY_UNKNOWN')""",
                (now, version, json.dumps(metadata), task_id)).rowcount == 1

    def touch(self, task_id):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            return db.execute("UPDATE runs SET updated_at=? WHERE id=? AND status='STARTED'",
                              (time.time(), task_id)).rowcount == 1

    @contextmanager
    def heartbeat(self, task_id, interval=15):
        stop = Event()

        def pulse():
            while not stop.wait(interval):
                try:
                    if not self.touch(task_id):
                        return
                except sqlite3.Error:
                    logging.getLogger(__name__).exception("Worker heartbeat failed for %s", task_id)

        thread = Thread(target=pulse, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=6)

    def set_metadata(self, task_id, values):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            row = db.execute('SELECT metadata FROM runs WHERE id=?', (task_id,)).fetchone()
            metadata = {**json.loads(row[0]), **values}
            db.execute('UPDATE runs SET metadata=?,updated_at=? WHERE id=?',
                       (json.dumps(metadata), time.time(), task_id))

    def save_input(self, task_id, payload):
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            row = db.execute('SELECT metadata FROM runs WHERE id=?', (task_id,)).fetchone()
            metadata = json.loads(row[0])
            metadata.update({"match_id": payload.get("match_id"), "map": payload.get("map_name")})
            if metadata.get("source") == "demo" and metadata.get("demo_sha256"):
                metadata["parser_version"] = payload.get("extra_data", {}).get("parser_version", "unversioned")
                previous = db.execute("""
                    SELECT id FROM runs WHERE status='SUCCESS' AND id<>?
                    AND json_extract(metadata,'$.demo_sha256')=?
                    ORDER BY created_at DESC LIMIT 1
                """, (task_id, metadata["demo_sha256"])).fetchone()
                if previous:
                    metadata["previous_task_id"] = previous[0]
            metadata['payload_sha256'] = hashlib.sha256(encoded.encode()).hexdigest()
            db.execute('UPDATE runs SET input_json=?, metadata=?, updated_at=? WHERE id=?',
                (encoded, json.dumps(metadata), time.time(), task_id))

    def event(self, task_id, event):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute('INSERT INTO events(run_id,event_json) VALUES (?,?)',
                (task_id, json.dumps(event, ensure_ascii=False)))
            db.execute('UPDATE runs SET updated_at=? WHERE id=?', (time.time(), task_id))

    def finish(self, task_id, result=None, error=None):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute('UPDATE runs SET status=?,result_json=?,error=?,updated_at=? WHERE id=?',
                ('FAILURE' if error else 'SUCCESS', json.dumps(result, ensure_ascii=False) if result is not None else None,
                 error, time.time(), task_id))

    def get(self, task_id):
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
            row = db.execute('SELECT id,status,created_at,updated_at,code_commit,metadata,result_json,error FROM runs WHERE id=?',
                             (task_id,)).fetchone()
            if row is None:
                return None
            events = [json.loads(r[0]) for r in db.execute(
                'SELECT event_json FROM events WHERE run_id=? ORDER BY seq', (task_id,))]
        result = dict(zip(('task_id','status','created_at','updated_at','code_commit','metadata','result','error'), row))
        result['metadata'] = json.loads(result['metadata'])
        result['result'] = json.loads(result['result']) if result['result'] else None
        result['events'] = events
        result['storage'] = 'local'
        return result

    def recent(self, limit=20):
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
            rows = db.execute('SELECT id,status,created_at,updated_at,metadata FROM runs ORDER BY created_at DESC LIMIT ?',
                              (limit,)).fetchall()
        return [dict(task_id=r[0], status=r[1], created_at=r[2], updated_at=r[3], metadata=json.loads(r[4])) for r in rows]

    def read_input(self, task_id):
        """Internal snapshot read for bounded questions; never exposed as raw HTTP JSON."""
        if not self.path.exists():
            return None
        with closing(sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
            row = db.execute('SELECT status,code_commit,metadata,input_json FROM runs WHERE id=?',
                             (task_id,)).fetchone()
        return dict(zip(('status', 'code_commit', 'metadata', 'input_json'), row)) if row else None
