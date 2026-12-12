"""Exercise a process restart, a candidate index switch and rollback, using private history."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def run_profile():
    from app.core import providers
    from app.core.config import settings
    from app.domain.match_models import MatchWebhookPayload
    from app.services.tasks import _run_match_analysis
    from app.services.analysis_runs import AnalysisRunStore
    from app.services.parser_service import TacticalDemoParser

    task = os.environ["CHECK_PHASE"]
    store = AnalysisRunStore()
    first = store.get("before")
    if task == "before":
        parsed = TacticalDemoParser(os.environ["CHECK_DEMO"]).parse_to_dict()
        payload = MatchWebhookPayload(**parsed, extra_data={"analysis_mode": "tactical_comparison"})
    else:
        payload = MatchWebhookPayload.model_validate_json(store.read_input("before")["input_json"])
        if json.loads(Path("before.json").read_text("utf-8")) != first:
            raise ValueError("Stored report changed")
    started = time.monotonic()
    if not providers.get_graph_client().available() or not providers.get_kb_client():
        raise ValueError("Missing history provider")
    result = _run_match_analysis(payload, task)
    analysis = result["analysis"]
    hits = analysis["retrieval_evidence"]
    trace = analysis["retrieval_trace"]
    if (not hits or not trace["graph_evidence_count"] or not any(t["milvus_count"] for t in trace["task_results"])
            or result["knowledge_task_id"] or analysis.get("model_usage")):
        raise ValueError(f"Incomplete isolated test: {trace['warnings']}")
    for hit in hits:
        meta = hit["metadata"]
        hashes = meta.get("member_hashes") or [meta.get("demo_sha256")]
        if (meta.get("dataset_version") != settings.HISTORY_DATASET_VERSION or not all(hashes)
                or payload.demo_sha256 in hashes):
            raise ValueError("Overlapping or incorrectly versioned history")
    if result["status"] != "success":
        raise ValueError("Local verification failed")
    if first and first["result"]["metrics"] != result["metrics"]:
        raise ValueError("Current-match metrics changed")
    if task == "rollback":
        initial = first["result"]["analysis"]["retrieval_evidence"]
        if {h["source_id"] for h in initial} != {h["source_id"] for h in hits}:
            raise ValueError("Rollback changed source set")
    Path(task + ".json").write_text(json.dumps(store.get(task), ensure_ascii=False), encoding="utf-8")
    print(json.dumps(dict(phase=task, collection=settings.MILVUS_COLLECTION, hits=len(hits),
                          graph=trace["graph_evidence_count"], rounds=result["metrics"]["rounds_total"],
                          quality=result["status"], seconds=round(time.monotonic()-started, 3))), flush=True)


def switch(args):
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", args.uri):
        raise ValueError("Use an isolated local Milvus server")
    work = args.output.resolve()
    work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]), PYTHON_DOTENV_DISABLED="1",
               CHECK_DEMO=str(args.demo.resolve(strict=True)), ANALYSIS_RUN_DB=str(work / "runs.sqlite"),
               DASHSCOPE_API_KEY="", DASHSCOPE_KEY_FILE=str(work / "no-key"), AUTO_INGEST_ENABLED="false",
               MILVUS_TOKEN="", MILVUS_URI=args.uri, EMBEDDING_BACKEND="fastembed", RAG_HYBRID_ENABLED="true",
               LLM_AUXILIARY_CALLS_ENABLED="false")
    for phase, manifest in [("before", args.before), ("candidate", args.candidate), ("rollback", args.before)]:
        config = json.loads(manifest.read_text("utf-8"))
        graph = manifest.resolve().with_name("history.sqlite")
        if phase == "candidate":
            with graph.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != config["files"]["history.sqlite"]:
                    raise ValueError("Graph changed after staging")
        env.update(CHECK_PHASE=phase, GRAPH_DB_PATH=str(graph), MILVUS_COLLECTION=config["collection"],
                   HISTORY_DATASET_VERSION=config["dataset_version"])
        subprocess.run([sys.executable, "-X", "utf8", "-c",
                        "from scripts.check_history_switch import run_profile; run_profile()"],
                       cwd=work, env=env, timeout=240, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", type=Path, required=True)
    cli.add_argument("--candidate", type=Path, required=True)
    cli.add_argument("--demo", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--uri", required=True)
    switch(cli.parse_args())
