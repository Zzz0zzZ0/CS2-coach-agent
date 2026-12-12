"""Build and persist three offline reports from one Demo and a read-only SQLite graph."""
import argparse
import asyncio
import json
from pathlib import Path

from app.core.config import settings
from app.domain.match_models import MatchWebhookPayload
from app.services.analysis_pipeline import AnalysisPipeline
from app.services.analysis_runs import AnalysisRunStore
from app.services.graph_rag_service import GraphRAGClient
from app.services.mode_review import MODES
from app.services.parser_service import TacticalDemoParser


async def check(demo, graph_path, output):
    if not graph_path.is_file():
        raise FileNotFoundError(graph_path)
    output.mkdir(parents=True, exist_ok=False)
    settings.ANALYSIS_RUN_DB = str((output / "runs.sqlite").resolve())
    store = AnalysisRunStore()
    graph = GraphRAGClient(graph_path)
    parsed = TacticalDemoParser(str(demo)).parse_to_dict()
    reports, summary = [], {}
    for mode in MODES:
        payload = MatchWebhookPayload(**parsed, extra_data={"analysis_mode": mode})
        result = await AnalysisPipeline(None, None, graph).analyze(payload)
        review = result.review
        if not review or review["mode"] != mode or result.model_usage:
            raise ValueError(f"Unexpected mode or model invocation in {mode}")
        if result.verification_report["status"] != "pass":
            print(json.dumps(result.verification_report, ensure_ascii=False)[:2000])
            raise ValueError("Review failed verification")
        if reports and (result.metrics != reports[0].metrics or result.current_evidence != reports[0].current_evidence):
            raise ValueError("Mode changed current facts")
        reports.append(result)
        if not store.start(mode, {"source": "demo", "analysis_mode": mode, "demo_sha256": parsed["demo_sha256"]}):
            raise ValueError("Non-empty test history")
        store.save_input(mode, payload.model_dump())
        store.finish(mode, result={"status": "success", "analysis": result.model_dump()})
        if store.get(mode)["result"]["analysis"]["review"] != review:
            raise ValueError("Saved review changed")
        summary[mode] = dict(rounds=result.metrics.rounds_total, items=len(review["items"]),
                             history_sources=len(review["history_sources"]),
                             history_status=review.get("history_status"), verified=True)
        if mode == "tactical_comparison":
            summary[mode]["groups"] = [[item["team"], item["side"], item["current"]["known"],
                                         item["history"]["known"], item["delta_pp"]] for item in review["items"]]
        print(mode, summary[mode], flush=True)
    if len({r.analyst_report for r in reports}) != len(MODES):
        raise ValueError("Mode-specific reports missing")
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--graph", dest="graph_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(check(**vars(parser.parse_args())))
