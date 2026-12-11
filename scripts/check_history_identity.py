"""Exercise positive and negative controls using local Demos and disposable SQLite only."""
import argparse
import asyncio
import json
from pathlib import Path
import shutil
import tempfile

from app.domain.match_models import MatchWebhookPayload
from app.services.analysis_pipeline import AnalysisPipeline
from app.services.graph_rag_service import GraphRAGClient
from app.services.parser_service import TacticalDemoParser


async def check(current, history, duplicate):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        shutil.copyfile(history, root / ("renamed.dem" if duplicate else history.name))
        graph = GraphRAGClient(root / "audit.sqlite")
        stats = graph.build_from_demo_dir(root)
        payload = MatchWebhookPayload(**TacticalDemoParser(str(current)).parse_to_dict(),
                                      extra_data={"analysis_mode": "tactical_comparison"})
        result = await AnalysisPipeline(None, None, graph).analyze(payload)
        hits = result.retrieval_evidence
        coverage = result.retrieval_trace["task_coverage"]
        if stats["demos"] != 1 or not payload.demo_sha256 or not coverage:
            raise ValueError("Control input or graph unavailable")
        if duplicate:
            if hits or any(coverage.values()):
                raise ValueError("Current Demo leaked into independent history")
        elif not hits or not all(coverage.values()):
            raise ValueError("No independent evidence for one or more tasks")
        for hit in hits:
            metadata = hit["metadata"]
            hashes = metadata.get("member_hashes") or [metadata.get("demo_sha256")]
            if not all(hashes) or payload.demo_sha256 in hashes or not metadata.get("dataset_version"):
                raise ValueError("Missing or self-referential source provenance")
        return dict(current=current.name, history=history.name, duplicate=duplicate,
                    hits=len(hits), coverage=coverage, graph=stats)


async def main(demos):
    def unique(pattern):
        path, = demos.rglob(pattern)
        return path

    dust = unique("*2396595_map1.dem")
    print(json.dumps(await check(dust, dust, True)), flush=True)
    print(json.dumps(await check(unique("2398722__de_mirage.dem"), unique("*2396950_map2.dem"), False)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    asyncio.run(main(parser.parse_args().demos))
