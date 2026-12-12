"""Build isolated indexes from the two reference controls; never update an existing index."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time


async def verify(demos, output, collection, build):
    from pymilvus import MilvusClient
    from app.core import providers
    from app.core.config import settings
    from app.services.graph_rag_service import GraphRAGClient
    from app.services.parser_service import TacticalDemoParser
    from app.domain.match_models import MatchWebhookPayload
    from app.services.analysis_pipeline import AnalysisPipeline
    from scripts.seed_knowledge import _build_documents, seed_milvus_db

    def unique(pattern):
        path, = demos.rglob(pattern)
        return path

    dust = unique("*2396595_map1.dem")
    mirage = unique("2398722__de_mirage.dem")
    independent = unique("*2396950_map2.dem")
    client = MilvusClient(uri=settings.MILVUS_URI, timeout=10)
    graph = GraphRAGClient(output / "history.sqlite")
    if build:
        if client.has_collection(collection):
            raise ValueError("Choose a fresh collection")
        output.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            directory = Path(temp)
            shutil.copyfile(dust, directory / "renamed.dem")
            shutil.copyfile(independent, directory / independent.name)
            documents = _build_documents(directory)
            digests = {doc.metadata["demo_sha256"] for doc in documents}
            batches = {doc.metadata["dataset_version"] for doc in documents}
            if len(digests) != 2 or len(batches) != 1:
                raise ValueError("Incomplete vector inputs")
            if graph.build_from_demo_dir(directory)["demos"] != 2:
                raise ValueError("Incomplete graph inputs")
            seed_milvus_db(documents, collection_name=collection)
            manifest = dict(collection=collection, rows=len(documents), digests=sorted(digests),
                            dataset_version=batches.pop(), graph=graph.stats())
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["collection"] != collection or graph.stats() != manifest["graph"]:
        raise ValueError("Graph or collection mismatch")
    rows = client.query(collection, filter="", output_fields=["demo_sha256", "dataset_version"],
                        limit=1000, consistency_level="Strong")
    if (len(rows) != manifest["rows"] or sorted({row["demo_sha256"] for row in rows}) != manifest["digests"]
            or {row["dataset_version"] for row in rows} != {manifest["dataset_version"]}):
        raise ValueError("Index contents changed")
    settings.HISTORY_DATASET_VERSION = manifest["dataset_version"]
    print(json.dumps(manifest), flush=True)
    inputs = []
    for path in (dust, mirage):
        parsed = TacticalDemoParser(str(path)).parse_to_dict()
        inputs.append(MatchWebhookPayload(**parsed, extra_data={"analysis_mode": "tactical_comparison"}))

    kb = providers.get_kb_client()
    if not kb:
        raise RuntimeError("No vector store")
    for route, sidecar in (("vector", None), ("combined", graph)):
        for index, payload in enumerate(inputs):
            started = time.monotonic()
            result = await AnalysisPipeline(None, kb, sidecar).analyze(payload)
            hits = result.retrieval_evidence
            coverage = result.retrieval_trace["task_coverage"]
            warnings = result.retrieval_trace.get("warnings", [])
            print(json.dumps(dict(mode=route, hybrid=settings.RAG_HYBRID_ENABLED, duplicate=index == 0,
                                  hits=len(hits), coverage=coverage, seconds=round(time.monotonic()-started, 3),
                                  warnings=warnings[:3])), flush=True)
            if not coverage or any("failed" in w for w in warnings):
                raise ValueError("Search failed")
            if not index and (hits or any(coverage.values()) or not any("excluded" in w for w in warnings)):
                raise ValueError("Negative control must retrieve and exclude the renamed copy")
            if index and (not hits or not all(coverage.values())):
                raise ValueError("Missing independent history")
            if index and sidecar and not result.retrieval_trace["graph_evidence_count"]:
                raise ValueError("No independent sidecar evidence")
            for hit in hits:
                meta = hit["metadata"]
                hashes = meta.get("member_hashes") or [meta.get("demo_sha256")]
                if (not hashes or not set(hashes).issubset(manifest["digests"]) or payload.demo_sha256 in hashes
                        or meta.get("dataset_version") != manifest["dataset_version"]):
                    raise ValueError("Invalid evidence identity")
    client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--uri", required=True)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--dense-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"cs2_check_[a-zA-Z0-9_]+", args.collection):
        parser.error("Use a disposable cs2_check_ collection")
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", args.uri):
        parser.error("Use an isolated local Milvus server")
    os.environ.update(PYTHON_DOTENV_DISABLED="1", MILVUS_URI=args.uri, MILVUS_TOKEN="",
                      MILVUS_COLLECTION=args.collection, EMBEDDING_BACKEND="fastembed",
                      LLM_AUXILIARY_CALLS_ENABLED="false", RAG_HYBRID_ENABLED=str(not args.dense_only))
    asyncio.run(verify(args.demos, args.output, args.collection, args.build))
