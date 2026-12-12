"""Stage an isolated SQLite + Milvus pair for the locked V1.1 corpus."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from contextlib import closing


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(args):
    from app.services.graph_rag_service import GraphRAGClient
    from app.services.round_windows import PARSER_VERSION
    from scripts.audit_round_windows import audit
    from scripts.seed_knowledge import documents_from_matches

    with args.baseline.open(encoding="utf-8-sig") as stream:
        records = list(csv.DictReader(stream))
    expected = {row["sha256"]: row for row in records}
    if not records or len(records) != len(expected):
        raise ValueError("Invalid baseline")
    args.output.mkdir(parents=True, exist_ok=False)
    seen, batches = set(), set()
    docs = args.output / "documents.jsonl"
    graph = GraphRAGClient(args.output / "history.sqlite")

    def capture(path, parsed):
        digest, batch = parsed["demo_sha256"], parsed["dataset_version"]
        record = expected[digest]
        if (parsed["parser_version"] != PARSER_VERSION or parsed["map_name"] != record["map"]
                or len(parsed["rounds"]) != int(record["rounds"])):
            raise ValueError(f"Unexpected parse for {path.name}")
        if args.before:
            old = json.loads((args.before / f"{digest}.json").read_text("utf-8"))
            comparison = audit(old["original"], old["starts"], parsed["rounds"])
            if (old["sha256"] != digest or comparison["issues"]
                    or comparison["score_before"] != comparison["score_after"]
                    or any(int(record[k]) != v for k, v in comparison["counts"].items())):
                raise ValueError(f"Regression in {path.name}")
        documents = documents_from_matches([(path, digest, batch, parsed)])
        with docs.open("a", encoding="utf-8") as stream:
            for doc in documents:
                print(json.dumps(dict(page_content=doc.page_content, metadata=doc.metadata),
                                 ensure_ascii=False, allow_nan=False), file=stream)
        seen.add(digest)
        batches.add(batch)
        print(len(seen), path.name, flush=True)

    graph.build_from_demo_dir(args.demos, recursive=True, on_parsed=capture)
    if seen != set(expected) or len(batches) != 1 or len(list(args.demos.rglob("*.dem"))) != len(expected):
        raise ValueError("Incomplete or duplicate inputs")
    counts = {digest: int(r["rounds"]) for digest, r in expected.items()}
    with closing(sqlite3.connect(graph.db_path)) as db:
        actual = dict(db.execute("""SELECT json_extract(properties,'$.demo_sha256'),COUNT(*)
                                    FROM nodes WHERE node_type='round' GROUP BY 1"""))
    if actual != counts:
        raise ValueError("Round identities collided in graph")
    result = dict(dataset_version=batches.pop(), parser_version=PARSER_VERSION, rounds=counts,
                  graph=graph.stats(), compared=bool(args.before), baseline=sha(args.baseline),
                  files={p.name: sha(p) for p in (docs, graph.db_path)})
    (args.output / "local.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def publish_candidate(args, receipt):
    from langchain_core.documents import Document
    from pymilvus import MilvusClient
    from scripts.seed_knowledge import seed_milvus_db
    from app.services.round_windows import PARSER_VERSION

    if receipt["parser_version"] != PARSER_VERSION or receipt["baseline"] != sha(args.baseline):
        raise ValueError("Stale local build")
    for name in ("documents.jsonl", "history.sqlite"):
        if sha(args.output / name) != receipt["files"][name]:
            raise ValueError("Local index changed")
    documents = [Document(**json.loads(line)) for line in
                 (args.output / "documents.jsonl").read_text("utf-8").splitlines()]
    client = MilvusClient(uri=args.uri, timeout=10)
    if client.has_collection(args.collection):
        raise ValueError("Never replace an existing collection")
    seed_milvus_db(documents, collection_name=args.collection)
    fields = ["demo_sha256", "dataset_version", "parser_version", "round_number", "tactic_type", "map"]
    rows = client.query(args.collection, filter="", output_fields=fields, limit=16384, consistency_level="Strong")
    def identities(items):
        return Counter(tuple(row[k] for k in fields) for row in items)
    if identities(rows) != identities(doc.metadata for doc in documents):
        raise ValueError("Staged vector identities changed")
    result = dict(receipt, collection=args.collection, rows=len(rows))
    with (args.output / f"{args.collection}.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "rounds"}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--demos", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, default=Path("docs/product_v2/baseline_20261212.csv"))
    cli.add_argument("--before", type=Path)
    cli.add_argument("--uri", required=True)
    cli.add_argument("--collection", required=True)
    cli.add_argument("--reuse-local", action="store_true")
    args = cli.parse_args()
    if not re.fullmatch(r"cs2_stage_[a-zA-Z0-9_]+", args.collection):
        cli.error("Choose a fresh cs2_stage_ collection")
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", args.uri):
        cli.error("Specify a local isolated Milvus server")
    os.environ.update(PYTHON_DOTENV_DISABLED="1", MILVUS_URI=args.uri, MILVUS_TOKEN="", EMBEDDING_BACKEND="fastembed")
    receipt = json.loads((args.output / "local.json").read_text("utf-8")) if args.reuse_local else stage(args)
    publish_candidate(args, receipt)
