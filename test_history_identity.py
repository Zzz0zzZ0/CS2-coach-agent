import asyncio

import pytest

from app.agentic.nodes.retrieve_node import create_retrieve_node
from app.services.rag_service import Evidence, RetrievalResult
from app.services.history_identity import independent, indexed_demos


def hit(key, **metadata):
    return Evidence(key, metadata, 1.0, key)


class Index:
    def __init__(self, rows):
        self.rows = rows

    def available(self):
        return True

    async def retrieve(self, query, **kwargs):
        if "task_id" in kwargs:
            return self.rows
        return RetrievalResult(query, query, evidence=self.rows)


@pytest.mark.parametrize("route", ["vector", "graph", "hybrid"])
def test_duplicate_history_cannot_count_toward_coverage_or_survive_retry(route):
    own = "1" * 64
    other = "2" * 64
    rows = [
        hit("copy", match_id="renamed", demo_sha256=own),
        hit("same-series", match_id="2396595", demo_sha256=other),
        hit("unidentified"),
        hit("mixed", context_level="community_summary", member_hashes=[other, own],
            member_matches=["2394204", "2396595"]),
    ]
    state = {"match": {"match_id": "upload_2396595_map1", "extra_data": {"demo_sha256": own}},
             "analysis_plan": [{"id": "opening_duel", "query": "Dust2 opening duel"}],
             "retrieval_retry_tasks": ["opening_duel"], "retrieval_evidence": [rows[0].as_dict()]}
    node = create_retrieve_node(Index(rows) if route != "graph" else None,
                                Index(rows) if route != "vector" else None)
    result = asyncio.run(node(state))
    assert result["retrieval_evidence"] == []
    assert not result["retrieval_trace"]["task_coverage"]["opening_duel"]
    rows.append(hit("other", match_id="2394204", demo_sha256=other))
    result = asyncio.run(node(state))
    assert [e["source_id"] for e in result["retrieval_evidence"]] == ["other"]
    assert result["retrieval_trace"]["task_coverage"]["opening_duel"]


def test_index_identity_deduplicates_copies_and_tracks_input_changes(tmp_path):
    a, b = tmp_path / "one.dem", tmp_path / "copy.dem"
    a.write_bytes(b"sample")
    b.write_bytes(a.read_bytes())
    original, = indexed_demos([a, b])
    renamed, = indexed_demos([b])
    assert original[1:] == renamed[1:]
    b.write_bytes(b"another sample")
    left, right = indexed_demos([a, b])
    assert left[2] == right[2] != original[2]


def test_json_without_hash_excludes_same_match_and_unidentified_history():
    assert not independent({"match_id": "2396595_map2"}, ("2396595", ""))
    assert not independent({}, ("2396595", ""))
    assert independent({"match_id": "2394204"}, ("2396595", ""))


def test_milvus_document_metadata_survives_hybrid_search(tmp_path, monkeypatch):
    from scripts import seed_knowledge
    from app.services.history_identity import SOURCE_FIELDS
    from app.services.rag_service import MilvusHybridSearcher
    from unittest.mock import Mock

    (tmp_path / "match_2394204_map1.dem").write_bytes(b"demo source")
    class Parser:
        def __init__(self, path):
            pass

        def parse_to_dict(self):
            return {"map_name": "de_dust2", "parser_version": "v1", "rounds": [{"round_number": 1}]}

    monkeypatch.setattr(seed_knowledge, "TacticalDemoParser", Parser)
    docs = seed_knowledge._build_documents(tmp_path)
    assert len(docs) == 3
    assert all(all(doc.metadata[field] for field in SOURCE_FIELDS) for doc in docs)
    client, embeddings = Mock(), Mock()
    embeddings.embed_query.return_value = [0.5, 0.1]
    client.hybrid_search.return_value = [[{"entity": {**docs[0].metadata, "text": "summary"}}]]
    search = MilvusHybridSearcher(client, "test", embeddings, fields=SOURCE_FIELDS)
    (hit, _), = search.search("Dust2", None, 1)
    assert set(SOURCE_FIELDS) <= set(client.hybrid_search.call_args.kwargs["output_fields"])
    assert all(hit.metadata[k] == docs[0].metadata[k] for k in SOURCE_FIELDS)
