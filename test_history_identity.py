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


def test_staged_collection_cannot_replace_active_index(monkeypatch):
    from unittest.mock import Mock
    from scripts import seed_knowledge as seed
    from app.core import providers
    server = Mock()
    server.has_collection.return_value = True
    server.describe_collection.return_value = {"fields": [{"name": k} for k in ("vector", "sparse")]}
    monkeypatch.setattr(providers.settings, "MILVUS_COLLECTION", "release_a", raising=False)
    monkeypatch.setattr(providers, "_kb_client_instance", None)
    monkeypatch.setattr(providers, "MilvusClient", lambda **kwargs: server)
    monkeypatch.setattr(providers, "get_embeddings", Mock())
    monkeypatch.setattr(seed, "MilvusClient", lambda **kwargs: server)
    monkeypatch.setattr(seed, "get_embeddings", Mock())
    with pytest.raises(ValueError):
        seed.seed_milvus_db([], collection_name="release_a")
    server.drop_collection.assert_not_called()
    assert providers.get_kb_client().hybrid_searcher.collection_name == "release_a"
    server.describe_collection.assert_called_once_with("release_a", timeout=5)


def test_dense_only_uses_native_vector_field_and_keeps_source():
    from unittest.mock import Mock
    from app.services.rag_service import MilvusDenseSearcher
    client, embeddings = Mock(), Mock()
    embeddings.embed_query.return_value = [0.2, 0.5]
    client.search.return_value = [[{"entity": {"text": "sample", "demo_sha256": "b" * 64}, "distance": 0.6}]]
    search = MilvusDenseSearcher(client, "test", embeddings, ["demo_sha256"])
    (doc, score), = search.similarity_search_with_score("Mirage", k=3, expr="map == 'Mirage'")
    assert doc.metadata["demo_sha256"] == "b" * 64 and score == 0.6
    assert client.search.call_args.kwargs["filter"] == "map == 'Mirage'"
    assert client.search.call_args.kwargs["anns_field"] == "vector"
    client.hybrid_search.assert_not_called()


def test_index_switch_cannot_mix_batches_on_retry(monkeypatch):
    from app.core.config import settings
    from app.services.round_windows import PARSER_VERSION
    monkeypatch.setattr(settings, "HISTORY_DATASET_VERSION", "a" * 64, raising=False)
    meta = dict(match_id="other", demo_sha256="2" * 64, parser_version=PARSER_VERSION)
    blocked = hit("old", **meta, dataset_version="b" * 64)
    mixed = [blocked, hit("unversioned", **meta),
             hit("old_parser", **dict(meta, parser_version="legacy"), dataset_version="a" * 64)]
    good = hit("new", **meta, dataset_version="a" * 64)
    state = {"match": {"match_id": "mine", "demo_sha256": "1" * 64},
             "retrieval_evidence": [blocked.as_dict()]}
    result = asyncio.run(create_retrieve_node(Index(mixed), Index([good]))(state))
    assert [item["source_id"] for item in result["retrieval_evidence"]] == ["new"]
    assert "old" not in result["rag_context"]
    assert result["retrieval_trace"]["dataset_version"] == "a" * 64


def test_unpinned_mixed_batches_are_not_merged():
    state = {"match": {"match_id": "mine"}}
    old = hit("a", match_id="old", dataset_version="a")
    new = hit("b", match_id="new", dataset_version="b")
    result = asyncio.run(create_retrieve_node(Index([old]), Index([new]))(state))
    assert not result["retrieval_evidence"]
    assert not any(result["retrieval_trace"]["task_coverage"].values())
    assert "mixed history batches rejected" in result["retrieval_trace"]["warnings"]


def test_retries_keep_prior_graph_counts_and_refill_filtered_slots():
    class Limited(Index):
        async def retrieve(self, query, **kwargs):
            return RetrievalResult(query, query, evidence=self.rows[:kwargs["k"]])

    own = "1" * 64
    other = "2" * 64
    rows = [hit(f"copy-{i}", match_id="alias", demo_sha256=own) for i in range(8)]
    rows.extend(hit(f"valid-{i}", match_id="other", demo_sha256=other) for i in range(7))
    state = {"match": {"match_id": "mine", "demo_sha256": own},
             "analysis_plan": [{"id": "utility", "query": "Mirage utility"}],
             "retrieval_retry_tasks": ["utility"],
             "retrieval_task_results": [{"task_id": "round_flow", "graph_count": 1, "covered": True}],
             "retrieval_evidence": [hit("earlier", match_id="other", demo_sha256=other).as_dict()]}
    result = asyncio.run(create_retrieve_node(Limited(rows))(state))
    assert result["retrieval_trace"]["graph_evidence_count"] == 1
    assert result["retrieval_trace"]["task_coverage"] == {"round_flow": True, "utility": True}
    assert len(result["retrieval_evidence"]) == 5
