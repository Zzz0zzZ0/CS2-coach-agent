from types import SimpleNamespace

import pytest

from app.services.parser_service import TacticalDemoParser
from app.services.round_windows import PARSER_VERSION
from scripts.stage_history import publish_candidate, sha, stage


def fixture(tmp_path, monkeypatch):
    folder = tmp_path / "inputs"
    nested = folder / "nested"
    nested.mkdir(parents=True)
    demo = nested / "map.dem"
    demo.write_bytes(b"sample")
    baseline = tmp_path / "baseline.csv"
    baseline.write_text(f"sha256,map,rounds\n{sha(demo)},de_nuke,1\n", encoding="utf-8")
    monkeypatch.setattr(TacticalDemoParser, "__init__", lambda self, path: None)
    monkeypatch.setattr(TacticalDemoParser, "parse_to_dict", lambda self: {
        "parser_version": PARSER_VERSION, "demo_sha256": self.demo_sha256, "map_name": "de_nuke",
        "rounds": [{"round_number": 1, "window_status": "complete", "winner": "CT", "kills": []}],
    })
    return SimpleNamespace(demos=folder, output=tmp_path / "stage", baseline=baseline, before=None)


def test_staging_is_non_overwriting_and_checks_local_files(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    receipt = stage(args)
    assert receipt["graph"]["matches"] == 1
    docs = args.output / "documents.jsonl"
    assert len(docs.read_text("utf-8").splitlines()) == 3
    with pytest.raises(FileExistsError):
        stage(args)
    docs.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Local index changed"):
        publish_candidate(args, receipt)


def test_staging_rejects_duplicate_demo_without_marking_ready(tmp_path, monkeypatch):
    args = fixture(tmp_path, monkeypatch)
    (args.demos / "copy.dem").write_bytes(b"sample")
    with pytest.raises(ValueError, match="duplicate"):
        stage(args)
    assert not (args.output / "local.json").exists()


def test_legacy_seed_cannot_overwrite_rollback_collection(monkeypatch):
    from unittest.mock import Mock
    from scripts import seed_knowledge
    server = Mock()
    server.has_collection.return_value = True
    monkeypatch.setattr(seed_knowledge.settings, "MILVUS_COLLECTION", "candidate")
    monkeypatch.setattr(seed_knowledge, "MilvusClient", lambda **kw: server)
    with pytest.raises(ValueError, match="versioned"):
        seed_knowledge.seed_milvus_db([])
    server.drop_collection.assert_not_called()


def test_pinned_graph_is_preserved(tmp_path, monkeypatch):
    from scripts import build_graph
    path = tmp_path / "graph.sqlite"
    path.write_bytes(b"pinned")
    monkeypatch.setattr(build_graph.settings, "HISTORY_DATASET_VERSION", "a" * 64)
    monkeypatch.setattr(build_graph.settings, "GRAPH_DB_PATH", str(path))
    monkeypatch.setattr("sys.argv", ["build_graph.py"])
    with pytest.raises(SystemExit):
        build_graph.main()
    assert path.read_bytes() == b"pinned"
