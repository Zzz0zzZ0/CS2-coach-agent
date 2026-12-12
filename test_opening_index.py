import json
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.core.config import settings
from app.main import app
from app.services.analysis_runs import AnalysisRunStore
from app.services.opening_index import build_index, query_index
from app.services.opening_comparison import VERSION
from test_opening_comparison import sample


def test_index_cross_check_and_missing_or_damaged_db(tmp_path):
    path = tmp_path / "library.sqlite"
    current = [sample(1)]
    result = query_index(current, "alpha", path)
    assert result["current"]["rounds"] == 1 and result["library_status"] == "unavailable"
    assert not path.exists()
    rows = current + [sample(2), sample(2), sample(3, team="beta"), sample(4, map_name="de_mirage")]
    build_index(rows, path)
    with pytest.raises(FileExistsError):
        build_index(rows, path)
    result = query_index(current, "alpha", path)
    assert result["history"]["matches"] == result["peers"]["rounds"] == 1
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM openings WHERE team='beta'")
    result = query_index(current, "alpha", path)
    assert result["library_status"] == "invalid" and result["history"]["rounds"] == 0


def test_saved_opening_endpoint_is_opt_in_and_checks_input(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ANALYSIS_RUN_DB", str(tmp_path / "tasks.sqlite"))
    monkeypatch.setattr(settings, "CT_OPENINGS_DB", "")
    monkeypatch.setattr(settings, "CT_OPENINGS_ENABLED", False)
    store = AnalysisRunStore()
    row = sample(1)
    digest = row["demo_sha256"]
    store.start("one", {"source": "demo", "demo_sha256": digest})
    payload = dict(match_id="1", map_name="de_inferno", rounds=[dict(round_number=1)],
                   extra_data=dict(demo_sha256=digest, ct_openings={"version": VERSION, "rows": [row]}))
    store.save_input("one", payload)
    store.finish("one", result={})
    client = TestClient(app)
    url = "/api/tasks/one/ct-openings"
    assert client.get(url).status_code == 404
    monkeypatch.setattr(settings, "CT_OPENINGS_ENABLED", True)
    assert client.get(url).json()["teams"] == ["alpha"]
    assert client.get(url + "?team=beta").status_code == 422
    assert client.get(url + "?team=alpha&condition=Connector").status_code == 422
    response = client.get(url + "?team=alpha&condition=Arch").json()
    assert response["current"]["rounds"] == 1 and response["current"]["samples"][0]["alive"] == 1
    assert response["library_status"] == "unavailable"
    assert client.get(url + "?team=alpha&condition=Banana").json()["current"]["samples"] == []
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE runs SET input_json=?", (json.dumps({}),))
    assert client.get(url).status_code == 409


def test_renamed_upload_without_a_known_series_keeps_only_current(tmp_path):
    path = tmp_path / "library.sqlite"
    build_index([sample(2)], path)
    current = sample(1)
    current["match_id"] = current["demo_sha256"]
    result = query_index([current], "alpha", path)
    assert result["library_status"] == "identity_missing"
    assert result["history"]["rounds"] == 0 and result["current"]["rounds"] == 1


def test_local_observation_excludes_wrong_clock_or_roster():
    from app.services.opening_observation import local_round
    from test_product_openings import synthetic_round

    _, row, *_ = synthetic_round()
    row["clock"]["reasons"] = []
    args = row, "de_mirage", "1", sample(1)["demo_sha256"], "100"
    assert local_round(*args)["eligible"]
    row["players"][2]["team_clan_name"] = "unknown"
    assert local_round(*args)["reasons"] == ["team_or_side"]
    row["clock"] = {"passed": False, "reasons": ["pause_in_opening"]}
    assert local_round(*args)["reasons"] == ["pause_in_opening"]
