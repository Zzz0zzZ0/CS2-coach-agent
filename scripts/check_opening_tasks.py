"""Offline Worker and API smoke check, with local input and all providers disabled."""
import argparse
from contextlib import chdir
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.services import tasks
from app.services.analysis_runs import AnalysisRunStore
from app.services.opening_comparison import compare_openings
from scripts.capture_opening_checks import sha256
from scripts.check_opening_counts import load_alignment


def main(folder, index, output, demos):
    rows, _ = load_alignment(folder)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings.CT_OPENINGS_DB = str(index.resolve(strict=True))
    settings.CT_OPENINGS_ENABLED = True
    settings.AUTO_INGEST_ENABLED = False
    settings.ANALYSIS_RUN_DB = str(output / "runs.sqlite")
    store = AnalysisRunStore()
    client = TestClient(app)
    for demo in demos:
        digest = sha256(demo)
        expected = [r for r in rows if r["demo_sha256"] == digest]
        if not expected:
            raise ValueError(f"Demo not in alignment: {demo.name}")
        uid = expected[0]["map_uid"]
        worker = SimpleNamespace(request=SimpleNamespace(id=uid))
        store.start(uid, {"source": "demo", "filename": demo.name})
        path = demo.resolve()
        with (chdir(output), patch.object(tasks, "get_llm", return_value=None),
              patch.object(tasks, "get_kb_client", return_value=None),
              patch.object(tasks, "get_graph_client", return_value=None)):
            tasks._parse_owned_demo(worker, store, str(path), demo.name, False, False, "tactical_comparison")
        actual = json.loads(store.read_input(uid)["input_json"])["extra_data"]["ct_openings"]["rows"]
        if actual != expected:
            raise ValueError(f"Native observations differ from D1: {uid}")
        url = f"/api/tasks/{uid}/ct-openings"
        teams = client.get(url).raise_for_status().json()["teams"]
        if set(teams) != {r["team"] for r in expected}:
            raise ValueError(f"Team choice differs from D1: {uid}")
        for team in teams:
            report = client.get(url, params={"team": team}).raise_for_status().json()
            truth = compare_openings(expected, rows, team)
            if report["library_status"] != "available" or any(report[k] != v for k, v in truth.items()):
                raise ValueError(f"API disagrees with D1: {uid} {team}")
            with patch.object(settings, "CT_OPENINGS_DB", ""):
                fallback = client.get(url, params={"team": team}).raise_for_status().json()
            if fallback["current"] != truth["current"] or fallback["history"]["rounds"]:
                raise ValueError(f"Failed to preserve current facts: {uid} {team}")
        print(uid, len(expected), teams, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "index", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("demos", type=Path, nargs="+")
    main(**vars(parser.parse_args()))
