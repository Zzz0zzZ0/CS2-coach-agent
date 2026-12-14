"""Synthetic checks for the 55s replication. No experiment files required."""
import json

import numpy as np
import pytest

pytest.importorskip("torch")
from scripts.async_ct import stage55 as stage
from scripts.async_ct import t4_review_v2 as review
from scripts.async_ct.t4_bundle_v2 import notebook, unpack, sha, LABELS


def test_matrix_contract(tmp_path):
    pilot = "f4_m3_aux_only_42"
    notebook("pass", "hash", tmp_path, stage.NETS, pilot, 55)
    cells = json.loads((tmp_path / "belief55_prox_v2.ipynb").read_text())["cells"]
    code = ["".join(c["source"]) for c in cells]
    for c in code:
        compile(c, "notebook", "exec")
    assert '"T4" in torch.cuda.get_device_name()' in code[0]
    assert pilot in code[2] and "remaining 53" in code[2]
    assert stage.NETS == ("m2", "m3_aux_only", "m3")
    assert stage.TREES == ("tok_u3d", "tok_u3d_plus")


def test_review_pairs(monkeypatch, tmp_path):
    import pandas as pd

    monkeypatch.setattr(stage, "DEST", tmp_path)
    monkeypatch.setattr(stage, "prepare", lambda verify_only: None)
    monkeypatch.setattr(review, "import_results", lambda *args: None)

    def collect(folder, models, replay, t):
        assert t == 55 and models == stage.NETS and replay == folder == tmp_path
        return pd.DataFrame({"id": [2, 5]})

    def join(rows, out, cats):
        assert out == stage.FAIR and cats == stage.TREES
        return rows

    def scores(rows, dest, aux, models, pairs):
        assert aux and dest == tmp_path and len(models) == 5
        assert len({frozenset(p) for p in pairs}) == 10
        assert ("m3_aux_only", "m2") in pairs and ("m3", "m3_aux_only") in pairs
        assert ("m3_aux_only", "tok_u3d_plus") in pairs

    monkeypatch.setattr(review, "collect", collect)
    monkeypatch.setattr(stage, "join_cat", join)
    monkeypatch.setattr(stage, "summarize", scores)
    stage.review([])


def test_archive_bounds(tmp_path):
    import io
    import zipfile

    def array(x):
        buf = io.BytesIO()
        np.save(buf, x)
        return buf.getvalue()

    for leaked in (False, True):
        path = tmp_path / f"{leaked}.zip"
        with zipfile.ZipFile(path, "w") as z:
            x = np.zeros((2, 20), dtype="f")
            x[0, 9] = leaked
            z.writestr("tokens.npy", array(x))
            z.writestr("offsets.npy", array(np.arange(3)))
            z.writestr("folds.json", "[]")
            buf = io.BytesIO()
            np.savez(buf, **{k: np.zeros(2) for k in LABELS})
            z.writestr("privileged.npz", buf.getvalue())
        if leaked:
            with pytest.raises(ValueError, match="bad data"):
                unpack(path, sha(path), 2)
        else:
            unpack(path, sha(path), 2)
            with pytest.raises(ValueError, match="bad data"):
                unpack(path, sha(path), 3)
