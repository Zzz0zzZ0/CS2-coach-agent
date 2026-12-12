from itertools import islice

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts.run_ct_v2_fair import CFG, build, grid, indices, thresholds, read, BUDGET


@pytest.mark.parametrize("task,expected", [
    ("three", [108348, 68856, 108381]), ("five", [161749, 139021, 161736])
])
def test_matched_capacity(task, expected):
    models = [build(task, family, 0) for family in CFG["families"]]
    assert [sum(p.numel() for p in m.parameters()) for m in models] == expected
    assert abs(expected[2] / expected[0] - 1) <= CFG["parameter_tolerance"]
    for p, q in zip(models[1].decoder.parameters(), models[2].decoder.parameters(), strict=True):
        assert torch.equal(p, q)


def test_stream():
    for task, n, sizes in [("three", 153, [128]*3), ("five", 35, [16,16,3]*2)]:
        batches = list(islice(indices(task, list(range(n)), 42), len(sizes)))
        assert list(map(len, batches)) == sizes
        rng = np.random.default_rng(42)
        assert np.array_equal(np.concatenate(batches),
                              np.concatenate([rng.permutation(n) for _ in range(3)])[:sum(sizes)])
    assert thresholds("five", 35, False) == (3, 300)
    assert thresholds("three", 153, False) == (100, 3100)


def test_queue():
    jobs = [(task, *row) for task in ("three", "five") for row in grid(task, range(6), False)]
    assert len(set(jobs)) == len(jobs) == read(BUDGET)["planned"] == 270
    assert sum(pct in CFG[task]["time_percent"] for task, _, pct, *_ in jobs) == 162
    assert sum(task == "three" for task, *_ in jobs) == 216


def test_retry_only_transient_permission_errors(monkeypatch):
    from unittest.mock import Mock
    from scripts.continue_ct_v2_fair import retry_write

    monkeypatch.setattr("time.sleep", lambda _: None)
    write = Mock(side_effect=[PermissionError(), None, ValueError()])
    retry_write(write)("status", 1)
    assert write.call_count == 2
    with pytest.raises(ValueError):
        retry_write(write)("status", 2)


def test_validation_minima_are_per_arm():
    from scripts.audit_ct_v2_fair import verify_schedule

    history = [dict(step=i*100, seconds=i, val=0.1 if i in (4, 6, 12) else 0.2,
                    keys=["fixed"] + ["early"]*(i <= 7) + ["timed"]*(i % 2 == 0 and i <= 20))
               for i in range(1, 32)]
    r = dict(task="three", training_windows=500, fixed_steps=3100, time_budget=20,
             fixed_seconds=31, history=history,
             selected={k: dict(step=400, val=.1) for k in ("fixed", "early", "timed")})
    assert verify_schedule(r, 20)["timed"]["step"] == 2000
    r["selected"]["early"]["step"] = 600
    with pytest.raises(ValueError, match="source minimum"):
        verify_schedule(r, 20)
