"""Local checks without private windows, CUDA or training."""
import numpy as np
import pytest

from scripts.audit_ct_v2_p0 import (MODELS, SEEDS, read, verify_components, verify_grid, verify_index)


def test_probe_only_fits_source_and_handles_constants():
    from scripts.summarize_ct_v2_counts import probe
    source = np.array([[1., 1.], [3., 1.]])
    target = np.array([[3., 1.], [2., 1.]])
    counts = np.array([[3.], [5.]])
    first = probe(source, target, counts, 1.)
    np.testing.assert_allclose(first[:, 0], [4 + 2 / 3, 4])
    target[1] = -500
    np.testing.assert_allclose(probe(source, target, counts, 1.)[0], first[0])


def test_equal_maps_and_missing_probe_stratum():
    from scripts.summarize_ct_v2_counts import paired_summary, probe_strata
    rows = [dict(fold=f, a0=dict(x=1), a1=dict(x=x), windows=1)
            for f, x in (("m", 0), ("n", 2), ("n", 4)) for _ in SEEDS]
    result = paired_summary(rows)["x"]
    assert result["delta"] == .5 and result["lower_maps"] == 1
    strata = probe_strata([dict(fold=r["fold"], all_alive=r, any_dead=None) for r in rows])
    assert strata["any_dead"]["metrics"] is None and strata["all_alive"]["windows"] == 3


@pytest.mark.parametrize("variant", ["a1", "a2", "a3"])
def test_development_receipt(variant):
    from scripts.summarize_ct_v2_counts import paired_summary, probe_strata, digest
    d = read(f"datasets/evaluation/ct_v2_{variant}.json")
    assert d["protocol_sha256"] == digest(f"datasets/selections/ct_v2_{variant}.json")
    assert d["probe_sha256"] == digest("datasets/selections/ct_v2_a1_probe.json")
    assert len(d["pairs"]) == 36 and d["exact_replays"] == 72
    assert len({(r["fold"], r["family"], r["seed"]) for r in d["pairs"]}) == 36
    assert max(r["init_diff"] for r in d["pairs"]) <= 1e-6
    for family in MODELS:
        rows = [r for r in d["series"] if r["family"] == family]
        assert len(rows) == 22 * 3
        for seed in SEEDS:
            assert sum(r["windows"] for r in rows if r["seed"] == seed) == 465
        summary = d["summary"][family]
        for metric, values in paired_summary(rows, variant).items():
            assert summary[metric] == values
        assert summary["probe_strata"] == probe_strata(rows, variant)
        assert sum(s["windows"] for s in summary["probe_strata"].values()) == 465
        for r in rows:
            for name in ("a0", variant):
                a = r[name]
                assert abs(a["survival"] + a["other_six"] - a["total"]) < 1e-7


def test_reproduce_p1_selection():
    from scripts.select_ct_v2_aggregation import selection
    result = selection()
    assert result == read("datasets/evaluation/ct_v2_p1_selection.json")
    for family, item in result["families"].items():
        assert item["best"] == ["a1"]
        for variant in ("a1", "a2", "a3"):
            report = read(f"datasets/evaluation/ct_v2_{variant}.json")
            val = report["summary"][family]["validation"]
            for name in ("a0", variant):
                assert item["scores"][name]["validation"] == val[name]


def test_selection_ignores_target_and_checks_pairing():
    from scripts.select_ct_v2_aggregation import choose
    folds = list("abcdef")
    pairs = {v: [{"fold": f, "family": m, "seed": s, "a0_val": 1., v + "_val": loss,
                  "test_loss": 0.} for f in folds for m in MODELS for s in SEEDS]
             for v, loss in (("a1", 1.), ("a2", .9), ("a3", .9))}
    result = choose(pairs, folds)
    assert all(r["best"] == ["a3"] for r in result.values())
    pairs["a3"][0]["test_loss"] = 1000.
    assert choose(pairs, folds) == result
    pairs["a1"][1]["a0_val"] = 2.
    with pytest.raises(ValueError, match="inconsistent A0"):
        choose(pairs, folds)
    pairs["a1"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        choose(pairs, folds)


def test_grid_rejects_missing_and_duplicate_seed():
    rows = [dict(series="s", condition=c, seed=k) for c in MODELS for k in SEEDS]
    verify_grid(rows, ["s"])
    for broken in (rows[:-1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError, match="seed grid"):
            verify_grid(broken, ["s"])


def test_misaligned_window_and_tampered_component():
    ids = [{"id": 1}, {"id": 2}]
    with pytest.raises(ValueError, match="window alignment"):
        verify_index(ids, ids[::-1])
    detail = np.ones((2, 7), np.float32)
    loss = detail.mean(1)
    verify_components(loss, detail)
    detail[1, 2] += .01
    with pytest.raises(AssertionError):
        verify_components(loss, detail)


def test_absent_stratum_and_mass_balance():
    pytest.importorskip("scipy")
    from scripts.summarize_ct_v2_p0 import strata
    parts = strata(np.ones((2, 7)), np.array([False, False]))
    assert parts["any_dead"]["conditional"] is None
    assert parts["any_dead"]["weighted"] == [0] * 7
    d = read("datasets/evaluation/ct_v2_p0.json")
    assert (d["files"], d["seed_rows"], len(d["series"])) == (36, 72, 12)
    assert [x["windows"] for x in d["strata"].values()] == [205, 41]
    for r in d["series"]:
        np.testing.assert_allclose(sum(np.array(s["weighted"]) for s in r["strata"].values()), r["parts"])
    assert abs(sum(v["mean"] for v in d["components"].values()) - d["gap"]) < 1e-7
    assert d["components"]["survival"]["positive"] == 12
    for a in d["metrics"].values():
        assert a["best_bce"] <= a["matched_bce"]
        assert a["dead"] + a["live"] == 246 * 3 * 25


@pytest.mark.parametrize("family", ["mlp_gru", "graph_gru"])
@pytest.mark.parametrize("variant", ["count", "team", "attention"])
def test_aggregation_contract(family, variant):
    torch = pytest.importorskip("torch")
    from scripts.run_ct_v2_counts import CountModel, v1
    from scripts.run_ct_v2_team import TeamModel
    from scripts.run_ct_v2_attention import AttentionModel

    torch.manual_seed(42)
    base = v1.ReconstructionModel(family)
    torch.manual_seed(42)
    model = {"count": CountModel, "team": TeamModel, "attention": AttentionModel}[variant](family + "_" + variant)
    delta = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
    assert delta == (4160 if variant == "team" else 64)
    alive = torch.ones(2, 5, 5, dtype=torch.bool)
    alive[0, 2:, 0] = False
    pairs = alive[..., None] & alive[..., None, :] & ~torch.eye(5, dtype=torch.bool)
    batch = dict(nodes=torch.randn(2, 5, 5, 15), node_mask=alive, pair_mask=pairs,
                 node_feature_mask=alive[..., None].expand(-1, -1, -1, 15),
                 edges=torch.randn(2, 5, 5, 5, 3))
    z, old = base.encode(batch)
    current, _ = model.encode(batch)
    torch.testing.assert_close(current, z, atol=0, rtol=0)
    current.square().sum().backward()
    grad = getattr(model, {"count": "count_direction", "team": "team_projection", "attention": "scorer"}[variant]).grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    if variant == "team":
        with torch.no_grad():
            model.team_projection.add_(grad, alpha=-.01)
        model.zero_grad()
        model.encode(batch)[0].square().sum().backward()
        grad = model.team_initial.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0
    with torch.no_grad():
        if variant == "count":
            model.count_direction.fill_(0.5)
        if variant == "attention":
            model.scorer.copy_(torch.linspace(-.5, .5, 64))
        new, states = model.encode(batch)
        if variant == "attention":
            raw = []
            hook = base.gru.register_forward_hook(lambda m, x, y: raw.append(y[0]))
            base.encode(batch)
            hook.remove()
            tracks = raw[0].reshape(2, -1, 5, 64)
            weights = (tracks * model.scorer).sum(-1).softmax(1)
            torch.testing.assert_close(states, (tracks * weights[..., None]).sum(1))
        if variant == "count":
            torch.testing.assert_close(states[:, :2], old[:, :2])
            torch.testing.assert_close(new[1], z[1])
        changed = batch["nodes"].clone()
        changed[:, 2:] += 1.
        torch.testing.assert_close(model.encode(dict(batch, nodes=changed))[1][:, :2], states[:, :2])
        assert not torch.allclose(new[0], z[0])
        p = [4, 1, 3, 0, 2]
        perm = {k: v[:, :, p][:, :, :, p] if k in ("edges", "pair_mask") else v[:, :, p]
                for k, v in batch.items()}
        torch.testing.assert_close(model.encode(perm)[0], new)
        batch["nodes"][~alive] = 1e4
        batch["edges"][~pairs] = 1e4
        torch.testing.assert_close(model.encode(batch)[0], new)
