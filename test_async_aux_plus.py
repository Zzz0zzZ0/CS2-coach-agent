"""Tests for m3_aux_only_plus fold-local preprocessing, capacity, gradient isolation, and invariances."""
import numpy as np
import pytest

from scripts.async_ct.aux_plus import ExtraFeatureScaler


def test_extra_scaler_zero_leakage_dynamic_dims_and_roundtrip():
    rng = np.random.default_rng(7)
    for raw_dim, n_miss in ((146, 15), (163, 30)):
        raw = rng.normal(10.0, 25.0, size=(80, raw_dim)).astype(np.float32)
        miss_cols = rng.choice(raw_dim, size=n_miss, replace=False)
        for c in miss_cols:
            raw[rng.random(80) < 0.25, c] = np.nan

        tr = np.arange(0, 50)
        te = np.arange(50, 80)

        scaler_a = ExtraFeatureScaler.fit(raw[tr])
        assert scaler_a.out_dim == raw_dim + n_miss or scaler_a.out_dim <= raw_dim + n_miss
        # All 15/30 missing cols in train have at least one missing and one finite entry here.
        assert len(scaler_a.keep_idx) == raw_dim
        assert len(scaler_a.miss_idx) == n_miss
        assert scaler_a.out_dim == raw_dim + n_miss

        out_tr_a = scaler_a.transform(raw[tr])
        assert np.isfinite(out_tr_a).all()

        # Mutate non-train rows with extreme values and unseen NaNs in every column.
        corrupted = raw.copy()
        corrupted[te, :] = 1e9
        corrupted[te[:10], :] = np.nan
        corrupted[te[10:20], 0] = np.inf
        scaler_b = ExtraFeatureScaler.fit(corrupted[tr])
        out_tr_b = scaler_b.transform(corrupted[tr])
        np.testing.assert_array_equal(out_tr_a, out_tr_b)

        # Unseen NaNs / Infs at evaluation time must still produce finite clipped output.
        out_te = scaler_b.transform(corrupted[te])
        assert np.isfinite(out_te).all()
        assert out_te.shape == (len(te), raw_dim + n_miss)
        assert float(np.abs(out_te).max()) <= 10.0

        # Round-trip serialization must be exact.
        reloaded = ExtraFeatureScaler.from_dict(scaler_b.to_dict())
        np.testing.assert_array_equal(reloaded.transform(corrupted[te]), out_te)


def test_aux_plus_dynamic_dims_capacity_and_backbone_parity():
    torch = pytest.importorskip("torch")
    from scripts.async_ct import aux_plus, t4_bundle_v2
    from scripts.async_ct.belief_nets import AsyncTransPrivBelief, count_parameters
    from scripts.async_ct.train_belief import build_model

    assert aux_plus.CONFIG == t4_bundle_v2.CONFIG
    assert aux_plus.LABELS == t4_bundle_v2.LABELS

    def _build(kind, extra_dim=0):
        torch.manual_seed(42)
        return build_model(kind, 96, 3, 4, 0.1, encoding="prox_v2", extra_dim=extra_dim).eval()

    base_aux = _build("m3_aux_only")
    plus_40 = _build("m3_aux_only_plus", extra_dim=161)
    plus_55 = _build("m3_aux_only_plus", extra_dim=193)

    assert count_parameters(base_aux) == 337047
    assert count_parameters(plus_40) == 352951
    assert count_parameters(plus_55) == 354999

    for k, v in plus_40.state_dict().items():
        if not k.startswith(("extra_enc.", "risk_head.")):
            torch.testing.assert_close(v, base_aux.state_dict()[k], rtol=0, atol=0)

    with pytest.raises(ValueError, match="aux_only"):
        AsyncTransPrivBelief(96, 3, 4, 0.1, use_dist_head=True, encoding="prox_v2", aux_only=False, extra_dim=161)


def test_aux_plus_gradient_isolation_and_invariances(tmp_path):
    torch = pytest.importorskip("torch")
    from scripts.async_ct.train_belief import _compute_losses, build_model
    from test_async_belief_nets import _make_synthetic_batch

    torch.manual_seed(7)
    x_np, m_np = _make_synthetic_batch(batch_size=4, length=16, seed=77)
    extra_np = np.random.default_rng(7).normal(0, 1, size=(4, 161)).astype(np.float32)

    x = torch.from_numpy(x_np)
    m = torch.from_numpy(m_np)
    ex = torch.from_numpy(extra_np)

    model = build_model("m3_aux_only_plus", 32, 2, 4, 0.0, encoding="prox_v2", extra_dim=161)

    # 1. Risk gradient never flows into belief/cluster/dist heads, but flows into extra_enc/risk_head/backbone.
    model.zero_grad(set_to_none=True)
    out = model(x, m, extra=ex)
    out["risk_logit"].sum().backward()
    for head in (model.belief_head, model.cluster_head, model.dist_head):
        assert all(p.grad is None for p in head.parameters())
    for mod in (model.encoder, model.layers, model.pool, model.extra_enc, model.risk_head):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in mod.parameters())

    # 2. Auxiliary belief/cluster/dist outputs never depend on extra_enc or risk_head.
    model.zero_grad(set_to_none=True)
    out2 = model(x, m, extra=ex)
    (out2["belief_logits"].sum() + out2["cluster_logits"].sum() + out2["pred_log_dist"].sum()).backward()
    for mod in (model.extra_enc, model.risk_head):
        assert all(p.grad is None for p in mod.parameters())

    # 3. Full joint loss supplies non-zero gradients to all heads and modules.
    model.zero_grad(set_to_none=True)
    out3 = model(x, m, extra=ex)
    loss = _compute_losses(
        out3,
        torch.ones(4, 3) / 3.0,
        torch.ones(4, 2),
        torch.zeros(4),
        torch.ones(4, 5),
        torch.ones(4, 5, dtype=torch.bool),
        task="joint",
        use_dist=True,
    )[0]
    loss.backward()
    for head in (model.belief_head, model.cluster_head, model.dist_head, model.extra_enc, model.risk_head):
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in head.parameters())

    # 4. Invariances: XYZ corruption, slot+token permutation, NaN padding, and missing privileged dir.
    model.eval()
    bad_xyz = x_np.copy()
    bad_xyz[:, :, 8:11] = 9e5

    perm = np.array([2, 4, 0, 1, 3], dtype=np.int64)
    permuted = x_np.copy()
    sc = permuted[:, :, 4]
    vs = (sc >= 0) & m_np
    sc[vs] = perm[sc[vs].astype(np.int64)]
    rng = np.random.default_rng(13)
    for b in range(4):
        nv = int(m_np[b].sum())
        permuted[b, :nv] = permuted[b, rng.permutation(nv)]

    pad_tok = np.full((4, 5, x_np.shape[2]), np.nan, dtype=np.float32)
    ext_tok = np.concatenate([x_np, pad_tok], axis=1)
    ext_mask = np.concatenate([m_np, np.zeros((4, 5), dtype=bool)], axis=1)

    with torch.inference_mode():
        o = model(x, m, extra=ex)
        o_xyz = model(torch.from_numpy(bad_xyz), m, extra=ex)
        o_perm = model(torch.from_numpy(permuted), m, extra=ex)
        o_pad = model(torch.from_numpy(ext_tok), torch.from_numpy(ext_mask), extra=ex)

    for k in ("belief_logits", "cluster_logits", "risk_logit"):
        torch.testing.assert_close(o[k], o_xyz[k], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(o[k], o_perm[k], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o[k], o_pad[k], atol=1e-5, rtol=1e-5)

    # Zeroing aux heads must leave risk_logit completely unchanged.
    assert not (tmp_path / "privileged.npz").exists()
    with torch.no_grad():
        for head in (model.belief_head, model.cluster_head, model.dist_head):
            for p in head.parameters():
                p.zero_()
        o_zero = model(x, m, extra=ex)
        torch.testing.assert_close(o["risk_logit"], o_zero["risk_logit"], rtol=0, atol=0)
        o_diff_extra = model(x, m, extra=torch.zeros_like(ex))
        for k in ("belief_logits", "cluster_logits"):
            torch.testing.assert_close(o_zero[k], o_diff_extra[k], rtol=0, atol=0)
