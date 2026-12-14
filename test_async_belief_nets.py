"""Invariance, permutation, public-only deployment, and alignment tests for async belief models."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.async_ct.belief_nets import (  # noqa: E402
    AsyncTransDirect,
    AsyncTransPrivBelief,
    EventSetDirect,
    count_parameters,
    prepare_token_inputs,
)
from scripts.async_ct.stream import COLUMNS, batch as make_batch, load_batch  # noqa: E402
from scripts.async_ct.token_summary import extract_token_summary  # noqa: E402
from scripts.async_ct.train_belief import build_model, build_padded_store, slice_padded  # noqa: E402


def _make_synthetic_batch(batch_size=4, length=18, seed=123):
    rng = np.random.default_rng(seed)
    tokens = np.zeros((batch_size, length, len(COLUMNS)), dtype=np.float32)
    mask = np.zeros((batch_size, length), dtype=bool)
    for b in range(batch_size):
        valid_len = length - b - 1
        mask[b, :valid_len] = True
        # Put 5 current CT_STATE tokens at age == 0, slots 0..4
        n_ct = 5
        for s in range(n_ct):
            tokens[b, s, 0] = 0.0  # STATE
            tokens[b, s, 1] = 0.0
            tokens[b, s, 2] = 40.0
            tokens[b, s, 3] = 0.0
            tokens[b, s, 4] = float(s)
            tokens[b, s, 5] = 1.0 if (s != 4 or b % 2 == 0) else 0.0
            tokens[b, s, 8:11] = rng.normal(0, 500, size=3)
            tokens[b, s, 11:13] = 1.0
            tokens[b, s, 13:18] = rng.uniform(0.1, 1.5, size=5)
            tokens[b, s, 18] = 1.0
            tokens[b, s, 19] = 0.0
        # Older CT_STATE & WORLD_BLOOM & THROW & KILL tokens
        for idx in range(n_ct, valid_len):
            kind = int(rng.choice([0, 1, 2, 3]))
            tokens[b, idx, 0] = float(kind)
            tokens[b, idx, 1] = float(rng.integers(0, 4 if kind in (1, 2) else 2))
            ts = float(rng.uniform(5.0, 39.0))
            tokens[b, idx, 2] = ts
            tokens[b, idx, 3] = 40.0 - ts
            if kind in (0, 1) or (kind == 3 and tokens[b, idx, 1] == 1):
                tokens[b, idx, 4] = float(rng.integers(0, 5))
            else:
                tokens[b, idx, 4] = -1.0
            tokens[b, idx, 5] = 1.0 if kind == 0 else 0.0
            tokens[b, idx, 6] = float(rng.integers(0, 2))
            tokens[b, idx, 7] = float(rng.integers(0, 2))
            tokens[b, idx, 8:11] = rng.normal(0, 500, size=3)
            tokens[b, idx, 11:13] = 1.0
            tokens[b, idx, 13:18] = rng.uniform(0.05, 1.8, size=5)
            tokens[b, idx, 18] = 1.0
            tokens[b, idx, 19] = float(rng.uniform(0.0, 9.0))
    return tokens, mask


def test_raw_xyz_invariance():
    torch.manual_seed(7)
    tokens, mask = _make_synthetic_batch()
    corrupted = tokens.copy()
    corrupted[:, :, 8:11] = 1e6 * np.sign(corrupted[:, :, 8:11] + 0.1)

    t1 = torch.from_numpy(tokens)
    t2 = torch.from_numpy(corrupted)
    m = torch.from_numpy(mask)

    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0).eval()
        assert count_parameters(model) > 0
        with torch.inference_mode():
            o1 = model(t1, m)
            o2 = model(t2, m)
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o1[k], o2[k], atol=1e-6, rtol=1e-6)
        if "pred_log_dist" in o1:
            torch.testing.assert_close(o1["pred_log_dist"], o2["pred_log_dist"], atol=1e-6, rtol=1e-6)


def test_slot_permutation_invariance_and_equivariance():
    torch.manual_seed(11)
    tokens, mask = _make_synthetic_batch()
    perm = np.array([3, 0, 4, 1, 2], dtype=np.int64)
    permuted = tokens.copy()
    slot_col = permuted[:, :, 4]
    valid_slot = (slot_col >= 0) & mask
    slot_col[valid_slot] = perm[slot_col[valid_slot].astype(np.int64)]

    # Also permute token order to check full set/graph equivariance
    rng = np.random.default_rng(99)
    for b in range(permuted.shape[0]):
        n_valid = int(mask[b].sum())
        tok_perm = rng.permutation(n_valid)
        permuted[b, :n_valid] = permuted[b, tok_perm]

    t1, t2 = torch.from_numpy(tokens), torch.from_numpy(permuted)
    m = torch.from_numpy(mask)

    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0).eval()
        with torch.inference_mode():
            o1 = model(t1, m)
            o2 = model(t2, m)
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o1[k], o2[k], atol=1e-5, rtol=1e-5)

        if "pred_log_dist" in o1:
            # Map per-CT predictions back to original canonical slot 0..4 and compare
            def extract_canonical(out, slot_mapping=None):
                res = np.zeros((t1.shape[0], 5), dtype=np.float32)
                for b in range(t1.shape[0]):
                    lm = out["latest_ct_mask"][b].numpy()
                    slots = out["slot"][b].numpy()[lm]
                    vals = out["pred_log_dist"][b].numpy()[lm]
                    for s_val, v in zip(slots, vals):
                        orig_s = s_val if slot_mapping is None else slot_mapping[s_val]
                        res[b, orig_s] = v
                return res

            inv_perm = np.argsort(perm)
            c1 = extract_canonical(o1)
            c2 = extract_canonical(o2, inv_perm)
            np.testing.assert_allclose(c1, c2, atol=1e-5, rtol=1e-5)


def test_padding_invariance():
    torch.manual_seed(19)
    tokens, mask = _make_synthetic_batch()
    pad_tok = np.full((tokens.shape[0], 7, tokens.shape[2]), 1e5, dtype=np.float32)
    pad_tok[:, 0, :] = np.nan
    pad_mask = np.zeros((tokens.shape[0], 7), dtype=bool)
    ext_tok = np.concatenate([tokens, pad_tok], axis=1)
    ext_mask = np.concatenate([mask, pad_mask], axis=1)

    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0).eval()
        with torch.inference_mode():
            o1 = model(torch.from_numpy(tokens), torch.from_numpy(mask))
            o2 = model(torch.from_numpy(ext_tok), torch.from_numpy(ext_mask))
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o1[k], o2[k], atol=1e-5, rtol=1e-5)


def test_public_only_deployment(tmp_path):
    torch.manual_seed(23)
    tokens, mask = _make_synthetic_batch(batch_size=3, length=12)
    lengths = mask.sum(axis=1)
    flat = np.concatenate([tokens[b, : lengths[b]] for b in range(3)], axis=0)
    offsets = np.r_[0, lengths.cumsum()]
    np.save(tmp_path / "tokens.npy", flat)
    np.save(tmp_path / "offsets.npy", offsets)
    assert not (tmp_path / "privileged.npz").exists()

    pub_tok, pub_mask = load_batch(tmp_path, [0, 1, 2])
    t_tok = torch.from_numpy(pub_tok)
    t_mask = torch.from_numpy(pub_mask)

    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0).eval()
        with torch.inference_mode():
            out = model(t_tok, t_mask)
        b_prob = torch.softmax(out["belief_logits"], dim=-1)
        c_prob = torch.sigmoid(out["cluster_logits"])
        r_prob = torch.sigmoid(out["risk_logit"])
        assert torch.isfinite(b_prob).all() and torch.isfinite(c_prob).all() and torch.isfinite(r_prob).all()
        torch.testing.assert_close(b_prob.sum(dim=-1), torch.ones(3))
        assert ((r_prob >= 0.0) & (r_prob <= 1.0)).all()


def test_token_summary_invariance():
    tokens, mask = _make_synthetic_batch(batch_size=4, length=16)
    lengths = mask.sum(axis=1)
    flat = np.concatenate([tokens[b, : lengths[b]] for b in range(4)], axis=0)
    offsets = np.r_[0, lengths.cumsum()]

    corrupted = flat.copy()
    corrupted[:, 4] = 99.0  # slot
    corrupted[:, 8:11] = -9999.0  # raw xyz

    s1 = extract_token_summary(flat, offsets)
    s2 = extract_token_summary(corrupted, offsets)
    np.testing.assert_array_equal(s1, s2)


def test_real_ct_distance_alignment():
    root40 = Path("output/tagnet/topo_utility/dev/causal_v1/40")
    if not (root40 / "tokens.npy").exists():
        pytest.skip("causal_v1/40 not built locally")

    for t in (40, 55):
        root = Path(f"output/tagnet/topo_utility/dev/causal_v1/{t}")
        tokens = np.load(root / "tokens.npy", mmap_mode="r")
        offsets = np.load(root / "offsets.npy", mmap_mode="r")
        priv = np.load(root / "privileged.npz")
        dist = priv["enemy_distance"]
        n = len(offsets) - 1

        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets))
        live_cur = (
            (tokens[:, 0] == 0)
            & (np.abs(tokens[:, 3]) < 1e-4)
            & (tokens[:, 5] > 0.5)
            & (tokens[:, 4] >= 0)
        )
        idx = np.flatnonzero(live_cur)
        tok_slots = tokens[idx, 4].round().astype(np.int64)
        mask_from_tokens = np.zeros((n, 5), dtype=bool)
        # Ensure no duplicate live slot per round at age == 0
        assert len(idx) == len(np.unique(rows[idx] * 5 + tok_slots))
        mask_from_tokens[rows[idx], tok_slots] = True
        mask_from_priv = np.isfinite(dist)
        np.testing.assert_array_equal(mask_from_tokens, mask_from_priv)


def test_prox_invariances(tmp_path):
    torch.manual_seed(31)
    tokens, mask = _make_synthetic_batch(batch_size=4, length=16, seed=321)

    # 1. Raw XYZ invariance
    bad_xyz = tokens.copy()
    bad_xyz[:, :, 8:11] = -5e5
    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0, encoding="prox").eval()
        with torch.inference_mode():
            o1 = model(torch.from_numpy(tokens), torch.from_numpy(mask))
            o2 = model(torch.from_numpy(bad_xyz), torch.from_numpy(mask))
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o1[k], o2[k], atol=1e-6, rtol=1e-6)

    # 2. CT slot permutation invariance & per-CT equivariance
    perm = np.array([2, 4, 0, 1, 3], dtype=np.int64)
    permuted = tokens.copy()
    sc = permuted[:, :, 4]
    vs = (sc >= 0) & mask
    sc[vs] = perm[sc[vs].astype(np.int64)]
    rng = np.random.default_rng(77)
    for b in range(permuted.shape[0]):
        nv = int(mask[b].sum())
        permuted[b, :nv] = permuted[b, rng.permutation(nv)]

    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0, encoding="prox").eval()
        with torch.inference_mode():
            o1 = model(torch.from_numpy(tokens), torch.from_numpy(mask))
            o2 = model(torch.from_numpy(permuted), torch.from_numpy(mask))
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o1[k], o2[k], atol=1e-5, rtol=1e-5)
        if "pred_log_dist" in o1:
            inv_perm = np.argsort(perm)
            c1, c2 = np.zeros((4, 5)), np.zeros((4, 5))
            for b in range(4):
                for out, tgt, mp in ((o1, c1, None), (o2, c2, inv_perm)):
                    lm = out["latest_ct_mask"][b].numpy()
                    for sv, val in zip(out["slot"][b].numpy()[lm], out["pred_log_dist"][b].numpy()[lm]):
                        tgt[b, sv if mp is None else mp[sv]] = val
            np.testing.assert_allclose(c1, c2, atol=1e-5, rtol=1e-5)

    # 3. Padding invariance
    pad_tok = np.full((tokens.shape[0], 5, tokens.shape[2]), 1e5, dtype=np.float32)
    pad_tok[:, 0, :] = np.nan
    ext_tok = np.concatenate([tokens, pad_tok], axis=1)
    ext_mask = np.concatenate([mask, np.zeros((tokens.shape[0], 5), dtype=bool)], axis=1)
    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0, encoding="prox").eval()
        with torch.inference_mode():
            o1 = model(torch.from_numpy(tokens), torch.from_numpy(mask))
            o2 = model(torch.from_numpy(ext_tok), torch.from_numpy(ext_mask))
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o1[k], o2[k], atol=1e-5, rtol=1e-5)

    # 4. Public-only deployment (no privileged.npz)
    lengths = mask.sum(axis=1)
    flat = np.concatenate([tokens[b, : lengths[b]] for b in range(4)], axis=0)
    offsets = np.r_[0, lengths.cumsum()]
    np.save(tmp_path / "tokens.npy", flat)
    np.save(tmp_path / "offsets.npy", offsets)
    pub_tok, pub_mask = load_batch(tmp_path, [0, 1, 2, 3])
    for cls in (EventSetDirect, AsyncTransDirect, AsyncTransPrivBelief):
        model = cls(d_model=32, n_layers=2, n_heads=4, dropout=0.0, encoding="prox").eval()
        with torch.inference_mode():
            out = model(torch.from_numpy(pub_tok), torch.from_numpy(pub_mask))
        bp = torch.softmax(out["belief_logits"], dim=-1)
        rp = torch.sigmoid(out["risk_logit"])
        assert torch.isfinite(bp).all() and torch.isfinite(rp).all()
        torch.testing.assert_close(bp.sum(dim=-1), torch.ones(4))


def test_prox_cross_layer_monotonicity():
    base, mask = _make_synthetic_batch(batch_size=1, length=6, seed=42)
    mask[:] = True
    base[0, :, 11] = 1.0  # xy_valid
    base[0, :, 13] = 0.25  # close to A

    def _encode_b(dist_b):
        arr = base.copy()
        arr[0, :, 14] = dist_b
        return prepare_token_inputs(torch.from_numpy(arr), torch.from_numpy(mask), encoding="prox")

    f_onsite = _encode_b(0.0)
    f_far = _encode_b(5.0)
    f_unreach = _encode_b(-1.0)

    c_l1_far = float((f_unreach["cont"] - f_far["cont"]).abs().mean())
    c_l1_on = float((f_unreach["cont"] - f_onsite["cont"]).abs().mean())
    r_l1_far = float((f_unreach["rel_feats"] - f_far["rel_feats"]).abs().mean())
    r_l1_on = float((f_unreach["rel_feats"] - f_onsite["rel_feats"]).abs().mean())

    assert c_l1_far < c_l1_on
    assert c_l1_far < 0.25
    assert r_l1_far < r_l1_on
    assert r_l1_far < 0.25


def test_legacy_log1p_param_parity():
    expected = {"m1": 218310, "m2": 331170, "m3": 336835, "m3_nodist": 331650}
    for name, exp_cnt in expected.items():
        m = build_model(name, 96, 3, 4, 0.1)
        assert count_parameters(m) == exp_cnt


def test_prox_v2_invariances_and_spawn_scale_invariance():
    torch.manual_seed(41)
    tokens, mask = _make_synthetic_batch(batch_size=4, length=16, seed=456)
    mask[:, :8] = True

    # 1. Spawn/nearest scale invariance (ct, t, nearest * 2.0 leaves prox_v2 exact)
    scaled = tokens.copy()
    scaled[:, :, 15:18] = np.where(scaled[:, :, 15:18] >= 0, scaled[:, :, 15:18] * 2.0, -1.0)
    f1 = prepare_token_inputs(torch.from_numpy(tokens), torch.from_numpy(mask), encoding="prox_v2")
    f2 = prepare_token_inputs(torch.from_numpy(scaled), torch.from_numpy(mask), encoding="prox_v2")
    torch.testing.assert_close(f1["cont"], f2["cont"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(f1["rel_feats"], f2["rel_feats"], atol=1e-6, rtol=1e-6)

    # 2. Cross-layer B=-1 monotonicity
    base = tokens[:1, :6].copy()
    m1 = np.ones((1, 6), dtype=bool)
    base[0, :, 11] = 1.0
    base[0, :, 13] = 0.25
    g_on = prepare_token_inputs(torch.from_numpy(np.where(np.arange(20) == 14, 0.0, base)), torch.from_numpy(m1), encoding="prox_v2")
    g_far = prepare_token_inputs(torch.from_numpy(np.where(np.arange(20) == 14, 5.0, base)), torch.from_numpy(m1), encoding="prox_v2")
    g_un = prepare_token_inputs(torch.from_numpy(np.where(np.arange(20) == 14, -1.0, base)), torch.from_numpy(m1), encoding="prox_v2")
    assert float((g_un["cont"] - g_far["cont"]).abs().mean()) < float((g_un["cont"] - g_on["cont"]).abs().mean())

    # 3. XYZ, slot permutation, padding invariances across M1/M2/M3_decoupled
    bad_xyz = tokens.copy()
    bad_xyz[:, :, 8:11] = 8e5
    perm = np.array([4, 2, 0, 3, 1], dtype=np.int64)
    permuted = tokens.copy()
    sc = permuted[:, :, 4]
    vs = (sc >= 0) & mask
    sc[vs] = perm[sc[vs].astype(np.int64)]
    pad_tok = np.full((tokens.shape[0], 4, tokens.shape[2]), np.nan, dtype=np.float32)
    ext_tok = np.concatenate([tokens, pad_tok], axis=1)
    ext_mask = np.concatenate([mask, np.zeros((tokens.shape[0], 4), dtype=bool)], axis=1)

    for mname in ("m1", "m2", "m3", "m3_decoupled"):
        model = build_model(mname, 32, 2, 4, 0.0, encoding="prox_v2").eval()
        with torch.inference_mode():
            o = model(torch.from_numpy(tokens), torch.from_numpy(mask))
            o_xyz = model(torch.from_numpy(bad_xyz), torch.from_numpy(mask))
            o_perm = model(torch.from_numpy(permuted), torch.from_numpy(mask))
            o_pad = model(torch.from_numpy(ext_tok), torch.from_numpy(ext_mask))
        for k in ("belief_logits", "cluster_logits", "risk_logit"):
            torch.testing.assert_close(o[k], o_xyz[k], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(o[k], o_perm[k], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(o[k], o_pad[k], atol=1e-5, rtol=1e-5)


def test_m3_decoupled_zero_backbone_risk_grad():
    torch.manual_seed(53)
    tokens, mask = _make_synthetic_batch(batch_size=3, length=12, seed=789)
    model = build_model("m3_decoupled", 32, 2, 4, 0.0, encoding="prox_v2")
    model.zero_grad()
    out = model(torch.from_numpy(tokens), torch.from_numpy(mask))
    out["risk_logit"].sum().backward()

    for name, param in model.named_parameters():
        if name.startswith("risk_head."):
            assert param.grad is not None and float(param.grad.abs().sum()) > 0.0
        else:
            assert param.grad is None or float(param.grad.abs().sum()) == 0.0


def test_padded_store_parity():
    tokens, mask = _make_synthetic_batch(batch_size=5, length=14, seed=2026)
    lengths = mask.sum(axis=1)
    flat = np.concatenate([tokens[b, : lengths[b]] for b in range(5)], axis=0)
    offsets = np.r_[0, lengths.cumsum()]
    store = build_padded_store(flat, offsets)
    for sub in ([0, 2, 4], [4, 1], [0, 1, 2, 3, 4]):
        x1, m1 = make_batch(flat, offsets, np.asarray(sub))
        x2, m2 = slice_padded(store, sub)
        np.testing.assert_array_equal(m1, m2)
        np.testing.assert_array_equal(x1, x2)

def test_aux_only_capacity_and_gradients():
    from scripts.async_ct.train_belief import _compute_losses

    def model(kind):
        torch.manual_seed(42)
        return build_model(kind, 96, 3, 4, .1, encoding="prox_v2").eval()

    full, aux = model("m3"), model("m3_aux_only")
    assert count_parameters(aux) == 337047 == count_parameters(full) + 20
    for k, v in aux.state_dict().items():
        if not k.startswith("risk_head."):
            torch.testing.assert_close(v, full.state_dict()[k], rtol=0, atol=0)
    x, mask = map(torch.as_tensor, _make_synthetic_batch())
    pooled, inputs = [], []
    aux.pool.register_forward_hook(lambda module, args, result: pooled.append(result))
    aux.risk_head.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    out = aux(x, mask)
    assert inputs[0] is pooled[0]
    out["risk_logit"].sum().backward()
    heads = [aux.belief_head, aux.cluster_head, aux.dist_head]
    assert all(p.grad is None for h in heads for p in h.parameters())
    for h in (aux.encoder, aux.pool, aux.layers, aux.risk_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in h.parameters())
    aux.zero_grad(set_to_none=True)
    loss = _compute_losses(aux(x, mask), torch.ones(4, 3)/3, torch.ones(4, 2),
                           torch.zeros(4), torch.ones(4, 5), torch.ones(4, 5, dtype=torch.bool),
                           task="joint", use_dist=True)[0]
    loss.backward()
    for head in heads:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())


def test_aux_only_public_inference():
    model = build_model("m3_aux_only", 32, 1, 4, 0., encoding="prox_v2").eval()
    x, mask = map(torch.as_tensor, _make_synthetic_batch())
    batch = dict(tokens=x, mask=mask, privileged={"enemy_distance": torch.randn(4, 5)})
    with torch.no_grad():
        before = model(x, mask)
        del batch["privileged"]
        x[..., 8:11] = 0
        after = model(**batch)
        for k in before:
            torch.testing.assert_close(before[k], after[k], rtol=0, atol=0)
        for h in (model.belief_head, model.cluster_head, model.dist_head):
            for p in h.parameters():
                p.zero_()
        torch.testing.assert_close(before["risk_logit"], model(**batch)["risk_logit"], rtol=0, atol=0)


def test_ratio_summary_validity():
    from scripts.async_ct.fair40 import ratios

    x = np.zeros((3, len(COLUMNS)), dtype=np.float32)
    x[:, 5] = 1
    x[:, 15:18] = [[1, 3, 2], [3, 1, -1], [-1, 2, 1]]
    off = np.array([0, 2, 3])
    values = ratios(x, off)
    np.testing.assert_allclose(values[0, :6], [.25, .5, .75, .5, .5, .5])
    assert np.isnan(values[1]).all()
    x[:, 8:11] = 900
    np.testing.assert_equal(values, ratios(x, off))
