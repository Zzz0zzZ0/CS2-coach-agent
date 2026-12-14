"""Cross-map asynchronous topological belief and risk networks (zero raw XYZ / slot ID leakage)."""
import torch
from torch import nn
import torch.nn.functional as F

CONT_DIM = 20
CONT_DIM_PROX = 26
CONT_DIM_PROX_V2 = 22
REL_DIM = 9


def _cont_dim_for_encoding(encoding: str) -> int:
    dims = {"log1p": CONT_DIM, "prox": CONT_DIM_PROX, "prox_v2": CONT_DIM_PROX_V2}
    if encoding not in dims:
        raise ValueError(f"Unknown encoding: {encoding}")
    return dims[encoding]


def prepare_token_inputs(tokens: torch.Tensor, mask: torch.Tensor, encoding: str = "log1p"):
    """Build strictly map-invariant, slot-permutation-safe features from public tokens [B, L, 20].

    Never reads raw coordinate columns 8, 9, 10 (x, y, z) and never encodes column 4 (slot) as a node feature.
    Column 4 is used solely to build the symmetric same-slot pairwise relation bias and latest_ct_mask.
    """
    _cont_dim_for_encoding(encoding)
    mask = mask.bool()
    # Zero out padded slots immediately so arbitrary junk/NaN in ~mask cannot leak.
    safe = torch.where(mask.unsqueeze(-1), tokens.float(), torch.zeros_like(tokens, dtype=torch.float32))

    kind = safe[..., 0].long().clamp(0, 3)
    subtype = safe[..., 1].long().clamp(0, 3)
    ts = safe[..., 2]
    age = safe[..., 3]
    slot = torch.where(mask, safe[..., 4].round().long(), torch.full_like(kind, -1))
    alive = safe[..., 5]
    ct_dead = safe[..., 6]
    t_dead = safe[..., 7]
    # Columns 8, 9, 10 (raw x, y, z) are intentionally untouched.
    xy_valid = (safe[..., 11] > 0.5).float()
    topo = safe[..., 13:18]  # A, B, ct, t, nearest (-1 if invalid)
    frame_age = safe[..., 19]  # -1 if invalid

    age_pos = age.clamp(min=0.0)
    cont_list = [
        ts.clamp(-5.0, 120.0) / 60.0,
        age.clamp(-5.0, 120.0) / 60.0,
        torch.log1p(age_pos),
        torch.exp(-age_pos / 5.0),
        torch.exp(-age_pos / 15.0),
        alive.clamp(0.0, 1.0),
        ct_dead.clamp(0.0, 5.0) / 5.0,
        t_dead.clamp(0.0, 5.0) / 5.0,
    ]
    if encoding == "log1p":
        for k in range(5):
            vk = topo[..., k]
            valid_k = (vk >= 0.0).float()
            cont_list.append(torch.log1p(vk.clamp(0.0, 10.0)) * valid_k)
            cont_list.append(valid_k)
    elif encoding == "prox":
        cont_list.append(xy_valid)
        zeros = torch.zeros_like(age)
        for k in range(5):
            vk = topo[..., k]
            valid_k = vk >= 0.0
            vk_c = vk.clamp(0.0, 20.0)
            cont_list.append(torch.where(valid_k, torch.exp(-vk_c / 0.38), zeros))
            cont_list.append(torch.where(valid_k, torch.exp(-vk_c / 1.00), zeros))
            cont_list.append(torch.where(valid_k, 1.0 / (1.0 + vk_c), zeros))
    else:
        cont_list.append(xy_valid)
        zeros = torch.zeros_like(age)
        for k in (0, 1):
            vk = topo[..., k]
            valid_k = vk >= 0.0
            vk_c = vk.clamp(0.0, 20.0)
            cont_list.append(torch.where(valid_k, torch.exp(-vk_c / 0.38), zeros))
            cont_list.append(torch.where(valid_k, torch.exp(-vk_c / 1.00), zeros))
            cont_list.append(torch.where(valid_k, 1.0 / (1.0 + vk_c), zeros))
        d_ct = topo[..., 2]
        d_t = topo[..., 3]
        denom = (d_ct + d_t).clamp(min=0.0)
        ct_ok = (d_ct >= 0.0) & (d_t >= 0.0) & (denom > 1e-6)
        safe_denom = denom.clamp(min=1e-6)
        spawn_ratio = torch.where(ct_ok, d_ct / safe_denom, zeros)
        spawn_signed = torch.where(ct_ok, 2.0 * spawn_ratio - 1.0, zeros)
        spawn_mid = torch.where(ct_ok, torch.exp(-(spawn_ratio - 0.5).abs() / 0.2), zeros)
        cont_list.extend([spawn_ratio, spawn_signed, spawn_mid])
        d_near = topo[..., 4]
        near_ok = (d_near >= 0.0) & ct_ok
        near_ratio = (d_near / safe_denom).clamp(0.0, 10.0)
        cont_list.append(torch.where(near_ok, torch.exp(-near_ratio / 0.15), zeros))
        cont_list.append(torch.where(near_ok, torch.exp(-near_ratio / 0.40), zeros))

    valid_fa = (frame_age >= 0.0).float()
    cont_list.append((frame_age.clamp(0.0, 30.0) / 15.0) * valid_fa)
    cont_list.append(valid_fa)

    cont = torch.stack(cont_list, dim=-1) * mask.unsqueeze(-1).float()

    # Pairwise relational features [B, L, L, REL_DIM]
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1)
    dt = ts.unsqueeze(2) - ts.unsqueeze(1)
    abs_dt = dt.abs()
    same_slot = ((slot.unsqueeze(2) == slot.unsqueeze(1)) & (slot.unsqueeze(2) >= 0)).float()

    dist_a = topo[..., 0]
    dist_b = topo[..., 1]
    va = (dist_a.unsqueeze(2) >= 0.0) & (dist_a.unsqueeze(1) >= 0.0)
    vb = (dist_b.unsqueeze(2) >= 0.0) & (dist_b.unsqueeze(1) >= 0.0)
    if encoding == "log1p":
        da_diff = (dist_a.unsqueeze(2) - dist_a.unsqueeze(1)).abs().clamp(0.0, 10.0) * va.float()
        db_diff = (dist_b.unsqueeze(2) - dist_b.unsqueeze(1)).abs().clamp(0.0, 10.0) * vb.float()
        rel_tail = [da_diff, va.float(), db_diff, vb.float()]
    else:
        z_pair = torch.zeros_like(dt)
        da_diff_c = (dist_a.unsqueeze(2) - dist_a.unsqueeze(1)).abs().clamp(0.0, 10.0)
        db_diff_c = (dist_b.unsqueeze(2) - dist_b.unsqueeze(1)).abs().clamp(0.0, 10.0)
        da_sum_c = dist_a.unsqueeze(2).clamp(0.0, 10.0) + dist_a.unsqueeze(1).clamp(0.0, 10.0)
        db_sum_c = dist_b.unsqueeze(2).clamp(0.0, 10.0) + dist_b.unsqueeze(1).clamp(0.0, 10.0)
        sim_a = torch.where(va, torch.exp(-da_diff_c / 0.5), z_pair)
        co_a = torch.where(va, torch.exp(-da_sum_c / 0.76), z_pair)
        sim_b = torch.where(vb, torch.exp(-db_diff_c / 0.5), z_pair)
        co_b = torch.where(vb, torch.exp(-db_sum_c / 0.76), z_pair)
        rel_tail = [sim_a, co_a, sim_b, co_b]

    rel_feats = torch.stack(
        [
            dt.clamp(-60.0, 60.0) / 30.0,
            abs_dt.clamp(0.0, 60.0) / 30.0,
            torch.exp(-abs_dt.clamp(0.0, 60.0) / 5.0),
            (dt > 0.0).float(),
            same_slot,
            *rel_tail,
        ],
        dim=-1,
    ) * pair_mask.unsqueeze(-1).float()

    pair_kind = (kind.unsqueeze(2) * 4 + kind.unsqueeze(1)).clamp(0, 15)
    latest_ct_mask = mask & (kind == 0) & (age.abs() < 1e-4) & (alive > 0.5) & (slot >= 0)

    return {
        "mask": mask,
        "kind": kind,
        "subtype": subtype,
        "cont": cont,
        "rel_feats": rel_feats,
        "pair_kind": pair_kind,
        "slot": slot,
        "latest_ct_mask": latest_ct_mask,
    }


class TokenEncoder(nn.Module):
    """Shared node encoder combining event type, subtype, and bounded topological kinematics."""

    def __init__(self, d_model: int = 64, dropout: float = 0.1, cont_dim: int = CONT_DIM):
        super().__init__()
        self.kind_emb = nn.Embedding(4, d_model)
        self.sub_emb = nn.Embedding(4, d_model)
        self.cont_mlp = nn.Sequential(
            nn.Linear(cont_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, kind: torch.Tensor, subtype: torch.Tensor, cont: torch.Tensor, mask: torch.Tensor):
        h = self.kind_emb(kind) + self.sub_emb(subtype) + self.cont_mlp(cont)
        return self.norm(h) * mask.unsqueeze(-1).float()


class MultiQueryAttentionPool(nn.Module):
    """Permutation-invariant masked multi-query attention pooling over variable-length tokens."""

    def __init__(self, d_model: int = 64, n_queries: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * (d_model ** -0.5))
        self.key_proj = nn.Linear(d_model, d_model)
        self.val_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Sequential(
            nn.Linear(n_queries * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor):
        # h: [B, L, D], mask: [B, L]
        k = self.key_proj(h)  # [B, L, D]
        v = self.val_proj(h)  # [B, L, D]
        scores = torch.einsum("qd,bld->bql", self.queries, k) * (h.shape[-1] ** -0.5)
        scores = scores.masked_fill(~mask.unsqueeze(1), -1e9)
        attn = torch.softmax(scores, dim=-1) * mask.unsqueeze(1).float()
        pooled = torch.einsum("bql,bld->bqd", attn, v).reshape(h.shape[0], -1)
        return self.out_proj(pooled)


class RelationalTransformerLayer(nn.Module):
    """Pre-Norm Multi-Head Self-Attention with continuous relative time, slot, and topo biases."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.pair_kind_bias = nn.Embedding(16, n_heads)
        self.rel_bias = nn.Sequential(
            nn.Linear(REL_DIM, n_heads * 2),
            nn.GELU(),
            nn.Linear(n_heads * 2, n_heads),
        )

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor, rel_feats: torch.Tensor, pair_kind: torch.Tensor):
        b, l, d = h.shape
        x = self.norm1(h)
        qkv = self.qkv(x).view(b, l, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, H, L, d_head]

        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        bias = (self.pair_kind_bias(pair_kind) + self.rel_bias(rel_feats)).permute(0, 3, 1, 2)
        logits = logits + bias
        logits = logits.masked_fill(~mask[:, None, None, :], -1e9)

        attn = self.attn_drop(torch.softmax(logits, dim=-1))
        attn = attn * mask[:, None, :, None].float()
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, l, d)
        h = h + self.attn_drop(self.out(ctx))
        h = (h + self.ffn(self.norm2(h))) * mask.unsqueeze(-1).float()
        return h


def _make_head(in_dim: int, hidden: int, out_dim: int, dropout: float):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_dim),
    )


class EventSetDirect(nn.Module):
    """M1: Unordered token MLP + Multi-Query Attention Pooling without cross-token self-attention."""

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1, encoding: str = "log1p"):
        super().__init__()
        self.encoding = encoding
        self.encoder = TokenEncoder(d_model, dropout, cont_dim=_cont_dim_for_encoding(encoding))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                    nn.Dropout(dropout),
                )
                for _ in range(n_layers)
            ]
        )
        self.pool = MultiQueryAttentionPool(d_model, n_queries=4, dropout=dropout)
        self.belief_head = _make_head(d_model, d_model, 3, dropout)
        self.cluster_head = _make_head(d_model, d_model, 2, dropout)
        self.risk_head = _make_head(d_model, d_model, 1, dropout)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor):
        inp = prepare_token_inputs(tokens, mask, encoding=self.encoding)
        h = self.encoder(inp["kind"], inp["subtype"], inp["cont"], inp["mask"])
        m_f = inp["mask"].unsqueeze(-1).float()
        for blk in self.blocks:
            h = (h + blk(h)) * m_f
        h_pool = self.pool(h, inp["mask"])
        return {
            "belief_logits": self.belief_head(h_pool),
            "cluster_logits": self.cluster_head(h_pool),
            "risk_logit": self.risk_head(h_pool).squeeze(-1),
        }


class AsyncTransDirect(nn.Module):
    """M2: Relational-Bias Asynchronous Transformer with independent direct prediction heads."""

    def __init__(self, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1, encoding: str = "log1p"):
        super().__init__()
        self.encoding = encoding
        self.encoder = TokenEncoder(d_model, dropout, cont_dim=_cont_dim_for_encoding(encoding))
        self.layers = nn.ModuleList([RelationalTransformerLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.pool = MultiQueryAttentionPool(d_model, n_queries=4, dropout=dropout)
        self.belief_head = _make_head(d_model, d_model, 3, dropout)
        self.cluster_head = _make_head(d_model, d_model, 2, dropout)
        self.risk_head = _make_head(d_model, d_model, 1, dropout)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor):
        inp = prepare_token_inputs(tokens, mask, encoding=self.encoding)
        h = self.encoder(inp["kind"], inp["subtype"], inp["cont"], inp["mask"])
        for layer in self.layers:
            h = layer(h, inp["mask"], inp["rel_feats"], inp["pair_kind"])
        h_pool = self.pool(h, inp["mask"])
        return {
            "belief_logits": self.belief_head(h_pool),
            "cluster_logits": self.cluster_head(h_pool),
            "risk_logit": self.risk_head(h_pool).squeeze(-1),
        }


class AsyncTransPrivBelief(nn.Module):
    """M3: Relational-Bias Async Transformer with Dual Privileged Belief & Per-CT Threat Bottleneck."""

    def __init__(
        self,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_dist_head: bool = True,
        detach_bottleneck: bool = False,
        encoding: str = "log1p",
        aux_only: bool = False,
        extra_dim: int = 0,
    ):
        super().__init__()
        self.encoding = encoding
        self.use_dist_head = use_dist_head
        self.detach_bottleneck = detach_bottleneck
        self.aux_only = aux_only
        self.extra_dim = int(extra_dim)
        if aux_only and (detach_bottleneck or not use_dist_head):
            raise ValueError("aux-only requires full supervision and connected pool")
        if self.extra_dim < 0 or (self.extra_dim > 0 and not aux_only):
            raise ValueError("extra_dim > 0 is only supported with aux_only=True")
        self.encoder = TokenEncoder(d_model, dropout, cont_dim=_cont_dim_for_encoding(encoding))
        self.layers = nn.ModuleList([RelationalTransformerLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.pool = MultiQueryAttentionPool(d_model, n_queries=4, dropout=dropout)

        self.belief_head = _make_head(d_model, d_model, 3, dropout)
        self.cluster_head = _make_head(d_model, d_model, 2, dropout)
        self.dist_head = _make_head(d_model, d_model // 2, 1, dropout) if use_dist_head else None

        bottleneck_dim = d_model + 5 + (5 if use_dist_head else 0)
        if self.extra_dim > 0:
            self.extra_enc = nn.Sequential(
                nn.Linear(self.extra_dim, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
                nn.LayerNorm(32),
            )
            self.risk_head = _make_head(d_model + 32, bottleneck_dim, 1, dropout)
        else:
            self.extra_enc = None
            # Swap input and hidden widths to match the capacity of the full risk head.
            widths = (d_model, bottleneck_dim) if aux_only else (bottleneck_dim, d_model)
            self.risk_head = _make_head(*widths, 1, dropout)

    @staticmethod
    def aggregate_ct_threat(pred_log_dist: torch.Tensor, latest_ct_mask: torch.Tensor):
        """Permutation-invariant [min, mean, max, softmin(0.5), alive_frac] summary over live CT tokens."""
        m = latest_ct_mask
        mf = m.float()
        cnt = mf.sum(dim=1)  # [B]
        has_ct = (cnt > 0).float()

        mean_d = (pred_log_dist * mf).sum(dim=1) / cnt.clamp(min=1.0)
        min_d = pred_log_dist.masked_fill(~m, 1e4).min(dim=1).values * has_ct
        max_d = pred_log_dist.masked_fill(~m, -1e4).max(dim=1).values * has_ct

        soft_logits = (-pred_log_dist / 0.5).masked_fill(~m, -1e9)
        soft_w = torch.softmax(soft_logits, dim=1) * mf
        softmin_d = (soft_w * pred_log_dist).sum(dim=1)
        alive_frac = cnt / 5.0
        return torch.stack([min_d, mean_d, max_d, softmin_d, alive_frac], dim=-1)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, extra: torch.Tensor = None):
        inp = prepare_token_inputs(tokens, mask, encoding=self.encoding)
        h = self.encoder(inp["kind"], inp["subtype"], inp["cont"], inp["mask"])
        for layer in self.layers:
            h = layer(h, inp["mask"], inp["rel_feats"], inp["pair_kind"])

        h_pool = self.pool(h, inp["mask"])
        belief_logits = self.belief_head(h_pool)
        cluster_logits = self.cluster_head(h_pool)

        belief_prob = torch.softmax(belief_logits, dim=-1)
        cluster_prob = torch.sigmoid(cluster_logits)
        parts = [h_pool.detach() if self.detach_bottleneck else h_pool]

        out = {
            "belief_logits": belief_logits,
            "cluster_logits": cluster_logits,
            "latest_ct_mask": inp["latest_ct_mask"],
            "slot": inp["slot"],
        }

        if self.use_dist_head:
            pred_log_dist = self.dist_head(h).squeeze(-1) * inp["latest_ct_mask"].float()
            threat_summary = self.aggregate_ct_threat(pred_log_dist, inp["latest_ct_mask"])
            out["pred_log_dist"] = pred_log_dist
            out["threat_summary"] = threat_summary
            if self.detach_bottleneck:
                parts.extend([belief_prob.detach(), cluster_prob.detach(), threat_summary.detach()])
            else:
                parts.extend([belief_prob, cluster_prob, threat_summary])
        else:
            if self.detach_bottleneck:
                parts.extend([belief_prob.detach(), cluster_prob.detach()])
            else:
                parts.extend([belief_prob, cluster_prob])

        if self.extra_dim > 0:
            if extra is None or extra.ndim != 2 or extra.shape != (tokens.shape[0], self.extra_dim):
                raise ValueError(f"Expected extra of shape ({tokens.shape[0]}, {self.extra_dim})")
            risk_in = torch.cat([h_pool, self.extra_enc(extra.float())], dim=-1)
            out["risk_logit"] = self.risk_head(risk_in).squeeze(-1)
        else:
            out["risk_logit"] = self.risk_head(h_pool if self.aux_only else torch.cat(parts, dim=-1)).squeeze(-1)
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
