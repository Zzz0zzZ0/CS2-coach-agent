# CP1: Fair Static/Public Feature Fusion (`m3_aux_only_plus`, 40s, 3 Seeds)

## 1. Objective & Design

To test whether the remaining Risk AUROC gap between `m3_aux_only` (`0.64848`) and `tok_u3d_plus` (`0.65255`) at `t=40` stems solely from unequal input access to the static/public feature matrix `baseline.npz` (`base + pub + local`), we trained `m3_aux_only_plus` on local RTX 4060 under identical splits, seeds `(42, 0, 1)`, hyperparameters (`d_model=96, n_layers=3, n_heads=4, dropout=0.1, prox_v2, epochs=20, bs=256, lr=1.5e-3, wd=1e-4`), and joint validation selection (`joint_loss`).

- **Zero-leakage fold-local preprocessing (`ExtraFeatureScaler` in `scripts/async_ct/aux_plus.py`)**:
  - Dynamically reads `extra_dim` from `baseline.npz` (`146` raw -> `161` with 15 train-missingness indicators at `t=40`; supports `163` raw -> `193` with 30 indicators at `t=55`, zero hardcoding).
  - Median imputation, missingness indicator mask, and z-score standardization (`clip=10.0`) are fit **strictly on `train` indices** per fold.
- **Controlled architecture (`AsyncTransPrivBelief(..., aux_only=True, extra_dim=161)`)**:
  - Preserves the exact shared Transformer backbone, `belief_head`, `cluster_head`, and per-CT `dist_head` of `m3_aux_only` (bitwise-identical initial weights on all non-risk modules).
  - `extra` enters **only** `extra_enc -> risk_head`: `Linear(extra_dim, 64) -> GELU -> Dropout(0.1) -> Linear(64, 32) -> LayerNorm(32)`, concatenated with `h_pool` (`96 + 32 = 128`) into `risk_head` (`hidden=106`).
  - Parameter count: **`352,951`** vs `m3_aux_only` **`337,047`** (`+15,904`, `+4.72%`) and `m3` **`337,027`**.
- **Anti-leakage & isolation verification**: `test_async_aux_plus.py` passes `risk` gradient non-leakage to auxiliary heads, `belief/cluster/dist` gradient non-dependence on `extra_enc/risk_head`, fold-scaler invariance to corrupting non-train rows, and raw-XYZ / CT-slot-permutation / NaN-padding invariances.

---

## 2. Execution & CPU Replay Verification

- **Local RTX 4060 Laptop GPU** (`torch 2.14.1+cu130`): 18 runs (`6 folds × 3 seeds`), total wall time **`904.75s` (`15.08 min`)**, mean **`50.26s/run`**, peak GPU memory **`665.12 MiB`**.
- **CPU Replay (`18/18` runs verified)**: All `heads.pt`, `prep.npz`, `pred.npz`, `receipt.json` matched `CONFIG` (`len(history)==20`, `best_epoch == argmin(joint_loss)`), max absolute replay probability difference **`2.980e-07`** (`< 1e-4`), `10,000 / 10,000` valid paired bootstrap draws across all primary scopes.

---

## 3. Main Results (`2025` Dev, 3-Seed Probability Ensemble `ens`, 6-Map Macro & Ex-Nuke 5-Map)

### 3.1 All Windows (`n = 30,060` 6-map / `n = 24,820` 5-map)

| Scope | Model | Belief CE ↓ | Belief ECE ↓ | Two-Cluster B2 ↑ | Risk AUROC ↑ | Risk LogLoss ↓ | Risk ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **6-Map** | `tok_u3d` | `0.63672` | `0.07867` | `0.82822` | `0.64926` | `0.60488` | `0.04223` |
| **6-Map** | `tok_u3d_plus` | `0.64075` | `0.08241` | `0.82435` | **`0.65255`** | **`0.60317`** | **`0.03767`** |
| **6-Map** | `m2` | `0.62444` | `0.06403` | `0.83220` | `0.64188` | `0.60720` | `0.03869` |
| **6-Map** | `m3_nodist` | `0.62853` | `0.06537` | `0.83440` | `0.64642` | `0.60608` | `0.04342` |
| **6-Map** | `m3_aux_only` | `0.62128` | `0.06132` | **`0.84308`** | `0.64848` | `0.60518` | `0.04217` |
| **6-Map** | `m3` | `0.62165` | **`0.06076`** | `0.83789` | `0.64793` | `0.60492` | `0.04043` |
| **6-Map** | **`m3_aux_only_plus`** | **`0.62114`** | `0.06400` | `0.83756` | **`0.63032`** | `0.62362` | `0.06475` |
| **5-Map (ex-Nuke)** | `tok_u3d_plus` | `0.64392` | `0.09228` | `0.83808` | **`0.65927`** | **`0.59807`** | `0.04161` |
| **5-Map (ex-Nuke)** | `m3_aux_only` | `0.60031` | `0.05742` | **`0.86104`** | `0.65388` | `0.60012` | `0.04220` |
| **5-Map (ex-Nuke)** | **`m3_aux_only_plus`** | `0.60056` | `0.06155` | `0.85928` | **`0.63965`** | `0.61910` | `0.06737` |

Individual `m3_aux_only_plus` seeds (6-map `all`): Risk AUROC = `0.62777` (`s=0`), `0.61429` (`s=1`), `0.62302` (`s=42`), mean `0.62169`, `ens` `0.63032`; Risk LogLoss mean `0.63965`, Risk ECE mean `0.08124`. (Compare `m3_aux_only` single-seed Risk AUROC mean `0.64533`.)

### 3.2 Quiet Subset (`n = 12,105` 6-map / `n = 10,171` 5-map, `ens`)

| Scope | Model | Belief CE ↓ | Belief ECE ↓ | B2 ↑ | Risk AUROC ↑ | Risk LogLoss ↓ | Risk ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| **6-Map Quiet** | `tok_u3d_plus` | `0.55344` | `0.08165` | `0.73179` | **`0.61463`** | **`0.57198`** | `0.04974` |
| **6-Map Quiet** | `m3_aux_only` | `0.53857` | `0.05996` | **`0.77325`** | `0.60948` | `0.57428` | **`0.04507`** |
| **6-Map Quiet** | **`m3_aux_only_plus`** | **`0.53496`** | `0.06012` | `0.76574` | **`0.59253`** | `0.59711` | `0.08063` |

### 3.3 Per-Map 6-Fold `ens` Risk AUROC (`all`)

| Model | `de_ancient` | `de_anubis` | `de_dust2` | `de_inferno` | `de_mirage` | `de_nuke` |
|---|---:|---:|---:|---:|---:|---:|
| `tok_u3d_plus` | `0.63990` | **`0.64397`** | **`0.67363`** | `0.64558` | **`0.69328`** | `0.61891` |
| `m3_aux_only` | `0.63929` | `0.62941` | `0.66302` | **`0.64635`** | `0.69132` | **`0.62149`** |
| `m3_aux_only_plus` | `0.63250` | `0.62200` | `0.63247` | `0.63133` | `0.67996` | `0.58368` |

---

## 4. Paired Cluster Bootstrap & Pre-Registered CP1 Gate Verdict (`seed=61473`, 10,000 draws)

| Paired Contrast (`6-Map all ens`) | Risk AUROC Δ [95% CI] | Belief CE Δ [95% CI] | Risk LogLoss Δ [95% CI] | Risk ECE Δ [95% CI] |
|---|---:|---:|---:|---:|
| **`m3_aux_only_plus − m3_aux_only` (Cond A)** | **`-0.01816 [-0.02517, -0.00982]`** | `-0.00014 [-0.00119, +0.00093]` | `+0.01844 [+0.01452, +0.02175]` | `+0.02258 [+0.01568, +0.02982]` |
| **`m3_aux_only_plus − tok_u3d_plus` (Cond B)** | **`-0.02222 [-0.02667, -0.01652]`** | **`-0.01961 [-0.02212, -0.01693]`** | `+0.02045 [+0.01749, +0.02273]` | `+0.02708 [+0.01890, +0.03382]` |
| `m3_aux_only_plus − tok_u3d` | `-0.01893 [-0.02447, -0.01203]` | `-0.01558 [-0.01820, -0.01261]` | `+0.01875 [+0.01521, +0.02154]` | `+0.02252 [+0.01511, +0.02953]` |
| `m3_aux_only_plus − m2` | `-0.01156 [-0.01770, -0.00438]` | `-0.00330 [-0.00413, -0.00257]` | `+0.01642 [+0.01289, +0.01935]` | `+0.02606 [+0.02090, +0.03111]` |

- **Condition A** (`lo(Risk AUROC(Aux_plus) - Risk AUROC(Aux)) > 0`): **`-0.02517 <= 0`** → **FAIL**.
- **Condition B** (`estimate(Risk AUROC(Aux_plus) - Risk AUROC(tok_u3d_plus)) >= -0.001`): **`-0.02222 < -0.001`** → **FAIL**.
- **Overall Gate Verdict**: **`gate_pass = false`**.

---

## 5. Mechanism Diagnosis & Decision

Inspection of the 18 training validation histories is consistent with risk-head overfitting on source folds, without attributing the failure to any specific covariate group or claiming the shared backbone is unaffected:
- On source validation splits (`2023–2024`, leave-one-map-out), mean `risk_loss` was lowest at **epoch 1 (`0.63547`)** and increased monotonically under joint-loss model selection (`best_joint_ep` mean `13.72`: `risk_loss=0.64637`; epoch 20: `0.65917`).
- Because `joint_loss` (`risk_loss + belief_ce + 0.5*cluster_bce + 0.5*dist_loss`) continues decreasing across epochs 9–19 as auxiliary tasks improve, joint checkpoint selection retains epochs where the dense `extra_enc -> risk_head` MLP has overfit source validation risk.
- On the `2025` development set, `m3_aux_only_plus` achieved a 3-seed ensemble Belief CE of `0.62114` (`m3_aux_only_plus − m3_aux_only = -0.00014 [-0.00119, +0.00093]`); note that `0.62114` is a dev-ensemble score (not an epoch-invariant validation curve), and a zero-spanning Belief CE contrast does not prove effects are isolated strictly to the fusion path because joint training propagates risk gradients into the shared Transformer backbone.
- Tree-based GBDT (`tok_u3d_plus`, fixed `CatBoostClassifier` with `iterations=60, depth=4, lr=0.1, l2_leaf_reg=5`) ingests the same `146`-column `baseline.npz` geometric/kinematic/timing summary statistics (`base + pub + local`) + token summaries cleanly, whereas naive end-to-end MLP fusion under the shared 20-epoch joint LR schedule overfits cross-map risk.

**CP1 Decision (Per Pre-Committed Stop Rule)**:
1. **Terminate static tabular fusion immediately** — do **not** run 55s `m3_aux_only_plus` and do **not** introduce hyperparameter searches or structural variants.
2. Freeze the core neural comparison set as `m1, m2, m3_nodist, m3_aux_only, m3` (plus `tok_u3d, tok_u3d_plus` tree baselines) for **CP2 2026 Pre-Registration (`docs/exploration/CONFIRM_2026_PREREG.md`)**, while recording `m3_aux_only_plus` honestly as a pre-registered negative engineering ablation explaining why dense static-summary MLP fusion hurts cross-map neural risk calibration under this protocol.
