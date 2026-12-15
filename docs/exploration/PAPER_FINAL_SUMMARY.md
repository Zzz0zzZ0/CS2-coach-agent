# Final Paper Summary: Cross-Map Asynchronous Opponent Belief Modeling Under Fog of War

## 1. Title & Research Question

- **Working Title**: *Cross-Map Opponent Belief Modeling and Defensive Risk Prediction Under Fog of War via Asynchronous Topological Transformers and Privileged Multi-Task Supervision*
- **Core Scientific Question**: In cross-map partially observable multi-agent tactical environments (`Counter-Strike 2`, zero-shot leave-one-map-out & series-disjoint transfer), does modeling asynchronous public event streams with dimensionless universal-3D topological encodings and training-time privileged opponent supervision (LUPI) improve hidden opponent state estimation, calibration, and downstream defensive casualty risk prediction?

---

## 2. Core Confirmed Scientific Claims & Explicit Evidence Boundaries

Points 1–3 and the cross-year `tok_u3d_plus` comparison in Point 4 below rest on pre-registered **Protocol A zero-retrain cross-year confirmation (`2026`, `20` events)** alongside `2025` exploratory development (`21` events). By contrast, `m3_aux_only_plus` (CP1), `tok_u3d_ratio`, and `m3_decoupled` referenced in Point 4 and §4.2 are **`2025` development diagnostics only** and did not enter `2026` confirmation:

1. **Asynchronous Topological Modeling Substantially Outperforms Matched-Input Tabular GBDT on Cross-Map Hidden Belief Estimation & Calibration**
   - Under identical public `u3d` event streams (with zeroed raw `XYZ` and zero slot identity), the asynchronous relational Transformer (`m3_aux_only` / `m3`) outperforms 3-seed matched `tok_u3d` CatBoost ensembles at both horizons in `2026` confirmation (`all 6-Map ens`):
     - **`t = 40s`**: Belief CE `-0.01009 [-0.01415, -0.00613]` (`5-Map ex-Nuke: -0.03434 [-0.03741, -0.03056]`), Classwise ECE `-0.01514 [-0.01753, -0.01284]`, B2 AUROC `+0.02330 [+0.01343, +0.03546]`, Risk LogLoss `-0.00357 [-0.00528, -0.00172]`.
     - **`t = 55s`**: Belief CE **`-0.02727` (`m3_aux_only`) / `-0.02961` (`m3`)** (6-Map CIs strictly below `-0.0235`; `5-Map ex-Nuke: -0.04541 / -0.04706`), ECE `-0.02129 / -0.02329`, B2 AUROC `+0.02209 / +0.02232`.
   - **Scope boundary**: A zero-shot cross-map belief transfer gap persists on vertically layered `de_nuke`, where trees retain lower single-map Belief CE/ECE than neural models (`40s`: `0.62602` vs `0.73715`; `55s`: `0.66662` vs `0.72423`). Removing the `nuke=True` public-token distance clipping (`|dz| > 110 -> -1`) prevented earlier catastrophic collapse (`40_u3d`), yet vertical label mapping on `de_nuke` remains harder to extrapolate zero-shot.

2. **Joint Training-Time Privileged Supervision (LUPI) Improves Early-Round Defensive Risk Ranking, With Small Point Estimates and Zero-Spanning CIs at `t=55s` in Both Years**
   - Comparing `m3_aux_only` (jointly trained with `belief`, `cluster`, and per-CT `enemy_distance` auxiliary heads, **without** passing predicted beliefs into `risk_head`) against `m2` (independent direct belief + risk heads):
     - **`t = 40s` (`all 6-Map ens`)**: `m3_aux_only − m2` Risk AUROC **`+0.00660 [+0.00276, +0.01027]`** (`2025` dev) and **`+0.00925 [+0.00542, +0.01295]`** (`2026` confirm; Risk LogLoss `-0.00520`, Risk Brier `-0.00237`, B2 `+0.01297`, `5-Map` Risk AUROC `+0.00933`), alongside pre-registered `2026` Belief CE **`-0.00169 [-0.00363, -0.00001]`** (unadjusted per-comparison 95% CI among multiple endpoints), Belief ECE `-0.00253 [-0.00437, -0.00131]`, and B2 `+0.01297 [+0.00706, +0.01835]`.
     - **`t = 55s` (`all 6-Map ens`)**: Point estimates are small with zero-spanning 95% CIs at `t=55s` in both years: `+0.00112 [-0.00259, +0.00480]` (`2025` dev) and `+0.00259 [-0.00158, +0.00618]` (`2026` confirm), and also span zero in `40s quiet` (`+0.00384 [-0.00392, +0.01095]` in `2026`). Because `t=40s` and `t=55s` evaluate different eligible cohorts and no formal horizon-interaction test was run, this difference across horizons cannot be attributed to public-event accumulation.
   - **Causal qualification**: `m3_aux_only − m2` measures the combined effect of joint multi-task privileged supervision (including shared backbone gradients and `joint_loss` validation selection) vs separate direct training; it does not isolate `dist_head` alone in `2026` (`m3_aux_only − m3_nodist` Risk AUROC `+0.00165 [-0.00041, +0.00361]`, though `m3 − m3_nodist` reached `+0.00246 [+0.00037, +0.00437]`).

3. **Explicit Belief Bottleneck Wiring Shows No Clear Risk-Ranking Benefit Beyond Joint Auxiliary Supervision**
   - At `t=40s`, `m3_aux_only` without explicit belief-to-risk wiring still achieved a `+0.00925 [+0.00542, +0.01295]` Risk AUROC gain over `m2` in `2026` (`+0.00660 [+0.00276, +0.01027]` in `2025` dev).
   - Adding explicit predicted belief, cluster, and local threat summary inputs into `risk_head` (`m3 − m3_aux_only`) showed **no clear Risk AUROC difference** at `t=40s` and a small negative difference at `t=55s`:
     - `40s`: `-0.00055 [-0.00158, +0.00086]` (`2025` dev), **`+0.00081 [-0.00094, +0.00259]`** (`2026` confirm; zero-spanning 95% CI establishes neither zero effect nor statistical equivalence), while decreasing B2 AUROC (`-0.00519` / `-0.00566`).
     - `55s`: **`-0.00135 [-0.00221, -0.00046]`** (`2025` dev), **`-0.00122 [-0.00234, -0.00012]`** (`2026` confirm; `quiet` `-0.00407`), though explicit coupling slightly improved `55s` Belief CE (`-0.00370` / `-0.00235`) and ECE (`-0.00228` / `-0.00199`).

4. **Representation Trade-Offs vs Static Tabular Baselines & Failure of Naive Dense MLP Fusion (`2025` Dev Diagnostic Only)**
   - Whereas `tok_u3d_plus` GBDT (`depth=4`) uses `baseline.npz` (`146` cols at 40s / `163` cols at 55s containing fixed-grid CT snapshots, pairwise spread, NAV shortest-path costs `[6 cols]`, and decayed own-utility history) to maintain a late-round `55s` Risk AUROC lead (`m3_aux_only − tok_u3d_plus`: `-0.00861` in `2025`, `-0.00625 [-0.01304, -0.00100]` in `2026`), at `t=40s` on `2026` `m3_aux_only − tok_u3d_plus` Risk AUROC is `+0.00031 [-0.00280, +0.00354]` (zero-spanning 95% CI: no clear difference detected; proves neither zero effect nor statistical equivalence) while neural models lead Belief CE & ECE.
   - In **`2025` development only** (did not enter `2026` confirmation), the pre-registered CP1 ablation `m3_aux_only_plus` concatenated the `146`-col static matrix via a joint MLP into `risk_head` and degraded `40s` Risk AUROC by `-0.01816 [-0.02517, -0.00982]` (`gate_pass = false`); source validation `risk_loss` rose after epoch 1 under joint-loss epoch selection, consistent with overfitting of the joint dense head to static covariates as a plausible explanation (rather than a proven cause).

---

## 3. Three-Stage Data Governance

| Stage | Years | Events | Windows (`40s` / `55s`) | Role & Usage Discipline |
|---|---|---:|---:|---|
| **Source Train / Val** | `2023–2024` | Disjoint series | 6 leave-one-map-out folds | Fit weights, `CatPrep` fold scalers, and `joint_loss` / `risk_loss` / `belief_ce` checkpoint epoch selection |
| **Exploratory Dev** | `2025` | `21` | `30,060` / `25,023` | Unified-3D encoding fix, `prox_v2` discovery, fair CatBoost controls, `m3_aux_only` ablation, CP1 `Aux_plus` stop |
| **Independent Confirm** | `2026` | `20` | `25,516` / `21,505` | **One-shot Protocol A zero-retrain CPU evaluation** (`frozen_git_sha 0fd5207`, `prereg 175dd5a`); zero tuning or feedback |

---

## 4. Master Evidence Ledger (`2025` Dev vs `2026` Confirm, 3-Seed `ens`, `all`)

### 4.1 Model Performance Summary (`6-Map all ens`)

| Horizon | Model | `2025` CE ↓ | `2026` CE ↓ | `2025` ECE ↓ | `2026` ECE ↓ | `2025` B2 ↑ | `2026` B2 ↑ | `2025` Risk AUC ↑ | `2026` Risk AUC ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `40s` | `tok_u3d` | `0.63672` | `0.62766` | `0.07867` | `0.07963` | `0.82822` | `0.81000` | `0.64926` | `0.65372` |
| `40s` | `tok_u3d_plus` | `0.64075` | `0.62996` | `0.08241` | `0.08120` | `0.82435` | `0.80736` | **`0.65255`** | `0.65583` |
| `40s` | `m1` | `0.63535` | `0.62781` | `0.06780` | `0.07028` | `0.82574` | `0.81695` | `0.63959` | `0.64652` |
| `40s` | `m2` | `0.62444` | `0.61925` | `0.06403` | `0.06702` | `0.83220` | `0.82033` | `0.64188` | `0.64688` |
| `40s` | `m3_nodist` | `0.62853` | `0.62241` | `0.06537` | `0.06766` | `0.83440` | `0.82687` | `0.64642` | `0.65448` |
| `40s` | `m3_aux_only` | **`0.62128`** | **`0.61756`** | `0.06132` | `0.06449` | **`0.84308`** | **`0.83330`** | `0.64848` | `0.65614` |
| `40s` | `m3` | `0.62165` | `0.61892` | **`0.06076`** | **`0.06389`** | `0.83789` | `0.82765` | `0.64793` | **`0.65695`** |
| `55s` | `tok_u3d` | `0.70645` | `0.70101` | `0.08886` | `0.08779` | `0.81196` | `0.80233` | `0.63309` | `0.64128` |
| `55s` | `tok_u3d_plus` | `0.71020` | `0.70215` | `0.09352` | `0.08950` | `0.81646` | `0.80693` | **`0.64105`** | **`0.64961`** |
| `55s` | `m2` | `0.67691` | `0.67346` | `0.07044` | `0.06845` | `0.81702` | `0.82134` | `0.63132` | `0.64077` |
| `55s` | `m3_aux_only` | `0.67588` | `0.67375` | `0.06833` | `0.06650` | `0.82371` | `0.82442` | `0.63244` | `0.64337` |
| `55s` | `m3` | **`0.67218`** | **`0.67140`** | **`0.06605`** | **`0.06451`** | **`0.82583`** | **`0.82465`** | `0.63109` | `0.64214` |

### 4.2 Consolidated Negative & Diagnostic Ablations (`2025` Dev Diagnostics Only — Excluded From `2026`)

| Ablation | Target Question | Key Outcome | Interpretation |
|---|---|---|---|
| `m3_decoupled` (`40s`) | Exploratory probe detaching both `h_pool` and predicted summaries before `risk_head` | Single-map (`de_nuke`), single-seed `2025` dev probe Risk AUROC = `0.5570` (not a 5-map macro average) | `2025` dev diagnostic only; because both `h_pool` and predicted summaries were detached while `risk_head` still received detached `h_pool`, this probe does not isolate predicted-probability sufficiency or establish `h_pool` gradient necessity. |
| `tok_u3d_ratio` (`40s`) | Does adding `ct/(ct+t)` & `nearest/(ct+t)` to trees close the `40s` CE gap? | `2025` dev Belief CE moved `0.63672 -> 0.64040` (did not close the gap) | `2025` dev diagnostic only; adding these two marginal ratio summaries did not close the CatBoost CE gap, which does not by itself localize which neural component drives the belief gain. |
| `m3_aux_only_plus` (`40s`, CP1) | Does appending `146`-col `baseline.npz` to `risk_head` pass CP1 gate on `2025` dev? | `2025` dev Risk AUROC `-0.01816` vs `Aux`, `-0.02222` vs `tok_u3d_plus`; `gate_pass=false` (excluded from `2026`) | `2025` dev diagnostic only; terminated per pre-registered stop rule. Rising source-val `risk_loss` after epoch 1 is consistent with overfitting as a plausible explanation (not a proven cause). |

---

## 5. Reproducibility & Verification Lineage

- **Commit Lineage (`exploration/topo-utility`)**:
  - `e89d6d3`: `40_u3d + prox_v2` encoding, 72-run T4 matrix (`m1, m2, m3_nodist, m3`).
  - `eb3048a`: Fair 40s 3-seed CatBoost baselines (`tok_u3d, tok_u3d_plus, tok_u3d_ratio`), P2 slicing, `m3_aux_only`.
  - `1135d86`: `55_u3d + prox_v2` 54-run T4 replication & 3-seed CatBoost controls.
  - `0d1ae4d`: CP1 `m3_aux_only_plus` negative ablation & pre-registered stop.
  - `0fd5207`: Frozen CP2 (`24/24` CatBoost persistence at `0.000e+00` 2025 parity, `FROZEN_2026_MANIFEST.json`, `CONFIRM_2026_PREREG.md`, 7-condition gate + 40s/55s `all`+`quiet` support preflight).
  - `5e4d63c`: One-shot Protocol A `2026` confirmation execution & initial report/summary archive (subsequently tightened per CP3 red-team review without altering frozen code, data, or metrics).
- **Automated Test Coverage**: `41 passed` (torch/sklearn/catboost venv) + `8 passed, 6 skipped` (no-torch CI parity) covering raw-XYZ/slot/padding invariances, zero gradient leakage, `CatPrep` parity, 7-condition gate fail-closed checks, preflight missing-map/single-class aborts, and synthetic bootstrap evaluation.
