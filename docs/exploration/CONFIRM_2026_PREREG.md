# Pre-Registration & Frozen Protocol for 2026 Independent Confirmation (Protocol A)

## 1. Study Governance, Git Freeze & Checksum Pointers

- **Status**: Pre-registered BEFORE any `2026` data access (`output/tagnet/topo_utility/confirm_2026/` does not exist at freeze time; `output/stier_v1/*` has not been queried for `year == 2026`).
- **Evaluation Protocol**: **Protocol A — Zero-Retrain Cross-Year Inference**. All neural checkpoints (`heads.pt`) and CatBoost + fold preprocessor archives (`prep.npz` + `.cbm`) were frozen from `2023–2024` source-train/source-val splits prior to `2026` unsealing. No weights, scalers, epochs, hyperparameters, thresholds, or architectures are trained, fine-tuned, calibrated, or selected on `2026`.
- **Parent Code Checkpoint**: `0d1ae4d25d13543ee86e585eaf1529ec40704d45` (CP1 negative engineering ablation closure).
- **Frozen Freeze-Commit Pointer**: This CP2 freeze commit (committed prior to GPT CP2 review) is recorded as `frozen_git_sha` in `output/handoff/STATE.json`, together with the SHA-256 of this document (`prereg_sha256`).
- **Frozen Artifact & Asset Manifest**: [`docs/exploration/FROZEN_2026_MANIFEST.json`](FROZEN_2026_MANIFEST.json)
  - Manifest SHA-256: `99e3100482a280de993d27b8435cd903b446d2fd7844938142d869ce7b11a434`
  - `2023–2025` Development Index (`output/tagnet/topo_utility/dev/ready/index.csv`) SHA-256: `dc09e48993df4372dcd626fd57bb243015070f454a18b720d6a46cb4aee26eb8`
  - Execution script: `scripts/async_ct/confirm_2026.py` (enforces the fail-closed 7-condition gate `verify_unseal_gate()` prior to reading any `2026` parquet file).

---

## 2. Final Frozen Model Roster & Primary/Secondary Contrasts

No post-CP1 models (specifically `m3_aux_only_plus` terminated at CP1) are included in `2026` confirmation.

### 2.1 Models Evaluated at Each Horizon
- **`t = 40s`** (`7` models × `3` seeds + `ens`):
  - Neural (`d_model=96, n_layers=3, n_heads=4, dropout=0.1, encoding="prox_v2", epochs=20, bs=256, lr=1.5e-3, wd=1e-4`):
    - `m1` (`EventSetDirect`, `218,502` params/head; independent `belief` + `risk` heads)
    - `m2` (`AsyncTransDirect`, `331,362` params/head; independent `belief` + `risk` heads)
    - `m3_nodist` (`AsyncTransPrivBelief(use_dist_head=False)`, `331,842` params)
    - `m3_aux_only` (`AsyncTransPrivBelief(use_dist_head=True, aux_only=True)`, `337,047` params)
    - `m3` (`AsyncTransPrivBelief(use_dist_head=True, aux_only=False)`, `337,027` params)
  - Tabular GBDT (`CatBoostClassifier(iterations=60, depth=4, lr=0.1, l2_leaf_reg=5)`):
    - `tok_u3d` (`130` raw token-summary features -> `212` standardized+missingness-indicator cols)
    - `tok_u3d_plus` (`276` raw cols = `146` `baseline.npz` + `130` token-summary -> `373` standardized+indicator cols)
- **`t = 55s`** (`5` models × `3` seeds + `ens`):
  - Neural: `m2` (`331,362`), `m3_aux_only` (`337,047`), `m3` (`337,027`).
  - Tabular GBDT: `tok_u3d` (`130` raw -> `212` cols), `tok_u3d_plus` (`293` raw cols = `163` `baseline.npz` + `130` token-summary -> `405` cols).

### 2.2 Pre-Registered Scientific & Application Contrasts
Evaluated on **3-seed probability ensemble (`ens`)** as the primary arm (with individual seeds `0, 1, 42` and 3-seed `mean` reported alongside):
- **Primary Hypothesis Contrasts**:
  1. **Cross-Map Asynchronous Belief Advantage (`m3_aux_only − tok_u3d`, `m3 − tok_u3d`)**: Does the universal-3D `prox_v2` asynchronous Transformer achieve lower Belief Cross-Entropy (`CE ↓`) and Classwise `ECE ↓` than matched-input `tok_u3d` trees at both `t=40` and `t=55`? (Two-sided 95% cluster CI; directional hypothesis: neural < tree on Belief CE & ECE.)
  2. **Privileged Multi-Task Representation Gain (LUPI, `m3_aux_only − m2`)**: Does adding training-time privileged supervision (`belief`, `cluster`, per-CT `enemy_distance`) improve Risk AUROC (`↑`) and Belief CE (`↓`) at `t=40`, and does the `t=55` Risk AUROC gain replicate or attenuate toward zero as observed in `2025` dev?
  3. **Explicit Belief Bottleneck Contribution (`m3 − m3_aux_only`)**: Conditional on shared multi-task LUPI training, does explicitly feeding predicted `belief_prob, cluster_prob, threat_summary` into `risk_head` alter Risk AUROC (`↑`), Belief CE (`↓`), or Two-Cluster B2 (`↑`) at `t=40` or `t=55`? (Strict two-sided 95% CI; `2025` dev showed zero/negative Risk AUROC difference.)
- **Secondary Mechanistic & Reference Contrasts**:
  - `m3 − m2`, `m3_aux_only − tok_u3d_plus`, `m3 − tok_u3d_plus`, `tok_u3d_plus − tok_u3d`; plus at `t=40` only: `m3_aux_only − m3_nodist`, `m3 − m3_nodist`, `m2 − m1`, `m1 − tok_u3d`.

---

## 3. Frozen Checkpoints, CatBoost Persistence & Parity Verification

All individual archive paths and exact SHA-256 digests are listed in [`FROZEN_2026_MANIFEST.json`](FROZEN_2026_MANIFEST.json):
- **Neural Checkpoints (`144` zip archives total)**:
  - `40s`: `72` zips in `output/tagnet/topo_utility/dev/causal_v1/t4_40_prox_v2/returns/f{0..5}_{m1,m2,m3_nodist,m3}_{0,1,42}.zip` + `18` zips in `t4_40_aux_v1/returns/f{0..5}_m3_aux_only_{0,1,42}.zip`.
  - `55s`: `54` zips in `output/tagnet/topo_utility/dev/causal_v1/t4_55_prox_v2/returns/f{0..5}_{m2,m3_aux_only,m3}_{0,1,42}.zip`.
- **Persisted CatBoost Checkpoints & Preprocessors (`24` zip archives / `288` `.cbm` trees)**:
  - Rebuilt strictly from `2023–2024` `train` splits via `scripts/async_ct/freeze_catboost.py` under `output/tagnet/topo_utility/dev/causal_v1/frozen_cat_v1/t{40,55}_{tok_u3d,tok_u3d_plus}_{map}.zip`.
  - Each zip contains fold-local pure-NumPy `prep.npz` (`CatPrep`: train-only column finite filter, median imputation, binary missingness indicator, train-only z-score scaling), 12 `.cbm` models (`{0,1,42} × {belief, two0, two1, risk}`), and `receipt.json`.
  - **2025 Dev Disk-Reload Parity Audit**: All `24/24` archives reloaded from disk achieved **`max_abs_diff = 0.000e+00`** (`< 1e-7`) against saved `fair40_v1` and `fair55_v1` `2025` dev predictions.

---

## 4. Map-Fold, Seed & Inference Mapping

Each `2026` target-map window is evaluated zero-retrain using the frozen `2023–2024` checkpoint trained with that target map held out (`leave-one-map-out`, `fold_idx` aligned to `MAPS = ("de_ancient", "de_anubis", "de_dust2", "de_inferno", "de_mirage", "de_nuke")`):
- `de_ancient` (`fold_idx=0`) -> `f0_*_{0,1,42}` and `t{t}_*_de_ancient.zip`
- `de_anubis` (`fold_idx=1`) -> `f1_*_{0,1,42}` and `t{t}_*_de_anubis.zip`
- `de_dust2` (`fold_idx=2`) -> `f2_*_{0,1,42}` and `t{t}_*_de_dust2.zip`
- `de_inferno` (`fold_idx=3`) -> `f3_*_{0,1,42}` and `t{t}_*_de_inferno.zip`
- `de_mirage` (`fold_idx=4`) -> `f4_*_{0,1,42}` and `t{t}_*_de_mirage.zip`
- `de_nuke` (`fold_idx=5`) -> `f5_*_{0,1,42}` and `t{t}_*_de_nuke.zip`
- **Ensembling**: For each model and each of the 6 predicted probabilities (`p0, p1, p2, two0, two1, risk`), equal-weight average `ens = (seed_0 + seed_1 + seed_42) / 3`.

---

## 5. Frozen Token Encoding, Feature Order & Missingness Rules

- **Public Token Stream (`20` cols)**: `kind, subtype, timestamp, age, slot, alive, ct_dead, t_dead, x, y, z, xy_valid, z_valid, A, B, ct, t, nearest, near_valid, frame_age`.
- **Unified 3D Input Transform**: Public distances `A, B` (`cols 13:15`) computed using `topology(xyz, anchors[map_name], nuke=False)` on all 6 maps (no `|dz|>110 -> -1` clipping on input tokens). Raw XYZ columns `8:11` are explicitly zeroed prior to neural/tree inference. Neither `privileged.npz` nor oracle targets are loaded during model inference.
- **Neural Feature Map**: `prepare_token_inputs(..., encoding="prox_v2")` (`22` continuous node features, `9` pairwise relational edge features, slot-permutation invariant pooling).
- **Ground-Truth Labels (`privileged.npz`)**: Constructed identically to `2023–2025` (`export_v1.py`): `counts/belief` use `topology(..., nuke=(name=="de_nuke"))` for true opponent site occupancy (`A, B, other`, radius `TAU=0.38`); `cluster = counts[:, :2] >= 2`; `risk` = any `(t, t+15]` CT victim killed by a T attacker.
- **CatBoost Preprocessing**: `tok_u3d` (`extract_token_summary` 130 cols) and `tok_u3d_plus` (`base + pub + local + tok`, `276` cols at 40s / `293` cols at 55s) transformed strictly through the frozen `2023–2024` fold-local `prep.npz` (handling any unseen `2026` NaNs via frozen train-fold column medians without refitting).

---

## 6. 2026 Cohort Inclusion & Exclusion Criteria (`t = 40s` and `t = 55s`)

Strictly matching `scripts/topo_utility/cohort.py` + `scripts/async_ct/audit_observability.py::targets`:
1. **Year & Overlap Lock**: `year == 2026` only (`pd.read_parquet(..., filters=[("year", "==", 2026)])`), strictly disjoint from `2023–2025` on `map_uid`, `match_id`, and `event_id`.
2. **Cohort Eligibility**: Exclude V1 excluded series (`datasets/selections/ct_v2_stier.json` + CSV manifests); retain `MAPS` only; `legal == True` and `ambiguous == False`; `ct_n == 5` and `t_n == 5`; `freeze_end >= 0` and `end > freeze_end + 1280`; exact 10-slot roster; complete 5v5 finite positions at `t in (10, 15, 20)` without resurrection or zero-CT rounds.
3. **Horizon Risk Window (`t in {40, 55}`)**: Round alive past `t` (`end > freeze_end + 64*t`) and not planted by `t` (`~plant.le(t)`); valid 5v5 snapshot at `t` with `>=1` live CT, `>=1` live T, finite live XYZ, and exact alignment with known kill clock; zero unresolved kills in `(-inf, t]` (for victim side) or `(t, t+15]` (for victim or CT-victim attacker); zero `(t+15)` future CT-snapshot mismatch conflicts on rounds lasting `>= t+15`.
4. **Quiet Subset**: Indicator `quiet = ~rid.isin(prior.rid)`, i.e., rounds with zero recorded kills in `[0, t]`.

---

## 7. Endpoints, Metrics & Statistical Reporting Protocol

- **Weighting**: Series inverse-window weighting `w = 1 / match_window_count` within each map and subset, followed by **6-map equal-weight macro averaging** (primary) and **5-map ex-Nuke** (`de_ancient, de_anubis, de_dust2, de_inferno, de_mirage`) sensitivity analysis, plus full per-map breakdown, on both `all` and `quiet` cohorts.
- **Endpoints**:
  - Belief Distribution: **Cross-Entropy (`ce ↓`)**, **Classwise ECE (`ece ↓`)**, Multi-class Brier (`multi ↓`), per-class CE decomposition (`ce_A, ce_B, ce_other`).
  - Site Concentration: Two-plus T on A (`two0` AUROC ↑) & Two-plus T on B (`two1` AUROC ↑).
  - Defensive Risk (`15s` CT casualty by T): **Risk AUROC (`auc ↑`)**, **Log Loss (`loss ↓`)**, **Brier (`brier ↓`)**, `risk_ece ↓`.
- **Uncertainty**: `10,000`-draw paired **event-cluster multinomial bootstrap** (`seed = 61473`) shared across all models (`2.5%` and `97.5%` quantiles of valid finite draws). Both event-sampling CIs and 3-seed training spread (`min–max` / `mean`) are reported separately.

---

## 8. Anomaly Handling, Stop Rules & Interpretation Guardrails

- **Pre-Evaluation Abort / Anomaly Rules**:
  - Any overlap in `map_uid`, `match_id`, or `event_id` with `2023–2025` -> immediate abort.
  - Missing any of the 6 maps or lacking binary `risk` support (`pos > 0` and `neg > 0`) in either `all` or `quiet` at either `t=40` or `t=55` -> immediate preflight abort prior to any model inference (including when reusing an existing `export_receipt.json`), without dropping maps or altering cohorts.
  - Non-finite inputs/outputs or wrong `baseline.npz` dimension (`!= 146` at 40s or `!= 163` at 55s) -> immediate abort.
  - Any violation of the 7-condition `verify_unseal_gate()` -> `PermissionError`, zero `2026` reads.
- **Bootstrap Validity Guard**: Once original `all` and `quiet` cohorts pass preflight binary support across all 6 maps, if any bootstrap resample cell or contrast has `valid < 9,500` draws (e.g., an event-sparse single map or quiet sub-cell losing positives in resamples), point estimate is reported and `95% CI` bounds are suppressed (`NaN`, not dropped). **No map (including `de_nuke`) may be removed from primary 6-map results.**
- **Strict No-Feedback & Honest Claims Rules**:
  - **Zero feedback**: Prohibited from tuning thresholds, reweighting ensembles, adding models, changing encodings, or redefining cohorts after viewing `2026` outputs.
  - **Confidence intervals crossing zero** MUST NOT be described as "statistically equivalent" or "non-inferior".
  - Any null results, attenuations, or sign reversals on `2026` MUST be reported prominently alongside positive results in `CONFIRM_2026_REPORT.md` and `PAPER_FINAL_SUMMARY.md`.
