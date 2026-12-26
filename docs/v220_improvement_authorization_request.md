# BioCASE v2.2.0 — Improvement & Pretrained Encoder Authorization Request

## Current Verified Baseline (Immutable)
- **Experiment:** `baseline_mil_v1` (v2.1.0 Phase 4, CRNN + mean-MIL, FP32, 3 seeds × 5 folds × 30 epochs)
- **Source commit:** `1076583cba82450940e14ac78fd0bcc982469629` (finalized on `main` via PR #16 `018e5fd` & PR #17 `9aef826`)
- **Primary Within-XC Macro-AP:** **`0.70364`** (95% CI `[0.63194, 0.79037]`) — passes all 10/10 non-species shortcut baselines
- **Within-XC Macro-F1:** **`0.69057`** (Micro-F1: `0.88034`, Macro-ROC-AUC: `0.89919`, target: **`> 0.90`**)
  - `red_billed_quelea`: F1 `0.55172` | AP `0.48398` | RW recall `0.43346` | ESC-50 `198.87 FP/hr`
  - `village_weaver`: F1 `0.76221` | AP `0.82495` | RW recall `0.88177` | ESC-50 `275.29 FP/hr`
  - `common_bulbul`: F1 `0.75779` | AP `0.80199` | RW recall `0.78282` | ESC-50 `379.34 FP/hr`
- **Audit report:** `reports/model_training/v2_1_0/phase_4_independent_evaluation_audit.md`

## Why Explicit Owner Authorization Is Required to Continue
`configs/training/v2_1_0_xc_primary/training_authorization.yaml` (dated `2026-12-25`) currently authorizes **only** `phase_4_task_trained` with:
- `training_cohort_scope: xeno_canto_only`
- `balancing_strategy: none`, `per_target_loss_weights: {1.0, 1.0, 1.0}`
- `baseline_mil.yaml` SHA-256 locked (`f5fe008c...`)
- `pretrained_benchmarking`, `pretrained_teacher_selection`, `teacher_distillation`, and `locked_test_evaluation` explicitly listed under `unauthorized_activities`.

Because reaching **Macro-F1 > 0.90** from `0.69057` requires addressing both **Quelea positive scarcity (`n=41` XC positives)** and **non-bird background rejection (`199–379 FP/hr` on ESC-50)**, owner approval is requested for a versioned **v2.2.0** policy authorizing the controlled experiment suite in `reports/model_training/v2_1_0/phase_5_experiment_registry.json`:

1. **`EXP-01`–`EXP-03` (Task-trained ablations on Kaggle GPU):** MIL pooling (`attention`, `top_k_mean`, `log_sum_exp`), imbalance-aware loss (`pos_weight` / focal) + nested OOF calibration, and richer log-mel/ResNet-CRNN configurations.
2. **`EXP-04` (Leakage-safe ESC-50 hard negatives):** Authorize a versioned cohort split grouped by `esc50_freesound_id` / `esc50_fold` so training sees non-bird negatives while strictly preserving untouched ESC-50 evaluation folds.
3. **`EXP-05` (Pretrained bioacoustic encoders — highest expected gain toward Macro-F1 > 0.90):** Authorize `pretrained_benchmarking` (e.g., BirdNET+ V3.0.1 / Perch v2 / Bird-MAE in FP32) with full exposure-matrix disclosure (`documented_overlap` / `possible_overlap` on Xeno-canto), plus optional fine-tuning or distillation into a compact FP32 model.
4. **Locked-test access remains `false`** until a single frozen winning FP32 candidate is selected and separately approved for the one-shot final evaluation (`EXP-06`).

## Decisions Requested From Owner
- [ ] Approve **Option A**: `EXP-01`–`EXP-03` only (new versioned config/loss policy, keep `xeno_canto_only`).
- [ ] Approve **Option B (Recommended)**: `EXP-01`–`EXP-05` (adds leakage-safe ESC-50 hard negatives + FP32 pretrained bioacoustic encoder benchmarking/transfer learning while keeping `locked_test_access: false`).
- [ ] Specify approved pretrained checkpoint IDs/sources (if Option B is approved) for `exposure_policy.yaml`.
