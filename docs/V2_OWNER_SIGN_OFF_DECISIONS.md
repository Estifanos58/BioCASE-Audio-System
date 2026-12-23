# BioCASE v2 XC-Primary Owner Decision & Sign-Off Document

> **Status:** Approved by project owner **Estifanos Kebede** on `2026-12-23` (recorded at explicit owner request). The 5 active v2 policy files in `configs/training/v2_xc_primary/` are set to `version: "2.0.0"`, `owner_approved: true`, `approved_by: "Estifanos Kebede"`, `approval_date: "2026-12-23"`. `cross_target_experiment_policy.yaml` remains disabled (`enabled: false`, `owner_approved: false`). Existing Dataset v1 approval records in `configs/training/*.yaml` were **not** modified.

## 1. Summary of Technical Decisions Made (Conservative Defaults)

| Decision | Chosen Default | Rationale | Consequences |
|---|---|---|---|
| **Grouping & CV Protocol** | `grouping_overlay_version: "2.0.0"` (`overlay_group_id`, `overlay_development_fold`, `xc_grouping_mode: "recordist_and_session"`) bound to SHA-256 `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86` | Eliminates all 21 multi-clip Rwandan stream leaks and 88/231 Xeno-canto recordist leaks without modifying Dataset v1. Original Dataset v1 identifiers are preserved separately as `v1_split_group_id` and `v1_development_fold`. | Cannot run with legacy v1 policies or `--overlay-dir` alone; requires complete, owner-approved v2 policy bundle. |
| **Locked-Test Disclosure** | `v1_locked_test_contaminated: true` | All multi-clip Rwandan streams cross `train`/`validation`/`locked_test` in Dataset v1. | No unbiased leave-node-out field claims can be made from Dataset v1 `locked_test`. |
| **Training Cohort Scope** | `training_cohort_scope: "xeno_canto_only"` (exploratory default) | See Section 2 below for full comparison against `"all_permitted_with_rw_domain_disclosed"`. | Models fit strictly on dual-class `xeno-canto` audio; RW and ESC-50 are masked out during training (`in_training_scope=false`) and retained solely for separate cross-source diagnostics (`eval_only`). |
| **Primary Metric & Thresholds** | `primary_metric: "within_xc_macro_average_precision"`, `threshold_source: "xeno-canto_oof_only"`, `pooled_is_headline_metric: false` | Prevents ESC-50/RW source shortcuts (`0.977` pooled mAP) from dominating selection or shifting deployment thresholds. | `thresholds_oof` and `deployment_thresholds_oof` are strictly XC-only; pooled thresholds are demoted to `pooled_diagnostic_thresholds_oof`. |
| **Shortcut Gate Baseline** | `within_xc_all_non_species_shortcuts` (`practical_delta_macro_ap: 0.02`, paired 95% CI lower bound above margin) | Measures genuine acoustic species discrimination above encoder/country/activity/duration shortcuts inside Xeno-canto. | Stricter and scientifically honest selection bar; candidates must beat XC-only shortcuts on identical `overlay_development_fold`s. |
| **Quelea Support Floor** | `per_target_per_cohort_both_classes: 50` (UNCHANGED) | Screen-complete `red_billed_quelea` XC dev positives = `41 < 50`. Lowering this floor to force qualification would weaken thesis integrity. | Teacher qualification (`select-teacher`) remains **honestly blocked** until more independent `red_billed_quelea` recordings are acquired. |
| **Within-XC Fold Floors (Phase 1.5)** | `pos_groups >= 4`, `neg_groups >= 20`, `pos_hours >= 0.01`, `neg_hours >= 0.10` | Reflects realistic overlay v2.0.0 within-XC fold counts so exploratory training isn't artificially deadlocked by pooled RW counts. | Unblocks **exploratory** Phase 4 training once signed off, while teacher qualification remains gated by `50`. |
| **Safeguards** | `unknown_is_not_negative: true`, `allow_cross_target_negatives: false`, `allow_silver_window_loss: false`, `allow_human_localized_window_loss: false`, `allow_kaggle_private_audio_upload: false`, `approved_pretrained_checkpoints: []` | Preserves all existing scientific, legal, and provenance safeguards. | No unverified cloud uploads, pseudo-labels, cross-target negatives, or unpinned pretrained weights. |

## 2. Cohort Scope Evaluation: `xeno_canto_only` vs `all_permitted_with_rw_domain_disclosed`

- **Recommended Exploratory Default — `xeno_canto_only`:**
  - **Pros:** Trains solely inside the only dual-class cohort (`xeno-canto`). Eliminates gradient shortcuts where the model predicts "Rwandan 3.0s recording ⇒ target positive" or "ESC-50 ⇒ negative". Makes cross-source Rwandan recall and ESC-50 false-positive tests genuinely out-of-source.
  - **Cons:** Smaller training set, especially for `red_billed_quelea` (`41` screen-complete XC dev positives across ~20–25 recordists). May show lower raw recall on Rwandan field acoustics due to domain shift (which is honest and informative!).
- **Alternative (Deferred) — `all_permitted_with_rw_domain_disclosed`:**
  - **Pros:** Uses all 3,031 Rwandan clips (2,600+ dev) for positive examples.
  - **Cons:** Every Rwandan clip is positives-only (`0` negatives), `3.0 s` fixed duration, and zero metadata confirmation on filename tokens (`raw_tail_token`). Including them in training re-introduces severe source-to-label confounding unless matched target-domain Rwandan negatives are collected first.
- **Decision:** Default to **`xeno_canto_only`** for the primary v2 exploratory arm. Only run `all_permitted_with_rw_domain_disclosed` as a clearly labeled secondary ablation **after** baseline XC-only performance and cross-source RW recall are measured.

## 3. Policy Files Prepared (`configs/training/v2_xc_primary/`)

1. `configs/training/v2_xc_primary/training_label_policy.yaml`
2. `configs/training/v2_xc_primary/cross_target_experiment_policy.yaml`
3. `configs/training/v2_xc_primary/development_cv_policy.yaml`
4. `configs/training/v2_xc_primary/selection_policy.yaml`
5. `configs/training/v2_xc_primary/shortcut_policy.yaml`
6. `configs/training/v2_xc_primary/exposure_policy.yaml`

All 6 files pass technical and cross-policy validation with **zero technical issues**; the only remaining blockers are:
- `metadata.owner_approved: false` / unset `approved_by` / `approval_date` on each policy file.
- For Phase 5 only: `exposure_policy.approved_pretrained_checkpoints` is empty and `training_label_policy.pretrained_exposure_policy` is `not_applicable_task_trained`.

## 4. Exact Steps for Owner Sign-Off

To authorize **exploratory v2 training** (Phases 1.5 and 4 only; teacher qualification stays blocked by Quelea `41 < 50`):

1. Review the 6 YAML files in `configs/training/v2_xc_primary/`.
2. Set `metadata.owner_approved: true`, `metadata.approved_by: "<Your Name>"`, and `metadata.approval_date: "<YYYY-MM-DD>"` in the files you approve (leave `cross_target_experiment_policy.yaml` disabled with `enabled: false`).
3. Regenerate policy-, overlay-, and code-bound Phase 1.5 and baseline artifacts:
   ```powershell
   python -m biocase_training phase-1-5-audit `
     --release-root "..\biocase_dataset_v1_r2" `
     --policy-dir "configs\training\v2_xc_primary" `
     --overlay-dir "releases\grouping_overlay_v2_0_0" `
     --run-shortcut-baselines `
     --bootstrap-replicates 500
   ```
4. Update Kaggle Notebook execution `--policy-dir` to `configs/training/v2_xc_primary` when running the approved v2 workflow.
