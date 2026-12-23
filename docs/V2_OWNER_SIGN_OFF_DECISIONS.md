# BioCASE v2 XC-Primary Owner Decision & Governance Record

> **Approval Status (YAML Metadata Only — NOT a Cryptographic Signature):** Owner approval metadata was recorded at explicit owner request on `2026-12-23` in commit `ed2af513f2cf373441a4730948319c70867e3b0c` across the **5 active Phase 4 v2 policy files** in `configs/training/v2_xc_primary/` (`version: "2.0.0"`, `owner_approved: true`, `approved_by: "Estifanos Kebede"`, `approval_date: "2026-12-23"`). This is repository YAML approval metadata, **not** a cryptographically signed attestation. `cross_target_experiment_policy.yaml` remains disabled (`enabled: false`, `owner_approved: false`). Existing Dataset v1 approval records in `configs/training/*.yaml` were **not** modified.

> **Policy Approval ≠ Training Readiness:** Policy approval alone does **not** authorize training. Execution requires freshly regenerated, checksum-verified Phase 1.5 and shortcut baseline artifacts bound to the exact current Dataset v1 release, grouping overlay v2.0.0 SHA-256, v2 policy hashes, and live `training_code_fingerprint`.

## 1. Policy Bundle Status (`configs/training/v2_xc_primary/`)

| Policy File | Version | Status | Key Safeguard / Scope |
|---|---|---|---|
| `training_label_policy.yaml` | `2.0.0` | `owner_approved: true` | `training_cohort_scope: "xeno_canto_only"`; `unknown_is_not_negative`; cross-target & pseudo-labels disabled |
| `development_cv_policy.yaml` | `2.0.0` | `owner_approved: true` | `overlay_group_id` / `overlay_development_fold`, overlay SHA-256 `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`, `v1_locked_test_contaminated: true` |
| `selection_policy.yaml` | `2.0.0` | `owner_approved: true` | `within_xc_macro_average_precision`, `xeno-canto_oof_only`, `pooled_is_headline_metric: false`, Quelea floor kept at `50` |
| `shortcut_policy.yaml` | `2.0.0` | `owner_approved: true` | `practical_delta_macro_ap: 0.02`, expanded v2 allowlists, mandatory within-XC shortcut check |
| `exposure_policy.yaml` | `2.0.0` | `owner_approved: true` | `allow_kaggle_private_audio_upload: false`, `approved_pretrained_checkpoints: []` |
| `cross_target_experiment_policy.yaml` | `2.0.0-draft` | **Disabled** (`enabled: false`, `owner_approved: false`) | Zero verified clean cross-target negatives in Dataset v1 |

## 2. Technical Decisions & Consequences

| Decision | Chosen Default | Rationale | Consequences |
|---|---|---|---|
| **Grouping & CV Protocol** | Grouping overlay v2.0.0 (`xc_grouping_mode: "recordist_and_session"`) bound to `overlay_manifest.json` SHA-256 `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86` | Fixes all 21 multi-clip Rwandan stream leaks and 88/231 XC recordist leaks without mutating Dataset v1. Original IDs are preserved separately as `v1_split_group_id` / `v1_development_fold`. | `--overlay-dir` cannot bypass legacy v1 policies. All Phase 4/5/7/8 recording- and window-level OOF artifacts carry and validate both overlay and v1 provenance. |
| **Locked-Test Disclosure** | `v1_locked_test_contaminated: true` | All multi-clip Rwandan streams cross `train`/`validation`/`locked_test` in Dataset v1. | No unbiased leave-node-out field claims can be made from Dataset v1 `locked_test`. |
| **Training Cohort Scope** | `training_cohort_scope: "xeno_canto_only"` | Fits solely inside dual-class `xeno-canto`, preventing source-shortcut gradients from negatives-only ESC-50 and positives-only 3.0s Rwandan clips. | Training excludes RW/ESC-50 (`in_training_scope=false`); RW recall and ESC-50 FPR/FP-per-hour remain retained via separate `eval_mask` for cross-source diagnostics. |
| **Primary Metric & Thresholds** | `within_xc_macro_average_precision` + `xeno-canto_oof_only` thresholds | Prevents pooled source shortcuts (`0.977` mAP) from dominating selection or shifting deployment thresholds. | `thresholds_oof` and `deployment_thresholds_oof` are strictly XC-only; pooled thresholds are demoted to `pooled_diagnostic_thresholds_oof`. |
| **Shortcut Gate Baseline** | `within_xc_all_non_species_shortcuts` (`practical_delta_macro_ap: 0.02`, paired 95% CI lower bound > margin) | Measures genuine acoustic discrimination above XC-only metadata/activity/duration shortcuts. | Candidates must beat XC-only shortcuts on identical `overlay_development_fold`s. |
| **Quelea Support Floor** | `per_target_per_cohort_both_classes: 50` (UNCHANGED) | Screen-complete `red_billed_quelea` XC dev positives = `41 < 50`. | Phase 6 teacher qualification remains **honestly blocked** until more independent `red_billed_quelea` recordings are acquired. |
| **Within-XC Fold Floors (Phase 1.5)** | `pos_groups >= 4`, `neg_groups >= 20`, `pos_hours >= 0.01`, `neg_hours >= 0.10` | Grounded in realistic overlay v2.0.0 within-XC fold support. | Allows exploratory Phase 4 training once Phase 1.5 passes, without weakening Phase 6 teacher qualification. |

## 3. Remaining Restrictions & Readiness Separation

- **Phase 5 pretrained encoder benchmarks:** **BLOCKED** — `exposure_policy.approved_pretrained_checkpoints` is empty and `training_label_policy.pretrained_exposure_policy` is `not_applicable_task_trained`.
- **Phase 6 teacher qualification:** **BLOCKED** — `red_billed_quelea` has `41` screen-complete XC dev positives, below the unchanged floor of `50`.
- **Kaggle private audio upload:** **DISABLED** (`allow_kaggle_private_audio_upload: false`).
- **Cross-target negatives / silver / human-localized window losses:** **DISABLED**.
- **Phase 10 locked-test evaluation:** Separately controlled via Notebook 07, `FinalLockedTestPermit`, and shared one-shot lock.

## 4. Exact Command to Regenerate Bound Phase 1.5 & Shortcut Artifacts

```powershell
python -m biocase_training phase-1-5-audit `
  --release-root "..\biocase_dataset_v1_r2" `
  --policy-dir "configs\training\v2_xc_primary" `
  --overlay-dir "releases\grouping_overlay_v2_0_0" `
  --run-shortcut-baselines `
  --bootstrap-replicates 1000
```

## 5. Current development audit

The clean source revision `760c2ec601cdf9826c9e79a9b94beab6beb7d738` generated the bound shortcut suite and Phase 1.5 report. The suite is complete and verified. Phase 1.5 remains **blocked** because red-billed quelea fold 3 has 3 positive groups against the required 4. All 15 validation cells and their training complements are recorded in the report.

The single pre-specified, label-blind cohort/recording-count allocation also leaves fold 3 at 3 positive groups. Its diagnostic map and impact report are in `reports/model_training/fold_reallocation_audit/`. This allocation is unapproved and is not an overlay replacement. The approved overlay SHA remains unchanged. No further seed search was performed.

The approved allocation has 24 independent Quelea XC positive groups across 41 screen-complete recordings. Resolving the fold-3 deficit requires at least one additional independent positive group assigned under an approved future release and grouping process. The separate 50-group teacher qualification floor requires at least 26 additional independent XC positive groups, with adequate negatives and all other gates still satisfied. Any new release or overlay requires explicit review and approval.
