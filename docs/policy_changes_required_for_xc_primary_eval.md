# Required Governance Policy Updates for XC-Primary Evaluation Design

> **Status:** Proposal / documentation only. **No policy YAML files or owner-approval metadata (`owner_approved`, `approved_by`, `approval_date`) were modified.** Re-approval by the project owner is required before activating these changes in gated training runs.

## Why Policy Revisions Are Needed

The existing five active policies (`configs/training/*.yaml`, approved `2026-12-22`) were written around Dataset v1 (`run_20261220T071549Z`) **pooled** 5-fold CV using Stage 6's instance-level `split_group_id`. The Dataset Confounding Audit (`DATASET_CONFOUNDING_AUDIT.md`) verified that:

1. **All 3,031 Rwandan clips** were singleton `split_group_id`s in Stage 6, leaking all 21 multi-clip `(species, date, tail)` streams across `train`, `validation`, `locked_test`, and all 5 development folds.
2. **88 / 231 Xeno-canto recordists** (`927 / 1,414` instances, 65.6%) cross `split_role`, and `90` cross `development_fold` (plus ISO-8601 timestamps and year-only dates bypassed Stage 4's `YYYY-MM-DD` regex).
3. **Pooled `metadata_plus_duration` hits macro-AP = `0.97718`**, making pooled metrics unusable as a headline species-discrimination benchmark.
4. **Rwandan `village_weaver` is effectively a single-stream cohort** (`1,064 / 1,065` clips from `240625 tail=56`), and `raw_tail_token` has **zero source-metadata confirmation** across all 3,031 Rwandan files.

## Required Changes by Policy File (Do NOT Edit Approval Metadata Without Owner Sign-Off)

### 1. `configs/training/development_cv_policy.yaml`
- **Add / bind grouping overlay:** Reference `releases/grouping_overlay_v2_0_0` (`grouping_overlay_version: "2.0.0"`, `overlay_manifest_sha256`), switching `group_key` from `"split_group_id"` to `"overlay_group_id"` and fold assignment from frozen Stage 6 `development_fold` to `overlay_development_fold` (`xc_grouping_mode: "recordist_and_session"`).
- **Separate fold support floors by cohort:** The current pooled floors (`minimum_positive_groups_per_target_fold: 150`, `minimum_negative_groups_per_target_fold: 180`, `minimum_positive_hours_per_target_fold: 0.20`, `minimum_negative_hours_per_target_fold: 1.00`) cannot be evaluated meaningfully on a pooled confounded set. Define explicit **within-Xeno-canto** support floors reflecting actual recordist-grouped XC dev counts (especially `red_billed_quelea`, which has only `41` screen-complete XC dev positives across ~20–25 recordists, i.e., ~4–8 groups/fold).
- **Explicitly document v1.0.0 `locked_test` contamination:** Record that Dataset v1 `run_20261220T071549Z`'s `locked_test` shares **every** multi-clip Rwandan stream with `train`/`validation`; a genuinely independent held-out test set requires either new field recordings or a re-split v2 release (noting RW Weaver cannot span both train and test with Dataset v1 alone).

### 2. `configs/training/selection_policy.yaml`
- **Change `primary_metric`:** Promote `"within_xc_macro_average_precision"` (computed strictly on `source_cohort == "xeno-canto"` target vs clean-negative rows under `overlay_development_fold`) over pooled `"macro_average_precision"`.
- **Restrict threshold tuning:** Specify `threshold_source: "xeno-canto_oof_only"` so thresholds are fit strictly via nested out-of-fold CV inside Xeno-canto and frozen before cross-source evaluation.
- **Add separate cross-source reporting gates (non-pooled):**
  - Rwandan recall per species, `rwtrain` vs `rwtest`, and per-stream (with mandatory `leave_node_out_supported: false` disclosure for all three species and single-stream warning for `village_weaver`).
  - ESC-50 false-positive rate (`false_positive_rate`), FP count, and `fp_per_hour` at XC-derived thresholds.
- **Update `minimum_support.per_target_per_cohort_both_classes`:** Currently `50` honestly blocks `red_billed_quelea` (`41` screen-complete XC dev positives). Either **keep `50`** (continuing to honestly block teacher qualification until more XC/field `red_billed_quelea` recordings are acquired — recommended for thesis integrity) or explicitly authorize an exploratory diagnostic tier with a lower floor and clear limitations.
- **Re-baseline `shortcut_gate.baseline`:** Compare candidate models against **within-XC** `within_xc_all_non_species_shortcuts` / `within_xc_low_activity_ltas` / `within_xc_metadata_plus_duration` on identical `overlay_development_fold`s rather than pooled `metadata_plus_duration` (`0.977`).
- **Demote pooled metrics:** Mark pooled AP/AUC/F1 strictly as secondary diagnostic metadata (`pooled_is_headline_metric: false`).

### 3. `configs/training/shortcut_policy.yaml`
- **Expand implemented shortcut allowlists** to match `biocase_training.shortcuts.confounding_audit`:
  - Add `bit_rate_bps` (MP3 vs WAV / encoder shortcut)
  - Add `xc_country` (geographic/habitat soundscape shortcut inside Xeno-canto)
  - Add `recordist` (equipment/site shortcut diagnostic comparing v1 vs overlay v2.0.0 folds)
  - Add `active_fraction`, `low_fraction`, `medium_fraction`, `high_fraction`, `peak_tier` (call-density/activity shortcuts)
  - Flag digital-zero sentinel values (`noise_floor_dbfs <= -200.0`) explicitly in diagnostics.
- **Add `bandwidth_only` and `within_xc_all_non_species_shortcuts` probes** alongside existing probes.
- **Update `practical_delta_macro_ap`:** Re-evaluate the margin specifically on **within-XC** baseline headroom (currently `within_xc_metadata_plus_duration` ≈ `0.35` on v1 folds; see `DATASET_CONFOUNDING_AUDIT.md` for exact `overlay_v2_0_0` numbers).

### 4. `configs/training/training_label_policy.yaml`
- **Keep unchanged (verified safe):**
  - Keep the three target IDs (`red_billed_quelea`, `village_weaver`, `common_bulbul`).
  - Keep `unknown_is_not_negative: true`, `allow_cross_target_negatives: false`, `allow_silver_window_loss: false`, `allow_human_localized_window_loss: false`.
  - Keep `incomplete_screen_policy: "exclude"`.
  - Keep `unknown_provenance_policy: "retain_disclose"` for cross-source RW recall testing (or create a separate XC-only training arm with `unknown_provenance_policy: "exclude"` for clean within-XC ablations!).
- **Recommended new arm flag:** Add an explicit `training_cohort_scope` toggle (`"xeno_canto_only"` vs `"all_permitted_with_rw_domain_disclosed"`) so XC-only discrimination training can be cleanly compared against XC+RW domain-augmented training without conflating source confounding.

### 5. `configs/training/exposure_policy.yaml`
- Keep `allow_kaggle_private_audio_upload: false` and `approved_pretrained_checkpoints: []` unchanged until external licenses and SHA-256 hashes are verified.
- Note that `FarmMonitoring_2024_Cloned_v9` exposure remains `documented_overlap` on `rwtrain` and `possible_overlap` on `rwtest` (now confirmed to be an ~80/20 random clip-level split of the exact same streams).

## Implementation Notes on Fail-Closed Validators

The Pydantic policy schemas, cross-policy validators, execution gates, and Phase 4–8 pipelines (`src/biocase_training/labels/policy.py`, `src/biocase_training/training/trainer.py`, `src/biocase_training/training/mil_runner.py`, `src/biocase_training/training/encoder_benchmark.py`, `src/biocase_training/training/teacher_pipeline.py`, `src/biocase_training/distillation/oof_align.py`, and `src/biocase_training/cli.py`) now support **both**:
- Legacy Dataset v1 (`split_group_id`, `development_fold`, pooled `macro_average_precision`) policies so existing approved artifacts and regression tests remain unchanged.
- Overlay v2.0.0 + XC-primary policies (`group_key: "overlay_group_id"`, `fold_col: "overlay_development_fold"`, `grouping_overlay_version: "2.0.0"`, `overlay_manifest_sha256: <64-hex>`, `primary_metric: "within_xc_macro_average_precision"`, `threshold_source: "xeno-canto_oof_only"`, `pooled_is_headline_metric: false`, XC-only `shortcut_gate.baseline`, expanded `shortcut_policy` allowlists, and actively enforced `training_cohort_scope` distinguishing `"xeno_canto_only"` training from `"all_permitted_with_rw_domain_disclosed"` training).

Cross-policy validators and Phase 1.5 / Phase 4–8 gates now fail closed if:
- `development_cv_policy.group_key` disagrees with `selection_policy.bootstrap.cluster_key`.
- `development_cv_policy.grouping_overlay_version` disagrees with `selection_policy.grouping_overlay_version`.
- `primary_metric: "within_xc_macro_average_precision"` is set without `threshold_source: "xeno-canto_oof_only"`, `pooled_is_headline_metric: false`, and an XC-only `shortcut_gate.baseline` — OR without an overlay v2 `development_cv_policy`.
- An overlay v2 `development_cv_policy` is paired with legacy pooled `selection_policy` settings or omits `v1_locked_test_contaminated: true`.
- Any grouping overlay policy omits `grouping_overlay_version`, a valid 64-hex `overlay_manifest_sha256`, or `--overlay-dir` / `grouping_overlay_path` (no silent fallback to legacy Stage 6 grouping).
- Any Phase 1.5 report, baseline audit, candidate summary, teacher freeze, checkpoint, or nested OOF artifact has a missing, stale, or mismatched `overlay_manifest_sha256`, `grouping_overlay_version`, `dataset_manifest_sha256`, or policy hash.

**Owner Sign-Off Required:** No approval metadata (`owner_approved`, `approved_by`, `approval_date`) in `configs/training/*.yaml` was modified. To activate the v2 overlay + XC-primary protocol in gated runs, the project owner must review and sign off the updated policy YAMLs and regenerate `phase-1-5-audit --overlay-dir releases/grouping_overlay_v2_0_0 --run-shortcut-baselines`.
