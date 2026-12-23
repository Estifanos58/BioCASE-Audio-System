> **Historical v1 record.** The decisions below were approved on 2026-12-22. Current v2 XC-primary approvals dated 2026-12-23 are recorded in [the v2 sign-off](docs/V2_OWNER_SIGN_OFF_DECISIONS.md). The v2 overlay and its support floors remain unchanged.

# BioCASE — Owner Decisions Resolution Report (All 59 Decisions)

**Dataset Release:** `run_20261220T071549Z` (`1.0.0`, schema `1.4`, `manifest_sha256=bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`)  
**Development Pool Audited (Read-Only, `locked_test` Excluded):** `train` (`3,798`) + `validation` (`814`) = **`4,612` permitted instances (`13,836` target-label rows)**  
**Status Summary:**
- **Technically Resolved and Owner-Approved:** `44 / 59` technical decisions; all `15 / 15` formal approval fields are now signed off by the project owner on `2026-12-22` across the 5 active policies.
- **Remaining External/Downstream Requirements:** Kaggle private audio upload authorization remains disabled (`false`) pending source-license/platform verification; Phase 5 pretrained checkpoint SHA-256 & license pinning remains empty (`[]`); Phase 9 hardware specification and Phase 10 one-shot locked-test permit remain future requirements.
- **Phase 4 (`train-mil` CRNN+MIL) Status:** **Policy approvals COMPLETE. Execution remains gated on a fresh passing Phase 1.5 audit using the updated policy hashes, current release preflight, and authorization to transfer the audio to the chosen compute environment.**
- **Phase 5 (`benchmark-encoders`) Status:** **NO-GO (BLOCKED on human approvals + unpinned pretrained checkpoints/licenses + `pretrained_exposure_policy` override from `'not_applicable_task_trained'` to `'disclose'`).**
- **Phase 6 (`select-teacher`) Qualification Outlook:** **Expected `no_qualified_teacher` on Dataset v1** due to extreme source confounding and insufficient dual-class cohort support (`red_billed_quelea` has only `36` min dual-class groups inside `xeno-canto` vs required `50`; all other cohorts have `0` in one class).

> **Governance Record:** The project owner approved the five active policies on `2026-12-22`. All five now record `owner_approved: true`, `approved_by: "Estifanos Kebede"`, and `approval_date: "2026-12-22"`. No cloud-upload permission or pretrained checkpoint license/hash was inferred: `allow_kaggle_private_audio_upload` remains `false` and `approved_pretrained_checkpoints` remains `[]`.

---

## Key Dataset v1 Corrections Uncovered by Read-Only Audit

1. **Non-existent positive origin in legacy comments/tests:** Earlier YAML comments and tests referenced `"folder_and_source_metadata"`, which **does not exist** in Dataset v1. Actual dev-pool positive `label_origin` values (`target_state == "1"`, `release_loss_mask == 1`) are:
   - `folder_and_source_corroborated`: `358` rows (`xeno-canto` only)
   - `folder_category`: `2,674` rows (`2,058` `rwtrain`, `519` `rwtest`, `97` `xeno-canto`)
   - `source_metadata`: `16` rows (`xeno-canto` only)
2. **Provenance vs `label_origin` bug fixed:** `derive_training_masks()` previously checked `label_origin` instead of `source_site`/`source_dataset`. In Dataset v1, all `2,577` Rwandan dev instances (`rwtrain`=2,058, `rwtest`=519) have `label_origin="folder_category"` while their actual `source_site="unknown"` and `source_dataset="unknown"`. `derive_training_masks()` now checks actual provenance fields (`source_site`, `source_dataset`, optional `provenance_method`) and fails closed when those columns are absent under `unknown_provenance_policy: "exclude"`.
3. **Cross-split overlap vs pretrained exposure bug fixed:** Stage 6 `possible_overlap_cross_split` flags Rwandan campaign/session-token overlap with `locked_test` (`2,571` dev instances: `2,052` `rwtrain`, `519` `rwtest`, `0` `esc50`, `0` `xeno-canto`). Conversely, BirdNET/Perch archive exposure affects `esc50` and `xeno-canto` (`possible_public_training_archive_overlap` / `documented_overlap`), while `rwtrain`/`rwtest` are `unknown_exposure`. The legacy conflated field `possible_overlap_exposure_policy` has been replaced by two independent fields: `cross_split_overlap_policy` and `pretrained_exposure_policy`.
4. **Contamination-screen-incomplete alignment:** Dataset v1 dev pool contains `60` rows with `contamination_screen_complete == False` (`24` negative, `9` positive, `27` unknown — all in `xeno-canto`). Phase 1.5 fold-support reporting now applies the active `incomplete_screen_policy` so reported counts match supervised training eligibility exactly.
5. **Phase-specific gates:** `verify_all_training_gates()` now enforces phase-specific dependencies so Phase 4 task-trained CRNN+MIL does **not** require an unrelated Phase 5 pretrained checkpoint SHA-256, while Phase 5 still fails closed without verified pinned checkpoints and an exposure-aware policy.

---

## Complete Register of All 59 Original Owner Decisions

Status legend:
- `PROPOSED_TECHNICAL` — Resolved with evidence from Dataset v1; awaiting owner confirmation via `owner_approved: true`.
- `CONSERVATIVE_HOLD_HUMAN` — External permission/artifact required; set conservatively and **cannot** be authorized by an agent.
- `OWNER_APPROVED` — Formal project-owner sign-off recorded on `2026-12-22`.

### 1. `training_label_policy.yaml` (18 original decisions; item #13 split into 13a + 13b)

| # | Field | Proposed Value | Evidence & Rationale | Confidence | Approval Status |
|---:|---|---|---|---|---|
| 1 | `metadata.version` | `"1.0.0-proposed"` | Versioned draft bound to Dataset v1 `run_20261220T071549Z` and updated independent policy schema. | High | `PROPOSED_TECHNICAL` |
| 2 | `metadata.owner_approved` | `true` | Approved by project owner on `2026-12-22`. | N/A | `OWNER_APPROVED` |
| 3 | `metadata.approved_by` | "Estifanos Kebede" | Project owner identity recorded. | N/A | `OWNER_APPROVED` |
| 4 | `metadata.approval_date` | "2026-12-22" | Project owner approval date recorded. | N/A | `OWNER_APPROVED` |
| 5 | `metadata.source_release_id` | `"run_20261220T071549Z"` | Verified directly from `../biocase_dataset_v1_r2/release/release_manifest.json` and Phase 0 preflight. | High | `PROPOSED_TECHNICAL` |
| 6 | `metadata.rationale` | *(summary string in YAML)* | Documents dev-pool counts, weak-label scope, Stage 9 override, provenance/overlap/exposure separation, and disabled experimental arms. | High | `PROPOSED_TECHNICAL` |
| 7 | `allowed_development_roles` | `["train", "validation"]` | Option A: combined train + validation 5-fold CV pool using frozen Stage 6 folds. Original `validation` role is **no longer an untouched holdout**. | High | `PROPOSED_TECHNICAL` |
| 8 | `positives.allowed_label_origins` | `["folder_and_source_corroborated", "folder_category", "source_metadata"]` | All 3 actual Dataset v1 positive origins (`358` + `2,674` + `16` dev rows, all `release_loss_mask=1`). Excluding `folder_category` leaves only `374` rows total and collapses `red_billed_quelea` to `6–10` instances/fold. | High | `PROPOSED_TECHNICAL` |
| 9 | `positives.allowed_label_strengths` | `["weak"]` | 100% of Dataset v1 dev positives (`3,048/3,048` rows) have `label_strength == "weak"`; no strong/human-verified recording labels exist. | High | `PROPOSED_TECHNICAL` |
| 10 | `negatives.allowed_negative_strata` | `["environment_clean", "other_bird_clean"]` | Screen-complete dev pool: `2,346` `environment_clean` rows (`782` ESC-50 instances, `1.0861` union h) + `1,644` `other_bird_clean` rows (`548` XC instances, `544` hard groups, `6.5853` union h). `cross_target_weak_negative_clean` has `0` rows. | High | `PROPOSED_TECHNICAL` |
| 11 | `negatives.authorize_downstream_training_mask_override` | `true` | Training-only override required because Stage 5a sets release `loss_mask=0` on weak negatives. All retained negatives pass Stage 9 `clean_negative_eligible=True` and `contamination_screen_complete=True`. `preserve_release_loss_mask: true` guarantees Dataset v1 release masks remain untouched. | High | `PROPOSED_TECHNICAL` |
| 12 | `incomplete_screen_policy` | `"exclude"` | Excludes all `60` dev rows with `contamination_screen_complete == False` (`24` neg, `9` pos, `27` unknown in `xeno-canto`) from supervised loss. | High | `PROPOSED_TECHNICAL` |
| 13a | `cross_split_overlap_policy` *(split from legacy `possible_overlap_exposure_policy`)* | `"flag_and_sensitivity"` | `2,571/4,612` dev instances (`2,052` `rwtrain`, `519` `rwtest`) are flagged for campaign/session-token overlap with `locked_test`. Excluding them drops `red_billed_quelea` to `6–8` groups/fold (`0.0595` h min). Retain with mandatory `full_set` vs `candidate_overlap_excluded_sensitivity` reporting. | High | `PROPOSED_TECHNICAL` |
| 13b | `pretrained_exposure_policy` *(split from legacy `possible_overlap_exposure_policy`)* | `"not_applicable_task_trained"` *(Phase 4)* | Phase 4 CRNN+MIL uses no pretrained weights. **Phase 5 MUST override this to `"disclose"`** (code blocks Phase 5 otherwise, because Perch v2 has `documented_overlap` on `xeno-canto`, the only dual-class cohort). | High | `PROPOSED_TECHNICAL` |
| 14 | `unknown_provenance_policy` | `"retain_disclose"` | `2,645/4,612` dev instances (`rwtrain`=2,058, `rwtest`=519, `other_untagged`=68) have `source_site="unknown"`, `source_dataset="unknown"`. Excluding them wipes out all Rwandan positives and leaves `red_billed_quelea` with `6–8` groups/fold. Retain with explicit disclosure that `rwtrain`/`rwtest` are unverified source tokens, not verified source sites. | Medium-High | `PROPOSED_TECHNICAL` |
| 15 | `balancing_strategy` | `"none"` | Initial baseline starts unadjusted. Screened dev-pool class ratios are moderately balanced: `common_bulbul` `40.2%` pos, `red_billed_quelea` `45.1%` pos, `village_weaver` `44.1%` pos. | High | `PROPOSED_TECHNICAL` |
| 16 | `per_target_loss_weights.red_billed_quelea` | `1.0` | Equal initial weight (`1,093` pos / `1,330` neg screened dev rows). | High | `PROPOSED_TECHNICAL` |
| 17 | `per_target_loss_weights.village_weaver` | `1.0` | Equal initial weight (`1,051` pos / `1,330` neg screened dev rows). | High | `PROPOSED_TECHNICAL` |
| 18 | `per_target_loss_weights.common_bulbul` | `1.0` | Equal initial weight (`895` pos / `1,330` neg screened dev rows). | High | `PROPOSED_TECHNICAL` |

*(Confirmed disabled by default: `allow_cross_target_negatives: false`, `allow_silver_window_loss: false`, `allow_human_localized_window_loss: false`, `cross_target_experiment_policy.enabled: false`.)*

---

### 2. `development_cv_policy.yaml` (11 original decisions)

| # | Field | Proposed Value | Evidence & Rationale | Confidence | Approval Status |
|---:|---|---|---|---|---|
| 19 | `metadata.version` | `"1.0.0-proposed"` | Versioned draft bound to Dataset v1. | High | `PROPOSED_TECHNICAL` |
| 20 | `metadata.owner_approved` | `true` | Approved by project owner on `2026-12-22`. | N/A | `OWNER_APPROVED` |
| 21 | `metadata.approved_by` | "Estifanos Kebede" | Project owner identity recorded. | N/A | `OWNER_APPROVED` |
| 22 | `metadata.approval_date` | "2026-12-22" | Project owner approval date recorded. | N/A | `OWNER_APPROVED` |
| 23 | `metadata.source_release_id` | `"run_20261220T071549Z"` | Matches live Dataset v1 manifest. | High | `PROPOSED_TECHNICAL` |
| 24 | `metadata.rationale` | *(summary string in YAML)* | Cites exact screen-complete fold support ranges and loss of untouched validation holdout. | High | `PROPOSED_TECHNICAL` |
| 25 | `protocol` | `"option_a_five_fold_combined_train_validation"` | Combined `train` + `validation` pool with frozen Stage 6 folds; `validation_role_is_untouched_holdout: false`. | High | `PROPOSED_TECHNICAL` |
| 26 | `minimum_positive_groups_per_target_fold` | `150` | Screen-complete pooled dev range is `170–218` (`common_bulbul` min `170` in f2/f3). `150` is ~88% of observed minimum; honestly blocks sparse subsets like `within_xc` (`6–8` quelea groups/fold). | High | `PROPOSED_TECHNICAL` |
| 27 | `minimum_negative_groups_per_target_fold` | `180` | Screen-complete pooled dev range is `211–216` (f4 min `211`). `180` is ~85% of observed minimum. | High | `PROPOSED_TECHNICAL` |
| 28 | `minimum_positive_hours_per_target_fold` | `0.20` | Screen-complete pooled dev range is `0.2345–1.0678` h (`red_billed_quelea` f1 min `0.2345` h ≈ 14.1 min). `0.20` h (12 min/fold) is honest; note quelea positive duration per fold is thin. | Medium-High | `PROPOSED_TECHNICAL` |
| 29 | `minimum_negative_hours_per_target_fold` | `1.00` | Screen-complete pooled dev range is `1.1716–2.4923` h (f2 min `1.1716` h). Requires ≥ 1.0 h clean-negative audio per target per fold. | High | `PROPOSED_TECHNICAL` |

---

### 3. `selection_policy.yaml` (15 original decisions)

| # | Field | Proposed Value | Evidence & Rationale | Confidence | Approval Status |
|---:|---|---|---|---|---|
| 30 | `metadata.version` | `"1.0.0-proposed"` | Versioned draft bound to Dataset v1. | High | `PROPOSED_TECHNICAL` |
| 31 | `metadata.owner_approved` | `true` | Approved by project owner on `2026-12-22`. | N/A | `OWNER_APPROVED` |
| 32 | `metadata.approved_by` | "Estifanos Kebede" | Project owner identity recorded. | N/A | `OWNER_APPROVED` |
| 33 | `metadata.approval_date` | "2026-12-22" | Project owner approval date recorded. | N/A | `OWNER_APPROVED` |
| 34 | `metadata.source_release_id` | `"run_20261220T071549Z"` | Matches live Dataset v1 manifest. | High | `PROPOSED_TECHNICAL` |
| 35 | `metadata.rationale` | *(summary string in YAML)* | Pre-registers nested OOF evaluation, shortcut margin, multi-seed requirement, and honest cohort-support floor. | High | `PROPOSED_TECHNICAL` |
| 36 | `development_protocol` | `"option_a_five_fold_combined_train_validation"` | Consistent with `development_cv_policy.yaml`. | High | `PROPOSED_TECHNICAL` |
| 37 | `shortcut_gate.practical_delta_macro_ap` | `0.02` | Fresh screen-complete pooled `metadata_plus_duration` baseline is `0.97718` (95% CI `[0.97261, 0.98153]`, prior unfiltered `0.97691`), leaving only `0.02282` ceiling headroom. Requiring paired CI lower bound > `+0.02` is scientifically meaningful and deliberately **not** lowered to force candidates to pass. | Medium-High | `PROPOSED_TECHNICAL` |
| 38 | `minimum_support.per_target_per_fold_positive_groups` | `150` | Matches `development_cv_policy.yaml`. | High | `PROPOSED_TECHNICAL` |
| 39 | `minimum_support.per_target_per_fold_negative_groups` | `180` | Matches `development_cv_policy.yaml`. | High | `PROPOSED_TECHNICAL` |
| 40 | `minimum_support.per_target_per_cohort_both_classes` | `50` | Only `xeno-canto` has both classes (`bulbul` min=233, `weaver` min=110, `quelea` min=36 < 50). Setting `50` refuses to claim credible multi-cohort or quelea-XC discrimination until more data are collected. | High | `PROPOSED_TECHNICAL` |
| 41 | `finalist_seeds` | `3` | Matches `baseline_mil.yaml` `seeds: [202604, 202605, 202606]`; quantifies seed variance at tractable compute cost. | High | `PROPOSED_TECHNICAL` |
| 42 | `threshold_method` | `"max_f1"` | Evaluated strictly via nested out-of-fold threshold selection (`threshold_eval_mode="nested_out_of_fold"`). | High | `PROPOSED_TECHNICAL` |
| 43 | `calibration_method` | `"none"` | Only implemented calibration method; avoids overfitting post-hoc calibration curves on weak/confounded labels. | High | `PROPOSED_TECHNICAL` |
| 44 | `tie_breaking_rules` | `["smaller_model", "lexicographic_experiment_id"]` | Prefers embedded-friendly smaller model on exact tie, then deterministic ID ordering. | High | `PROPOSED_TECHNICAL` |

---

### 4. `shortcut_policy.yaml` (8 original decisions)

| # | Field | Proposed Value | Evidence & Rationale | Confidence | Approval Status |
|---:|---|---|---|---|---|
| 45 | `metadata.version` | `"1.0.0-proposed"` | Versioned draft bound to Dataset v1. | High | `PROPOSED_TECHNICAL` |
| 46 | `metadata.owner_approved` | `true` | Approved by project owner on `2026-12-22`. | N/A | `OWNER_APPROVED` |
| 47 | `metadata.approved_by` | "Estifanos Kebede" | Project owner identity recorded. | N/A | `OWNER_APPROVED` |
| 48 | `metadata.approval_date` | "2026-12-22" | Project owner approval date recorded. | N/A | `OWNER_APPROVED` |
| 49 | `metadata.source_release_id` | `"run_20261220T071549Z"` | Matches live Dataset v1 manifest. | High | `PROPOSED_TECHNICAL` |
| 50 | `metadata.rationale` | *(summary string in YAML)* | Aligns margin and disqualifiers with `selection_policy.yaml`. | High | `PROPOSED_TECHNICAL` |
| 51 | `practical_delta_macro_ap` | `0.02` | Identical to `selection_policy.shortcut_gate.practical_delta_macro_ap`. | Medium-High | `PROPOSED_TECHNICAL` |
| 52 | `disqualifying_outcomes` | `["shortcut_gate_failed", "within_cohort_shortcut_failed", "insufficient_cohort_support"]` | Enables all three strict disqualifiers so source-confounded models cannot silently pass as qualified teachers. | High | `PROPOSED_TECHNICAL` |

---

### 5. `exposure_policy.yaml` (7 original decisions + Phase 5 checkpoint allowlist)

| # | Field | Proposed Value | Evidence & Rationale | Confidence | Approval Status |
|---:|---|---|---|---|---|
| 53 | `metadata.version` | `"1.0.0-proposed"` | Versioned draft bound to Dataset v1. | High | `PROPOSED_TECHNICAL` |
| 54 | `metadata.owner_approved` | `true` | Approved by project owner on `2026-12-22`. | N/A | `OWNER_APPROVED` |
| 55 | `metadata.approved_by` | "Estifanos Kebede" | Project owner identity recorded. | N/A | `OWNER_APPROVED` |
| 56 | `metadata.approval_date` | "2026-12-22" | Project owner approval date recorded. | N/A | `OWNER_APPROVED` |
| 57 | `metadata.source_release_id` | `"run_20261220T071549Z"` | Matches live Dataset v1 manifest. | High | `PROPOSED_TECHNICAL` |
| 58 | `metadata.rationale` | *(summary string in YAML)* | Keeps cloud upload disabled and Phase 5 checkpoint list empty pending license/hash verification. | High | `PROPOSED_TECHNICAL` |
| 59 | `allow_kaggle_private_audio_upload` | `false` | **Conservative hold:** ESC-50 individual Freesound clip licenses and Rwandan dataset terms are not cleared for cloud upload. Cannot be enabled by an agent without documented owner/license authorization. | High | `CONSERVATIVE_HOLD_HUMAN` |
| *P5* | `approved_pretrained_checkpoints` | `[]` | **Phase 5 only:** No official BirdNET+ V3.0.1 / Perch v2 checkpoint SHA-256 or license is verified locally. Blocks Phase 5 only; does **not** block Phase 4 task-trained CRNN+MIL. | High | `CONSERVATIVE_HOLD_HUMAN` |

---

## Completed Owner Sign-Offs and Remaining External Requirements

1. **Governance approval metadata (15 items): COMPLETE.** The five active policy YAMLs now record `owner_approved: true`, `approved_by: "Estifanos Kebede"`, and `approval_date: "2026-12-22"`.
2. **Cloud-upload / redistribution permission:** Authorizing `allow_kaggle_private_audio_upload: true` only after confirming ESC-50 Freesound clip terms, Xeno-canto redistribution terms, Rwandan data terms, and Kaggle dataset privacy terms.
3. **Pretrained checkpoint provenance & licenses (Phase 5):** Downloading official BirdNET+ V3.0.1 and Google Perch v2 artifacts, verifying exact licenses, computing SHA-256 digests, and populating `approved_pretrained_checkpoints`, `birdnet3_mil.yaml`, and `perchv2_mil.yaml` (plus changing `pretrained_exposure_policy` to `"disclose"`).
4. **Embedded hardware specification (Phase 9):** Selecting board variant, Flash/RAM budgets, microphone, runtime, latency ceiling, and calibration audio in `student.yaml`.
5. **One-shot locked-test permit (Phase 10):** Signing `FinalLockedTestPermit.owner_confirmed_one_shot: true` and provisioning a shared persistent lock URI (`gs://`, `s3://`, or shared `file://` mount) before executing the single report-only locked-test evaluation.

---

## Source-Confounding & Dataset Limitations Assessment

Dataset v1 exhibits **severe structural source confounding** (dev pool, `locked_test` excluded):

| Cohort | Dev Instances | Weak Positives | Clean Negatives | Unknown | Median Duration | `source_site` | `possible_overlap_cross_split` |
|---|---:|---:|---:|---:|---:|---|---|
| `esc50` | 782 | 0 | 782 | 0 | 5.0 s | `github_karolpiczak_esc50` | `False` (782) |
| `xeno-canto` | 1,185 | 471 (rows) | 548 (1,644 rows) | 1,239 (rows) | 32.2 s | `xeno-canto` | `False` (1,185) |
| `rwtrain` | 2,058 | 2,058 | 0 | 4,116 (rows) | 3.0 s | `unknown` | `True` (2,052) |
| `rwtest` | 519 | 519 | 0 | 1,038 (rows) | 3.0 s | `unknown` | `True` (519) |
| `other_untagged` | 68 | 0 | 0 | 204 (rows) | 5.0 s | `unknown` | `False` (68) |

**Shortcut baseline decomposition (freshly regenerated screen-complete Phase 1.5 run, `7,029` pooled / `2,106` within-XC OOF rows; `*_oof_audit.json` sidecars generated; prior unfiltered numbers in parentheses):**
- Pooled `metadata_plus_duration`: **macro-AP = `0.97718`** (95% CI `[0.97261, 0.98153]`; prior unfiltered `0.97691` `[0.97272, 0.98134]`).
- Pooled `source_only`: **macro-AP = `0.95622`** (`[0.94993, 0.96287]`); `codec_format_only`: **`0.94597`** (`[0.93494, 0.95628]`); `duration_only`: **`0.84137`** (`[0.83003, 0.85407]`); `signal_chain_no_source_no_duration`: **`0.76077`** (`[0.73276, 0.79007]`); `low_activity_ltas`: **`0.87232`** (`[0.8542, 0.89233]`).
- Within-Xeno-canto `metadata_plus_duration`: **macro-AP = `0.35484`** (`[0.30428, 0.43459]`; prior unfiltered `0.35866` `[0.30738, 0.44098]`).
- Within-Xeno-canto `duration_only`: **macro-AP = `0.19035`** (`[0.16444, 0.24144]`).
- Within-Xeno-canto `low_activity_ltas`: **macro-AP = `0.44665`** (`[0.38012, 0.51821]`, dominated by background spectral shape from non-target quiet frames alone!).

**Implications & Recommended Data/Evaluation Actions (before claiming generalization):**
1. **Do NOT claim source-independent generalization or field false-alarm rates from Dataset v1.**
2. **Collect matched positive + clean-negative recordings from the same target-domain microphones/sites** (ideally Ethiopian smallholder farm deployments, plus negative recordings matching the 3.0 s Rwandan signal chain and additional `red_billed_quelea` Xeno-canto recordings beyond the current 41–42 dev instances).
3. **Acquire independent human-localized window annotations** before claiming window-level detection accuracy.
4. **Collect species-exclusivity evidence** before enabling cross-target negatives.
5. **Treat any Phase 4 CRNN+MIL run on Dataset v1 strictly as an initial pipeline/diagnostic baseline** — expect `select-teacher` to report `no_qualified_teacher` honestly under the pre-registered shortcut and cohort-support gates.

---

## Final GO / NO-GO Decision

- **Are the five Phase 4 policy approvals complete?** **YES.** All 15 formal approval fields have been recorded. The previously committed Phase 1.5 report is now stale because the policy hashes changed.
- **What remains before Phase 4 training?** Run current release preflight, regenerate Phase 1.5 with `--run-shortcut-baselines`, confirm `gate_status=ready_for_supervised_phase_4`, then execute `train-mil`. For Kaggle, do not upload private audio while `allow_kaggle_private_audio_upload: false`; obtain and document applicable upload rights first.

- **Is Phase 5 (`benchmark-encoders`) authorized?** **NO (`NO-GO`, blocked)** — requires Phase 4 approvals + verified checkpoint SHA-256/licenses + `pretrained_exposure_policy: "disclose"`.
- **Is Phase 10 (`eval-locked-test`) authorized?** **NO (`NO-GO`, blocked)** — requires a qualified model, signed `FinalLockedTestPermit`, and shared persistent lock URI (mandatory on Kaggle).
