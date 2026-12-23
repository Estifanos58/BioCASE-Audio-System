> **Current governance:** Use `configs/training/v2_xc_primary/` and the checksum-pinned v2.0.0 overlay. The five active policies record owner approval on 2026-12-23. Earlier v1 methodology and approvals below are historical. Within-XC macro AP is primary, XC-only OOF thresholds are required, and pooled metrics are diagnostic. Phase 4 requires a verified complete shortcut suite and all approved support floors.

# BioCASE Model-Training Master Plan

**Version:** 1.2  
**Status:** Revised development specification — Phases 0–3 may proceed; Phase 1.5 and all real supervised model training are gated by approved policies and data-adequacy checks.  
**Project:** Offline AI-Based Smart Pest Detection and Deterrence System for Ethiopian Smallholder Farms  
**Repository:** https://github.com/Estifanos58/BioCASE-Audio-System  
**Primary execution environment:** Kaggle GPU Notebooks, with reusable training code maintained in the repository  
**Last revised:** 2026-12-20  
**Supersedes:** Model-Training Master Plan v1.1

### Version 1.2 changes

This revision incorporates the latest independent review and repository verification. Main changes:

- Corrected the positive-label join (`target_labels.entity_id` to `split_assignments.instance_id`) and the Stage 9 negative join/eligibility contract.
- Added the current cross-species supervision limitation and disabled-by-default experimental policy.
- Made the recommended five-fold development protocol explicit and documented the loss of the original validation role as an untouched holdout under that option.
- Required fold-specific filtering of the Stage 12 train-only augmentation pool.
- Added Phase 1.5 data-adequacy, per-fold support, cohort and shortcut-baseline checks.
- Added pre-registered shortcut pass/fail criteria, cluster-bootstrap uncertainty, ROC-AUC/AP reporting and cross-split overlap sensitivity metrics.
- Corrected OOF teacher requirements and clarified BirdNET/Perch input and exposure constraints.

---

## 1. Purpose and authority

This document defines the downstream model-development strategy for BioCASE. It guides coding agents implementing release access, manifests, weakly supervised training, pretrained-model benchmarks, evaluation, teacher selection, student distillation and embedded deployment preparation.

It is subordinate to the overall project plan and the frozen Dataset v1 release. It does not replace the dataset-preparation plan and does not authorize changes to Dataset v1, its split assignments, source files, label evidence or checksums.

### 1.1 Source-of-truth hierarchy

When requirements conflict, use this order:

1. The frozen Dataset v1 release artifacts, schemas, policies and checksums.
2. `docs/MASTER_PLAN_v1.4.md` for overall project scope, thesis requirements and constraints.
3. `docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md` for preparation stages and release contracts.
4. This document for downstream model development.
5. Implementation choices proposed by a coding agent.

Relevant Dataset v1 artifacts include:

- `release/dataset_card.md`
- `release/dataset_v1_schema.md`
- `release/limitations_and_claims.md`
- `release/release_manifest.json`
- `release/checksums.sha256`
- `release/release_validation.json`
- `policy/target_labels.parquet`
- `policy/split_assignments.parquet`
- `policy/negative_strata.parquet`
- `policy/evaluation_window_index.parquet`
- `policy/window_target_labels.parquet`
- `policy/silver_window_labels.parquet`
- `derived/augmentation_pool_manifest.parquet`
- Reports under `reports/`, especially label contract, negative eligibility, negative duration, source confounding, provenance, post-evidence exclusions, window coverage, augmentation, decode, resampling and split-freeze reports.

**Implementation rule:** inspect the actual current repository and release schema before coding. The facts and column relationships stated below are planning contracts based on the reviewed implementation; agents must verify them against the checked-out release and current source. Do not infer column names, paths, enum values, primary keys or joins. If the release differs, stop and report the discrepancy rather than silently adapting the release or this plan.

### 1.2 Repository inspection baseline

The v1.2 corrections originally incorporated the independent review of `main` at `49f0683` and a follow-up read of Stages 5a, 6, 9, and 12 and the Dataset v1 schema. Subsequently, PR #3 (`feat/model-training-pipeline`) was merged into `main` at `ca74af4`, adding the modular `src/biocase_training/` package, fail-closed `configs/training/*.yaml` templates, thin Kaggle notebooks, and training tests. The current hardening branch (`fix/training-integrity-and-provenance`) builds directly on `main` HEAD `ca74af4` to address genuine CRNN window-level outputs, outer-fold checkpoint isolation, strict policy-switch rejection, complete per-phase `RunManifest` provenance, and repository-relative documentation links.

> **Implementation status note:** Phases 0–10 orchestration, data/policy gates (validated against the live Dataset v1 release ID and schema version), padded-window BatchNorm isolation, nested out-of-fold threshold evaluation, Hinton-style masked distillation using nested outer/inner teacher OOF predictions (`generate-oof --nested`), frozen-teacher Phase 8 gating, YAML config honoring with multi-seed aggregation, local `.tflite`/SavedModel encoder loaders, provenance-verified host-side dynamic-INT8 Linear proxy export (`--release-root` mandatory), and policy-enforced checkpoint-bound locked-test evaluation (`--infer-from-checkpoint` or verified `--predictions-provenance`) are implemented and unit-tested synthetically. The following remain **incomplete / externally blocked**: (1) official BirdNET+ V3.0.1 & Perch v2 pretrained checkpoints/licenses; (2) real GPU training/benchmarking (blocked on the 59 unresolved owner policy decisions); (3) separate validated paths for `allow_silver_window_loss`, `allow_human_localized_window_loss`, `allow_cross_target_negatives`, and `synthetic_mixing_enabled` (explicitly rejected when enabled); and (4) real ESP32-compatible TFLite Micro full-INT8 export and on-board latency/arena profiling (blocked on hardware selection, calibration audio, and conversion toolchain). Note also that `~/.biocase_locks` provides single-host, same-OS-user one-shot locked-test locking only.

### 1.3 Project objective

Develop a robust multi-label audio classifier that estimates the presence of three target species:

- Red-billed Quelea — *Quelea quelea*
- Village Weaver — *Ploceus cucullatus*
- Common Bulbul — *Pycnonotus barbatus*

The research objective is to maximize defensible generalization to unseen recordings and recording conditions. The deployment objective is to produce an offline model suitable for the eventual embedded hardware. These are related but separate objectives: the highest-performing research model is not assumed to be the final deployable model.

The model produces three per-window scores. A separate on-device decision engine aggregates scores over time and decides whether or how to activate deterrence. The neural model must not take over that decision-engine responsibility.

### 1.4 Non-goals

This plan does not authorize:

- Reopening, relabeling, reshuffling or regenerating Dataset v1.
- Modifying Stage 0–13 code or release artifacts as part of model development.
- Training on the locked test set or using it for architecture, threshold, hyperparameter, calibration, early-stopping, checkpoint or feature selection.
- Treating recording-level labels as verified labels for every window.
- Treating BirdNET detections, silver labels, model scores, source-folder labels or augmentation-pool membership as human-confirmed window truth.
- Treating a target-positive recording as a verified negative for either of the other two targets.
- Claiming verified window localization without independent human-localized annotations.
- Claiming source-independent generalization when the release cannot support held-out-source evaluation.
- Claiming field false-alarm performance from the current limited clean-negative test coverage.
- Selecting the final embedded architecture before the target board, memory, microphone and signal path are known.
- Assuming pretrained model availability, class mapping, fine-tuning support or license terms without checking the exact checkpoint and official documentation.

---

## 2. Strategy at a glance

The recommended strategy is **research model first, deployment student second**. The research model is not restricted to a small CNN. It may use high-capacity pretrained bioacoustic encoders, task-trained neural architectures and MIL heads where the data and evaluation justify them.

1. Establish a reproducible, read-only interface to Dataset v1.
2. Audit the actual positive and negative supervision contracts and build deterministic manifests.
3. Measure per-target, per-fold, per-cohort and per-stratum data support before expensive experiments.
4. Implement a correct recording-level weak-supervision objective using multi-instance learning (MIL).
5. Benchmark pretrained bioacoustic representations against task-trained models under identical data and evaluation contracts.
6. Test shortcut baselines and source/exposure sensitivity before selecting a research teacher.
7. Select a research model using pre-registered development-only rules.
8. Compare a directly supervised student with an otherwise matched student using approved out-of-fold (OOF) teacher distillation.
9. Optimize and measure the student against the eventual embedded hardware and microphone pipeline.
10. Perform one pre-registered, report-only final evaluation on the locked test set.

A larger model may be evaluated when it has a plausible path to better generalization. Model size, leaderboard rank or a single high validation score is not evidence of quality. The goal is the strongest defensible detector, not the largest checkpoint.

---

## 3. Dataset v1: execution snapshot and limitations

The following counts are reported by the latest Dataset v1 execution and its reports. They are not a substitute for reading and verifying the release. Recompute counts from the release artifacts before the first training experiment and record any differences.

### 3.1 Release execution

- Release directory reported: `biocase_dataset_v1_r2`.
- Run ID: `run_20261220T071549Z`.
- Code fingerprint: `9cad300e0ff7b13b`.
- Audio instances: 5,445.
- Decoded duration: approximately 21.5807 hours.
- Stages 0–13 completed.
- Stage 13 reported all 8 structural validation gates passing.
- `--verify-only` passed and checked 10,949 release artifacts.
- Frozen split: 3,798 train, 814 validation, 814 locked test, 19 excluded.
- 5,426 instances were assigned to formal split roles.
- 5,441 hard groups and 5,046 split/session groups were reported.

The Stage 13 pass establishes release-structure and integrity checks. It does **not** establish that the dataset has human-verified window labels, adequate negative coverage, independent source coverage or demonstrated field performance.

### 3.2 Decode and audio eligibility

- Stage 2 reported 5,432 model-eligible instances, 12 held as uncertain and one suspected truncation/corruption case.
- Stage 7 reported 10,838 of 10,890 canonical resampled rows successful; 52 rows were skipped because 26 recordings had ambiguous anti-phase stereo risk at two sample-rate outputs.
- Inventory reported 4,314 WAV and 1,131 MP3 files. The training loader must follow the release manifests and canonical-audio paths, not infer eligibility from extensions.
- Clipping, channel and signal-quality findings are documented in `reports/decode_report.md`. Preserve quality flags and report performance/coverage by relevant quality cohort where sample sizes permit.
- Do not silently pad short, invalid or skipped recordings to manufacture eligible windows. Use the release's no-padding window index and each model's documented input contract.

### 3.3 Recording-level label state

Stage 5a reported 16,335 target-label rows:

- 3,591 weak-positive rows.
- 4,917 weak-negative rows before Stage 9 eligibility screening.
- 7,827 unknown rows.
- One review item.

These are target-label rows, not unique recordings. There are three target rows per recording where all three targets are represented.

Critical limitations:

- Labels are predominantly recording-/folder-level weak supervision.
- The current release contains **zero independently human-localized window-level truths**.
- 162,960 unlocalized positive windows remain unknown at window level.
- 51,551 silver positive states exist, but the current exposure policy gives **zero rows an eligible silver loss mask**.
- A positive recording does not imply every window contains the target species.
- A no-detection window inside a positive recording is not automatically negative.
- A target-positive folder/recording does not establish absence of the other targets.

Silver labels may be retained for audit and controlled research, but they are not verified truth and do not contribute to the default supervised objective or natural locked-test metrics.

### 3.4 Negative coverage and duration accounting

Stage 9 reported:

- 4,680 clean permitted negative instance-target rows.
- 210 quarantined rows.
- 27 rows with incomplete screening.
- 7,827 `unknown_not_negative` rows.
- Approximately 8.7054 target-summed clean-negative hours across 1,547 hard groups.
- Approximately 1.0341 clean-negative hours per target in the locked test, according to the target-specific duration report.

**Accounting rule:** 8.7054 hours is a target-summed budget, not a verified union of unique physical audio hours across all targets. Stage 9 deduplicates by `(target_id, split_role, negative_stratum, hard_group_id)`, so the same physical recording/group can contribute to more than one target's budget.

Every training audit must report both:

1. Per-target, per-split, per-stratum deduplicated hours and hard-group counts using the Stage 9 contract.
2. The union of unique physical audio instances/groups and duration across targets, deduplicated once under a documented identity rule.

Do not call the target-summed duration a unique corpus-wide negative-hour budget. Do not treat the 1.0341 hours per target in locked test as sufficient evidence for a reliable field false-alarm rate.

### 3.5 Source composition and provenance

The reported inventory/provenance summary is:

| Source/cohort | Reported recordings | Interpretation |
|---|---:|---|
| ESC-50 | 920 | Background/environmental benchmark cohort; individual source-clip rights remain a disclosed issue. |
| Xeno-canto | 1,414 | Public bird-recording cohort; possible/known overlap with multiple pretrained bioacoustic models. |
| `rwtrain` cohort | 2,431 | Rwandan project/source-token cohort; direct exposure to the separate Rwandan model's training data. |
| `rwtest` cohort | 600 | Same Rwandan project capture campaign; not an independent-source test set. |
| Other/untagged/unknown | 80 | Provenance unresolved. |

The 3,111 `rwtrain`/`rwtest`/untagged recordings are counted as unknown-source in the provenance report; preserve the distinction between an observed source token/cohort and a verified source site. Do not upgrade these tokens into verified provenance.

Source/site provenance was reported resolved for 2,334 instances and unknown for 3,111, with zero conflicts. Reconcile these reported values with the current release before experiments.

### 3.6 Source confounding and overlap risk

The Stage 11 five-category probe reported balanced accuracy of:

- 0.657 using technical metadata.
- 0.666 using expanded metadata.
- 0.552 using low-activity LTAS/acoustic features.

Held-out-source evaluation was infeasible because the available source/class coverage did not provide sufficient overlap.

These are not results from the exact three-target detection task and must not be reported as expected detector accuracy. They are strong evidence that source and technical shortcuts are plausible. Run task-matched metadata-plus-duration and inactive-audio baselines using the same target labels and development folds as the audio models.

Stage 5b screened 5,419 of 5,445 instances. Screening was incomplete for 26. It reported 8,548 evidence rows and 169 contamination candidates across 164 instances. The report also identified possible public training-archive overlap and unknown exposure. Use the row-level exposure and screen-completeness fields; do not treat a model non-detection as proof of absence.

There is currently no feasible independent held-out-source estimate in Dataset v1. This must be stated in reports. Acquiring genuinely independent recordings from new sources/field conditions is a future data-collection priority.

### 3.7 Stage 12 augmentation pools

Stage 12 prepared a training-only augmentation source pool containing:

- 2,501 foreground target-pool entries.
- 1,104 clean-background pool entries.
- 3,605 total entries.

These are source-pool entries, not newly generated augmented audio. Foreground purity is marked unverified. Stage 12 restricts the manifest to `split_role == "train"` and permitted formal use; it does not include validation-role pool entries and does not assign a development-fold-specific pool.

Do not treat pool membership as verified species localization. For cross-validation, the unfiltered Stage 12 pool must never be reused unchanged across folds; join it to frozen split assignments and exclude every held-out fold group from that fold's augmentation sources. Any proposal to use validation-role recordings as augmentation sources under the recommended combined-development protocol requires an explicit policy decision and a fold-specific manifest; it must not be done implicitly.

### 3.8 License and use constraints

The owner-approved source-use manifest records Dataset v1 as permitted for internal, non-redistributed thesis use, while unresolved source-license details remain disclosed. This is not blanket permission to redistribute source audio, pretrained weights or derivatives. Keep source assets private. Before uploading audio to Kaggle or other cloud services, verify that the relevant source terms and cloud-platform terms permit that processing. Do not publish raw audio, restricted checkpoints or derivatives without permission.

---

## 4. Task definition and label/data contract

### 4.1 Multi-label outputs

The model has three independent sigmoid outputs:

\[
\hat{p}(y_k=1\mid x),\quad k\in\{\text{quelea},\text{weaver},\text{bulbul}\}
\]

Do not use a three-class softmax. More than one target may occur in a recording or window. The available labels do not prove that the three target species are mutually exclusive.

### 4.2 Recording bags, not inherited window labels

The primary supervised unit is a recording-level bag containing permitted audio windows from one recording. The Stage 5a label supervises the bag. It does not supervise each constituent window independently.

The implementation may produce window-level scores as model outputs, but without independently localized interval labels those outputs are not verified call locations. The initial objective is recording-level weakly supervised classification using MIL or a comparable bag-level objective.

### 4.3 Exact release tables and join contract

The current Stage 5a/6/9 implementation has distinct keys for positive labels, split assignments and negative eligibility. The training reader must implement these relationships explicitly.

| Purpose | Release table | Primary/logical key | Required fields and rules | Join |
|---|---|---|---|---|
| Positive/three-state recording labels | `policy/target_labels.parquet` | PK `target_label_id`; logical key `(entity_id, target_id, label_scope)` | `entity_id`, `target_id`, `state`, `label_scope`, `loss_mask`, `label_origin`, `label_strength`, `eval_label_basis`, `evidence_ids` | Stage 5a writes `entity_id` equal to the corresponding `instance_id`; join `entity_id` to `split_assignments.instance_id` after verifying equality in the release. Do not invent an `instance_id` column in this table. |
| Formal role, fold and groups | `policy/split_assignments.parquet` | PK `instance_id` | `split_role`, `split_group_id`, `hard_group_id`, `session_cluster_id`, `development_fold`, `formal_use_status`, `possible_overlap_cross_split` | Join positive labels by `target_labels.entity_id == split_assignments.instance_id`; join negatives by `negative_strata.instance_id == split_assignments.instance_id`. |
| Final negative eligibility | `policy/negative_strata.parquet` | Logical key `(instance_id, target_id)`; verify `negative_record_id` uniqueness | `bag_state`, `weak_negative_eligible`, `contamination_screen_complete`, `contamination_flagged_for_target`, `contamination_flagged_any_target`, `negative_stratum`, `clean_negative_eligible`, `formal_use_status`, `split_role`, `hard_group_id`, duration fields | Join to split assignments by `instance_id`; join to labels by `(entity_id == instance_id, target_id)` only for consistency checks. Require `bag_state == "0"` and `clean_negative_eligible == true` plus permitted formal use and allowed development role. |
| Window/time index | `policy/evaluation_window_index.parquet` | Verify the release-defined window key; expected linkage includes `instance_id`, target-specific bag state and window timestamps | `start_s`, `end_s`, `is_padded`, `bag_state_*`, `clean_weak_neg_*`, `window_state_*`, silver state and exposure fields | Join to the recording and split manifests using exact documented keys. Use as a window index, not as proof of per-window target presence. |
| Human-localized window labels | `policy/window_target_labels.parquet` | Verify window/target key in schema | `window_state`, `loss_mask`, `formal_use_status`, annotation provenance | Use as supervised window truth only when an independently reviewed localized-annotation manifest exists and the row has `loss_mask == 1`. Dataset v1 currently has no such annotation manifest and zero localized human truths. |
| Augmentation source pools | `derived/augmentation_pool_manifest.parquet` | Validate the manifest's instance/target/source rows | `instance_id`, `split_group_id`, `split_role`, `formal_use_status`, `pool_role`, `target_id`, `foreground_purity` | Join to split assignments to obtain `development_fold`; filter to the current fold's training groups before any augmentation. The raw manifest is not fold-safe by itself. |

The table above is a contract guide, not permission to alter release files. The loader must inspect Arrow/Parquet schemas and fail on missing or unexpected critical columns, null join keys, duplicate logical rows or unexplained cardinality changes.

### 4.4 Positive eligibility

For each target, derive candidate positive recording/bag rows from `target_labels.parquet` using the verified logical key and the following baseline requirements:

- `label_scope == "recording"`.
- `state == "1"`.
- The released positive `loss_mask` and evidence lineage satisfy the approved training policy (Stage 5a currently sets positive loss masks to 1 for resolved weak positives).
- The linked `split_assignments` row has `formal_use_status == "permitted"` and belongs to the approved development-training role/fold.
- The row is not excluded by unresolved conflict or the separately approved weak-positive sensitivity policy.

Do not derive positives solely from a directory name in the training loader. The final release table and evidence lineage are authoritative.

### 4.5 Negative eligibility and training-only masks

Stage 5a writes weak-negative candidates to `target_labels.parquet` and sets their default `loss_mask` to zero under the current downstream policy. Stage 9 creates `negative_strata.parquet` and applies decoding, contamination-screen completeness, stratum and formal-use checks. Therefore:

- `weak_negative_eligible` is a Stage 5a candidate flag; it is not the final training authorization.
- `clean_negative_eligible` in Stage 9 is the authoritative eligibility field for the current clean-negative arm.
- A training negative must also have `bag_state == "0"`, `formal_use_status == "permitted"`, an allowed split/fold, and a `negative_stratum` permitted by the owner-approved training policy.
- Unknown, quarantined, screen-incomplete, excluded, non-permitted and target-positive rows must not enter the negative loss.

Create a training-only loss mask from the approved policy. Do **not** modify the Dataset v1 `target_labels.loss_mask`, Stage 9 output or any release file. The approved training policy may explicitly authorize the use of Stage 9 clean-negative rows despite the release's `loss_mask == 0` downstream-default convention; that authorization must be recorded, tested and kept separate from the source release values.

### 4.6 Three-state labels and per-target masks

Represent each target label as one of:

- `1`: permitted positive bag-level supervision.
- `0`: permitted negative bag-level supervision under the approved Stage 9 clean-negative policy.
- `unknown`: no binary loss and no binary metric contribution.

Use independent masks for each target. Unknown values must never be converted to zero. A placeholder value must not enter loss or metrics unless the training/evaluation policy explicitly authorizes it.

Default restrictions:

- A target-positive recording is positive for the target supported by its label evidence.
- Other target outputs for that recording remain unknown unless independently supported by evidence; they are not automatically negative.
- Unknown, quarantined, incomplete, excluded and non-permitted rows contribute zero supervised loss.
- Silver labels with `silver_loss_mask == 0` contribute zero loss.
- A no-detection window inside a positive recording is not automatically a negative window.

### 4.7 Cross-species discrimination: current limitation and optional research arm

The current release does **not** provide a clean, supported cross-target negative set for reliably distinguishing Quelea from Weaver and Bulbul, or vice versa.

Stage 5a's current logic labels the folder target positive and leaves other targets unknown unless source evidence positively identifies another target. Its weak-negative branch requires `folder_target is None`; a target-folder recording therefore does not become negative for the other two targets merely because they are not named. Stage 9 defines a `cross_target_weak_negative_clean` stratum, but the existence of that stratum does not mean the current release contains eligible rows. The reported release contains zero clean cross-target negative rows.

Consequences:

- The three-output model can learn target-versus-permitted-nontarget evidence where the current labels support it.
- The present release cannot establish reliable three-way species discrimination from ordinary clean-negative supervision alone.
- Scores on another-target-positive recording are useful as **cross-target activation diagnostics**, but those outputs are not verified false positives because co-occurrence/absence is not established.

**Default policy:** treat this as a limitation. Do not create cross-target negatives from the current target-folder labels, the absence of an `also_species` entry, BirdNET non-detections or model disagreement.

An optional exploratory cross-target negative arm may be proposed only under a separate owner-approved policy, for example `experimental_cross_target_negative_policy.yaml`. It must:

- Be kept separate from the primary clean-negative arm and all primary evaluation results.
- Specify the exact source evidence that supports exclusive presence of one target and absence of the other targets.
- Exclude rows with `also_species` evidence, conflicts, unresolved taxonomy, contamination flags or incomplete screens, and document any additional exclusions.
- Use a separate policy-derived mask; it must not reuse `clean_negative_eligible` as if Stage 9 had authorized the cross-target label.
- Be described as heuristic weak supervision unless true exclusivity has been established.
- Never redefine the natural locked-test labels or produce verified cross-target false-positive rates.

The agent must not enable this optional arm. It may implement the policy interface and report candidate counts for owner review.

### 4.8 Mandatory label policy gate

Before real supervised optimization, create and approve `configs/training/training_label_policy.yaml` (or an equivalent versioned policy). It must define:

- Exact release schema/version and source tables.
- Positive logical key and `entity_id` to `instance_id` join.
- Negative logical key and Stage 9 `clean_negative_eligible` join.
- Positive and negative eligibility predicates.
- Per-target training-only loss masks and weighting.
- Permitted development roles/folds and exclusions.
- Handling of contamination, incomplete BirdNET screening, possible model-pretraining overlap and unknown provenance.
- Treatment of cross-target labels (default disabled).
- Whether any silver or human-localized labels are eligible; default: silver disabled, no human-localized rows available.
- Policy version, owner approval, rationale and tests.

The policy must fail closed: absent, invalid or unapproved policy means no real supervised training. Data readers, audit reports, feature extraction, model-forward smoke tests and synthetic fixtures may proceed before approval, but they must not be reported as supervised training results.

### 4.9 Loss design

The initial objective should be masked, per-target bag-level binary cross-entropy or an equivalent numerically stable formulation. It must:

- Include only authorized positive and clean-negative bag/target pairs.
- Exclude unknown, quarantined, excluded, incomplete and unauthorized rows.
- Normalize contributions so a recording with many windows does not automatically dominate.
- Report positive and negative counts, unique groups, hours and loss contributions separately per target/fold.
- Fail or mark a run invalid if a target/fold has only one supervised class or insufficient support under the approved minimum-evidence policy.

Class weighting, balanced sampling, focal/asymmetric loss or ranking losses are controlled experiments only after the masks are correct. Do not blindly set all weak-negative masks to one. Log exact loss, class weights, sample weights and mask counts in every run manifest.

---

## 5. Audio input, windows and bag construction

### 5.1 Canonical audio

Use Dataset v1 canonical audio outputs and their manifest/checksums. Do not silently decode or resample the original source independently. Preserve links from each feature/window to `instance_id`, canonical-audio checksum, source/group IDs, original time interval and preprocessing configuration.

The release provides canonical 32 kHz and 16 kHz mono outputs where eligible. Treat both sample rates as first-class candidates for the deployment student. Do not assume that all useful target vocal energy is below 8 kHz; verify the frequency distribution from eligible recordings and compare 16 kHz against 32 kHz on matched data.

### 5.2 Candidate student/task-model windows

For task-trained models and compatible encoders, benchmark:

- 1.0 seconds
- 1.5 seconds
- 2.0 seconds
- 3.0 seconds

The 1.5-second, 32 kHz configuration is a deployment-oriented candidate, not a frozen contract. Include a 1.5-second, 16 kHz arm for the eventual resource-constrained student. Compare window sizes on common eligible subsets where possible and report how coverage changes.

### 5.3 Pretrained-model input contracts

Do not force every pretrained model into the student window size. The following are planning references; verify the exact released checkpoint, backend and license at implementation time.

| Model | Sample rate | Native/default segment | Embedding dimension | Initial role |
|---|---:|---:|---:|---|
| BirdNET+ V3.0.1 / Acoustic Model V3.0 | 32 kHz | Variable-length supported; 3 s default | 1,280 | Native target-score reference and frozen embeddings. |
| Google Perch v2 | 32 kHz | 5 s | 1,536 | Native class-score reference and frozen embeddings. |
| BirdNET 2.4 | 48 kHz | 3 s | 1,024 | Existing Stage 5b screening/reference only; not independent truth. |

BirdNET+ V3.0.1 is the November 2026 exported release. Pin the exact model archive, backend, labels/taxonomy, package version and SHA-256. Its official API documents 32 kHz, 3-second default segments, configurable segment duration and 1,280-dimensional embeddings. Do not assume all third-party exports/backends share the same shape or behavior.

Perch v2 uses 5-second, 32 kHz segments and 1,536-dimensional embeddings. Start with a frozen encoder/native logits. Do not assume the chosen released checkpoint supports gradient fine-tuning. The official Google/Kaggle model page describes its input and outputs; verify the precise checkpoint and API before implementing an adapter.

Stage 10's reported 5-second eligible view covers only 2,325 recordings. Report coverage by target, fold, source cohort, split role and duration. Compare Perch with other systems on the common eligible subset and separately show Perch's maximum permitted subset. Do not zero-pad short recordings to qualify them.

### 5.4 Bag construction

A bag contains windows from one permitted recording or a documented contiguous recording segment. It must not combine unrelated recordings.

Implement reproducible bag construction with:

- Stable mapping to `instance_id`, `split_group_id`, hard/session groups, target-label rows, split role and `development_fold`.
- Configurable maximum windows per bag.
- Fixed-count and variable-count bag experiments.
- Deterministic window sampling based on run/fold seed.
- No padding that violates Dataset v1's no-padding contract.
- Explicit handling of short recordings, incomplete tails and model-specific segment requirements.
- Bag metadata: number of eligible windows, total represented duration, selected indices and original timestamps.

### 5.5 Duration and bag-size control

Duration is a material shortcut risk. The reported negative material is substantially shorter on average than target recordings, and max/top-k/log-sum-exp pooling can exploit the fact that longer recordings provide more opportunities for high scores.

**Primary protocol:** construct duration-controlled bags with the same number of sampled windows per bag for positive and negative examples wherever model/window eligibility allows. Apply the same maximum-window and sampling rules across targets and source cohorts.

Also run controlled variable-length experiments as secondary analyses. Report results by original recording duration, number of windows and bag length. Plot score versus bag length. Compare pooling methods under identical sampled-window counts. Do not interpret a score gain caused by more windows as stronger species recognition.

### 5.6 Features

Benchmark supported representations:

- Pretrained encoder embeddings.
- Log-Mel spectrograms for task-trained CNN/CRNN/audio-transformer models.
- MFE or PCEN-style features when supported by the intended embedded runtime.

Record all feature parameters: sample rate, channels, FFT/window/hop, mel bins, frequency limits, normalization, scaling, channel policy and numeric precision. Feature extraction must be deterministic for evaluation and cached only under a complete audio-hash + model-checkpoint + preprocessing fingerprint.

---

## 6. Model benchmark strategy

The objective is a fair comparison of representation/model families under identical data, label, fold, bag and evaluation contracts.

### 6.1 Initial benchmark order

Prioritize the following in the first substantive research benchmark:

1. Metadata-plus-duration and inactive-audio shortcut baselines (diagnostics, not detector candidates).
2. BirdNET+ V3.0.1 native target scores as a zero-shot/reference system.
3. Perch v2 native target/class scores as a zero-shot/reference system.
4. Frozen BirdNET+ V3.0.1 embeddings + simple linear/mean-pooled baseline and MIL heads.
5. Frozen Perch v2 embeddings + simple linear/mean-pooled baseline and MIL heads on the 5-second eligible/common subsets.
6. A task-trained CNN/CRNN or comparable audio architecture using log-Mel features, with sufficient capacity to be a serious research competitor.

This order establishes strong reference systems, validates feature quality and prevents expensive end-to-end fine-tuning before data adequacy and shortcut behavior are understood.

### 6.2 Track A — BirdNET+ V3.0.1

- Pin the official V3.0.1 artifact, backend, precision, labels/taxonomy and checksum.
- Confirm that all three target taxa map to the correct model labels/IDs.
- Benchmark native target scores as zero-shot/reference outputs.
- Benchmark official embeddings with a trainable MIL head.
- Start with frozen embeddings. Consider encoder fine-tuning only if the exact backend supports it, the label/data gate has passed and the frozen-model results justify the experiment.
- Treat scores as model-derived outputs, not calibrated probabilities or ground truth.
- Record pretraining disclosures and possible overlap with Xeno-canto, non-public collections and other source cohorts.

A trainable MIL head fitted on Dataset v1 is a fitted teacher component; its predictions on its own training recordings are in-sample and require OOF handling before they can be used as student distillation targets.

### 6.3 Track B — Google Perch v2

- Pin the exact official checkpoint, source, checksum and runtime.
- Respect the 32 kHz, 5-second input contract.
- Benchmark native class/logit outputs as a zero-shot/reference system after verifying class-name/taxonomy mapping.
- Begin with frozen embeddings and a simple linear/mean-pooling baseline, then MIL heads.
- Do not assume fine-tuning support. Only add it after verifying the exact checkpoint/backend exposes a valid trainable implementation.
- Report its 2,325-recording Stage 10 5-second coverage limitation and common-subset comparisons.
- Disclose Xeno-canto and other known/possible pretraining overlap. Perch performance on an overlapping cohort is not independent-source generalization.

### 6.4 Track C — task-trained research model

Implement at least one capable task-trained audio architecture. The package should support higher-capacity CNN/CRNN or an audio transformer where resources and evidence justify it. A compact CNN can serve as a baseline, but the research comparison must not be limited to small models.

Start with frozen-feature and task-trained comparisons. Full encoder fine-tuning on this dataset may overfit source and duration cues, especially with limited negatives. Require strong regularization, fold-aware checkpoint selection and a clear ablation before considering it.

### 6.5 Track D — optional Bird-MAE/BEATs family

Do not make Bird-MAE or BEATs a mandatory first-phase dependency. Defer one optional transformer-family comparison until:

- the baseline, Perch and BirdNET comparisons are complete;
- the exact checkpoint, license and supported interface are verified;
- pretraining exposure and cohort overlap are documented;
- the 5-second/window requirements and coverage are quantified; and
- the experiment can answer a distinct research question.

Bird-MAE's published BirdSet/XCL pretraining is closely tied to Xeno-canto; it therefore carries the same cohort-exposure concern for the 1,414 Xeno-canto recordings. Do not use its result as an independent Xeno-canto generalization estimate. Do not use any checkpoint until its exact license and weights are verified.

### 6.6 Model registry and exposure ledger

For every candidate, record:

- Exact model/version/checkpoint/archive and SHA-256.
- Official source URL, model card/paper and license/acceptable-use terms.
- Declared pretraining data/corpora and dates.
- Exposure classification by Dataset v1 cohort: `documented_overlap`, `possible_overlap`, `unknown`, or `documented_disjoint` (only with evidence).
- Any known exact recording/source-ID overlap.
- Native input sample rate, segment length, channels, class/taxonomy mapping and preprocessing.
- Embedding dimension, logit/score semantics and output mask behavior.
- Frozen/trainable status and verified supported backend.
- GPU memory, runtime, feature-cache size and coverage/skipped rows by target/fold/cohort.

Do not label a pretrained model `external_disjoint` merely because it was downloaded separately. Pretraining exposure is a model-level and cohort-level property that requires evidence.

---

## 7. MIL architecture and experiments

### 7.1 MIL formulation

For a recording bag of windows \(x_1,\ldots,x_n\), an encoder creates window representations/logits. A pooling module aggregates these into recording-level scores. The bag-level weak label supervises the aggregate, not every window.

Implement and compare:

1. Mean pooling — primary simple reference.
2. Max pooling — reference only; sensitive to duration and noisy maxima.
3. Top-k mean pooling — tune `k` or selected fraction only on development data.
4. Log-sum-exp pooling — tune temperature only on development data.
5. Attention pooling — learned weights over instances; inspect attention concentration and stability.

Compare them under the same fixed-window-count bags and same fold/sample coverage. Variable-bag-size experiments are secondary. Do not assume attention pooling is best.

### 7.2 Non-MIL representation baseline

Include mean-pooled embeddings with a linear classifier as a required non-MIL baseline. It is a useful comparator for the complexity and variance of attention/MIL pooling, especially because many recordings are short and Perch's five-second view covers a smaller subset.

### 7.3 Pooling and bag diagnostics

Report:

- Score versus number of windows and original recording duration.
- Pooling score distribution and attention concentration.
- Stability of top-ranked windows across seeds/folds.
- Performance on common fixed-window-count bags.
- Performance across duration bins.
- Per-target number of bags with enough eligible windows.

### 7.4 Multi-label optimization

Use one objective/mask per target. A bag may be positive for multiple targets. Do not convert target labels to a mutually exclusive class.

Sampling must be recording/group aware. Do not oversample many windows from the same recording as if they were independent examples. Keep each recording's total contribution bounded and report unique recordings/groups represented per batch and epoch.

### 7.5 Controlled experiment matrix

After Phase 1.5 passes, compare:

- Frozen encoder + linear mean-pooled classifier.
- Frozen encoder + nonlinear/attention MIL head.
- Supported partial fine-tuning (only if justified and supported).
- Task-trained CNN/CRNN model.
- Mean, max, top-k, log-sum-exp and attention pooling under fixed-count bags.
- Fixed versus variable bag length.
- 16 kHz versus 32 kHz for student/task-trained input.
- Candidate student/task-model windows (1.0/1.5/2.0/3.0 s).

Do not change architecture, pooling, duration controls, loss and augmentation simultaneously. Each experiment must state one main hypothesis and record its ablation ID.

---

## 8. Augmentation policy

Augmentation is training-only. It must never alter validation-fold, locked-test or evaluation audio. Derived synthetic artifacts must carry source lineage and must never be merged back into Dataset v1.

### 8.1 Initial conservative transformations

After the label and data policy gates pass, benchmark modest identity-preserving transformations:

- Gain/amplitude variation within measured limits.
- Small temporal shifts/crops that preserve valid duration and target evidence assumptions.
- Mild background mixing only from an approved training-only pool with source IDs and exact mixing metadata.
- Spectrogram time/frequency masking on training features.

All transforms must be deterministic from recorded seeds and parameters. Do not apply aggressive pitch shifting, time stretching, reverberation or filtering without validation that relevant bird-call characteristics are preserved.

### 8.2 Stage 12 pools are not verified foreground windows

Stage 12's foreground entries are recording-level target-positive source pools with `foreground_purity` marked unverified. Do not crop arbitrary regions and call them clean target-call windows. Do not create synthetic mixtures with positive window truth merely because the recording is in the foreground pool.

The first baseline may use feature-space SpecAugment and conservative waveform perturbations. Synthetic target/background mixing is opt-in and requires a separate reviewed policy specifying how the target evidence is known to exist in the crop.

### 8.3 Fold-specific augmentation is mandatory

The Stage 12 manifest is restricted to `split_role == "train"`, not to development folds. It cannot be applied unchanged in five-fold development CV.

For every held-out development fold `k`:

- Join each Stage 12 pool row to `split_assignments` to obtain `development_fold` and group IDs.
- Exclude every source whose `development_fold == k` from the fold's training augmentation pool.
- Exclude locked-test and excluded rows under all circumstances.
- Verify that no `split_group_id`, `hard_group_id` or `session_cluster_id` represented in the held-out fold appears in the training pool.
- Save a fold-specific pool manifest, hash it and report eligible foreground/background entries and groups.

Under the recommended combined-development CV protocol, validation-role recordings may become training bags in folds where they are not held out, but the Stage 12 augmentation manifest does not contain them. Do not add validation-role audio as augmentation sources unless a separate owner-approved fold-pool policy is created. This restriction avoids silently changing the release's train-only augmentation policy.

### 8.4 Synthetic mix provenance

If mixing is approved, record source instance IDs, target IDs, crop intervals, source hashes, relative gains, SNR, transform chain, seed and generated artifact hash. Label the result `synthetic_constructed`; do not treat it as natural ground truth or use synthetic validation/test samples for natural performance claims.

---

## 9. Development evaluation, cross-validation and model selection

Evaluation is a first-class part of this project. Source confounding, exposure overlap, duration imbalance and weak labels can make an apparently high score misleading.

### 9.1 Recommended development protocol: frozen five-fold development CV

Stage 6 assigns `development_fold` values to both `train` and `validation` roles. `locked_test` and `excluded` rows have fold `-1`. The code assigns fold IDs at the `split_group_id` level, using a global round-robin assignment across target-signature/source-site strata. This does not guarantee that every target, negative stratum or source cohort has adequate support in every fold.

**Recommended Option A:** after owner approval, treat the combined `train` + `validation` roles as the development pool and use the existing frozen `development_fold` values for five-fold grouped cross-validation:

- Held-out fold `k`: all permitted development groups with `development_fold == k`.
- Training for fold `k`: all permitted development groups with `development_fold != k`.
- Locked test and excluded rows: never used in fitting, early stopping, thresholds, calibration, feature selection or hyperparameter selection.
- Groups stay intact; the unit is `split_group_id`, not individual windows.

Under Option A, the original `validation` role is **not** an untouched holdout. Both original train and validation roles are development data partitioned by the frozen folds. The locked test remains the only final holdout. The agent must not describe the original validation role as independent validation after adopting Option A.

After model selection, a final research model may be refit on the complete development pool if the selected recipe is frozen. Thresholds/calibration must be derived from development OOF predictions under the registered calibration policy; never from locked-test outcomes.

**Option B** (train role only with fixed validation holdout) must remain available as an alternative if Phase 1.5 proves the frozen five-fold coverage inadequate. Do not silently mix Option A and Option B, and do not create new folds or shuffle groups to improve results without owner approval.

### 9.2 Fold coverage and adequacy gate

Before training, create `reports/model_training/phase_1_5_data_adequacy.md` with counts by:

- target;
- development fold;
- original split role;
- source cohort;
- negative stratum;
- recording duration/bag-size bin;
- candidate sample rate and window length;
- eligible positive and negative recordings;
- unique split groups/hard groups;
- hours, both per target and union-deduplicated across targets.

For each target and fold, report whether both permitted positive and negative bags exist and whether they meet owner-approved minimum group/count/duration thresholds. Do not assume Stage 6's round-robin folds are class-balanced. If a target/fold has no valid positive or no valid negative, or fails the approved minimum-evidence criteria, do not report a normal five-fold score for that target. Do not reshuffle Stage 6. Stop and ask the owner to choose an alternative protocol or acquire more data.

Also report source-cohort cross-tabs. A cohort with only positive or only negative examples cannot support within-cohort discrimination estimates. Pooled performance must not be described as source-robust when no meaningful within-cohort label overlap exists.

### 9.3 Fold-specific augmentation and leakage control

The raw Stage 12 augmentation pool must be filtered separately for each fold as described in Section 8.3. Before each fold begins, emit an auditable fold manifest containing the training groups, held-out groups, feature-cache rows, augmentation sources and any excluded soft-overlap candidates. Assert zero group overlap between training and held-out bags and augmentation sources.

The `possible_overlap_cross_split` flag in Stage 6 is primarily a formal split-role overlap indicator involving locked test candidates; it is not sufficient by itself to audit all fold-level soft overlaps. For CV, derive fold-level candidate edges from the release's `facts/group_links.parquet` / soft-overlap evidence and frozen fold assignments. If the needed edge evidence is incomplete, report that limitation and do not claim candidate-clean fold evaluation.

### 9.4 Metrics and uncertainty

Report each target independently and macro-averaged results. At minimum:

- Average Precision (AP / area under the precision-recall curve) as the primary ranking metric candidate.
- ROC-AUC as a complementary ranking metric.
- Precision, recall, F1 and specificity at development-selected thresholds.
- Confusion counts, positive/negative counts, class prevalence, unique groups and eligible hours.
- Calibration: reliability curve and Brier score; report ECE only with defined binning and sample-size caveats.
- Performance by source cohort, negative stratum, duration, signal-quality flags, sample-rate/window eligibility and other meaningful cohorts where support permits.
- Coverage: eligible recordings/groups represented, omitted and skipped.

AP depends on positive prevalence. Always report prevalence and denominators; do not compare AP between cohorts without showing their label balance. A single macro-F1 or accuracy score is not sufficient.

Use **cluster bootstrap by `split_group_id`** for confidence intervals so dependent recordings/windows within a split group are not treated as independent. Use a pre-registered number of bootstrap replicates (recommended at least 1,000) and fixed seed. For model-versus-shortcut comparisons, use paired cluster-bootstrap differences on the same groups and folds. Report 95% confidence intervals unless another level is pre-registered.

Thresholds and calibration must be derived from development OOF predictions, using a pre-registered method. Never select thresholds on the locked test. Threshold selection is itself a development decision and must be reflected in the report.

### 9.5 Required shortcut baselines and robustness diagnostics

Run the following using the **same three-target label policy and same development folds** as the audio models:

1. Metadata-plus-duration baseline (technical metadata, source/cohort, recording duration, file/codec/recording properties only; no learned audio features).
2. Inactive-/low-activity-audio baseline using only permitted low-activity regions/features and never target-active windows.
3. Non-MIL mean-pooled pretrained-embedding linear probe.
4. Duration and fixed-window-count sensitivity tests.
5. Source-cohort and negative-stratum evaluations.
6. Codec, bandwidth and common-preprocessing ablations where technically meaningful.
7. Concordance sensitivity: remove `unsupported_weak_positive_*` positive rows for a training sensitivity run, while keeping the pre-defined evaluation label set fixed. Report how the result changes; do not relabel those recordings as verified negatives.
8. Cross-target activation diagnostics: score each target on recordings weak-positive for other targets. Label this as diagnostic activation only, not false-positive rate.

The Stage 11 five-category probe values (0.657, 0.666 and 0.552 balanced accuracy) are warning signals, not three-target baselines. Re-run task-matched probes.

### 9.6 Pre-registered shortcut pass/fail rule

`configs/training/selection_policy.yaml` must contain an explicit shortcut acceptance policy **before broad neural experiments**. It must specify:

- the metadata-plus-duration baseline and its input feature allowlist;
- the inactive-audio baseline;
- the primary metric and same-fold comparison protocol;
- an owner-approved minimum practical improvement margin (for example, `min_delta_macro_ap_over_metadata_duration`);
- bootstrap confidence level and method;
- whether the lower confidence bound on paired improvement must exceed that margin;
- required source cohorts/strata for within-cohort evaluation;
- diagnostic outcomes that disqualify a model from being described as a species-acoustic detector.

**Default rule:** a candidate cannot be called a validated species-acoustic model or selected as the research teacher if it does not exceed the metadata-plus-duration baseline by the pre-registered practical margin, with the pre-registered paired cluster-bootstrap confidence criterion, on the same folds and eligible examples. If the data cannot support that comparison, mark the result exploratory/inconclusive rather than inventing a threshold after seeing scores.

The exact practical margin and minimum support counts are owner decisions informed by Phase 1.5. Leave them unset in templates and block formal selection until they are approved. A candidate may still be studied diagnostically, but cannot pass the teacher-selection gate by ignoring a failed shortcut test.

### 9.7 Cross-split soft-overlap sensitivity

Stage 6 records `possible_overlap_cross_split` and `facts/cross_split_candidates.parquet` for ambiguous soft links involving formal split roles, including candidates that cross into locked test. The config explicitly calls for full and candidate-clean test metrics.

Every final test report must present:

- **Full-set metrics:** all otherwise eligible locked-test rows under the release's formal evaluation contract.
- **Candidate-overlap-excluded sensitivity metrics:** recompute after removing locked-test instances marked `possible_overlap_cross_split == true` and any additional test endpoints identified by the documented cross-split candidate edges.

Use the same principle for development CV: compute fold-specific candidate-overlap-excluded sensitivity metrics using soft-overlap edges crossing each fold's train/held-out boundary. The Stage 6 boolean alone does not cover every within-role cross-fold edge; use the underlying soft-link records where available.

Call the second result `candidate-overlap-excluded` or `candidate-clean sensitivity`, not a proven clean/independent subset. A soft candidate is not proof of duplicate audio, and exclusion does not establish source independence. Report how many rows/groups/hours are removed and how metrics change. Do not alter the frozen release assignments.

### 9.8 Model selection policy

Create and approve `configs/training/selection_policy.yaml` before broad experiments. It must specify:

- Development protocol (recommended Option A, pending owner approval).
- Fold coverage requirements per target/source/negative stratum.
- Primary metric (recommended macro-average per-target AP), secondary metrics and aggregation over folds.
- Cluster-bootstrap method, confidence level and replicates.
- Paired shortcut-baseline margin and pass/fail rule.
- Threshold/calibration method based on development OOF predictions.
- Minimum evidence/coverage per target/fold/cohort.
- Cross-split overlap reporting and disqualification rules.
- Source-exposure and source-confounding interpretation rules.
- Number of seeds/runs for finalists (recommended at least 3 where compute permits; fix exact rule before experiments).
- Tie-breaking rules including model size, runtime, robustness and maintainability.
- Exact point at which research teacher/student configurations are frozen.

No agent may choose favorable thresholds or practical margins after observing model results. No model should be selected solely by pooled AP if the shortcut or source-cohort gate fails.

### 9.9 Locked-test protocol

The locked test is report-only until the final architecture, checkpoint, preprocessing, feature extraction, thresholds, calibration, label/evaluation policy and selection criteria are frozen.

It must never be used for training, feature selection, early stopping, augmentation tuning, hyperparameter search, distillation-target generation for fitting, threshold/calibration selection or model selection.

Before the final event, save and hash code, model checkpoint(s), preprocessing, policy/configuration, target taxonomy mapping and evaluation script. Run one pre-registered report-only evaluation. Report full and candidate-overlap-excluded metrics, raw denominators, per-target hours/groups and all limitations.

If a defect requires changing the model or evaluation after locked-test inspection, disclose that the locked set is no longer a clean final holdout for the revised model. A new independent test set is required for a new confirmatory claim.

Even after final evaluation, the result remains recording-level weak-label performance, not verified window localization or field performance.

The executable gate must require the complete approved policy set and verify the checkpoint's release ID, manifest SHA-256, schema version, architecture, model configuration, preprocessing configuration and file digest before inference. It must acquire the release-level one-shot lock before loading any locked-test labels. A permit or caller-supplied digest alone is not proof of checkpoint provenance; inference and label access remain blocked if any binding is missing or inconsistent.

---

## 10. Teacher design and exposure control

### 10.1 Teacher selection

The research teacher may be one model or an ensemble only if the ensemble shows a reproducible development benefit and passes the shortcut, coverage and exposure gates. Select it using the pre-registered policy, not external benchmark rankings alone.

A frozen pretrained encoder with a trainable linear/MIL/attention head is a fitted model once the head has learned from Dataset v1. Its training-recording predictions are in-sample. Those predictions must not be used as OOF-independent distillation targets.

### 10.2 Model exposure by cohort

Maintain an exposure matrix for each pretrained candidate across at least these Dataset v1 cohorts:

- ESC-50 / Freesound-derived material.
- Xeno-canto.
- `rwtrain`.
- `rwtest`.
- Other/untagged/unknown.

Use `documented_overlap`, `possible_overlap`, `unknown` or `documented_disjoint`, with a source citation and rationale. Exact recording-level overlap is distinct from a shared source-corpus name. Do not claim disjointness merely because an exact match was not found.

Specific cautions:

- Perch v2 has declared pretraining exposure to public bird-recording sources including Xeno-canto; report its Xeno-canto results as exposed/overlap-sensitive, not independent.
- Bird-MAE uses BirdSet/XCL-derived training, closely connected to Xeno-canto; treat the Xeno-canto cohort as exposed/overlap-sensitive.
- BirdNET+ V3.0.1 has a broad pretraining corpus and disclosed model-data sources; classify each cohort from the official model documentation. Some collection exposure may be non-public or not fully enumerable; use `unknown` where exact overlap cannot be established.
- `rwtrain` is directly exposed to the separate Rwandan FarmMonitoring model. That model is disabled in Dataset v1 and is not a primary candidate teacher. Do not describe `rwtrain` as an independent cohort for the Rwandan model.
- `rwtest` is from the same project capture campaign as `rwtrain`; it is not a true independent field/site source.

Report each candidate's results by cohort where both positive and negative supervision exist. Cohort results without both labels are coverage descriptions, not discrimination metrics. A pooled score must not hide a model's dependence on a heavily represented/pretraining-exposed cohort.

### 10.3 OOF teacher predictions

For any teacher with any component fitted on Dataset v1 (including a MIL head on frozen embeddings), use out-of-fold predictions for training-recording distillation targets:

1. Use the frozen group-aware development folds.
2. For fold `k`, fit every Dataset-v1-learned component without fold `k` recordings/groups.
3. Generate predictions only for the held-out fold `k`.
4. Store instance/window/temporal IDs, timestamps, fold, teacher checkpoint hash, fitted-head hash, training-fold manifest hash, preprocessing and policy hashes.
5. Verify that no target prediction is generated by a fitted teacher that trained on the same `split_group_id`.
6. Never use locked-test recordings to fit a teacher or generate training targets for a fitted student.

For nested OOF distillation, bind the teacher to the verified Phase 6 freeze and independently derive the expected outer/inner fit and prediction groups from frozen Stage 6 assignments. Audit exact fold, instance, window and timestamp coverage; group isolation; checkpoint and fitted-head hashes; release/policy/config provenance; and reject missing, extra, duplicate or inconsistent records. A caller-supplied SHA string is not provenance unless it is verified against the referenced artifact and frozen teacher record.

Only genuinely zero-shot/native-label scores from an untouched pretrained model, with no Dataset-v1-fitted head or calibrator, are exempt from Dataset-v1 OOF fitting. A frozen encoder plus any head trained on Dataset v1 is **not** exempt.

### 10.4 Teacher prediction meaning

Teacher logits/scores are model-derived soft targets, not verified labels. Their exposure and calibration limitations must be documented. Do not turn teacher non-detections into confirmed negatives. Distillation losses must be masked by the approved student training-label policy and a separate approved teacher-confidence/alignment policy.

### 10.5 Teacher/student temporal alignment

Teacher and student may use different window lengths (e.g. 5-second Perch context and 1.5-second student windows). Do not copy one teacher score to every overlapping student window.

Implement a versioned time-interval mapping:

- Use the original recording time axis for all teacher/student intervals.
- Store start/end timestamps and window IDs.
- Define overlap weights or a documented aggregation between temporal supports.
- Mask partial, unsupported or uncovered regions.
- Compare interval-level alignment and bag-level distillation as separate objectives if useful.
- Test short recordings, incomplete tails, overlapping windows, gaps, resampling offsets and missing embeddings.
- Record the exact alignment method and configuration in every distillation run.

---

## 11. Deployment student and ESP32 path

### 11.1 Separate student objective

The student is a separate research/deployment model. At minimum, compare:

- **Direct student:** trained with permitted Dataset v1 recording-level supervision and the approved MIL objective, without teacher distillation.
- **Distilled student:** identical architecture, data, folds and optimization as far as possible, with the approved OOF teacher distillation objective added.

This controlled comparison is required to establish whether distillation helps. Do not assume it will. Keep the student window-level scores distinct from verified window labels.

`configs/training/distillation.yaml` is authoritative: if `enabled` is false, knowledge-distillation execution must fail rather than silently train as if enabled. Validate alignment, coverage, temperature, loss weight, OOF-audit and locked-test restrictions before training, and record the effective configuration and its hash in the run manifest. A direct-supervision student remains a distinct non-KD run.

Candidate architectures include DS-CNN, depthwise-separable CNN, MobileNet-like audio models, small CRNNs or other architectures compatible with the eventual target runtime. Research the highest-capacity architecture that is justified by validation; deployment model size is a separate optimization constraint.

### 11.2 Hardware decision gate

The exact ESP32 variant, available RAM/flash/PSRAM, microphone, acquisition path, audio front-end and inference runtime are not fixed. Therefore:

- Keep sample rate, window length and feature representation configurable during research.
- Evaluate 16 kHz and 32 kHz student arms.
- Treat 1.5 seconds as a candidate, not a locked contract.
- Measure target signal bandwidth before choosing 16 kHz; do not assume all useful calls lie below 8 kHz.
- Do not finalize architecture, feature extraction or quantization until the hardware decision is recorded.

### 11.3 Deployment measurements

On the actual board/runtime, measure:

- Flash/model size and tensor arena/peak RAM.
- Feature-extraction RAM and execution time.
- Inference latency per window and sustained throughput.
- Energy/power if measurable.
- Quantization-induced score drift and per-target metric change.
- Robustness to actual microphone response, field noise, clipping, gain and environmental conditions.

The neural model exports three per-window scores. A separate decision engine owns temporal aggregation, thresholds/hysteresis, persistence, cooldowns and deterrence actions.

---

## 12. Cloud training and reproducibility

### 12.1 Kaggle as primary execution environment

Use Kaggle GPU notebooks as the primary training environment because the local 8 GB laptop is not suitable for full foundation-model experiments. Keep all reusable training logic in importable repository modules. Notebooks are execution interfaces and experiment summaries, not the sole source of implementation.

Kaggle GPU type, memory, session limits, quotas and storage change over time. Inspect the active runtime at the start of every substantial run and record GPU model/VRAM, CPU, RAM, disk, CUDA/runtime and package versions. Do not assume a specific accelerator is always available.

Use private Kaggle datasets/notebooks where appropriate. Check the source-audio license and cloud platform terms before uploading audio. Avoid publishing raw audio, restricted model weights or derivatives without permission.

### 12.2 Checkpointing and resumability

Every substantial run must support:

- Periodic checkpointing and safe resume after interruption.
- Atomic checkpoint writes and integrity validation.
- Optimizer/scheduler/scaler state where applicable.
- Reproducible seeds and sampler state where practical.
- Separation between ephemeral scratch and persistent outputs.
- Export of logs, configs, manifests, metrics and checkpoints before session termination.

Do not rely on long uninterrupted notebook sessions, timers or in-memory state. A run is complete only when its artifacts are persisted, checksummed and registered.

### 12.3 Run manifest

Every experiment records:

- Run ID, timestamp, repository commit and training-code fingerprint.
- Dataset release ID, checksums/manifest identity and schema version.
- Input audio/feature manifest hashes.
- Label, fold, selection, shortcut and exposure policy versions/hashes.
- Split/fold/group protocol and candidate-overlap exclusions.
- Target order and exact label/mask semantics.
- Model family, architecture, pretrained checkpoint/version/hash/license.
- Cohort exposure matrix and pretraining disclosure.
- Preprocessing, sample rate, segment/window/bag and feature configuration.
- Augmentation configuration, fold-specific pool hash and random seeds.
- Loss, optimizer, scheduler, batch construction and hyperparameters.
- GPU/CPU/RAM/storage/runtime and dependency versions.
- Checkpoint hashes, OOF prediction hashes where relevant, metrics, confidence intervals, exclusions, warnings and final status.

Do not commit raw datasets, large feature caches or model weights to Git. Store them in private/versioned external storage with manifests and checksums. Commit code, configs, tests and lightweight metadata.

---

## 13. Repository architecture

Keep the existing dataset-preparation package isolated and immutable. Add a separate model-training package. Follow existing repository conventions where appropriate, but preserve these responsibilities.

Suggested structure:

```text
src/
├── biocase_pipeline/                 # Existing Dataset v1 Stages 0–13; do not alter for training
└── biocase_training/
    ├── release/                      # Read-only release discovery, checksums, schema checks
    ├── data/                         # Join contracts, manifests, split/fold audits
    ├── audio/                        # Canonical audio, windows, duration-controlled bags, features
    ├── labels/                       # Positive/negative joins, masks, policy validation
    ├── cohorts/                      # Source cohorts, model-exposure matrix, overlap reports
    ├── models/
    │   ├── interfaces.py
    │   ├── birdnet/
    │   ├── perch/
    │   ├── task_trained/
    │   ├── optional_transformer/
    │   └── student/
    ├── mil/                           # Pooling and bag aggregation
    ├── losses/                        # Masked multi-label objectives
    ├── augmentation/                  # Fold-specific, training-only transforms and provenance
    ├── training/                      # Trainer, sampler, checkpoint/resume
    ├── evaluation/                    # Metrics, cluster bootstrap, cohort/overlap metrics
    ├── shortcuts/                     # Metadata-duration and inactive-audio baselines
    ├── distillation/                  # OOF targets, temporal alignment and losses
    ├── export/                        # Quantization and deployment checks
    └── registry/                      # Run/model/checkpoint/exposure registry

configs/
└── training/
    ├── training_label_policy.yaml
    ├── cross_target_experiment_policy.yaml       # Disabled by default; owner approval required
    ├── development_cv_policy.yaml
    ├── selection_policy.yaml
    ├── shortcut_policy.yaml
    ├── exposure_policy.yaml
    ├── data.yaml
    ├── baseline_mil.yaml
    ├── birdnet3_mil.yaml
    ├── perchv2_mil.yaml
    ├── task_trained_audio.yaml
    ├── optional_transformer.yaml
    ├── augmentation.yaml
    ├── teacher.yaml
    ├── distillation.yaml
    └── student.yaml

notebooks/
└── kaggle/
    ├── 00_release_preflight.ipynb
    ├── 01_phase_1_5_data_adequacy.ipynb
    ├── 02_reference_and_shortcut_baselines.ipynb
    ├── 03_encoder_benchmarks.ipynb
    ├── 04_task_trained_mil.ipynb
    ├── 05_teacher_selection.ipynb
    ├── 06_student_distillation.ipynb
    └── 07_final_evaluation.ipynb

reports/
└── model_training/
    ├── release_preflight/
    ├── data_adequacy/
    ├── shortcut_baselines/
    ├── benchmarks/
    ├── teacher/
    ├── distillation/
    └── deployment/
```

The proposed notebook names are orchestration interfaces only. Reusable logic, tests and command-line interfaces remain authoritative in the repository.

---

## 14. Implementation phases and acceptance gates

Implement phases in order. A later phase must not bypass a failed earlier gate. Phases 0–3 may be started immediately. Phase 1.5 must complete before neural supervised training.

### Phase 0 — Repository and release preflight

- Read the overall plan, dataset-pipeline plan, Dataset v1 schema, dataset card, limitations and relevant Stage 5a/6/9/10/11/12/13 code/reports.
- Verify release ID, checksums, schema and Stage 13 status.
- Record current repository commit, working-tree state and code fingerprint.
- Confirm the training package cannot mutate Dataset v1 artifacts.
- Verify availability and paths of required Parquet tables and canonical audio.

**Gate:** a read-only release reader identifies the exact frozen release and verifies integrity without modifying it.

### Phase 1 — Exact data contract and manifest builder

- Implement schema-aware readers for `target_labels`, `split_assignments`, `negative_strata`, window indexes, localized labels (if ever present), canonical-audio manifests and Stage 12 augmentation pools.
- Implement the exact positive join `target_labels.entity_id -> split_assignments.instance_id` and negative join `negative_strata.instance_id -> split_assignments.instance_id`, retaining `target_id`.
- Check logical key uniqueness, PK/FK integrity, nulls, row cardinality and formal-use/split semantics.
- Build deterministic per-recording/per-target manifests with source/group/fold/window metadata.
- Reconcile positive/negative/unknown counts with release reports.
- Compute both per-target negative duration budgets and the union of unique physical negative hours.

**Gate:** manifests and counts reconcile with the release; unknown, masked, quarantined, excluded and non-permitted rows stay out of binary supervision; all joins are covered by tests.

### Phase 2 — Policy/configuration interfaces

- Implement fail-closed loaders and validators for `training_label_policy.yaml`, `development_cv_policy.yaml`, `selection_policy.yaml`, `shortcut_policy.yaml` and `exposure_policy.yaml`.
- Add the optional cross-target policy schema but keep it disabled.
- Define policy metadata: version, author/owner approval, approval date, rationale, source release and hash.
- Validate masks and report counts before any training command can start.
- Implement a policy-decision report that lists all unset owner choices.

**Gate:** invalid or unapproved policy blocks real supervised training; data audits and synthetic tests still work. No agent invents owner-level choices.

### Phase 3 — Audio/model interfaces and synthetic tests

- Implement canonical audio reader, no-padding window index, duration-controlled bag sampler and feature cache interface.
- Implement BirdNET/Perch adapter contracts and lightweight model-forward interfaces; do not download or fine-tune large models without resource/license preflight.
- Implement MIL pooling interfaces and masked-loss unit tests on synthetic fixtures.
- Test multiple positive labels, unknown masks, no negatives, short/incomplete recordings, Perch 5-second eligibility, deterministic fold sampling and checkpoint resume.
- Run zero-shot/native-score or embedding extraction smoke tests only when approved by model license and cloud policies.

**Gate:** deterministic data/model infrastructure passes synthetic tests; no unapproved real-data supervised results are produced.

### Phase 1.5 — Data adequacy, fold power and shortcut baseline gate

This phase must run after the label policy is approved but **before neural supervised experiments**.

- Produce per-target/fold/cohort/stratum counts, unique groups, recording durations and deduplicated hours.
- Report positive and clean-negative support in every fold; quantify whether each target/fold can support AP, ROC-AUC, calibration and threshold estimates.
- Calculate confidence-interval width/uncertainty diagnostics where possible from fold-level baselines and group-level resampling. State clearly what can and cannot be estimated with the available groups.
- Run metadata-plus-duration and inactive-audio shortcut baselines under the same development-fold and label contracts.
- Report full and candidate-overlap-excluded development metrics where fold-level soft-edge evidence permits.
- Report source cohort × target × label cross-tabs and identify cohorts where both labels are absent or unbalanced.
- Report Perch 5-second eligible counts by target/fold/cohort and common-subset coverage.
- Report 16 kHz versus 32 kHz frequency/eligibility summary for the student candidates.
- Produce an explicit proceed/block recommendation per target and per model track.

**Gate:** the owner approves minimum evidence thresholds, practical shortcut margin and selected development protocol based on this report. If the current folds do not support a target's comparison, do not reshuffle the release; stop and obtain owner direction or additional data.

### Phase 4 — Supervised MIL baseline

Only after the label, CV, shortcut and Phase 1.5 gates pass:

- Train the first task-trained recording-level MIL baseline.
- Use duration-controlled fixed-count bags as the primary setting.
- Compare mean pooling and one more expressive pooling method initially; expand the pooling matrix under controlled ablations.
- Run the registered shortcut/source/overlap diagnostics.
- Save OOF development predictions, complete manifests and checkpoint/resume artifacts.

**Gate:** reproducible per-target and macro metrics with fold support, confidence intervals, shortcut comparisons and no group/augmentation leakage.

### Phase 5 — Pretrained encoder benchmarks

- Add BirdNET+ V3.0.1 and Perch v2 adapters using verified official checkpoints/interfaces.
- Run native-score references, frozen embedding extraction, linear mean-pool probes and MIL heads.
- Compare on common eligible subsets and show model-specific coverage differences.
- Add Bird-MAE/BEATs only if the optional-track gate passes.
- Record cohort-specific exposure and checksum every model/feature artifact.

**Gate:** fair benchmark on identical folds/labels/eligible examples where possible; documented model input, exposure, license, coverage and shortcut outcomes.

### Phase 6 — Fine-tuning and research teacher selection

- Consider trainable/partial/full encoder tuning only if supported by the exact checkpoint and justified by earlier results.
- Run multiple seeds for finalists under the approved policy.
- Evaluate unsupported-positive concordance sensitivity and source/duration robustness.
- Apply the pre-registered shortcut pass/fail and model-selection rules.
- Freeze the chosen research teacher with code/config/checkpoint/exposure hashes and a selection report.

**Gate:** the research teacher passes all mandatory selection criteria. If no model passes, report no qualified teacher rather than weakening criteria after seeing results.

### Phase 7 — OOF teacher prediction generation

- Generate OOF predictions for every teacher component fitted on Dataset v1, including fitted MIL heads.
- Keep zero-shot/native-score references separately identified.
- Persist timestamps, folds, temporal IDs, teacher/head hashes and training-fold manifests.
- Verify held-out groups were not included in the teacher fit that generated their predictions.

**Gate:** OOF audit passes; predictions are reproducible and temporally traceable.

### Phase 8 — Student and distillation comparison

- Train a direct-supervision student.
- Train an otherwise matched student with approved OOF distillation.
- Implement/test teacher-student temporal alignment.
- Compare both students on identical development folds, masks, coverage and evaluation labels.
- Document whether distillation improves performance, calibration, robustness or resource use.

**Gate:** evidence supports or rejects distillation; it is not assumed to help.

### Phase 9 — Hardware-specific optimization

- Record exact board, RAM/flash/PSRAM, microphone, audio acquisition path and runtime.
- Select sample rate/window/features using hardware tests and spectral evidence.
- Quantize, including INT8 where appropriate, and compare pre/post-quantization score drift and per-target metrics.
- Measure full audio + feature + inference pipeline latency and memory on actual hardware.

**Gate:** the selected student meets documented hardware constraints and retains owner-approved performance/robustness limits.

### Phase 10 — Final locked-test evaluation and release

- Freeze code, checkpoint, preprocessing, label/evaluation policy, fold/threshold/calibration rules and model registry entry.
- Save hashes before accessing locked-test outcomes.
- Run one report-only final evaluation.
- Report full and candidate-overlap-excluded metrics, denominators, uncertainty and limitations.
- Publish a model card/reproducibility package without unauthorized source audio or weights.

**Gate:** the final report distinguishes recording-level weak-label metrics from verified window-level performance and field performance.

---

## 15. Testing requirements

The training package must include unit, integration and acceptance tests.

### 15.1 Release and data contract

- Release checksum and schema validation.
- Expected table/column presence and critical type checks.
- `target_labels.target_label_id` uniqueness and logical `(entity_id,target_id,label_scope)` checks.
- Explicit `entity_id == instance_id` mapping check against split assignments.
- `negative_strata` logical `(instance_id,target_id)` uniqueness and `negative_record_id` primary-key validation.
- Exact positive/negative/split joins; null and duplicate joins fail closed.
- Reconciliation of target-label counts with reports.
- `clean_negative_eligible` filtering requires `bag_state == "0"`, permitted formal use and allowed role.
- Stage 5a `weak_negative_eligible` alone cannot authorize training negatives.
- Source release and Stage 12 artifacts remain read-only.

### 15.2 Labels and policy

- Unknown values are masked exactly.
- Silver rows with zero silver loss mask never contribute loss.
- Positive for one target never implicitly becomes a negative for another.
- Cross-target experimental policy is disabled by default and cannot leak into primary metrics.
- Excluded, quarantined, contaminated, incomplete, non-permitted and screen-incomplete rows never enter loss.
- Stage 9 clean-negative mask overrides only the downstream training mask under approved policy; release source masks remain unchanged.
- One-sided target/fold supervision blocks or invalidates the run under the configured policy.

### 15.3 Fold and augmentation integrity

- Only Stage 6 frozen `development_fold` values are used.
- No `split_group_id` appears in both training and held-out fold.
- Fold-specific Stage 12 pool excludes held-out groups.
- No validation/locked-test/excluded pool item enters the augmentation source pool under current policy.
- Soft-overlap edges crossing a fold are reported and candidate-excluded sensitivity metrics are computed where possible.
- Locked-test candidate-overlap flags generate full and candidate-excluded reports.

### 15.4 Audio, windows and models

- Canonical sample rate, channels and tensor shapes.
- Stable window IDs/timestamps and source checksums.
- No silent padding inconsistent with the release contract.
- Correct treatment of short recordings and incomplete tails.
- Perch 5-second eligibility and skipped-recording reporting.
- BirdNET version/backend/label mapping and embedding dimensions are pinned and validated.
- Deterministic duration-controlled bag sampling.
- Feature cache invalidates when audio, checkpoint or preprocessing hash changes.

### 15.5 Training, statistics and evaluation

- Masked loss ignores unknown targets exactly.
- Loss normalization is not dominated by window count.
- Multiple positive targets are supported.
- Metrics use only permitted eligible recording/target pairs.
- AP/ROC-AUC denominators and prevalence are reported.
- Cluster bootstrap resamples `split_group_id`, preserving cluster dependence.
- Paired shortcut comparisons use the same examples/folds.
- Threshold/calibration selection never reads locked-test labels.
- Metadata-duration and inactive-audio baselines are reproducible.
- Full and candidate-overlap-excluded metrics are both produced.
- Cohort metrics do not present single-class cohorts as discrimination results.

### 15.6 Checkpoints and distillation

- Resume preserves run identity, optimizer state and sampler state where required.
- Checkpoints/feature caches/OOF outputs tie to code/config/data hashes.
- Fitted teacher predictions are demonstrably out-of-fold.
- Zero-shot native predictions are correctly distinguished from fitted-head outputs.
- Teacher/student temporal alignment handles overlaps, gaps, tails and sample-rate offsets.
- Direct and distilled student comparisons use identical data and evaluation contracts.
- Quantization reports score and metric drift.

---

## 16. Reporting and scientific claims

Every experiment report must include:

1. Research question, hypothesis, experiment ID and pre-registration reference.
2. Dataset release ID, schema, manifest and integrity status.
3. Exact label policy, source tables, join keys and eligible positive/negative counts by target/fold.
4. Unique recordings/groups, hours, negative strata, cohort composition and skipped entries.
5. Development folds, role handling, overlap candidates and fold-specific augmentation pool hashes.
6. Model/checkpoint/version/license/exposure, features, sample rate, window/bag configuration and pooling method.
7. Training configuration, seeds, hardware/compute and runtime.
8. Per-target and macro AP/ROC-AUC/threshold metrics, prevalence, denominators and cluster-bootstrap confidence intervals.
9. Metadata-duration/inactive-audio baseline comparisons and paired improvement intervals.
10. Full and candidate-overlap-excluded metrics where applicable.
11. Source-cohort/duration/negative-stratum diagnostics and exposure limitations.
12. Artifacts, checksums, warnings, policy deviations and unresolved risks.

Use precise claim language:

- Acceptable: “recording-level classification performance on the eligible Dataset v1 weak-label development/test subset.”
- Not acceptable: “window-level bird-call detection accuracy” without independent human-localized window labels.
- Not acceptable: “species-exclusive three-way discrimination” when cross-target absence is not established.
- Not acceptable: “field false-alarm rate” based solely on the current limited locked-test negative budget.
- Not acceptable: “independent-source generalization” when held-out-source evaluation is infeasible or pretrained-model exposure is unresolved.
- Not acceptable: “all positive windows are confirmed target calls.”
- Not acceptable: “candidate-overlap-excluded results prove independent data” merely because soft-overlap candidates were removed.

The absence of window labels does not prevent recording-level research, but it limits window-level and field claims. The thesis must state this distinction clearly.

---

## 17. Agent operating rules

Any coding agent implementing this plan must:

1. Read the current repo docs, schemas, Stage 5a/6/9/10/11/12/13 code and release reports before changing files.
2. Verify the current Git commit and release fingerprint; do not assume `main` matches a prior review.
3. Keep Stage 0–13 and Dataset v1 immutable. Do not rerun/rebuild the dataset as part of training work.
4. Put training logic in a separate package; do not rewrite dataset-preparation stages.
5. Implement `target_labels.entity_id -> split_assignments.instance_id` exactly; do not invent `target_labels.instance_id`.
6. Use Stage 9 `negative_strata.clean_negative_eligible` plus its `instance_id,target_id` key as the current clean-negative authorization; do not use `weak_negative_eligible` alone.
7. Preserve release masks; build any approved downstream training mask separately.
8. Keep cross-target negatives disabled unless explicitly approved under a separate policy.
9. Do not begin real supervised training without approved label/CV/selection policies and a passed Phase 1.5 gate.
10. Never use locked test for fitting, tuning, thresholds, calibration, feature selection, early stopping or fitted-student distillation targets.
11. Use frozen Stage 6 folds and implement fold-specific augmentation filtering; never reuse the raw Stage 12 pool unchanged in every CV fold.
12. Report full and candidate-overlap-excluded sensitivity metrics; do not treat possible-overlap flags as proof of duplicates.
13. Never convert unknown/silver/unlocalized windows into confirmed negatives or positives.
14. Do not assume a pretrained model supports fine-tuning; verify exact checkpoint/backend and license.
15. Pin model versions, checksums, labels/taxonomy, preprocessing and external-source exposure.
16. Keep notebooks thin; put reusable logic in modules, CLI commands and tests.
17. Support checkpoint/resume and persist artifacts; do not rely on long sessions or timers.
18. Do not run expensive experiments before integrity, policy, support and shortcut gates pass.
19. After each phase, run tests, inspect outputs and report exact evidence. Do not claim success without a reproducible artifact.
20. Do not silently alter owner-approved labels, splits, exposure claims, licenses, thresholds or hardware requirements. Propose changes and wait for owner approval.
21. At completion, report completed phases, code/tests, metrics/artifacts, unresolved risks and the next blocked gate.

---

## 18. Owner decisions and policy templates

Agents may implement configuration validators, reports and synthetic fixtures. They must not make the following decisions implicitly.

### 18.1 Training-label policy

- Approve which positive source/label origins are included.
- Approve the Stage 9 clean-negative strata allowed for each target.
- Approve per-target loss weighting and any balancing strategy.
- Confirm how incomplete screening and exposure cohorts are handled.
- Decide whether any separate heuristic cross-target negative arm is allowed (default: no).

### 18.2 Development protocol

- Recommended: Option A, five-fold CV across the combined train+validation development pool using frozen Stage 6 folds.
- Confirm that the original validation role will no longer be described as an untouched holdout under Option A.
- If Option A lacks per-target/fold support, decide whether to use Option B or acquire more data; do not reshuffle Dataset v1 silently.

### 18.3 Statistical/model-selection policy

- Approve primary metric (recommended macro per-target AP), secondary metrics and fold aggregation.
- Approve minimum per-target/fold group/count/hour thresholds after reading Phase 1.5.
- Approve practical AP improvement margin over metadata-plus-duration baseline.
- Approve confidence interval and bootstrap settings.
- Approve shortcut diagnostic disqualification criteria and required cohort overlap.
- Approve finalist seed count and teacher/student tie-breaking rules.

### 18.4 Pretrained models and exposure

- Approve selected checkpoint/version/license after exact model registry review.
- Decide whether optional Bird-MAE/BEATs work is justified or deferred.
- Approve cloud upload/use of private source audio after license/terms checks.

### 18.5 Hardware and additional data

- Select ESP32 variant, memory, microphone, acquisition path and runtime before final student architecture.
- Decide whether independent source recordings or a small human-localized audit will be added in future work. Annotation is not currently mandatory, but some independent localized truth would materially strengthen window-level claims.

### 18.6 Required policy templates

Use explicit `null`/unset values for owner decisions; validators must block dependent work while mandatory fields remain unset. Do not invent placeholder thresholds that accidentally pass.

`selection_policy.yaml` should include at minimum:

```yaml
version: null
owner_approved: false
development_protocol: five_fold_combined_train_validation  # recommended; requires owner approval
primary_metric: macro_average_precision
secondary_metrics: [per_target_average_precision, per_target_roc_auc]
bootstrap:
  cluster_key: split_group_id
  confidence_level: 0.95
  replicates: 1000
shortcut_gate:
  baseline: metadata_plus_duration
  practical_delta_macro_ap: null  # owner must set after Phase 1.5
  require_paired_ci_lower_bound_above_margin: true
minimum_support:
  per_target_per_fold_positive_groups: null
  per_target_per_fold_negative_groups: null
  per_target_per_cohort_both_classes: null
finalist_seeds: null
locked_test:
  one_final_report_only_event: true
```

`training_label_policy.yaml` must contain explicit positive/negative table and field contracts, predicates, per-target mask rules, formal-use/role constraints and approval metadata. Its default must deny cross-target negatives and silver loss.

---

## 19. External technical references

Use the exact official documentation and model record corresponding to the checkpoint actually used. Recheck versions, licenses, acceptable-use restrictions and input interfaces at implementation time.

- [BirdNET+ V3.0 developer repository and model information](https://github.com/birdnet-team/birdnet-V3.0-dev)
- [BirdNET official model documentation](https://birdnet-team.github.io/birdnet/stable/reference/models.html)
- [BirdNET embeddings guide](https://birdnet-team.github.io/birdnet/stable/guides/embeddings.html)
- [BirdNET V3.0.1 Zenodo model release](https://zenodo.org/records/24362980)
- [Google Perch bird vocalization classifier on Kaggle](https://www.kaggle.com/models/google/bird-vocalization-classifier)
- [Bird-MAE research implementation](https://github.com/DBD-research-group/Bird-MAE)
- [Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks)
- [Kaggle efficient GPU usage guidance](https://www.kaggle.com/docs/efficient-gpu-usage)

The current BirdNET official documentation lists Acoustic Model V3.0 at 32 kHz, 3-second default segments (configurable in supported interfaces) and 1,280-dimensional embeddings. The V3.0.1 export fixes are described in the official release record. Perch v2 is documented at 32 kHz, 5-second segments and 1,536-dimensional embeddings. These are planning facts, not substitutes for pinning the exact downloaded artifact and verifying its runtime.

For Perch, Bird-MAE, BEATs or any other candidate, the implementing agent must add the exact official checkpoint/model-card citation, version, checksum, license, training-data disclosure and interface to the model registry. Do not rely solely on secondary summaries when an official source is available.

---

## 20. Final direction

BioCASE should pursue the strongest research model justified by its supervision and evaluation evidence, then develop a separate student for the eventual embedded platform. The central risk is not whether the first neural architecture is a CNN or transformer; it is whether the supervision, folds, augmentation, source-exposure analysis and evaluation support valid conclusions.

**Proceed now with Phases 0–3:** release reader, exact join contracts, integrity checks, manifests, policy validators, audio/model interfaces and synthetic tests. After owner approval of the label policy, run **Phase 1.5** for fold/data adequacy, source-cohort support, Perch coverage, and task-matched shortcut baselines. **Do not begin neural supervised model training until Phase 1.5 passes and the CV, shortcut and model-selection policies are approved.**

The recommended development protocol is frozen five-fold CV across the combined train+validation pool, subject to owner approval and adequate per-fold support. Every augmentation pool must be fold-specific. All model comparisons must disclose pretrained-data exposure and show both full and candidate-overlap-excluded sensitivity metrics where applicable. The teacher-to-student path must use OOF predictions for any Dataset-v1-fitted teacher component and must be compared against a direct-supervision student.

The intended result is a reproducible, auditable training pipeline that pursues strong species recognition without changing Dataset v1 or making claims the available labels cannot support.
