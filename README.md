# BioCASE Audio System — Dataset Preparation Pipeline (Stages 0–13)

> **Current training governance:** Use the approved v2 XC-primary policies in `configs/training/v2_xc_primary/` and checksum-pinned grouping overlay v2.0.0. Estifanos Kebede recorded approval on 2026-12-23. The v1 decisions dated 2026-12-22 remain historical. Within-XC macro AP is primary, thresholds come from XC OOF only, and pooled metrics are diagnostic. Phase 4 remains blocked whenever the approved support or shortcut gates fail. Cross-target experimentation remains disabled. See [v2 owner decisions](docs/V2_OWNER_SIGN_OFF_DECISIONS.md) and [Kaggle execution](docs/kaggle_execution.md).


Offline AI-Based Smart Pest Detection and Deterrence System for Ethiopian Smallholder Farms.

This repository implements the complete **Stages 0–13** (Pass A1 and Pass A2) BioCASE Dataset v1 Preparation Pipeline ([docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md](docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md) and [docs/MASTER_PLAN_v1.4.md](docs/MASTER_PLAN_v1.4.md)).

> **Strict Separation of Dataset Preparation & Model Development:** Pipeline execution stops cleanly at Stage 13 release validation. Training neural detectors, teacher/MIL models, or running ESP32 deployment benchmarking remain strictly downstream after Dataset v1 owner sign-off.

## Implemented Stages

| Stage | Pass | Operation | Key Outputs (`../biocase_dataset_v1_r2`) |
|---|---|---|---|
| **0** | A1 | Run initialization, root validation, disk check, versioned config snapshot | `run_metadata.json`, `config_snapshot.yaml`, `config_history/`, `registered_roots.parquet`, `stage_status.json` |
| **1** | A1 | Recursive inventory, SHA-256 `content_id`, relocation-independent `instance_id` | `facts/files.parquet`, `facts/folder_taxonomy.parquet`, `facts/file_hashes.parquet`, `reports/inventory_report.md` |
| **2** | A1 | Streaming FFmpeg decode, per-channel signal health, stereo diagnostics, 16 kHz `soxr` VHQ dup hash | `facts/decode_results.parquet`, `facts/audio_measurements.parquet`, `facts/signal_health.parquet`, `facts/stereo_diagnostics.parquet`, `facts/duplicate_analysis_manifest.parquet`, `reports/decode_report.md` |
| **3** | A1 | Provenance resolution, embedded tags, sidecars, external manifest, license & `rwtrain`/`rwtest` candidate tokens | `facts/source_metadata.parquet`, `facts/source_recordings.parquet`, `facts/license_attribution.parquet`, `facts/unresolved_provenance.parquet`, `reports/provenance_coverage_report.md` |
| **4** | A1 | Staged duplicate detection (exact byte/PCM, verified ID, spectral-peak constellation + aligned correlation), planted control check, session clustering | `facts/duplicate_exact.parquet`, `facts/duplicate_candidates.parquet`, `facts/group_links.parquet`, `facts/hard_groups.parquet`, `facts/session_clusters.parquet`, `facts/soft_group_attributes.parquet`, `reports/duplicate_validation_report.md` |
| **5a** | A1 | Deterministic pre-model labels (`{1, 0, unknown}`, co-occurrence `also_species`, folder/source conflicts, ESC-50 `1,6,9` vs generic `14 chirping_birds` unknown) | `facts/label_evidence.parquet`, `facts/canonical_label_map.parquet`, `policy/target_labels.parquet`, `policy/training_label_contract.yaml`, `policy/review_items.parquet`, `reports/label_contract_report.md` |
| **6** | A1 | Indivisible `split_group_id` union over hard/session groups, component guard, strict owner-approval + `development_fold_count` freeze gate & stratified splits | `policy/split_groups.parquet`, `policy/split_assignments.parquet`, `facts/cross_split_candidates.parquet`, `reports/pre_freeze_exclusion_impact.md`, `reports/split_freeze_decision.md`, `reports/grouping_feasibility_report.md` |
| **7** | A2 | Direct original-decode 32 kHz & 16 kHz mono signed int16 WAV generation with consistent ~0.91 Nyquist passband filter & synthetic resampler check | `canonical_audio/32k/*.wav`, `canonical_audio/16k/*.wav`, `facts/canonical_audio_manifest.parquet`, `reports/resampler_validation.md` |
| **5b** | A2 | Post-freeze learned-model evidence: BirdNET v2.4.0 (`48 kHz`, `3.0s`) + optional Rwandan FarmMonitoring v9 (`32 kHz`, `1.5s`) cross-model concordance | `facts/model_evidence.parquet`, `facts/model_screen_summary.parquet`, `facts/model_concordance.parquet`, `facts/target_contamination_candidates.parquet`, `reports/post_evidence_exclusion_impact.md` |
| **8** | A2 | Non-learned bandpass (1–8 kHz, 25 ms / 10 ms) activity & 20th-percentile noise-floor coverage strata (`secondary_reporting_strata_only`) | `facts/activity_intervals.parquet`, `facts/activity_summary.parquet`, `reports/coverage_report.md` |
| **9** | A2 | Clean negative stratification (`environment_clean`, `other_bird_clean`, `cross_target_weak_negative_clean`, `quarantined_contaminated`), hard-group deduplicated hours | `policy/negative_strata.parquet`, `reports/negative_duration_budget.md`, `reports/negative_eligibility_report.md` |
| **10** | A2 | No-padding window eligibility (`1.0, 1.5, 2.0, 3.0 s` + `5.0 s` teacher), fixed-hop index, verified `window_target_labels` + traceable `silver_window_labels` | `policy/window_eligibility.parquet`, `policy/evaluation_window_index.parquet`, `policy/window_target_labels.parquet`, `policy/silver_window_labels.parquet`, `reports/window_coverage_report.md` |
| **11** | A2 | Source-confounding shortcut diagnostics (`tech_metadata`, `expanded_metadata`, non-learned low-activity LTAS probes, `GroupKFold`, held-out source) | `facts/shortcut_features.parquet`, `facts/shortcut_probe_results.parquet`, `reports/source_confounding_report.md` |
| **12** | A2 | Split-aware augmentation recipe (`train` permitted only, class-independent transforms, seed/purity policy) & source pool manifest | `policy/augmentation_config.yaml`, `derived/augmentation_pool_manifest.parquet`, `reports/augmentation_policy.md` |
| **13** | A2 | Structural release validation (PK/FK, source SHA-256 immutability, zero leakage, contract gates) & checksummed release bundle | `release/dataset_card.md`, `release/limitations_and_claims.md`, `release/final_audit_report.md`, `release/release_validation.json`, `release/release_manifest.json`, `release/checksums.sha256`, `release/dataset_v1_schema.md` |

## Configuration & Methodological Guarantees

Active configuration: `configs/dataset_v1.yaml`
- **Primary input root:** `./dataset` (never modified; historical `report/_dataset_audit/` retains prior snapshot path unmodified)
- **Output root:** `../biocase_dataset_v1_r2`
- **External manifests (optional):** `paths.external_provenance_manifest` (Stage 3 source metadata), `paths.localized_annotations_manifest` (Stage 10 independent human interval annotations)
- **Three-state label contract (`{1, 0, unknown}`):**
  - Unknown (and generic ESC-50 `14 chirping_birds`) is never converted into `0`.
  - Recording-level positives (`bag_state == "1"`) NEVER automatically propagate to `window_state == "1"` (`window_state` stays `"unknown"` unless `paths.localized_annotations_manifest` independently localizes that interval).
  - Weak negatives default to `loss_mask = 0`, `label_weight = null`, `weight_policy = "unset_downstream"`.
  - Optional Layer 4 `policy/silver_window_labels.parquet` strictly separates model-localized training candidates (`is_verified_ground_truth=false`, `may_use_for_natural_window_eval=false`, `silver_loss_mask=0` outside permitted `train` unpadded student windows and blocked/restricted on `unknown_exposure` or `possible_public_training_archive_overlap`) from ground truth, never turns non-detections or padded clips into negatives/positives, and never turns unlocalized weak-negative recording labels (`bag_state == "0"`) into window-level `silver_state == "0"` (preserving `clean_weak_neg_eligible` separately).
- **Stage 6 Freeze Gate:** Blocks unless `config_status == "owner_approved"`, `splits` fractions sum to `1.0`, `random_seed` and `development_fold_count >= 2` are explicitly configured, no `grouping_infeasible` component violations occur, and `formal_use_status == "permitted"` entries exist.
- **BirdNET + Rwandan Dual-Evidence Extension (Stage 5b):** See [docs/dataset_v1_schema.md](docs/dataset_v1_schema.md#rwandan-model-methodological-extension). Rwandan FarmMonitoring predictions (`FarmMonitoring_2024_Cloned` v9) are disabled by default (`rwandan_model.enabled: false`), explicitly tag training/project exposure (`in_training_source_rwtrain`, `same_project_source_rwtest`), never act as ground truth, and never unilaterally quarantine clean negatives unless `rwandan_model.allow_contamination_exclusion: true`.

## Prerequisites (Windows)

- Python 3.11+ (tested on Python 3.14.7)
- FFmpeg & FFprobe on `PATH` (decoding & probing; resampling uses Python `soxr`)
- `birdnet_analyzer` (v2.4.0) + TensorFlow Lite runtime (`tensorflow` / `tflite-runtime`) for Stage 5b

## Installation (PowerShell)

Base pipeline + tests:
```powershell
python -m pip install -e ".[dev]"
```

Reproducible ML training environment (compatible major-version constraints; install CUDA-enabled PyTorch wheels separately for GPU hosts such as Kaggle):
```powershell
# CPU / local verification
python -m pip install -e ".[ml,dev]"

# Optional Phase 5 pretrained-encoder dependencies (BirdNET+ / Perch v2)
python -m pip install -e ".[encoders]"

# Optional Phase 10 cross-machine shared locked-test lock backends (GCS / S3)
python -m pip install -e ".[cloud-lock]"

# Verify installed versions and hardware runtime
python -m biocase_training runtime-info
```

## Running Tests

```powershell
python -m pytest -v
```

## Execution Commands (PowerShell)

Dry-run validation:
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --dry-run
```

Run Pass A1 pre-freeze stages (0, 1, 2, 3, 4, 5a — automatic default while `config_status != "owner_approved"`):
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --pass prefreeze --workers 4
```

Run full Pass A1 + Pass A2 (Stages 0–13, requires `config_status: "owner_approved"`):
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --pass all --workers 4
```

Run Kaggle offline fixed-model evidence caching profile (Stage 5b only against frozen manifests):
```powershell
python -m biocase_pipeline run --profile kaggle-evidence --config configs/dataset_v1.yaml
```

Run provisional research-only exploration (Stages `0–5a` + isolated `provisional/` splits/reports without forging `formal_use_status` or bypassing Stage 6 freeze):
```powershell
python -m biocase_pipeline run --profile provisional-research --config configs/dataset_v1.yaml --workers 6
```

Run a single stage (`0..13`, `5a`, `5b`), resume, or verify checksums/schemas:
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --stage 4
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --resume
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --verify-only
```

## Downstream Model-Training Pipeline (`biocase_training`)

Implemented as a **separate, modular package** under `src/biocase_training/` following [docs/Model_Training_Master_Plan.md](docs/Model_Training_Master_Plan.md) (v1.2). It treats the frozen Dataset v1 release (`../biocase_dataset_v1_r2`) strictly **read-only** and does not modify `src/biocase_pipeline/` (Stages `0–13`).

- **Historical v1 owner-approved evidence-backed policies:** All 44 technical decisions and 15 formal approval fields are recorded in the five active policy files and [Owner_Decisions_Resolution_Report.md](Owner_Decisions_Resolution_Report.md) (approved by Estifanos Kebede on `2026-12-22`). `allow_kaggle_private_audio_upload: false` and `approved_pretrained_checkpoints: []` remain intentionally conservative; Phase 5 checkpoints are not required for Phase 4. Cross-target negatives, silver supervision, and human-localized window supervision remain disabled.
- **Thin Kaggle orchestration notebooks:** `notebooks/kaggle/00_release_preflight.ipynb` through `07_final_evaluation.ipynb`.
- **Read-only audit commands (executable before policy approval):**
  ```powershell
  python -m biocase_training runtime-info
  python -m biocase_training preflight --release-root ../biocase_dataset_v1_r2 [--verify-audio]
  python -m biocase_training build-manifests --release-root ../biocase_dataset_v1_r2
  python -m biocase_training audit-policies --policy-dir configs/training/v2_xc_primary --release-root ../biocase_dataset_v1_r2
  python -m biocase_training phase-1-5-audit --release-root ../biocase_dataset_v1_r2 --policy-dir configs/training/v2_xc_primary --run-shortcut-baselines
  ```
- **Gated executable commands (phase-specific fail-closed gates):** `train-mil`, `benchmark-encoders`, `select-teacher`, `generate-oof`, `train-student`, `export-student`, `eval-locked-test`.
  - **Phase-specific gate dependencies:** `train-mil` (`phase_4_task_trained`) enforces every label, CV, shortcut, provenance, cross-split overlap, cloud-upload, and Phase 1.5 safeguard **without** requiring unrelated Phase 5 pretrained checkpoint SHA-256 digests. `benchmark-encoders` (`phase_5_pretrained_benchmark`) additionally requires a verified, approved checkpoint SHA-256 in `exposure_policy.yaml` and a model-level `pretrained_exposure_policy` (not `'not_applicable_task_trained'`). Phases 6, 7, 8, and 10 enforce their corresponding verified artifacts (`teacher_freeze.json`, `nested_oof_teacher_audit.json`, `distillation.yaml`, `FinalLockedTestPermit`, and pretrained allowlist when the selected model is pretrained).
  - **Independent provenance, overlap & exposure policies:** `TrainingLabelPolicy` separates recording-source provenance (`unknown_provenance_policy`, evaluated on `source_site`, `source_dataset`, and optional `provenance_method` — **never** `label_origin`), cross-split recording/session overlap (`cross_split_overlap_policy`, evaluated on `possible_overlap_cross_split` with mandatory sensitivity reporting), and pretrained-model archive exposure (`pretrained_exposure_policy`, evaluated against the model/cohort exposure matrix keyed by `source_cohort`). Legacy conflated field `possible_overlap_exposure_policy` is rejected.
  - **Phase 1.5 gate:** `train-mil`, `benchmark-encoders`, and `train-student` require an up-to-date passing `phase_1_5_data_adequacy.json` matching the live Dataset v1 manifest SHA-256, policy hashes, policy-filtered fold support (excluding `screen_incomplete`), and approved minimum group/hour fold thresholds. Phase 1.5 tracks `phase_4_ready` and `phase_5_pretrained_ready` separately.
  - **Exact OOF timestamps, window-level logits, leakage-free checkpointing & provenance:** CRNN (`forward_windows` / `forward_window_logits`), DS-CNN, and embedding MIL heads emit genuine per-window logits with padded-window isolation in both train and eval modes (no BatchNorm/gradient pollution; no silent broadcast fallback; Phase 7 rejects models without window outputs). Outer held-out folds are **never** used for checkpoint selection or early stopping (`checkpoint_selection_mode="fixed_epoch"` default or `"inner_group_val"` drawn strictly from the training fold). Threshold-based metrics use nested out-of-fold threshold selection (`threshold_eval_mode="nested_out_of_fold"`), and multi-seed runs (`run_multi_seed_mil_cv`) execute and aggregate seeds honestly. `train-mil` and `train-student` persist `preprocessing_config.json` matching checkpoint metadata for Phase 10 verification. Phases `0`, `1`, `1.5`, `4`, `5`, `6`, `7`, `8`, `9` (`--mode host-proxy`), and `10` write checksummed `RunManifest` entries under `registry/` with strict required-artifact hashing and no placeholder dataset IDs; Phase 6 requires valid, matching Dataset v1 provenance on every candidate summary, and Phase 9 requires `--release-root` matching checkpoint provenance.
  - **Label-policy enforcement & YAML configuration honoring:** `TrainingLabelPolicy` strictly requires `allowed_formal_use_statuses == ["permitted"]`, enforces `incomplete_screen_policy`, `cross_split_overlap_policy`, `pretrained_exposure_policy`, `unknown_provenance_policy`, and fold-train-only `balancing_strategy` (`none` | `inverse_frequency`), validates all policies against the live Dataset v1 release ID and schema version, and explicitly rejects enabled `allow_silver_window_loss`, `allow_human_localized_window_loss`, or `allow_cross_target_negatives`. `train-mil`, `train-student`, and `export-student` honor YAML settings (explicit CLI flags override YAML). Training-only augmentation (`augmentation.yaml`) wires both conservative waveform transforms (gain/time-shift when raw waveforms are loaded) and SpecAugment, while keeping `synthetic_mixing_enabled=true` fail-closed.
  - **Local encoder loaders & label policy:** `benchmark-encoders` loads verified local BirdNET+ V3.0.1 (`.tflite`) and Perch v2 (TF SavedModel) backends with SHA-256, license, taxonomy, and output-shape checks, enforces `exposure_policy.approved_pretrained_checkpoints`, evaluates `pretrained_exposure_policy` against the model's `cohort_exposure` matrix, and keys feature/embedding/native caches by exact window IDs and timestamps; **not yet available/executed locally:** official pretrained checkpoints and GPU runs.
  - **Verified nested distillation inputs:** `train-student` requires a frozen Phase 6 `teacher_freeze.json` matching the active release and `selection_policy.yaml`, plus **nested** outer/inner teacher OOF predictions (`generate-oof --nested`, `nested_oof_teacher_audit.json`) so outer held-out fold data never leaks into teacher soft targets. Distillation uses Hinton-style temperature softening on both student logits and teacher probabilities (converted from `T=1` probs), applies per-target student label masks so unknown targets are never distilled, and enforces `min_coverage_fraction`. Baseline shortcut comparisons validate provenance, uniqueness, finiteness, and 100% OOF coverage (no silent inner join).
  - **Implementation status — Phase 9 export:** `export-student --release-root <dir> --mode host-proxy` (implemented) verifies checkpoint provenance against `--release-root` and runs a host-side PyTorch dynamic INT8 Linear drift check explicitly flagged `esp32_deployable: false`. **Not implemented / blocked:** `export-student --release-root <dir> --mode esp32` (default) gates real ESP32-compatible TFLite Micro INT8 export behind target board specs, calibration audio, `ai_edge_torch` (or `onnx` + `onnx2tf`), and on-board latency/arena profiling.
  - **One-shot locked test with shared persistent lock:** `eval-locked-test` enforces strict sequencing: (1) validates permit hashes, approved policies against `--release-root`, computed `--preprocessing-config` fingerprint, exact 3 target thresholds in `(0, 1)`, shared-lock configuration, and checkpoint-bound predictions *without* reading locked-test labels; (2) atomically acquires the shared persistent lock (`--shared-lock-uri` / `BIOCASE_SHARED_LOCK_URI`: `gs://` via `if_generation_match=0`, `s3://` via `IfNoneMatch="*"`, or `file://` shared mount) **before** acquiring the local release-level lock at `~/.biocase_locks/locked_test_executed_<sha>.json`; (3) only *after* lock acquisition runs direct checkpoint inference (when configured), reads locked-test labels and applies `derive_training_masks(..., allow_locked_test_eval=True)`, rejects foreign IDs, and enforces exact 1:1 coverage; (4) evaluates and persists results plus dropped/masked counts. Any failure after lock acquisition permanently leaves locks occupied (`status="failed_after_access"`). On ephemeral Kaggle runtimes, missing shared lock fails closed by default (`--allow-local-only-lock` overrides only on non-shared hosts); configured shared lock failures never silently fall back to host-local locking.
  - **Checkpoint and policy binding:** Locked-test inference requires the complete approved policy directory and validates checkpoint release ID, release-manifest SHA-256, schema version, architecture/model configuration, preprocessing fingerprint and checkpoint digest before inference. Policy models reject unknown fields and enforce the supported three-target Dataset v1 label/join contract; caller-provided hashes are not accepted as provenance without matching artifact verification.
  - **Phase 6/7 provenance:** Teacher selection binds candidate summaries, checkpoints, baseline OOF rows and policy hashes to the active Dataset v1 release. Nested OOF generation requires the frozen Phase 6 selected teacher; its audit derives exact outer/inner fit and prediction groups from Stage 6 assignments and rejects missing, extra, duplicate, group-leaking or hash-inconsistent records.
  - **Distillation configuration:** `distillation.yaml: enabled: false` blocks KD execution. Enabled runs validate alignment/coverage and OOF restrictions and record the effective configuration in their run manifest; direct-supervision student training remains separate.
- **Supported acoustic features (`src/biocase_training/audio/features.py`):** `log_mel` (natural-log Mel power), `log_mel_db` (`10*log10` Mel power), and `ei_mfe` (Edge-Impulse-style pre-emphasized magnitude Mel filterbank energy clipped & normalized in dB).
- **Model-training tests (PyTorch-optional tests skip cleanly when `torch` is absent):**
  ```powershell
  python -m pytest tests/training -v
  ```
