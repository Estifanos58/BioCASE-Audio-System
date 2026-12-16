# BioCASE Audio System — Dataset Preparation Pipeline (Stages 0–10)

Offline AI-Based Smart Pest Detection and Deterrence System for Ethiopian Smallholder Farms.

This repository implements **Stages 0–10** (Pass A1 and Pass A2 core dataset-preparation, labelling, split-freeze, canonical audio, multi-model evidence, negative stratification, and window-indexing stages) of the BioCASE Dataset v1 Preparation Pipeline ([docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md](file:///d:/Thesis/BioCASE-Audio-System/docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md) and [docs/MASTER_PLAN_v1.4.md](file:///d:/Thesis/BioCASE-Audio-System/docs/MASTER_PLAN_v1.4.md)).

> **Remaining Pass A2 stages not yet implemented:** Stages 11–13 (source/acoustic shortcut diagnostics, release bundle packaging & external license sign-off, and final release validation report). Model training and ESP32 deployment belong strictly downstream after Dataset v1 release sign-off.

## Implemented Stages

| Stage | Pass | Operation | Key Outputs (`../biocase_dataset_v1_r2`) |
|---|---|---|---|
| **0** | A1 | Run initialization, root validation, disk check, versioned config snapshot | `run_metadata.json`, `config_snapshot.yaml`, `config_history/`, `registered_roots.parquet`, `stage_status.json` |
| **1** | A1 | Recursive inventory, SHA-256 `content_id`, relocation-independent `instance_id` | `facts/files.parquet`, `facts/folder_taxonomy.parquet`, `facts/file_hashes.parquet`, `reports/inventory_report.md` |
| **2** | A1 | Streaming FFmpeg decode, per-channel signal health, stereo diagnostics, 16 kHz `soxr` VHQ dup hash | `facts/decode_results.parquet`, `facts/audio_measurements.parquet`, `facts/signal_health.parquet`, `facts/stereo_diagnostics.parquet`, `facts/duplicate_analysis_manifest.parquet`, `reports/decode_report.md` |
| **3** | A1 | Provenance resolution, embedded tags, sidecars, external manifest, license & `rwtrain`/`rwtest` candidate tokens | `facts/source_metadata.parquet`, `facts/source_recordings.parquet`, `facts/license_attribution.parquet`, `facts/unresolved_provenance.parquet`, `reports/provenance_coverage_report.md` |
| **4** | A1 | Staged duplicate detection (exact byte/PCM, verified ID, spectral-peak constellation + aligned correlation), session clustering | `facts/group_links.parquet`, `facts/hard_groups.parquet`, `facts/near_duplicate_candidates.parquet`, `facts/session_clusters.parquet`, `facts/soft_group_attributes.parquet`, `reports/dedup_session_summary.md` |
| **5a** | A1 | Deterministic pre-model labels (`{1, 0, unknown}` contract, co-occurrence `also_species`, folder/source conflicts, ESC-50 avian vs env) | `facts/label_evidence.parquet`, `facts/canonical_label_map.parquet`, `policy/target_labels.parquet`, `policy/review_items.parquet`, `reports/label_conflict_report.md` |
| **6** | A1 | Indivisible `split_group_id` union over hard/session groups, component guard, strict owner-approval freeze gate & stratified split assignment | `policy/split_groups.parquet`, `policy/split_assignments.parquet`, `facts/cross_split_candidates.parquet`, `reports/pre_freeze_exclusion_impact.md`, `reports/split_freeze_decision.md`, `reports/grouping_feasibility_report.md` |
| **7** | A2 | Direct original-decode 32 kHz & 16 kHz mono signed int16 WAV generation with consistent ~0.91 Nyquist passband filter & synthetic resampler check | `canonical_audio/32k/*.wav`, `canonical_audio/16k/*.wav`, `facts/canonical_audio_manifest.parquet`, `reports/resampler_validation.md` |
| **5b** | A2 | Post-freeze learned-model evidence: BirdNET v2.4.0 (`48 kHz`, `3.0s`) + optional Rwandan FarmMonitoring v9 (`32 kHz`, `1.5s`) cross-model concordance | `facts/model_evidence.parquet`, `facts/model_screen_summary.parquet`, `facts/model_concordance.parquet`, `facts/target_contamination_candidates.parquet`, `reports/post_evidence_exclusion_impact.md` |
| **8** | A2 | Non-learned bandpass (1–8 kHz, 25 ms / 10 ms) activity & 20th-percentile noise-floor coverage strata (`secondary_reporting_strata_only`) | `facts/activity_intervals.parquet`, `facts/activity_summary.parquet`, `reports/coverage_report.md` |
| **9** | A2 | Clean negative stratification (`environment_clean`, `other_bird_clean`, `cross_target_weak_negative_clean`, `quarantined_contaminated`), hard-group deduplicated hours | `policy/negative_strata.parquet`, `reports/negative_duration_budget.md`, `reports/negative_eligibility_report.md` |
| **10** | A2 | No-padding window eligibility (`1.0, 1.5, 2.0, 3.0 s` student + `5.0 s` teacher view), fixed-hop index, multi-layer non-propagating window labels | `policy/window_eligibility.parquet`, `policy/evaluation_window_index.parquet`, `policy/window_target_labels.parquet`, `reports/window_coverage_report.md` |

## Configuration & Methodological Guarantees

Active configuration: `configs/dataset_v1.yaml`
- **Primary input root:** `./dataset` (never modified; historical `report/_dataset_audit/` retains prior snapshot path unmodified)
- **Output root:** `../biocase_dataset_v1_r2`
- **External manifests (optional):** `paths.external_provenance_manifest` (Stage 3 source metadata), `paths.localized_annotations_manifest` (Stage 10 independent human interval annotations)
- **Three-state label contract (`{1, 0, unknown}`):**
  - Unknown is never converted into `0`.
  - Recording-level positives (`bag_state == "1"`) NEVER automatically propagate to `window_state == "1"` (`window_state` stays `"unknown"` unless `paths.localized_annotations_manifest` independently localizes that interval).
  - Weak negatives default to `loss_mask = 0`, `label_weight = null`, `weight_policy = "unset_downstream"`.
- **Stage 6 Freeze Gate:** Blocks unless `config_status == "owner_approved"`, `splits` fractions sum to `1.0` with non-null `random_seed`, no `grouping_infeasible` component violations occur, and `formal_use_status == "permitted"` entries exist.
- **BirdNET + Rwandan Dual-Evidence Extension (Stage 5b):** See [docs/dataset_v1_schema.md](file:///d:/Thesis/BioCASE-Audio-System/docs/dataset_v1_schema.md#rwandan-model-methodological-extension). Rwandan FarmMonitoring predictions (`FarmMonitoring_2024_Cloned` v9) are disabled by default (`rwandan_model.enabled: false`), explicitly tag training/project exposure (`in_training_source_rwtrain`, `same_project_source_rwtest`), never act as ground truth, and never unilaterally quarantine clean negatives unless `rwandan_model.allow_contamination_exclusion: true`.

## Prerequisites (Windows)

- Python 3.11+ (tested on Python 3.14.7)
- FFmpeg & FFprobe on `PATH` (decoding & probing; resampling uses Python `soxr`)
- `birdnet_analyzer` (v2.4.0) + TensorFlow Lite runtime (`tensorflow` / `tflite-runtime`) for Stage 5b

## Installation (PowerShell)

```powershell
python -m pip install -e ".[dev]"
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

Run full Pass A1 + Pass A2 (Stages 0–10, requires `config_status: "owner_approved"`):
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --pass all --workers 4
```

Run a single stage (e.g. `4`, `5a`, `6`, `7`, `5b`, `8`, `9`, `10`), resume, or verify checksums/schemas:
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --stage 4
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --resume
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --verify-only
```
