# BioCASE Audio System — Dataset Preparation Pipeline (Stages 0–3)

Offline AI-Based Smart Pest Detection and Deterrence System for Ethiopian Smallholder Farms.

This repository implements **Stages 0–3** of the BioCASE Dataset v1 Preparation Pipeline (`docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md`).

## Implemented Stages

| Stage | Operation | Key Outputs (`../biocase_dataset_v1_r2`) |
|---|---|---|
| **0** | Run initialization, root validation, disk check, config snapshot | `run_metadata.json`, `config_snapshot.yaml`, `registered_roots.parquet`, `stage_status.json` |
| **1** | Recursive inventory, SHA-256 `content_id`, relocation-independent `instance_id` | `facts/files.parquet`, `facts/folder_taxonomy.parquet`, `facts/file_hashes.parquet`, `reports/inventory_report.md` |
| **2** | Streaming FFmpeg full decode, per-channel signal-health, stereo diagnostics, 16 kHz `soxr` VHQ duplicate-analysis hash, `integrity_disposition` | `facts/decode_results.parquet`, `facts/audio_measurements.parquet`, `facts/signal_health.parquet`, `facts/stereo_diagnostics.parquet`, `facts/duplicate_analysis_manifest.parquet`, `reports/decode_report.md` |
| **3** | Download-site provenance, embedded ID3/RIFF INFO/sidecar extraction, individual vs compilation license & `rwtrain`/`rwtest` candidate tokens | `facts/source_metadata.parquet`, `facts/source_recordings.parquet`, `facts/license_attribution.parquet`, `facts/unresolved_provenance.parquet`, `reports/provenance_coverage_report.md` |

## Configuration

Active configuration: `configs/dataset_v1.yaml`
- **Primary input root:** `./dataset` (resolves relative to repository root; `D:/Thesis/BioCASE-Audio-System/dataset` on the active workstation; historical `report/_dataset_audit/` retains the prior `D:\Thesis\dataset` snapshot path unmodified)
- **Output root:** `../biocase_dataset_v1_r2`
- **External provenance manifest (optional):** `paths.external_provenance_manifest` (CSV/TSV/JSON/Parquet outside `./dataset`)
- **Active keys (Stages 0–3):** `schema_version`, `dataset_version`, `paths.*`, `corpus.*`, `formal_use.*`, `identity.*`, `processing.decoder.*`, `processing.resampler.engine/quality`, `processing.channels.*`, `processing.signal_health.*`, `processing.duplicate_analysis.*`
- **Reserved keys (Stages 4–13):** `processing.resampler.target_rates_hz/passband_fraction_of_nyquist`, `processing.channels.canonical/pcm_format`, `processing.activity.*`, `birdnet.*`, `session_grouping.*`, `splits.*`, `labels.*`, `evaluation.*`, `augmentation.*`, `release.*`

## Prerequisites (Windows)

- Python 3.11+
- FFmpeg & FFprobe on `PATH` (used for decoding and stream probing; resampling uses the Python `soxr` package installed from `pyproject.toml`)

## Installation (PowerShell)

```powershell
python -m pip install -e ".[dev]"
```

## Running Tests

```powershell
python -m pytest
```

## Execution Commands (PowerShell)

Dry-run validation:
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --dry-run
```

Run Stages 0–3 sequentially:
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --stage 0
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --stage 1
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --stage 2 --batch-size 250 --workers 4
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --stage 3
```

Resume an interrupted run or verify outputs:
```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --resume
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml --verify-only
```

Notes on integrity and fingerprinting:
- **Code compatibility fingerprint:** `code_fingerprint` hashes processing Python sources under `src/biocase_pipeline/` and excludes the Git commit SHA (recorded separately as informational `git_commit` metadata), so documentation-only commits do not invalidate completed stages.
- **Stage 0 config snapshots:** Changing `configs/dataset_v1.yaml` never silently overwrites `config_snapshot.yaml`; prior snapshots are archived under `config_history/` and linked in `run_metadata.json`.
- **Stage 2 stereo & fingerprints:** Stage 2 diagnoses stereo channels independently (`dead_channel_side`, `channel_imbalance_db`, `antiphase_risk_flag`), selects a safe channel when unambiguous, and marks symmetric anti-phase or silent/unusable recordings unavailable for duplicate hashing instead of averaging to silence. Completion fingerprints pin `config_hash`, `files_signature`, `code_fingerprint`, FFmpeg `decoder_version`, duplicate parameters, `downmix_policy`, and installed `soxr` `resampler_version`; `--resume` verifies source audio SHA-256 hashes against Stage 1 before skipping or reusing batch checkpoints.
- **Stage 3 provenance & integrity:** Stage 3 verifies current source audio files, `.json`/`.csv`/`.tsv` sidecars, and any configured `paths.external_provenance_manifest` against Stage 1/manifest SHA-256 hashes before provenance extraction, `--resume`, or `--verify-only`; ignores encoder-only tags (`ISFT`, `TSSE`, `TENC`, `TXXX:Software`); validates `formal_use_status` against `formal_use.status_enum`; distinguishes `filename_derived_only` IDs from `independently_verified` records; and separates weak RW date-only overlaps from stronger session/timestamp/selection/ID candidates.
