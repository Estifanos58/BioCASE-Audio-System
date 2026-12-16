# BioCASE Audio System — Dataset Preparation Pipeline (Stages 0–3)

Offline AI-Based Smart Pest Detection and Deterrence System for Ethiopian Smallholder Farms.

This repository implements **Stages 0–3** of the BioCASE Dataset v1 Preparation Pipeline (`docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md`).

## Implemented Stages

| Stage | Operation | Key Outputs (`D:\Thesis\biocase_dataset_v1`) |
|---|---|---|
| **0** | Run initialization, root validation, disk check, config snapshot | `run_metadata.json`, `config_snapshot.yaml`, `registered_roots.parquet`, `stage_status.json` |
| **1** | Recursive inventory, SHA-256 `content_id`, deterministic `instance_id` | `facts/files.parquet`, `facts/folder_taxonomy.parquet`, `facts/file_hashes.parquet`, `reports/inventory_report.md` |
| **2** | Streaming FFmpeg full decode, signal-health, stereo diagnostics, 16 kHz `soxr` VHQ duplicate-analysis hash | `facts/decode_results.parquet`, `facts/audio_measurements.parquet`, `facts/signal_health.parquet`, `facts/stereo_diagnostics.parquet`, `facts/duplicate_analysis_manifest.parquet`, `reports/decode_report.md` |
| **3** | Download-site provenance, embedded ID3/tag extraction, license & formal-use evidence | `facts/source_metadata.parquet`, `facts/source_recordings.parquet`, `facts/license_attribution.parquet`, `facts/unresolved_provenance.parquet`, `reports/provenance_coverage_report.md` |

## Configuration

Active configuration: `configs/dataset_v1.yaml`
- **Primary input root:** `D:/Thesis/BioCASE-Audio-System/dataset`
- **Output root:** `D:/Thesis/biocase_dataset_v1`

## Prerequisites (Windows)

- Python 3.11+
- FFmpeg & FFprobe (with `libsoxr`) on `PATH`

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
