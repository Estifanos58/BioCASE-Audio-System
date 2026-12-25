# BioCASE Audio System

Offline acoustic AI research for detecting crop-raiding birds in Ethiopian smallholder farms.

> **Current Phase 4 Status:** **Kaggle execution implementation completed; real Kaggle preflight validation pending.**  
> Training has **not** started. No Phase 4 model weights, validation metrics, or locked-test results exist yet. The Phase 4 CRNN+MIL model is a **research model** and is **not** an ESP32-ready deployment model. Student-model training, distillation, quantization, and on-device deployment remain separate future work.

---

## 1. Project Overview & Research Objective

BioCASE investigates offline, passive acoustic monitoring to detect crop-raiding bird species relevant to Ethiopian smallholder agriculture. The repository separates **dataset preparation** (`src/biocase_pipeline/`, Stages 0–13) from **downstream model training and evaluation** (`src/biocase_training/`), treating the frozen Dataset v1 release (`run_20261220T071549Z`, schema `1.4`) strictly read-only.

## 2. Target Bird Species

The approved v2.1.0 Phase 4 experiment targets three species with multi-label outputs:

| Target ID | Common Name |
|---|---|
| `red_billed_quelea` | Red-billed Quelea (*Quelea quelea*) |
| `village_weaver` | Village Weaver (*Ploceus cucullatus*) |
| `common_bulbul` | Common Bulbul (*Pycnonotus barbatus*) |

## 3. Current System Architecture

```mermaid
flowchart LR
    A["Raw Audio Sources\n(private, read-only)"] --> B["Dataset Pipeline\nStages 0-13\n(biocase_pipeline)"]
    B --> C["Frozen Dataset v1\nrun_20261220T071549Z\n(32 kHz mono WAV + Parquet)"]
    C --> D["Grouping Overlay v2.1.0\n5-fold group-stratified"]
    D --> E["Phase 4 Kaggle Runner\nPreflight + Audio Plan Verify"]
    E --> F["Fresh Phase 1.5 &\n10 Shortcut Baselines"]
    F --> G["CRNN + Mean MIL\n3 targets, 5 folds x 3 seeds"]
    G --> H["Private Kaggle Outputs\nOOF, Checkpoints, Shortcut Gate"]
```

- **`src/biocase_pipeline/`**: Deterministic Stages 0–13 dataset preparation pipeline (inventory, decoding, provenance, duplicate/session clustering, three-state labeling, split freeze, canonical 32 kHz/16 kHz audio generation, model-evidence screening, activity/noise coverage, negative stratification, window indexing, shortcut diagnostics, augmentation manifest, and release validation).
- **`src/biocase_training/`**: Modular training, evaluation, policy-gating, run-registry, and shortcut-baseline package.
- **`configs/training/v2_1_0_xc_primary/`**: Active owner-approved v2.1.0 policies and Phase 4 Kaggle authorization.
- **`releases/grouping_overlay_v2_1_0/`**: Immutable owner-approved 5-fold group-stratified overlay (`overlay_manifest.json` SHA-256 `add8588d...`).
- **`scripts/run_v210_phase4_kaggle.py`** & **`notebooks/biocase_phase4_kaggle.ipynb`**: Canonical guarded Kaggle entry point for preflight validation, training execution, checkpoint export, and safe cross-session resume.

## 4. Dataset Organization & Provenance

The frozen Dataset v1 release (`run_20261220T071549Z`, manifest SHA-256 `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`) contains:

- `canonical_audio/32k/` and `canonical_audio/16k/`: Canonical mono PCM WAV recordings.
- `facts/`: File hashes, decode diagnostics, signal health, source metadata, duplicate/session groups, and model screening evidence.
- `policy/`: Three-state target labels (`target_labels.parquet`), negative strata (`negative_strata.parquet`), split assignments (`split_assignments.parquet`), window eligibility, and `evaluation_window_index.parquet`.
- `release/`: Checksummed `release_manifest.json`, validation report, dataset card, and schema documentation.

Cohorts tracked by exposure policy: `xeno-canto` (primary within-cohort benchmark and sole authorized Phase 4 training supervision source), `rwtrain`/`rwtest` (Rwandan FarmMonitoring cross-source diagnostics), `esc50` (cross-source false-positive diagnostics), and `other_untagged`.

**No source audio is committed to this repository.** Phase 4 reads only an owner-controlled, private, read-only Kaggle Dataset mount and never opens or evaluates locked-test audio.

## 5. Labeling & Label Eligibility Rules

Under `configs/training/v2_1_0_xc_primary/training_label_policy.yaml`:

- **Three-state contract (`{1, 0, unknown}`)**: Unknown labels remain masked (`training_loss_mask = 0`) and are **never** converted into negatives.
- **Positives**: Recording-level positives (`target_state == "1"`, `release_loss_mask == 1`) from approved origins (`folder_and_source_corroborated`, `folder_category`, `source_metadata`) without label conflicts.
- **Negatives**: Must have `bag_state == "0"`, `clean_negative_eligible == true`, `contamination_screen_complete == true`, and belong to `environment_clean` or `other_bird_clean`.
- **Cohort & role scope**: Only `xeno-canto` rows with `formal_use_status == "permitted"` in development roles (`train`, `validation`) supply Phase 4 training supervision. `locked_test` and `excluded` are forbidden.
- **Disabled supervision**: Cross-target negatives, silver window labels, and human-localized window labels are all **disabled** (`false`).

## 6. Audio Preprocessing

- Canonical **32 kHz mono** PCM WAV audio (decoded from original sources in Stage 7).
- **1.5-second** candidate windows indexed from `policy/evaluation_window_index.parquet` with **no padding**.
- Minimum **2 eligible windows** (`fixed_window_count: 2`) required for bag inclusion.
- Temporally stratified window sampling during training (recording- and epoch-specific seed); all eligible unpadded windows used during evaluation.
- Training-only conservative augmentation (`configs/training/augmentation.yaml`): gain jitter (`[-6.0, +6.0]` dB), time shift (`±250 ms`), and SpecAugment (1 frequency mask ≤ 8 bins, 1 time mask ≤ 16 frames). Synthetic mixing is disabled.

## 7. Feature Extraction

Configured in `configs/training/baseline_mil.yaml`:

- **Feature type**: `log_mel` (natural-log Mel power spectrogram)
- **Sample rate**: 32,000 Hz
- **FFT / window length**: 1024 samples
- **Hop length**: 320 samples (10 ms)
- **Mel bins**: 64 (`100 Hz` – `14,000 Hz`)

## 8. CRNN / MIL Model Architecture

- **Input**: Bags of 64-bin log-mel windows per recording.
- **Backbone**: CRNN (`src/biocase_training/models/task_trained/models.py`) with three convolutional blocks (`base_channels: 32`) followed by a bidirectional GRU (`rnn_hidden: 128`) and dropout (`0.25`).
- **Pooling**: **Mean MIL pooling** (`pooling_mode: "mean"`) with padded-window isolation in both train and eval modes. Alternative pooling modes are separate unexecuted future work.
- **Output**: 3-target multi-label logits.
- **Loss**: Masked multi-label binary cross-entropy (`masked_bce_with_logits_torch`), ignoring unknown/masked labels.

## 9. Training & Evaluation Methodology

- **Cross-validation**: Fixed 5-fold group-stratified overlay (`overlay_group_id`, `overlay_development_fold`, `releases/grouping_overlay_v2_1_0/`). Recording/recordist/session groups never cross fold boundaries.
- **Seeds & schedule**: 3 fixed random seeds (`202604`, `202605`, `202606`), 30 epochs per fit (15 fold/seed fits total), `batch_size_bags: 16`, AdamW (`lr: 1e-3`, `weight_decay: 1e-4`), CosineAnnealingLR, fixed-epoch checkpoint selection (`outer_val_used_for_selection: false`).
- **Primary metric**: Within-Xeno-canto macro Average Precision (`within_xc_macro_average_precision`) with **XC-only nested OOF thresholds** (`max_f1`). Pooled metrics are secondary diagnostics only.
- **Shortcut gate**: Must beat the `within_xc_all_non_species_shortcuts` baseline suite by a paired cluster-bootstrap (`overlay_group_id`, 1000 replicates, 95% CI) lower bound above `0.02` macro-AP.
- **Cross-source diagnostics**: Rwandan recall and ESC-50 false positives are reported separately at XC-only thresholds.

## 10. Kaggle Execution Workflow

The canonical entry point is [`notebooks/biocase_phase4_kaggle.ipynb`](notebooks/biocase_phase4_kaggle.ipynb), backed by [`scripts/run_v210_phase4_kaggle.py`](scripts/run_v210_phase4_kaggle.py) and [`scripts/run_v210_phase4.py`](scripts/run_v210_phase4.py).

Phase 4 execution is strictly authorized for **Kaggle Notebooks only**. Local and Google Colab execution are rejected before dataset audio access across the runners and lower-level `train-mil` CLI.

**Separate output directories prevent preflight/training collisions:**
- Preflight output: `/kaggle/working/biocase_v210_phase4_preflight` (`PREFLIGHT_DIR`)
- Training output: `/kaggle/working/biocase_v210_phase4_run` (`OUTPUT_DIR`)

Notebook execution sequence:
1. Basic runtime and hardware inspection (stdlib + optional preinstalled package checks)
2. Repository checkout at the exact merged `main` commit (`HEAD == origin/main == SOURCE_COMMIT`)
3. Dependency installation and version-constraint validation (preserving Kaggle's preinstalled CUDA/PyTorch stack) + `pip check`
4. Project module imports
5. Read-only dataset discovery under `/kaggle/input/` and manifest SHA-256 verification
6. Strict Kaggle-only authorization and configuration validation
7. Full resource validation (**10 GiB physical RAM minimum**, peak estimate + 25% reserve, disk space, CUDA VRAM)
8. Non-training preflight validation writing only to `biocase_v210_phase4_preflight`
9. Separate, disabled training execution cell (`RUN_TRAINING = False`) writing only to `biocase_v210_phase4_run`
10. Private output and checkpoint preservation instructions

## 11. Dataset Attachment & Setup Instructions

1. Prepare and upload the approved BioCASE Dataset v1 release (`run_20261220T071549Z`) as a **private, owner-controlled Kaggle Dataset** (never public).
2. Attach the private dataset to a new Kaggle Notebook (mounted read-only under `/kaggle/input/`).
3. Select a Kaggle runtime meeting the **10 GiB physical RAM** minimum (GPU accelerator recommended).
4. Open [`notebooks/biocase_phase4_kaggle.ipynb`](notebooks/biocase_phase4_kaggle.ipynb).
5. Set `SOURCE_COMMIT` to the exact 40-character merged `main` commit SHA.
6. Run Sections 1–4 to verify the runtime, check out the exact commit, install/validate dependencies, and import project modules.
7. Run Sections 5–8 to discover the dataset, validate authorization/resources, and complete the non-training preflight into `biocase_v210_phase4_preflight`.
8. Confirm the preflight report passes and `biocase_v210_phase4_run` remains absent.
9. Only afterward, set `RUN_TRAINING = True` and run Section 9 to start the authorized Phase 4 training run into `biocase_v210_phase4_run`.

For local **read-only** dataset inspection (which cannot fit or train models), use `scripts/audit_v210_phase4_readiness.py` rather than the Kaggle-only Phase 4 execution runner.

## 12. Configuration & Reproducibility

Every run binds and verifies:
- Exact 40-character Git commit SHA (`HEAD` == `origin/main` for `--execute`) and training code fingerprint
- Dataset release ID (`run_20261220T071549Z`) and `release_manifest.json` SHA-256
- All five active policy hashes (`training_label_policy`, `development_cv_policy`, `selection_policy`, `shortcut_policy`, `exposure_policy`) and `training_authorization.yaml`
- Grouping overlay v2.1.0 manifest SHA-256
- LF-normalized SHA-256 of `configs/training/baseline_mil.yaml` and `configs/training/augmentation.yaml`
- Fixed seeds, fold assignments, verified development audio plan, and pre-training audio recheck hashes

See [docs/biocase_v210_phase4_authorization.md](docs/biocase_v210_phase4_authorization.md) and [docs/kaggle_execution.md](docs/kaggle_execution.md) for full governance and execution details.

## 13. Output Artifacts & Checkpoint Handling

Preflight and training use separate directories under `/kaggle/working/`:
- `biocase_v210_phase4_preflight/`: Non-training `readiness/` audit and `preflight_summary.json` (leaves the training directory untouched and absent).
- `biocase_v210_phase4_run/`:
  - `readiness/`: Run-time label-eligibility counts, development audio plan, audio SHA-256 evidence, resource estimate, and `readiness_audit.json`.
  - `execution_provenance.json`: Exact commit, code fingerprint, policy/overlay/config hashes, and runtime attestation.
  - `phase_1_5/`: Fresh Phase 1.5 report and 10-baseline `within_xc_shortcut_suite.json`.
  - `phase_4/crnn_mil/`: Fold/seed checkpoints (`latest.json`, `best_model.pt`, SHA-256 sidecars), OOF predictions, evaluation metrics, shortcut comparison, and run manifests.
- `biocase_v210_phase4_checkpoints.tar.gz`: Optional resumable private checkpoint archive for cross-session Kaggle resume.

Safe resume (`--resume` / `--resume-from`) validates exact source commit, code fingerprint, dataset manifest, policy/overlay/config hashes, Phase 1.5 report, shortcut suite, and checkpoint SHA-256 digests before re-entering the guarded `train-mil` audio-plan loader.

## 14. Current Limitations

- Available Xeno-canto recordings are heterogeneous and weak-labeled at the recording level; exact window-level ground truth is unavailable for unlocalized recordings.
- Pooled metrics can suffer from source confounding; within-Xeno-canto evaluation is primary, while external field generalization to Ethiopian smallholder farms is **not yet established**.
- Locked-test audio remains strictly sealed and unevaluated.
- Current host hardware (8.46 GiB RAM locally) is below the 10 GiB operational minimum, which motivates authorized Kaggle execution.

## 15. Current Training Status

| Phase | Status |
|---|---|
| Dataset v1 pipeline (Stages 0–13) | Complete (`run_20261220T071549Z`) |
| Grouping overlay v2.1.0 & owner approval | Complete (`releases/grouping_overlay_v2_1_0/`) |
| Phase 4 Kaggle authorization & preflight tooling | **Kaggle execution implementation completed; real Kaggle preflight validation pending.** |
| Fresh Phase 1.5 & 10 shortcut baselines (under active v2.1.0 Kaggle policy) | Pending authorized execution in Kaggle |
| Phase 4 CRNN+MIL training (5 folds × 3 seeds × 30 epochs) | **Not started** |
| Pretrained encoders / teacher selection / distillation / locked test | **Unauthorized / blocked** |

## 16. Future Work

Separate owner authorization is required before any of the following:
- Cross-target negative experiments and pooling-mode ablations (`attention`, `max`, `top_k_mean`, `log_sum_exp`)
- Silver-label or human-localized window supervision
- Pretrained teacher benchmarking and selection (e.g., BirdNET+, Perch v2)
- Teacher-student knowledge distillation and compact student architectures
- Quantization / TFLite Micro export and ESP32 on-device latency/memory benchmarking
- One-shot locked-test evaluation with shared persistent locking
- Field validation on Ethiopian smallholder farm recordings

## Local Development & Tests

```bash
python -m pip install -e ".[dev,ml]"
python -m pytest -v
```
