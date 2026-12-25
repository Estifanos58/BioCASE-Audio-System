# Kaggle execution and Phase 4 readiness

## Current v2.1.0 Phase 4 Kaggle route

The updated owner authorization (2026-12-25) covers `phase_4_task_trained` on **Kaggle Notebooks** using an **owner-controlled, private Kaggle Dataset** only. The approved folds (`releases/grouping_overlay_v2_1_0/`), label policy, CV policy, selection policy, shortcut policy, and model architecture remain unchanged. Phase 5 and later phases remain blocked. Public redistribution of source audio and Google Colab execution remain prohibited.

Use the canonical Kaggle notebook [`notebooks/biocase_phase4_kaggle.ipynb`](../notebooks/biocase_phase4_kaggle.ipynb) or its backing CLI runner [`scripts/run_v210_phase4_kaggle.py`](../scripts/run_v210_phase4_kaggle.py). Training is disabled by default (`RUN_TRAINING = False`).

### Prerequisites

1. Upload the approved BioCASE Dataset v1 release (`run_20261220T071549Z`, manifest SHA-256 `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`) as a **private** Kaggle Dataset.
2. Attach it read-only under `/kaggle/input/`. Do **not** download source audio from external websites.
3. Select a Kaggle runtime with at least **10 GiB physical RAM** (GPU accelerator recommended; CUDA is used automatically when available).
4. Pin `SOURCE_COMMIT` to the exact 40-character merged commit SHA on `main`.

### Non-training preflight validation

```bash
python scripts/run_v210_phase4_kaggle.py \
  --input-root /kaggle/input \
  --output-dir /kaggle/working/biocase_v210_phase4 \
  --source-commit <MERGED_MAIN_SHA> \
  --preflight-only
```

Preflight verifies runtime authorization, clean commit SHA, dependency compatibility (`pip check`), dataset discovery, non-audio release checksums, label eligibility, development audio plan and SHA-256 digests, resource budget (10 GiB RAM floor, peak estimate + 25% reserve, disk space, CUDA VRAM when available), and optional resume checkpoint provenance. It **never** fits shortcut baselines or starts model training.

### Authorized execution (after preflight passes)

```bash
python scripts/run_v210_phase4_kaggle.py \
  --input-root /kaggle/input \
  --output-dir /kaggle/working/biocase_v210_phase4 \
  --source-commit <MERGED_MAIN_SHA> \
  --execute \
  --export-archive /kaggle/working/biocase_v210_phase4_checkpoints.tar.gz
```

The runner regenerates fresh Phase 1.5 and all ten shortcut baselines against the active policies, verifies the resulting gate and suite, rehashes the complete planned development audio immediately before training, explicitly binds `configs/training/augmentation.yaml`, and executes the approved `configs/training/baseline_mil.yaml` (5 folds × 3 seeds × 30 epochs, mean MIL pooling).

### Safe checkpoint export & cross-session resume

Because `/kaggle/working/` is ephemeral:

1. Save the Kaggle Notebook version so `biocase_v210_phase4/` and `biocase_v210_phase4_checkpoints.tar.gz` persist as **private** Kaggle Output artifacts.
2. To resume in a new session, attach the private checkpoint Dataset containing `execution_provenance.json`, `phase_1_5/`, and `phase_4/` under `/kaggle/input/`.
3. Run with `--resume` (or `--resume-from <path>`). The runner validates the exact source commit, code fingerprint, dataset manifest SHA-256, overlay SHA-256, active policy hashes, config hashes, Phase 1.5 report, shortcut suite, and checkpoint SHA-256 digests before re-entering the guarded `train-mil` audio-plan loader.

### Local read-only audit

On the local machine (where training remains blocked if physical RAM < 10 GiB):

```powershell
python scripts/run_v210_phase4.py `
  --release-root D:\Thesis\biocase_dataset_v1_r2 `
  --output-dir D:\Thesis\BioCASE-runs\v210-preflight `
  --preflight-only
```

## Historical v2.0.0 Kaggle workflow

The legacy notebooks `notebooks/kaggle/00_release_preflight.ipynb` through `07_final_evaluation.ipynb` belong to the historical v2.0.0 protocol and must not be used for the v2.1.0 Phase 4 run.
