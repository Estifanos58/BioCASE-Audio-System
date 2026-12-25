# Kaggle execution and Phase 4 readiness

> **Status:** **Kaggle execution implementation completed; real Kaggle preflight validation pending.**

## Current v2.1.0 Phase 4 Kaggle route

The updated owner authorization (2026-12-25) covers `phase_4_task_trained` on **Kaggle Notebooks only** using an **owner-controlled, private Kaggle Dataset**. Local and Google Colab Phase 4 execution are rejected across `scripts/run_v210_phase4.py`, `scripts/run_v210_phase4_kaggle.py`, and the lower-level `train-mil` CLI before any dataset audio is accessed.

The approved folds (`releases/grouping_overlay_v2_1_0/`), label policy, CV policy, selection policy, shortcut policy, and model architecture remain unchanged. Phase 5 and later phases remain blocked. Public redistribution of source audio remains prohibited.

Use the canonical Kaggle notebook [`notebooks/biocase_phase4_kaggle.ipynb`](../notebooks/biocase_phase4_kaggle.ipynb) or its backing CLI runner [`scripts/run_v210_phase4_kaggle.py`](../scripts/run_v210_phase4_kaggle.py). Training is disabled by default (`RUN_TRAINING = False`).

### Separate output directories

Preflight and training strictly use distinct directories outside `/kaggle/input/` and outside the mounted release:

- **Preflight output (`PREFLIGHT_DIR`):** `/kaggle/working/biocase_v210_phase4_preflight`
- **Training output (`OUTPUT_DIR`):** `/kaggle/working/biocase_v210_phase4_run`

A passing preflight leaves `/kaggle/working/biocase_v210_phase4_run` untouched and absent for a fresh training run.

### Step-by-step Kaggle sequence

1. Prepare and upload the approved BioCASE Dataset v1 release (`run_20261220T071549Z`, manifest SHA-256 `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`) as a **private** Kaggle Dataset.
2. Attach the dataset read-only under `/kaggle/input/`. Do **not** download source audio from external websites.
3. Select a Kaggle runtime meeting the **10 GiB physical RAM** minimum (GPU accelerator recommended; CUDA is used automatically when available).
4. Open [`notebooks/biocase_phase4_kaggle.ipynb`](../notebooks/biocase_phase4_kaggle.ipynb).
5. Set `SOURCE_COMMIT` to the exact 40-character merged commit SHA on `main` (`HEAD == origin/main`).
6. Install and validate compatible dependencies (preserving Kaggle's preinstalled CUDA/PyTorch stack) and run `pip check`.
7. Run the non-training preflight validation:

   ```bash
   python scripts/run_v210_phase4_kaggle.py \
     --input-root /kaggle/input \
     --preflight-dir /kaggle/working/biocase_v210_phase4_preflight \
     --output-dir /kaggle/working/biocase_v210_phase4_run \
     --source-commit <MERGED_MAIN_SHA> \
     --preflight-only
   ```

   Preflight verifies strict Kaggle-only authorization, exact clean commit SHA, `pip check`, dataset discovery, non-audio release checksums, label eligibility, development audio plan and SHA-256 digests, resource budget (10 GiB RAM floor, peak estimate + 25% reserve, disk space, CUDA VRAM when available), and optional resume checkpoint provenance. It **never** fits shortcut baselines, starts model training, or creates `biocase_v210_phase4_run`.

8. Confirm the preflight report passes and `/kaggle/working/biocase_v210_phase4_run` remains absent.
9. Only afterward, set `RUN_TRAINING = True` (or run `--execute`) to start the authorized Phase 4 experiment:

   ```bash
   python scripts/run_v210_phase4_kaggle.py \
     --input-root /kaggle/input \
     --preflight-dir /kaggle/working/biocase_v210_phase4_preflight \
     --output-dir /kaggle/working/biocase_v210_phase4_run \
     --source-commit <MERGED_MAIN_SHA> \
     --execute \
     --export-archive /kaggle/working/biocase_v210_phase4_checkpoints.tar.gz
   ```

The runner regenerates fresh Phase 1.5 and all ten shortcut baselines against the active policies, verifies the resulting gate and suite, rehashes the complete planned development audio immediately before training, explicitly binds `configs/training/augmentation.yaml`, and executes the approved `configs/training/baseline_mil.yaml` (5 folds × 3 seeds × 30 epochs, mean MIL pooling).

### Safe checkpoint export & cross-session resume

Because `/kaggle/working/` is ephemeral:

1. Save the Kaggle Notebook version so `biocase_v210_phase4_preflight/`, `biocase_v210_phase4_run/`, and `biocase_v210_phase4_checkpoints.tar.gz` persist as **private** Kaggle Output artifacts.
2. To resume in a new session, attach the private checkpoint Dataset containing `execution_provenance.json`, `phase_1_5/`, and `phase_4/` under `/kaggle/input/`.
3. Run with `--resume` (or `--resume-from <path>`). The runner validates the exact source commit, code fingerprint, dataset manifest SHA-256, overlay SHA-256, active policy hashes, config hashes, Phase 1.5 report, shortcut suite, and checkpoint SHA-256 digests before re-entering the guarded `train-mil` audio-plan loader.

### Local read-only dataset inspection

Local Phase 4 preflight and execution are **not** authorized. For read-only local dataset integrity inspection only (cannot fit or train models):

```powershell
python scripts/audit_v210_phase4_readiness.py `
  --release-root D:\Thesis\biocase_dataset_v1_r2 `
  --output-dir D:\Thesis\BioCASE-runs\v210-readiness-audit `
  --verify-development-audio
```

## Historical v2.0.0 Kaggle workflow

The legacy notebooks `notebooks/kaggle/00_release_preflight.ipynb` through `07_final_evaluation.ipynb` belong to the historical v2.0.0 protocol and must not be used for the v2.1.0 Phase 4 run.
