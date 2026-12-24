# Kaggle execution and Phase 4 readiness

## Current v2.1.0 Phase 4 route

The separate authorization covers `phase_4_task_trained` only. The approved policies and
`releases/grouping_overlay_v2_1_0/` remain unchanged. Phase 5 and later phases remain blocked.
The legacy Kaggle notebooks below are historical v2.0.0 workflows and must not be used for this run.
Private audio upload remains prohibited. Use the local-only [Phase 4 wrapper](../notebooks/kaggle/08_v2_1_0_phase4_execution.ipynb)
or `scripts/run_v210_phase4.py` in an authorized local environment. The wrapper is disabled by default
and refuses cloud runtimes through the runner.

After the authorization PR merges, fetch `main`, check out its exact commit and confirm a clean tree.
The runner requires that `HEAD` equals the supplied 40-character SHA and `origin/main`. Keep all output
outside the release. The runner verifies every listed non-audio artifact by SHA-256, including
Parquet bytes and schemas, without decoding locked-test label rows. It separately verifies
every canonical 32 kHz audio file in the development training/evaluation plan. No full-audio
attestation is required. Shared development/non-development paths stop execution before
any audio is opened. Do not run the full-audio preflight.

The read-only development audit can be run independently with

```powershell
python scripts/audit_v210_phase4_readiness.py --release-root D:\Thesis\biocase_dataset_v1_r2 --output-dir D:\Thesis\BioCASE-runs\v210-readiness --verify-development-audio
```

It writes aggregate mask counts and a local recording-path plan. It hashes only planned development audio after checking for shared paths. It records non-audio and source-table hashes, plan and audio evidence hashes, and counts. After satisfying local data-use prerequisites, run

```powershell
python scripts/run_v210_phase4.py --release-root D:\Thesis\biocase_dataset_v1_r2 --output-dir D:\Thesis\BioCASE-runs\v210-phase4-first --source-commit <MERGED_MAIN_SHA> --execute
```

The runner regenerates Phase 1.5 and all ten shortcut baselines, verifies the resulting gate and
suite, then runs the unmodified `baseline_mil.yaml` experiment. It explicitly binds the existing
`configs/training/augmentation.yaml` because the v2.1 policy directory has no augmentation file.
Immediately before training it rehashes the complete planned audio and checks the loader against the verified plan. The runner requires at least 10 GiB of physical RAM as an operational floor. It checks available RAM against estimated waveform, feature, model and optimizer, activation, temporary and loader allocations plus a 25% safety reserve (at least 512 MiB). It also checks cache disk space and available CUDA memory when CUDA is selected. These are planning estimates; the current 8.46 GB host remains blocked. No folds, seeds, epochs or data are reduced.
Check all 15 fold/seed results and
the paired shortcut gate before making any claim. Quelea teacher qualification remains blocked.

## Historical v2.0.0 Kaggle workflow

The instructions and policy references below describe the historical v2.0.0 route.

Each notebook clones the repository at the commit recorded in its bootstrap cell. Enable Internet access for Git and package installation, or provide access to the repository and package index. Attach the authorized Dataset v1 release and set `BIOCASE_RELEASE_ROOT` to its mounted directory if the default differs. Use the Kaggle GPU accelerator for CUDA training. The trainer automatically selects CUDA when available and otherwise uses CPU.

Run notebooks in order. Save the writable `reports/model_training` tree from each session as a Kaggle output and attach it to the next session. Set `BIOCASE_ARTIFACT_ROOT` to the mounted directory containing `reports/model_training`. Keep checkpoint files and their audit sidecars together. Notebooks 01–06 all pass `--overlay-dir "$OVERLAY_DIR"` (`BIOCASE_OVERLAY_DIR`, defaulting to `releases/grouping_overlay_v2_0_0`) so Phases 1.5, 4, 5, 6, 7, and 8 share identical verified grouping overlay v2.0.0 provenance with zero silent fallback to legacy Stage 6 grouping. Notebook 04 regenerates the Phase 1.5 report and shortcut baselines against the pinned code, active policies, and checksum-verified grouping overlay before training, and passes the complete hash-bound `within_xc_shortcut_suite.json`. A failed gate, missing overlay, stale readiness report, or overlay/release checksum mismatch stops execution. Dataset audio must be authorized for the selected environment. The upload policy remains unchanged.

Within-Xeno-canto evaluation (`overlay_development_fold`, `overlay_group_id`) is the primary benchmark with **XC-only OOF thresholds as canonical deployment thresholds** (`thresholds_oof` and `deployment_thresholds_oof`). Pooled thresholds are stored separately under `pooled_diagnostic_thresholds_oof` and never used as deployment thresholds under v2. Rwandan recall and ESC-50 false positives/FP-per-hour are reported as separate cross-source diagnostics at XC-only thresholds, and pooled metrics are demoted to secondary diagnostics (`pooled_is_headline_metric: false`). Teacher selection never promotes a candidate when required support, overlay provenance, or XC-only shortcut gates fail. The active five policies in `configs/training/v2_xc_primary/` record the 2026-12-23 owner approval. The v1 approvals dated 2026-12-22 are historical. The disabled cross-target experiment remains disabled.

Phase 5 requires separately approved, verified pretrained artifacts and the appropriate exposure policy. Set the BirdNET checkpoint and labels paths to the actual TFLite file and its matching label file. Phase 6 may legitimately find no qualified teacher. Subsequent phases require a valid freeze and nested OOF artifacts. Set the student checkpoint and locked-test permit and shared-lock variables only for their authorized stages.

Training draws temporally stratified windows using a recording- and epoch-specific seed. Evaluation uses all eligible unpadded windows for retained recordings. This increases feature-cache and RAM requirements. Monitor disk and memory before a full run. The configured fixed count remains the minimum number of eligible windows for inclusion.

Pooled metrics can reflect source confounding. Review the separate within-Xeno-canto metrics, overlap sensitivity and observed-label cross-target diagnostics. Missing target labels remain unknown. For a common-bandwidth ablation, copy the experiment configuration and set `feature_config.common_bandwidth_hz` to a justified cutoff below Nyquist. The waveform low-pass filter and cutoff are included in the feature fingerprint. Regenerate matching baseline and readiness artifacts after code or policy changes. Keep ablation results separate from the primary experiment.

## Final evaluation

Notebook 07 is disabled by default. Separate owner authorization, a one-shot permit, a shared persistent lock, and checkpoint-bound single-seed development OOF and CV summary artifacts are required. Set `BIOCASE_AUTHORIZE_FINAL_EVALUATION=YES` only after authorization, plus `BIOCASE_THRESHOLD_OOF` and `BIOCASE_THRESHOLD_SUMMARY`. The CLI verifies every policy hash and recomputes thresholds using XC OOF rows. Within-XC metrics are not estimable when any target lacks the approved support. Pooled results remain diagnostic. No final evaluation is part of routine validation.

Phase 1.5 and Phase 4 use development-only projections and verify non-audio release checksums. The local runner verifies planned development audio before Phase 1.5 and again before training. Run manifests bind source-table hashes and development audio evidence. The approved overlay remains immutable. The fold reallocation sensitivity script evaluates one fixed, label-blind allocation and cannot approve or replace the overlay.
