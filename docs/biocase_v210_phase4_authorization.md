# BioCASE v2.1.0 Phase 4 authorization

Estifanos Kebede originally authorized the first task-trained CRNN+MIL experiment on 2026-12-24 (local-only).
On **2026-12-25**, the owner explicitly directed that **Phase 4 training execute on Kaggle Notebooks** using an **owner-controlled, private Kaggle Dataset**.

The updated authorization (`configs/training/v2_1_0_xc_primary/training_authorization.yaml`) and exposure policy (`configs/training/v2_1_0_xc_primary/exposure_policy.yaml`) explicitly cover:

- **Compute environment:** Kaggle Notebooks (`execution_environment.compute_platform: kaggle_notebooks`).
- **Dataset access:** Owner-controlled, private Kaggle Dataset (read-only under `/kaggle/input/`).
- **Source-audio transfer:** Necessary transfer of the approved source audio into that private Kaggle Dataset (`allow_kaggle_private_audio_upload: true`).
- **Training scope:** Execution of the already-approved Phase 4 configuration (`phase_4_task_trained`, 3 targets, mean MIL pooling, 5 folds × 3 seeds × 30 epochs).
- **Output storage:** Private Kaggle working directory and private output artifacts (`/kaggle/working/biocase_v210_phase4`).

## Audit trail (superseded local-only hashes)

- Previous `exposure_policy.yaml` SHA-256 (local-only, 2026-12-23): `9bed421a14db38c865e113d41e307721b455c8d288862fbe239bce7ef94dfb25`
- Previous `training_authorization.yaml` SHA-256 (local-only, 2026-12-24): `e92c69f0ba352c637b2e1c37aa0b63c2626e259f04d4d73b1f1b7a57b888d420`

Historical promoted shortcut baseline OOF files and audits under `reports/model_training/v2_1_0/shortcut_baselines/` retain their original generation provenance unchanged. The Kaggle runner regenerates fresh Phase 1.5 and all 10 shortcut baselines against the active updated policies during authorized execution.

## Activities remaining unauthorized

Unless separately approved by the owner, the following remain disabled/unauthorized:

- Cross-target experiments.
- Silver-label or human-localized window supervision.
- Pretrained teacher selection or benchmarking.
- Teacher-based distillation.
- Locked-test evaluation.
- Any unrelated training experiment or change to approved target labels.
- Public redistribution of source audio.
- Google Colab execution.

The 10 GiB physical RAM operational floor remains enforced. No Phase 4 training is authorized on the local 8.46 GB host.

See [execution instructions](kaggle_execution.md) and the
[policy inventory](../reports/model_training/v2_1_0/policy_inventory.json).
