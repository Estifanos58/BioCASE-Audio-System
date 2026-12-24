# BioCASE v2.1.0 Phase 4 authorization

Estifanos Kebede authorized the first task-trained CRNN+MIL experiment on 2026-12-24.
The separate authorization binds only `phase_4_task_trained` to the five approved
policy hashes and the v2.1.0 overlay manifest. The approved folds and policies
remain unchanged. The cross-target experiment, silver and human-localized
supervision, private cloud upload, pretrained benchmarking, teacher selection,
distillation and locked-test evaluation remain disabled or unauthorized.

The promotion-time Phase 1.5 report remains historical and blocked. A fresh
Phase 1.5 run is required from the merged commit. The local execution runner
requires a trusted full-preflight attestation and fails closed without one.
The ordinary full preflight opens every canonical audio file. This task
prohibits locked-test audio and label access, so only a development-projected
audit was performed here. No Phase 4 training or fresh shortcut fitting has begun.

See [execution instructions](kaggle_execution.md) and the
[policy inventory](../reports/model_training/v2_1_0/policy_inventory.json).
