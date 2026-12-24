# BioCASE v2.1.0 Phase 4 authorization

Estifanos Kebede authorized the first task-trained CRNN+MIL experiment on 2026-12-24.
The separate authorization binds only `phase_4_task_trained` to the five approved
policy hashes and the v2.1.0 overlay manifest. The approved folds and policies
remain unchanged. The cross-target experiment, silver and human-localized
supervision, private cloud upload, pretrained benchmarking, teacher selection,
distillation and locked-test evaluation remain disabled or unauthorized.

The promotion-time Phase 1.5 report remains historical and blocked. A fresh
Phase 1.5 run is required from the merged commit. The local runner verifies
non-audio release bytes and the complete development audio plan, rejects shared
paths before opening audio, and rechecks planned audio immediately before
training. It never requires a full-audio attestation or locked-test access.
Resource estimates include model, optimizer, temporary and loader overhead and
a safety reserve. No Phase 4 training is authorized on the current 8.46 GB host.

See [execution instructions](kaggle_execution.md) and the
[policy inventory](../reports/model_training/v2_1_0/policy_inventory.json).
