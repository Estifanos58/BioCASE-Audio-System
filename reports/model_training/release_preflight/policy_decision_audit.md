# BioCASE Model-Training Policy & Owner Decision Audit

| Policy | Exists | Owner Approved | Unresolved (All) | Unresolved (Phase 4) | SHA-256 (prefix) |
|---|---|---|---:|---:|---|
| `training_label_policy.yaml` | `True` | `True` | 0 | 0 | `50acae088ae7` |
| `cross_target_experiment_policy.yaml` | `True` | `False` | 0 | 0 | `29a8b4659b54` |
| `development_cv_policy.yaml` | `True` | `True` | 0 | 0 | `cc2b65483255` |
| `selection_policy.yaml` | `True` | `True` | 0 | 0 | `f860444e426d` |
| `shortcut_policy.yaml` | `True` | `True` | 0 | 0 | `aa5207354e69` |
| `exposure_policy.yaml` | `True` | `True` | 1 | 0 | `7f01c46ff246` |

## Unresolved Owner Decisions

### `exposure_policy`
- [phase_5_pretrained_only] approved_pretrained_checkpoints must pin at least one approved checkpoint SHA-256

### `phase_5_pretrained_benchmark_notes`
- training_label_policy.pretrained_exposure_policy='not_applicable_task_trained' blocks Phase 5 pretrained benchmarks until an exposure-aware policy is approved.

