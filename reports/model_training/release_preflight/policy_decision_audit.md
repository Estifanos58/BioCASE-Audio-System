# BioCASE Model-Training Policy & Owner Decision Audit

| Policy | Exists | Owner Approved | Unresolved (All) | Unresolved (Phase 4) | SHA-256 (prefix) |
|---|---|---|---:|---:|---|
| `training_label_policy.yaml` | `True` | `False` | 3 | 3 | `f62e51ee8316` |
| `cross_target_experiment_policy.yaml` | `True` | `False` | 0 | 0 | `a791f1ca771c` |
| `development_cv_policy.yaml` | `True` | `False` | 3 | 3 | `951c44e185ce` |
| `selection_policy.yaml` | `True` | `False` | 3 | 3 | `6a2b214da314` |
| `shortcut_policy.yaml` | `True` | `False` | 3 | 3 | `2da5dc2e27c0` |
| `exposure_policy.yaml` | `True` | `False` | 4 | 3 | `fcaf16f0e888` |

## Unresolved Owner Decisions

### `training_label_policy`
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset

### `development_cv_policy`
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset

### `selection_policy`
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset

### `shortcut_policy`
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset

### `exposure_policy`
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset
- [phase_5_pretrained_only] approved_pretrained_checkpoints must pin at least one approved checkpoint SHA-256

### `phase_5_pretrained_benchmark_notes`
- training_label_policy.pretrained_exposure_policy='not_applicable_task_trained' blocks Phase 5 pretrained benchmarks until an exposure-aware policy is approved.

