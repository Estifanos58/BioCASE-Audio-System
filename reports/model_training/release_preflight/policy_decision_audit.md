# BioCASE Model-Training Policy & Owner Decision Audit

| Policy | Exists | Owner Approved | Unresolved Items | SHA-256 (prefix) |
|---|---|---|---|---|
| `training_label_policy.yaml` | `True` | `False` | 18 | `9474e75dc86f` |
| `cross_target_experiment_policy.yaml` | `True` | `False` | 0 | `d0ba073120c7` |
| `development_cv_policy.yaml` | `True` | `False` | 11 | `597d63dfdee2` |
| `selection_policy.yaml` | `True` | `False` | 15 | `5429275ebf9d` |
| `shortcut_policy.yaml` | `True` | `False` | 8 | `ea3e4876b238` |
| `exposure_policy.yaml` | `True` | `False` | 7 | `9e37b6b4fd5a` |

## Unresolved Owner Decisions

### `training_label_policy`
- metadata.version is unset
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset
- metadata.source_release_id is unset
- metadata.rationale is unset
- allowed_development_roles is empty
- positives.allowed_label_origins is empty
- positives.allowed_label_strengths is empty
- negatives.allowed_negative_strata is empty
- negatives.authorize_downstream_training_mask_override is false (Stage 5a sets loss_mask=0)
- incomplete_screen_policy is unset
- possible_overlap_exposure_policy is unset
- unknown_provenance_policy is unset
- balancing_strategy is unset
- per_target_loss_weights.red_billed_quelea must be a positive float
- per_target_loss_weights.village_weaver must be a positive float
- per_target_loss_weights.common_bulbul must be a positive float

### `development_cv_policy`
- metadata.version is unset
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset
- metadata.source_release_id is unset
- metadata.rationale is unset
- protocol must be set to Option A or Option B
- minimum_positive_groups_per_target_fold must be >= 1
- minimum_negative_groups_per_target_fold must be >= 1
- minimum_positive_hours_per_target_fold must be > 0
- minimum_negative_hours_per_target_fold must be > 0

### `selection_policy`
- metadata.version is unset
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset
- metadata.source_release_id is unset
- metadata.rationale is unset
- development_protocol is unset
- shortcut_gate.practical_delta_macro_ap is unset or negative (must be set after Phase 1.5)
- minimum_support.per_target_per_fold_positive_groups must be >= 1
- minimum_support.per_target_per_fold_negative_groups must be >= 1
- minimum_support.per_target_per_cohort_both_classes must be >= 1
- finalist_seeds must be >= 1
- threshold_method is unset
- calibration_method is unset
- tie_breaking_rules is empty

### `shortcut_policy`
- metadata.version is unset
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset
- metadata.source_release_id is unset
- metadata.rationale is unset
- practical_delta_macro_ap must be a non-negative float
- disqualifying_outcomes is empty

### `exposure_policy`
- metadata.version is unset
- metadata.owner_approved is false
- metadata.approved_by is unset
- metadata.approval_date is unset
- metadata.source_release_id is unset
- metadata.rationale is unset
- allow_kaggle_private_audio_upload is unset (verify license/terms before cloud upload)

