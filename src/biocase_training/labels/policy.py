"""Phase 2: Fail-closed policy/config loaders, validators, training-only mask builder, and decision audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from biocase_training.registry.run_registry import sha256_file

DEFAULT_TARGETS = ("red_billed_quelea", "village_weaver", "common_bulbul")
UNKNOWN_PROVENANCE_TOKENS = frozenset({"", "unknown", "none", "unresolved", "null", "nan"})
ALLOWED_INCOMPLETE_SCREEN_POLICIES = frozenset({"exclude"})
ALLOWED_CROSS_SPLIT_OVERLAP_POLICIES = frozenset({"flag_and_sensitivity", "disclose", "exclude"})
ALLOWED_PRETRAINED_EXPOSURE_POLICIES = frozenset(
    {
        "not_applicable_task_trained",
        "disclose",
        "exclude_documented_overlap",
        "exclude_non_disjoint",
    }
)
ALLOWED_UNKNOWN_PROVENANCE_POLICIES = frozenset({"exclude", "retain_disclose"})
ALLOWED_BALANCING_STRATEGIES = frozenset({"none", "inverse_frequency"})
ALLOWED_THRESHOLD_METHODS = frozenset({"max_f1", "youden_j"})
ALLOWED_CALIBRATION_METHODS = frozenset({"none"})
ALLOWED_TIE_BREAKING_RULES = frozenset({"smaller_model", "lexicographic_experiment_id"})
ALLOWED_DISQUALIFYING_OUTCOMES = frozenset(
    {
        "shortcut_gate_failed",
        "within_cohort_shortcut_failed",
        "insufficient_cohort_support",
    }
)
ALLOWED_ROLE_FILTERS = frozenset({"train_split", "val_split", "eval_only", "development_all"})
ALLOWED_PRIMARY_METRICS = frozenset({"macro_average_precision", "within_xc_macro_average_precision"})
ALLOWED_GROUP_KEYS = frozenset({"split_group_id", "overlay_group_id"})
ALLOWED_FOLD_COLS = frozenset({"development_fold", "overlay_development_fold"})
ALLOWED_THRESHOLD_SOURCES = frozenset({"xeno-canto_oof_only"})
ALLOWED_SHORTCUT_BASELINES = frozenset(
    {
        "metadata_plus_duration",
        "within_xc_metadata_plus_duration",
        "within_xc_low_activity_ltas",
        "within_xc_all_non_species_shortcuts",
    }
)
ALLOWED_TRAINING_COHORT_SCOPES = frozenset({"all_permitted_with_rw_domain_disclosed", "xeno_canto_only"})
ALLOWED_XC_GROUPING_MODES = frozenset({"recordist_and_session", "session_iso_only"})


def is_unknown_recording_provenance(
    source_site: Any,
    source_dataset: Any,
    *,
    provenance_method: Any = None,
    source_id_verification_status: Any = None,
) -> bool:
    """Determine whether recording-source provenance is unknown using ACTUAL provenance fields.

    NEVER substitutes `label_origin` for recording-source provenance and NEVER upgrades
    unverified raw source tokens (e.g. `rwtrain`/`rwtest`) into known provenance.
    """
    site_s = ("" if source_site is None or pd.isna(source_site) else str(source_site)).strip().lower()
    ds_s = ("" if source_dataset is None or pd.isna(source_dataset) else str(source_dataset)).strip().lower()
    pm_s = ("" if provenance_method is None or pd.isna(provenance_method) else str(provenance_method)).strip().lower()
    _ = source_id_verification_status  # Reserved for stricter verification-tier policies.
    return (
        site_s in UNKNOWN_PROVENANCE_TOKENS
        or ds_s in UNKNOWN_PROVENANCE_TOKENS
        or pm_s in {"unresolved", "unknown"}
    )


class PolicyBlockedError(RuntimeError):
    """Raised when a required policy is missing, invalid, unset, or not owner-approved."""


class PolicyMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str | None = None
    owner_approved: bool = False
    approved_by: str | None = None
    approval_date: str | None = None
    rationale: str | None = None
    source_release_id: str | None = None
    dataset_schema_version: str | None = None

    def unresolved_metadata(self, prefix: str = "metadata") -> list[str]:
        issues: list[str] = []
        if not self.version:
            issues.append(f"{prefix}.version is unset")
        if not self.owner_approved:
            issues.append(f"{prefix}.owner_approved is false")
        if not self.approved_by:
            issues.append(f"{prefix}.approved_by is unset")
        if not self.approval_date:
            issues.append(f"{prefix}.approval_date is unset")
        if not self.source_release_id:
            issues.append(f"{prefix}.source_release_id is unset")
        if not self.rationale:
            issues.append(f"{prefix}.rationale is unset")
        return issues


class PositiveLabelRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_table: str = "policy/target_labels.parquet"
    primary_key: str = "target_label_id"
    logical_key: list[str] = Field(default_factory=lambda: ["entity_id", "target_id", "label_scope"])
    join_column: str = "entity_id"
    split_join_column: str = "instance_id"
    required_label_scope: str = "recording"
    required_state: str = "1"
    required_release_loss_mask: int | None = 1
    allowed_label_origins: list[str] = Field(default_factory=list)
    allowed_label_strengths: list[str] = Field(default_factory=list)
    exclude_label_conflicts: bool = True
    exclude_unsupported_weak_positives: bool = False


class NegativeLabelRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_table: str = "policy/negative_strata.parquet"
    primary_key: str = "negative_record_id"
    logical_key: list[str] = Field(default_factory=lambda: ["instance_id", "target_id"])
    join_column: str = "instance_id"
    required_bag_state: str = "0"
    require_clean_negative_eligible: bool = True
    require_contamination_screen_complete: bool = True
    allowed_negative_strata: list[str] = Field(default_factory=list)
    authorize_downstream_training_mask_override: bool = False
    preserve_release_loss_mask: bool = True


class TrainingLabelPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    target_ids: list[str] = Field(default_factory=lambda: list(DEFAULT_TARGETS))
    allowed_formal_use_statuses: list[str] = Field(default_factory=lambda: ["permitted"])
    allowed_development_roles: list[str] = Field(default_factory=list)
    forbidden_roles: list[str] = Field(default_factory=lambda: ["locked_test", "excluded"])
    positives: PositiveLabelRule = Field(default_factory=PositiveLabelRule)
    negatives: NegativeLabelRule = Field(default_factory=NegativeLabelRule)
    per_target_loss_weights: dict[str, float | None] = Field(default_factory=dict)
    balancing_strategy: str | None = None
    incomplete_screen_policy: str | None = None
    cross_split_overlap_policy: str | None = None
    pretrained_exposure_policy: str | None = None
    unknown_provenance_policy: str | None = None
    allow_cross_target_negatives: bool = False
    cross_target_policy_path: str | None = None
    allow_silver_window_loss: bool = False
    allow_human_localized_window_loss: bool = False
    training_cohort_scope: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_conflated_legacy_field(cls, data: Any) -> Any:
        if isinstance(data, dict) and "possible_overlap_exposure_policy" in data:
            raise ValueError(
                "Legacy field 'possible_overlap_exposure_policy' conflates cross-split recording overlap "
                "with pretrained-model archive exposure. Replace it with independent fields "
                "'cross_split_overlap_policy' and 'pretrained_exposure_policy'."
            )
        return data

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = self.metadata.unresolved_metadata("metadata")
        if not self.allowed_formal_use_statuses or set(self.allowed_formal_use_statuses) != {"permitted"}:
            issues.append(
                f"allowed_formal_use_statuses must be strictly ['permitted']; got {self.allowed_formal_use_statuses!r} "
                "(pending/unknown/excluded data must never enter training)"
            )
        if not self.allowed_development_roles:
            issues.append("allowed_development_roles is empty")
        elif not set(self.allowed_development_roles).issubset({"train", "validation"}):
            issues.append("allowed_development_roles may contain only 'train' and 'validation'")
        if "locked_test" in self.allowed_development_roles or "excluded" in self.allowed_development_roles:
            issues.append("locked_test/excluded MUST NOT appear in allowed_development_roles")
        if not {"locked_test", "excluded"}.issubset(self.forbidden_roles):
            issues.append("forbidden_roles must include 'locked_test' and 'excluded'")
        if len(set(self.target_ids)) != len(self.target_ids) or set(self.target_ids) != set(DEFAULT_TARGETS):
            issues.append(f"target_ids must contain exactly the three supported targets: {list(DEFAULT_TARGETS)!r}")
        if set(self.per_target_loss_weights) != set(DEFAULT_TARGETS):
            issues.append("per_target_loss_weights must contain exactly the three supported targets")
        if (
            self.positives.source_table != "policy/target_labels.parquet"
            or self.positives.primary_key != "target_label_id"
            or self.positives.logical_key != ["entity_id", "target_id", "label_scope"]
            or self.positives.split_join_column != "instance_id"
            or self.positives.required_label_scope != "recording"
            or self.positives.required_state != "1"
            or self.positives.required_release_loss_mask != 1
        ):
            issues.append("positives schema/join/state fields must match the Dataset v1 recording-label contract")
        if not self.positives.exclude_label_conflicts:
            issues.append("positives.exclude_label_conflicts must be true")
        if (
            self.negatives.source_table != "policy/negative_strata.parquet"
            or self.negatives.primary_key != "negative_record_id"
            or self.negatives.logical_key != ["instance_id", "target_id"]
            or self.negatives.join_column != "instance_id"
            or self.negatives.required_bag_state != "0"
        ):
            issues.append("negatives schema/join/state fields must match the Dataset v1 clean-negative contract")
        if self.positives.join_column != "entity_id":
            issues.append("positives.join_column must be 'entity_id' per Dataset v1 Stage 5a schema")
        if not self.positives.allowed_label_origins:
            issues.append("positives.allowed_label_origins is empty")
        if not self.positives.allowed_label_strengths:
            issues.append("positives.allowed_label_strengths is empty")
        if not self.negatives.allowed_negative_strata:
            issues.append("negatives.allowed_negative_strata is empty")
        if not self.negatives.require_clean_negative_eligible:
            issues.append("negatives.require_clean_negative_eligible must be true for the primary clean-negative arm")
        if not self.negatives.require_contamination_screen_complete:
            issues.append("negatives.require_contamination_screen_complete must be true")
        if not self.negatives.authorize_downstream_training_mask_override:
            issues.append("negatives.authorize_downstream_training_mask_override is false (Stage 5a sets loss_mask=0)")
        if not self.incomplete_screen_policy:
            issues.append("incomplete_screen_policy is unset")
        elif self.incomplete_screen_policy not in ALLOWED_INCOMPLETE_SCREEN_POLICIES:
            issues.append(
                f"incomplete_screen_policy={self.incomplete_screen_policy!r} is unsupported "
                f"(allowed={sorted(ALLOWED_INCOMPLETE_SCREEN_POLICIES)})"
            )
        if not self.cross_split_overlap_policy:
            issues.append("cross_split_overlap_policy is unset")
        elif self.cross_split_overlap_policy not in ALLOWED_CROSS_SPLIT_OVERLAP_POLICIES:
            issues.append(
                f"cross_split_overlap_policy={self.cross_split_overlap_policy!r} is unsupported "
                f"(allowed={sorted(ALLOWED_CROSS_SPLIT_OVERLAP_POLICIES)})"
            )
        if not self.pretrained_exposure_policy:
            issues.append("pretrained_exposure_policy is unset")
        elif self.pretrained_exposure_policy not in ALLOWED_PRETRAINED_EXPOSURE_POLICIES:
            issues.append(
                f"pretrained_exposure_policy={self.pretrained_exposure_policy!r} is unsupported "
                f"(allowed={sorted(ALLOWED_PRETRAINED_EXPOSURE_POLICIES)})"
            )
        if not self.unknown_provenance_policy:
            issues.append("unknown_provenance_policy is unset")
        elif self.unknown_provenance_policy not in ALLOWED_UNKNOWN_PROVENANCE_POLICIES:
            issues.append(
                f"unknown_provenance_policy={self.unknown_provenance_policy!r} is unsupported "
                f"(allowed={sorted(ALLOWED_UNKNOWN_PROVENANCE_POLICIES)})"
            )
        if self.balancing_strategy is None:
            issues.append("balancing_strategy is unset")
        elif self.balancing_strategy not in ALLOWED_BALANCING_STRATEGIES:
            issues.append(
                f"balancing_strategy={self.balancing_strategy!r} is unsupported "
                f"(allowed={sorted(ALLOWED_BALANCING_STRATEGIES)})"
            )
        for t in self.target_ids:
            tw = self.per_target_loss_weights.get(t)
            if tw is None or float(tw) <= 0.0:
                issues.append(f"per_target_loss_weights.{t} must be a positive float")
        if self.allow_cross_target_negatives:
            issues.append(
                "allow_cross_target_negatives=true is not implemented on the primary recording-level pipeline; "
                "requires a separately validated, isolated experimental negative path"
            )
        if self.allow_silver_window_loss:
            issues.append(
                "allow_silver_window_loss=true is not implemented on the primary recording-level pipeline; "
                "requires a separately validated, leakage-safe silver-window training path"
            )
        if self.allow_human_localized_window_loss:
            issues.append(
                "allow_human_localized_window_loss=true is not implemented on the primary recording-level pipeline; "
                "requires a separately validated, leakage-safe human-localized window training path"
            )
        if self.training_cohort_scope is not None and self.training_cohort_scope not in ALLOWED_TRAINING_COHORT_SCOPES:
            issues.append(
                f"training_cohort_scope={self.training_cohort_scope!r} is unsupported "
                f"(allowed={sorted(ALLOWED_TRAINING_COHORT_SCOPES)})"
            )
        return issues


class CrossTargetExperimentPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    enabled: bool = False
    separate_from_primary_arm: bool = True
    never_modify_locked_test_labels: bool = True
    require_explicit_exclusivity_evidence: bool = True
    exclude_also_species: bool = True
    exclude_conflicts: bool = True
    exclude_unresolved_taxonomy: bool = True
    exclude_contamination_flags: bool = True
    exclude_incomplete_screens: bool = True
    label_description: str = "heuristic_weak_supervision_experimental_only"

    def unresolved_decisions(self) -> list[str]:
        if not self.enabled:
            return []
        issues: list[str] = self.metadata.unresolved_metadata("cross_target_experiment_policy.metadata")
        issues.append(
            "cross_target_experiment_policy.enabled=true is unsupported; no isolated cross-target training path is implemented"
        )
        if not self.separate_from_primary_arm:
            issues.append("cross_target_experiment_policy.separate_from_primary_arm must be true")
        if not self.never_modify_locked_test_labels:
            issues.append("cross_target_experiment_policy.never_modify_locked_test_labels must be true")
        if not self.require_explicit_exclusivity_evidence:
            issues.append("cross_target_experiment_policy.require_explicit_exclusivity_evidence must be true")
        return issues


class DevelopmentCVPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    protocol: str | None = None  # "option_a_five_fold_combined_train_validation" | "option_b_train_only_fixed_val"
    use_frozen_stage6_folds: bool = True
    group_key: str = "split_group_id"
    fold_col: str = "development_fold"
    grouping_overlay_path: str | None = None
    grouping_overlay_version: str | None = None
    overlay_manifest_sha256: str | None = None
    xc_grouping_mode: str | None = None
    v1_locked_test_contaminated: bool = False
    validation_role_is_untouched_holdout: bool | None = None
    allow_validation_role_in_augmentation_pool: bool = False
    fold_specific_augmentation_required: bool = True
    minimum_positive_groups_per_target_fold: int | None = None
    minimum_negative_groups_per_target_fold: int | None = None
    minimum_within_xc_positive_groups_per_target_fold: int | None = None
    minimum_within_xc_negative_groups_per_target_fold: int | None = None
    minimum_positive_hours_per_target_fold: float | None = None
    minimum_negative_hours_per_target_fold: float | None = None

    def uses_grouping_overlay(self) -> bool:
        return bool(
            self.grouping_overlay_version
            or self.overlay_manifest_sha256
            or self.grouping_overlay_path
            or self.group_key == "overlay_group_id"
            or self.fold_col == "overlay_development_fold"
        )

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = self.metadata.unresolved_metadata("metadata")
        if self.protocol not in (
            "option_a_five_fold_combined_train_validation",
            "option_b_train_only_fixed_val",
        ):
            issues.append("protocol must be set to Option A or Option B")
        if self.group_key not in ALLOWED_GROUP_KEYS:
            issues.append(f"group_key must be one of {sorted(ALLOWED_GROUP_KEYS)}; got {self.group_key!r}")
        if self.fold_col not in ALLOWED_FOLD_COLS:
            issues.append(f"fold_col must be one of {sorted(ALLOWED_FOLD_COLS)}; got {self.fold_col!r}")
        using_overlay = self.uses_grouping_overlay()
        if using_overlay:
            if self.group_key != "overlay_group_id":
                issues.append("grouping overlay policy must set group_key='overlay_group_id'")
            if self.fold_col != "overlay_development_fold":
                issues.append("grouping overlay policy must set fold_col='overlay_development_fold'")
            if not self.grouping_overlay_version:
                issues.append("grouping_overlay_version must be set when using a grouping overlay")
            if (
                not self.overlay_manifest_sha256
                or len(str(self.overlay_manifest_sha256)) != 64
                or any(ch not in "0123456789abcdefABCDEF" for ch in str(self.overlay_manifest_sha256))
            ):
                issues.append("overlay_manifest_sha256 must be a valid 64-hex SHA-256 digest when using a grouping overlay")
            if self.xc_grouping_mode is not None and self.xc_grouping_mode not in ALLOWED_XC_GROUPING_MODES:
                issues.append(
                    f"xc_grouping_mode={self.xc_grouping_mode!r} unsupported (allowed={sorted(ALLOWED_XC_GROUPING_MODES)})"
                )
        else:
            if not self.use_frozen_stage6_folds:
                issues.append("use_frozen_stage6_folds must be true (do not reshuffle Dataset v1 without a versioned grouping overlay)")
            if self.group_key != "split_group_id":
                issues.append("group_key must be 'split_group_id' for the frozen Stage 6 grouping")
        if self.allow_validation_role_in_augmentation_pool:
            issues.append("allow_validation_role_in_augmentation_pool=true is unsupported due to validation leakage")
        if not self.fold_specific_augmentation_required:
            issues.append("fold_specific_augmentation_required must be true (prevent augmentation leakage)")
        if self.protocol == "option_a_five_fold_combined_train_validation" and self.validation_role_is_untouched_holdout is not False:
            issues.append("Option A requires explicitly acknowledging validation_role_is_untouched_holdout=false")
        if self.protocol == "option_b_train_only_fixed_val" and self.validation_role_is_untouched_holdout is None:
            issues.append("Option B requires explicitly setting validation_role_is_untouched_holdout")
        if self.minimum_positive_groups_per_target_fold is None or int(self.minimum_positive_groups_per_target_fold) < 1:
            issues.append("minimum_positive_groups_per_target_fold must be >= 1")
        if self.minimum_negative_groups_per_target_fold is None or int(self.minimum_negative_groups_per_target_fold) < 1:
            issues.append("minimum_negative_groups_per_target_fold must be >= 1")
        if self.minimum_within_xc_positive_groups_per_target_fold is not None and int(self.minimum_within_xc_positive_groups_per_target_fold) < 1:
            issues.append("minimum_within_xc_positive_groups_per_target_fold must be >= 1 when set")
        if self.minimum_within_xc_negative_groups_per_target_fold is not None and int(self.minimum_within_xc_negative_groups_per_target_fold) < 1:
            issues.append("minimum_within_xc_negative_groups_per_target_fold must be >= 1 when set")
        if self.minimum_positive_hours_per_target_fold is None or float(self.minimum_positive_hours_per_target_fold) <= 0.0:
            issues.append("minimum_positive_hours_per_target_fold must be > 0")
        if self.minimum_negative_hours_per_target_fold is None or float(self.minimum_negative_hours_per_target_fold) <= 0.0:
            issues.append("minimum_negative_hours_per_target_fold must be > 0")
        return issues


class BootstrapConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster_key: str = "split_group_id"
    confidence_level: float = 0.95
    replicates: int = 1000
    seed: int = 202604


class ShortcutGateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str = "metadata_plus_duration"
    practical_delta_macro_ap: float | None = None
    require_paired_ci_lower_bound_above_margin: bool = True


class MinimumSupportConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    per_target_per_fold_positive_groups: int | None = None
    per_target_per_fold_negative_groups: int | None = None
    per_target_per_cohort_both_classes: int | None = None


class SelectionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    development_protocol: str | None = None
    primary_metric: str = "macro_average_precision"
    threshold_source: str | None = None
    pooled_is_headline_metric: bool | None = None
    require_cross_source_rw_recall_disclosure: bool = False
    require_cross_source_esc50_fp_disclosure: bool = False
    grouping_overlay_version: str | None = None
    secondary_metrics: list[str] = Field(
        default_factory=lambda: ["per_target_average_precision", "per_target_roc_auc", "brier_score"]
    )
    bootstrap: BootstrapConfig = Field(default_factory=BootstrapConfig)
    shortcut_gate: ShortcutGateConfig = Field(default_factory=ShortcutGateConfig)
    minimum_support: MinimumSupportConfig = Field(default_factory=MinimumSupportConfig)
    finalist_seeds: int | None = None
    threshold_method: str | None = None
    calibration_method: str | None = None
    tie_breaking_rules: list[str] = Field(default_factory=list)
    locked_test_one_final_report_only_event: bool = True

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = self.metadata.unresolved_metadata("metadata")
        if self.primary_metric not in ALLOWED_PRIMARY_METRICS:
            issues.append(
                f"primary_metric must be one of {sorted(ALLOWED_PRIMARY_METRICS)}; got {self.primary_metric!r}"
            )
        if self.primary_metric == "within_xc_macro_average_precision":
            if self.threshold_source not in ALLOWED_THRESHOLD_SOURCES:
                issues.append(
                    "within_xc_macro_average_precision requires threshold_source='xeno-canto_oof_only'"
                )
            if self.pooled_is_headline_metric is not False:
                issues.append(
                    "within_xc_macro_average_precision requires pooled_is_headline_metric=false"
                )
            if self.shortcut_gate.baseline == "metadata_plus_duration":
                issues.append(
                    "within_xc_macro_average_precision requires an XC-only shortcut_gate.baseline "
                    "(e.g. 'within_xc_all_non_species_shortcuts', 'within_xc_low_activity_ltas', or 'within_xc_metadata_plus_duration')"
                )
        elif self.threshold_source is not None and self.threshold_source not in ALLOWED_THRESHOLD_SOURCES:
            issues.append(
                f"threshold_source={self.threshold_source!r} unsupported (allowed={sorted(ALLOWED_THRESHOLD_SOURCES)})"
            )
        allowed_secondary = {
            "per_target_average_precision",
            "per_target_roc_auc",
            "brier_score",
            "ece_binned_with_caveat",
            "pooled_macro_average_precision_diagnostic",
        }
        if (
            len(set(self.secondary_metrics)) != len(self.secondary_metrics)
            or not set(self.secondary_metrics).issubset(allowed_secondary)
        ):
            issues.append(f"secondary_metrics contains duplicates or unsupported values; allowed={sorted(allowed_secondary)}")
        if self.bootstrap.cluster_key not in ALLOWED_GROUP_KEYS:
            issues.append(f"bootstrap.cluster_key must be one of {sorted(ALLOWED_GROUP_KEYS)}")
        if not 0.0 < float(self.bootstrap.confidence_level) < 1.0:
            issues.append("bootstrap.confidence_level must be strictly between 0 and 1")
        if int(self.bootstrap.seed) < 0:
            issues.append("bootstrap.seed must be non-negative")
        if self.shortcut_gate.baseline not in ALLOWED_SHORTCUT_BASELINES:
            issues.append(
                f"shortcut_gate.baseline must be one of {sorted(ALLOWED_SHORTCUT_BASELINES)}; got {self.shortcut_gate.baseline!r}"
            )
        if not self.development_protocol:
            issues.append("development_protocol is unset")
        if self.shortcut_gate.practical_delta_macro_ap is None or float(self.shortcut_gate.practical_delta_macro_ap) < 0.0:
            issues.append("shortcut_gate.practical_delta_macro_ap is unset or negative (must be set after Phase 1.5)")
        if int(self.bootstrap.replicates) < 100:
            issues.append("bootstrap.replicates must be >= 100")
        if self.minimum_support.per_target_per_fold_positive_groups is None or int(self.minimum_support.per_target_per_fold_positive_groups) < 1:
            issues.append("minimum_support.per_target_per_fold_positive_groups must be >= 1")
        if self.minimum_support.per_target_per_fold_negative_groups is None or int(self.minimum_support.per_target_per_fold_negative_groups) < 1:
            issues.append("minimum_support.per_target_per_fold_negative_groups must be >= 1")
        if self.minimum_support.per_target_per_cohort_both_classes is None or int(self.minimum_support.per_target_per_cohort_both_classes) < 1:
            issues.append("minimum_support.per_target_per_cohort_both_classes must be >= 1")
        if self.finalist_seeds is None or int(self.finalist_seeds) < 1:
            issues.append("finalist_seeds must be >= 1")
        if not self.threshold_method:
            issues.append("threshold_method is unset")
        elif self.threshold_method not in ALLOWED_THRESHOLD_METHODS:
            issues.append(
                f"threshold_method={self.threshold_method!r} is unsupported "
                f"(allowed={sorted(ALLOWED_THRESHOLD_METHODS)})"
            )
        if not self.calibration_method:
            issues.append("calibration_method is unset")
        elif self.calibration_method not in ALLOWED_CALIBRATION_METHODS:
            issues.append(
                f"calibration_method={self.calibration_method!r} is not implemented "
                f"(allowed={sorted(ALLOWED_CALIBRATION_METHODS)})"
            )
        if not self.tie_breaking_rules:
            issues.append("tie_breaking_rules is empty")
        elif len(set(self.tie_breaking_rules)) != len(self.tie_breaking_rules) or not set(
            self.tie_breaking_rules
        ).issubset(ALLOWED_TIE_BREAKING_RULES):
            issues.append(
                f"tie_breaking_rules contains duplicates or unsupported values; allowed={sorted(ALLOWED_TIE_BREAKING_RULES)}"
            )
        if not self.shortcut_gate.require_paired_ci_lower_bound_above_margin:
            issues.append("shortcut_gate.require_paired_ci_lower_bound_above_margin=false is unsupported")
        if float(self.bootstrap.confidence_level) != 0.95:
            issues.append("bootstrap.confidence_level must be 0.95 for the implemented paired-CI gate")
        if not self.locked_test_one_final_report_only_event:
            issues.append("locked_test_one_final_report_only_event must be true")
        return issues


class ShortcutPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    metadata_duration_categorical_cols: list[str] = Field(
        default_factory=lambda: ["source_site", "source_dataset", "container_format", "codec_name"]
    )
    metadata_duration_numeric_cols: list[str] = Field(
        default_factory=lambda: [
            "native_sample_rate_hz",
            "channels",
            "decoded_duration_s",
            "rms_dbfs",
            "noise_floor_dbfs",
            "dynamic_range_db",
            "effective_bandwidth_hz",
            "clipping_fraction",
            "dc_offset",
            "near_silence_fraction",
        ]
    )
    inactive_audio_ltas_cols: list[str] = Field(
        default_factory=lambda: [f"low_act_ltas_b{i}" for i in range(8)] + ["low_act_centroid_hz", "low_act_flatness"]
    )
    disqualifying_outcomes: list[str] = Field(default_factory=list)
    practical_delta_macro_ap: float | None = None
    require_within_cohort_check: bool = True

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = self.metadata.unresolved_metadata("metadata")
        expected_cat_cols = ["source_site", "source_dataset", "container_format", "codec_name"]
        expected_num_cols = [
            "native_sample_rate_hz",
            "channels",
            "decoded_duration_s",
            "rms_dbfs",
            "noise_floor_dbfs",
            "dynamic_range_db",
            "effective_bandwidth_hz",
            "clipping_fraction",
            "dc_offset",
            "near_silence_fraction",
        ]
        expected_ltas_cols = [f"low_act_ltas_b{i}" for i in range(8)] + [
            "low_act_centroid_hz",
            "low_act_flatness",
        ]
        expected_v2_cat_cols = expected_cat_cols + ["xc_country", "recordist", "peak_tier"]
        expected_v2_num_cols = expected_num_cols + [
            "bit_rate_bps",
            "active_fraction",
            "low_fraction",
            "medium_fraction",
            "high_fraction",
        ]
        if self.metadata_duration_categorical_cols not in (expected_cat_cols, expected_v2_cat_cols):
            if not set(self.metadata_duration_categorical_cols).issubset(set(expected_v2_cat_cols)) or not set(
                expected_cat_cols
            ).issubset(set(self.metadata_duration_categorical_cols)):
                issues.append("metadata_duration_categorical_cols must match the implemented shortcut feature allowlist")
        if self.metadata_duration_numeric_cols not in (expected_num_cols, expected_v2_num_cols):
            if not set(self.metadata_duration_numeric_cols).issubset(set(expected_v2_num_cols)) or not set(
                expected_num_cols
            ).issubset(set(self.metadata_duration_numeric_cols)):
                issues.append("metadata_duration_numeric_cols must match the implemented shortcut feature allowlist")
        if self.inactive_audio_ltas_cols != expected_ltas_cols:
            issues.append("inactive_audio_ltas_cols must match the implemented shortcut feature allowlist")
        if self.practical_delta_macro_ap is None or float(self.practical_delta_macro_ap) < 0.0:
            issues.append("practical_delta_macro_ap must be a non-negative float")
        if not self.disqualifying_outcomes:
            issues.append("disqualifying_outcomes is empty")
        elif not set(self.disqualifying_outcomes).issubset(ALLOWED_DISQUALIFYING_OUTCOMES):
            issues.append(
                f"disqualifying_outcomes contains unsupported values; allowed={sorted(ALLOWED_DISQUALIFYING_OUTCOMES)}"
            )
        if not self.require_within_cohort_check:
            issues.append("require_within_cohort_check=false is unsupported; within-cohort checks are mandatory")
        return issues


class ExposurePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    required_cohorts: list[str] = Field(
        default_factory=lambda: ["esc50", "xeno-canto", "rwtrain", "rwtest", "other_untagged"]
    )
    allowed_exposure_labels: list[str] = Field(
        default_factory=lambda: ["documented_overlap", "possible_overlap", "unknown", "documented_disjoint"]
    )
    require_evidence_for_disjoint: bool = True
    allow_kaggle_private_audio_upload: bool | None = None
    approved_pretrained_checkpoints: list[str] = Field(default_factory=list)

    def unresolved_decisions(self, require_approved_checkpoints: bool = True) -> list[str]:
        issues: list[str] = self.metadata.unresolved_metadata("metadata")
        if self.allow_kaggle_private_audio_upload is None:
            issues.append("allow_kaggle_private_audio_upload is unset (verify license/terms before cloud upload)")
        elif self.allow_kaggle_private_audio_upload:
            issues.append("allow_kaggle_private_audio_upload=true is unsupported; private-audio upload is not implemented")
        if not self.required_cohorts or len(set(self.required_cohorts)) != len(self.required_cohorts):
            issues.append("required_cohorts must be a non-empty unique list")
        elif not set(self.required_cohorts).issubset(
            {"esc50", "xeno-canto", "rwtrain", "rwtest", "other_untagged"}
        ):
            issues.append("required_cohorts contains unsupported cohort names")
        if not self.allowed_exposure_labels or not set(self.allowed_exposure_labels).issubset(
            {"documented_overlap", "possible_overlap", "unknown", "documented_disjoint"}
        ):
            issues.append("allowed_exposure_labels is empty or contains unsupported values")
        if len(set(self.allowed_exposure_labels)) != len(self.allowed_exposure_labels):
            issues.append("allowed_exposure_labels contains duplicates")
        if require_approved_checkpoints and not self.approved_pretrained_checkpoints:
            issues.append("[phase_5_pretrained_only] approved_pretrained_checkpoints must pin at least one approved checkpoint SHA-256")
        if self.approved_pretrained_checkpoints and any(
            len(str(value)) != 64 or any(ch not in "0123456789abcdefABCDEF" for ch in str(value))
            for value in self.approved_pretrained_checkpoints
        ):
            issues.append("approved_pretrained_checkpoints must contain valid SHA-256 hex digests")
        if len(set(value.lower() for value in self.approved_pretrained_checkpoints)) != len(
            self.approved_pretrained_checkpoints
        ):
            issues.append("approved_pretrained_checkpoints contains duplicate SHA-256 values")
        return issues


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise PolicyBlockedError(f"Policy file missing: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PolicyBlockedError(f"Policy file must be a YAML mapping: {path}")
    return raw


def load_training_label_policy(path: Path, require_approved: bool = True) -> tuple[TrainingLabelPolicy, str]:
    raw = _load_yaml_dict(path)
    policy = TrainingLabelPolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved:
        issues = policy.unresolved_decisions()
        if issues:
            raise PolicyBlockedError(
                f"Training label policy '{path}' is not approved / incomplete: " + "; ".join(issues)
            )
    return policy, digest


def load_cross_target_policy(path: Path, require_approved_if_enabled: bool = True) -> tuple[CrossTargetExperimentPolicy, str]:
    raw = _load_yaml_dict(path)
    policy = CrossTargetExperimentPolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved_if_enabled and policy.enabled:
        issues = policy.unresolved_decisions()
        if issues:
            raise PolicyBlockedError(
                f"Cross-target experimental policy '{path}' invalid: " + "; ".join(issues)
            )
    return policy, digest


def load_development_cv_policy(path: Path, require_approved: bool = True) -> tuple[DevelopmentCVPolicy, str]:
    raw = _load_yaml_dict(path)
    policy = DevelopmentCVPolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved:
        issues = policy.unresolved_decisions()
        if issues:
            raise PolicyBlockedError(
                f"Development CV policy '{path}' is not approved / incomplete: " + "; ".join(issues)
            )
    return policy, digest


def load_selection_policy(path: Path, require_approved: bool = True) -> tuple[SelectionPolicy, str]:
    raw = _load_yaml_dict(path)
    policy = SelectionPolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved:
        issues = policy.unresolved_decisions()
        if issues:
            raise PolicyBlockedError(
                f"Selection policy '{path}' is not approved / incomplete: " + "; ".join(issues)
            )
    return policy, digest


def load_shortcut_policy(path: Path, require_approved: bool = True) -> tuple[ShortcutPolicy, str]:
    raw = _load_yaml_dict(path)
    policy = ShortcutPolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved:
        issues = policy.unresolved_decisions()
        if issues:
            raise PolicyBlockedError(
                f"Shortcut policy '{path}' is not approved / incomplete: " + "; ".join(issues)
            )
    return policy, digest


def load_exposure_policy(
    path: Path,
    require_approved: bool = True,
    require_approved_checkpoints: bool = True,
) -> tuple[ExposurePolicy, str]:
    raw = _load_yaml_dict(path)
    policy = ExposurePolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved:
        issues = policy.unresolved_decisions(require_approved_checkpoints=require_approved_checkpoints)
        if issues:
            raise PolicyBlockedError(
                f"Exposure policy '{path}' is not approved / incomplete: " + "; ".join(issues)
            )
    return policy, digest


def derive_training_masks(
    manifest_df: pd.DataFrame,
    label_policy: TrainingLabelPolicy,
    held_out_fold: int | None = None,
    role_filter: str = "train_split",
    allow_locked_test_eval: bool = False,
    model_cohort_exposure: dict[str, str] | None = None,
    apply_training_cohort_scope: bool | None = None,
    fold_col: str = "development_fold",
) -> pd.DataFrame:
    """Build training-only {y, training_loss_mask, mask_reason} WITHOUT altering any Dataset v1 release columns.

    Independently evaluates:
    1. Recording-source provenance (`unknown_provenance_policy`) from `source_site`, `source_dataset`,
       and optional `provenance_method` — NEVER from `label_origin`.
    2. Possible cross-split recording/session overlap (`cross_split_overlap_policy`) from
       `possible_overlap_cross_split`, preserving sensitivity reporting flags.
    3. Pretrained-model archive exposure (`pretrained_exposure_policy`) strictly against the
       supplied `model_cohort_exposure` matrix keyed by `source_cohort` — NEVER from
       `possible_overlap_cross_split`.

    Expects rows joined with target_labels + split_assignments + negative_strata (see data/manifests.py).
    Set `allow_locked_test_eval=True` ONLY inside the one-shot locked-test evaluator AFTER lock acquisition.
    """
    # Never silently ignore policy switches for unimplemented supervised arms
    if role_filter not in ALLOWED_ROLE_FILTERS:
        raise ValueError(f"Unsupported role_filter={role_filter!r}; expected one of {sorted(ALLOWED_ROLE_FILTERS)}.")
    if label_policy.allow_silver_window_loss:
        raise PolicyBlockedError(
            "allow_silver_window_loss=true is not supported by derive_training_masks; "
            "requires a separately validated silver-window training path."
        )
    if label_policy.allow_human_localized_window_loss:
        raise PolicyBlockedError(
            "allow_human_localized_window_loss=true is not supported by derive_training_masks; "
            "requires a separately validated human-localized window training path."
        )
    if label_policy.allow_cross_target_negatives:
        raise PolicyBlockedError(
            "allow_cross_target_negatives=true is not supported by derive_training_masks; "
            "requires a separately validated isolated cross-target experimental path."
        )
    if set(label_policy.allowed_formal_use_statuses) != {"permitted"}:
        raise PolicyBlockedError(
            f"Only formal_use_status=='permitted' may enter training; got {label_policy.allowed_formal_use_statuses!r}."
        )
    if not label_policy.negatives.preserve_release_loss_mask:
        raise PolicyBlockedError("negatives.preserve_release_loss_mask must remain true.")
    if label_policy.incomplete_screen_policy not in ALLOWED_INCOMPLETE_SCREEN_POLICIES:
        raise PolicyBlockedError(
            f"Unsupported incomplete_screen_policy={label_policy.incomplete_screen_policy!r}."
        )
    if label_policy.cross_split_overlap_policy not in ALLOWED_CROSS_SPLIT_OVERLAP_POLICIES:
        raise PolicyBlockedError(
            f"Unsupported cross_split_overlap_policy={label_policy.cross_split_overlap_policy!r}."
        )
    if label_policy.pretrained_exposure_policy not in ALLOWED_PRETRAINED_EXPOSURE_POLICIES:
        raise PolicyBlockedError(
            f"Unsupported pretrained_exposure_policy={label_policy.pretrained_exposure_policy!r}."
        )
    if label_policy.unknown_provenance_policy not in ALLOWED_UNKNOWN_PROVENANCE_POLICIES:
        raise PolicyBlockedError(
            f"Unsupported unknown_provenance_policy={label_policy.unknown_provenance_policy!r}."
        )
    if label_policy.balancing_strategy not in ALLOWED_BALANCING_STRATEGIES:
        raise PolicyBlockedError(
            f"Unsupported balancing_strategy={label_policy.balancing_strategy!r}."
        )

    has_provenance_cols = {"source_site", "source_dataset"}.issubset(manifest_df.columns)
    if label_policy.unknown_provenance_policy == "exclude" and not has_provenance_cols:
        raise PolicyBlockedError(
            "unknown_provenance_policy='exclude' requires actual recording-source provenance columns "
            "('source_site', 'source_dataset'); refusing to substitute 'label_origin'."
        )

    pt_exp_policy = str(label_policy.pretrained_exposure_policy)
    if pt_exp_policy in {"exclude_documented_overlap", "exclude_non_disjoint"} and model_cohort_exposure is None:
        raise PolicyBlockedError(
            f"pretrained_exposure_policy={pt_exp_policy!r} requires an explicit model_cohort_exposure matrix; "
            "refusing to substitute 'possible_overlap_cross_split'."
        )

    cohort_scope = label_policy.training_cohort_scope
    if cohort_scope is not None and cohort_scope not in ALLOWED_TRAINING_COHORT_SCOPES:
        raise PolicyBlockedError(
            f"Unsupported training_cohort_scope={cohort_scope!r} (allowed={sorted(ALLOWED_TRAINING_COHORT_SCOPES)})."
        )
    # Default: enforce training_cohort_scope strictly for training/fold-split masks,
    # while keeping cross-source cohorts available for `eval_only` diagnostics unless requested.
    enforce_cohort_scope = (
        bool(apply_training_cohort_scope)
        if apply_training_cohort_scope is not None
        else (role_filter != "eval_only")
    )
    if enforce_cohort_scope and cohort_scope == "xeno_canto_only":
        if "source_cohort" not in manifest_df.columns and not {"source_site", "source_dataset"}.issubset(manifest_df.columns):
            raise PolicyBlockedError(
                "training_cohort_scope='xeno_canto_only' requires 'source_cohort' or ('source_site', 'source_dataset')."
            )
    if fold_col not in manifest_df.columns:
        raise PolicyBlockedError(f"derive_training_masks missing requested fold_col '{fold_col}'.")

    df = manifest_df.copy()
    allowed_roles = set(label_policy.allowed_development_roles) - set(label_policy.forbidden_roles)
    allowed_origins = set(label_policy.positives.allowed_label_origins)
    allowed_strengths = set(label_policy.positives.allowed_label_strengths)
    allowed_strata = set(label_policy.negatives.allowed_negative_strata)
    exclude_cross_split_overlap = label_policy.cross_split_overlap_policy == "exclude"
    exclude_unknown_prov = label_policy.unknown_provenance_policy == "exclude"
    exclude_incomplete_screen = label_policy.incomplete_screen_policy == "exclude"

    from biocase_training.cohorts.exposure import derive_source_cohort

    y_vals: list[float] = []
    masks: list[float] = []
    reasons: list[str] = []
    weights: list[float] = []
    unknown_prov_flags: list[bool] = []
    cross_split_flags: list[bool] = []
    exposure_statuses: list[str] = []

    for r in df.itertuples(index=False):
        role = str(r.split_role)
        fu = str(r.formal_use_status)
        fold = int(getattr(r, fold_col))
        tid = str(r.target_id)
        pos_state = str(r.target_state)
        bag_state = str(r.bag_state)
        rel_loss_mask = int(r.release_loss_mask)
        origin = str(r.label_origin)
        strength = str(r.label_strength)
        conflict = bool(getattr(r, "provenance_conflict_flag", False)) or bool(
            getattr(r, "has_cross_class_conflict", False)
        )
        screen_ok = bool(r.contamination_screen_complete)
        cneg = bool(r.clean_negative_eligible)
        stratum = str(r.negative_stratum)
        concordance = str(getattr(r, "concordance_state", ""))
        cross_split_ov = bool(getattr(r, "possible_overlap_cross_split", False))

        # 1. Recording-source provenance (independent of label_origin!)
        if has_provenance_cols:
            is_unknown_prov = is_unknown_recording_provenance(
                getattr(r, "source_site", None),
                getattr(r, "source_dataset", None),
                provenance_method=getattr(r, "provenance_method", None),
                source_id_verification_status=getattr(r, "source_id_verification_status", None),
            )
        else:
            is_unknown_prov = True

        # 2. Pretrained-model archive exposure (independent of possible_overlap_cross_split!)
        raw_cohort = getattr(r, "source_cohort", None)
        cohort_val = (
            str(raw_cohort).strip().lower()
            if raw_cohort is not None and not pd.isna(raw_cohort) and str(raw_cohort).strip()
            else derive_source_cohort(
                getattr(r, "source_site", None),
                getattr(r, "source_dataset", None),
                getattr(r, "raw_source_tag", None),
            )
        )
        if model_cohort_exposure is not None:
            exp_status = str(model_cohort_exposure.get(cohort_val, "unknown")).strip().lower()
        elif pt_exp_policy == "not_applicable_task_trained":
            exp_status = "not_applicable_task_trained"
        else:
            exp_status = "not_evaluated_no_model_matrix"

        unknown_prov_flags.append(is_unknown_prov)
        cross_split_flags.append(cross_split_ov)
        exposure_statuses.append(exp_status)

        # Hard protections: locked_test/excluded and non-permitted NEVER enter training loss
        if role == "excluded" or (role == "locked_test" and not allow_locked_test_eval) or (
            role in label_policy.forbidden_roles and not (role == "locked_test" and allow_locked_test_eval)
        ):
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append(f"blocked_role_{role}")
            continue
        if fu != "permitted":
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append(f"blocked_formal_use_{fu}")
            continue
        if role_filter != "eval_only" and role not in allowed_roles:
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append(f"role_not_in_policy_{role}")
            continue
        if held_out_fold is not None:
            if role_filter == "train_split" and fold == held_out_fold:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"held_out_fold_{held_out_fold}")
                continue
            if role_filter == "val_split" and fold != held_out_fold:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"not_held_out_fold_{held_out_fold}")
                continue
        if exclude_incomplete_screen and not screen_ok:
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append("screen_incomplete")
            continue
        if exclude_cross_split_overlap and cross_split_ov:
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append("excluded_possible_overlap_cross_split")
            continue
        if exclude_unknown_prov and is_unknown_prov:
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append("excluded_unknown_provenance")
            continue
        if enforce_cohort_scope and cohort_scope == "xeno_canto_only" and cohort_val != "xeno-canto":
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append("excluded_by_training_cohort_scope_non_xc")
            continue
        if model_cohort_exposure is not None:
            if pt_exp_policy == "exclude_documented_overlap" and exp_status == "documented_overlap":
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append("excluded_pretrained_documented_overlap")
                continue
            if pt_exp_policy == "exclude_non_disjoint" and exp_status != "documented_disjoint":
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"excluded_pretrained_{exp_status}")
                continue

        tw = label_policy.per_target_loss_weights.get(tid)
        t_weight = float(tw) if tw is not None else 1.0

        # Positive branch
        if pos_state == label_policy.positives.required_state:
            if label_policy.positives.exclude_label_conflicts and conflict:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append("excluded_label_conflict")
            elif (
                label_policy.positives.required_release_loss_mask is not None
                and rel_loss_mask != label_policy.positives.required_release_loss_mask
            ):
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"release_loss_mask_{rel_loss_mask}")
            elif allowed_origins and origin not in allowed_origins:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"origin_disallowed_{origin}")
            elif allowed_strengths and strength not in allowed_strengths:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"strength_disallowed_{strength}")
            elif label_policy.positives.exclude_unsupported_weak_positives and concordance.startswith(
                "unsupported_weak_positive"
            ):
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append("excluded_unsupported_weak_positive")
            else:
                y_vals.append(1.0)
                masks.append(1.0)
                weights.append(t_weight)
                reasons.append("eligible_positive")
            continue

        # Clean negative branch (Stage 9 authoritative; NEVER weak_negative_eligible alone!)
        if pos_state == "0" and bag_state == label_policy.negatives.required_bag_state:
            if not label_policy.negatives.authorize_downstream_training_mask_override:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append("negative_override_not_authorized")
            elif label_policy.negatives.require_clean_negative_eligible and not cneg:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"not_clean_negative_{stratum}")
            elif label_policy.negatives.require_contamination_screen_complete and not screen_ok:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append("screen_incomplete")
            elif allowed_strata and stratum not in allowed_strata:
                y_vals.append(float("nan"))
                masks.append(0.0)
                weights.append(0.0)
                reasons.append(f"stratum_disallowed_{stratum}")
            else:
                y_vals.append(0.0)
                masks.append(1.0)
                weights.append(t_weight)
                reasons.append(f"eligible_clean_negative_{stratum}")
            continue

        # Everything else (including unknown) is strictly masked out (NEVER converted to 0!)
        y_vals.append(float("nan"))
        masks.append(0.0)
        weights.append(0.0)
        reasons.append(f"masked_{pos_state}")

    df["training_y"] = y_vals
    df["training_loss_mask"] = masks
    df["training_target_weight"] = weights
    df["training_mask_reason"] = reasons
    df["is_unknown_provenance"] = unknown_prov_flags
    df["cross_split_overlap_flagged"] = cross_split_flags
    df["pretrained_exposure_status"] = exposure_statuses
    return df


def build_policy_decision_report(
    policy_dir: Path,
    expected_release_id: str | None = None,
    expected_schema_version: str | None = None,
) -> tuple[dict[str, Any], str]:
    """Audit all governance policies in configs/training/ and report both Phase 4 and Phase 5 readiness."""
    checks: list[tuple[str, str, Any]] = [
        ("training_label_policy.yaml", "training_label_policy", lambda p: load_training_label_policy(p, False)),
        ("cross_target_experiment_policy.yaml", "cross_target_experiment_policy", lambda p: load_cross_target_policy(p, False)),
        ("development_cv_policy.yaml", "development_cv_policy", lambda p: load_development_cv_policy(p, False)),
        ("selection_policy.yaml", "selection_policy", lambda p: load_selection_policy(p, False)),
        ("shortcut_policy.yaml", "shortcut_policy", lambda p: load_shortcut_policy(p, False)),
        ("exposure_policy.yaml", "exposure_policy", lambda p: load_exposure_policy(p, False)),
    ]
    summary: dict[str, Any] = {
        "all_required_approved": True,
        "phase_4_policies_approved": True,
        "phase_5_policies_approved": True,
        "cross_policy_issues": [],
        "policies": {},
    }
    loaded_objs: dict[str, Any] = {}
    lines = [
        "# BioCASE Model-Training Policy & Owner Decision Audit",
        "",
        "| Policy | Exists | Owner Approved | Unresolved (All) | Unresolved (Phase 4) | SHA-256 (prefix) |",
        "|---|---|---|---:|---:|---|",
    ]
    for fname, key, loader in checks:
        p = policy_dir / fname
        if not p.exists():
            summary["policies"][key] = {
                "exists": False,
                "owner_approved": False,
                "unresolved": ["file_missing"],
                "unresolved_phase_4": ["file_missing"],
            }
            if key != "cross_target_experiment_policy":
                summary["all_required_approved"] = False
                summary["phase_4_policies_approved"] = False
                summary["phase_5_policies_approved"] = False
            lines.append(f"| `{fname}` | `False` | `False` | `file_missing` | `file_missing` | `-` |")
            continue
        pol, digest = loader(p)
        loaded_objs[key] = pol
        unresolved = pol.unresolved_decisions()
        unresolved_p4 = (
            pol.unresolved_decisions(require_approved_checkpoints=False)
            if key == "exposure_policy"
            else list(unresolved)
        )
        approved = bool(pol.metadata.owner_approved)
        is_ct_enabled = key == "cross_target_experiment_policy" and bool(pol.enabled)
        if key != "cross_target_experiment_policy":
            if not approved or unresolved:
                summary["all_required_approved"] = False
                summary["phase_5_policies_approved"] = False
            if not approved or unresolved_p4:
                summary["phase_4_policies_approved"] = False
        if is_ct_enabled and (not approved or unresolved):
            summary["all_required_approved"] = False
            summary["phase_4_policies_approved"] = False
            summary["phase_5_policies_approved"] = False
        summary["policies"][key] = {
            "exists": True,
            "owner_approved": approved,
            "enabled": bool(pol.enabled) if key == "cross_target_experiment_policy" else True,
            "sha256": digest,
            "unresolved": unresolved,
            "unresolved_phase_4": unresolved_p4,
        }
        lines.append(f"| `{fname}` | `True` | `{approved}` | {len(unresolved)} | {len(unresolved_p4)} | `{digest[:12]}` |")

    # Cross-policy consistency checks
    cp_issues: list[str] = []
    lp = loaded_objs.get("training_label_policy")
    ctp = loaded_objs.get("cross_target_experiment_policy")
    selp = loaded_objs.get("selection_policy")
    shp = loaded_objs.get("shortcut_policy")
    if lp is not None and lp.allow_cross_target_negatives:
        if ctp is None or not ctp.enabled:
            cp_issues.append("training_label_policy.allow_cross_target_negatives=true requires enabled & approved cross_target_experiment_policy.yaml")
        elif ctp.unresolved_decisions():
            cp_issues.append("cross_target_experiment_policy.yaml is enabled but incomplete/unapproved")
    if selp is not None and shp is not None:
        m1 = selp.shortcut_gate.practical_delta_macro_ap
        m2 = shp.practical_delta_macro_ap
        if m1 is not None and m2 is not None and abs(float(m1) - float(m2)) > 1e-9:
            cp_issues.append(f"practical_delta_macro_ap mismatch: selection_policy={m1} vs shortcut_policy={m2}")
    cvp = loaded_objs.get("development_cv_policy")
    if selp is not None and cvp is not None and selp.development_protocol and cvp.protocol:
        if selp.development_protocol != cvp.protocol:
            cp_issues.append(
                f"development_protocol mismatch: selection_policy={selp.development_protocol!r} "
                f"vs development_cv_policy={cvp.protocol!r}"
            )
    if selp is not None and cvp is not None:
        if selp.bootstrap.cluster_key != cvp.group_key:
            cp_issues.append(
                f"cluster_key/group_key mismatch: selection_policy.bootstrap.cluster_key={selp.bootstrap.cluster_key!r} "
                f"vs development_cv_policy.group_key={cvp.group_key!r}"
            )
        if selp.grouping_overlay_version and selp.grouping_overlay_version != cvp.grouping_overlay_version:
            cp_issues.append(
                f"grouping_overlay_version mismatch: selection_policy={selp.grouping_overlay_version!r} "
                f"vs development_cv_policy={cvp.grouping_overlay_version!r}"
            )
        if cvp.uses_grouping_overlay():
            if selp.grouping_overlay_version != cvp.grouping_overlay_version:
                cp_issues.append(
                    f"grouping overlay active on development_cv_policy ({cvp.grouping_overlay_version!r}) "
                    f"but selection_policy.grouping_overlay_version={selp.grouping_overlay_version!r}"
                )
            if selp.primary_metric != "within_xc_macro_average_precision":
                cp_issues.append(
                    "grouping overlay v2 policy requires selection_policy.primary_metric='within_xc_macro_average_precision'"
                )
            if selp.threshold_source != "xeno-canto_oof_only":
                cp_issues.append(
                    "grouping overlay v2 policy requires selection_policy.threshold_source='xeno-canto_oof_only'"
                )
            if selp.pooled_is_headline_metric is not False:
                cp_issues.append(
                    "grouping overlay v2 policy requires selection_policy.pooled_is_headline_metric=false"
                )
            if selp.shortcut_gate.baseline == "metadata_plus_duration":
                cp_issues.append(
                    "grouping overlay v2 policy requires an XC-only selection_policy.shortcut_gate.baseline"
                )
            if not cvp.v1_locked_test_contaminated:
                cp_issues.append(
                    "grouping overlay v2 policy should explicitly record development_cv_policy.v1_locked_test_contaminated=true"
                )
        elif selp.primary_metric == "within_xc_macro_average_precision":
            cp_issues.append(
                "within_xc_macro_average_precision requires development_cv_policy configured with grouping overlay v2"
            )
    release_ids = {
        k: v.metadata.source_release_id
        for k, v in loaded_objs.items()
        if k != "cross_target_experiment_policy" and v.metadata.source_release_id
    }
    if len(set(release_ids.values())) > 1:
        cp_issues.append(f"source_release_id mismatch across policies: {release_ids}")
    if expected_release_id:
        for k, rid in release_ids.items():
            if str(rid) != str(expected_release_id):
                cp_issues.append(
                    f"policy '{k}' source_release_id={rid!r} does not match current Dataset v1 release {expected_release_id!r}"
                )
    if expected_schema_version:
        for k, v in loaded_objs.items():
            if k == "cross_target_experiment_policy" and not v.enabled:
                continue
            sv = v.metadata.dataset_schema_version
            if sv and str(sv) != str(expected_schema_version):
                cp_issues.append(
                    f"policy '{k}' dataset_schema_version={sv!r} does not match current Dataset v1 schema {expected_schema_version!r}"
                )
    if cp_issues:
        summary["all_required_approved"] = False
        summary["phase_4_policies_approved"] = False
        summary["phase_5_policies_approved"] = False
        summary["cross_policy_issues"] = cp_issues
    if lp is not None and lp.pretrained_exposure_policy == "not_applicable_task_trained":
        summary["phase_5_policies_approved"] = False
        summary.setdefault("phase_5_only_notes", []).append(
            "training_label_policy.pretrained_exposure_policy='not_applicable_task_trained' blocks Phase 5 pretrained benchmarks until an exposure-aware policy is approved."
        )

    lines.extend(["", "## Unresolved Owner Decisions", ""])
    any_open = False
    for key, info in summary["policies"].items():
        if info["unresolved"]:
            any_open = True
            lines.append(f"### `{key}`")
            for u in info["unresolved"]:
                lines.append(f"- {u}")
            lines.append("")
    if cp_issues:
        any_open = True
        lines.append("### `cross_policy_consistency`")
        for u in cp_issues:
            lines.append(f"- {u}")
        lines.append("")
    if summary.get("phase_5_only_notes"):
        lines.append("### `phase_5_pretrained_benchmark_notes`")
        for n in summary["phase_5_only_notes"]:
            lines.append(f"- {n}")
        lines.append("")
    if not any_open:
        lines.append("All required policy decisions are approved and populated.")
    return summary, "\n".join(lines) + "\n"
