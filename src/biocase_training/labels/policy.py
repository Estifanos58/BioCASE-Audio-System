"""Phase 2: Fail-closed policy/config loaders, validators, training-only mask builder, and decision audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field

from biocase_training.registry.run_registry import sha256_file

DEFAULT_TARGETS = ("red_billed_quelea", "village_weaver", "common_bulbul")


class PolicyBlockedError(RuntimeError):
    """Raised when a required policy is missing, invalid, unset, or not owner-approved."""


class PolicyMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")

    version: str | None = None
    owner_approved: bool = False
    approved_by: str | None = None
    approval_date: str | None = None
    rationale: str | None = None
    source_release_id: str | None = None
    dataset_schema_version: str | None = None


class PositiveLabelRule(BaseModel):
    model_config = ConfigDict(extra="allow")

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
    model_config = ConfigDict(extra="allow")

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
    model_config = ConfigDict(extra="allow")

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
    possible_overlap_exposure_policy: str | None = None
    unknown_provenance_policy: str | None = None
    allow_cross_target_negatives: bool = False
    cross_target_policy_path: str | None = None
    allow_silver_window_loss: bool = False
    allow_human_localized_window_loss: bool = False

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = []
        if not self.metadata.version:
            issues.append("metadata.version is unset")
        if not self.metadata.owner_approved:
            issues.append("metadata.owner_approved is false")
        if not self.metadata.approved_by:
            issues.append("metadata.approved_by is unset")
        if not self.metadata.approval_date:
            issues.append("metadata.approval_date is unset")
        if not self.metadata.source_release_id:
            issues.append("metadata.source_release_id is unset")
        if not self.allowed_development_roles:
            issues.append("allowed_development_roles is empty")
        if "locked_test" in self.allowed_development_roles or "excluded" in self.allowed_development_roles:
            issues.append("locked_test/excluded MUST NOT appear in allowed_development_roles")
        if self.positives.join_column != "entity_id":
            issues.append("positives.join_column must be 'entity_id' per Dataset v1 Stage 5a schema")
        if not self.positives.allowed_label_origins:
            issues.append("positives.allowed_label_origins is empty")
        if not self.negatives.allowed_negative_strata:
            issues.append("negatives.allowed_negative_strata is empty")
        if not self.negatives.require_clean_negative_eligible:
            issues.append("negatives.require_clean_negative_eligible must be true for the primary clean-negative arm")
        if not self.negatives.authorize_downstream_training_mask_override:
            issues.append("negatives.authorize_downstream_training_mask_override is false (Stage 5a sets loss_mask=0)")
        if not self.incomplete_screen_policy:
            issues.append("incomplete_screen_policy is unset")
        if not self.possible_overlap_exposure_policy:
            issues.append("possible_overlap_exposure_policy is unset")
        if not self.unknown_provenance_policy:
            issues.append("unknown_provenance_policy is unset")
        if self.balancing_strategy is None:
            issues.append("balancing_strategy is unset")
        for t in self.target_ids:
            if self.per_target_loss_weights.get(t) is None:
                issues.append(f"per_target_loss_weights.{t} is unset")
        if self.allow_cross_target_negatives and not self.cross_target_policy_path:
            issues.append("allow_cross_target_negatives=true requires separate cross_target_policy_path")
        return issues


class CrossTargetExperimentPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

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
        issues: list[str] = []
        if not self.metadata.owner_approved:
            issues.append("cross_target_experiment_policy.metadata.owner_approved is false")
        if not self.metadata.version:
            issues.append("cross_target_experiment_policy.metadata.version is unset")
        if not self.separate_from_primary_arm:
            issues.append("cross_target_experiment_policy.separate_from_primary_arm must be true")
        if not self.never_modify_locked_test_labels:
            issues.append("cross_target_experiment_policy.never_modify_locked_test_labels must be true")
        return issues


class DevelopmentCVPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    protocol: str | None = None  # "option_a_five_fold_combined_train_validation" | "option_b_train_only_fixed_val"
    use_frozen_stage6_folds: bool = True
    group_key: str = "split_group_id"
    validation_role_is_untouched_holdout: bool | None = None
    allow_validation_role_in_augmentation_pool: bool = False
    fold_specific_augmentation_required: bool = True
    minimum_positive_groups_per_target_fold: int | None = None
    minimum_negative_groups_per_target_fold: int | None = None
    minimum_positive_hours_per_target_fold: float | None = None
    minimum_negative_hours_per_target_fold: float | None = None

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = []
        if not self.metadata.version:
            issues.append("metadata.version is unset")
        if not self.metadata.owner_approved:
            issues.append("metadata.owner_approved is false")
        if self.protocol not in (
            "option_a_five_fold_combined_train_validation",
            "option_b_train_only_fixed_val",
        ):
            issues.append("protocol must be set to Option A or Option B")
        if not self.use_frozen_stage6_folds:
            issues.append("use_frozen_stage6_folds must be true (do not reshuffle Dataset v1)")
        if self.protocol == "option_a_five_fold_combined_train_validation" and self.validation_role_is_untouched_holdout is not False:
            issues.append("Option A requires explicitly acknowledging validation_role_is_untouched_holdout=false")
        if self.minimum_positive_groups_per_target_fold is None:
            issues.append("minimum_positive_groups_per_target_fold is unset")
        if self.minimum_negative_groups_per_target_fold is None:
            issues.append("minimum_negative_groups_per_target_fold is unset")
        return issues


class BootstrapConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    cluster_key: str = "split_group_id"
    confidence_level: float = 0.95
    replicates: int = 1000
    seed: int = 202604


class ShortcutGateConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    baseline: str = "metadata_plus_duration"
    practical_delta_macro_ap: float | None = None
    require_paired_ci_lower_bound_above_margin: bool = True


class MinimumSupportConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    per_target_per_fold_positive_groups: int | None = None
    per_target_per_fold_negative_groups: int | None = None
    per_target_per_cohort_both_classes: int | None = None


class SelectionPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    metadata: PolicyMetadata = Field(default_factory=PolicyMetadata)
    development_protocol: str | None = None
    primary_metric: str = "macro_average_precision"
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
        issues: list[str] = []
        if not self.metadata.version:
            issues.append("metadata.version is unset")
        if not self.metadata.owner_approved:
            issues.append("metadata.owner_approved is false")
        if not self.development_protocol:
            issues.append("development_protocol is unset")
        if self.shortcut_gate.practical_delta_macro_ap is None:
            issues.append("shortcut_gate.practical_delta_macro_ap is unset (must be set after Phase 1.5)")
        if self.minimum_support.per_target_per_fold_positive_groups is None:
            issues.append("minimum_support.per_target_per_fold_positive_groups is unset")
        if self.minimum_support.per_target_per_fold_negative_groups is None:
            issues.append("minimum_support.per_target_per_fold_negative_groups is unset")
        if self.minimum_support.per_target_per_cohort_both_classes is None:
            issues.append("minimum_support.per_target_per_cohort_both_classes is unset")
        if self.finalist_seeds is None:
            issues.append("finalist_seeds is unset")
        if not self.threshold_method:
            issues.append("threshold_method is unset")
        if not self.calibration_method:
            issues.append("calibration_method is unset")
        if not self.locked_test_one_final_report_only_event:
            issues.append("locked_test_one_final_report_only_event must be true")
        return issues


class ShortcutPolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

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
        issues: list[str] = []
        if not self.metadata.owner_approved:
            issues.append("metadata.owner_approved is false")
        if self.practical_delta_macro_ap is None:
            issues.append("practical_delta_macro_ap is unset")
        if not self.disqualifying_outcomes:
            issues.append("disqualifying_outcomes is empty")
        return issues


class ExposurePolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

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

    def unresolved_decisions(self) -> list[str]:
        issues: list[str] = []
        if not self.metadata.owner_approved:
            issues.append("metadata.owner_approved is false")
        if self.allow_kaggle_private_audio_upload is None:
            issues.append("allow_kaggle_private_audio_upload is unset (verify license/terms before cloud upload)")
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


def load_exposure_policy(path: Path, require_approved: bool = True) -> tuple[ExposurePolicy, str]:
    raw = _load_yaml_dict(path)
    policy = ExposurePolicy.model_validate(raw)
    digest = sha256_file(path)
    if require_approved:
        issues = policy.unresolved_decisions()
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
) -> pd.DataFrame:
    """Build training-only {y, training_loss_mask, mask_reason} WITHOUT altering any Dataset v1 release columns.

    Expects rows joined with target_labels + split_assignments + negative_strata (see data/manifests.py).
    """
    df = manifest_df.copy()
    allowed_fu = set(label_policy.allowed_formal_use_statuses)
    allowed_roles = set(label_policy.allowed_development_roles) - set(label_policy.forbidden_roles)
    allowed_origins = set(label_policy.positives.allowed_label_origins)
    allowed_strengths = set(label_policy.positives.allowed_label_strengths)
    allowed_strata = set(label_policy.negatives.allowed_negative_strata)

    y_vals: list[float] = []
    masks: list[float] = []
    reasons: list[str] = []
    weights: list[float] = []

    for r in df.itertuples(index=False):
        role = str(r.split_role)
        fu = str(r.formal_use_status)
        fold = int(r.development_fold)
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

        # Hard protections: locked_test/excluded and non-permitted NEVER enter training loss
        if role in label_policy.forbidden_roles or role == "locked_test" or role == "excluded":
            y_vals.append(float("nan"))
            masks.append(0.0)
            weights.append(0.0)
            reasons.append(f"blocked_role_{role}")
            continue
        if fu not in allowed_fu:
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
    return df


def build_policy_decision_report(policy_dir: Path) -> tuple[dict[str, Any], str]:
    """Audit all governance policies in configs/training/ and list every unset/unapproved owner decision."""
    checks: list[tuple[str, str, Any]] = [
        ("training_label_policy.yaml", "training_label_policy", lambda p: load_training_label_policy(p, False)),
        ("cross_target_experiment_policy.yaml", "cross_target_experiment_policy", lambda p: load_cross_target_policy(p, False)),
        ("development_cv_policy.yaml", "development_cv_policy", lambda p: load_development_cv_policy(p, False)),
        ("selection_policy.yaml", "selection_policy", lambda p: load_selection_policy(p, False)),
        ("shortcut_policy.yaml", "shortcut_policy", lambda p: load_shortcut_policy(p, False)),
        ("exposure_policy.yaml", "exposure_policy", lambda p: load_exposure_policy(p, False)),
    ]
    summary: dict[str, Any] = {"all_required_approved": True, "policies": {}}
    lines = [
        "# BioCASE Model-Training Policy & Owner Decision Audit",
        "",
        "| Policy | Exists | Owner Approved | Unresolved Items | SHA-256 (prefix) |",
        "|---|---|---|---|---|",
    ]
    for fname, key, loader in checks:
        p = policy_dir / fname
        if not p.exists():
            summary["policies"][key] = {"exists": False, "owner_approved": False, "unresolved": ["file_missing"]}
            if key != "cross_target_experiment_policy":
                summary["all_required_approved"] = False
            lines.append(f"| `{fname}` | `False` | `False` | `file_missing` | `-` |")
            continue
        pol, digest = loader(p)
        unresolved = pol.unresolved_decisions()
        approved = bool(pol.metadata.owner_approved)
        if key != "cross_target_experiment_policy" and (not approved or unresolved):
            summary["all_required_approved"] = False
        summary["policies"][key] = {
            "exists": True,
            "owner_approved": approved,
            "sha256": digest,
            "unresolved": unresolved,
        }
        lines.append(f"| `{fname}` | `True` | `{approved}` | {len(unresolved)} | `{digest[:12]}` |")

    lines.extend(["", "## Unresolved Owner Decisions", ""])
    any_open = False
    for key, info in summary["policies"].items():
        if info["unresolved"]:
            any_open = True
            lines.append(f"### `{key}`")
            for u in info["unresolved"]:
                lines.append(f"- {u}")
            lines.append("")
    if not any_open:
        lines.append("All required policy decisions are approved and populated.")
    return summary, "\n".join(lines) + "\n"
