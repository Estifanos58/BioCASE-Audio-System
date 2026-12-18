"""Configuration schema and loader for BioCASE Dataset v1."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    primary_root: str
    output_root: str
    source_roots_read_only: bool = True
    allowed_additional_roots: list[str] = Field(default_factory=list)
    traverse_external_symlinks: bool = False
    external_provenance_manifest: str | None = None
    localized_annotations_manifest: str | None = None


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    structure: str
    folder_category_is_recording_level_evidence: bool = True
    folder_category_equals_download_site: bool = False
    infer_source_from_technical_metadata: bool = False
    unknown_source_policy: str = "preserve_unknown_and_record_evidence"


class CompilationLicensePolicy(BaseModel):
    model_config = ConfigDict(extra="allow")

    source_site: str
    source_dataset: str
    compilation_license: str
    attribution: str
    unresolved_clip_formal_use_status: str = "pending"


class FormalUseConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    status_enum: list[str]
    allowed_statuses_for_formal_splits: list[str]
    default_unverified_source_status: str = "unknown"
    group_requires_all_members_permitted: bool = True
    source_license_and_attribution_required: bool = True
    require_individual_clip_license_for_compilations: bool = True
    esc50_policy: CompilationLicensePolicy = Field(
        default_factory=lambda: CompilationLicensePolicy(
            source_site="github_karolpiczak_esc50",
            source_dataset="ESC-50",
            compilation_license="CC BY-NC 3.0 (ESC-50 dataset compilation)",
            attribution="Karol J. Piczak / ESC-50 contributors (https://github.com/karolpiczak/ESC-50)",
            unresolved_clip_formal_use_status="pending",
        )
    )

    @model_validator(mode="after")
    def _validate_statuses(self) -> "FormalUseConfig":
        allowed = set(self.status_enum)
        if self.default_unverified_source_status not in allowed:
            raise ValueError(
                f"default_unverified_source_status '{self.default_unverified_source_status}' not in status_enum {self.status_enum}"
            )
        if self.default_unverified_source_status in set(self.allowed_statuses_for_formal_splits):
            raise ValueError("default_unverified_source_status cannot be in allowed_statuses_for_formal_splits.")
        if self.esc50_policy.unresolved_clip_formal_use_status not in allowed:
            raise ValueError(
                f"esc50_policy.unresolved_clip_formal_use_status '{self.esc50_policy.unresolved_clip_formal_use_status}' "
                f"not in status_enum {self.status_enum}"
            )
        if self.esc50_policy.unresolved_clip_formal_use_status in set(self.allowed_statuses_for_formal_splits):
            raise ValueError("Compilation unresolved clip status cannot imply formal split permission.")
        return self


class IdentityConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    root_id: str | None = None
    primary_file_key: str = "instance_id"
    content_identity: str = "content_id"
    decoded_audio_identity: str = "audio_content_id"
    relative_path_format: Literal["posix"] = "posix"


class DecoderConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    engine: str = "ffmpeg"
    version: str | None = None
    timeout_s: float | None = None


class ResamplerConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    engine: str = "soxr"
    quality: str = "VHQ"
    passband_fraction_of_nyquist: float = 0.91
    derive_each_rate_directly_from_original_decode: bool = True
    apply_consistent_filter_path_to_all_sources: bool = True
    target_rates_hz: list[int] = Field(default_factory=lambda: [32000, 16000])


class ChannelsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    canonical: int = 1
    pcm_format: str = "signed_int16"
    downmix_policy: str = "diagnose_stereo_then_select_safe_channel_or_downmix"
    antiphase_correlation_threshold: float = -0.5
    dead_channel_max_dbfs: float = -80.0
    active_channel_min_dbfs: float = -60.0
    imbalance_select_db: float = 12.0
    unusable_rms_dbfs_threshold: float = -90.0


class SignalHealthConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    chunk_frames: int = 32768
    fft_size: int = 2048
    clipping_amplitude_threshold: float = 0.999
    near_silence_amplitude_threshold: float = 1e-4
    exact_duration_tolerance_s: float = 0.05
    lossy_truncation_min_diff_s: float = 0.15
    lossy_truncation_rel_diff: float = 0.03


class DuplicateAnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    sample_rate_hz: int = 16000
    channels: int = 1
    representation: str = "original_decode_resampled_to_16k_mono_soxr_vhq"
    fingerprint_method: str = "audfprint_landmark_constellation"
    fingerprint_min_score: float = 0.35
    confirmation_min_corr: float = 0.80
    fingerprint_thresholds: dict[str, Any] | None = None
    minimum_clip_duration_s: float | None = 0.5
    auto_near_duplicate_hard_links: bool = False


class ActivityConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    frame_length_ms: int = 25
    hop_length_ms: int = 10
    analysis_band_hz: list[int] = Field(default_factory=lambda: [1000, 8000])
    noise_floor_method: str = "20th_percentile_valid_frame_log_energy_per_recording"
    tier_thresholds_db_above_noise_floor: dict[str, float] = Field(
        default_factory=lambda: {
            "low_min": 3.0,
            "low_max_exclusive": 6.0,
            "medium_min": 6.0,
            "medium_max_exclusive": 12.0,
            "high_min": 12.0,
        }
    )
    below_low_tier: str = "inactive_or_uncertain"
    tier_use: str = "secondary_reporting_strata_only"


class ProcessingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    resampler: ResamplerConfig = Field(default_factory=ResamplerConfig)
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    signal_health: SignalHealthConfig = Field(default_factory=SignalHealthConfig)
    duplicate_analysis: DuplicateAnalysisConfig = Field(default_factory=DuplicateAnalysisConfig)
    activity: ActivityConfig = Field(default_factory=ActivityConfig)


class BirdNETConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled_only_if_model_contract_verified: bool = True
    model: str = "BirdNET-Analyzer"
    version: str = "2.4.0"
    input_sample_rate_hz: int = 48000
    input_channels: int = 1
    window_length_s: float = 3.0
    overlap_s: float = 0.0
    min_segment_s: float = 1.0
    source_representation: str = "direct_original_decode_resampled_to_verified_input"
    min_confidence_flag_threshold: float = 0.05
    flag_meaning: str = "possible_target_contamination_only_not_label_truth"
    potential_training_archive_sources: list[str] = Field(
        default_factory=lambda: [
            "xeno-canto",
            "macaulay_library",
            "inaturalist",
            "freesound",
            "github_karolpiczak_esc50",
        ]
    )
    known_disjoint_sources: list[str] = Field(default_factory=list)
    may_change_split_assignments: bool = False
    may_select_evaluation_windows: bool = False
    skipped_stage_makes_contamination_screen_incomplete: bool = True


class RwandanModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = False
    model: str = "FarmMonitoring_2024_Cloned"
    version: str = "v9_float32"
    runner_path: str | None = None
    external_predictions_path: str | None = None
    input_sample_rate_hz: int = 32000
    input_channels: int = 1
    window_length_s: float = 1.5
    min_confidence_flag_threshold: float = 0.05
    strong_confidence_threshold: float = 0.50
    allow_contamination_exclusion: bool = False
    may_change_split_assignments: bool = False
    may_select_evaluation_windows: bool = False


class ComponentGuardConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    max_fraction_of_any_target_class: float = 0.05
    max_instances_overall: int = 50
    apply_to_hard_and_session_expanded_groups: bool = True
    verified_oversized_component: str = "grouping_infeasible_block_affected_freeze"


class SessionGroupingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    verified_evidence: list[str] = Field(
        default_factory=lambda: [
            "explicit_source_session_or_parent_id",
            "verified_parent_or_timestamp_sequence",
            "exact_recordist_and_full_date_and_exact_normalized_locality_or_coordinates",
        ]
    )
    time_proximity_minutes: float | None = None
    coordinate_tolerance_m: float | None = None
    no_session_evidence_status: str = "unverified"


class SplitsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    roles: list[str] = Field(default_factory=lambda: ["train", "validation", "locked_test"])
    train_fraction: float | None = None
    validation_fraction: float | None = None
    locked_test_fraction: float | None = None
    development_fold_count: int | None = None
    random_seed: int | None = None
    allocation_unit: str = "split_group_id"
    no_group_crosses_split_roles: bool = True
    ambiguous_candidate_cross_split_policy: str = "flag_and_report_full_and_candidate_clean_test_metrics"
    component_guard: ComponentGuardConfig = Field(default_factory=ComponentGuardConfig)


class SilverWindowPolicyConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    enabled: bool = True
    positive_min_confidence: float = 0.50
    require_unpadded_model_evidence: bool = True
    allow_rwandan_external_support: bool = False
    allow_unknown_exposure_for_silver: bool = False
    allow_possible_overlap_exposure_for_silver_loss: bool = False
    exclude_locked_test_from_silver_loss: bool = True


class LabelsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    target_ids: list[str] = Field(
        default_factory=lambda: ["red_billed_quelea", "village_weaver", "common_bulbul"]
    )
    target_state_values: list[Any] = Field(default_factory=lambda: [1, 0, "unknown"])
    label_weight_default: float | None = None
    weight_policy_default: str = "unset_downstream"
    weak_negative_default_loss_mask: int = 0
    weak_negative_eligibility_field: str = "weak_negative_eligible"
    weak_negative_ap_negative_set: str = "permitted_recording_bag_rows_only_unknowns_excluded"
    window_positive_from_recording_label_or_activity: bool = False
    unknown_is_not_negative: bool = True
    silver_window_policy: SilverWindowPolicyConfig = Field(default_factory=SilverWindowPolicyConfig)
    folder_to_target_map: dict[str, str] = Field(
        default_factory=lambda: {
            "red_billed_quelea": "red_billed_quelea",
            "village_weaver": "village_weaver",
            "common_bulbul": "common_bulbul",
        }
    )


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    primary_index: str = "fixed_hop"
    proposed_hop_fraction_of_window: float = 0.5
    candidate_window_lengths_s: list[float] = Field(default_factory=lambda: [1.0, 1.5, 2.0, 3.0])
    teacher_context_window_s: float | None = 5.0
    activity_tiers_are_secondary_only: bool = True
    compare_full_and_common_eligible_sets_for_window_lengths: bool = True


class AugmentationConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    split_aware_only: bool = True
    training_sources_only: bool = True
    materialize_pools_by_default: bool = False
    save_config_and_seed: bool = True
    random_seed: int | None = None
    class_independent_sampling: bool = True
    gain_db_range: list[float] = Field(default_factory=lambda: [-6.0, 6.0])
    time_shift_ms_range: list[int] = Field(default_factory=lambda: [-250, 250])
    snr_db_range: list[float] = Field(default_factory=lambda: [0.0, 20.0])
    noise_mix_probability: float = 0.5
    spec_augment_enabled: bool = True
    synthetic_mixture_eval_label_basis: str = "synthetic_constructed"
    synthetic_foreground_purity_default: str = "unverified"


class ReleaseConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_document_required_before_code: bool = True
    config_owner_approval_required_before_split_freeze: bool = True
    source_formal_use_status_required_for_formal_splits: bool = True
    source_files_must_remain_unchanged: bool = True


class DatasetConfig(BaseModel):
    """Typed configuration model matching configs/dataset_v1.yaml."""

    model_config = ConfigDict(extra="allow")

    schema_version: str
    dataset_version: str
    config_status: str
    paths: PathsConfig
    corpus: CorpusConfig
    formal_use: FormalUseConfig
    identity: IdentityConfig
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    birdnet: BirdNETConfig = Field(default_factory=BirdNETConfig)
    rwandan_model: RwandanModelConfig = Field(default_factory=RwandanModelConfig)
    session_grouping: SessionGroupingConfig = Field(default_factory=SessionGroupingConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    labels: LabelsConfig = Field(default_factory=LabelsConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    release: ReleaseConfig = Field(default_factory=ReleaseConfig)
    config_base_dir: str | None = Field(default=None, exclude=True)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != "1.4":
            raise ValueError(f"Unsupported schema_version '{value}'; expected '1.4'.")
        return value

    def resolve_configured_path(self, raw_path: str) -> Path:
        """Resolve a configured path; relative paths resolve from config_base_dir (repo root) if set."""
        p = Path(raw_path)
        if p.is_absolute():
            return p.resolve()
        base = Path(self.config_base_dir) if self.config_base_dir else Path.cwd()
        return (base / p).resolve()


def compute_config_hash(raw_config: dict[str, Any]) -> str:
    """Compute a deterministic recursive SHA-256 hash of a raw config mapping."""
    canonical = json.dumps(raw_config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(config_path: Path) -> tuple[DatasetConfig, dict[str, Any]]:
    """Load and validate YAML config without silently altering configured paths."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must parse to a YAML mapping: {config_path}")
    resolved_cfg = config_path.resolve()
    base_dir = resolved_cfg.parent.parent if resolved_cfg.parent.name == "configs" else resolved_cfg.parent
    cfg = DatasetConfig.model_validate({**raw, "config_base_dir": str(base_dir)})
    return cfg, raw
