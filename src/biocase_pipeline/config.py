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


class ProcessingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    decoder: DecoderConfig = Field(default_factory=DecoderConfig)
    resampler: ResamplerConfig = Field(default_factory=ResamplerConfig)
    channels: ChannelsConfig = Field(default_factory=ChannelsConfig)
    signal_health: SignalHealthConfig = Field(default_factory=SignalHealthConfig)
    duplicate_analysis: DuplicateAnalysisConfig = Field(default_factory=DuplicateAnalysisConfig)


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
