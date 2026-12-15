"""Configuration schema and loader for BioCASE Dataset v1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PathsConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    primary_root: str
    output_root: str
    source_roots_read_only: bool = True
    allowed_additional_roots: list[str] = Field(default_factory=list)
    traverse_external_symlinks: bool = False


class CorpusConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    structure: str
    folder_category_is_recording_level_evidence: bool = True
    folder_category_equals_download_site: bool = False
    infer_source_from_technical_metadata: bool = False
    unknown_source_policy: str = "preserve_unknown_and_record_evidence"


class FormalUseConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    status_enum: list[str]
    allowed_statuses_for_formal_splits: list[str]
    default_unverified_source_status: str = "unknown"
    group_requires_all_members_permitted: bool = True
    source_license_and_attribution_required: bool = True


class IdentityConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    primary_file_key: str = "instance_id"
    content_identity: str = "content_id"
    decoded_audio_identity: str = "audio_content_id"
    relative_path_format: Literal["posix"] = "posix"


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
    processing: dict[str, Any] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: str) -> str:
        if value != "1.4":
            raise ValueError(f"Unsupported schema_version '{value}'; expected '1.4'.")
        return value


def load_config(config_path: Path) -> tuple[DatasetConfig, dict[str, Any]]:
    """Load and validate YAML config without silently altering configured paths."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file must parse to a YAML mapping: {config_path}")
    return DatasetConfig.model_validate(raw), raw
