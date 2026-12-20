"""Model registry entries, pretrained adapter contracts, and taxonomy validators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.registry.run_registry import sha256_file


class ModelContractError(RuntimeError):
    """Raised when a pretrained or student checkpoint fails contract/license/pinning validation."""


@dataclass(frozen=True)
class ModelRegistryEntry:
    """Section 6.6 model registry entry required before loading or benchmarking any checkpoint."""

    model_name: str
    version: str
    family: str
    role: str  # "pretrained_reference" | "task_trained" | "optional_transformer" | "student"
    official_source_url: str
    license_name: str
    declared_pretraining_corpora: str
    checkpoint_sha256: str | None
    sample_rate_hz: int
    segment_length_s: float
    variable_length_supported: bool
    channels: int
    embedding_dim: int | None
    backend: str
    finetuning_supported: bool
    target_label_mapping: dict[str, str]
    cohort_exposure: dict[str, str] = field(default_factory=dict)

    def validate_pinned(self, require_checkpoint_sha256: bool = True) -> None:
        if not self.official_source_url.startswith("http"):
            raise ModelContractError(f"{self.model_name}: official_source_url must be a valid URL.")
        if not self.license_name or self.license_name.lower() in ("unknown", "unverified"):
            raise ModelContractError(f"{self.model_name}: license_name must be verified before use.")
        if require_checkpoint_sha256 and not self.checkpoint_sha256:
            raise ModelContractError(
                f"{self.model_name} v{self.version}: checkpoint_sha256 is unset; pin exact artifact before loading."
            )
        missing_targets = [t for t in DEFAULT_TARGETS if t not in self.target_label_mapping]
        if self.role == "pretrained_reference" and missing_targets:
            raise ModelContractError(
                f"{self.model_name}: target_label_mapping missing required target(s): {missing_targets}"
            )
        # Disallow fabricated disjoint claims
        for cohort, status in self.cohort_exposure.items():
            if status not in ("documented_overlap", "possible_overlap", "unknown", "documented_disjoint"):
                raise ModelContractError(f"{self.model_name}: invalid exposure '{status}' for cohort '{cohort}'.")


@runtime_checkable
class AudioEncoderAdapter(Protocol):
    """Unified interface for frozen pretrained encoders (BirdNET+ V3.0.1, Perch v2, optional Bird-MAE)."""

    entry: ModelRegistryEntry

    def validate_input(self, wave: np.ndarray, sr_hz: int) -> None: ...

    def extract_embeddings(self, windows: np.ndarray, sr_hz: int) -> np.ndarray: ...

    def predict_native_scores(self, windows: np.ndarray, sr_hz: int) -> np.ndarray: ...


def validate_segment_wave(
    wave: np.ndarray,
    sr_hz: int,
    expected_sr_hz: int,
    expected_segment_s: float,
    variable_length_supported: bool = False,
) -> None:
    """Validate audio sample rate, channel count, and exact no-padding segment duration."""
    if int(sr_hz) != int(expected_sr_hz):
        raise ModelContractError(f"Expected {expected_sr_hz} Hz input, got {sr_hz} Hz.")
    arr = np.asarray(wave)
    if arr.ndim not in (1, 2):
        raise ModelContractError(f"Expected 1D [samples] or 2D [batch, samples] mono array, got shape {arr.shape}.")
    n_samples = int(arr.shape[-1])
    min_samples = int(round(expected_sr_hz * expected_segment_s))
    if not variable_length_supported and n_samples != min_samples:
        raise ModelContractError(
            f"Fixed-length model requires exactly {min_samples} samples ({expected_segment_s}s at {expected_sr_hz} Hz), "
            f"got {n_samples} samples. Do NOT zero-pad short recordings."
        )
    if n_samples < 1:
        raise ModelContractError("Empty audio segment supplied to model adapter.")


def verify_local_checkpoint_file(checkpoint_path: Path, expected_sha256: str | None) -> str:
    """Verify exact SHA-256 digest of a locally downloaded model checkpoint/archive before loading."""
    if not expected_sha256:
        raise ModelContractError("checkpoint_sha256 is unset; pin exact digest before verifying local archive.")
    p = Path(checkpoint_path)
    if not p.exists():
        raise FileNotFoundError(f"Model checkpoint archive not found: {p}")
    actual = sha256_file(p)
    if actual != str(expected_sha256).strip():
        raise ModelContractError(
            f"Checkpoint SHA-256 mismatch for '{p}': expected={expected_sha256}, actual={actual}"
        )
    return actual
