"""Model registry entries, pretrained adapter contracts, and taxonomy validators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.registry.run_registry import sha256_file, sha256_json, validate_dataset_provenance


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


SUPPORTED_TRAINING_ARCHITECTURES = ("crnn_mil", "dscnn_student")


def _require_strict_int(mapping: dict[str, Any], key: str, *, min_value: int = 1, context: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < min_value:
        raise ModelContractError(f"{context} requires integer '{key}' >= {min_value}; got {val!r}.")
    return int(val)


def _require_strict_float(
    mapping: dict[str, Any],
    key: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
    context: str,
) -> float:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ModelContractError(f"{context} requires numeric '{key}'; got {val!r}.")
    fv = float(val)
    if not np.isfinite(fv):
        raise ModelContractError(f"{context} requires finite '{key}'; got {val!r}.")
    if min_value is not None and (fv <= min_value if strict_min else fv < min_value):
        op = ">" if strict_min else ">="
        raise ModelContractError(f"{context} requires '{key}' {op} {min_value}; got {val!r}.")
    if max_value is not None and (fv >= max_value if strict_max else fv > max_value):
        op = "<" if strict_max else "<="
        raise ModelContractError(f"{context} requires '{key}' {op} {max_value}; got {val!r}.")
    return fv


def validate_model_config_for_architecture(architecture: str, model_config: Any) -> dict[str, Any]:
    """Validate that `model_config` exactly matches the contract for a supported BioCASE architecture."""
    from biocase_training.mil.pooling import VALID_POOLING_MODES

    arch = str(architecture or "").strip()
    if arch not in SUPPORTED_TRAINING_ARCHITECTURES:
        raise ModelContractError(
            f"Unsupported model architecture {architecture!r}; expected one of {list(SUPPORTED_TRAINING_ARCHITECTURES)}."
        )
    if not isinstance(model_config, dict) or not model_config:
        raise ModelContractError(f"Checkpoint model_config for '{arch}' must be a non-empty mapping.")
    cfg_arch = str(model_config.get("architecture") or "").strip()
    if cfg_arch != arch:
        raise ModelContractError(
            f"model_config.architecture={cfg_arch!r} does not match declared architecture={arch!r}."
        )
    ctx = f"model_config[{arch}]"
    if arch == "dscnn_student":
        allowed = {"architecture", "width", "num_blocks", "pooling_mode", "dropout"}
        extra = sorted(set(model_config) - allowed)
        missing = sorted(allowed - set(model_config))
        if extra or missing:
            raise ModelContractError(f"{ctx} keys invalid: missing={missing}, unexpected={extra}.")
        pooling = str(model_config.get("pooling_mode") or "")
        if pooling not in VALID_POOLING_MODES:
            raise ModelContractError(f"{ctx} invalid pooling_mode={pooling!r}; expected one of {list(VALID_POOLING_MODES)}.")
        return {
            "architecture": arch,
            "width": _require_strict_int(model_config, "width", min_value=1, context=ctx),
            "num_blocks": _require_strict_int(model_config, "num_blocks", min_value=1, context=ctx),
            "pooling_mode": pooling,
            "dropout": _require_strict_float(model_config, "dropout", min_value=0.0, max_value=1.0, strict_max=True, context=ctx),
        }

    # crnn_mil
    allowed = {"architecture", "base_channels", "rnn_hidden", "pooling_mode", "dropout", "top_k", "lse_temperature"}
    extra = sorted(set(model_config) - allowed)
    missing = sorted(allowed - set(model_config))
    if extra or missing:
        raise ModelContractError(f"{ctx} keys invalid: missing={missing}, unexpected={extra}.")
    pooling = str(model_config.get("pooling_mode") or "")
    if pooling not in VALID_POOLING_MODES:
        raise ModelContractError(f"{ctx} invalid pooling_mode={pooling!r}; expected one of {list(VALID_POOLING_MODES)}.")
    return {
        "architecture": arch,
        "base_channels": _require_strict_int(model_config, "base_channels", min_value=1, context=ctx),
        "rnn_hidden": _require_strict_int(model_config, "rnn_hidden", min_value=1, context=ctx),
        "pooling_mode": pooling,
        "dropout": _require_strict_float(model_config, "dropout", min_value=0.0, max_value=1.0, strict_max=True, context=ctx),
        "top_k": _require_strict_int(model_config, "top_k", min_value=1, context=ctx),
        "lse_temperature": _require_strict_float(model_config, "lse_temperature", min_value=0.0, strict_min=True, context=ctx),
    }


def build_feature_config_from_preprocessing(pp_cfg: Any) -> tuple[Any, float, int]:
    """Validate preprocessing config and construct exact (FeatureConfig, window_length_s, fixed_window_count)."""
    from biocase_training.audio.features import FeatureConfig

    if not isinstance(pp_cfg, dict) or not pp_cfg:
        raise ModelContractError("preprocessing_config must be a non-empty mapping.")
    ctx = "preprocessing_config"
    ftype = str(pp_cfg.get("feature_type") or "").strip()
    if ftype not in {"log_mel", "log_mel_db", "ei_mfe"}:
        raise ModelContractError(f"{ctx} invalid feature_type={ftype!r}.")
    sr = _require_strict_int(pp_cfg, "sample_rate_hz", min_value=1, context=ctx)
    n_mels = _require_strict_int(pp_cfg, "n_mels", min_value=1, context=ctx)
    wl = _require_strict_float(pp_cfg, "window_length_s", min_value=0.0, strict_min=True, context=ctx)
    fwc = _require_strict_int(pp_cfg, "fixed_window_count", min_value=1, context=ctx)
    channels = _require_strict_int(pp_cfg, "channels", min_value=1, context=ctx) if "channels" in pp_cfg else 1
    n_fft = _require_strict_int(pp_cfg, "n_fft", min_value=1, context=ctx) if "n_fft" in pp_cfg else 1024
    win_length = _require_strict_int(pp_cfg, "win_length", min_value=1, context=ctx) if "win_length" in pp_cfg else 1024
    hop_length = _require_strict_int(pp_cfg, "hop_length", min_value=1, context=ctx) if "hop_length" in pp_cfg else 320
    f_min = _require_strict_float(pp_cfg, "f_min_hz", min_value=0.0, context=ctx) if "f_min_hz" in pp_cfg else 100.0
    default_f_max = min(7500.0, sr / 2.0 - 200.0) if ftype == "ei_mfe" else min(14000.0, sr / 2.0 - 500.0)
    f_max = _require_strict_float(pp_cfg, "f_max_hz", min_value=0.0, strict_min=True, context=ctx) if "f_max_hz" in pp_cfg else default_f_max
    if f_min >= f_max or f_max > sr / 2.0:
        raise ModelContractError(f"{ctx} invalid frequency bounds: f_min_hz={f_min}, f_max_hz={f_max}, sample_rate_hz={sr}.")
    eps = _require_strict_float(pp_cfg, "eps", min_value=0.0, strict_min=True, context=ctx) if "eps" in pp_cfg else 1e-6
    raw_cbw = pp_cfg.get("common_bandwidth_hz")
    common_bw_hz: float | None = None
    if raw_cbw is not None:
        common_bw_hz = _require_strict_float(pp_cfg, "common_bandwidth_hz", min_value=0.0, strict_min=True, context=ctx)
        if common_bw_hz > sr / 2.0:
            raise ModelContractError(
                f"{ctx} invalid common_bandwidth_hz={common_bw_hz} above Nyquist ({sr / 2.0})."
            )
    pre_emphasis = _require_strict_float(pp_cfg, "pre_emphasis", min_value=0.0, max_value=1.0, context=ctx) if "pre_emphasis" in pp_cfg else 0.0
    ei_nf = _require_strict_float(pp_cfg, "ei_noise_floor_db", context=ctx) if "ei_noise_floor_db" in pp_cfg else -52.0
    fcfg = FeatureConfig(
        feature_type=ftype,
        sample_rate_hz=sr,
        channels=channels,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min_hz=f_min,
        f_max_hz=f_max,
        eps=eps,
        common_bandwidth_hz=common_bw_hz,
        pre_emphasis=pre_emphasis,
        ei_noise_floor_db=ei_nf,
    )
    if "fingerprint" in pp_cfg and str(pp_cfg["fingerprint"]) != fcfg.fingerprint():
        raise ModelContractError(
            f"{ctx} fingerprint mismatch: recorded={pp_cfg['fingerprint']!r}, computed={fcfg.fingerprint()!r}."
        )
    return fcfg, wl, fwc


def build_model_from_config(
    architecture: str,
    model_config: Any,
    *,
    n_mels: int,
    num_targets: int = len(DEFAULT_TARGETS),
) -> Any:
    """Reconstruct a supported BioCASE PyTorch model strictly from a validated `model_config`."""
    from biocase_training.models.student.models import build_dscnn_student
    from biocase_training.models.task_trained.models import build_task_trained_crnn_mil

    cfg = validate_model_config_for_architecture(architecture, model_config)
    if isinstance(n_mels, bool) or not isinstance(n_mels, int) or n_mels < 1:
        raise ModelContractError(f"n_mels must be a positive integer; got {n_mels!r}.")
    if isinstance(num_targets, bool) or not isinstance(num_targets, int) or num_targets < 1:
        raise ModelContractError(f"num_targets must be a positive integer; got {num_targets!r}.")
    if cfg["architecture"] == "dscnn_student":
        return build_dscnn_student(
            n_mels=n_mels,
            num_targets=num_targets,
            width=cfg["width"],
            num_blocks=cfg["num_blocks"],
            pooling_mode=cfg["pooling_mode"],
            dropout=cfg["dropout"],
        )
    return build_task_trained_crnn_mil(
        n_mels=n_mels,
        num_targets=num_targets,
        base_channels=cfg["base_channels"],
        rnn_hidden=cfg["rnn_hidden"],
        pooling_mode=cfg["pooling_mode"],
        dropout=cfg["dropout"],
        top_k=cfg["top_k"],
        lse_temperature=cfg["lse_temperature"],
    )


def reconstruct_model_from_verified_checkpoint(
    checkpoint_path: Path,
    *,
    expected_checkpoint_sha256: str | None = None,
    expected_dataset_release_id: str | None = None,
    expected_dataset_manifest_sha256: str | None = None,
    expected_dataset_schema_version: str | None = None,
    expected_architecture: str | None = None,
    expected_model_family: str | None = None,
    expected_model_config_sha256: str | None = None,
    expected_preprocessing_config: dict[str, Any] | None = None,
    expected_preprocessing_fingerprint: str | None = None,
    num_targets: int = len(DEFAULT_TARGETS),
) -> tuple[Any, dict[str, Any], Any, float, int]:
    """Validate checkpoint hash, provenance, architecture, preprocessing, and model_config, then load weights."""
    import torch

    p = Path(checkpoint_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file missing: {p}")
    actual_sha = sha256_file(p)
    if expected_checkpoint_sha256 is not None and actual_sha != str(expected_checkpoint_sha256).strip():
        raise ModelContractError(
            f"Checkpoint SHA-256 mismatch for '{p}': expected={expected_checkpoint_sha256}, actual={actual_sha}."
        )
    payload = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("model_state_dict"), dict):
        raise ModelContractError(f"Checkpoint '{p}' must contain a 'model_state_dict' mapping.")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ModelContractError(f"Checkpoint '{p}' must contain a 'metadata' mapping.")

    try:
        rel_id, rel_sha, rel_schema = validate_dataset_provenance(
            metadata.get("dataset_release_id"),
            metadata.get("dataset_manifest_sha256"),
            metadata.get("dataset_schema_version"),
            context=f"Checkpoint '{p.name}'",
        )
    except ValueError as exc:
        raise ModelContractError(str(exc)) from exc

    if expected_dataset_release_id is not None and rel_id != str(expected_dataset_release_id):
        raise ModelContractError(
            f"Checkpoint dataset_release_id mismatch: checkpoint={rel_id!r}, expected={expected_dataset_release_id!r}."
        )
    if expected_dataset_manifest_sha256 is not None and rel_sha != str(expected_dataset_manifest_sha256):
        raise ModelContractError(
            f"Checkpoint dataset_manifest_sha256 mismatch: checkpoint={rel_sha!r}, expected={expected_dataset_manifest_sha256!r}."
        )
    if expected_dataset_schema_version is not None and rel_schema != str(expected_dataset_schema_version):
        raise ModelContractError(
            f"Checkpoint dataset_schema_version mismatch: checkpoint={rel_schema!r}, expected={expected_dataset_schema_version!r}."
        )

    arch = str(metadata.get("model_architecture") or "").strip()
    if not arch:
        raise ModelContractError(f"Checkpoint '{p}' metadata is missing 'model_architecture'.")
    if expected_architecture is not None and arch != str(expected_architecture).strip():
        raise ModelContractError(
            f"Checkpoint model_architecture mismatch: checkpoint={arch!r}, expected={expected_architecture!r}."
        )
    model_family = str(metadata.get("model_family") or "").strip()
    if expected_model_family is not None and model_family != str(expected_model_family).strip():
        raise ModelContractError(
            f"Checkpoint model_family mismatch: checkpoint={model_family!r}, expected={expected_model_family!r}."
        )

    raw_model_cfg = metadata.get("model_config")
    validated_model_cfg = validate_model_config_for_architecture(arch, raw_model_cfg)
    if expected_model_config_sha256 is not None and sha256_json(raw_model_cfg) != str(expected_model_config_sha256).strip():
        raise ModelContractError(
            f"Checkpoint model_config SHA-256 mismatch: expected={expected_model_config_sha256!r}, "
            f"actual={sha256_json(raw_model_cfg)!r}."
        )

    pp_cfg = metadata.get("preprocessing_config")
    if not isinstance(pp_cfg, dict) or not pp_cfg:
        raise ModelContractError(f"Checkpoint '{p}' metadata is missing 'preprocessing_config'.")
    if expected_preprocessing_config is not None and pp_cfg != expected_preprocessing_config:
        raise ModelContractError(f"Checkpoint '{p}' preprocessing_config does not match expected configuration.")
    if expected_preprocessing_fingerprint is not None and sha256_json(pp_cfg) != str(expected_preprocessing_fingerprint).strip():
        raise ModelContractError(
            f"Checkpoint '{p}' preprocessing_config fingerprint mismatch: "
            f"checkpoint={sha256_json(pp_cfg)!r}, expected={expected_preprocessing_fingerprint!r}."
        )

    fcfg, window_length_s, fixed_window_count = build_feature_config_from_preprocessing(pp_cfg)
    model = build_model_from_config(arch, validated_model_cfg, n_mels=fcfg.n_mels, num_targets=num_targets)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except Exception as exc:
        raise ModelContractError(
            f"Checkpoint '{p}' state_dict does not match reconstructed '{arch}' model_config: {exc}"
        ) from exc
    model.eval()
    return model, metadata, fcfg, window_length_s, fixed_window_count
