"""Run manifest, checksummed registry, and Kaggle/local runtime inspection."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator


INVALID_DATASET_PLACEHOLDERS = frozenset(
    {
        "",
        "none",
        "null",
        "unknown",
        "unspecified",
        "summary_inputs_only",
        "not_applicable",
        "not_applicable_checkpoint_export",
    }
)


def is_placeholder_provenance_value(value: Any) -> bool:
    if value is None:
        return True
    s = str(value).strip().lower()
    if s in INVALID_DATASET_PLACEHOLDERS:
        return True
    return s.startswith("not_applicable")


def validate_dataset_provenance(
    dataset_release_id: Any,
    dataset_manifest_sha256: Any,
    dataset_schema_version: Any,
    context: str = "RunManifest",
) -> tuple[str, str, str]:
    """Validate that Dataset v1 release ID, manifest hash, and schema version are real non-placeholder values."""
    checks = (
        ("dataset_release_id", dataset_release_id),
        ("dataset_manifest_sha256", dataset_manifest_sha256),
        ("dataset_schema_version", dataset_schema_version),
    )
    bad = [f"{name}={val!r}" for name, val in checks if is_placeholder_provenance_value(val)]
    if bad:
        raise ValueError(
            f"{context} requires real Dataset v1 release provenance; invalid placeholder/missing fields: "
            + ", ".join(bad)
        )
    return (
        str(dataset_release_id).strip(),
        str(dataset_manifest_sha256).strip(),
        str(dataset_schema_version).strip(),
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return sha256_bytes(canonical)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=False, default=str) + "\n")


def get_git_commit(repo_root: Path | None = None) -> str:
    root = repo_root or Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return "nogit"
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "nogit"


def is_git_dirty(repo_root: Path | None = None) -> bool | None:
    root = repo_root or Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        return bool(out.strip())
    except Exception:
        return None


def get_training_code_fingerprint() -> str:
    """Deterministic SHA-256 fingerprint over src/biocase_training/**/*.py only."""
    pkg_dir = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for py_file in sorted(pkg_dir.rglob("*.py"), key=lambda p: p.relative_to(pkg_dir).as_posix()):
        rel = py_file.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(py_file.read_bytes().replace(b"\r\n", b"\n"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def inspect_runtime(output_dir: Path | None = None) -> dict[str, Any]:
    """Inspect active local or Kaggle compute environment without assuming any accelerator."""
    vm = psutil.virtual_memory()
    disk_target = output_dir if output_dir and output_dir.exists() else Path.cwd()
    usage = shutil.disk_usage(disk_target)

    gpu_info: dict[str, Any] = {"available": False, "backend": None, "devices": []}
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            gpu_info = {
                "available": True,
                "backend": "torch_cuda",
                "cuda_version": getattr(torch.version, "cuda", None),
                "devices": [
                    {
                        "index": i,
                        "name": torch.cuda.get_device_name(i),
                        "total_vram_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2),
                    }
                    for i in range(torch.cuda.device_count())
                ],
            }
    except Exception:
        pass

    pkg_versions: dict[str, str | None] = {}
    for mod_name in (
        "numpy",
        "pandas",
        "pyarrow",
        "scipy",
        "sklearn",
        "soundfile",
        "soxr",
        "torch",
        "librosa",
        "tensorflow",
        "onnxruntime",
        "google.cloud.storage",
        "boto3",
    ):
        try:
            mod = __import__(mod_name, fromlist=["__version__"])
            pkg_versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            pkg_versions[mod_name] = None

    return {
        "timestamp_utc": utc_now_iso(),
        "is_kaggle": bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "disk_free_gb": round(usage.free / (1024**3), 2),
        "gpu": gpu_info,
        "packages": pkg_versions,
    }


class RunManifest(BaseModel):
    """Complete experiment provenance record required by Master Plan Section 12.3."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    experiment_id: str
    phase: str
    status: str = "initialized"
    created_at_utc: str = Field(default_factory=utc_now_iso)
    git_commit: str = Field(default_factory=get_git_commit)
    git_dirty: bool | None = Field(default_factory=is_git_dirty)
    training_code_fingerprint: str = Field(default_factory=get_training_code_fingerprint)
    dataset_release_id: str
    dataset_manifest_sha256: str
    dataset_schema_version: str
    input_manifest_hashes: dict[str, str] = Field(default_factory=dict)
    policy_versions_and_hashes: dict[str, Any] = Field(default_factory=dict)
    split_fold_protocol: str
    candidate_overlap_exclusions: dict[str, Any] = Field(default_factory=dict)
    target_order: list[str]
    label_mask_semantics: dict[str, Any] = Field(default_factory=dict)
    model_family: str = "none"
    architecture: str = "none"
    pretrained_checkpoint: dict[str, Any] = Field(default_factory=dict)
    cohort_exposure_matrix: dict[str, Any] = Field(default_factory=dict)
    preprocessing_config: dict[str, Any] = Field(default_factory=dict)
    augmentation_config: dict[str, Any] = Field(default_factory=dict)
    fold_augmentation_pool_hashes: dict[str, str] = Field(default_factory=dict)
    training_hyperparameters: dict[str, Any] = Field(default_factory=dict)
    runtime_environment: dict[str, Any] = Field(default_factory=dict)
    checkpoint_hashes: dict[str, str] = Field(default_factory=dict)
    oof_prediction_hashes: dict[str, str] = Field(default_factory=dict)
    output_artifact_hashes: dict[str, str] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    confidence_intervals: dict[str, Any] = Field(default_factory=dict)
    exclusions: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("dataset_release_id", "dataset_manifest_sha256", "dataset_schema_version")
    @classmethod
    def _reject_placeholder_dataset_provenance(cls, value: str, info: Any) -> str:
        if is_placeholder_provenance_value(value):
            raise ValueError(
                f"RunManifest.{info.field_name} must be a real Dataset v1 provenance value, not placeholder {value!r}."
            )
        return str(value).strip()


def register_run_manifest(manifest: RunManifest, registry_dir: Path) -> Path:
    """Persist run manifest atomically and append a checksum entry to registry_index.jsonl."""
    registry_dir.mkdir(parents=True, exist_ok=True)
    out_path = registry_dir / f"{manifest.run_id}.json"
    atomic_write_json(out_path, manifest.model_dump())
    entry = {
        "run_id": manifest.run_id,
        "experiment_id": manifest.experiment_id,
        "phase": manifest.phase,
        "status": manifest.status,
        "created_at_utc": manifest.created_at_utc,
        "manifest_path": out_path.name,
        "manifest_sha256": sha256_file(out_path),
    }
    idx_path = registry_dir / "registry_index.jsonl"
    existing = idx_path.read_text(encoding="utf-8") if idx_path.exists() else ""
    atomic_write_text(idx_path, existing + json.dumps(entry, sort_keys=True) + "\n")
    return out_path
