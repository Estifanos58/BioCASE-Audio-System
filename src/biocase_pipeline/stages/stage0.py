"""Stage 0: Run initialization and root registration."""

from __future__ import annotations

import logging
import platform
import subprocess
import sys
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import yaml

from biocase_pipeline import __version__
from biocase_pipeline.checkpoint import (
    get_code_fingerprint,
    get_git_commit,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    utc_now_iso,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig, compute_config_hash
from biocase_pipeline.ids import make_root_id, sha256_bytes
from biocase_pipeline.io_utils import (
    atomic_write_json,
    atomic_write_text,
    atomic_write_yaml,
    get_free_disk_bytes,
    is_subpath,
    verify_parquet_schema,
    write_parquet,
)

LOGGER = logging.getLogger("biocase_pipeline.stage0")

REGISTERED_ROOTS_SCHEMA = pa.schema(
    [
        ("root_id", pa.string()),
        ("dataset_version", pa.string()),
        ("configured_primary_root", pa.string()),
        ("resolved_primary_root", pa.string()),
        ("read_only", pa.bool_()),
        ("traverse_external_symlinks", pa.bool_()),
        ("registered_at_utc", pa.string()),
    ]
)

STAGE0_OUTPUTS = [
    "run_metadata.json",
    "config_snapshot.yaml",
    "registered_roots.parquet",
    "stage_status.json",
]


def _get_tool_version(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(
            cmd, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=10
        )
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception as exc:
        return f"unavailable ({exc})"


def collect_environment_versions() -> dict[str, str]:
    """Collect Python, FFmpeg/FFprobe, and key library versions."""
    packages = [
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "soxr",
        "mutagen",
        "pydantic",
        "PyYAML",
        "click",
        "psutil",
    ]
    versions: dict[str, str] = {
        "biocase_pipeline": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ffmpeg": _get_tool_version(["ffmpeg", "-version"]),
        "ffprobe": _get_tool_version(["ffprobe", "-version"]),
    }
    for pkg in packages:
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def validate_roots(config: DatasetConfig) -> tuple[Path, Path]:
    """Validate primary_root, output_root, and core corpus policies without silent path switching."""
    if config.paths.allowed_additional_roots:
        raise ValueError(
            "Dataset v1 allows only a single unified root; allowed_additional_roots must be empty."
        )
    if config.corpus.folder_category_equals_download_site:
        raise ValueError("Policy violation: folder_category_equals_download_site must be False.")
    if config.corpus.infer_source_from_technical_metadata:
        raise ValueError("Policy violation: infer_source_from_technical_metadata must be False.")

    primary_raw = config.resolve_configured_path(config.paths.primary_root)
    if not primary_raw.exists():
        raise FileNotFoundError(
            f"Configured primary_root does not exist: '{primary_raw}'. "
            "Refusing to silently switch to another directory."
        )
    if not primary_raw.is_dir():
        raise NotADirectoryError(f"Configured primary_root is not a directory: '{primary_raw}'")

    primary_resolved = primary_raw.resolve()
    if not any(primary_resolved.iterdir()):
        raise ValueError(f"Configured primary_root is empty: '{primary_resolved}'")

    output_resolved = config.resolve_configured_path(config.paths.output_root)

    if is_subpath(output_resolved, primary_resolved):
        raise ValueError(
            f"output_root '{output_resolved}' must be outside primary_root '{primary_resolved}'."
        )
    if is_subpath(primary_resolved, output_resolved):
        raise ValueError(
            f"primary_root '{primary_resolved}' cannot be nested inside output_root '{output_resolved}'."
        )

    if config.paths.external_provenance_manifest:
        manifest_path = config.resolve_configured_path(config.paths.external_provenance_manifest)
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Configured external_provenance_manifest does not exist: '{manifest_path}'."
            )
        if not manifest_path.is_file():
            raise ValueError(
                f"Configured external_provenance_manifest is not a file: '{manifest_path}'."
            )

    return primary_resolved, output_resolved


def _preserve_previous_config_snapshot(
    output_resolved: Path,
    config_hash: str,
    run_id: str,
) -> tuple[str | None, str | None]:
    """Preserve an existing config_snapshot.yaml in config_history/ when configuration changes."""
    snap_path = output_resolved / "config_snapshot.yaml"
    if not snap_path.exists():
        return None, None

    prev_text = snap_path.read_text(encoding="utf-8", errors="replace")
    try:
        prev_raw = yaml.safe_load(prev_text)
        prev_hash = (
            compute_config_hash(prev_raw)
            if isinstance(prev_raw, dict)
            else f"invalid_{sha256_bytes(prev_text.encode('utf-8'))[:12]}"
        )
    except Exception:
        prev_hash = f"corrupt_{sha256_bytes(prev_text.encode('utf-8'))[:12]}"

    if prev_hash == config_hash:
        return None, None

    history_dir = output_resolved / "config_history"
    history_dir.mkdir(parents=True, exist_ok=True)
    candidate = history_dir / f"config_snapshot_{prev_hash[:12]}_{run_id}.yaml"
    suffix = 1
    while candidate.exists():
        candidate = history_dir / f"config_snapshot_{prev_hash[:12]}_{run_id}_{suffix}.yaml"
        suffix += 1
    atomic_write_text(candidate, prev_text)
    archived_rel = f"config_history/{candidate.name}"
    LOGGER.warning(
        "Configuration changed (prev=%s -> new=%s); archived previous snapshot to %s instead of overwriting.",
        prev_hash[:12],
        config_hash[:12],
        archived_rel,
    )
    return prev_hash, archived_rel


def run_stage0(
    config: DatasetConfig,
    raw_config: dict[str, Any],
    run_id: str,
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    min_free_gb: float = 2.0,
) -> dict[str, Any]:
    """Execute Stage 0: run initialization and root registration."""
    primary_resolved, output_resolved = validate_roots(config)
    root_id = make_root_id(config.dataset_version, config.identity.root_id)
    config_hash = compute_config_hash(raw_config)
    expected_fp = {"root_id": root_id, "config_hash": config_hash}

    if verify_only:
        verify_stage_checksums(output_resolved, "0", expected_fingerprints=expected_fp)
        roots_df = verify_parquet_schema(output_resolved / "registered_roots.parquet", REGISTERED_ROOTS_SCHEMA)
        if len(roots_df) != 1:
            raise AssertionError(f"registered_roots.parquet must have exactly 1 row, found {len(roots_df)}.")
        if roots_df.iloc[0]["root_id"] != root_id:
            raise AssertionError("registered_roots.parquet root_id mismatch.")
        snap_raw = yaml.safe_load((output_resolved / "config_snapshot.yaml").read_text(encoding="utf-8"))
        if compute_config_hash(snap_raw) != config_hash:
            raise AssertionError("config_snapshot.yaml hash does not match current config.")
        LOGGER.info("Stage 0 verify-only passed (root_id=%s).", root_id)
        return {"status": "verified", "root_id": root_id, "output_root": str(output_resolved)}

    free_bytes = get_free_disk_bytes(output_resolved)
    free_gb = free_bytes / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Insufficient free disk space at '{output_resolved}': {free_gb:.2f} GB < {min_free_gb:.2f} GB."
        )

    env_versions = collect_environment_versions()
    if "unavailable" in env_versions["ffmpeg"] or "unavailable" in env_versions["ffprobe"]:
        raise RuntimeError(
            f"FFmpeg and FFprobe are required: ffmpeg={env_versions['ffmpeg']}, ffprobe={env_versions['ffprobe']}"
        )
    pinned_dec = config.processing.decoder.version
    if pinned_dec and pinned_dec not in env_versions["ffmpeg"]:
        raise RuntimeError(
            f"Pinned decoder version '{pinned_dec}' does not match installed '{env_versions['ffmpeg']}'."
        )

    if dry_run:
        LOGGER.info(
            "Stage 0 dry-run passed: primary_root=%s, output_root=%s, root_id=%s, free_gb=%.2f",
            primary_resolved,
            output_resolved,
            root_id,
            free_gb,
        )
        return {
            "status": "dry_run_ok",
            "root_id": root_id,
            "primary_root": str(primary_resolved),
            "output_root": str(output_resolved),
            "free_gb": round(free_gb, 2),
        }

    if resume and is_stage_completed(
        output_resolved, "0", expected_fingerprints=expected_fp, verify_checksums=True
    ):
        LOGGER.info("Stage 0 already completed with matching fingerprints; skipping (root_id=%s).", root_id)
        return {"status": "skipped_completed", "root_id": root_id, "output_root": str(output_resolved)}

    (output_resolved / "logs").mkdir(parents=True, exist_ok=True)
    (output_resolved / "facts").mkdir(parents=True, exist_ok=True)
    (output_resolved / "policy").mkdir(parents=True, exist_ok=True)
    (output_resolved / "derived").mkdir(parents=True, exist_ok=True)
    (output_resolved / "reports").mkdir(parents=True, exist_ok=True)

    mark_stage_started(output_resolved, "0", run_id)
    LOGGER.info(
        "Stage 0 [init] validated roots (primary_root=%s, output_root=%s, free_gb=%.2f, ffmpeg=%s).",
        primary_resolved,
        output_resolved,
        free_gb,
        env_versions["ffmpeg"],
    )

    prev_cfg_hash, archived_snap_rel = _preserve_previous_config_snapshot(
        output_resolved, config_hash=config_hash, run_id=run_id
    )

    now_iso = utc_now_iso()
    atomic_write_yaml(output_resolved / "config_snapshot.yaml", raw_config)

    run_metadata = {
        "run_id": run_id,
        "dataset_version": config.dataset_version,
        "schema_version": config.schema_version,
        "config_status": config.config_status,
        "config_hash": config_hash,
        "previous_config_hash": prev_cfg_hash,
        "archived_config_snapshot": archived_snap_rel,
        "code_fingerprint": get_code_fingerprint(),
        "git_commit": get_git_commit(),
        "root_id": root_id,
        "primary_root": str(primary_resolved),
        "output_root": str(output_resolved),
        "free_disk_bytes_at_start": free_bytes,
        "started_at_utc": now_iso,
        "environment": env_versions,
    }
    atomic_write_json(output_resolved / "run_metadata.json", run_metadata)

    roots_df = pd.DataFrame(
        [
            {
                "root_id": root_id,
                "dataset_version": config.dataset_version,
                "configured_primary_root": config.paths.primary_root,
                "resolved_primary_root": str(primary_resolved),
                "read_only": config.paths.source_roots_read_only,
                "traverse_external_symlinks": config.paths.traverse_external_symlinks,
                "registered_at_utc": now_iso,
            }
        ]
    )
    write_parquet(roots_df, output_resolved / "registered_roots.parquet", schema=REGISTERED_ROOTS_SCHEMA)

    mark_stage_completed(
        output_resolved,
        "0",
        run_id,
        outputs=STAGE0_OUTPUTS,
        metrics={"root_id": root_id, "free_gb": round(free_gb, 2)},
        fingerprints=expected_fp,
    )
    LOGGER.info("Stage 0 completed: root_id=%s, output_root=%s", root_id, output_resolved)
    return {"status": "completed", "root_id": root_id, "output_root": str(output_resolved)}
