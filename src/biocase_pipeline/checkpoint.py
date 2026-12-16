"""Checkpoint and stage status tracking with fingerprint validation for safe resume and verify-only."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from biocase_pipeline import __version__
from biocase_pipeline.ids import sha256_file
from biocase_pipeline.io_utils import atomic_write_json

VALID_STAGE_KEYS = ("0", "1", "2", "3")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def compute_files_signature(files_df: pd.DataFrame) -> str:
    """Compute a deterministic digest of (instance_id, relative_path, content_id, size_bytes) in files_df."""
    if files_df.empty:
        return hashlib.sha256(b"empty").hexdigest()
    ordered = files_df.sort_values("instance_id")
    h = hashlib.sha256()
    for _, row in ordered.iterrows():
        line = f"{row['instance_id']}|{row['relative_path']}|{row['content_id']}|{int(row['size_bytes'])}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()


def load_stage_status(output_root: Path) -> dict[str, Any]:
    """Load stage_status.json or return an empty structure."""
    path = output_root / "stage_status.json"
    if not path.exists():
        return {"stages": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_stage_status(output_root: Path, status: dict[str, Any]) -> None:
    """Persist stage_status.json atomically."""
    atomic_write_json(output_root / "stage_status.json", status)


def mark_stage_started(output_root: Path, stage: str, run_id: str) -> None:
    """Record stage start in stage_status.json."""
    data = load_stage_status(output_root)
    stages = data.setdefault("stages", {})
    stages[stage] = {
        "status": "in_progress",
        "run_id": run_id,
        "code_version": __version__,
        "started_at_utc": utc_now_iso(),
        "completed_at_utc": None,
        "outputs": [],
        "output_checksums": {},
        "fingerprints": {},
    }
    save_stage_status(output_root, data)


def mark_stage_completed(
    output_root: Path,
    stage: str,
    run_id: str,
    outputs: list[str],
    metrics: dict[str, Any] | None = None,
    fingerprints: dict[str, Any] | None = None,
) -> None:
    """Record stage completion with output SHA-256 checksums and input/config/code fingerprints."""
    data = load_stage_status(output_root)
    stages = data.setdefault("stages", {})
    prev = stages.get(stage, {})

    checksums: dict[str, str] = {}
    for rel in outputs:
        fpath = output_root / rel
        if fpath.exists() and rel != "stage_status.json":
            checksums[rel] = sha256_file(fpath)

    stages[stage] = {
        "status": "completed",
        "run_id": run_id,
        "code_version": __version__,
        "started_at_utc": prev.get("started_at_utc", utc_now_iso()),
        "completed_at_utc": utc_now_iso(),
        "outputs": outputs,
        "output_checksums": checksums,
        "fingerprints": fingerprints or {},
        "metrics": metrics or {},
    }
    save_stage_status(output_root, data)


def verify_stage_checksums(output_root: Path, stage: str) -> None:
    """Verify that all recorded outputs exist and match their stored SHA-256 checksums."""
    data = load_stage_status(output_root)
    entry = data.get("stages", {}).get(stage)
    if not entry or entry.get("status") != "completed":
        raise RuntimeError(f"Stage {stage} is not marked completed in stage_status.json.")

    outputs = entry.get("outputs", [])
    if not outputs:
        raise RuntimeError(f"Stage {stage} has no recorded outputs in stage_status.json.")

    missing = [rel for rel in outputs if not (output_root / rel).exists()]
    if missing:
        raise FileNotFoundError(f"Stage {stage} missing outputs: {missing}")

    checksums: dict[str, str] = entry.get("output_checksums", {})
    for rel in outputs:
        if rel == "stage_status.json":
            continue
        expected = checksums.get(rel)
        if not expected:
            raise RuntimeError(f"Stage {stage} output '{rel}' is missing a recorded checksum.")
        actual = sha256_file(output_root / rel)
        if actual != expected:
            raise AssertionError(
                f"Checksum mismatch for Stage {stage} output '{rel}': expected={expected}, actual={actual}"
            )


def is_stage_completed(
    output_root: Path,
    stage: str,
    expected_fingerprints: dict[str, Any] | None = None,
    verify_checksums: bool = False,
) -> bool:
    """Return True iff stage is completed, outputs exist, code_version & fingerprints match."""
    data = load_stage_status(output_root)
    entry = data.get("stages", {}).get(stage)
    if not entry or entry.get("status") != "completed":
        return False
    if entry.get("code_version") != __version__:
        return False

    outputs = entry.get("outputs", [])
    if not outputs or not all((output_root / rel).exists() for rel in outputs):
        return False

    if expected_fingerprints is not None:
        stored_fp = entry.get("fingerprints", {})
        for key, val in expected_fingerprints.items():
            if stored_fp.get(key) != val:
                return False

    if verify_checksums:
        try:
            verify_stage_checksums(output_root, stage)
        except Exception:
            return False

    return True
