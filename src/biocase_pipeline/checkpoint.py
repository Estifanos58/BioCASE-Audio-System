"""Checkpoint and stage status tracking with fingerprint validation for safe resume and verify-only."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from biocase_pipeline import __version__
from biocase_pipeline.ids import sha256_file
from biocase_pipeline.io_utils import atomic_write_json

VALID_STAGE_KEYS = ("0", "1", "2", "3", "4", "5a", "6", "7", "5b", "8", "9", "10", "11", "12", "13")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_git_commit() -> str:
    """Return current Git HEAD short SHA as informational metadata (never used for compatibility gating)."""
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    if not (repo_root / ".git").exists():
        return "nogit"
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "nogit"


def get_code_fingerprint() -> str:
    """Compute a deterministic processing-code fingerprint from package Python sources (excluding Git SHA)."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for py_file in sorted(pkg_dir.rglob("*.py"), key=lambda p: p.relative_to(pkg_dir).as_posix()):
        rel = py_file.relative_to(pkg_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        raw_bytes = py_file.read_bytes().replace(b"\r\n", b"\n")
        h.update(raw_bytes)
        h.update(b"\x00")
    return h.hexdigest()[:16]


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


def verify_inventoried_files_integrity(
    files_df: pd.DataFrame,
    primary_root: Path,
    label: str = "Source file",
) -> None:
    """Verify inventoried rows in files_df still exist on disk with matching byte size and SHA-256."""
    for _, row in files_df.iterrows():
        if row.get("inventory_status", "inventoried") != "inventoried":
            continue
        fpath = primary_root / str(row["relative_path"])
        if not fpath.exists():
            raise FileNotFoundError(f"{label} missing: {fpath}")
        if os.lstat(fpath).st_size != int(row["size_bytes"]):
            raise AssertionError(f"{label} size changed: {fpath}")
        if sha256_file(fpath) != str(row["content_id"]):
            raise AssertionError(f"{label} SHA-256 changed: {fpath}")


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
        "code_fingerprint": get_code_fingerprint(),
        "git_commit": get_git_commit(),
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
        "code_fingerprint": get_code_fingerprint(),
        "git_commit": get_git_commit(),
        "started_at_utc": prev.get("started_at_utc", utc_now_iso()),
        "completed_at_utc": utc_now_iso(),
        "outputs": outputs,
        "output_checksums": checksums,
        "fingerprints": fingerprints or {},
        "metrics": metrics or {},
    }
    save_stage_status(output_root, data)


def verify_stage_checksums(
    output_root: Path,
    stage: str,
    expected_fingerprints: dict[str, Any] | None = None,
    check_code_fingerprint: bool = True,
) -> None:
    """Verify recorded outputs exist, match SHA-256 checksums, and match current fingerprints."""
    data = load_stage_status(output_root)
    entry = data.get("stages", {}).get(stage)
    if not entry or entry.get("status") != "completed":
        raise RuntimeError(f"Stage {stage} is not marked completed in stage_status.json.")

    if check_code_fingerprint and entry.get("code_fingerprint") != get_code_fingerprint():
        raise AssertionError(
            f"Stage {stage} code_fingerprint mismatch: stored={entry.get('code_fingerprint')}, "
            f"current={get_code_fingerprint()}"
        )

    if expected_fingerprints is not None:
        stored_fp = entry.get("fingerprints", {})
        for key, val in expected_fingerprints.items():
            if stored_fp.get(key) != val:
                raise AssertionError(
                    f"Stage {stage} fingerprint mismatch for '{key}': stored={stored_fp.get(key)}, expected={val}"
                )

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
    """Return True iff stage is completed, outputs exist, code_fingerprint & fingerprints match."""
    data = load_stage_status(output_root)
    entry = data.get("stages", {}).get(stage)
    if not entry or entry.get("status") != "completed":
        return False
    if entry.get("code_version") != __version__:
        return False
    if entry.get("code_fingerprint") != get_code_fingerprint():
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
            verify_stage_checksums(output_root, stage, expected_fingerprints=expected_fingerprints)
        except Exception:
            return False

    return True
