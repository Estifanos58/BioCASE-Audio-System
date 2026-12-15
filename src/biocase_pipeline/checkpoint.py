"""Checkpoint and stage status tracking for safe resume and verify-only runs."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from biocase_pipeline.io_utils import atomic_write_json

VALID_STAGE_KEYS = ("0", "1", "2", "3")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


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
        "started_at_utc": utc_now_iso(),
        "completed_at_utc": None,
        "outputs": [],
    }
    save_stage_status(output_root, data)


def mark_stage_completed(
    output_root: Path,
    stage: str,
    run_id: str,
    outputs: list[str],
    metrics: dict[str, Any] | None = None,
) -> None:
    """Record stage completion in stage_status.json."""
    data = load_stage_status(output_root)
    stages = data.setdefault("stages", {})
    prev = stages.get(stage, {})
    stages[stage] = {
        "status": "completed",
        "run_id": run_id,
        "started_at_utc": prev.get("started_at_utc", utc_now_iso()),
        "completed_at_utc": utc_now_iso(),
        "outputs": outputs,
        "metrics": metrics or {},
    }
    save_stage_status(output_root, data)


def is_stage_completed(output_root: Path, stage: str) -> bool:
    """Return True if stage is marked completed and all recorded outputs exist."""
    data = load_stage_status(output_root)
    entry = data.get("stages", {}).get(stage)
    if not entry or entry.get("status") != "completed":
        return False
    outputs = entry.get("outputs", [])
    if not outputs:
        return False
    return all((output_root / rel).exists() for rel in outputs)
