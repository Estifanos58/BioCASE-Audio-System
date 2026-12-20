"""I/O, path validation, disk space, schema verification, and atomic write utilities."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml


def is_subpath(child: Path, parent: Path) -> bool:
    """Return True if child is equal to or nested inside parent."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def to_posix_rel(path: Path, root: Path) -> str:
    """Return normalized POSIX relative path from root without resolving symlinks on path."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        # Fallback if one side used non-canonical drive/case
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
        return Path(rel).as_posix()


def get_free_disk_bytes(path: Path) -> int:
    """Return free disk bytes for the drive/mount containing path (or nearest existing parent)."""
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return int(usage.free)


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write formatted JSON."""
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=False, default=str) + "\n")


def atomic_write_yaml(path: Path, data: Any) -> None:
    """Atomically write YAML."""
    atomic_write_text(path, yaml.safe_dump(data, sort_keys=False, allow_unicode=True))


def write_parquet(df: pd.DataFrame, path: Path, schema: pa.Schema | None = None) -> None:
    """Atomically write a pandas DataFrame to Parquet with optional explicit PyArrow schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    pq.write_table(table, tmp, compression="snappy")
    os.replace(tmp, path)


def verify_parquet_schema(path: Path, expected_schema: pa.Schema) -> pd.DataFrame:
    """Read a Parquet file and assert its column names and Arrow types match expected_schema."""
    table = pq.read_table(path)
    actual_fields = [(f.name, f.type) for f in table.schema]
    expected_fields = [(f.name, f.type) for f in expected_schema]
    if actual_fields != expected_fields:
        raise AssertionError(
            f"Schema mismatch in {path}:\n  actual={actual_fields}\n  expected={expected_fields}"
        )
    return table.to_pandas()


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds as compact human-readable text."""
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m{rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h{mins:02d}m{rem:02d}s"


class ProgressReporter:
    """Lightweight periodic progress logger emitting count/total, %, elapsed, rate, and ETA."""

    def __init__(
        self,
        logger: logging.Logger,
        stage: str,
        phase: str,
        total: int,
        every: int | None = None,
        min_interval_s: float = 15.0,
        unit: str = "items",
    ) -> None:
        self.logger = logger
        self.stage = stage
        self.phase = phase
        self.total = max(0, int(total))
        self.unit = unit
        self.min_interval_s = max(0.0, float(min_interval_s))
        if every is not None:
            self.every = max(1, int(every))
        elif self.total <= 0:
            self.every = 1
        elif self.total <= 10:
            self.every = 1
        else:
            self.every = max(1, self.total // 10)
        self.done = 0
        self.start_t = time.perf_counter()
        self.last_log_t = self.start_t
        self.logger.info(
            "Stage %s [%s] started (%d %s).",
            self.stage,
            self.phase,
            self.total,
            self.unit,
        )

    def update(self, step: int = 1, extra: str = "", force: bool = False) -> None:
        """Advance progress by step and emit a log line when due or complete."""
        self.done += step
        if self.total > 0:
            done_disp = min(self.done, self.total)
            is_final = self.done >= self.total
        else:
            done_disp = self.done
            is_final = False
        now = time.perf_counter()
        due_count = (self.done % self.every == 0)
        due_time = (now - self.last_log_t) >= self.min_interval_s
        if not (force or is_final or due_count or due_time):
            return
        self.last_log_t = now
        elapsed = max(1e-6, now - self.start_t)
        rate = self.done / elapsed
        suffix = f" | {extra}" if extra else ""
        if self.total > 0:
            pct = (100.0 * done_disp) / self.total
            eta_s = max(0.0, (self.total - done_disp) / rate) if rate > 0 else 0.0
            self.logger.info(
                "Stage %s [%s] %d/%d %s (%.1f%%) | elapsed=%s rate=%.2f/s eta=%s%s",
                self.stage,
                self.phase,
                done_disp,
                self.total,
                self.unit,
                pct,
                _format_duration(elapsed),
                rate,
                _format_duration(eta_s),
                suffix,
            )
        else:
            self.logger.info(
                "Stage %s [%s] %d %s | elapsed=%s rate=%.2f/s%s",
                self.stage,
                self.phase,
                done_disp,
                self.unit,
                _format_duration(elapsed),
                rate,
                suffix,
            )
