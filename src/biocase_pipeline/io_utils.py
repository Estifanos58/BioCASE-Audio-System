"""I/O, path validation, disk space, schema verification, and atomic write utilities."""

from __future__ import annotations

import json
import os
import shutil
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
