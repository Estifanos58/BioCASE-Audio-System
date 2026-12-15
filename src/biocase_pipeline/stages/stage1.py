"""Stage 1: Recursive inventory and identifiers."""

from __future__ import annotations

import logging
import os
import stat
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from biocase_pipeline.checkpoint import (
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_instance_id, make_root_id, sha256_file
from biocase_pipeline.io_utils import atomic_write_text, is_subpath, to_posix_rel, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage1")

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".wma", ".aiff", ".aif"}
SIDECAR_EXTENSIONS = {".json", ".csv", ".tsv", ".txt", ".xml", ".yaml", ".yml", ".srt", ".lab"}
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"}

FILES_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("root_id", pa.string()),
        ("relative_path", pa.string()),
        ("filename", pa.string()),
        ("extension", pa.string()),
        ("size_bytes", pa.int64()),
        ("mtime_utc", pa.string()),
        ("ctime_utc", pa.string()),
        ("folder_path", pa.string()),
        ("top_level_category", pa.string()),
        ("file_type", pa.string()),
        ("is_audio", pa.bool_()),
        ("is_symlink_or_junction", pa.bool_()),
        ("is_archive", pa.bool_()),
        ("content_id", pa.string()),
        ("inventory_status", pa.string()),
    ]
)

FOLDER_TAXONOMY_SCHEMA = pa.schema(
    [
        ("folder_path", pa.string()),
        ("top_level_category", pa.string()),
        ("file_count", pa.int64()),
        ("audio_file_count", pa.int64()),
        ("sidecar_file_count", pa.int64()),
        ("archive_file_count", pa.int64()),
        ("total_size_bytes", pa.int64()),
    ]
)

FILE_HASHES_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("content_id", pa.string()),
        ("size_bytes", pa.int64()),
        ("duplicate_byte_group_count", pa.int64()),
        ("is_exact_byte_duplicate", pa.bool_()),
    ]
)

STAGE1_OUTPUTS = [
    "facts/files.parquet",
    "facts/folder_taxonomy.parquet",
    "facts/file_hashes.parquet",
    "reports/inventory_report.md",
]


def _is_reparse_or_symlink(path: Path) -> bool:
    """Detect symlinks and Windows NTFS junctions/reparse points."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        return bool(attrs & reparse_flag)
    except OSError:
        return False


def _classify_file_type(ext: str) -> str:
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in SIDECAR_EXTENSIONS:
        return "sidecar"
    if ext in ARCHIVE_EXTENSIONS:
        return "archive"
    return "other"


def _ts_to_utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def _walk_root(primary_root: Path, traverse_external_symlinks: bool) -> tuple[list[Path], list[dict[str, str]]]:
    """Deterministically walk primary_root without following external symlinks/junctions."""
    discovered_files: list[Path] = []
    skipped_links: list[dict[str, str]] = []
    visited_dirs: set[Path] = set()

    for dirpath_str, dirnames, filenames in os.walk(primary_root, topdown=True, followlinks=False):
        dirpath = Path(dirpath_str)
        resolved_dir = dirpath.resolve()
        if resolved_dir in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(resolved_dir)

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            sub = dirpath / dname
            is_link = _is_reparse_or_symlink(sub)
            if is_link:
                target_resolved = sub.resolve()
                is_external = not is_subpath(target_resolved, primary_root)
                if not traverse_external_symlinks or is_external:
                    skipped_links.append(
                        {
                            "path": sub.relative_to(primary_root).as_posix(),
                            "reason": "external_or_disallowed_symlink_or_junction",
                        }
                    )
                    continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = dirpath / fname
            discovered_files.append(fpath)

    discovered_files.sort(key=lambda p: p.relative_to(primary_root).as_posix())
    return discovered_files, skipped_links


def _build_inventory_report(
    files_df: pd.DataFrame,
    folder_df: pd.DataFrame,
    hashes_df: pd.DataFrame,
    skipped_links: list[dict[str, str]],
    primary_root: Path,
    root_id: str,
) -> str:
    total_files = len(files_df)
    total_audio = int(files_df["is_audio"].sum()) if total_files else 0
    total_bytes = int(files_df["size_bytes"].sum()) if total_files else 0
    total_gb = total_bytes / (1024**3)
    unique_hashes = int(hashes_df["content_id"].nunique()) if total_files else 0
    dup_files = int(hashes_df["is_exact_byte_duplicate"].sum()) if total_files else 0

    ext_counts = files_df["extension"].value_counts().to_dict() if total_files else {}

    lines = [
        "# BioCASE Stage 1 Inventory Report",
        "",
        f"- **Root ID:** `{root_id}`",
        f"- **Primary Root:** `{primary_root}`",
        f"- **Total Files:** {total_files}",
        f"- **Audio Files:** {total_audio}",
        f"- **Total Size:** {total_gb:.3f} GB ({total_bytes:,} bytes)",
        f"- **Unique Content Hashes (SHA-256):** {unique_hashes}",
        f"- **Files in Exact Byte-Duplicate Groups:** {dup_files}",
        f"- **Skipped Symlinks/Junctions:** {len(skipped_links)}",
        "",
        "## Folder Categories (Fresh Scan)",
        "",
        "| Top-Level Category | Folder Path | Files | Audio Files | Size (MB) |",
        "|---|---|---:|---:|---:|",
    ]
    for _, row in folder_df.iterrows():
        size_mb = row["total_size_bytes"] / (1024**2)
        lines.append(
            f"| `{row['top_level_category']}` | `{row['folder_path']}` | "
            f"{row['file_count']} | {row['audio_file_count']} | {size_mb:.2f} |"
        )

    lines.extend(["", "## Extensions", "", "| Extension | Count |", "|---|---:|"])
    for ext, cnt in sorted(ext_counts.items()):
        lines.append(f"| `{ext or '(none)'}` | {cnt} |")

    if skipped_links:
        lines.extend(["", "## Skipped Symlinks / Junctions", ""])
        for item in skipped_links:
            lines.append(f"- `{item['path']}` ({item['reason']})")

    lines.append("")
    return "\n".join(lines)


def run_stage1(
    config: DatasetConfig,
    run_id: str,
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 1: recursive inventory, byte hashing, and stable identifiers."""
    primary_resolved, output_resolved = validate_roots(config)
    root_id = make_root_id(config.dataset_version, primary_resolved)

    if verify_only:
        missing = [rel for rel in STAGE1_OUTPUTS if not (output_resolved / rel).exists()]
        if missing:
            raise FileNotFoundError(f"Stage 1 verify-only failed; missing outputs: {missing}")
        if not is_stage_completed(output_resolved, "1"):
            raise RuntimeError("Stage 1 is not marked completed in stage_status.json.")
        files_df = pd.read_parquet(output_resolved / "facts/files.parquet")
        if not files_df["instance_id"].is_unique:
            raise AssertionError("files.parquet instance_id primary key is not unique!")
        LOGGER.info("Stage 1 verify-only passed (%d files).", len(files_df))
        return {"status": "verified", "total_files": len(files_df)}

    if dry_run:
        discovered_files, skipped_links = _walk_root(
            primary_resolved, config.paths.traverse_external_symlinks
        )
        LOGGER.info(
            "Stage 1 dry-run: discovered %d files (%d skipped links).",
            len(discovered_files),
            len(skipped_links),
        )
        return {
            "status": "dry_run_ok",
            "discovered_files": len(discovered_files),
            "skipped_links": len(skipped_links),
        }

    if resume and is_stage_completed(output_resolved, "1"):
        files_df = pd.read_parquet(output_resolved / "facts/files.parquet")
        LOGGER.info("Stage 1 already completed (%d files); skipping.", len(files_df))
        return {"status": "skipped_completed", "total_files": len(files_df)}

    mark_stage_started(output_resolved, "1", run_id)

    discovered_files, skipped_links = _walk_root(
        primary_resolved, config.paths.traverse_external_symlinks
    )
    LOGGER.info("Stage 1 walking complete: %d files discovered. Computing SHA-256 hashes...", len(discovered_files))

    records: list[dict[str, Any]] = []
    hash_counts: Counter[str] = Counter()

    for idx, fpath in enumerate(discovered_files, start=1):
        rel_posix = to_posix_rel(fpath, primary_resolved)
        parts = rel_posix.split("/")
        folder_path = "/".join(parts[:-1]) if len(parts) > 1 else "."
        top_level_category = parts[0] if len(parts) > 1 else "[ROOT]"
        ext = fpath.suffix.lower()
        file_type = _classify_file_type(ext)
        is_link = _is_reparse_or_symlink(fpath)
        st = os.lstat(fpath)

        if is_link and not config.paths.traverse_external_symlinks:
            content_id = ""
            inv_status = "skipped_symlink_or_junction"
        else:
            content_id = sha256_file(fpath)
            inv_status = "inventoried"
            hash_counts[content_id] += 1

        instance_id = make_instance_id(root_id, rel_posix)
        records.append(
            {
                "instance_id": instance_id,
                "root_id": root_id,
                "relative_path": rel_posix,
                "filename": fpath.name,
                "extension": ext,
                "size_bytes": int(st.st_size),
                "mtime_utc": _ts_to_utc_iso(st.st_mtime),
                "ctime_utc": _ts_to_utc_iso(st.st_ctime),
                "folder_path": folder_path,
                "top_level_category": top_level_category,
                "file_type": file_type,
                "is_audio": file_type == "audio",
                "is_symlink_or_junction": is_link,
                "is_archive": file_type == "archive",
                "content_id": content_id,
                "inventory_status": inv_status,
            }
        )
        if idx % 1000 == 0:
            LOGGER.info("Stage 1 hashed %d / %d files...", idx, len(discovered_files))

    files_df = pd.DataFrame(records)
    if not files_df["instance_id"].is_unique:
        raise AssertionError("Duplicate instance_id detected in Stage 1!")

    folder_rows = []
    for (fpath, top_cat), grp in files_df.groupby(["folder_path", "top_level_category"], sort=True):
        folder_rows.append(
            {
                "folder_path": fpath,
                "top_level_category": top_cat,
                "file_count": int(len(grp)),
                "audio_file_count": int(grp["is_audio"].sum()),
                "sidecar_file_count": int((grp["file_type"] == "sidecar").sum()),
                "archive_file_count": int(grp["is_archive"].sum()),
                "total_size_bytes": int(grp["size_bytes"].sum()),
            }
        )
    folder_df = pd.DataFrame(folder_rows)

    hash_rows = []
    for _, row in files_df.iterrows():
        cid = row["content_id"]
        grp_cnt = int(hash_counts[cid]) if cid else 0
        hash_rows.append(
            {
                "instance_id": row["instance_id"],
                "content_id": cid,
                "size_bytes": int(row["size_bytes"]),
                "duplicate_byte_group_count": grp_cnt,
                "is_exact_byte_duplicate": grp_cnt > 1,
            }
        )
    hashes_df = pd.DataFrame(hash_rows)

    write_parquet(files_df, output_resolved / "facts/files.parquet", schema=FILES_SCHEMA)
    write_parquet(folder_df, output_resolved / "facts/folder_taxonomy.parquet", schema=FOLDER_TAXONOMY_SCHEMA)
    write_parquet(hashes_df, output_resolved / "facts/file_hashes.parquet", schema=FILE_HASHES_SCHEMA)

    report_md = _build_inventory_report(
        files_df, folder_df, hashes_df, skipped_links, primary_resolved, root_id
    )
    atomic_write_text(output_resolved / "reports/inventory_report.md", report_md)

    metrics = {
        "total_files": int(len(files_df)),
        "audio_files": int(files_df["is_audio"].sum()),
        "unique_content_hashes": int(files_df["content_id"].nunique()),
        "exact_byte_duplicate_files": int(hashes_df["is_exact_byte_duplicate"].sum()),
    }
    mark_stage_completed(output_resolved, "1", run_id, outputs=STAGE1_OUTPUTS, metrics=metrics)
    LOGGER.info("Stage 1 completed: %s", metrics)
    return {"status": "completed", **metrics}
