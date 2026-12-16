"""Deterministic stable identifier helpers for BioCASE Dataset v1."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 of a file with bounded memory."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_root_id(dataset_version: str, configured_root_id: str | None = None) -> str:
    """Create a relocation-independent root_id from dataset_version (or configured root_id)."""
    if configured_root_id:
        return configured_root_id
    digest = sha256_bytes(f"biocase:{dataset_version}:primary_unified_root".encode("utf-8"))[:12]
    return f"root_{digest}"


def make_instance_id(root_id: str, posix_rel_path: str) -> str:
    """Create a deterministic instance_id from root_id and normalized POSIX relative path."""
    digest = sha256_bytes(f"{root_id}:{posix_rel_path}".encode("utf-8"))[:20]
    return f"inst_{digest}"


def make_source_metadata_id(instance_id: str) -> str:
    """Create a deterministic source_metadata_id for an instance."""
    digest = sha256_bytes(f"srcmeta:{instance_id}".encode("utf-8"))[:20]
    return f"srcm_{digest}"


def make_recording_id(
    source_site: str,
    source_recording_id: str | None,
    content_id: str,
    source_id_verified: bool = False,
) -> tuple[str, str]:
    """Derive canonical recording_id and explicit derivation basis."""
    if source_site != "unknown" and source_recording_id:
        digest = sha256_bytes(f"rec:{source_site}:{source_recording_id}".encode("utf-8"))[:20]
        basis = (
            "verified_source_recording_id"
            if source_id_verified
            else "filename_derived_source_recording_id"
        )
        return f"rec_{digest}", basis
    digest = sha256_bytes(f"rec:content:{content_id}".encode("utf-8"))[:20]
    return f"rec_{digest}", "content_id_fallback_unresolved_source"
