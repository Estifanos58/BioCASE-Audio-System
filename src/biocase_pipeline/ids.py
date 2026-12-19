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


def make_link_id(left_id: str, right_id: str, relation_type: str, method: str) -> str:
    a, b = sorted((left_id, right_id))
    return f"lnk_{sha256_bytes(f'{a}|{b}|{relation_type}|{method}'.encode('utf-8'))[:20]}"


def make_hard_group_id(member_instance_ids: list[str]) -> str:
    joined = "|".join(sorted(set(member_instance_ids)))
    return f"hg_{sha256_bytes(joined.encode('utf-8'))[:20]}"


def make_session_cluster_id(basis_key: str) -> str:
    return f"sc_{sha256_bytes(f'session:{basis_key}'.encode('utf-8'))[:20]}"


def make_split_group_id(member_instance_ids: list[str]) -> str:
    joined = "|".join(sorted(set(member_instance_ids)))
    return f"sg_{sha256_bytes(f'splitgrp:{joined}'.encode('utf-8'))[:20]}"


def make_evidence_id(instance_id: str, source_layer: str, raw_key: str) -> str:
    return f"ev_{sha256_bytes(f'{instance_id}|{source_layer}|{raw_key}'.encode('utf-8'))[:20]}"


def make_target_label_id(entity_id: str, target_id: str, label_scope: str) -> str:
    return f"lbl_{sha256_bytes(f'{entity_id}|{target_id}|{label_scope}'.encode('utf-8'))[:20]}"


def make_review_item_id(entity_id: str, issue_type: str) -> str:
    return f"rev_{sha256_bytes(f'{entity_id}|{issue_type}'.encode('utf-8'))[:20]}"


def make_derivative_id(instance_id: str, sample_rate_hz: int, channels: int) -> str:
    return f"der_{sha256_bytes(f'{instance_id}|{sample_rate_hz}|{channels}'.encode('utf-8'))[:20]}"


def make_model_evidence_id(
    instance_id: str, model_id: str, start_sample: int, end_sample: int, label: str
) -> str:
    return f"mev_{sha256_bytes(f'{instance_id}|{model_id}|{start_sample}|{end_sample}|{label}'.encode('utf-8'))[:20]}"


def make_activity_id(instance_id: str, start_sample: int, end_sample: int) -> str:
    return f"act_{sha256_bytes(f'{instance_id}|{start_sample}|{end_sample}'.encode('utf-8'))[:20]}"


def make_negative_record_id(entity_id: str) -> str:
    return f"neg_{sha256_bytes(f'neg:{entity_id}'.encode('utf-8'))[:20]}"


def make_window_id(
    instance_id: str, sample_rate_hz: int, window_length_s: float, start_sample: int, end_sample: int
) -> str:
    return f"win_{sha256_bytes(f'{instance_id}|{sample_rate_hz}|{window_length_s:.3f}|{start_sample}|{end_sample}'.encode('utf-8'))[:20]}"
