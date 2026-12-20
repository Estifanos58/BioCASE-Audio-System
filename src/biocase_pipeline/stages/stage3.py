"""Stage 3: Download-site provenance, embedded/sidecar metadata, and licensing."""

from __future__ import annotations

import csv
import json
import logging
import re
import struct
from pathlib import Path
from typing import Any

import mutagen
import pandas as pd
import pyarrow as pa

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_inventoried_files_integrity,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig, FormalUseConfig
from biocase_pipeline.ids import make_recording_id, make_source_metadata_id, sha256_file
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage3")

XC_FILENAME_RE = re.compile(r"__xc__XC(\d+)\.(?:wav|mp3|flac|ogg)$", re.IGNORECASE)
XC_URL_RE = re.compile(r"xeno-canto\.org/(\d+)", re.IGNORECASE)
ESC50_FILENAME_RE = re.compile(r"__esc50__(\d+)-(\d+)-([A-Za-z])-(\d+)\.wav$", re.IGNORECASE)
RW_FILENAME_RE = re.compile(r"__(rwtrain|rwtest)__(.+)\.(?:wav|mp3|flac|ogg)$", re.IGNORECASE)
RW_TOKEN_STD_RE = re.compile(
    r"^(?:(ei\d+)_)?(?:sel_?(\d+(?:_\d+)?)_)?(?:(ch\d+(?:-\d+)?)_)?(\d{6})_(\d{6})_(\d+)\.(?:wav|mp3|flac|ogg)$",
    re.IGNORECASE,
)
RW_TOKEN_CONCAT_RE = re.compile(
    r"^(?:(ei\d+)_)?sel_?(\d{1,4}?)(\d{6})_(\d{6})_(\d+)\.(?:wav|mp3|flac|ogg)$",
    re.IGNORECASE,
)
CC_LICENSE_RE = re.compile(r"(CC0(?:\s+1\.0)?|CC\s+BY(?:-[A-Z]{2})*(?:\s+\d\.\d)?)", re.IGNORECASE)
CC_URL_RE = re.compile(
    r"creativecommons\.org/(?:licenses/(by(?:-[a-z]{2})*)/(\d+\.\d+)|publicdomain/zero/(\d+\.\d+))",
    re.IGNORECASE,
)
URL_RE = re.compile(r"(?:https?:)?//[^\s<>\"']+")

# Encoder / software / technical tags must NOT count as provenance evidence
NON_PROVENANCE_TAG_KEYS = {
    "TSSE",
    "TENC",
    "ISFT",
    "RIFF_INFO:ISFT",
    "TXXX:SOFTWARE",
    "TXXX:ENCODER",
    "ENCODER",
    "SOFTWARE",
}

STAGE3_SIDECAR_EXTENSIONS = {".json", ".csv", ".tsv"}

STAGE3_OUTPUTS = [
    "facts/source_metadata.parquet",
    "facts/source_recordings.parquet",
    "facts/license_attribution.parquet",
    "facts/unresolved_provenance.parquet",
    "reports/provenance_coverage_report.md",
]

SOURCE_METADATA_SCHEMA = pa.schema(
    [
        ("source_metadata_id", pa.string()),
        ("instance_id", pa.string()),
        ("recording_id", pa.string()),
        ("recording_id_basis", pa.string()),
        ("source_id_verification_status", pa.string()),
        ("parent_recording_id", pa.string()),
        ("folder_category", pa.string()),
        ("source_site", pa.string()),
        ("source_dataset", pa.string()),
        ("source_recording_id", pa.string()),
        ("raw_source_tag", pa.string()),
        ("raw_filename_token", pa.string()),
        ("raw_ei_token", pa.string()),
        ("raw_selection_token", pa.string()),
        ("raw_date_token", pa.string()),
        ("raw_time_token", pa.string()),
        ("raw_channel_token", pa.string()),
        ("raw_tail_token", pa.string()),
        ("raw_session_candidate_key", pa.string()),
        ("cross_split_weak_date_overlap", pa.bool_()),
        ("cross_split_session_candidate", pa.bool_()),
        ("cross_split_token_candidate", pa.bool_()),
        ("cross_split_evidence_tier", pa.string()),
        ("cross_split_evidence_detail", pa.string()),
        ("esc50_fold", pa.int64()),
        ("esc50_freesound_id", pa.string()),
        ("esc50_take", pa.string()),
        ("esc50_class_id", pa.int64()),
        ("source_page_url", pa.string()),
        ("source_file_url", pa.string()),
        ("source_label", pa.string()),
        ("recordist", pa.string()),
        ("recording_date", pa.string()),
        ("locality", pa.string()),
        ("vocalization_type", pa.string()),
        ("also_species", pa.string()),
        ("has_embedded_tags", pa.bool_()),
        ("has_sidecar_metadata", pa.bool_()),
        ("has_external_manifest", pa.bool_()),
        ("license", pa.string()),
        ("compilation_license", pa.string()),
        ("license_url", pa.string()),
        ("attribution", pa.string()),
        ("provenance_method", pa.string()),
        ("provenance_confidence", pa.float64()),
        ("provenance_conflict_flag", pa.bool_()),
        ("evidence_detail", pa.string()),
        ("formal_use_status", pa.string()),
        ("formal_use_evidence", pa.string()),
    ]
)

SOURCE_RECORDINGS_SCHEMA = pa.schema(
    [
        ("recording_id", pa.string()),
        ("recording_id_basis", pa.string()),
        ("source_id_verification_status", pa.string()),
        ("parent_recording_id", pa.string()),
        ("raw_ei_token", pa.string()),
        ("raw_selection_token", pa.string()),
        ("raw_date_token", pa.string()),
        ("raw_time_token", pa.string()),
        ("raw_channel_token", pa.string()),
        ("raw_tail_token", pa.string()),
        ("raw_session_candidate_key", pa.string()),
        ("cross_split_weak_date_overlap", pa.bool_()),
        ("cross_split_session_candidate", pa.bool_()),
        ("cross_split_token_candidate", pa.bool_()),
        ("cross_split_evidence_tier", pa.string()),
        ("instance_id", pa.string()),
        ("source_site", pa.string()),
        ("source_dataset", pa.string()),
        ("source_recording_id", pa.string()),
        ("esc50_fold", pa.int64()),
        ("esc50_freesound_id", pa.string()),
        ("esc50_take", pa.string()),
        ("esc50_class_id", pa.int64()),
        ("source_page_url", pa.string()),
        ("source_label", pa.string()),
        ("recordist", pa.string()),
        ("recording_date", pa.string()),
        ("locality", pa.string()),
    ]
)

LICENSE_ATTRIBUTION_SCHEMA = pa.schema(
    [
        ("source_metadata_id", pa.string()),
        ("instance_id", pa.string()),
        ("source_site", pa.string()),
        ("source_dataset", pa.string()),
        ("license", pa.string()),
        ("compilation_license", pa.string()),
        ("license_url", pa.string()),
        ("attribution", pa.string()),
        ("formal_use_status", pa.string()),
        ("formal_use_evidence", pa.string()),
    ]
)


def _repair_mojibake(text: str) -> str:
    """Repair common UTF-8 bytes mis-decoded as Latin-1 in legacy ID3 frames without altering valid text."""
    if not text or not any(128 <= ord(ch) <= 255 for ch in text):
        return text
    if any(ord(ch) > 255 for ch in text):
        return text
    try:
        fixed = text.encode("latin-1").decode("utf-8")
        return fixed if fixed != text else text
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def _is_non_provenance_tag(key: str) -> bool:
    """Return True for encoder/software tags (e.g. ISFT, TSSE, TENC) that are not provenance evidence."""
    return key.strip().upper() in NON_PROVENANCE_TAG_KEYS


def _extract_cc_license(text: str) -> str | None:
    """Extract normalized Creative Commons license name from text or creativecommons.org URL."""
    if not text:
        return None
    m_url = CC_URL_RE.search(text)
    if m_url:
        if m_url.group(3):
            return f"CC0 {m_url.group(3)}"
        if m_url.group(1) and m_url.group(2):
            return f"CC {m_url.group(1).upper()} {m_url.group(2)}"
    m_cc = CC_LICENSE_RE.search(text)
    if m_cc:
        return re.sub(r"\s+", " ", m_cc.group(1).upper()).strip()
    return None


def _normalize_url(raw_url: str | None) -> str | None:
    if not raw_url:
        return None
    s = raw_url.strip()
    if s.startswith("//"):
        return f"https:{s}"
    return s


def _extract_wav_info_tags(path: Path) -> dict[str, str]:
    """Read RIFF LIST/INFO metadata chunks from WAV files without modifying them."""
    if path.suffix.lower() != ".wav":
        return {}
    tags: dict[str, str] = {}
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return {}
            while True:
                chunk_hdr = fh.read(8)
                if len(chunk_hdr) < 8:
                    break
                chunk_id = chunk_hdr[:4]
                chunk_size = struct.unpack("<I", chunk_hdr[4:8])[0]
                if chunk_id == b"LIST":
                    list_type = fh.read(4)
                    remaining = max(0, chunk_size - 4)
                    if list_type == b"INFO" and remaining <= 1024 * 1024:
                        info_bytes = fh.read(remaining)
                        pos = 0
                        while pos + 8 <= len(info_bytes):
                            sub_id = info_bytes[pos : pos + 4].decode("ascii", errors="replace")
                            sub_sz = struct.unpack("<I", info_bytes[pos + 4 : pos + 8])[0]
                            pos += 8
                            val_raw = info_bytes[pos : pos + sub_sz]
                            val = val_raw.rstrip(b"\x00").decode("utf-8", errors="replace").strip()
                            if val:
                                tags[f"RIFF_INFO:{sub_id}"] = _repair_mojibake(val)
                            pos += sub_sz + (sub_sz & 1)
                    else:
                        fh.seek(remaining, 1)
                else:
                    fh.seek(chunk_size + (chunk_size & 1), 1)
    except OSError:
        return {}
    return tags


def _extract_embedded_tags(path: Path) -> tuple[dict[str, str], dict[str, str], str | None]:
    """Read embedded tags via mutagen + RIFF LIST/INFO, separating provenance tags from encoder-only tags."""
    all_tags: dict[str, str] = {}
    read_err: str | None = None
    try:
        mf = mutagen.File(path)
    except Exception as exc:
        mf = None
        read_err = f"mutagen_read_error:{exc}"
    if mf is not None and getattr(mf, "tags", None):
        try:
            for key, val in mf.tags.items():
                k_str = str(key)
                if hasattr(val, "text"):
                    v_str = "; ".join(str(x) for x in val.text)
                elif hasattr(val, "url"):
                    v_str = str(val.url)
                elif isinstance(val, (list, tuple)):
                    v_str = "; ".join(str(x) for x in val)
                else:
                    v_str = str(val)
                cleaned = _repair_mojibake(v_str.strip())
                if cleaned:
                    all_tags[k_str] = cleaned
        except Exception as exc:
            read_err = f"mutagen_tag_iter_error:{exc}"

    all_tags.update(_extract_wav_info_tags(path))
    prov_tags: dict[str, str] = {}
    encoder_tags: dict[str, str] = {}
    for k, v in all_tags.items():
        if _is_non_provenance_tag(k):
            encoder_tags[k] = v
        else:
            prov_tags[k] = v
    return prov_tags, encoder_tags, read_err


def _get_relevant_sidecars_df(files_df: pd.DataFrame) -> pd.DataFrame:
    """Return inventoried sidecar rows consumed by Stage 3 (.json, .csv, .tsv)."""
    if files_df.empty:
        return files_df
    ext_lower = files_df["extension"].astype(str).str.lower()
    return files_df[
        (files_df["file_type"] == "sidecar")
        & (files_df["inventory_status"] == "inventoried")
        & (ext_lower.isin(STAGE3_SIDECAR_EXTENSIONS))
    ]


def _verify_stage3_source_integrity(files_df: pd.DataFrame, primary_resolved: Path) -> None:
    """Verify audio files and relevant sidecars still match Stage 1 recorded sizes and SHA-256 hashes."""
    if files_df.empty:
        return
    audio_rows = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")]
    sidecar_rows = _get_relevant_sidecars_df(files_df)
    verify_inventoried_files_integrity(audio_rows, primary_resolved, label="Source audio file")
    verify_inventoried_files_integrity(sidecar_rows, primary_resolved, label="Source sidecar file")


def _load_sidecar_index(files_df: pd.DataFrame, primary_root: Path) -> dict[str, dict[str, Any]]:
    """Load per-file JSON sidecars and CSV/TSV/JSON manifests indexed by relative_path or filename."""
    index: dict[str, dict[str, Any]] = {}
    sidecars = _get_relevant_sidecars_df(files_df)
    if sidecars.empty:
        return index

    for _, srow in sidecars.iterrows():
        rel = str(srow["relative_path"])
        spath = primary_root / rel
        ext = str(srow["extension"]).lower()
        try:
            if ext == ".json":
                payload = json.loads(spath.read_text(encoding="utf-8"))
                if isinstance(payload, dict):
                    stem_key = rel[:-5] if rel.endswith(".json") else rel
                    index[stem_key] = payload
                    if "relative_path" in payload:
                        index[str(payload["relative_path"])] = payload
                elif isinstance(payload, list):
                    for item in payload:
                        if isinstance(item, dict):
                            key = str(item.get("relative_path") or item.get("filename") or "")
                            if key:
                                index[key] = item
            elif ext in {".csv", ".tsv"}:
                delim = "\t" if ext == ".tsv" else ","
                with spath.open("r", encoding="utf-8", errors="replace", newline="") as fh:
                    reader = csv.DictReader(fh, delimiter=delim)
                    for item in reader:
                        key = str(item.get("relative_path") or item.get("filename") or "").strip()
                        if key:
                            index[key] = {k: v for k, v in item.items() if v not in (None, "")}
        except Exception as exc:
            LOGGER.warning("Failed to parse sidecar %s: %s", rel, exc)
    return index


def _parse_xc_comment(comment: str) -> dict[str, str | None]:
    """Parse Xeno-canto ID3 COMM string formatted with ' // ' fields."""
    parts = [p.strip() for p in comment.split("//") if p.strip()]
    locality = parts[1] if len(parts) >= 2 and not parts[1].lower().startswith("also:") else None
    rec_date = None
    voc_type = None
    also_sp = None
    date_part_idx: int | None = None
    for idx, part in enumerate(parts):
        m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", part)
        if m_date and rec_date is None:
            rec_date = m_date.group(1)
            date_part_idx = idx
        elif part.lower().startswith("also:"):
            also_sp = part[5:].strip() or None
        elif part.lower() in {"song", "call", "alarm call", "flight call", "subsong", "begging call"}:
            voc_type = part

    # In standard XC comments, the segment immediately after the date/time field carries vocalization type
    if voc_type is None and date_part_idx is not None and date_part_idx + 1 < len(parts):
        cand = parts[date_part_idx + 1]
        if (
            cand
            and not cand.lower().startswith("also:")
            and "playback-used:" not in cand.lower()
            and "bird-seen:" not in cand.lower()
        ):
            voc_type = cand

    return {
        "locality": locality,
        "recording_date": rec_date,
        "vocalization_type": voc_type,
        "also_species": also_sp,
    }


def _valid_yymmdd_hhmmss(d_tok: str, t_tok: str) -> bool:
    """Validate plausibility of 6-digit YYMMDD and HHMMSS filename tokens."""
    if len(d_tok) != 6 or len(t_tok) != 6:
        return False
    mm = int(d_tok[2:4])
    dd = int(d_tok[4:6])
    hh = int(t_tok[0:2])
    mi = int(t_tok[2:4])
    ss = int(t_tok[4:6])
    return 1 <= mm <= 12 and 1 <= dd <= 31 and 0 <= hh <= 23 and 0 <= mi <= 59 and 0 <= ss <= 59


def _parse_rw_tokens(tok_full: str) -> dict[str, str | None] | None:
    """Parse RW filename tokens without inventing missing channel/selection/ei values."""
    m_std = RW_TOKEN_STD_RE.match(tok_full)
    if m_std:
        ei_tok, sel_tok, ch_tok, d_tok, t_tok, tail_tok = m_std.groups()
        if _valid_yymmdd_hhmmss(d_tok, t_tok):
            return {
                "ei_token": ei_tok,
                "selection_token": sel_tok,
                "channel_token": ch_tok,
                "date_token": d_tok,
                "time_token": t_tok,
                "tail_token": tail_tok,
            }
    m_cat = RW_TOKEN_CONCAT_RE.match(tok_full)
    if m_cat:
        ei_tok, sel_tok, d_tok, t_tok, tail_tok = m_cat.groups()
        if _valid_yymmdd_hhmmss(d_tok, t_tok):
            return {
                "ei_token": ei_tok,
                "selection_token": sel_tok or None,
                "channel_token": None,
                "date_token": d_tok,
                "time_token": t_tok,
                "tail_token": tail_tok,
            }
    return None


def _validate_formal_use_status(
    raw_status: Any,
    formal_use_cfg: FormalUseConfig,
    evidence_parts: list[str],
    source_label: str = "manifest",
) -> str:
    """Validate formal_use_status strictly against status_enum; invalid/missing coerces to default unresolved."""
    default_status = formal_use_cfg.default_unverified_source_status
    if raw_status is None or (isinstance(raw_status, float) and pd.isna(raw_status)):
        return default_status
    s = str(raw_status).strip()
    if not s:
        return default_status
    if s in set(formal_use_cfg.status_enum):
        return s
    evidence_parts.append(f"invalid_formal_use_status_{source_label}:{s!r}->{default_status}")
    return default_status


def _normalize_manifest_rel(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _load_external_provenance_manifest(manifest_path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load and validate an external provenance manifest (.json, .csv, .tsv, .parquet)."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"External provenance manifest not found: {manifest_path}")
    ext = manifest_path.suffix.lower()
    records: list[dict[str, Any]] = []

    if ext == ".json":
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            for idx, item in enumerate(payload):
                if not isinstance(item, dict):
                    raise ValueError(f"External manifest JSON list element {idx} must be an object.")
                records.append(item)
        elif isinstance(payload, dict):
            if "records" in payload and isinstance(payload["records"], list):
                for idx, item in enumerate(payload["records"]):
                    if not isinstance(item, dict):
                        raise ValueError(f"External manifest JSON record {idx} must be an object.")
                    records.append(item)
            else:
                for key, item in payload.items():
                    if not isinstance(item, dict):
                        raise ValueError(f"External manifest JSON entry '{key}' must be an object.")
                    merged = dict(item)
                    if "instance_id" not in merged and "relative_path" not in merged and "content_id" not in merged:
                        if str(key).startswith("inst_"):
                            merged["instance_id"] = str(key)
                        else:
                            merged["relative_path"] = str(key)
                    records.append(merged)
        else:
            raise ValueError(f"Unsupported JSON structure in external provenance manifest: {manifest_path}")
    elif ext in {".csv", ".tsv"}:
        delim = "\t" if ext == ".tsv" else ","
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            if reader.fieldnames is None:
                raise ValueError(f"External manifest has no header row: {manifest_path}")
            for row in reader:
                cleaned = {k: v for k, v in row.items() if k is not None and v not in (None, "")}
                if cleaned:
                    records.append(cleaned)
    elif ext == ".parquet":
        df = pd.read_parquet(manifest_path)
        for rec in df.to_dict(orient="records"):
            cleaned = {k: v for k, v in rec.items() if v is not None and not (isinstance(v, float) and pd.isna(v))}
            if cleaned:
                records.append(cleaned)
    else:
        raise ValueError(f"Unsupported external provenance manifest format '{ext}': {manifest_path}")

    by_instance: dict[str, dict[str, Any]] = {}
    by_rel: dict[str, dict[str, Any]] = {}
    by_cid: dict[str, dict[str, Any]] = {}

    for idx, rec in enumerate(records):
        iid = str(rec.get("instance_id") or "").strip()
        rel = _normalize_manifest_rel(rec.get("relative_path"))
        cid = str(rec.get("content_id") or "").strip()
        if not (iid or rel or cid):
            raise ValueError(
                f"External provenance manifest row {idx} must specify instance_id, relative_path, or content_id."
            )
        norm_rec = dict(rec)
        if iid:
            if iid in by_instance:
                raise ValueError(f"Duplicate instance_id '{iid}' in external provenance manifest: {manifest_path}")
            by_instance[iid] = norm_rec
        if rel:
            norm_rec["relative_path"] = rel
            if rel in by_rel:
                raise ValueError(f"Duplicate relative_path '{rel}' in external provenance manifest: {manifest_path}")
            by_rel[rel] = norm_rec
        if cid and not iid and not rel:
            if cid in by_cid:
                raise ValueError(f"Duplicate content_id '{cid}' in external provenance manifest: {manifest_path}")
            by_cid[cid] = norm_rec

    return {"by_instance_id": by_instance, "by_relative_path": by_rel, "by_content_id": by_cid}


def _lookup_external_manifest(
    ext_index: dict[str, dict[str, dict[str, Any]]] | None,
    instance_id: str,
    rel_path: str,
    content_id: str,
) -> dict[str, Any]:
    if not ext_index:
        return {}
    return (
        ext_index["by_instance_id"].get(instance_id)
        or ext_index["by_relative_path"].get(rel_path)
        or ext_index["by_content_id"].get(content_id)
        or {}
    )


def _lookup_sidecar(
    sidecar_index: dict[str, dict[str, Any]],
    rel_path: str,
    filename: str,
) -> dict[str, Any]:
    if not sidecar_index:
        return {}
    stem_rel = rel_path.rsplit(".", 1)[0] if "." in rel_path else rel_path
    return (
        sidecar_index.get(rel_path)
        or sidecar_index.get(stem_rel)
        or sidecar_index.get(filename)
        or {}
    )


def _record_if_conflict(
    field_name: str,
    val_a: str | None,
    val_b: str | None,
    evidence_parts: list[str],
) -> bool:
    """Return True and log evidence if two non-empty metadata values disagree."""
    if not val_a or not val_b:
        return False
    if val_a.strip().lower() != val_b.strip().lower():
        evidence_parts.append(f"conflict:{field_name}({val_a!r}!={val_b!r})")
        return True
    return False


def _opt_str(val: Any) -> str | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip()
    return s or None


def _resolve_provenance_one(
    row: pd.Series,
    file_path: Path,
    sidecar_index: dict[str, dict[str, Any]],
    formal_use_cfg: FormalUseConfig | None = None,
    external_manifest_index: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Identify source provenance from manifest, sidecar, embedded, and filename evidence without hiding conflicts."""
    fu_cfg = formal_use_cfg or FormalUseConfig(
        status_enum=["permitted", "pending", "not_permitted", "unknown"],
        allowed_statuses_for_formal_splits=["permitted"],
    )
    instance_id = str(row["instance_id"])
    content_id = str(row["content_id"])
    rel_path = str(row["relative_path"])
    filename = str(row["filename"])
    folder_category = str(row["top_level_category"])

    tags, encoder_tags, tag_read_err = _extract_embedded_tags(file_path)
    sidecar = _lookup_sidecar(sidecar_index, rel_path, filename)
    ext_rec = _lookup_external_manifest(external_manifest_index, instance_id, rel_path, content_id)

    has_tags = bool(tags)
    has_sidecar = bool(sidecar)
    has_external_manifest = bool(ext_rec)
    evidence_detail_parts: list[str] = []
    conflict_flag = False

    if tag_read_err:
        evidence_detail_parts.append(tag_read_err)
    if not has_tags and encoder_tags:
        evidence_detail_parts.append(f"ignored_encoder_tags_only:{','.join(sorted(encoder_tags.keys()))}")

    # Validate external manifest content_id correspondence if supplied
    manifest_cid_mismatch = False
    ext_cid = _opt_str(ext_rec.get("content_id"))
    if has_external_manifest and ext_cid and ext_cid != content_id:
        manifest_cid_mismatch = True
        conflict_flag = True
        evidence_detail_parts.append(f"conflict:manifest_content_id({ext_cid!r}!={content_id!r})")

    ext_site = _opt_str(ext_rec.get("source_site")) if not manifest_cid_mismatch else None
    ext_dataset = _opt_str(ext_rec.get("source_dataset")) if not manifest_cid_mismatch else None
    ext_rec_id = _opt_str(ext_rec.get("source_recording_id")) if not manifest_cid_mismatch else None
    ext_label = _opt_str(ext_rec.get("source_label")) if not manifest_cid_mismatch else None
    ext_recordist = _opt_str(ext_rec.get("recordist")) if not manifest_cid_mismatch else None
    ext_license = _opt_str(ext_rec.get("license")) if not manifest_cid_mismatch else None
    ext_date = _opt_str(ext_rec.get("recording_date")) if not manifest_cid_mismatch else None

    xc_fn_match = XC_FILENAME_RE.search(filename)
    woaf = tags.get("WOAF", "") or _opt_str(ext_rec.get("source_page_url")) or _opt_str(sidecar.get("source_page_url")) or ""
    comm_str = tags.get("COMM::eng", "") or tags.get("RIFF_INFO:ICMT", "")
    xc_url_match = XC_URL_RE.search(woaf) or XC_URL_RE.search(comm_str)
    talb = tags.get("TALB", "").strip().lower()

    esc_match = ESC50_FILENAME_RE.search(filename)
    rw_match = RW_FILENAME_RE.search(filename)

    emb_label = tags.get("TIT2") or tags.get("RIFF_INFO:INAM") or tags.get("TXXX:Species") or None
    emb_recordist = tags.get("TPE1") or tags.get("RIFF_INFO:IART") or None
    emb_date = tags.get("RIFF_INFO:ICRD") or tags.get("TDRC") or None
    emb_locality = tags.get("TXXX:Location") or None
    emb_tcop = tags.get("TCOP") or tags.get("RIFF_INFO:ICOP") or None
    emb_wcop = tags.get("WCOP") or None

    license_url: str | None = _opt_str(ext_rec.get("license_url")) or _opt_str(sidecar.get("license_url"))
    if emb_wcop:
        if URL_RE.search(emb_wcop):
            license_url = license_url or _normalize_url(emb_wcop)
        elif not emb_tcop:
            emb_tcop = emb_wcop

    emb_license: str | None = None
    for cand in (emb_wcop or "", emb_tcop or "", comm_str):
        emb_license = _extract_cc_license(cand)
        if emb_license:
            break

    sc_site = _opt_str(sidecar.get("source_site"))
    sc_dataset = _opt_str(sidecar.get("source_dataset"))
    sc_rec_id = _opt_str(sidecar.get("source_recording_id"))
    sc_label = _opt_str(sidecar.get("source_label"))
    sc_recordist = _opt_str(sidecar.get("recordist"))
    sc_license = _opt_str(sidecar.get("license"))
    sc_date = _opt_str(sidecar.get("recording_date"))

    source_site = ext_site or sc_site or "unknown"
    source_dataset = ext_dataset or sc_dataset or "unknown"
    source_recording_id: str | None = ext_rec_id or sc_rec_id
    parent_recording_id: str | None = (
        (_opt_str(ext_rec.get("parent_recording_id")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("parent_recording_id"))
    )
    raw_source_tag: str | None = None
    raw_filename_token: str | None = None
    raw_ei_token: str | None = None
    raw_selection_token: str | None = None
    raw_date_token: str | None = None
    raw_time_token: str | None = None
    raw_channel_token: str | None = None
    raw_tail_token: str | None = None
    raw_session_candidate_key: str | None = None
    esc50_fold: int | None = None
    esc50_freesound_id: str | None = None
    esc50_take: str | None = None
    esc50_class_id: int | None = None
    source_page_url: str | None = _normalize_url(
        (_opt_str(ext_rec.get("source_page_url")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("source_page_url"))
        or (_opt_str(tags.get("WOAF")) if tags.get("WOAF") else None)
    )
    source_file_url: str | None = _normalize_url(
        (_opt_str(ext_rec.get("source_file_url")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("source_file_url"))
    )
    source_label: str | None = ext_label or sc_label or emb_label
    recordist: str | None = ext_recordist or sc_recordist or emb_recordist
    recording_date: str | None = ext_date or sc_date or emb_date
    locality: str | None = (
        (_opt_str(ext_rec.get("locality")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("locality"))
        or emb_locality
    )
    vocalization_type: str | None = (
        (_opt_str(ext_rec.get("vocalization_type")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("vocalization_type"))
    )
    also_species: str | None = (
        (_opt_str(ext_rec.get("also_species")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("also_species"))
    )
    license_str = ext_license or sc_license or emb_license or "unknown"
    compilation_license: str | None = (
        (_opt_str(ext_rec.get("compilation_license")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("compilation_license"))
    )
    attribution: str | None = (
        (_opt_str(ext_rec.get("attribution")) if not manifest_cid_mismatch else None)
        or _opt_str(sidecar.get("attribution"))
        or emb_tcop
        or emb_wcop
    )
    provenance_method = "unresolved"
    provenance_confidence = 0.0
    source_id_verification_status = "unresolved"

    # Validate formal_use_status against explicit config status_enum
    raw_fu_ext = None if manifest_cid_mismatch else ext_rec.get("formal_use_status")
    raw_fu_sc = sidecar.get("formal_use_status")
    if raw_fu_ext is not None and str(raw_fu_ext).strip() != "":
        formal_use_status = _validate_formal_use_status(raw_fu_ext, fu_cfg, evidence_detail_parts, "external_manifest")
        formal_use_evidence = (
            _opt_str(ext_rec.get("formal_use_evidence"))
            or f"external_provenance_manifest:status={formal_use_status}"
        )
    elif raw_fu_sc is not None and str(raw_fu_sc).strip() != "":
        formal_use_status = _validate_formal_use_status(raw_fu_sc, fu_cfg, evidence_detail_parts, "sidecar")
        formal_use_evidence = (
            _opt_str(sidecar.get("formal_use_evidence"))
            or f"sidecar_manifest:status={formal_use_status}"
        )
    else:
        formal_use_status = fu_cfg.default_unverified_source_status
        formal_use_evidence = "no_verified_license_or_owner_decision"

    # Preserve conflicts across external manifest, sidecar, and embedded metadata
    for fld, va, vb in [
        ("source_site", ext_site, sc_site),
        ("source_recording_id", ext_rec_id, sc_rec_id),
        ("source_label", ext_label or sc_label, emb_label),
        ("source_label_manifest_vs_sidecar", ext_label, sc_label),
        ("recordist", ext_recordist or sc_recordist, emb_recordist),
        ("recordist_manifest_vs_sidecar", ext_recordist, sc_recordist),
        ("license", ext_license or sc_license, emb_license),
        ("license_manifest_vs_sidecar", ext_license, sc_license),
        ("recording_date", ext_date or sc_date, emb_date),
    ]:
        if _record_if_conflict(fld, va, vb, evidence_detail_parts):
            conflict_flag = True

    if has_external_manifest and not manifest_cid_mismatch:
        evidence_detail_parts.append("external_provenance_manifest")
        if ext_site and ext_site != "unknown":
            provenance_method = "external_provenance_manifest"
            provenance_confidence = 0.98 if not conflict_flag else 0.65
            if ext_rec_id:
                source_id_verification_status = "independently_verified"

    if has_sidecar:
        evidence_detail_parts.append("sidecar_manifest")
        if sc_site and sc_site != "unknown" and provenance_method == "unresolved":
            provenance_method = "sidecar_manifest"
            provenance_confidence = 0.95 if not conflict_flag else 0.65
            if sc_rec_id:
                source_id_verification_status = "independently_verified"

    if xc_fn_match or xc_url_match or talb == "xeno-canto":
        if _record_if_conflict("source_site", ext_site or sc_site, "xeno-canto", evidence_detail_parts):
            conflict_flag = True
        else:
            source_site = "xeno-canto"
            if source_dataset == "unknown":
                source_dataset = "xeno-canto"

        fn_id = f"XC{xc_fn_match.group(1)}" if xc_fn_match else None
        tag_id = f"XC{xc_url_match.group(1)}" if xc_url_match else None
        ref_id = ext_rec_id or sc_rec_id

        if _record_if_conflict("source_recording_id", fn_id, tag_id, evidence_detail_parts):
            conflict_flag = True
        if _record_if_conflict("source_recording_id", ref_id, fn_id or tag_id, evidence_detail_parts):
            conflict_flag = True

        xc_id = ref_id or tag_id or fn_id
        if xc_id:
            source_recording_id = xc_id
            if xc_id.upper().startswith("XC"):
                source_page_url = source_page_url or f"https://xeno-canto.org/{xc_id[2:]}"

        if has_external_manifest and not manifest_cid_mismatch and (ext_rec_id or ext_site == "xeno-canto"):
            provenance_method = "external_provenance_manifest"
            provenance_confidence = 0.99 if not conflict_flag else 0.60
            source_id_verification_status = "independently_verified"
        elif has_sidecar and (sc_rec_id or sc_site == "xeno-canto"):
            provenance_method = "sidecar_manifest"
            provenance_confidence = 0.96 if not conflict_flag else 0.60
            source_id_verification_status = "independently_verified"
        elif fn_id and (tag_id or talb == "xeno-canto"):
            provenance_method = "embedded_id3_and_filename_id"
            provenance_confidence = 0.98 if not conflict_flag else 0.60
            evidence_detail_parts.append("filename_xc_id+id3_tags")
            source_id_verification_status = "independently_verified"
        elif fn_id:
            provenance_method = "filename_source_id_pattern"
            provenance_confidence = 0.85
            evidence_detail_parts.append("filename_xc_id_only_uncorroborated")
            source_id_verification_status = "filename_derived_only"
        else:
            provenance_method = "embedded_id3_tags"
            provenance_confidence = 0.92
            evidence_detail_parts.append("id3_tags_only")
            source_id_verification_status = "independently_verified" if tag_id else "embedded_tags_only"

        if comm_str:
            parsed = _parse_xc_comment(comm_str)
            locality = locality or parsed["locality"]
            recording_date = recording_date or parsed["recording_date"]
            vocalization_type = vocalization_type or parsed["vocalization_type"]
            also_species = also_species or parsed["also_species"]

        if license_str == "unknown":
            license_str = "unresolved_requires_xeno_canto_api_or_page_check"
            if not raw_fu_ext and not raw_fu_sc:
                formal_use_status = fu_cfg.default_unverified_source_status
                formal_use_evidence = (
                    "xeno-canto per-recording CC license not embedded in file; requires API/page or manifest verification"
                )
        elif emb_license and not ext_license and not sc_license and formal_use_status == fu_cfg.default_unverified_source_status:
            formal_use_status = "pending"
            formal_use_evidence = f"embedded_license_detected:{emb_license};awaiting_owner_approval"

    elif esc_match:
        fold_s, clip_id, take_s, class_s = esc_match.groups()
        esc50_fold = int(fold_s)
        esc50_freesound_id = clip_id
        esc_take_norm = take_s.upper()
        esc50_take = esc_take_norm
        esc50_class_id = int(class_s)

        esc_pol = fu_cfg.esc50_policy
        if _record_if_conflict("source_site", ext_site or sc_site, esc_pol.source_site, evidence_detail_parts):
            conflict_flag = True
        else:
            source_site = esc_pol.source_site
            if source_dataset == "unknown":
                source_dataset = esc_pol.source_dataset

        esc_rec_id = f"{fold_s}-{clip_id}-{esc_take_norm}-{class_s}"
        if _record_if_conflict("source_recording_id", ext_rec_id or sc_rec_id, esc_rec_id, evidence_detail_parts):
            conflict_flag = True
        else:
            source_recording_id = source_recording_id or esc_rec_id

        parent_recording_id = parent_recording_id or f"freesound:{clip_id}"
        source_page_url = source_page_url or f"https://freesound.org/s/{clip_id}/"
        if (has_external_manifest and not manifest_cid_mismatch and (ext_rec_id or ext_site)) or (
            has_sidecar and (sc_rec_id or sc_site)
        ):
            provenance_method = "external_manifest_or_sidecar_and_esc50_pattern"
            provenance_confidence = 0.97 if not conflict_flag else 0.60
            source_id_verification_status = "independently_verified"
        else:
            provenance_method = "filename_source_tag_and_official_esc50_pattern"
            provenance_confidence = 0.90 if not conflict_flag else 0.60
            source_id_verification_status = "filename_derived_only"
        evidence_detail_parts.append(
            f"filename_esc50_pattern:fold={esc50_fold},freesound_id={clip_id},take={esc50_take},class={esc50_class_id}"
        )

        # Keep compilation-level license strictly separate from individual recording license
        compilation_license = compilation_license or esc_pol.compilation_license
        if license_str == "unknown":
            license_str = "unresolved_individual_freesound_clip_license"
        attribution = attribution or esc_pol.attribution
        if formal_use_status == fu_cfg.default_unverified_source_status:
            if esc_pol.unresolved_clip_formal_use_status in set(fu_cfg.status_enum):
                formal_use_status = esc_pol.unresolved_clip_formal_use_status
            if ext_license or sc_license or emb_license:
                formal_use_evidence = (
                    f"individual_clip_license={license_str}; compilation_license={compilation_license}"
                )
            else:
                formal_use_evidence = (
                    f"compilation_license={compilation_license}; individual_clip_license_unverified_in_file"
                )

    elif rw_match:
        ds_tag = rw_match.group(1).lower()
        raw_source_tag = ds_tag
        raw_filename_token = rw_match.group(2)

        tok_full = f"{raw_filename_token}{file_path.suffix}"
        parsed_rw = _parse_rw_tokens(tok_full)
        if parsed_rw:
            raw_ei_token = parsed_rw["ei_token"]
            raw_selection_token = parsed_rw["selection_token"]
            raw_channel_token = parsed_rw["channel_token"]
            raw_date_token = parsed_rw["date_token"]
            raw_time_token = parsed_rw["time_token"]
            raw_tail_token = parsed_rw["tail_token"]
            ch_part = f";ch={raw_channel_token}" if raw_channel_token else ""
            raw_session_candidate_key = f"rw_date={raw_date_token}{ch_part};tail={raw_tail_token}"
            evidence_detail_parts.append(
                f"raw_session_tokens:{raw_session_candidate_key};time={raw_time_token}"
                + (f";sel={raw_selection_token}" if raw_selection_token else "")
            )

        if source_site == "unknown":
            source_dataset = "unknown"
            provenance_method = "filename_raw_tag_unresolved_site"
            provenance_confidence = 0.25 if not has_tags else 0.35
            if has_tags:
                evidence_detail_parts.append(f"raw_filename_tag={ds_tag};embedded_tags_present_without_verified_site")
            else:
                evidence_detail_parts.append(f"raw_filename_tag={ds_tag};no_provenance_embedded_tags_detected")
            if emb_license:
                license_str = emb_license
                formal_use_evidence = f"raw_filename_tag={ds_tag};embedded_license={emb_license}"
            else:
                formal_use_evidence = (
                    f"raw filename tag '{ds_tag}' is not a verified source site or dataset; provenance unresolved"
                )

    else:
        tag_blob = " ".join(tags.values())
        url_match = URL_RE.search(tag_blob)
        if url_match:
            source_page_url = source_page_url or _normalize_url(url_match.group(0))
            evidence_detail_parts.append(f"embedded_url:{source_page_url}")
        if emb_license:
            evidence_detail_parts.append(f"embedded_license:{emb_license}")
        if has_tags and source_site == "unknown":
            evidence_detail_parts.append("embedded_tags_present_without_verified_site")
            provenance_method = "embedded_tags_unresolved_site"
            provenance_confidence = 0.20
            source_id_verification_status = "embedded_tags_only"
        elif not has_sidecar and not has_external_manifest and source_site == "unknown":
            provenance_method = "unresolved"
            provenance_confidence = 0.0
            evidence_detail_parts.append("no_source_tag_in_filename_and_no_provenance_embedded_tags_detected")
            formal_use_evidence = "no source provenance or license evidence in file"

    # Conflicts on content_id, source_site, or source_recording_id must never leave formal_use_status='permitted'
    if conflict_flag and formal_use_status in set(fu_cfg.allowed_statuses_for_formal_splits):
        formal_use_status = fu_cfg.default_unverified_source_status
        formal_use_evidence = f"coerced_to_{formal_use_status}_due_to_provenance_conflict"

    if emb_wcop:
        evidence_detail_parts.append(f"WCOP={emb_wcop}")
    if emb_tcop:
        evidence_detail_parts.append(f"TCOP={emb_tcop}")

    recording_id, rec_basis = make_recording_id(
        source_site,
        source_recording_id,
        content_id,
        source_id_verified=(source_id_verification_status == "independently_verified"),
    )

    return {
        "source_metadata_id": make_source_metadata_id(instance_id),
        "instance_id": instance_id,
        "recording_id": recording_id,
        "recording_id_basis": rec_basis,
        "source_id_verification_status": source_id_verification_status,
        "parent_recording_id": parent_recording_id,
        "folder_category": folder_category,
        "source_site": source_site,
        "source_dataset": source_dataset,
        "source_recording_id": source_recording_id,
        "raw_source_tag": raw_source_tag,
        "raw_filename_token": raw_filename_token,
        "raw_ei_token": raw_ei_token,
        "raw_selection_token": raw_selection_token,
        "raw_date_token": raw_date_token,
        "raw_time_token": raw_time_token,
        "raw_channel_token": raw_channel_token,
        "raw_tail_token": raw_tail_token,
        "raw_session_candidate_key": raw_session_candidate_key,
        "cross_split_weak_date_overlap": False,
        "cross_split_session_candidate": False,
        "cross_split_token_candidate": False,
        "cross_split_evidence_tier": "none",
        "cross_split_evidence_detail": "",
        "esc50_fold": esc50_fold,
        "esc50_freesound_id": esc50_freesound_id,
        "esc50_take": esc50_take,
        "esc50_class_id": esc50_class_id,
        "source_page_url": source_page_url,
        "source_file_url": source_file_url,
        "source_label": source_label,
        "recordist": recordist,
        "recording_date": recording_date,
        "locality": locality,
        "vocalization_type": vocalization_type,
        "also_species": also_species,
        "has_embedded_tags": has_tags,
        "has_sidecar_metadata": has_sidecar,
        "has_external_manifest": has_external_manifest,
        "license": license_str,
        "compilation_license": compilation_license,
        "license_url": license_url,
        "attribution": attribution,
        "provenance_method": provenance_method,
        "provenance_confidence": float(provenance_confidence),
        "provenance_conflict_flag": conflict_flag,
        "evidence_detail": "; ".join(evidence_detail_parts),
        "formal_use_status": formal_use_status,
        "formal_use_evidence": formal_use_evidence,
    }


def _annotate_cross_split_rw_candidates(meta_df: pd.DataFrame) -> pd.DataFrame:
    """Separate weak date-only overlaps from stronger session/selection/timestamp/recording-identity candidates."""
    if meta_df.empty:
        return meta_df
    rw_sub = meta_df[meta_df["raw_source_tag"].isin(["rwtrain", "rwtest"])]
    if rw_sub.empty:
        return meta_df

    weak_dates: set[tuple[str, str]] = set()
    for (fcat, dtok), grp in rw_sub[rw_sub["raw_date_token"].notna()].groupby(["folder_category", "raw_date_token"]):
        tags = set(grp["raw_source_tag"].dropna())
        if "rwtrain" in tags and "rwtest" in tags:
            weak_dates.add((str(fcat), str(dtok)))

    session_keys: set[tuple[str, str]] = set()
    for (fcat, skey), grp in rw_sub[rw_sub["raw_session_candidate_key"].notna()].groupby(
        ["folder_category", "raw_session_candidate_key"]
    ):
        tags = set(grp["raw_source_tag"].dropna())
        if "rwtrain" in tags and "rwtest" in tags:
            session_keys.add((str(fcat), str(skey)))

    ts_keys: set[tuple[str, str, str]] = set()
    ts_sub = rw_sub[rw_sub["raw_date_token"].notna() & rw_sub["raw_time_token"].notna()]
    for (fcat, dtok, ttok), grp in ts_sub.groupby(["folder_category", "raw_date_token", "raw_time_token"]):
        tags = set(grp["raw_source_tag"].dropna())
        if "rwtrain" in tags and "rwtest" in tags:
            ts_keys.add((str(fcat), str(dtok), str(ttok)))

    sel_keys: set[tuple[str, str, str]] = set()
    sel_sub = rw_sub[rw_sub["raw_date_token"].notna() & rw_sub["raw_selection_token"].notna()]
    for (fcat, dtok, stok), grp in sel_sub.groupby(["folder_category", "raw_date_token", "raw_selection_token"]):
        tags = set(grp["raw_source_tag"].dropna())
        if "rwtrain" in tags and "rwtest" in tags:
            sel_keys.add((str(fcat), str(dtok), str(stok)))

    ver_rec_ids: set[str] = set()
    ver_sub = rw_sub[rw_sub["recording_id_basis"] == "verified_source_recording_id"]
    for rid, grp in ver_sub.groupby("recording_id"):
        tags = set(grp["raw_source_tag"].dropna())
        if "rwtrain" in tags and "rwtest" in tags:
            ver_rec_ids.add(str(rid))

    for idx, r in meta_df.iterrows():
        if r["raw_source_tag"] not in {"rwtrain", "rwtest"}:
            continue
        fcat = str(r["folder_category"])
        dtok = str(r["raw_date_token"]) if pd.notna(r["raw_date_token"]) else None
        ttok = str(r["raw_time_token"]) if pd.notna(r["raw_time_token"]) else None
        stok = str(r["raw_selection_token"]) if pd.notna(r["raw_selection_token"]) else None
        skey = str(r["raw_session_candidate_key"]) if pd.notna(r["raw_session_candidate_key"]) else None
        rid = str(r["recording_id"])

        details: list[str] = []
        is_weak_date = bool(dtok and (fcat, dtok) in weak_dates)
        is_session = bool(skey and (fcat, skey) in session_keys)
        is_ts = bool(dtok and ttok and (fcat, dtok, ttok) in ts_keys)
        is_sel = bool(dtok and stok and (fcat, dtok, stok) in sel_keys)
        is_ver_id = rid in ver_rec_ids

        if is_weak_date:
            meta_df.at[idx, "cross_split_weak_date_overlap"] = True
            details.append(f"weak_date_only={dtok}")
        if is_session:
            details.append(f"session_key={skey}")
        if is_ts:
            details.append(f"date_time={dtok}_{ttok}")
        if is_sel:
            details.append(f"date_sel={dtok}_{stok}")
        if is_ver_id:
            details.append(f"verified_recording_id={rid}")

        strong_match = is_session or is_ts or is_sel or is_ver_id
        meta_df.at[idx, "cross_split_session_candidate"] = strong_match
        meta_df.at[idx, "cross_split_token_candidate"] = strong_match

        if is_ver_id:
            tier = "verified_recording_identity_match"
        elif is_ts or is_sel:
            tier = "timestamp_or_selection_candidate"
        elif is_session:
            tier = "session_token_candidate"
        elif is_weak_date:
            tier = "weak_date_overlap"
        else:
            tier = "none"
        meta_df.at[idx, "cross_split_evidence_tier"] = tier
        meta_df.at[idx, "cross_split_evidence_detail"] = "; ".join(details)

    return meta_df


def _build_provenance_report(meta_df: pd.DataFrame) -> str:
    total = len(meta_df)
    resolved_site = int((meta_df["source_site"] != "unknown").sum()) if total else 0
    unresolved_site = total - resolved_site
    conflicts = int(meta_df["provenance_conflict_flag"].sum()) if total else 0
    rw_weak = int(meta_df["cross_split_weak_date_overlap"].sum()) if total else 0
    rw_session = int(meta_df["cross_split_session_candidate"].sum()) if total else 0

    lines = [
        "# BioCASE Stage 3 Provenance, Metadata & Licensing Report",
        "",
        f"- **Total Audio Instances Audited:** {total}",
        f"- **Identified Download Site (`source_site != unknown`):** {resolved_site}",
        f"- **Unresolved Download Site (`source_site == unknown`):** {unresolved_site}",
        f"- **Provenance Conflicts Flagged:** {conflicts}",
        f"- **`rwtrain`/`rwtest` Stronger Session/Timestamp/ID Candidates:** {rw_session}",
        f"- **`rwtrain`/`rwtest` Weak Date-Only Overlaps (not leakage evidence alone):** {rw_weak}",
        "",
        "## Source Site Breakdown",
        "",
        "| Source Site | Source Dataset | Raw Tag | Count | Formal-Use Status |",
        "|---|---|---|---:|---|",
    ]
    if total:
        grp = meta_df.groupby(
            ["source_site", "source_dataset", "raw_source_tag", "formal_use_status"], dropna=False
        ).size()
        for (site, ds, rtag, fus), cnt in grp.items():
            rtag_disp = str(rtag) if pd.notna(rtag) else "-"
            lines.append(f"| `{site}` | `{ds}` | `{rtag_disp}` | {cnt} | `{fus}` |")

    lines.extend(
        [
            "",
            "## Folder Category vs. Source Site Cross-Tab (Independent Fields)",
            "",
            "| Folder Category | Source Site | Count |",
            "|---|---|---:|",
        ]
    )
    if total:
        ct = meta_df.groupby(["folder_category", "source_site"], dropna=False).size()
        for (fcat, site), cnt in ct.items():
            lines.append(f"| `{fcat}` | `{site}` | {cnt} |")

    if rw_session or rw_weak:
        lines.extend(
            [
                "",
                "## Potential Cross-Split Evidence (`rwtrain` vs `rwtest`)",
                "",
                "Note: Weak shared date tokens do NOT imply recording leakage on their own. "
                "Stronger session-key, timestamp, selection, and verified-ID candidates are separated "
                "for Stage 4/6 duplicate and session verification.",
                "",
                "| Folder Category | Evidence Tier | `rwtrain` Count | `rwtest` Count |",
                "|---|---|---:|---:|",
            ]
        )
        rw_sub = meta_df[meta_df["cross_split_weak_date_overlap"] | meta_df["cross_split_session_candidate"]]
        for (fcat, tier), grp in rw_sub.groupby(["folder_category", "cross_split_evidence_tier"]):
            tr_c = int((grp["raw_source_tag"] == "rwtrain").sum())
            te_c = int((grp["raw_source_tag"] == "rwtest").sum())
            lines.append(f"| `{fcat}` | `{tier}` | {tr_c} | {te_c} |")

    lines.append("")
    return "\n".join(lines)


def run_stage3(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 3: download-site provenance, metadata, and licensing."""
    primary_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    ext_manifest_path: Path | None = None
    ext_manifest_hash = ""
    if config.paths.external_provenance_manifest:
        ext_manifest_path = config.resolve_configured_path(config.paths.external_provenance_manifest)
        ext_manifest_hash = sha256_file(ext_manifest_path)

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 3 verify-only.")
        # Verify Stage 1 AND Stage 2 checksums and exact Stage 1->Stage 2 files_signature correspondence
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        verify_stage_checksums(
            output_resolved, "2", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )
        expected_fp = {
            "files_signature": files_sig,
            "config_hash": config_hash,
            "external_provenance_manifest_hash": ext_manifest_hash,
        }
        verify_stage_checksums(output_resolved, "3", expected_fingerprints=expected_fp)
        _verify_stage3_source_integrity(files_df, primary_resolved)

        expected_ids = set(
            files_df.loc[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried"), "instance_id"]
        )
        dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
        if set(dec_df["instance_id"]) != expected_ids:
            raise AssertionError("Stage 2 decode_results instance_id set does not match Stage 1 audio files!")

        sm_df = verify_parquet_schema(output_resolved / "facts/source_metadata.parquet", SOURCE_METADATA_SCHEMA)
        rec_df = verify_parquet_schema(output_resolved / "facts/source_recordings.parquet", SOURCE_RECORDINGS_SCHEMA)
        lic_df = verify_parquet_schema(output_resolved / "facts/license_attribution.parquet", LICENSE_ATTRIBUTION_SCHEMA)
        unres_df = verify_parquet_schema(output_resolved / "facts/unresolved_provenance.parquet", SOURCE_METADATA_SCHEMA)

        if not sm_df["source_metadata_id"].is_unique:
            raise AssertionError("source_metadata.parquet PK is not unique!")
        if not rec_df["recording_id"].is_unique:
            raise AssertionError("source_recordings.parquet PK recording_id is not unique!")
        if not lic_df["source_metadata_id"].is_unique:
            raise AssertionError("license_attribution.parquet PK is not unique!")
        if set(sm_df["instance_id"]) != expected_ids or set(lic_df["instance_id"]) != expected_ids:
            raise AssertionError("Stage 3 instance_id set does not match Stage 1 audio files!")
        if set(rec_df["recording_id"]) != set(sm_df["recording_id"]):
            raise AssertionError("source_recordings.parquet recording_id set does not match source_metadata.parquet!")
        if not set(rec_df["instance_id"]).issubset(expected_ids):
            raise AssertionError("source_recordings.parquet contains unknown representative instance_id!")

        allowed_statuses = set(config.formal_use.status_enum)
        if not set(sm_df["formal_use_status"]).issubset(allowed_statuses):
            raise AssertionError("Invalid formal_use_status value found in source_metadata.parquet!")
        if not set(lic_df["formal_use_status"]).issubset(allowed_statuses):
            raise AssertionError("Invalid formal_use_status value found in license_attribution.parquet!")

        expected_unresolved_ids = set(sm_df.loc[sm_df["source_site"] == "unknown", "instance_id"])
        if set(unres_df["instance_id"]) != expected_unresolved_ids:
            raise AssertionError("unresolved_provenance.parquet instance_id membership mismatch!")

        LOGGER.info("Stage 3 verify-only passed (%d rows, Stage 1->2->3 correspondence verified).", len(sm_df))
        return {"status": "verified", "rows": len(sm_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 3 dry-run: facts/files.parquet not yet generated (will read after Stage 1).")
            return {"status": "dry_run_ok", "queued_audio_files": None}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stage 1 first.")

    if not dry_run:
        # Verify Stage 1 checksums AND Stage 2 checksums + files_signature correspondence
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)

    if not dry_run:
        verify_stage_checksums(
            output_resolved,
            "2",
            expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig},
        )
        _verify_stage3_source_integrity(files_df, primary_resolved)

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    audio_df = audio_df.sort_values("relative_path").reset_index(drop=True)

    if dry_run:
        if ext_manifest_path is not None:
            _load_external_provenance_manifest(ext_manifest_path)
        LOGGER.info("Stage 3 dry-run: %d audio files queued for provenance audit.", len(audio_df))
        return {"status": "dry_run_ok", "queued_audio_files": len(audio_df)}

    expected_fp = {
        "files_signature": files_sig,
        "config_hash": config_hash,
        "external_provenance_manifest_hash": ext_manifest_hash,
    }

    if resume and is_stage_completed(
        output_resolved, "3", expected_fingerprints=expected_fp, verify_checksums=True
    ):
        sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
        LOGGER.info("Stage 3 already completed with matching fingerprints (%d rows); skipping.", len(sm_df))
        return {"status": "skipped_completed", "rows": len(sm_df)}

    external_manifest_index = (
        _load_external_provenance_manifest(ext_manifest_path) if ext_manifest_path is not None else None
    )

    mark_stage_started(output_resolved, "3", run_id)

    sidecar_index = _load_sidecar_index(files_df, primary_resolved)
    progress = ProgressReporter(LOGGER, "3", "provenance", len(audio_df), every=500, min_interval_s=10.0, unit="files")
    rows = []
    for idx, (_, row) in enumerate(audio_df.iterrows(), start=1):
        fpath = primary_resolved / str(row["relative_path"])
        rows.append(
            _resolve_provenance_one(
                row,
                fpath,
                sidecar_index,
                formal_use_cfg=config.formal_use,
                external_manifest_index=external_manifest_index,
            )
        )
        progress.update(1)

    meta_df = pd.DataFrame(rows, columns=[f.name for f in SOURCE_METADATA_SCHEMA])
    meta_df = _annotate_cross_split_rw_candidates(meta_df)
    if not meta_df["source_metadata_id"].is_unique:
        raise AssertionError("Duplicate source_metadata_id in Stage 3!")

    rec_cols = [f.name for f in SOURCE_RECORDINGS_SCHEMA]
    lic_cols = [f.name for f in LICENSE_ATTRIBUTION_SCHEMA]
    unresolved_df = meta_df[meta_df["source_site"] == "unknown"].reset_index(drop=True)

    # Deduplicate source_recordings to strictly one canonical entity row per unique recording_id.
    if meta_df.empty:
        recordings_df = pd.DataFrame(columns=rec_cols)
    else:
        rep_rank = meta_df.copy()
        rep_rank["_is_verified"] = rep_rank["source_id_verification_status"] == "independently_verified"
        rep_rank = rep_rank.sort_values(
            by=[
                "recording_id",
                "_is_verified",
                "provenance_confidence",
                "has_external_manifest",
                "has_sidecar_metadata",
                "has_embedded_tags",
                "instance_id",
            ],
            ascending=[True, False, False, False, False, False, True],
        )
        recordings_df = (
            rep_rank.drop_duplicates(subset=["recording_id"], keep="first")[rec_cols]
            .sort_values("recording_id")
            .reset_index(drop=True)
        )
    if not recordings_df["recording_id"].is_unique:
        raise AssertionError("Duplicate recording_id in source_recordings.parquet after canonical deduplication!")

    write_parquet(meta_df, output_resolved / "facts/source_metadata.parquet", schema=SOURCE_METADATA_SCHEMA)
    write_parquet(recordings_df, output_resolved / "facts/source_recordings.parquet", schema=SOURCE_RECORDINGS_SCHEMA)
    write_parquet(meta_df[lic_cols], output_resolved / "facts/license_attribution.parquet", schema=LICENSE_ATTRIBUTION_SCHEMA)
    write_parquet(unresolved_df, output_resolved / "facts/unresolved_provenance.parquet", schema=SOURCE_METADATA_SCHEMA)

    report_md = _build_provenance_report(meta_df)
    atomic_write_text(output_resolved / "reports/provenance_coverage_report.md", report_md)

    metrics = {
        "total_audio_instances": int(len(meta_df)),
        "unique_source_recordings": int(len(recordings_df)),
        "resolved_source_site": int((meta_df["source_site"] != "unknown").sum()),
        "unresolved_source_site": int(len(unresolved_df)),
        "provenance_conflicts": int(meta_df["provenance_conflict_flag"].sum()),
        "rw_cross_split_candidates": int(meta_df["cross_split_session_candidate"].sum()),
        "rw_weak_date_overlaps": int(meta_df["cross_split_weak_date_overlap"].sum()),
        "with_embedded_tags": int(meta_df["has_embedded_tags"].sum()),
        "with_sidecar_metadata": int(meta_df["has_sidecar_metadata"].sum()),
        "with_external_manifest": int(meta_df["has_external_manifest"].sum()),
    }
    mark_stage_completed(
        output_resolved,
        "3",
        run_id,
        outputs=STAGE3_OUTPUTS,
        metrics=metrics,
        fingerprints=expected_fp,
    )
    LOGGER.info("Stage 3 completed: %s", metrics)
    return {"status": "completed", **metrics}
