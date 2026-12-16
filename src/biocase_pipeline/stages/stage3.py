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
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_recording_id, make_source_metadata_id
from biocase_pipeline.io_utils import atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage3")

XC_FILENAME_RE = re.compile(r"__xc__XC(\d+)\.(?:wav|mp3|flac|ogg)$", re.IGNORECASE)
XC_URL_RE = re.compile(r"xeno-canto\.org/(\d+)", re.IGNORECASE)
ESC50_FILENAME_RE = re.compile(r"__esc50__(\d+)-(\d+)-([A-Za-z])-(\d+)\.wav$", re.IGNORECASE)
RW_FILENAME_RE = re.compile(r"__(rwtrain|rwtest)__(.+)\.(?:wav|mp3|flac|ogg)$", re.IGNORECASE)
RW_TOKEN_RE = re.compile(
    r"^(?:(ei\d+)_)?(?:sel[_]?(\d+)_?)?(?:(ch\d+(?:-\d+)?)_)?(\d{6})_(\d{6})_(\d+)\.(?:wav|mp3|flac|ogg)$",
    re.IGNORECASE,
)
CC_LICENSE_RE = re.compile(r"(CC0(?:\s+1\.0)?|CC\s+BY(?:-[A-Z]{2})*(?:\s+\d\.\d)?)", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s<>\"']+")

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
        ("parent_recording_id", pa.string()),
        ("folder_category", pa.string()),
        ("source_site", pa.string()),
        ("source_dataset", pa.string()),
        ("source_recording_id", pa.string()),
        ("raw_source_tag", pa.string()),
        ("raw_filename_token", pa.string()),
        ("raw_date_token", pa.string()),
        ("raw_time_token", pa.string()),
        ("raw_channel_token", pa.string()),
        ("raw_tail_token", pa.string()),
        ("raw_session_candidate_key", pa.string()),
        ("cross_split_token_candidate", pa.bool_()),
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
        ("parent_recording_id", pa.string()),
        ("raw_session_candidate_key", pa.string()),
        ("cross_split_token_candidate", pa.bool_()),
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
                                tags[f"RIFF_INFO:{sub_id}"] = val
                            pos += sub_sz + (sub_sz & 1)
                    else:
                        fh.seek(remaining, 1)
                else:
                    fh.seek(chunk_size + (chunk_size & 1), 1)
    except OSError:
        return {}
    return tags


def _extract_embedded_tags(path: Path) -> tuple[dict[str, str], str | None]:
    """Read embedded tags via mutagen plus RIFF LIST/INFO chunks with exception isolation."""
    tags_out: dict[str, str] = {}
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
                if v_str.strip():
                    tags_out[k_str] = v_str.strip()
        except Exception as exc:
            read_err = f"mutagen_tag_iter_error:{exc}"

    tags_out.update(_extract_wav_info_tags(path))
    return tags_out, read_err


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
    """Parse Xeno-canto ID3 COMM string if formatted with ' // ' fields."""
    parts = [p.strip() for p in comment.split("//") if p.strip()]
    locality = parts[1] if len(parts) >= 2 else None
    rec_date = None
    voc_type = None
    also_sp = None
    for part in parts:
        m_date = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", part)
        if m_date:
            rec_date = m_date.group(1)
        elif part.lower().startswith("also:"):
            also_sp = part[5:].strip() or None
        elif part.lower() in {"song", "call", "alarm call", "flight call", "subsong", "begging call"}:
            voc_type = part
    return {
        "locality": locality,
        "recording_date": rec_date,
        "vocalization_type": voc_type,
        "also_species": also_sp,
    }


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


def _resolve_provenance_one(
    row: pd.Series,
    file_path: Path,
    sidecar_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Identify source provenance from file-level and sidecar evidence without hiding conflicts."""
    instance_id = str(row["instance_id"])
    content_id = str(row["content_id"])
    rel_path = str(row["relative_path"])
    filename = str(row["filename"])
    folder_category = str(row["top_level_category"])

    tags, tag_read_err = _extract_embedded_tags(file_path)
    sidecar = _lookup_sidecar(sidecar_index, rel_path, filename)
    has_tags = bool(tags)
    has_sidecar = bool(sidecar)

    xc_fn_match = XC_FILENAME_RE.search(filename)
    woaf = tags.get("WOAF", "") or str(sidecar.get("source_page_url", ""))
    comm_str = tags.get("COMM::eng", "") or tags.get("RIFF_INFO:ICMT", "")
    xc_url_match = XC_URL_RE.search(woaf) or XC_URL_RE.search(comm_str)
    talb = tags.get("TALB", "").strip().lower()

    esc_match = ESC50_FILENAME_RE.search(filename)
    rw_match = RW_FILENAME_RE.search(filename)

    emb_label = tags.get("TIT2") or tags.get("RIFF_INFO:INAM") or None
    emb_recordist = tags.get("TPE1") or tags.get("RIFF_INFO:IART") or None
    emb_date = tags.get("RIFF_INFO:ICRD") or None
    emb_tcop = tags.get("TCOP") or tags.get("RIFF_INFO:ICOP") or None
    emb_wcop = tags.get("WCOP") or None

    license_url: str | None = sidecar.get("license_url")
    if emb_wcop:
        if URL_RE.search(emb_wcop):
            license_url = license_url or emb_wcop
        elif not emb_tcop:
            emb_tcop = emb_wcop

    emb_license: str | None = None
    for cand in (emb_tcop or "", emb_wcop or "", comm_str):
        m_cc = CC_LICENSE_RE.search(cand)
        if m_cc:
            emb_license = m_cc.group(1)
            break

    sc_site = str(sidecar.get("source_site") or "") or None
    sc_dataset = str(sidecar.get("source_dataset") or "") or None
    sc_rec_id = str(sidecar.get("source_recording_id") or "") or None
    sc_label = str(sidecar.get("source_label") or "") or None
    sc_recordist = str(sidecar.get("recordist") or "") or None
    sc_license = str(sidecar.get("license") or "") or None

    source_site = sc_site or "unknown"
    source_dataset = sc_dataset or "unknown"
    source_recording_id: str | None = sc_rec_id
    parent_recording_id: str | None = sidecar.get("parent_recording_id")
    raw_source_tag: str | None = None
    raw_filename_token: str | None = None
    raw_date_token: str | None = None
    raw_time_token: str | None = None
    raw_channel_token: str | None = None
    raw_tail_token: str | None = None
    raw_session_candidate_key: str | None = None
    esc50_fold: int | None = None
    esc50_freesound_id: str | None = None
    esc50_take: str | None = None
    esc50_class_id: int | None = None
    source_page_url: str | None = sidecar.get("source_page_url")
    source_file_url: str | None = sidecar.get("source_file_url")
    source_label: str | None = sc_label or emb_label
    recordist: str | None = sc_recordist or emb_recordist
    recording_date: str | None = sidecar.get("recording_date") or emb_date
    locality: str | None = sidecar.get("locality") or None
    vocalization_type: str | None = sidecar.get("vocalization_type") or None
    also_species: str | None = sidecar.get("also_species") or None
    license_str = sc_license or emb_license or "unknown"
    compilation_license: str | None = sidecar.get("compilation_license")
    attribution: str | None = sidecar.get("attribution") or emb_tcop or emb_wcop or None
    provenance_method = "unresolved"
    provenance_confidence = 0.0
    evidence_detail_parts: list[str] = []
    formal_use_status = str(sidecar.get("formal_use_status") or "unknown")
    formal_use_evidence = "no_verified_license_or_owner_decision"
    conflict_flag = False

    if tag_read_err:
        evidence_detail_parts.append(tag_read_err)

    if _record_if_conflict("source_label", sc_label, emb_label, evidence_detail_parts):
        conflict_flag = True
    if _record_if_conflict("recordist", sc_recordist, emb_recordist, evidence_detail_parts):
        conflict_flag = True
    if _record_if_conflict("license", sc_license, emb_license, evidence_detail_parts):
        conflict_flag = True

    if has_sidecar:
        evidence_detail_parts.append("sidecar_manifest")
        if sc_site and sc_site != "unknown":
            provenance_method = "sidecar_manifest"
            provenance_confidence = 0.95

    if xc_fn_match or xc_url_match or talb == "xeno-canto":
        if _record_if_conflict("source_site", sc_site, "xeno-canto", evidence_detail_parts):
            conflict_flag = True
        else:
            source_site = "xeno-canto"
            source_dataset = "xeno-canto"

        fn_id = f"XC{xc_fn_match.group(1)}" if xc_fn_match else None
        tag_id = f"XC{xc_url_match.group(1)}" if xc_url_match else None

        if _record_if_conflict("source_recording_id", fn_id, tag_id, evidence_detail_parts):
            conflict_flag = True
        if _record_if_conflict("source_recording_id", sc_rec_id, fn_id or tag_id, evidence_detail_parts):
            conflict_flag = True

        xc_id = fn_id or tag_id or sc_rec_id
        if xc_id:
            source_recording_id = xc_id
            if xc_id.upper().startswith("XC"):
                source_page_url = source_page_url or f"https://xeno-canto.org/{xc_id[2:]}"

        if fn_id and (tag_id or talb == "xeno-canto"):
            provenance_method = "embedded_id3_and_filename_id"
            provenance_confidence = 0.98 if not conflict_flag else 0.60
            evidence_detail_parts.append("filename_xc_id+id3_tags")
        elif fn_id:
            provenance_method = "filename_source_id_pattern"
            provenance_confidence = 0.90
            evidence_detail_parts.append("filename_xc_id_only")
        else:
            provenance_method = "embedded_id3_tags"
            provenance_confidence = 0.92
            evidence_detail_parts.append("id3_tags_only")

        if comm_str:
            parsed = _parse_xc_comment(comm_str)
            locality = locality or parsed["locality"]
            recording_date = recording_date or parsed["recording_date"]
            vocalization_type = vocalization_type or parsed["vocalization_type"]
            also_species = also_species or parsed["also_species"]

        if license_str == "unknown":
            license_str = "unresolved_requires_xeno_canto_api_or_page_check"
            formal_use_status = "unknown"
            formal_use_evidence = (
                "xeno-canto per-recording CC license not embedded in file; requires API/page verification"
            )
        elif emb_license and not sc_license:
            formal_use_status = "pending"
            formal_use_evidence = f"embedded_license_detected:{emb_license}"

    elif esc_match:
        fold_s, clip_id, take_s, class_s = esc_match.groups()
        esc50_fold = int(fold_s)
        esc50_freesound_id = clip_id
        esc50_take = take_s.upper()
        esc50_class_id = int(class_s)

        if _record_if_conflict("source_site", sc_site, "github_karolpiczak_esc50", evidence_detail_parts):
            conflict_flag = True
        else:
            source_site = "github_karolpiczak_esc50"
            source_dataset = "ESC-50"

        esc_rec_id = f"{fold_s}-{clip_id}-{take_s}-{class_s}"
        if _record_if_conflict("source_recording_id", sc_rec_id, esc_rec_id, evidence_detail_parts):
            conflict_flag = True
        else:
            source_recording_id = esc_rec_id

        parent_recording_id = parent_recording_id or f"freesound:{clip_id}"
        source_page_url = source_page_url or f"https://freesound.org/s/{clip_id}/"
        provenance_method = "filename_source_tag_and_official_esc50_pattern"
        provenance_confidence = 0.95 if not conflict_flag else 0.60
        evidence_detail_parts.append(
            f"filename_esc50_pattern:fold={esc50_fold},freesound_id={clip_id},take={esc50_take},class={esc50_class_id}"
        )

        # Keep compilation-level license separate from individual clip license; never overwrite embedded/sidecar license!
        compilation_license = compilation_license or "CC BY-NC 3.0 (ESC-50 dataset compilation)"
        if license_str == "unknown":
            license_str = "unresolved_individual_freesound_clip_license"
        attribution = attribution or "Karol J. Piczak / ESC-50 contributors (https://github.com/karolpiczak/ESC-50)"
        if formal_use_status == "unknown":
            formal_use_status = "pending"
            if sc_license or emb_license:
                formal_use_evidence = (
                    f"individual_clip_license={license_str}; compilation_license=CC BY-NC 3.0"
                )
            else:
                formal_use_evidence = (
                    "ESC-50 compilation is CC BY-NC 3.0 (non-commercial thesis compatible with attribution); "
                    "individual Freesound clip license unverified in file"
                )

    elif rw_match:
        ds_tag = rw_match.group(1).lower()
        raw_source_tag = ds_tag
        raw_filename_token = rw_match.group(2)

        # Parse structured date/time/channel/tail tokens for downstream session/leakage investigation
        tok_full = f"{raw_filename_token}{file_path.suffix}"
        m_tok = RW_TOKEN_RE.match(tok_full)
        if m_tok:
            _ei, _sel, ch_tok, d_tok, t_tok, tail_tok = m_tok.groups()
            raw_date_token = d_tok
            raw_time_token = t_tok
            raw_channel_token = ch_tok
            raw_tail_token = tail_tok
            raw_session_candidate_key = f"rw_date={d_tok};ch={ch_tok or 'none'};tail={tail_tok}"
            evidence_detail_parts.append(f"raw_session_tokens:{raw_session_candidate_key};time={t_tok}")

        if source_site == "unknown":
            source_dataset = "unknown"
            provenance_method = "filename_raw_tag_unresolved_site"
            provenance_confidence = 0.25 if not has_tags else 0.35
            if has_tags:
                evidence_detail_parts.append(f"raw_filename_tag={ds_tag};embedded_tags_present_without_verified_site")
            else:
                evidence_detail_parts.append(f"raw_filename_tag={ds_tag};no_embedded_tags_detected")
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
            source_page_url = source_page_url or url_match.group(0)
            evidence_detail_parts.append(f"embedded_url:{source_page_url}")
        if emb_license:
            evidence_detail_parts.append(f"embedded_license:{emb_license}")
        if has_tags and source_site == "unknown":
            evidence_detail_parts.append("embedded_tags_present_without_verified_site")
            provenance_method = "embedded_tags_unresolved_site"
            provenance_confidence = 0.20
        elif not has_sidecar and source_site == "unknown":
            provenance_method = "unresolved"
            provenance_confidence = 0.0
            evidence_detail_parts.append("no_source_tag_in_filename_and_no_embedded_tags_detected")
            formal_use_evidence = "no source provenance or license evidence in file"

    if emb_wcop:
        evidence_detail_parts.append(f"WCOP={emb_wcop}")
    if emb_tcop:
        evidence_detail_parts.append(f"TCOP={emb_tcop}")

    recording_id, rec_basis = make_recording_id(source_site, source_recording_id, content_id)

    return {
        "source_metadata_id": make_source_metadata_id(instance_id),
        "instance_id": instance_id,
        "recording_id": recording_id,
        "recording_id_basis": rec_basis,
        "parent_recording_id": parent_recording_id,
        "folder_category": folder_category,
        "source_site": source_site,
        "source_dataset": source_dataset,
        "source_recording_id": source_recording_id,
        "raw_source_tag": raw_source_tag,
        "raw_filename_token": raw_filename_token,
        "raw_date_token": raw_date_token,
        "raw_time_token": raw_time_token,
        "raw_channel_token": raw_channel_token,
        "raw_tail_token": raw_tail_token,
        "raw_session_candidate_key": raw_session_candidate_key,
        "cross_split_token_candidate": False,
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
    """Flag raw_date_token / raw_session_candidate_key shared across rwtrain and rwtest without merging."""
    if meta_df.empty:
        return meta_df
    rw_sub = meta_df[meta_df["raw_source_tag"].isin(["rwtrain", "rwtest"]) & meta_df["raw_date_token"].notna()]
    if rw_sub.empty:
        return meta_df

    shared_keys: set[tuple[str, str]] = set()
    for (fcat, dtok), grp in rw_sub.groupby(["folder_category", "raw_date_token"]):
        tags = set(grp["raw_source_tag"].dropna())
        if "rwtrain" in tags and "rwtest" in tags:
            shared_keys.add((str(fcat), str(dtok)))

    if shared_keys:
        mask = meta_df.apply(
            lambda r: (str(r["folder_category"]), str(r["raw_date_token"])) in shared_keys
            if pd.notna(r["raw_date_token"]) and r["raw_source_tag"] in {"rwtrain", "rwtest"}
            else False,
            axis=1,
        )
        meta_df.loc[mask, "cross_split_token_candidate"] = True
    return meta_df


def _build_provenance_report(meta_df: pd.DataFrame) -> str:
    total = len(meta_df)
    resolved_site = int((meta_df["source_site"] != "unknown").sum()) if total else 0
    unresolved_site = total - resolved_site
    conflicts = int(meta_df["provenance_conflict_flag"].sum()) if total else 0
    rw_cross = int(meta_df["cross_split_token_candidate"].sum()) if total else 0

    lines = [
        "# BioCASE Stage 3 Provenance, Metadata & Licensing Report",
        "",
        f"- **Total Audio Instances Audited:** {total}",
        f"- **Identified Download Site (`source_site != unknown`):** {resolved_site}",
        f"- **Unresolved Download Site (`source_site == unknown`):** {unresolved_site}",
        f"- **Provenance Conflicts Flagged:** {conflicts}",
        f"- **Unverified `rwtrain`/`rwtest` Shared-Date Candidates:** {rw_cross}",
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

    if rw_cross:
        lines.extend(
            [
                "",
                "## Potential Cross-Split Date/Session Candidates (`rwtrain` vs `rwtest`)",
                "",
                "Note: Shared date-like tokens across `rwtrain` and `rwtest` are preserved as soft grouping evidence "
                "for Stage 4/6 verification. Train and test tags are NOT merged and leakage is NOT assumed proven.",
                "",
                "| Folder Category | Raw Date Token | `rwtrain` Count | `rwtest` Count |",
                "|---|---|---:|---:|",
            ]
        )
        rw_sub = meta_df[meta_df["cross_split_token_candidate"]]
        for (fcat, dtok), grp in rw_sub.groupby(["folder_category", "raw_date_token"]):
            tr_c = int((grp["raw_source_tag"] == "rwtrain").sum())
            te_c = int((grp["raw_source_tag"] == "rwtest").sum())
            lines.append(f"| `{fcat}` | `{dtok}` | {tr_c} | {te_c} |")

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
        expected_fp = {"files_signature": files_sig, "config_hash": config_hash}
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
        if not lic_df["source_metadata_id"].is_unique:
            raise AssertionError("license_attribution.parquet PK is not unique!")
        if (
            set(sm_df["instance_id"]) != expected_ids
            or set(rec_df["instance_id"]) != expected_ids
            or set(lic_df["instance_id"]) != expected_ids
        ):
            raise AssertionError("Stage 3 instance_id set does not match Stage 1 audio files!")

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
        LOGGER.info("Stage 3 dry-run: %d audio files queued for provenance audit.", len(audio_df))
        return {"status": "dry_run_ok", "queued_audio_files": len(audio_df)}

    expected_fp = {"files_signature": files_sig, "config_hash": config_hash}

    if resume and is_stage_completed(
        output_resolved, "3", expected_fingerprints=expected_fp, verify_checksums=True
    ):
        sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
        LOGGER.info("Stage 3 already completed with matching fingerprints (%d rows); skipping.", len(sm_df))
        return {"status": "skipped_completed", "rows": len(sm_df)}

    mark_stage_started(output_resolved, "3", run_id)

    sidecar_index = _load_sidecar_index(files_df, primary_resolved)
    rows = []
    for idx, (_, row) in enumerate(audio_df.iterrows(), start=1):
        fpath = primary_resolved / str(row["relative_path"])
        rows.append(_resolve_provenance_one(row, fpath, sidecar_index))
        if idx % 1000 == 0:
            LOGGER.info("Stage 3 inspected %d / %d files...", idx, len(audio_df))

    meta_df = pd.DataFrame(rows, columns=[f.name for f in SOURCE_METADATA_SCHEMA])
    meta_df = _annotate_cross_split_rw_candidates(meta_df)
    if not meta_df["source_metadata_id"].is_unique:
        raise AssertionError("Duplicate source_metadata_id in Stage 3!")

    rec_cols = [f.name for f in SOURCE_RECORDINGS_SCHEMA]
    lic_cols = [f.name for f in LICENSE_ATTRIBUTION_SCHEMA]
    unresolved_df = meta_df[meta_df["source_site"] == "unknown"].reset_index(drop=True)

    write_parquet(meta_df, output_resolved / "facts/source_metadata.parquet", schema=SOURCE_METADATA_SCHEMA)
    write_parquet(meta_df[rec_cols], output_resolved / "facts/source_recordings.parquet", schema=SOURCE_RECORDINGS_SCHEMA)
    write_parquet(meta_df[lic_cols], output_resolved / "facts/license_attribution.parquet", schema=LICENSE_ATTRIBUTION_SCHEMA)
    write_parquet(unresolved_df, output_resolved / "facts/unresolved_provenance.parquet", schema=SOURCE_METADATA_SCHEMA)

    report_md = _build_provenance_report(meta_df)
    atomic_write_text(output_resolved / "reports/provenance_coverage_report.md", report_md)

    metrics = {
        "total_audio_instances": int(len(meta_df)),
        "resolved_source_site": int((meta_df["source_site"] != "unknown").sum()),
        "unresolved_source_site": int(len(unresolved_df)),
        "provenance_conflicts": int(meta_df["provenance_conflict_flag"].sum()),
        "rw_cross_split_candidates": int(meta_df["cross_split_token_candidate"].sum()),
        "with_embedded_tags": int(meta_df["has_embedded_tags"].sum()),
        "with_sidecar_metadata": int(meta_df["has_sidecar_metadata"].sum()),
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
