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
CC_LICENSE_RE = re.compile(r"(CC0(?:\s+1\.0)?|CC\s+BY(?:-[A-Z]{2})*(?:\s+\d\.\d)?)", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s<>\"']+")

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


def _extract_embedded_tags(path: Path) -> dict[str, str]:
    """Read embedded tags via mutagen plus RIFF LIST/INFO chunks."""
    tags_out: dict[str, str] = {}
    try:
        mf = mutagen.File(path)
    except Exception:
        mf = None
    if mf is not None and getattr(mf, "tags", None):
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

    tags_out.update(_extract_wav_info_tags(path))
    return tags_out


def _load_sidecar_index(files_df: pd.DataFrame, primary_root: Path) -> dict[str, dict[str, Any]]:
    """Load per-file JSON sidecars and CSV/TSV/JSON manifests indexed by relative_path or filename."""
    index: dict[str, dict[str, Any]] = {}
    sidecars = files_df[(files_df["file_type"] == "sidecar") & (files_df["inventory_status"] == "inventoried")]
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
                    # Check if this is a per-file sidecar (e.g. foo.wav.json or foo.json)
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


def _resolve_provenance_one(
    row: pd.Series,
    file_path: Path,
    sidecar_index: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Identify source provenance from file-level and sidecar evidence only."""
    instance_id = str(row["instance_id"])
    content_id = str(row["content_id"])
    rel_path = str(row["relative_path"])
    filename = str(row["filename"])
    folder_category = str(row["top_level_category"])

    tags = _extract_embedded_tags(file_path)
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

    source_site = str(sidecar.get("source_site") or "unknown")
    source_dataset = str(sidecar.get("source_dataset") or "unknown")
    source_recording_id: str | None = sidecar.get("source_recording_id")
    parent_recording_id: str | None = sidecar.get("parent_recording_id")
    raw_source_tag: str | None = None
    raw_filename_token: str | None = None
    esc50_fold: int | None = None
    esc50_freesound_id: str | None = None
    esc50_take: str | None = None
    esc50_class_id: int | None = None
    source_page_url: str | None = sidecar.get("source_page_url")
    source_file_url: str | None = sidecar.get("source_file_url")
    source_label: str | None = sidecar.get("source_label") or tags.get("TIT2") or tags.get("RIFF_INFO:INAM") or None
    recordist: str | None = sidecar.get("recordist") or tags.get("TPE1") or tags.get("RIFF_INFO:IART") or None
    recording_date: str | None = sidecar.get("recording_date") or tags.get("RIFF_INFO:ICRD") or None
    locality: str | None = sidecar.get("locality") or None
    vocalization_type: str | None = sidecar.get("vocalization_type") or None
    also_species: str | None = sidecar.get("also_species") or None
    license_str = str(sidecar.get("license") or "unknown")
    attribution: str | None = sidecar.get("attribution") or tags.get("WCOP") or tags.get("RIFF_INFO:ICOP") or None
    provenance_method = "unresolved"
    provenance_confidence = 0.0
    evidence_detail_parts: list[str] = []
    formal_use_status = str(sidecar.get("formal_use_status") or "unknown")
    formal_use_evidence = "no_verified_license_or_owner_decision"
    conflict_flag = False

    if has_sidecar:
        evidence_detail_parts.append("sidecar_manifest")
        if source_site != "unknown":
            provenance_method = "sidecar_manifest"
            provenance_confidence = 0.95

    if xc_fn_match or xc_url_match or talb == "xeno-canto":
        source_site = "xeno-canto"
        source_dataset = "xeno-canto"
        fn_id = xc_fn_match.group(1) if xc_fn_match else None
        tag_id = xc_url_match.group(1) if xc_url_match else None

        if fn_id and tag_id and fn_id != tag_id:
            conflict_flag = True
            source_recording_id = f"XC{fn_id}"
            evidence_detail_parts.append(f"conflict_xc_id:fn=XC{fn_id},tag=XC{tag_id}")
        else:
            xc_num = fn_id or tag_id
            if xc_num:
                source_recording_id = f"XC{xc_num}"
                source_page_url = f"https://xeno-canto.org/{xc_num}"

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
            # Check if CC license appears in tags/comments
            tag_blob = " ".join(tags.values())
            cc_match = CC_LICENSE_RE.search(tag_blob)
            if cc_match:
                license_str = cc_match.group(1)
                formal_use_status = "pending"
                formal_use_evidence = f"license_tag_detected:{license_str}"
            else:
                license_str = "unresolved_requires_xeno_canto_api_or_page_check"
                formal_use_status = "unknown"
                formal_use_evidence = (
                    "xeno-canto per-recording CC license not embedded in file; requires API/page verification"
                )

    elif esc_match:
        fold_s, clip_id, take_s, class_s = esc_match.groups()
        esc50_fold = int(fold_s)
        esc50_freesound_id = clip_id
        esc50_take = take_s.upper()
        esc50_class_id = int(class_s)

        source_site = "github_karolpiczak_esc50"
        source_dataset = "ESC-50"
        source_recording_id = f"{fold_s}-{clip_id}-{take_s}-{class_s}"
        parent_recording_id = f"freesound:{clip_id}"
        source_page_url = f"https://freesound.org/s/{clip_id}/"
        provenance_method = "filename_source_tag_and_official_esc50_pattern"
        provenance_confidence = 0.95
        evidence_detail_parts.append(
            f"filename_esc50_pattern:fold={esc50_fold},freesound_id={clip_id},take={esc50_take},class={esc50_class_id}"
        )
        license_str = (
            "CC BY-NC 4.0 (ESC-50 dataset compilation; individual Freesound clips carry CC0/CC BY/CC BY-NC)"
        )
        attribution = "Karol J. Piczak / ESC-50 contributors (https://github.com/karolpiczak/ESC-50)"
        formal_use_status = "pending"
        formal_use_evidence = (
            "ESC-50 compilation is CC BY-NC 4.0 (compatible with non-commercial thesis use with attribution)"
        )

    elif rw_match:
        ds_tag = rw_match.group(1).lower()
        raw_source_tag = ds_tag
        raw_filename_token = rw_match.group(2)
        if source_site == "unknown":
            source_dataset = "unknown"
            provenance_method = "filename_raw_tag_unresolved_site"
            provenance_confidence = 0.25
            evidence_detail_parts.append(f"raw_filename_tag={ds_tag};no_embedded_tags_or_url")
            license_str = "unknown"
            formal_use_status = "unknown"
            formal_use_evidence = (
                f"raw filename tag '{ds_tag}' is not a verified source site or dataset; provenance unresolved"
            )

    else:
        # Check embedded tags/WAV INFO for any URL or license even without filename pattern
        tag_blob = " ".join(tags.values())
        url_match = URL_RE.search(tag_blob)
        cc_match = CC_LICENSE_RE.search(tag_blob)
        if url_match:
            source_page_url = source_page_url or url_match.group(0)
            evidence_detail_parts.append(f"embedded_url:{source_page_url}")
        if cc_match and license_str == "unknown":
            license_str = cc_match.group(1)
            evidence_detail_parts.append(f"embedded_license:{license_str}")
        if has_tags:
            evidence_detail_parts.append("embedded_tags_present_without_verified_site")
            provenance_method = "embedded_tags_unresolved_site"
            provenance_confidence = 0.20
        elif not has_sidecar:
            provenance_method = "unresolved"
            provenance_confidence = 0.0
            evidence_detail_parts.append("no_source_tag_in_filename_and_no_embedded_tags")
            formal_use_evidence = "no source provenance or license evidence in file"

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
        "attribution": attribution,
        "provenance_method": provenance_method,
        "provenance_confidence": float(provenance_confidence),
        "provenance_conflict_flag": conflict_flag,
        "evidence_detail": "; ".join(evidence_detail_parts),
        "formal_use_status": formal_use_status,
        "formal_use_evidence": formal_use_evidence,
    }


def _build_provenance_report(meta_df: pd.DataFrame) -> str:
    total = len(meta_df)
    resolved_site = int((meta_df["source_site"] != "unknown").sum()) if total else 0
    unresolved_site = total - resolved_site

    lines = [
        "# BioCASE Stage 3 Provenance, Metadata & Licensing Report",
        "",
        f"- **Total Audio Instances Audited:** {total}",
        f"- **Identified Download Site (`source_site != unknown`):** {resolved_site}",
        f"- **Unresolved Download Site (`source_site == unknown`):** {unresolved_site}",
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
        verify_stage_checksums(output_resolved, "3")
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 3 verify-only.")
        files_df = pd.read_parquet(files_path)
        expected_ids = set(
            files_df.loc[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried"), "instance_id"]
        )

        sm_df = verify_parquet_schema(output_resolved / "facts/source_metadata.parquet", SOURCE_METADATA_SCHEMA)
        rec_df = verify_parquet_schema(output_resolved / "facts/source_recordings.parquet", SOURCE_RECORDINGS_SCHEMA)
        lic_df = verify_parquet_schema(output_resolved / "facts/license_attribution.parquet", LICENSE_ATTRIBUTION_SCHEMA)
        unres_df = verify_parquet_schema(output_resolved / "facts/unresolved_provenance.parquet", SOURCE_METADATA_SCHEMA)

        if not sm_df["source_metadata_id"].is_unique:
            raise AssertionError("source_metadata.parquet PK is not unique!")
        if not lic_df["source_metadata_id"].is_unique:
            raise AssertionError("license_attribution.parquet PK is not unique!")
        if set(sm_df["instance_id"]) != expected_ids or set(rec_df["instance_id"]) != expected_ids:
            raise AssertionError("Stage 3 instance_id set does not match Stage 1 audio files!")
        if len(unres_df) != int((sm_df["source_site"] == "unknown").sum()):
            raise AssertionError("unresolved_provenance.parquet row count mismatch!")

        LOGGER.info("Stage 3 verify-only passed (%d rows, schemas/checksums/coverage verified).", len(sm_df))
        return {"status": "verified", "rows": len(sm_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 3 dry-run: facts/files.parquet not yet generated (will read after Stage 1).")
            return {"status": "dry_run_ok", "queued_audio_files": None}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stage 1 first.")

    if not dry_run:
        if not is_stage_completed(output_resolved, "1"):
            raise RuntimeError("Stage 1 dependency not satisfied; run Stage 1 first.")
        if not is_stage_completed(output_resolved, "2"):
            raise RuntimeError("Stage 2 dependency not satisfied; run Stage 2 first.")

    files_df = pd.read_parquet(files_path)
    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    audio_df = audio_df.sort_values("relative_path").reset_index(drop=True)

    if dry_run:
        LOGGER.info("Stage 3 dry-run: %d audio files queued for provenance audit.", len(audio_df))
        return {"status": "dry_run_ok", "queued_audio_files": len(audio_df)}

    files_sig = compute_files_signature(files_df)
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
