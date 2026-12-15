"""Stage 3: Download-site provenance, embedded metadata, and licensing."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import mutagen
import pandas as pd

from biocase_pipeline.checkpoint import (
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_recording_id, make_source_metadata_id
from biocase_pipeline.io_utils import atomic_write_text, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage3")

XC_FILENAME_RE = re.compile(r"__xc__XC(\d+)\.(?:wav|mp3|flac|ogg)$", re.IGNORECASE)
XC_URL_RE = re.compile(r"xeno-canto\.org/(\d+)", re.IGNORECASE)
ESC50_FILENAME_RE = re.compile(r"__esc50__(\d+-\d+-[A-Za-z]-\d+)\.wav$", re.IGNORECASE)
RW_FILENAME_RE = re.compile(r"__(rwtrain|rwtest)__(.+)\.(?:wav|mp3|flac|ogg)$", re.IGNORECASE)

STAGE3_OUTPUTS = [
    "facts/source_metadata.parquet",
    "facts/source_recordings.parquet",
    "facts/license_attribution.parquet",
    "facts/unresolved_provenance.parquet",
    "reports/provenance_coverage_report.md",
]


def _extract_mutagen_tags(path: Path) -> dict[str, str]:
    """Read embedded tags with mutagen without modifying the file."""
    tags_out: dict[str, str] = {}
    try:
        mf = mutagen.File(path)
    except Exception:
        return tags_out
    if mf is None or not getattr(mf, "tags", None):
        return tags_out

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
        tags_out[k_str] = v_str
    return tags_out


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


def _resolve_provenance_one(
    row: pd.Series,
    file_path: Path,
) -> dict[str, Any]:
    """Identify source provenance from file-level evidence only."""
    instance_id = str(row["instance_id"])
    content_id = str(row["content_id"])
    filename = str(row["filename"])
    folder_category = str(row["top_level_category"])

    tags = _extract_mutagen_tags(file_path)
    has_tags = bool(tags)

    xc_fn_match = XC_FILENAME_RE.search(filename)
    woaf = tags.get("WOAF", "")
    xc_url_match = XC_URL_RE.search(woaf) or XC_URL_RE.search(tags.get("COMM::eng", ""))
    talb = tags.get("TALB", "").strip().lower()

    esc_match = ESC50_FILENAME_RE.search(filename)
    rw_match = RW_FILENAME_RE.search(filename)

    source_site = "unknown"
    source_dataset = "unknown"
    source_recording_id: str | None = None
    raw_filename_token: str | None = None
    source_page_url: str | None = None
    source_file_url: str | None = None
    source_label: str | None = None
    recordist: str | None = None
    recording_date: str | None = None
    locality: str | None = None
    vocalization_type: str | None = None
    also_species: str | None = None
    license_str = "unknown"
    attribution: str | None = None
    provenance_method = "unresolved"
    provenance_confidence = 0.0
    evidence_detail_parts: list[str] = []
    formal_use_status = "unknown"
    formal_use_evidence = "no_verified_license_or_owner_decision"
    conflict_flag = False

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

        source_label = tags.get("TIT2") or None
        recordist = tags.get("TPE1") or None
        attribution = tags.get("WCOP") or None
        if tags.get("COMM::eng"):
            parsed = _parse_xc_comment(tags["COMM::eng"])
            locality = parsed["locality"]
            recording_date = parsed["recording_date"]
            vocalization_type = parsed["vocalization_type"]
            also_species = parsed["also_species"]

        license_str = "unresolved_requires_xeno_canto_api_or_page_check"
        formal_use_status = "unknown"
        formal_use_evidence = (
            "xeno-canto per-recording CC license not embedded in file; requires API/page verification"
        )

    elif esc_match:
        clip_id = esc_match.group(1)
        source_site = "github_karolpiczak_esc50"
        source_dataset = "ESC-50"
        source_recording_id = clip_id
        source_page_url = "https://github.com/karolpiczak/ESC-50"
        provenance_method = "filename_source_tag_and_official_esc50_pattern"
        provenance_confidence = 0.95
        evidence_detail_parts.append(f"filename_esc50_pattern:{clip_id}")
        license_str = "CC BY-NC 4.0 (ESC-50 dataset; underlying Freesound clips vary)"
        attribution = "Karol J. Piczak / ESC-50 contributors"
        formal_use_status = "pending"
        formal_use_evidence = "ESC-50 documented as CC BY-NC 4.0; requires owner formal-use review"

    elif rw_match:
        ds_tag = rw_match.group(1).lower()
        raw_filename_token = rw_match.group(2)
        source_site = "unknown"
        source_dataset = ds_tag
        provenance_method = "filename_dataset_tag_unresolved_site"
        provenance_confidence = 0.40
        evidence_detail_parts.append(f"filename_tag={ds_tag};no_embedded_tags_or_url")
        license_str = "unknown"
        formal_use_status = "unknown"
        formal_use_evidence = f"download site for '{ds_tag}' not established from file-level evidence"

    else:
        provenance_method = "unresolved"
        provenance_confidence = 0.0
        evidence_detail_parts.append("no_source_tag_in_filename_and_no_embedded_tags")
        license_str = "unknown"
        formal_use_status = "unknown"
        formal_use_evidence = "no source provenance or license evidence in file"

    recording_id, rec_basis = make_recording_id(source_site, source_recording_id, content_id)

    return {
        "source_metadata_id": make_source_metadata_id(instance_id),
        "instance_id": instance_id,
        "recording_id": recording_id,
        "recording_id_basis": rec_basis,
        "folder_category": folder_category,
        "source_site": source_site,
        "source_dataset": source_dataset,
        "source_recording_id": source_recording_id,
        "raw_filename_token": raw_filename_token,
        "source_page_url": source_page_url,
        "source_file_url": source_file_url,
        "source_label": source_label,
        "recordist": recordist,
        "recording_date": recording_date,
        "locality": locality,
        "vocalization_type": vocalization_type,
        "also_species": also_species,
        "has_embedded_tags": has_tags,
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
        "| Source Site | Source Dataset | Count | Formal-Use Status |",
        "|---|---|---:|---|",
    ]
    if total:
        grp = meta_df.groupby(["source_site", "source_dataset", "formal_use_status"], dropna=False).size()
        for (site, ds, fus), cnt in grp.items():
            lines.append(f"| `{site}` | `{ds}` | {cnt} | `{fus}` |")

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
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 3: download-site provenance, metadata, and licensing."""
    primary_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        missing = [rel for rel in STAGE3_OUTPUTS if not (output_resolved / rel).exists()]
        if missing:
            raise FileNotFoundError(f"Stage 3 verify-only failed; missing outputs: {missing}")
        if not is_stage_completed(output_resolved, "3"):
            raise RuntimeError("Stage 3 is not marked completed in stage_status.json.")
        sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
        if not sm_df["source_metadata_id"].is_unique:
            raise AssertionError("source_metadata.parquet PK is not unique!")
        LOGGER.info("Stage 3 verify-only passed (%d rows).", len(sm_df))
        return {"status": "verified", "rows": len(sm_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 3 dry-run: facts/files.parquet not yet generated (will read after Stage 1).")
            return {"status": "dry_run_ok", "queued_audio_files": None}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stage 1 first.")

    files_df = pd.read_parquet(files_path)
    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    audio_df = audio_df.sort_values("relative_path").reset_index(drop=True)

    if dry_run:
        LOGGER.info("Stage 3 dry-run: %d audio files queued for provenance audit.", len(audio_df))
        return {"status": "dry_run_ok", "queued_audio_files": len(audio_df)}

    if resume and is_stage_completed(output_resolved, "3"):
        sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
        LOGGER.info("Stage 3 already completed (%d rows); skipping.", len(sm_df))
        return {"status": "skipped_completed", "rows": len(sm_df)}

    mark_stage_started(output_resolved, "3", run_id)

    rows = []
    for idx, (_, row) in enumerate(audio_df.iterrows(), start=1):
        fpath = primary_resolved / str(row["relative_path"])
        rows.append(_resolve_provenance_one(row, fpath))
        if idx % 1000 == 0:
            LOGGER.info("Stage 3 inspected %d / %d files...", idx, len(audio_df))

    meta_df = pd.DataFrame(rows)
    if not meta_df["source_metadata_id"].is_unique:
        raise AssertionError("Duplicate source_metadata_id in Stage 3!")

    rec_cols = [
        "recording_id",
        "recording_id_basis",
        "instance_id",
        "source_site",
        "source_dataset",
        "source_recording_id",
        "source_page_url",
        "source_label",
        "recordist",
        "recording_date",
        "locality",
    ]
    lic_cols = [
        "source_metadata_id",
        "instance_id",
        "source_site",
        "source_dataset",
        "license",
        "attribution",
        "formal_use_status",
        "formal_use_evidence",
    ]
    unresolved_df = meta_df[meta_df["source_site"] == "unknown"].reset_index(drop=True)

    write_parquet(meta_df, output_resolved / "facts/source_metadata.parquet")
    write_parquet(meta_df[rec_cols], output_resolved / "facts/source_recordings.parquet")
    write_parquet(meta_df[lic_cols], output_resolved / "facts/license_attribution.parquet")
    write_parquet(unresolved_df, output_resolved / "facts/unresolved_provenance.parquet")

    report_md = _build_provenance_report(meta_df)
    atomic_write_text(output_resolved / "reports/provenance_coverage_report.md", report_md)

    metrics = {
        "total_audio_instances": int(len(meta_df)),
        "resolved_source_site": int((meta_df["source_site"] != "unknown").sum()),
        "unresolved_source_site": int(len(unresolved_df)),
        "with_embedded_tags": int(meta_df["has_embedded_tags"].sum()),
    }
    mark_stage_completed(output_resolved, "3", run_id, outputs=STAGE3_OUTPUTS, metrics=metrics)
    LOGGER.info("Stage 3 completed: %s", metrics)
    return {"status": "completed", **metrics}
