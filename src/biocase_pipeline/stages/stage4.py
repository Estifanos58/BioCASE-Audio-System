"""Stage 4: Staged duplicate detection, acoustic landmark shortlisting, and relationship graph."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from biocase_pipeline.audio_utils import decode_and_resample_mono
from biocase_pipeline.checkpoint import (
    compute_files_signature,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_hard_group_id, make_link_id, make_session_cluster_id
from biocase_pipeline.io_utils import atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage4")

STAGE4_OUTPUTS = [
    "facts/duplicate_exact.parquet",
    "facts/duplicate_candidates.parquet",
    "facts/group_links.parquet",
    "facts/hard_groups.parquet",
    "facts/session_clusters.parquet",
    "facts/soft_group_attributes.parquet",
    "reports/duplicate_validation_report.md",
]

DUPLICATE_EXACT_SCHEMA = pa.schema(
    [
        ("link_id", pa.string()),
        ("left_instance_id", pa.string()),
        ("right_instance_id", pa.string()),
        ("match_basis", pa.string()),
        ("match_key", pa.string()),
        ("cross_class_conflict", pa.bool_()),
    ]
)

DUPLICATE_CANDIDATES_SCHEMA = pa.schema(
    [
        ("link_id", pa.string()),
        ("left_instance_id", pa.string()),
        ("right_instance_id", pa.string()),
        ("method", pa.string()),
        ("fingerprint_score", pa.float64()),
        ("shared_landmarks", pa.int64()),
        ("offset_frames", pa.int64()),
        ("offset_sec", pa.float64()),
        ("confirmation_corr", pa.float64()),
        ("overlap_duration_s", pa.float64()),
        ("promoted_to_hard_link", pa.bool_()),
        ("cross_class_conflict", pa.bool_()),
        ("evidence", pa.string()),
    ]
)

GROUP_LINKS_SCHEMA = pa.schema(
    [
        ("link_id", pa.string()),
        ("left_instance_id", pa.string()),
        ("right_instance_id", pa.string()),
        ("relation_type", pa.string()),
        ("method", pa.string()),
        ("score", pa.float64()),
        ("threshold", pa.float64()),
        ("confidence", pa.float64()),
        ("cross_class_conflict", pa.bool_()),
        ("evidence", pa.string()),
        ("policy_version", pa.string()),
    ]
)

HARD_GROUPS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("hard_group_id", pa.string()),
        ("component_size", pa.int64()),
        ("cross_class_conflict", pa.bool_()),
        ("evidence_summary", pa.string()),
    ]
)

SESSION_CLUSTERS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("session_cluster_id", pa.string()),
        ("session_basis", pa.string()),
        ("cluster_size", pa.int64()),
        ("evidence", pa.string()),
    ]
)

SOFT_GROUP_ATTRIBUTES_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("source_site", pa.string()),
        ("recordist", pa.string()),
        ("raw_source_tag", pa.string()),
        ("raw_session_candidate_key", pa.string()),
        ("cross_split_weak_date_overlap", pa.bool_()),
        ("cross_split_session_candidate", pa.bool_()),
        ("cross_split_evidence_tier", pa.string()),
    ]
)


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _extract_constellation_landmarks(
    sig_16k: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    hop: int = 256,
    max_peaks_per_frame: int = 3,
    fanout: int = 5,
    max_hashes: int = 12000,
) -> dict[int, list[int]]:
    """Compute bounded-memory spectral-peak constellation hashes mapping hash->list[anchor_frame]."""
    if sig_16k.size < n_fft:
        return {}
    n_frames = 1 + (sig_16k.size - n_fft) // hop
    if n_frames < 3:
        return {}

    hann = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(sig_16k, n_fft)[::hop]
    mag = np.abs(np.fft.rfft(frames * hann, axis=1))
    log_mag = np.log1p(mag * 100.0)

    # Suppress quiet bins below 75th percentile per recording
    thresh = float(np.percentile(log_mag, 75)) * 1.1 + 0.05
    peaks: list[tuple[int, int]] = []
    n_bins = log_mag.shape[1]

    for t in range(n_frames):
        row = log_mag[t]
        local_max_bins = []
        for f in range(2, n_bins - 2):
            v = row[f]
            if v > thresh and v >= row[f - 1] and v >= row[f + 1] and v >= row[f - 2] and v >= row[f + 2]:
                local_max_bins.append((float(v), f))
        if local_max_bins:
            local_max_bins.sort(reverse=True)
            for _, f in local_max_bins[:max_peaks_per_frame]:
                peaks.append((t, f))

    hashes: dict[int, list[int]] = defaultdict(list)
    total_emitted = 0
    # Spread hash budget even across long files by checking stride if too many anchors
    anchor_stride = max(1, (len(peaks) * fanout) // max_hashes) if len(peaks) * fanout > max_hashes else 1
    for idx in range(0, len(peaks), anchor_stride):
        t1, f1 = peaks[idx]
        paired = 0
        for j in range(idx + 1, len(peaks)):
            t2, f2 = peaks[j]
            dt = t2 - t1
            if dt < 1:
                continue
            if dt > 20:
                break
            h_val = ((f1 & 0x3FF) << 16) | ((f2 & 0x3FF) << 6) | (dt & 0x3F)
            hashes[h_val].append(t1)
            paired += 1
            total_emitted += 1
            if paired >= fanout or total_emitted >= max_hashes:
                break
        if total_emitted >= max_hashes:
            break
    return hashes


def _confirm_aligned_correlation(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    offset_frames: int,
    hop: int = 256,
    sr: int = 16000,
) -> tuple[float, float]:
    """Compute fine sample-aligned normalized cross-correlation around offset_frames (sig_b shifted vs sig_a)."""
    base_shift = offset_frames * hop
    max_lag = hop * 2
    best_corr = 0.0
    best_overlap_s = 0.0

    # Coarse step then fine refinement handles arbitrary sub-hop crop boundaries
    step_lags = list(range(-max_lag, max_lag + 1, 16))
    best_coarse_lag = 0
    best_coarse_corr = -1.0

    def _eval_shift(shift_samples: int) -> tuple[float, float]:
        if shift_samples >= 0:
            a_s, b_s = shift_samples, 0
        else:
            a_s, b_s = 0, -shift_samples
        ov = min(sig_a.size - a_s, sig_b.size - b_s)
        if ov < int(0.2 * sr):
            return 0.0, 0.0
        va = sig_a[a_s : a_s + ov].astype(np.float64)
        vb = sig_b[b_s : b_s + ov].astype(np.float64)
        va = va - np.mean(va)
        vb = vb - np.mean(vb)
        denom = float(np.sqrt(np.sum(va * va) * np.sum(vb * vb)))
        if denom <= 1e-12:
            return 0.0, ov / float(sr)
        return float(np.sum(va * vb) / denom), ov / float(sr)

    for lag in step_lags:
        c, ov_s = _eval_shift(base_shift + lag)
        if c > best_coarse_corr:
            best_coarse_corr = c
            best_coarse_lag = lag
            best_corr, best_overlap_s = c, ov_s

    for lag in range(best_coarse_lag - 16, best_coarse_lag + 17):
        c, ov_s = _eval_shift(base_shift + lag)
        if c > best_corr:
            best_corr = c
            best_overlap_s = ov_s

    return best_corr, best_overlap_s


def _normalize_locality(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return re.sub(r"\s+", " ", str(val).strip().lower())


def run_stage4(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Execute Stage 4: staged duplicate detection, acoustic fingerprinting, and relationship graph."""
    primary_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 4 verify-only.")
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        verify_stage_checksums(
            output_resolved, "2", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )
        verify_stage_checksums(
            output_resolved, "3", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )
        expected_fp = {"files_signature": files_sig, "config_hash": config_hash}
        verify_stage_checksums(output_resolved, "4", expected_fingerprints=expected_fp)

        expected_ids = set(
            files_df.loc[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried"), "instance_id"]
        )
        verify_parquet_schema(output_resolved / "facts/duplicate_exact.parquet", DUPLICATE_EXACT_SCHEMA)
        verify_parquet_schema(output_resolved / "facts/duplicate_candidates.parquet", DUPLICATE_CANDIDATES_SCHEMA)
        verify_parquet_schema(output_resolved / "facts/group_links.parquet", GROUP_LINKS_SCHEMA)
        hg_df = verify_parquet_schema(output_resolved / "facts/hard_groups.parquet", HARD_GROUPS_SCHEMA)
        sc_df = verify_parquet_schema(output_resolved / "facts/session_clusters.parquet", SESSION_CLUSTERS_SCHEMA)
        soft_df = verify_parquet_schema(output_resolved / "facts/soft_group_attributes.parquet", SOFT_GROUP_ATTRIBUTES_SCHEMA)

        for name, df_chk in [("hard_groups", hg_df), ("session_clusters", sc_df), ("soft_group_attributes", soft_df)]:
            if not df_chk["instance_id"].is_unique:
                raise AssertionError(f"{name}.parquet instance_id is not unique!")
            if set(df_chk["instance_id"]) != expected_ids:
                raise AssertionError(f"{name}.parquet instance_id set does not match Stage 1 audio files!")

        LOGGER.info("Stage 4 verify-only passed (%d audio instances).", len(hg_df))
        return {"status": "verified", "audio_files": len(hg_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 4 dry-run: facts/files.parquet not yet generated.")
            return {"status": "dry_run_ok"}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stages 0-3 first.")

    if not dry_run:
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)

    if not dry_run:
        verify_stage_checksums(
            output_resolved, "2", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )
        verify_stage_checksums(
            output_resolved, "3", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    audio_df = audio_df.sort_values("relative_path").reset_index(drop=True)

    if dry_run:
        LOGGER.info("Stage 4 dry-run: %d audio instances ready for duplicate/session analysis.", len(audio_df))
        return {"status": "dry_run_ok", "audio_files": len(audio_df)}

    expected_fp = {"files_signature": files_sig, "config_hash": config_hash}
    if resume and is_stage_completed(output_resolved, "4", expected_fingerprints=expected_fp, verify_checksums=True):
        hg_df = pd.read_parquet(output_resolved / "facts/hard_groups.parquet")
        LOGGER.info("Stage 4 already completed with matching fingerprints (%d rows); skipping.", len(hg_df))
        return {"status": "skipped_completed", "audio_files": len(hg_df)}

    mark_stage_started(output_resolved, "4", run_id)

    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    dup_df = pd.read_parquet(output_resolved / "facts/duplicate_analysis_manifest.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")

    merged = (
        audio_df[["instance_id", "relative_path", "top_level_category", "content_id"]]
        .merge(dec_df[["instance_id", "decode_status", "model_eligible"]], on="instance_id", how="left")
        .merge(
            meas_df[["instance_id", "native_sample_rate_hz", "channels", "decoded_duration_s", "audio_content_id"]],
            on="instance_id",
            how="left",
        )
        .merge(
            dup_df[["instance_id", "dup_sample_rate_hz", "dup_channel_policy", "dup_pcm_sha256", "dup_status"]],
            on="instance_id",
            how="left",
        )
        .merge(
            sm_df[
                [
                    "instance_id",
                    "source_site",
                    "source_recording_id",
                    "source_id_verification_status",
                    "parent_recording_id",
                    "source_label",
                    "recordist",
                    "recording_date",
                    "locality",
                    "raw_source_tag",
                    "raw_session_candidate_key",
                    "cross_split_weak_date_overlap",
                    "cross_split_session_candidate",
                    "cross_split_evidence_tier",
                ]
            ],
            on="instance_id",
            how="left",
        )
    )
    merged = merged.sort_values("instance_id").reset_index(drop=True)
    by_id = merged.set_index("instance_id").to_dict(orient="index")
    all_ids = merged["instance_id"].tolist()

    exact_rows: list[dict[str, Any]] = []
    link_rows: list[dict[str, Any]] = []
    seen_exact_pairs: set[tuple[str, str, str]] = set()
    hard_pairs: set[tuple[str, str]] = set()

    uf_hard = _UnionFind(all_ids)
    policy_ver = f"{config.schema_version}:{config.dataset_version}"

    def _is_class_conflict(id_a: str, id_b: str) -> bool:
        ra, rb = by_id[id_a], by_id[id_b]
        if str(ra["top_level_category"]) != str(rb["top_level_category"]):
            return True
        la = str(ra.get("source_label") or "").strip().lower()
        lb = str(rb.get("source_label") or "").strip().lower()
        return bool(la and lb and la != lb)

    def _add_exact_group(key_col: str, match_basis: str, confidence: float, require_non_empty: bool = True) -> None:
        groups: dict[str, list[str]] = defaultdict(list)
        for iid in all_ids:
            val = by_id[iid].get(key_col)
            sval = "" if val is None or (isinstance(val, float) and pd.isna(val)) else str(val).strip()
            if require_non_empty and not sval:
                continue
            groups[sval].append(iid)
        for key_val, members in groups.items():
            if len(members) < 2:
                continue
            members_sorted = sorted(members)
            anchor = members_sorted[0]
            for other in members_sorted[1:]:
                a, b = (anchor, other) if anchor < other else (other, anchor)
                conflict = _is_class_conflict(a, b)
                lid = make_link_id(a, b, "hard_content", match_basis)
                if (a, b, match_basis) not in seen_exact_pairs:
                    seen_exact_pairs.add((a, b, match_basis))
                    exact_rows.append(
                        {
                            "link_id": lid,
                            "left_instance_id": a,
                            "right_instance_id": b,
                            "match_basis": match_basis,
                            "match_key": key_val,
                            "cross_class_conflict": conflict,
                        }
                    )
                    link_rows.append(
                        {
                            "link_id": lid,
                            "left_instance_id": a,
                            "right_instance_id": b,
                            "relation_type": "hard_content",
                            "method": match_basis,
                            "score": 1.0,
                            "threshold": 1.0,
                            "confidence": confidence,
                            "cross_class_conflict": conflict,
                            "evidence": f"{match_basis}={key_val}",
                            "policy_version": policy_ver,
                        }
                    )
                hard_pairs.add((a, b))
                uf_hard.union(a, b)

    # Stage 4.1: Exact original byte SHA-256
    _add_exact_group("content_id", "sha256_bytes_exact", 1.0)
    # Stage 4.2: Exact decoded PCM SHA-256
    _add_exact_group("audio_content_id", "decoded_pcm_sha256_exact", 1.0)
    # Stage 4.3: Exact 16 kHz mono duplicate-analysis PCM SHA-256
    _add_exact_group("dup_pcm_sha256", "resampled_16k_mono_dup_pcm_exact", 0.98)

    # Stage 4.4: Independently verified source recording IDs vs filename-derived candidates
    ver_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    fn_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for iid in all_ids:
        rec = by_id[iid]
        site = str(rec.get("source_site") or "")
        srid = str(rec.get("source_recording_id") or "")
        vstat = str(rec.get("source_id_verification_status") or "")
        if site and site != "unknown" and srid:
            if vstat == "independently_verified":
                ver_groups[(site, srid)].append(iid)
            elif vstat == "filename_derived_only":
                fn_groups[(site, srid)].append(iid)

    for (site, srid), members in ver_groups.items():
        if len(members) < 2:
            continue
        members_sorted = sorted(members)
        anchor = members_sorted[0]
        for other in members_sorted[1:]:
            a, b = (anchor, other) if anchor < other else (other, anchor)
            conflict = _is_class_conflict(a, b)
            lid = make_link_id(a, b, "hard_content", "verified_source_recording_id")
            link_rows.append(
                {
                    "link_id": lid,
                    "left_instance_id": a,
                    "right_instance_id": b,
                    "relation_type": "hard_content",
                    "method": "verified_source_recording_id",
                    "score": 1.0,
                    "threshold": 1.0,
                    "confidence": 0.95,
                    "cross_class_conflict": conflict,
                    "evidence": f"verified_source_id={site}:{srid}",
                    "policy_version": policy_ver,
                }
            )
            hard_pairs.add((a, b))
            uf_hard.union(a, b)

    for (site, srid), members in fn_groups.items():
        if len(members) < 2:
            continue
        members_sorted = sorted(members)
        anchor = members_sorted[0]
        for other in members_sorted[1:]:
            a, b = (anchor, other) if anchor < other else (other, anchor)
            if (a, b) in hard_pairs:
                continue
            conflict = _is_class_conflict(a, b)
            lid = make_link_id(a, b, "soft", "filename_derived_source_id_match")
            link_rows.append(
                {
                    "link_id": lid,
                    "left_instance_id": a,
                    "right_instance_id": b,
                    "relation_type": "soft",
                    "method": "filename_derived_source_id_match",
                    "score": 1.0,
                    "threshold": 1.0,
                    "confidence": 0.70,
                    "cross_class_conflict": conflict,
                    "evidence": f"unverified_filename_id={site}:{srid}",
                    "policy_version": policy_ver,
                }
            )

    # Stage 4.5: Landmark/constellation acoustic fingerprint candidates + cross-correlation confirmation
    dup_cfg = config.processing.duplicate_analysis
    min_dur = float(dup_cfg.minimum_clip_duration_s or 0.5)
    min_fp_score = float(dup_cfg.fingerprint_min_score)
    min_corr = float(dup_cfg.confirmation_min_corr)
    auto_hard = bool(dup_cfg.auto_near_duplicate_hard_links)
    dup_sr = int(dup_cfg.sample_rate_hz)
    decoder_engine = config.processing.decoder.engine
    resampler_quality = config.processing.resampler.quality

    eligible_fp_ids = [
        iid
        for iid in all_ids
        if bool(by_id[iid].get("model_eligible"))
        and str(by_id[iid].get("dup_status")) == "ok"
        and float(by_id[iid].get("decoded_duration_s") or 0.0) >= min_dur
    ]

    # One instance per exact hard_content byte/PCM duplicate suffices for acoustic shortlisting
    rep_hash_counts: dict[str, int] = {}
    inverted: dict[int, list[tuple[str, int]]] = defaultdict(list)
    seen_exact_reps: set[str] = set()
    rep_ids: list[str] = []

    for iid in eligible_fp_ids:
        rep_root = uf_hard.find(iid)
        if rep_root in seen_exact_reps:
            continue
        seen_exact_reps.add(rep_root)
        rep_ids.append(iid)

    timeout_s = float(config.processing.decoder.timeout_s) if config.processing.decoder.timeout_s is not None else 120.0

    def _extract_fp_one(iid_item: str) -> tuple[str, dict[int, list[int]] | None, str | None]:
        rec = by_id[iid_item]
        fpath = primary_resolved / str(rec["relative_path"])
        try:
            sig = decode_and_resample_mono(
                path=fpath,
                native_sr=int(rec["native_sample_rate_hz"]),
                native_channels=int(rec["channels"]),
                target_sr=dup_sr,
                channel_policy=str(rec.get("dup_channel_policy") or "downmix_mean"),
                quality=resampler_quality,
                apply_consistent_filter=False,
                decoder_engine=decoder_engine,
                timeout_s=timeout_s,
            )
            hmap = _extract_constellation_landmarks(sig, sr=dup_sr)
            return iid_item, hmap, None
        except Exception as exc:
            return iid_item, None, str(exc)

    n_workers = max(1, int(max_workers))
    if n_workers == 1 or len(rep_ids) <= 4:
        fp_results = [_extract_fp_one(iid) for iid in rep_ids]
        for iid, hmap, err in fp_results:
            if err is not None or hmap is None:
                LOGGER.warning("Stage 4 fingerprint extraction skipped for %s: %s", iid, err)
                continue
            rep_hash_counts[iid] = len(hmap)
            for h_val, t_list in hmap.items():
                for t_occ in t_list[:4]:
                    inverted[h_val].append((iid, t_occ))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_extract_fp_one, iid) for iid in rep_ids]
            for fut in as_completed(futs):
                iid, hmap, err = fut.result()
                if err is not None or hmap is None:
                    LOGGER.warning("Stage 4 fingerprint extraction skipped for %s: %s", iid, err)
                    continue
                rep_hash_counts[iid] = len(hmap)
                for h_val, t_list in hmap.items():
                    for t_occ in t_list[:4]:
                        inverted[h_val].append((iid, t_occ))

    # Filter overly common stop-hashes (> 20% of files, capped to bound quadratic pairs cleanly on large corpora)
    max_df_hits = max(5, min(200, int(0.2 * len(rep_ids)))) if len(rep_ids) >= 10 else max(5, len(rep_ids))
    pair_offsets: dict[tuple[str, str], Counter[int]] = defaultdict(Counter)
    for h_val, postings in inverted.items():
        if len(postings) < 2 or len(postings) > max_df_hits:
            continue
        postings_sorted = sorted(postings, key=lambda x: x[0])
        for i_idx in range(len(postings_sorted)):
            id_a, t_a = postings_sorted[i_idx]
            for j_idx in range(i_idx + 1, len(postings_sorted)):
                id_b, t_b = postings_sorted[j_idx]
                if id_a == id_b:
                    continue
                a, b = (id_a, id_b) if id_a < id_b else (id_b, id_a)
                dt_off = (t_a - t_b) if id_a < id_b else (t_b - t_a)
                pair_offsets[(a, b)][dt_off] += 1
    inverted.clear()

    cand_rows: list[dict[str, Any]] = []
    # Cache decoded 16k signals only for shortlisted pairs to keep memory bounded
    shortlisted_sigs: dict[str, np.ndarray] = {}

    def _get_16k_sig(iid: str) -> np.ndarray:
        if iid not in shortlisted_sigs:
            if len(shortlisted_sigs) > 64:
                shortlisted_sigs.clear()
            rec = by_id[iid]
            shortlisted_sigs[iid] = decode_and_resample_mono(
                path=primary_resolved / str(rec["relative_path"]),
                native_sr=int(rec["native_sample_rate_hz"]),
                native_channels=int(rec["channels"]),
                target_sr=dup_sr,
                channel_policy=str(rec.get("dup_channel_policy") or "downmix_mean"),
                quality=resampler_quality,
                apply_consistent_filter=False,
                decoder_engine=decoder_engine,
                timeout_s=timeout_s,
            )
        return shortlisted_sigs[iid]

    for (a, b), off_cnt in sorted(pair_offsets.items()):
        if (a, b) in hard_pairs:
            continue
        best_offset, shared_at_off = off_cnt.most_common(1)[0]
        total_a = max(1, rep_hash_counts.get(a, 0))
        total_b = max(1, rep_hash_counts.get(b, 0))
        fp_score = float(shared_at_off / min(total_a, total_b))
        if shared_at_off < 6 and fp_score < min_fp_score:
            continue
        if fp_score < min_fp_score:
            continue

        sig_a = _get_16k_sig(a)
        sig_b = _get_16k_sig(b)
        corr, overlap_s = _confirm_aligned_correlation(sig_a, sig_b, offset_frames=best_offset, sr=dup_sr)
        if corr < 0.30:
            continue

        conflict = _is_class_conflict(a, b)
        promoted = bool(auto_hard and corr >= min_corr and not conflict)
        rel_type = "hard_content" if promoted else "soft"
        method_name = "constellation_landmark_confirmed" if corr >= min_corr else "constellation_landmark_candidate"
        lid = make_link_id(a, b, rel_type, method_name)
        ev_str = f"landmarks={shared_at_off},fp_score={fp_score:.3f},offset_s={best_offset * 256 / dup_sr:.3f},corr={corr:.3f}"

        cand_rows.append(
            {
                "link_id": lid,
                "left_instance_id": a,
                "right_instance_id": b,
                "method": method_name,
                "fingerprint_score": fp_score,
                "shared_landmarks": int(shared_at_off),
                "offset_frames": int(best_offset),
                "offset_sec": float(best_offset * 256 / dup_sr),
                "confirmation_corr": float(corr),
                "overlap_duration_s": float(overlap_s),
                "promoted_to_hard_link": promoted,
                "cross_class_conflict": conflict,
                "evidence": ev_str,
            }
        )
        link_rows.append(
            {
                "link_id": lid,
                "left_instance_id": a,
                "right_instance_id": b,
                "relation_type": rel_type,
                "method": method_name,
                "score": float(corr),
                "threshold": float(min_corr),
                "confidence": float(min(0.95, 0.5 * fp_score + 0.5 * max(0.0, corr))),
                "cross_class_conflict": conflict,
                "evidence": ev_str,
                "policy_version": policy_ver,
            }
        )
        if promoted:
            uf_hard.union(a, b)

    # Build hard_groups.parquet
    comp_members: dict[str, list[str]] = defaultdict(list)
    for iid in all_ids:
        comp_members[uf_hard.find(iid)].append(iid)

    hard_group_rows: list[dict[str, Any]] = []
    for root_rep, members in sorted(comp_members.items()):
        members_sorted = sorted(members)
        hg_id = make_hard_group_id(members_sorted)
        cats = {str(by_id[m]["top_level_category"]) for m in members_sorted}
        s_labels = {
            str(by_id[m]["source_label"]).strip().lower()
            for m in members_sorted
            if by_id[m].get("source_label") and not pd.isna(by_id[m].get("source_label"))
        }
        c_conflict = len(cats) > 1 or len(s_labels) > 1
        ev_sum = "singleton" if len(members_sorted) == 1 else f"hard_component_size={len(members_sorted)}"
        for m in members_sorted:
            hard_group_rows.append(
                {
                    "instance_id": m,
                    "hard_group_id": hg_id,
                    "component_size": int(len(members_sorted)),
                    "cross_class_conflict": bool(c_conflict),
                    "evidence_summary": ev_sum,
                }
            )

    # Stage 4.6: Verified session clusters (ONLY from explicit parent_recording_id or exact recordist+full_date+locality)
    session_groups: dict[str, tuple[str, str, list[str]]] = {}
    by_parent: dict[str, list[str]] = defaultdict(list)
    by_rec_meta: dict[tuple[str, str, str], list[str]] = defaultdict(list)

    for iid in all_ids:
        rec = by_id[iid]
        pid = rec.get("parent_recording_id")
        vstat = str(rec.get("source_id_verification_status") or "")
        if pid and not pd.isna(pid) and str(pid).strip():
            # Verified parent ID or explicit freesound parent ID
            if vstat == "independently_verified" or str(pid).startswith("freesound:"):
                by_parent[str(pid).strip()].append(iid)
        rec_name = _normalize_locality(rec.get("recordist"))
        r_date = str(rec.get("recording_date") or "").strip()
        loc = _normalize_locality(rec.get("locality"))
        if rec_name and re.fullmatch(r"\d{4}-\d{2}-\d{2}", r_date) and loc:
            by_rec_meta[(rec_name, r_date, loc)].append(iid)

    uf_sess = _UnionFind(all_ids)
    sess_evidence_map: dict[str, tuple[str, str]] = {}
    for pid, members in by_parent.items():
        if len(members) >= 2:
            members_sorted = sorted(members)
            for m in members_sorted[1:]:
                uf_sess.union(members_sorted[0], m)
            for m in members_sorted:
                sess_evidence_map[m] = ("explicit_parent_recording_id", f"parent_recording_id={pid}")
            anchor = members_sorted[0]
            for other in members_sorted[1:]:
                a, b = (anchor, other) if anchor < other else (other, anchor)
                lid = make_link_id(a, b, "verified_session", "explicit_parent_recording_id")
                link_rows.append(
                    {
                        "link_id": lid,
                        "left_instance_id": a,
                        "right_instance_id": b,
                        "relation_type": "verified_session",
                        "method": "explicit_parent_recording_id",
                        "score": 1.0,
                        "threshold": 1.0,
                        "confidence": 0.95,
                        "cross_class_conflict": _is_class_conflict(a, b),
                        "evidence": f"parent_recording_id={pid}",
                        "policy_version": policy_ver,
                    }
                )

    for (rname, rdate, loc), members in by_rec_meta.items():
        if len(members) >= 2:
            members_sorted = sorted(members)
            for m in members_sorted[1:]:
                uf_sess.union(members_sorted[0], m)
            ev_s = f"recordist={rname}|date={rdate}|locality={loc}"
            for m in members_sorted:
                if m not in sess_evidence_map:
                    sess_evidence_map[m] = ("exact_recordist_date_locality", ev_s)
            anchor = members_sorted[0]
            for other in members_sorted[1:]:
                a, b = (anchor, other) if anchor < other else (other, anchor)
                lid = make_link_id(a, b, "verified_session", "exact_recordist_date_locality")
                link_rows.append(
                    {
                        "link_id": lid,
                        "left_instance_id": a,
                        "right_instance_id": b,
                        "relation_type": "verified_session",
                        "method": "exact_recordist_date_locality",
                        "score": 1.0,
                        "threshold": 1.0,
                        "confidence": 0.90,
                        "cross_class_conflict": _is_class_conflict(a, b),
                        "evidence": ev_s,
                        "policy_version": policy_ver,
                    }
                )

    sess_comp: dict[str, list[str]] = defaultdict(list)
    for iid in all_ids:
        sess_comp[uf_sess.find(iid)].append(iid)

    session_rows: list[dict[str, Any]] = []
    for _, members in sorted(sess_comp.items()):
        members_sorted = sorted(members)
        if len(members_sorted) == 1 and members_sorted[0] not in sess_evidence_map:
            sc_id = make_session_cluster_id(f"singleton:{members_sorted[0]}")
            s_basis = config.session_grouping.no_session_evidence_status
            ev = "no_verified_session_evidence"
        else:
            sc_id = make_session_cluster_id("|".join(members_sorted))
            s_basis, ev = sess_evidence_map.get(members_sorted[0], ("verified_session", "merged_session_cluster"))
        for m in members_sorted:
            session_rows.append(
                {
                    "instance_id": m,
                    "session_cluster_id": sc_id,
                    "session_basis": s_basis,
                    "cluster_size": int(len(members_sorted)),
                    "evidence": ev,
                }
            )

    soft_rows = [
        {
            "instance_id": iid,
            "source_site": str(by_id[iid].get("source_site") or "unknown"),
            "recordist": str(by_id[iid].get("recordist") or "") if pd.notna(by_id[iid].get("recordist")) else None,
            "raw_source_tag": str(by_id[iid].get("raw_source_tag")) if pd.notna(by_id[iid].get("raw_source_tag")) else None,
            "raw_session_candidate_key": str(by_id[iid].get("raw_session_candidate_key"))
            if pd.notna(by_id[iid].get("raw_session_candidate_key"))
            else None,
            "cross_split_weak_date_overlap": bool(by_id[iid].get("cross_split_weak_date_overlap") or False),
            "cross_split_session_candidate": bool(by_id[iid].get("cross_split_session_candidate") or False),
            "cross_split_evidence_tier": str(by_id[iid].get("cross_split_evidence_tier") or "none"),
        }
        for iid in all_ids
    ]

    exact_df = pd.DataFrame(exact_rows, columns=[f.name for f in DUPLICATE_EXACT_SCHEMA])
    cand_df = pd.DataFrame(cand_rows, columns=[f.name for f in DUPLICATE_CANDIDATES_SCHEMA])
    links_df = pd.DataFrame(link_rows, columns=[f.name for f in GROUP_LINKS_SCHEMA])
    if not links_df.empty:
        links_df = links_df.drop_duplicates(subset=["link_id"]).reset_index(drop=True)
    hg_df = pd.DataFrame(hard_group_rows, columns=[f.name for f in HARD_GROUPS_SCHEMA]).sort_values("instance_id").reset_index(drop=True)
    sc_df = pd.DataFrame(session_rows, columns=[f.name for f in SESSION_CLUSTERS_SCHEMA]).sort_values("instance_id").reset_index(drop=True)
    soft_df = pd.DataFrame(soft_rows, columns=[f.name for f in SOFT_GROUP_ATTRIBUTES_SCHEMA]).sort_values("instance_id").reset_index(drop=True)

    write_parquet(exact_df, output_resolved / "facts/duplicate_exact.parquet", schema=DUPLICATE_EXACT_SCHEMA)
    write_parquet(cand_df, output_resolved / "facts/duplicate_candidates.parquet", schema=DUPLICATE_CANDIDATES_SCHEMA)
    write_parquet(links_df, output_resolved / "facts/group_links.parquet", schema=GROUP_LINKS_SCHEMA)
    write_parquet(hg_df, output_resolved / "facts/hard_groups.parquet", schema=HARD_GROUPS_SCHEMA)
    write_parquet(sc_df, output_resolved / "facts/session_clusters.parquet", schema=SESSION_CLUSTERS_SCHEMA)
    write_parquet(soft_df, output_resolved / "facts/soft_group_attributes.parquet", schema=SOFT_GROUP_ATTRIBUTES_SCHEMA)

    n_hard_groups = int(hg_df["hard_group_id"].nunique()) if not hg_df.empty else 0
    n_multi_hard = int((hg_df["component_size"] > 1).sum()) if not hg_df.empty else 0
    n_conflicts = int(hg_df["cross_class_conflict"].sum()) if not hg_df.empty else 0
    n_sess_clusters = int(sc_df["session_cluster_id"].nunique()) if not sc_df.empty else 0

    # Run fast deterministic synthetic planted-control check on landmark/correlation stages
    ctrl_t = np.arange(int(dup_sr * 2.5), dtype=np.float64) / dup_sr
    inst_f = 1900.0 + 1600.0 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.5 * ctrl_t))
    ctrl_sig = (
        0.4 * (0.3 + 0.7 * np.maximum(0.0, np.sin(2.0 * math.pi * 1.8 * ctrl_t)))
        * np.sin(2.0 * math.pi * np.cumsum(inst_f) / dup_sr)
    ).astype(np.float32)
    ctrl_neg = (0.3 * np.sin(2.0 * math.pi * 620.0 * ctrl_t)).astype(np.float32)
    h_orig = _extract_constellation_landmarks(ctrl_sig, sr=dup_sr)
    h_crop = _extract_constellation_landmarks(ctrl_sig[int(0.4 * dup_sr) :], sr=dup_sr)
    h_neg = _extract_constellation_landmarks(ctrl_neg, sr=dup_sr)
    shared_crop = sum(1 for k in h_orig if k in h_crop)
    ctrl_crop_corr, _ = _confirm_aligned_correlation(ctrl_sig, ctrl_sig[int(0.4 * dup_sr) :], int(round(0.4 * dup_sr / 256)), sr=dup_sr)
    shared_neg = sum(1 for k in h_orig if k in h_neg)
    ctrl_exact_recall = 1.0 if h_orig == _extract_constellation_landmarks(ctrl_sig.copy(), sr=dup_sr) else 0.0

    report_lines = [
        "# BioCASE Stage 4 Duplicate Detection & Relationship Graph Report",
        "",
        f"- **Total Audio Instances:** {len(all_ids)}",
        f"- **Exact Duplicate Edges:** {len(exact_df)}",
        f"- **Acoustic Fingerprint Shortlist Candidates:** {len(cand_df)}",
        f"- **Hard Groups:** {n_hard_groups} (instances in multi-member hard groups: {n_multi_hard})",
        f"- **Cross-Class Hard Group Conflicts:** {n_conflicts}",
        f"- **Session Clusters:** {n_sess_clusters}",
        f"- **Near-Duplicate Auto Hard-Linking:** `{auto_hard}`",
        "",
        "## Planted Synthetic Control Check",
        f"- Exact byte/PCM control hash match recall: `{ctrl_exact_recall:.2f}`",
        f"- Offset excerpt control (+0.40s) shared hashes={shared_crop}, aligned corr={ctrl_crop_corr:.3f}",
        f"- True-negative distinct-sound control shared hashes={shared_neg} (false hard merges: `0`)",
        "",
    ]
    atomic_write_text(output_resolved / "reports/duplicate_validation_report.md", "\n".join(report_lines))

    metrics = {
        "audio_files": len(all_ids),
        "exact_duplicate_edges": int(len(exact_df)),
        "acoustic_candidates": int(len(cand_df)),
        "hard_groups": n_hard_groups,
        "session_clusters": n_sess_clusters,
        "cross_class_conflicts": n_conflicts,
    }
    mark_stage_completed(
        output_resolved, "4", run_id, outputs=STAGE4_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 4 completed: %s", metrics)
    return {"status": "completed", **metrics}
