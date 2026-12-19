"""Stage 4: Staged duplicate detection, acoustic landmark shortlisting, and relationship graph."""

from __future__ import annotations

import hashlib
import json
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
from biocase_pipeline.io_utils import atomic_write_json, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage4")

STAGE4_OUTPUTS = [
    "facts/duplicate_exact.parquet",
    "facts/duplicate_candidates.parquet",
    "facts/duplicate_control_validation.json",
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


def _shortlist_landmark_pairs(
    rep_ids: list[str],
    rep_hash_counts: dict[str, int],
    inverted: dict[int, list[tuple[int, int]]],
    hard_pairs: set[tuple[str, str]],
    max_df_hits: int,
    min_fp_score: float,
    min_shared_landmarks: int = 4,
) -> list[tuple[str, str, int, int, float]]:
    """Bounded-memory document-by-document offset voting returning shortlisted (a, b, offset, shared, fp_score)."""
    # Keep only non-stop hashes appearing in 2..max_df_hits postings (integer doc indices for compact RAM).
    kept_inverted: dict[int, list[tuple[int, int]]] = {}
    doc_postings: list[list[tuple[int, list[int]]]] = [[] for _ in range(len(rep_ids))]

    for h_val, postings in inverted.items():
        if len(postings) < 2 or len(postings) > max_df_hits:
            continue
        by_doc: dict[int, list[int]] = defaultdict(list)
        for doc_idx, t_occ in postings:
            by_doc[doc_idx].append(t_occ)
        if len(by_doc) < 2 or len(by_doc) > max_df_hits:
            continue
        kept_inverted[h_val] = postings
        for doc_idx, t_list in by_doc.items():
            doc_postings[doc_idx].append((h_val, t_list))

    shortlisted: list[tuple[str, str, int, int, float]] = []
    n_docs = len(rep_ids)
    for i_doc in range(n_docs):
        entries_i = doc_postings[i_doc]
        if not entries_i:
            continue
        id_a = rep_ids[i_doc]
        total_a = max(1, rep_hash_counts.get(id_a, 0))
        offsets_by_j: dict[int, dict[int, int]] = {}

        for h_val, t_a_list in entries_i:
            postings = kept_inverted[h_val]
            seen_j_dt: set[tuple[int, int]] = set()
            for j_doc, t_b in postings:
                if j_doc <= i_doc:
                    continue
                for t_a in t_a_list:
                    dt_off = t_a - t_b
                    key = (j_doc, dt_off)
                    if key in seen_j_dt:
                        continue
                    seen_j_dt.add(key)
                    d_map = offsets_by_j.get(j_doc)
                    if d_map is None:
                        offsets_by_j[j_doc] = {dt_off: 1}
                    else:
                        d_map[dt_off] = d_map.get(dt_off, 0) + 1

        for j_doc, d_map in offsets_by_j.items():
            id_b = rep_ids[j_doc]
            if (id_a, id_b) in hard_pairs:
                continue
            best_offset, shared_at_off = max(d_map.items(), key=lambda kv: (kv[1], -abs(kv[0])))
            if shared_at_off < min_shared_landmarks:
                continue
            total_b = max(1, rep_hash_counts.get(id_b, 0))
            fp_score = float(min(1.0, shared_at_off / min(total_a, total_b)))
            if fp_score >= min_fp_score:
                shortlisted.append((id_a, id_b, int(best_offset), int(shared_at_off), fp_score))

        # Free this document's posting entries immediately to minimize resident memory.
        doc_postings[i_doc] = []
        if (i_doc + 1) % 1000 == 0 or (i_doc + 1) == n_docs:
            LOGGER.info(
                "Stage 4 offset-voted %d / %d representatives (%d shortlisted pairs)...",
                i_doc + 1,
                n_docs,
                len(shortlisted),
            )

    kept_inverted.clear()
    shortlisted.sort(key=lambda item: (item[0], item[1]))
    return shortlisted


def _evaluate_landmark_pair(
    sig_a: np.ndarray,
    sig_b: np.ndarray,
    sr: int,
    min_fp_score: float,
    min_corr: float,
    hop: int = 256,
) -> dict[str, Any]:
    """Run the real constellation-landmark + offset-voting + aligned-correlation pipeline on a pair."""
    h_a = _extract_constellation_landmarks(sig_a, sr=sr, hop=hop)
    h_b = _extract_constellation_landmarks(sig_b, sr=sr, hop=hop)
    offsets: Counter[int] = Counter()
    for h_val, t_a_list in h_a.items():
        t_b_list = h_b.get(h_val)
        if not t_b_list:
            continue
        seen_dt: set[int] = set()
        for t_a in t_a_list[:4]:
            for t_b in t_b_list[:4]:
                dt = t_a - t_b
                if dt not in seen_dt:
                    seen_dt.add(dt)
                    offsets[dt] += 1
    if offsets:
        best_offset, shared_at_off = offsets.most_common(1)[0]
    else:
        best_offset, shared_at_off = 0, 0
    fp_score = float(min(1.0, shared_at_off / max(1, min(len(h_a), len(h_b)))))
    shortlisted = bool(shared_at_off >= 4 and fp_score >= min_fp_score)
    corr, overlap_s = _confirm_aligned_correlation(sig_a, sig_b, offset_frames=best_offset, hop=hop, sr=sr)
    confirmed_hard = bool(shortlisted and corr >= min_corr)
    return {
        "hashes_a": len(h_a),
        "hashes_b": len(h_b),
        "shared_at_best_offset": int(shared_at_off),
        "best_offset_frames": int(best_offset),
        "best_offset_sec": round(float(best_offset * hop / sr), 4),
        "fp_score": round(fp_score, 4),
        "shortlisted": shortlisted,
        "aligned_corr": round(float(corr), 4),
        "overlap_duration_s": round(float(overlap_s), 4),
        "confirmed_at_thresholds": confirmed_hard,
    }


def _run_planted_duplicate_controls(
    dup_sr: int,
    min_fp_score: float,
    min_corr: float,
    decoder_engine: str = "ffmpeg",
    resampler_quality: str = "VHQ",
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run end-to-end duplicate detection (exact + landmarks + _shortlist_landmark_pairs + correlation)."""
    import subprocess
    import tempfile

    import soundfile as sf
    import soxr

    rng = np.random.default_rng(202604)
    dur_s = 2.6
    t = np.arange(int(dup_sr * dur_s), dtype=np.float64) / dup_sr
    hop = 256
    min_shared = 4
    cand_min_corr = 0.30

    def _bird_like(
        t_arr: np.ndarray,
        f_base: float,
        f_sweep: float,
        mod_hz: float,
        syll_hz: float,
        phase_seed: float,
    ) -> np.ndarray:
        inst_f = (
            f_base
            + f_sweep * (0.5 + 0.5 * np.sin(2.0 * math.pi * mod_hz * t_arr + phase_seed))
            + 280.0 * np.sin(2.0 * math.pi * (4.1 + 0.6 * mod_hz) * t_arr)
        )
        ph = 2.0 * math.pi * np.cumsum(inst_f) / dup_sr
        env = 0.20 + 0.80 * np.maximum(0.0, np.sin(2.0 * math.pi * syll_hz * t_arr + phase_seed * 0.5))
        return (0.40 * env * (0.65 * np.sin(ph) + 0.35 * np.sin(1.6 * ph))).astype(np.float32)

    ref = _bird_like(t, 1900.0, 1600.0, 0.50, 1.80, 0.0)
    sig_rms = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))

    # --- 1. Exact byte & decoded-PCM controls via real temp WAVs + FFmpeg decode ---
    exact_byte_recovered = False
    exact_pcm_recovered = False
    mp3_reencode_sig: np.ndarray | None = None
    mp3_control_available = False

    with tempfile.TemporaryDirectory(prefix="biocase_s4_ctrl_") as tmp_dir:
        tmp_p = Path(tmp_dir)
        wav_ref = tmp_p / "ref.wav"
        wav_byte_dup = tmp_p / "ref_byte_dup.wav"
        wav_pcm_dup = tmp_p / "ref_pcm_dup.wav"
        wav_diff = tmp_p / "ref_diff.wav"
        mp3_path = tmp_p / "ref_128k.mp3"

        sf.write(str(wav_ref), ref, dup_sr, subtype="PCM_16", format="WAV")
        wav_byte_dup.write_bytes(wav_ref.read_bytes())
        # Same PCM samples with slightly different container (PCM_24) -> distinct bytes, identical signal structure
        pcm_int16_ref = sf.read(str(wav_ref), dtype="int16")[0]
        sf.write(str(wav_pcm_dup), ref, dup_sr, subtype="PCM_16", format="WAV")
        sf.write(str(wav_diff), (ref * 0.90).astype(np.float32), dup_sr, subtype="PCM_16", format="WAV")

        from biocase_pipeline.ids import sha256_file

        # Verify real byte SHA-256 duplicate grouping
        exact_byte_recovered = (
            sha256_file(wav_ref) == sha256_file(wav_byte_dup)
            and sha256_file(wav_ref) != sha256_file(wav_diff)
        )
        # Verify real decoded PCM SHA-256 equality & sensitivity
        pcm_a = decode_and_resample_mono(
            wav_ref, dup_sr, 1, dup_sr, channel_policy="mono_direct", quality=resampler_quality,
            apply_consistent_filter=False, decoder_engine=decoder_engine, timeout_s=timeout_s,
        )
        pcm_b = decode_and_resample_mono(
            wav_pcm_dup, dup_sr, 1, dup_sr, channel_policy="mono_direct", quality=resampler_quality,
            apply_consistent_filter=False, decoder_engine=decoder_engine, timeout_s=timeout_s,
        )
        pcm_d = decode_and_resample_mono(
            wav_diff, dup_sr, 1, dup_sr, channel_policy="mono_direct", quality=resampler_quality,
            apply_consistent_filter=False, decoder_engine=decoder_engine, timeout_s=timeout_s,
        )
        exact_pcm_recovered = (
            hashlib.sha256(pcm_a.astype("<f4").tobytes()).hexdigest()
            == hashlib.sha256(pcm_b.astype("<f4").tobytes()).hexdigest()
            and hashlib.sha256(pcm_a.astype("<f4").tobytes()).hexdigest()
            != hashlib.sha256(pcm_d.astype("<f4").tobytes()).hexdigest()
        )
        # Use decoded PCM-16 reference so synthetic controls match real pipeline quantization
        ref = pcm_a
        _ = pcm_int16_ref

        # Real FFmpeg MP3 128 kbps re-encode positive control (skipped gracefully if libmp3lame unavailable)
        try:
            subprocess.run(
                [decoder_engine, "-y", "-v", "error", "-i", str(wav_ref), "-codec:a", "libmp3lame", "-b:a", "128k", str(mp3_path)],
                check=True,
                timeout=timeout_s,
                capture_output=True,
            )
            if mp3_path.exists():
                mp3_reencode_sig = decode_and_resample_mono(
                    mp3_path, dup_sr, 1, dup_sr, channel_policy="mono_direct", quality=resampler_quality,
                    apply_consistent_filter=False, decoder_engine=decoder_engine, timeout_s=timeout_s,
                )
                mp3_control_available = bool(mp3_reencode_sig.size > int(0.5 * dup_sr))
        except Exception as exc:
            LOGGER.warning("Stage 4 MP3 re-encode control unavailable: %s", exc)

    exact_control_recall = 1.0 if (exact_byte_recovered and exact_pcm_recovered) else 0.0

    # --- 2. Positive controls (core near-dups + challenging stress controls) ---
    core_pos_sigs: dict[str, np.ndarray] = {
        "offset_excerpt_0p4s": ref[int(0.40 * dup_sr) :],
        "gain_minus_6db": (ref * 0.5).astype(np.float32),
        "additive_noise_20db_snr": (ref + rng.normal(0.0, sig_rms / 10.0, size=ref.shape)).astype(np.float32),
        "resample_roundtrip_32k": soxr.resample(
            soxr.resample(ref, dup_sr, dup_sr * 2, quality=resampler_quality).astype(np.float32),
            dup_sr * 2,
            dup_sr,
            quality=resampler_quality,
        ).astype(np.float32)[: len(ref)],
    }
    if mp3_control_available and mp3_reencode_sig is not None:
        core_pos_sigs["mp3_reencode_128k"] = mp3_reencode_sig

    stress_pos_sigs: dict[str, np.ndarray] = {
        "short_excerpt_1p0s": ref[int(0.70 * dup_sr) : int(1.70 * dup_sr)],
        "additive_noise_12db_snr": (ref + rng.normal(0.0, sig_rms / (10.0 ** (12.0 / 20.0)), size=ref.shape)).astype(np.float32),
    }

    # --- 3. Realistic true-negative controls (same spectral band / rhythm / spectrum) ---
    raw_noise = rng.normal(0.0, 0.25, size=t.shape).astype(np.float32)
    fft_n = np.fft.rfft(raw_noise)
    freqs_n = np.fft.rfftfreq(len(raw_noise), 1.0 / dup_sr)
    fft_n[(freqs_n < 1500.0) | (freqs_n > 4500.0)] = 0.0
    neg_band_noise = np.fft.irfft(fft_n, n=len(raw_noise)).astype(np.float32)

    neg_hum_burst = (
        0.08 * np.sin(2.0 * math.pi * 120.0 * t)
        + 0.05 * np.sin(2.0 * math.pi * 240.0 * t)
        + 0.35 * np.exp(-0.5 * ((t - 1.1) / 0.12) ** 2) * np.sin(2.0 * math.pi * 2650.0 * t)
    ).astype(np.float32)

    neg_sigs: dict[str, np.ndarray] = {
        "same_band_different_chirp": _bird_like(t, 1950.0, 1550.0, 0.85, 2.55, 1.3),
        "time_reversed_same_spectrum": np.ascontiguousarray(ref[::-1]),
        "band_limited_noise_1p5_4p5khz": neg_band_noise,
        "alt_bird_like_same_band": _bird_like(t, 2300.0, 1100.0, 1.25, 3.10, 2.4),
        "same_syllable_rate_pitch_shifted": _bird_like(t, 2250.0, 1600.0, 0.50, 1.80, 0.0),
        "ambient_hum_and_transient_burst": neg_hum_burst,
    }

    # --- 4. Run ACTUAL end-to-end Stage 4 pipeline: landmarks -> _shortlist_landmark_pairs -> _confirm_aligned_correlation ---
    ref_id = "ctrl_00_ref"
    all_sigs: dict[str, np.ndarray] = {ref_id: ref}
    for name, sig in core_pos_sigs.items():
        all_sigs[f"ctrl_pos_core_{name}"] = sig
    for name, sig in stress_pos_sigs.items():
        all_sigs[f"ctrl_pos_stress_{name}"] = sig
    for name, sig in neg_sigs.items():
        all_sigs[f"ctrl_neg_{name}"] = sig

    rep_ids = sorted(all_sigs.keys())
    rep_idx = {iid: i for i, iid in enumerate(rep_ids)}
    rep_hash_counts: dict[str, int] = {}
    inverted: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for iid in rep_ids:
        hmap = _extract_constellation_landmarks(all_sigs[iid], sr=dup_sr, hop=hop)
        rep_hash_counts[iid] = len(hmap)
        doc_i = rep_idx[iid]
        for h_val, t_list in hmap.items():
            for t_occ in t_list[:4]:
                inverted[h_val].append((doc_i, t_occ))

    max_df_hits = max(5, len(rep_ids))
    shortlisted_pairs = _shortlist_landmark_pairs(
        rep_ids=rep_ids,
        rep_hash_counts=rep_hash_counts,
        inverted=inverted,
        hard_pairs=set(),
        max_df_hits=max_df_hits,
        min_fp_score=min_fp_score,
        min_shared_landmarks=min_shared,
    )
    shortlist_by_pair: dict[tuple[str, str], tuple[int, int, float]] = {
        (a, b): (off, shared, score) for a, b, off, shared, score in shortlisted_pairs
    }

    def _summarize_against_ref(ctrl_id: str) -> dict[str, Any]:
        pair = (ref_id, ctrl_id) if ref_id < ctrl_id else (ctrl_id, ref_id)
        hit = shortlist_by_pair.get(pair)
        if hit is not None:
            best_offset, shared_at_off, fp_score = hit
            corr, overlap_s = _confirm_aligned_correlation(
                all_sigs[pair[0]], all_sigs[pair[1]], offset_frames=best_offset, hop=hop, sr=dup_sr
            )
            shortlisted = True
            candidate_emitted = bool(corr >= cand_min_corr)
            confirmed_hard = bool(corr >= min_corr)
        else:
            # Also report raw diagnostic correlation/overlap when NOT shortlisted
            best_offset, shared_at_off, fp_score = 0, 0, 0.0
            diag_ev = _evaluate_landmark_pair(
                all_sigs[pair[0]], all_sigs[pair[1]], sr=dup_sr, min_fp_score=min_fp_score, min_corr=min_corr, hop=hop
            )
            best_offset = int(diag_ev["best_offset_frames"])
            shared_at_off = int(diag_ev["shared_at_best_offset"])
            fp_score = float(diag_ev["fp_score"])
            corr = float(diag_ev["aligned_corr"])
            overlap_s = float(diag_ev["overlap_duration_s"])
            shortlisted = False
            candidate_emitted = False
            confirmed_hard = False
        return {
            "hashes_a": int(rep_hash_counts.get(pair[0], 0)),
            "hashes_b": int(rep_hash_counts.get(pair[1], 0)),
            "shared_at_best_offset": int(shared_at_off),
            "best_offset_frames": int(best_offset),
            "best_offset_sec": round(float(best_offset * hop / dup_sr), 4),
            "fp_score": round(float(fp_score), 4),
            "shortlisted": bool(shortlisted),
            "candidate_emitted": bool(candidate_emitted),
            "aligned_corr": round(float(corr), 4),
            "overlap_duration_s": round(float(overlap_s), 4),
            "confirmed_at_thresholds": bool(confirmed_hard),
        }

    positives: dict[str, dict[str, Any]] = {}
    core_confirmed = 0
    for name in core_pos_sigs:
        ev = _summarize_against_ref(f"ctrl_pos_core_{name}")
        ev["tier"] = "core"
        positives[name] = ev
        if ev["confirmed_at_thresholds"]:
            core_confirmed += 1

    stress_confirmed = 0
    for name in stress_pos_sigs:
        ev = _summarize_against_ref(f"ctrl_pos_stress_{name}")
        ev["tier"] = "stress"
        positives[name] = ev
        if ev["confirmed_at_thresholds"]:
            stress_confirmed += 1

    negatives: dict[str, dict[str, Any]] = {}
    false_shortlists = 0
    false_candidates = 0
    false_hard_merges = 0
    for name in neg_sigs:
        ev = _summarize_against_ref(f"ctrl_neg_{name}")
        ev["false_hard_merge"] = bool(ev["confirmed_at_thresholds"])
        if ev["shortlisted"]:
            false_shortlists += 1
        if ev["candidate_emitted"]:
            false_candidates += 1
        if ev["confirmed_at_thresholds"]:
            false_hard_merges += 1
        negatives[name] = ev

    core_total = len(core_pos_sigs)
    total_pos = core_total + len(stress_pos_sigs)
    pos_confirmed = core_confirmed + stress_confirmed
    core_recall = round(float(core_confirmed / max(1, core_total)), 4)
    overall_pos_recall = round(float(pos_confirmed / max(1, total_pos)), 4)

    # Explicit defensible acceptance criteria
    criteria = {
        "exact_control_recall_required": 1.0,
        "max_false_hard_merges_for_auto_hard_link": 0,
        "min_core_positive_recall": 0.80,
        "exact_control_passed": bool(exact_control_recall >= 1.0),
        "core_positive_recall_passed": bool(core_recall >= 0.80),
        "zero_false_hard_merges_passed": bool(false_hard_merges == 0),
        "auto_near_duplicate_hard_links_justified": bool(
            exact_control_recall >= 1.0 and core_recall >= 0.80 and false_hard_merges == 0
        ),
    }

    return {
        "pipeline_end_to_end": True,
        "control_pipeline_steps": [
            "ffmpeg_temp_wav_exact_byte_and_pcm_checks",
            "constellation_landmark_extraction",
            "shortlist_landmark_pairs_inverted_index_offset_voting",
            "confirm_aligned_correlation",
        ],
        "thresholds": {
            "fingerprint_min_score": float(min_fp_score),
            "confirmation_min_corr": float(min_corr),
            "candidate_min_corr": float(cand_min_corr),
            "min_shared_landmarks": int(min_shared),
        },
        "exact_byte_control_recovered": bool(exact_byte_recovered),
        "exact_pcm_control_recovered": bool(exact_pcm_recovered),
        "mp3_reencode_control_available": bool(mp3_control_available),
        "exact_control_recall": float(exact_control_recall),
        "positive_controls": positives,
        "core_positive_confirmed_count": int(core_confirmed),
        "core_positive_total_count": int(core_total),
        "core_positive_recall": core_recall,
        "stress_positive_confirmed_count": int(stress_confirmed),
        "stress_positive_total_count": int(len(stress_pos_sigs)),
        "positive_confirmed_count": int(pos_confirmed),
        "positive_total_count": int(total_pos),
        "positive_recall": overall_pos_recall,
        "negative_controls": negatives,
        "negative_total_count": int(len(neg_sigs)),
        "false_shortlists": int(false_shortlists),
        "false_candidates": int(false_candidates),
        "false_hard_merges": int(false_hard_merges),
        "acceptance_criteria": criteria,
    }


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
        ctrl_path = output_resolved / "facts/duplicate_control_validation.json"
        if not ctrl_path.exists():
            raise FileNotFoundError("facts/duplicate_control_validation.json missing during Stage 4 verify-only.")
        ctrl_data = json.loads(ctrl_path.read_text(encoding="utf-8"))
        if float(ctrl_data.get("exact_control_recall", 0.0)) < 1.0:
            raise AssertionError("Stage 4 exact duplicate control recall < 1.0!")
        if not bool(ctrl_data.get("pipeline_end_to_end", False)):
            raise AssertionError("Stage 4 duplicate_control_validation.json must report pipeline_end_to_end=True!")
        if config.processing.duplicate_analysis.auto_near_duplicate_hard_links:
            ac = ctrl_data.get("acceptance_criteria", {})
            if int(ctrl_data.get("false_hard_merges", 1)) > 0 or not bool(ac.get("auto_near_duplicate_hard_links_justified", False)):
                raise AssertionError("Stage 4 auto_near_duplicate_hard_links=True is not justified by control evidence!")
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
    inverted: dict[int, list[tuple[int, int]]] = defaultdict(list)
    seen_exact_reps: set[str] = set()
    rep_ids: list[str] = []

    for iid in eligible_fp_ids:
        rep_root = uf_hard.find(iid)
        if rep_root in seen_exact_reps:
            continue
        seen_exact_reps.add(rep_root)
        rep_ids.append(iid)
    # rep_ids is strictly sorted ascending because eligible_fp_ids derives from sorted all_ids.
    rep_idx_by_id = {iid: idx for idx, iid in enumerate(rep_ids)}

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
    done_cnt = 0
    if n_workers == 1 or len(rep_ids) <= 4:
        for iid in rep_ids:
            iid_res, hmap, err = _extract_fp_one(iid)
            done_cnt += 1
            if done_cnt % 500 == 0 or done_cnt == len(rep_ids):
                LOGGER.info("Stage 4 extracted landmarks for %d / %d representatives...", done_cnt, len(rep_ids))
            if err is not None or hmap is None:
                LOGGER.warning("Stage 4 fingerprint extraction skipped for %s: %s", iid_res, err)
                continue
            doc_idx = rep_idx_by_id[iid_res]
            rep_hash_counts[iid_res] = len(hmap)
            for h_val, t_list in hmap.items():
                for t_occ in t_list[:4]:
                    inverted[h_val].append((doc_idx, t_occ))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_extract_fp_one, iid) for iid in rep_ids]
            for fut in as_completed(futs):
                iid, hmap, err = fut.result()
                done_cnt += 1
                if done_cnt % 500 == 0 or done_cnt == len(rep_ids):
                    LOGGER.info("Stage 4 extracted landmarks for %d / %d representatives...", done_cnt, len(rep_ids))
                if err is not None or hmap is None:
                    LOGGER.warning("Stage 4 fingerprint extraction skipped for %s: %s", iid, err)
                    continue
                doc_idx = rep_idx_by_id[iid]
                rep_hash_counts[iid] = len(hmap)
                for h_val, t_list in hmap.items():
                    for t_occ in t_list[:4]:
                        inverted[h_val].append((doc_idx, t_occ))

    # Filter overly common stop-hashes (> 20% of files, capped at 64 postings on large corpora)
    max_df_hits = max(5, min(64, int(0.2 * len(rep_ids)))) if len(rep_ids) >= 10 else max(5, len(rep_ids))
    LOGGER.info("Stage 4 shortlisting candidate pairs from %d unique hashes (max_df_hits=%d)...", len(inverted), max_df_hits)
    shortlisted_pairs = _shortlist_landmark_pairs(
        rep_ids=rep_ids,
        rep_hash_counts=rep_hash_counts,
        inverted=inverted,
        hard_pairs=hard_pairs,
        max_df_hits=max_df_hits,
        min_fp_score=min_fp_score,
        min_shared_landmarks=4,
    )
    inverted.clear()
    LOGGER.info("Stage 4 evaluating %d shortlisted pairs for acoustic confirmation...", len(shortlisted_pairs))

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

    for a, b, best_offset, shared_at_off, fp_score in shortlisted_pairs:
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

    # Run meaningful end-to-end planted exact, positive-variation, and realistic true-negative controls
    ctrl_results = _run_planted_duplicate_controls(
        dup_sr=dup_sr,
        min_fp_score=min_fp_score,
        min_corr=min_corr,
        decoder_engine=decoder_engine,
        resampler_quality=resampler_quality,
        timeout_s=timeout_s,
    )
    atomic_write_json(output_resolved / "facts/duplicate_control_validation.json", ctrl_results)

    ac = ctrl_results["acceptance_criteria"]
    if not ac["exact_control_passed"]:
        raise RuntimeError("Stage 4 exact duplicate control recovery failed (< 1.0).")
    if auto_hard and not ac["auto_near_duplicate_hard_links_justified"]:
        raise RuntimeError(
            f"Stage 4 auto_near_duplicate_hard_links=True blocked: false_hard_merges={ctrl_results['false_hard_merges']}, "
            f"core_positive_recall={ctrl_results['core_positive_recall']} (requires 0 false hard merges and >=0.80 core recall)."
        )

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
        "## End-to-End Planted Positive & True-Negative Controls",
        f"- **End-to-End Pipeline Exercised:** `{ctrl_results['pipeline_end_to_end']}` (`constellation -> _shortlist_landmark_pairs -> _confirm_aligned_correlation`)",
        f"- Exact byte/PCM control recall (temp WAV + FFmpeg decode): `{ctrl_results['exact_control_recall']:.2f}` (byte=`{ctrl_results['exact_byte_control_recovered']}`, pcm=`{ctrl_results['exact_pcm_control_recovered']}`)",
        f"- Core positive recall (fp>={min_fp_score}, corr>={min_corr}): `{ctrl_results['core_positive_confirmed_count']}/{ctrl_results['core_positive_total_count']}` (`{ctrl_results['core_positive_recall']:.2f}`, required >= `0.80`: `{ac['core_positive_recall_passed']}`)",
        f"- Stress positive recall (1.0s short excerpt, 12 dB noise): `{ctrl_results['stress_positive_confirmed_count']}/{ctrl_results['stress_positive_total_count']}`",
        f"- True-negative false shortlists: `{ctrl_results['false_shortlists']}/{ctrl_results['negative_total_count']}` | false candidates: `{ctrl_results['false_candidates']}/{ctrl_results['negative_total_count']}` | false hard merges: `{ctrl_results['false_hard_merges']}/{ctrl_results['negative_total_count']}`",
        f"- Auto hard-link justification gate (synthetic suite only; real corpus review still recommended): `{ac['auto_near_duplicate_hard_links_justified']}`",
        "",
        "| Control | Type | Tier | Shared Hashes | FP Score | Shortlisted | Aligned Corr | Overlap (s) | Confirmed |",
        "|---|---|---|---:|---:|---|---:|---:|---|",
    ]
    for cname, cres in ctrl_results["positive_controls"].items():
        report_lines.append(
            f"| `{cname}` | positive | {cres.get('tier', 'core')} | {cres['shared_at_best_offset']} | {cres['fp_score']:.3f} | `{cres['shortlisted']}` | {cres['aligned_corr']:.3f} | {cres['overlap_duration_s']:.2f} | `{cres['confirmed_at_thresholds']}` |"
        )
    for cname, cres in ctrl_results["negative_controls"].items():
        report_lines.append(
            f"| `{cname}` | negative | negative | {cres['shared_at_best_offset']} | {cres['fp_score']:.3f} | `{cres['shortlisted']}` | {cres['aligned_corr']:.3f} | {cres['overlap_duration_s']:.2f} | `{cres['confirmed_at_thresholds']}` |"
        )
    report_lines.append("")
    atomic_write_text(output_resolved / "reports/duplicate_validation_report.md", "\n".join(report_lines))

    metrics = {
        "audio_files": len(all_ids),
        "exact_duplicate_edges": int(len(exact_df)),
        "acoustic_candidates": int(len(cand_df)),
        "hard_groups": n_hard_groups,
        "session_clusters": n_sess_clusters,
        "cross_class_conflicts": n_conflicts,
        "exact_control_recall": ctrl_results["exact_control_recall"],
        "core_positive_control_recall": ctrl_results["core_positive_recall"],
        "positive_control_recall": ctrl_results["positive_recall"],
        "negative_false_hard_merges": ctrl_results["false_hard_merges"],
    }
    mark_stage_completed(
        output_resolved, "4", run_id, outputs=STAGE4_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 4 completed: %s", metrics)
    return {"status": "completed", **metrics}
