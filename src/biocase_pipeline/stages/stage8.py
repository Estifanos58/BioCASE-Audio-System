"""Stage 8: Non-learned acoustic activity detection and recording coverage estimation."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import soundfile as sf
from scipy.signal import butter, sosfilt

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_activity_id
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage8")

ACTIVITY_DETECTOR_VERSION = "nonlearned_bandpass_energy_v1"

STAGE8_OUTPUTS = [
    "facts/activity_intervals.parquet",
    "facts/activity_summary.parquet",
    "reports/coverage_report.md",
]

ACTIVITY_INTERVALS_SCHEMA = pa.schema(
    [
        ("activity_id", pa.string()),
        ("instance_id", pa.string()),
        ("start_s", pa.float64()),
        ("end_s", pa.float64()),
        ("duration_s", pa.float64()),
        ("activity_tier", pa.string()),
        ("peak_db_above_noise", pa.float64()),
        ("mean_db_above_noise", pa.float64()),
        ("detector_version", pa.string()),
    ]
)

ACTIVITY_SUMMARY_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("status", pa.string()),
        ("analysis_sample_rate_hz", pa.int64()),
        ("duration_s", pa.float64()),
        ("frame_count", pa.int64()),
        ("valid_frame_count", pa.int64()),
        ("noise_floor_db", pa.float64()),
        ("active_fraction", pa.float64()),
        ("low_fraction", pa.float64()),
        ("medium_fraction", pa.float64()),
        ("high_fraction", pa.float64()),
        ("inactive_or_uncertain_fraction", pa.float64()),
        ("peak_tier", pa.string()),
        ("max_db_above_noise", pa.float64()),
        ("tier_use", pa.string()),
        ("detector_version", pa.string()),
    ]
)


def _classify_frame_tier(delta_db: float, thresholds: dict[str, float], below_low: str) -> str:
    if delta_db >= float(thresholds.get("high_min", 12.0)):
        return "high"
    if delta_db >= float(thresholds.get("medium_min", 6.0)):
        return "medium"
    if delta_db >= float(thresholds.get("low_min", 3.0)):
        return "low"
    return below_low


def _analyze_recording_activity(
    wav_path: str,
    iid: str,
    config: DatasetConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    act_cfg = config.processing.activity
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)

    dur_s = float(len(audio) / sr) if sr > 0 else 0.0
    frame_len = max(8, int(round(sr * (act_cfg.frame_length_ms / 1000.0))))
    hop_len = max(4, int(round(sr * (act_cfg.hop_length_ms / 1000.0))))

    if len(audio) < frame_len or sr <= 0:
        return [], {
            "instance_id": iid,
            "status": "too_short_unknown",
            "analysis_sample_rate_hz": int(sr),
            "duration_s": dur_s,
            "frame_count": 0,
            "valid_frame_count": 0,
            "noise_floor_db": float("nan"),
            "active_fraction": 0.0,
            "low_fraction": 0.0,
            "medium_fraction": 0.0,
            "high_fraction": 0.0,
            "inactive_or_uncertain_fraction": 1.0,
            "peak_tier": "unknown",
            "max_db_above_noise": float("nan"),
            "tier_use": act_cfg.tier_use,
            "detector_version": ACTIVITY_DETECTOR_VERSION,
        }

    low_hz, high_hz = float(act_cfg.analysis_band_hz[0]), float(act_cfg.analysis_band_hz[1])
    nyq = sr / 2.0
    low_hz = max(20.0, min(low_hz, nyq * 0.85))
    high_hz = min(high_hz, nyq * 0.90)
    if high_hz > low_hz + 50.0:
        sos = butter(4, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
        filtered = sosfilt(sos, audio.astype(np.float64))
    else:
        filtered = audio.astype(np.float64)

    n_frames = 1 + (len(filtered) - frame_len) // hop_len
    if n_frames < 5:
        return [], {
            "instance_id": iid,
            "status": "too_few_frames_unknown",
            "analysis_sample_rate_hz": int(sr),
            "duration_s": dur_s,
            "frame_count": int(n_frames),
            "valid_frame_count": 0,
            "noise_floor_db": float("nan"),
            "active_fraction": 0.0,
            "low_fraction": 0.0,
            "medium_fraction": 0.0,
            "high_fraction": 0.0,
            "inactive_or_uncertain_fraction": 1.0,
            "peak_tier": "unknown",
            "max_db_above_noise": float("nan"),
            "tier_use": act_cfg.tier_use,
            "detector_version": ACTIVITY_DETECTOR_VERSION,
        }

    # Strided frame energy computation in bounded memory
    energies = np.empty(n_frames, dtype=np.float64)
    for idx in range(n_frames):
        s0 = idx * hop_len
        seg = filtered[s0 : s0 + frame_len]
        energies[idx] = float(np.mean(seg * seg))

    valid_mask = np.isfinite(energies) & (energies > 1e-15)
    valid_count = int(np.sum(valid_mask))
    if valid_count < 5:
        return [], {
            "instance_id": iid,
            "status": "insufficient_valid_frames",
            "analysis_sample_rate_hz": int(sr),
            "duration_s": dur_s,
            "frame_count": int(n_frames),
            "valid_frame_count": valid_count,
            "noise_floor_db": float("nan"),
            "active_fraction": 0.0,
            "low_fraction": 0.0,
            "medium_fraction": 0.0,
            "high_fraction": 0.0,
            "inactive_or_uncertain_fraction": 1.0,
            "peak_tier": act_cfg.below_low_tier,
            "max_db_above_noise": 0.0,
            "tier_use": act_cfg.tier_use,
            "detector_version": ACTIVITY_DETECTOR_VERSION,
        }

    valid_db = 10.0 * np.log10(energies[valid_mask])
    noise_floor_db = float(np.percentile(valid_db, 20))
    frame_db = 10.0 * np.log10(np.maximum(energies, 1e-18))
    delta_db = frame_db - noise_floor_db

    thresholds = act_cfg.tier_thresholds_db_above_noise_floor
    below_low = act_cfg.below_low_tier
    tiers = [_classify_frame_tier(float(d), thresholds, below_low) for d in delta_db]

    # Coalesce contiguous intervals for active tiers (low / medium / high)
    intervals: list[dict[str, Any]] = []
    cur_tier: str | None = None
    cur_start_idx = 0

    def _flush_interval(end_frame_idx: int) -> None:
        if cur_tier is None or cur_tier == below_low:
            return
        start_s = float((cur_start_idx * hop_len) / sr)
        end_s = float(min(dur_s, ((end_frame_idx * hop_len) + frame_len) / sr))
        vals = delta_db[cur_start_idx : end_frame_idx + 1]
        intervals.append(
            {
                "activity_id": make_activity_id(iid, cur_start_idx * hop_len, min(len(audio), (end_frame_idx * hop_len) + frame_len)),
                "instance_id": iid,
                "start_s": round(start_s, 4),
                "end_s": round(end_s, 4),
                "duration_s": round(max(0.0, end_s - start_s), 4),
                "activity_tier": cur_tier,
                "peak_db_above_noise": float(np.max(vals)),
                "mean_db_above_noise": float(np.mean(vals)),
                "detector_version": ACTIVITY_DETECTOR_VERSION,
            }
        )

    for i, tier in enumerate(tiers):
        if tier != cur_tier:
            if cur_tier is not None and i > 0:
                _flush_interval(i - 1)
            cur_tier = tier
            cur_start_idx = i
    if cur_tier is not None:
        _flush_interval(len(tiers) - 1)

    low_f = sum(1 for t in tiers if t == "low") / n_frames
    med_f = sum(1 for t in tiers if t == "medium") / n_frames
    high_f = sum(1 for t in tiers if t == "high") / n_frames
    inact_f = sum(1 for t in tiers if t == below_low) / n_frames
    active_f = low_f + med_f + high_f
    if high_f > 0:
        peak_tier = "high"
    elif med_f > 0:
        peak_tier = "medium"
    elif low_f > 0:
        peak_tier = "low"
    else:
        peak_tier = below_low

    return intervals, {
        "instance_id": iid,
        "status": "ok",
        "analysis_sample_rate_hz": int(sr),
        "duration_s": dur_s,
        "frame_count": int(n_frames),
        "valid_frame_count": valid_count,
        "noise_floor_db": noise_floor_db,
        "active_fraction": float(active_f),
        "low_fraction": float(low_f),
        "medium_fraction": float(med_f),
        "high_fraction": float(high_f),
        "inactive_or_uncertain_fraction": float(inact_f),
        "peak_tier": peak_tier,
        "max_db_above_noise": float(np.max(delta_db)),
        "tier_use": act_cfg.tier_use,
        "detector_version": ACTIVITY_DETECTOR_VERSION,
    }


def run_stage8(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 8: non-learned activity tiers and recording coverage statistics."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 8 verify-only.")
        verify_stage_checksums(output_resolved, "7", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "8", expected_fingerprints=expected_fp)
        int_df = verify_parquet_schema(output_resolved / "facts/activity_intervals.parquet", ACTIVITY_INTERVALS_SCHEMA)
        sum_df = verify_parquet_schema(output_resolved / "facts/activity_summary.parquet", ACTIVITY_SUMMARY_SCHEMA)
        return {"status": "verified", "intervals": len(int_df), "summaries": len(sum_df)}

    if not is_stage_completed(output_resolved, "7"):
        raise RuntimeError("Stage 8 requires Stage 7 canonical audio manifest to be completed first.")
    verify_stage_checksums(output_resolved, "7", expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
        "detector_version": ACTIVITY_DETECTOR_VERSION,
    }

    if resume and is_stage_completed(output_resolved, "8", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "8", expected_fingerprints=expected_fp)
        sum_df = pd.read_parquet(output_resolved / "facts/activity_summary.parquet")
        LOGGER.info("Stage 8 already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "summaries": len(sum_df)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    can_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
    if dry_run:
        return {"status": "dry_run", "instances": len(audio_df)}

    mark_stage_started(output_resolved, "8", run_id)

    # Prefer 32k canonical WAV per instance; fallback to highest available ok rate
    ok_can = can_df[can_df["status"] == "ok"].sort_values("target_sample_rate_hz", ascending=False)
    best_can_by_iid: dict[str, dict[str, Any]] = {}
    for row in ok_can.to_dict(orient="records"):
        iid = str(row["instance_id"])
        if iid not in best_can_by_iid or int(row["target_sample_rate_hz"]) == 32000:
            best_can_by_iid[iid] = row

    interval_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    audio_iids = sorted(audio_df["instance_id"].astype(str).tolist())
    progress = ProgressReporter(LOGGER, "8", "activity", len(audio_iids), every=500, min_interval_s=15.0, unit="files")
    for iid in audio_iids:
        progress.update(1)
        can_rec = best_can_by_iid.get(iid)
        if can_rec is None:
            summary_rows.append(
                {
                    "instance_id": iid,
                    "status": "skipped_no_canonical_audio",
                    "analysis_sample_rate_hz": 0,
                    "duration_s": 0.0,
                    "frame_count": 0,
                    "valid_frame_count": 0,
                    "noise_floor_db": float("nan"),
                    "active_fraction": 0.0,
                    "low_fraction": 0.0,
                    "medium_fraction": 0.0,
                    "high_fraction": 0.0,
                    "inactive_or_uncertain_fraction": 1.0,
                    "peak_tier": "unknown",
                    "max_db_above_noise": float("nan"),
                    "tier_use": config.processing.activity.tier_use,
                    "detector_version": ACTIVITY_DETECTOR_VERSION,
                }
            )
            continue

        wav_abs = output_resolved / Path(str(can_rec["relative_path"]))
        ints, summ = _analyze_recording_activity(str(wav_abs), iid, config)
        interval_rows.extend(ints)
        summary_rows.append(summ)

    int_df = pd.DataFrame(interval_rows, columns=[f.name for f in ACTIVITY_INTERVALS_SCHEMA])
    if len(int_df) > 0:
        int_df = int_df.sort_values(["instance_id", "start_s", "end_s"]).reset_index(drop=True)
    sum_df = (
        pd.DataFrame(summary_rows, columns=[f.name for f in ACTIVITY_SUMMARY_SCHEMA])
        .sort_values("instance_id")
        .reset_index(drop=True)
    )

    write_parquet(int_df, output_resolved / "facts/activity_intervals.parquet", schema=ACTIVITY_INTERVALS_SCHEMA)
    write_parquet(sum_df, output_resolved / "facts/activity_summary.parquet", schema=ACTIVITY_SUMMARY_SCHEMA)

    tier_counts = sum_df["peak_tier"].value_counts().to_dict()
    rep_lines = [
        "# BioCASE Stage 8 Acoustic Activity & Coverage Report",
        "",
        f"- **Detector:** `{ACTIVITY_DETECTOR_VERSION}` (`{config.processing.activity.analysis_band_hz[0]}-{config.processing.activity.analysis_band_hz[1]} Hz`, 25ms/10ms)",
        f"- **Tier Use Constraint:** `{config.processing.activity.tier_use}` (never used as primary truth or negative conversion)",
        f"- **Instances Analyzed:** {len(sum_df)}",
        f"- **Active Intervals Emitted:** {len(int_df)}",
        f"- **Mean Active Fraction (ok recordings):** {sum_df.loc[sum_df['status'] == 'ok', 'active_fraction'].mean():.4f}"
        if (sum_df["status"] == "ok").any()
        else "- **Mean Active Fraction:** 0.0000",
        "",
        "| Peak Activity Tier | Instance Count |",
        "|---|---:|",
    ]
    for tier, cnt in sorted(tier_counts.items()):
        rep_lines.append(f"| `{tier}` | {int(cnt)} |")
    atomic_write_text(output_resolved / "reports/coverage_report.md", "\n".join(rep_lines) + "\n")

    metrics = {
        "summaries": len(sum_df),
        "intervals": len(int_df),
        "ok_recordings": int((sum_df["status"] == "ok").sum()),
    }
    mark_stage_completed(
        output_resolved, "8", run_id, outputs=STAGE8_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 8 completed: %s", metrics)
    return {"status": "completed", **metrics}
