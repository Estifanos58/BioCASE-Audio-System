"""Stage 2: Full audio decoding, signal-health audit, and 16 kHz duplicate-analysis hash."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import soxr

from biocase_pipeline.checkpoint import (
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.io_utils import atomic_write_text, write_parquet
from biocase_pipeline.stages.stage0 import _get_tool_version, validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage2")

CHUNK_FRAMES = 32768
FFT_SIZE = 2048
DUP_TARGET_RATE = 16000

STAGE2_OUTPUTS = [
    "facts/decode_results.parquet",
    "facts/audio_measurements.parquet",
    "facts/signal_health.parquet",
    "facts/stereo_diagnostics.parquet",
    "facts/duplicate_analysis_manifest.parquet",
    "reports/decode_report.md",
]


def _probe_audio(path: Path) -> dict[str, Any]:
    """Run ffprobe on a single audio file and return format/stream metadata."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed (rc={proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    fmt = payload.get("format", {})
    streams = [s for s in payload.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        raise RuntimeError("No audio stream found by ffprobe.")
    st = streams[0]

    bit_depth = st.get("bits_per_raw_sample") or st.get("bits_per_sample")
    try:
        bit_depth_int = int(bit_depth) if bit_depth not in (None, "", "0", 0) else None
    except (TypeError, ValueError):
        bit_depth_int = None

    try:
        sr = int(st.get("sample_rate") or 0)
    except (TypeError, ValueError):
        sr = 0

    try:
        ch = int(st.get("channels") or 0)
    except (TypeError, ValueError):
        ch = 0

    try:
        br = int(st.get("bit_rate") or fmt.get("bit_rate") or 0) or None
    except (TypeError, ValueError):
        br = None

    try:
        dur = float(st.get("duration") or fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0

    return {
        "container_format": str(fmt.get("format_name") or "unknown"),
        "codec_name": str(st.get("codec_name") or "unknown"),
        "codec_long_name": str(st.get("codec_long_name") or "unknown"),
        "native_sample_rate_hz": sr,
        "channels": ch,
        "channel_layout": str(st.get("channel_layout") or "unknown"),
        "bit_depth": bit_depth_int,
        "sample_fmt": str(st.get("sample_fmt") or "unknown"),
        "bit_rate_bps": br,
        "header_duration_s": dur,
    }


def _decode_and_measure_one(
    instance_id: str,
    file_path: Path,
    ffmpeg_version: str,
) -> dict[str, Any]:
    """Stream-decode one audio file with FFmpeg and compute all Stage 2 metrics."""
    try:
        probe = _probe_audio(file_path)
    except Exception as exc:
        return _failure_record(instance_id, ffmpeg_version, f"ffprobe_error: {exc}")

    sr = probe["native_sample_rate_hz"]
    ch = probe["channels"]
    if sr <= 0 or ch <= 0:
        return _failure_record(
            instance_id,
            ffmpeg_version,
            f"invalid_stream_params: sr={sr}, ch={ch}",
            probe=probe,
        )

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(file_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    audio_hasher = hashlib.sha256()
    dup_hasher = hashlib.sha256()
    resampler = soxr.ResampleStream(sr, DUP_TARGET_RATE, 1, dtype="float32", quality="VHQ")

    frame_bytes = ch * 4
    read_bytes = CHUNK_FRAMES * frame_bytes
    leftover = b""

    total_frames = 0
    non_finite_samples = 0
    peak_abs = 0.0
    sum_sq_mono = 0.0
    sum_mono = 0.0
    clipping_samples = 0
    near_silence_samples = 0
    zero_run_cur = 0
    zero_run_max = 0

    # 25 ms frame RMS reservoir for noise floor and dynamic range
    frame_len_25ms = max(1, int(round(0.025 * sr)))
    frame_buf = np.empty(0, dtype=np.float32)
    frame_rms_dbfs: list[float] = []

    # Spectral accumulator for effective bandwidth
    hann = np.hanning(FFT_SIZE).astype(np.float32)
    spec_accum = np.zeros(FFT_SIZE // 2 + 1, dtype=np.float64)
    spec_count = 0
    spec_buf = np.empty(0, dtype=np.float32)

    # Repeated block detector (1024-sample blocks)
    prev_block_hash: bytes | None = None
    suspicious_repeated_blocks = 0
    rep_buf = np.empty(0, dtype=np.float32)

    # Stereo accumulators
    sum_l2 = 0.0
    sum_r2 = 0.0
    sum_l = 0.0
    sum_r = 0.0
    sum_lr = 0.0

    dup_samples_total = 0

    while True:
        raw = proc.stdout.read(read_bytes)
        if not raw:
            break
        data = leftover + raw
        usable = (len(data) // frame_bytes) * frame_bytes
        leftover = data[usable:]
        if usable == 0:
            continue

        chunk_bytes = data[:usable]
        audio_hasher.update(chunk_bytes)

        arr = np.frombuffer(chunk_bytes, dtype="<f4").reshape(-1, ch)
        finite_mask = np.isfinite(arr)
        if not finite_mask.all():
            non_finite_samples += int((~finite_mask).sum())
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        n_frames = arr.shape[0]
        total_frames += n_frames

        if ch >= 2:
            left = arr[:, 0].astype(np.float64)
            right = arr[:, 1].astype(np.float64)
            sum_l += float(left.sum())
            sum_r += float(right.sum())
            sum_l2 += float(np.dot(left, left))
            sum_r2 += float(np.dot(right, right))
            sum_lr += float(np.dot(left, right))
            mono = arr.mean(axis=1, dtype=np.float32)
        else:
            mono = arr[:, 0].astype(np.float32, copy=False)

        # Duplicate-analysis 16kHz mono float32 stream
        dup_chunk = resampler.resample_chunk(mono, last=False)
        if dup_chunk.size > 0:
            dup_f32 = np.asarray(dup_chunk, dtype="<f4")
            dup_hasher.update(dup_f32.tobytes())
            dup_samples_total += int(dup_f32.size)

        abs_mono = np.abs(mono)
        c_peak = float(abs_mono.max())
        if c_peak > peak_abs:
            peak_abs = c_peak

        mono64 = mono.astype(np.float64)
        sum_mono += float(mono64.sum())
        sum_sq_mono += float(np.dot(mono64, mono64))
        clipping_samples += int((abs_mono >= 0.999).sum())
        near_silence_samples += int((abs_mono < 1e-4).sum())

        # Zero-run tracking
        is_zero = mono == 0.0
        if is_zero.all():
            zero_run_cur += n_frames
            if zero_run_cur > zero_run_max:
                zero_run_max = zero_run_cur
        elif is_zero.any():
            for val in is_zero:
                if val:
                    zero_run_cur += 1
                    if zero_run_cur > zero_run_max:
                        zero_run_max = zero_run_cur
                else:
                    zero_run_cur = 0
        else:
            zero_run_cur = 0

        # 25ms frame RMS
        frame_buf = np.concatenate((frame_buf, mono))
        n_25 = frame_buf.size // frame_len_25ms
        if n_25 > 0:
            usable_25 = frame_buf[: n_25 * frame_len_25ms].reshape(n_25, frame_len_25ms)
            rms_vals = np.sqrt(np.mean(usable_25.astype(np.float64) ** 2, axis=1) + 1e-24)
            frame_rms_dbfs.extend((20.0 * np.log10(rms_vals)).tolist())
            frame_buf = frame_buf[n_25 * frame_len_25ms :]

        # Spectral accumulator
        spec_buf = np.concatenate((spec_buf, mono))
        n_fft = spec_buf.size // FFT_SIZE
        if n_fft > 0:
            blocks = spec_buf[: n_fft * FFT_SIZE].reshape(n_fft, FFT_SIZE) * hann
            mag2 = np.abs(np.fft.rfft(blocks, axis=1)) ** 2
            spec_accum += mag2.sum(axis=0)
            spec_count += n_fft
            spec_buf = spec_buf[n_fft * FFT_SIZE :]

        # Repeated 1024-sample non-silent blocks
        rep_buf = np.concatenate((rep_buf, mono))
        n_rep = rep_buf.size // 1024
        if n_rep > 0:
            rblocks = rep_buf[: n_rep * 1024].reshape(n_rep, 1024)
            for rb in rblocks:
                if float(np.max(np.abs(rb))) > 1e-4:
                    bh = hashlib.blake2b(rb.tobytes(), digest_size=16).digest()
                    if prev_block_hash == bh:
                        suspicious_repeated_blocks += 1
                    prev_block_hash = bh
                else:
                    prev_block_hash = None
            rep_buf = rep_buf[n_rep * 1024 :]

    # Flush final resampler tail
    tail_dup = resampler.resample_chunk(np.empty(0, dtype=np.float32), last=True)
    if tail_dup.size > 0:
        dup_f32 = np.asarray(tail_dup, dtype="<f4")
        dup_hasher.update(dup_f32.tobytes())
        dup_samples_total += int(dup_f32.size)

    stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
    rc = proc.wait(timeout=30)

    decoded_duration_s = total_frames / float(sr) if sr > 0 else 0.0
    duration_diff_s = decoded_duration_s - probe["header_duration_s"]
    truncation_suspected = bool(
        rc != 0
        or stderr_text
        or (probe["header_duration_s"] > 0 and abs(duration_diff_s) > 0.5)
    )

    if rc != 0:
        decode_status = "decode_error"
    elif total_frames == 0:
        decode_status = "zero_samples"
    elif non_finite_samples > 0:
        decode_status = "non_finite_error"
    else:
        decode_status = "ok"

    model_eligible = decode_status == "ok" and not truncation_suspected
    ineligibility_reason = (
        ""
        if model_eligible
        else f"status={decode_status};truncation={truncation_suspected};stderr={stderr_text[:120]}"
    )

    rms = math.sqrt(sum_sq_mono / total_frames) if total_frames > 0 else 0.0
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    peak_dbfs = 20.0 * math.log10(max(peak_abs, 1e-12))
    crest_factor_db = peak_dbfs - rms_dbfs
    dc_offset = sum_mono / total_frames if total_frames > 0 else 0.0
    clipping_fraction = clipping_samples / total_frames if total_frames > 0 else 0.0
    near_silence_fraction = near_silence_samples / total_frames if total_frames > 0 else 1.0

    if frame_rms_dbfs:
        arr_dbfs = np.asarray(frame_rms_dbfs, dtype=np.float64)
        noise_floor_dbfs = float(np.percentile(arr_dbfs, 20))
        p95_dbfs = float(np.percentile(arr_dbfs, 95))
        dynamic_range_db = max(0.0, p95_dbfs - noise_floor_dbfs)
    else:
        noise_floor_dbfs = rms_dbfs
        dynamic_range_db = 0.0

    if spec_count > 0 and spec_accum.sum() > 0:
        cum = np.cumsum(spec_accum) / spec_accum.sum()
        idx_95 = int(np.searchsorted(cum, 0.95))
        freqs = np.fft.rfftfreq(FFT_SIZE, d=1.0 / sr)
        effective_bandwidth_hz = float(freqs[min(idx_95, len(freqs) - 1)])
    else:
        effective_bandwidth_hz = 0.0

    # Stereo diagnostics
    if ch >= 2 and total_frames > 0:
        rms_l = math.sqrt(sum_l2 / total_frames)
        rms_r = math.sqrt(sum_r2 / total_frames)
        rms_l_db = 20.0 * math.log10(max(rms_l, 1e-12))
        rms_r_db = 20.0 * math.log10(max(rms_r, 1e-12))
        imbalance_db = abs(rms_l_db - rms_r_db)
        dead_channel_flag = (rms_l_db < -80.0 and rms_r_db > -50.0) or (
            rms_r_db < -80.0 and rms_l_db > -50.0
        )
        mean_l = sum_l / total_frames
        mean_r = sum_r / total_frames
        var_l = max(0.0, sum_l2 / total_frames - mean_l * mean_l)
        var_r = max(0.0, sum_r2 / total_frames - mean_r * mean_r)
        denom = math.sqrt(var_l * var_r)
        if denom > 1e-18:
            cov = (sum_lr / total_frames) - (mean_l * mean_r)
            channel_corr = max(-1.0, min(1.0, cov / denom))
        else:
            channel_corr = 0.0
        antiphase_risk = channel_corr < -0.5
    else:
        rms_l = rms
        rms_r = 0.0
        imbalance_db = 0.0
        dead_channel_flag = False
        channel_corr = 1.0 if ch == 1 else 0.0
        antiphase_risk = False

    return {
        "instance_id": instance_id,
        # decode_results
        "decode_status": decode_status,
        "ffmpeg_exit_code": int(rc),
        "ffmpeg_stderr": stderr_text[:500],
        "truncation_suspected": truncation_suspected,
        "recovery_attempted": False,
        "recovery_status": "not_needed",
        "model_eligible": model_eligible,
        "ineligibility_reason": ineligibility_reason,
        "decoder_version": ffmpeg_version,
        # audio_measurements
        "container_format": probe["container_format"],
        "codec_name": probe["codec_name"],
        "codec_long_name": probe["codec_long_name"],
        "native_sample_rate_hz": sr,
        "channels": ch,
        "channel_layout": probe["channel_layout"],
        "bit_depth": probe["bit_depth"],
        "sample_fmt": probe["sample_fmt"],
        "bit_rate_bps": probe["bit_rate_bps"],
        "header_duration_s": probe["header_duration_s"],
        "decoded_samples": int(total_frames),
        "decoded_duration_s": decoded_duration_s,
        "duration_diff_s": duration_diff_s,
        "non_finite_samples": int(non_finite_samples),
        "audio_content_id": f"pcm_{audio_hasher.hexdigest()[:24]}",
        # signal_health
        "peak_abs": peak_abs,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "dc_offset": dc_offset,
        "crest_factor_db": crest_factor_db,
        "clipping_samples": int(clipping_samples),
        "clipping_fraction": clipping_fraction,
        "zero_run_max_samples": int(zero_run_max),
        "near_silence_fraction": near_silence_fraction,
        "noise_floor_dbfs": noise_floor_dbfs,
        "dynamic_range_db": dynamic_range_db,
        "effective_bandwidth_hz": effective_bandwidth_hz,
        "suspicious_repeated_blocks": int(suspicious_repeated_blocks),
        # stereo_diagnostics
        "is_stereo": ch >= 2,
        "channel_rms_left": rms_l,
        "channel_rms_right": rms_r,
        "channel_imbalance_db": imbalance_db,
        "dead_channel_flag": dead_channel_flag,
        "channel_correlation": channel_corr,
        "antiphase_risk_flag": antiphase_risk,
        # duplicate_analysis_manifest
        "dup_sample_rate_hz": DUP_TARGET_RATE,
        "dup_channels": 1,
        "dup_resampler": f"soxr_{soxr.__version__}_VHQ",
        "dup_pcm_format": "f32le",
        "dup_samples": int(dup_samples_total),
        "dup_pcm_sha256": dup_hasher.hexdigest(),
        "dup_status": "ok" if decode_status == "ok" else "failed",
    }


def _failure_record(
    instance_id: str,
    ffmpeg_version: str,
    reason: str,
    probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    p = probe or {}
    return {
        "instance_id": instance_id,
        "decode_status": "decode_error",
        "ffmpeg_exit_code": -1,
        "ffmpeg_stderr": reason[:500],
        "truncation_suspected": True,
        "recovery_attempted": False,
        "recovery_status": "not_attempted",
        "model_eligible": False,
        "ineligibility_reason": reason[:200],
        "decoder_version": ffmpeg_version,
        "container_format": p.get("container_format", "unknown"),
        "codec_name": p.get("codec_name", "unknown"),
        "codec_long_name": p.get("codec_long_name", "unknown"),
        "native_sample_rate_hz": int(p.get("native_sample_rate_hz", 0)),
        "channels": int(p.get("channels", 0)),
        "channel_layout": p.get("channel_layout", "unknown"),
        "bit_depth": p.get("bit_depth"),
        "sample_fmt": p.get("sample_fmt", "unknown"),
        "bit_rate_bps": p.get("bit_rate_bps"),
        "header_duration_s": float(p.get("header_duration_s", 0.0)),
        "decoded_samples": 0,
        "decoded_duration_s": 0.0,
        "duration_diff_s": 0.0,
        "non_finite_samples": 0,
        "audio_content_id": "",
        "peak_abs": 0.0,
        "rms": 0.0,
        "rms_dbfs": -120.0,
        "dc_offset": 0.0,
        "crest_factor_db": 0.0,
        "clipping_samples": 0,
        "clipping_fraction": 0.0,
        "zero_run_max_samples": 0,
        "near_silence_fraction": 1.0,
        "noise_floor_dbfs": -120.0,
        "dynamic_range_db": 0.0,
        "effective_bandwidth_hz": 0.0,
        "suspicious_repeated_blocks": 0,
        "is_stereo": False,
        "channel_rms_left": 0.0,
        "channel_rms_right": 0.0,
        "channel_imbalance_db": 0.0,
        "dead_channel_flag": False,
        "channel_correlation": 0.0,
        "antiphase_risk_flag": False,
        "dup_sample_rate_hz": DUP_TARGET_RATE,
        "dup_channels": 1,
        "dup_resampler": f"soxr_{soxr.__version__}_VHQ",
        "dup_pcm_format": "f32le",
        "dup_samples": 0,
        "dup_pcm_sha256": "",
        "dup_status": "failed",
    }


def _build_decode_report(df: pd.DataFrame, ffmpeg_version: str) -> str:
    total = len(df)
    ok_cnt = int((df["decode_status"] == "ok").sum()) if total else 0
    elig_cnt = int(df["model_eligible"].sum()) if total else 0
    trunc_cnt = int(df["truncation_suspected"].sum()) if total else 0
    total_hours = float(df["decoded_duration_s"].sum() / 3600.0) if total else 0.0
    stereo_cnt = int(df["is_stereo"].sum()) if total else 0
    dead_ch_cnt = int(df["dead_channel_flag"].sum()) if total else 0
    antiphase_cnt = int(df["antiphase_risk_flag"].sum()) if total else 0
    clip_files = int((df["clipping_samples"] > 0).sum()) if total else 0

    lines = [
        "# BioCASE Stage 2 Full Decode & Signal-Health Report",
        "",
        f"- **Decoder:** `{ffmpeg_version}`",
        f"- **Duplicate-Analysis Resampler:** `soxr {soxr.__version__} VHQ -> {DUP_TARGET_RATE} Hz mono f32le`",
        f"- **Total Audio Files Audited:** {total}",
        f"- **Decode OK:** {ok_cnt}",
        f"- **Model Eligible:** {elig_cnt}",
        f"- **Truncation / Warning Suspected:** {trunc_cnt}",
        f"- **Total Decoded Duration:** {total_hours:.3f} hours",
        f"- **Files with Clipping Samples:** {clip_files}",
        f"- **Stereo Files:** {stereo_cnt} (dead channel: {dead_ch_cnt}, anti-phase risk: {antiphase_cnt})",
        "",
        "## Codec Distribution",
        "",
        "| Codec | Count |",
        "|---|---:|",
    ]
    for codec, cnt in sorted(df["codec_name"].value_counts().items()):
        lines.append(f"| `{codec}` | {cnt} |")

    lines.extend(["", "## Sample Rate Distribution", "", "| Sample Rate (Hz) | Count |", "|---|---:|"])
    for sr, cnt in sorted(df["native_sample_rate_hz"].value_counts().items()):
        lines.append(f"| {sr} | {cnt} |")

    lines.append("")
    return "\n".join(lines)


def run_stage2(
    config: DatasetConfig,
    run_id: str,
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    batch_size: int = 250,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Execute Stage 2: full FFmpeg decode, signal-health audit, and 16 kHz duplicate hash."""
    primary_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        missing = [rel for rel in STAGE2_OUTPUTS if not (output_resolved / rel).exists()]
        if missing:
            raise FileNotFoundError(f"Stage 2 verify-only failed; missing outputs: {missing}")
        if not is_stage_completed(output_resolved, "2"):
            raise RuntimeError("Stage 2 is not marked completed in stage_status.json.")
        dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
        if not dec_df["instance_id"].is_unique:
            raise AssertionError("decode_results.parquet instance_id PK is not unique!")
        LOGGER.info("Stage 2 verify-only passed (%d audio rows).", len(dec_df))
        return {"status": "verified", "audio_files": len(dec_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 2 dry-run: facts/files.parquet not yet generated (will read after Stage 1).")
            return {"status": "dry_run_ok", "queued_audio_files": None}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stage 1 first.")

    files_df = pd.read_parquet(files_path)
    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    audio_df = audio_df.sort_values("relative_path").reset_index(drop=True)

    if dry_run:
        LOGGER.info("Stage 2 dry-run: %d audio files queued for decode.", len(audio_df))
        return {"status": "dry_run_ok", "queued_audio_files": len(audio_df)}

    if resume and is_stage_completed(output_resolved, "2"):
        dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
        LOGGER.info("Stage 2 already completed (%d rows); skipping.", len(dec_df))
        return {"status": "skipped_completed", "audio_files": len(dec_df)}

    mark_stage_started(output_resolved, "2", run_id)
    ffmpeg_version = _get_tool_version(["ffmpeg", "-version"])

    ckpt_dir = output_resolved / "derived/_checkpoints/stage2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    total = len(audio_df)
    all_batches: list[pd.DataFrame] = []
    num_batches = (total + batch_size - 1) // batch_size

    for b_idx in range(num_batches):
        batch_file = ckpt_dir / f"batch_{b_idx:04d}.parquet"
        start = b_idx * batch_size
        end = min(total, start + batch_size)
        sub = audio_df.iloc[start:end]

        if resume and batch_file.exists():
            bdf = pd.read_parquet(batch_file)
            if len(bdf) == len(sub):
                all_batches.append(bdf)
                continue

        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    _decode_and_measure_one,
                    row["instance_id"],
                    primary_resolved / row["relative_path"],
                    ffmpeg_version,
                ): row["instance_id"]
                for _, row in sub.iterrows()
            }
            for fut in as_completed(futs):
                rows.append(fut.result())

        bdf = pd.DataFrame(rows)
        write_parquet(bdf, batch_file)
        all_batches.append(bdf)
        LOGGER.info("Stage 2 batch %d/%d completed (%d/%d files).", b_idx + 1, num_batches, end, total)

    full_df = pd.concat(all_batches, ignore_index=True) if all_batches else pd.DataFrame()
    order_map = {iid: i for i, iid in enumerate(audio_df["instance_id"])}
    full_df["_ord"] = full_df["instance_id"].map(order_map)
    full_df = full_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    decode_cols = [
        "instance_id",
        "decode_status",
        "ffmpeg_exit_code",
        "ffmpeg_stderr",
        "truncation_suspected",
        "recovery_attempted",
        "recovery_status",
        "model_eligible",
        "ineligibility_reason",
        "decoder_version",
    ]
    meas_cols = [
        "instance_id",
        "container_format",
        "codec_name",
        "codec_long_name",
        "native_sample_rate_hz",
        "channels",
        "channel_layout",
        "bit_depth",
        "sample_fmt",
        "bit_rate_bps",
        "header_duration_s",
        "decoded_samples",
        "decoded_duration_s",
        "duration_diff_s",
        "non_finite_samples",
        "audio_content_id",
    ]
    health_cols = [
        "instance_id",
        "peak_abs",
        "rms",
        "rms_dbfs",
        "dc_offset",
        "crest_factor_db",
        "clipping_samples",
        "clipping_fraction",
        "zero_run_max_samples",
        "near_silence_fraction",
        "noise_floor_dbfs",
        "dynamic_range_db",
        "effective_bandwidth_hz",
        "suspicious_repeated_blocks",
    ]
    stereo_cols = [
        "instance_id",
        "channels",
        "is_stereo",
        "channel_rms_left",
        "channel_rms_right",
        "channel_imbalance_db",
        "dead_channel_flag",
        "channel_correlation",
        "antiphase_risk_flag",
    ]
    dup_cols = [
        "instance_id",
        "dup_sample_rate_hz",
        "dup_channels",
        "dup_resampler",
        "dup_pcm_format",
        "dup_samples",
        "dup_pcm_sha256",
        "dup_status",
    ]

    write_parquet(full_df[decode_cols], output_resolved / "facts/decode_results.parquet")
    write_parquet(full_df[meas_cols], output_resolved / "facts/audio_measurements.parquet")
    write_parquet(full_df[health_cols], output_resolved / "facts/signal_health.parquet")
    write_parquet(full_df[stereo_cols], output_resolved / "facts/stereo_diagnostics.parquet")
    write_parquet(full_df[dup_cols], output_resolved / "facts/duplicate_analysis_manifest.parquet")

    report_md = _build_decode_report(full_df, ffmpeg_version)
    atomic_write_text(output_resolved / "reports/decode_report.md", report_md)

    metrics = {
        "audio_files": int(len(full_df)),
        "decode_ok": int((full_df["decode_status"] == "ok").sum()),
        "model_eligible": int(full_df["model_eligible"].sum()),
        "truncation_suspected": int(full_df["truncation_suspected"].sum()),
        "total_decoded_hours": round(float(full_df["decoded_duration_s"].sum() / 3600.0), 4),
    }
    mark_stage_completed(output_resolved, "2", run_id, outputs=STAGE2_OUTPUTS, metrics=metrics)
    LOGGER.info("Stage 2 completed: %s", metrics)
    return {"status": "completed", **metrics}
