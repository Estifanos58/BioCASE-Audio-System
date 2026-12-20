"""Stage 2: Full audio decoding, signal-health audit, and duplicate-analysis hash."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import struct
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import soxr

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_inventoried_files_integrity,
    verify_stage_checksums,
)
from biocase_pipeline.config import ChannelsConfig, DatasetConfig, SignalHealthConfig
from biocase_pipeline.ids import sha256_file
from biocase_pipeline.io_utils import (
    ProgressReporter,
    atomic_write_json,
    atomic_write_text,
    verify_parquet_schema,
    write_parquet,
)
from biocase_pipeline.stages.stage0 import _get_tool_version, validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage2")

CHUNK_FRAMES = 32768
FFT_SIZE = 2048
MP3_SCAN_CHUNK_BYTES = 65536

FATAL_STDERR_RE = re.compile(
    r"(invalid data found|header missing|truncated|error reading|premature eof|"
    r"corrupt|overread|invalid frame|decode_slice_header error|could not find codec|"
    r"moov atom not found|end of file|bitstream|channel element .* is not allocated)",
    re.IGNORECASE,
)
HARMLESS_STDERR_RE = re.compile(
    r"(estimating duration from bitrate|deprecated pixel format|skipping .* bytes|"
    r"id3|ignoring|application provided invalid, non monotonically increasing dts)",
    re.IGNORECASE,
)
EXACT_DURATION_CONTAINERS = {"wav", "flac", "aiff", "rf64"}

_MP3_SR_TABLE = {
    3: (44100, 48000, 32000),  # MPEG-1
    2: (22050, 24000, 16000),  # MPEG-2
    0: (11025, 12000, 8000),   # MPEG-2.5
}
_MP3_BR_V1_L3 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MP3_BR_V2_L3 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)

STAGE2_OUTPUTS = [
    "facts/decode_results.parquet",
    "facts/audio_measurements.parquet",
    "facts/signal_health.parquet",
    "facts/stereo_diagnostics.parquet",
    "facts/duplicate_analysis_manifest.parquet",
    "reports/decode_report.md",
]

DECODE_RESULTS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("decode_status", pa.string()),
        ("ffmpeg_exit_code", pa.int64()),
        ("ffmpeg_stderr", pa.string()),
        ("decoder_warnings", pa.string()),
        ("container_integrity", pa.string()),
        ("truncation_status", pa.string()),
        ("truncation_suspected", pa.bool_()),
        ("integrity_disposition", pa.string()),
        ("recovery_attempted", pa.bool_()),
        ("recovery_status", pa.string()),
        ("model_eligible", pa.bool_()),
        ("ineligibility_reason", pa.string()),
        ("decoder_version", pa.string()),
    ]
)

AUDIO_MEASUREMENTS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("container_format", pa.string()),
        ("codec_name", pa.string()),
        ("codec_long_name", pa.string()),
        ("native_sample_rate_hz", pa.int64()),
        ("channels", pa.int64()),
        ("channel_layout", pa.string()),
        ("bit_depth", pa.int64()),
        ("sample_fmt", pa.string()),
        ("bit_rate_bps", pa.int64()),
        ("header_duration_s", pa.float64()),
        ("decoded_samples", pa.int64()),
        ("decoded_duration_s", pa.float64()),
        ("duration_diff_s", pa.float64()),
        ("non_finite_samples", pa.int64()),
        ("audio_content_id", pa.string()),
    ]
)

SIGNAL_HEALTH_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("peak_abs", pa.float64()),
        ("rms", pa.float64()),
        ("rms_dbfs", pa.float64()),
        ("dc_offset", pa.float64()),
        ("crest_factor_db", pa.float64()),
        ("clipping_samples", pa.int64()),
        ("clipping_fraction", pa.float64()),
        ("zero_run_max_samples", pa.int64()),
        ("near_silence_fraction", pa.float64()),
        ("noise_floor_dbfs", pa.float64()),
        ("dynamic_range_db", pa.float64()),
        ("effective_bandwidth_hz", pa.float64()),
        ("suspicious_repeated_blocks", pa.int64()),
    ]
)

STEREO_DIAGNOSTICS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("channels", pa.int64()),
        ("is_stereo", pa.bool_()),
        ("channel_rms_left", pa.float64()),
        ("channel_rms_right", pa.float64()),
        ("channel_peak_left", pa.float64()),
        ("channel_peak_right", pa.float64()),
        ("channel_clipping_left", pa.int64()),
        ("channel_clipping_right", pa.int64()),
        ("channel_imbalance_db", pa.float64()),
        ("dead_channel_flag", pa.bool_()),
        ("dead_channel_side", pa.string()),
        ("channel_correlation", pa.float64()),
        ("antiphase_risk_flag", pa.bool_()),
        ("stereo_diagnosis", pa.string()),
    ]
)

DUPLICATE_ANALYSIS_MANIFEST_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("dup_sample_rate_hz", pa.int64()),
        ("dup_channels", pa.int64()),
        ("dup_resampler", pa.string()),
        ("dup_pcm_format", pa.string()),
        ("dup_channel_policy", pa.string()),
        ("dup_samples", pa.int64()),
        ("dup_pcm_sha256", pa.string()),
        ("dup_status", pa.string()),
    ]
)


def _inspect_wav_integrity(path: Path) -> dict[str, Any]:
    """Inspect RIFF/WAVE header and data-chunk declared byte size."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as fh:
            hdr = fh.read(12)
            if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
                return {"status": "not_riff_wav"}
            riff_declared_end = 8 + struct.unpack("<I", hdr[4:8])[0]
            block_align = None
            data_declared_size = None
            data_end = None
            while fh.tell() + 8 <= file_size:
                ch_hdr = fh.read(8)
                if len(ch_hdr) < 8:
                    break
                cid = ch_hdr[:4]
                csz = struct.unpack("<I", ch_hdr[4:8])[0]
                if cid == b"fmt " and csz >= 14:
                    fmt_bytes = fh.read(min(csz, 64))
                    if len(fmt_bytes) >= 14:
                        block_align = struct.unpack("<H", fmt_bytes[12:14])[0]
                    if csz > len(fmt_bytes):
                        fh.seek(csz - len(fmt_bytes), 1)
                    if csz & 1:
                        fh.seek(1, 1)
                elif cid == b"data":
                    data_declared_size = csz
                    data_end = fh.tell() + csz
                    break
                else:
                    fh.seek(csz + (csz & 1), 1)

            if data_declared_size is None or data_end is None:
                return {"status": "wav_missing_data_chunk"}
            if file_size < data_end:
                return {
                    "status": "wav_chunk_truncated",
                    "data_declared_size": data_declared_size,
                    "actual_available_bytes": max(0, file_size - (data_end - data_declared_size)),
                    "block_align": block_align,
                }
            return {
                "status": "ok",
                "data_declared_size": data_declared_size,
                "block_align": block_align,
                "riff_truncated": file_size < riff_declared_end,
            }
    except OSError:
        return {"status": "unknown"}


def _inspect_mp3_integrity(path: Path, chunk_size: int = MP3_SCAN_CHUNK_BYTES) -> dict[str, Any]:
    """Stream-scan MPEG Layer III frames with bounded O(chunk_size) RAM."""
    try:
        file_size = path.stat().st_size
        if file_size < 16:
            return {"status": "mp3_too_small"}

        with path.open("rb") as fh:
            head = fh.read(10)
            start_pos = 0
            if len(head) >= 10 and head[:3] == b"ID3":
                sz = (
                    ((head[6] & 0x7F) << 21)
                    | ((head[7] & 0x7F) << 14)
                    | ((head[8] & 0x7F) << 7)
                    | (head[9] & 0x7F)
                )
                start_pos = min(file_size, 10 + sz)

            end_limit = file_size
            if file_size >= 128 + start_pos:
                fh.seek(file_size - 128)
                if fh.read(3) == b"TAG":
                    end_limit = file_size - 128

            fh.seek(start_pos)
            abs_pos = start_pos
            buf = b""
            eof = False
            valid_frames = 0
            last_frame_truncated = False
            trailing_junk = 0

            while True:
                if not eof and len(buf) < 4096:
                    remaining = end_limit - (abs_pos + len(buf))
                    if remaining > 0:
                        read_n = min(chunk_size, remaining)
                        chunk = fh.read(read_n)
                        if chunk:
                            buf += chunk
                        else:
                            eof = True
                    else:
                        eof = True

                if len(buf) < 4:
                    if valid_frames > 0 and len(buf) > 0:
                        trailing_junk = end_limit - abs_pos
                    break

                b0 = buf[0]
                b1 = buf[1]
                if b0 == 0xFF and (b1 & 0xE0) == 0xE0:
                    b2 = buf[2]
                    ver = (b1 >> 3) & 0x03
                    layer = (b1 >> 1) & 0x03
                    br_idx = (b2 >> 4) & 0x0F
                    sr_idx = (b2 >> 2) & 0x03
                    pad = (b2 >> 1) & 0x01
                    if ver in _MP3_SR_TABLE and layer == 1 and 0 < br_idx < 15 and sr_idx < 3:
                        sr = _MP3_SR_TABLE[ver][sr_idx]
                        br = (_MP3_BR_V1_L3[br_idx] if ver == 3 else _MP3_BR_V2_L3[br_idx]) * 1000
                        coef = 144 if ver == 3 else 72
                        frame_len = (coef * br) // sr + pad
                        if frame_len >= 21:
                            if abs_pos + frame_len > end_limit:
                                last_frame_truncated = True
                                break
                            # Ensure buffer holds full frame or stream past it
                            while len(buf) < frame_len and not eof:
                                rem = end_limit - (abs_pos + len(buf))
                                if rem <= 0:
                                    eof = True
                                    break
                                more = fh.read(min(chunk_size, rem))
                                if not more:
                                    eof = True
                                    break
                                buf += more
                            if len(buf) < frame_len:
                                last_frame_truncated = True
                                break
                            valid_frames += 1
                            buf = buf[frame_len:]
                            abs_pos += frame_len
                            continue

                if valid_frames > 0:
                    trailing_junk = end_limit - abs_pos
                    break

                buf = buf[1:]
                abs_pos += 1

        if valid_frames == 0:
            return {"status": "mp3_no_valid_frames"}
        if last_frame_truncated:
            return {"status": "mp3_frame_truncated", "valid_frames": valid_frames}
        if trailing_junk > 0:
            return {"status": "mp3_trailing_junk", "valid_frames": valid_frames, "trailing_junk_bytes": trailing_junk}
        return {"status": "ok", "valid_frames": valid_frames}
    except OSError:
        return {"status": "unknown"}


def _classify_ffmpeg_stderr(stderr_text: str) -> tuple[str, str]:
    """Separate fatal/corruption stderr lines from harmless decoder warnings."""
    if not stderr_text:
        return "", ""
    fatal_lines: list[str] = []
    warn_lines: list[str] = []
    for raw_line in stderr_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if FATAL_STDERR_RE.search(line):
            fatal_lines.append(line)
        elif HARMLESS_STDERR_RE.search(line):
            warn_lines.append(line)
        else:
            warn_lines.append(line)
    return "\n".join(fatal_lines)[:500], "\n".join(warn_lines)[:500]


def _probe_audio(path: Path) -> dict[str, Any]:
    """Run ffprobe on a single audio file with explicit UTF-8 decoding."""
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
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30
    )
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
    dup_target_rate: int = 16000,
    dup_channels: int = 1,
    resampler_quality: str = "VHQ",
    decoder_engine: str = "ffmpeg",
    decode_timeout_s: float | None = None,
    expected_content_id: str | None = None,
    channels_cfg: ChannelsConfig | None = None,
    health_cfg: SignalHealthConfig | None = None,
) -> dict[str, Any]:
    """Stream-decode one audio file with FFmpeg (deadlock-free + timeout + isolation)."""
    ch_cfg = channels_cfg or ChannelsConfig()
    hl_cfg = health_cfg or SignalHealthConfig()
    try:
        return _decode_and_measure_one_impl(
            instance_id=instance_id,
            file_path=file_path,
            ffmpeg_version=ffmpeg_version,
            dup_target_rate=dup_target_rate,
            dup_channels=dup_channels,
            resampler_quality=resampler_quality,
            decoder_engine=decoder_engine,
            decode_timeout_s=decode_timeout_s,
            expected_content_id=expected_content_id,
            channels_cfg=ch_cfg,
            health_cfg=hl_cfg,
        )
    except Exception as exc:
        LOGGER.exception("Unexpected Stage 2 error for %s (%s): %s", instance_id, file_path, exc)
        return _failure_record(
            instance_id,
            ffmpeg_version,
            f"unexpected_exception: {exc}",
            dup_target_rate=dup_target_rate,
            dup_channels=dup_channels,
            resampler_quality=resampler_quality,
        )


def _decode_and_measure_one_impl(
    instance_id: str,
    file_path: Path,
    ffmpeg_version: str,
    dup_target_rate: int,
    dup_channels: int,
    resampler_quality: str,
    decoder_engine: str,
    decode_timeout_s: float | None,
    expected_content_id: str | None,
    channels_cfg: ChannelsConfig,
    health_cfg: SignalHealthConfig,
) -> dict[str, Any]:
    if expected_content_id:
        actual_cid = sha256_file(file_path)
        if actual_cid != expected_content_id:
            return _failure_record(
                instance_id,
                ffmpeg_version,
                f"source_content_changed: expected={expected_content_id}, actual={actual_cid}",
                dup_target_rate=dup_target_rate,
                dup_channels=dup_channels,
                resampler_quality=resampler_quality,
            )

    try:
        probe = _probe_audio(file_path)
    except Exception as exc:
        return _failure_record(
            instance_id, ffmpeg_version, f"ffprobe_error: {exc}",
            dup_target_rate=dup_target_rate, dup_channels=dup_channels, resampler_quality=resampler_quality,
        )

    sr = probe["native_sample_rate_hz"]
    ch = probe["channels"]
    if sr <= 0 or ch <= 0:
        return _failure_record(
            instance_id, ffmpeg_version, f"invalid_stream_params: sr={sr}, ch={ch}",
            probe=probe, dup_target_rate=dup_target_rate, dup_channels=dup_channels,
            resampler_quality=resampler_quality,
        )

    container_tokens = {t.strip().lower() for t in probe["container_format"].split(",")}
    if "wav" in container_tokens and probe["codec_name"].startswith("pcm_"):
        c_info = _inspect_wav_integrity(file_path)
    elif probe["codec_name"] == "mp3" or "mp3" in container_tokens:
        c_info = _inspect_mp3_integrity(file_path)
    else:
        c_info = {"status": "unknown"}
    container_integrity = str(c_info.get("status", "unknown"))

    effective_timeout = (
        float(decode_timeout_s)
        if decode_timeout_s is not None
        else max(60.0, min(600.0, probe["header_duration_s"] * 5.0 + 30.0))
    )

    cmd = [
        decoder_engine,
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

    stderr_chunks: list[bytes] = []
    stderr_bytes_read = 0
    max_stderr_bytes = 65536

    def _drain_stderr() -> None:
        nonlocal stderr_bytes_read
        assert proc.stderr is not None
        try:
            while True:
                blk = proc.stderr.read(4096)
                if not blk:
                    break
                if stderr_bytes_read < max_stderr_bytes:
                    stderr_chunks.append(blk[: max_stderr_bytes - stderr_bytes_read])
                    stderr_bytes_read += len(blk)
        except OSError:
            pass

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(effective_timeout, _on_timeout)
    timer.start()

    chunk_frames = max(1, int(health_cfg.chunk_frames))
    fft_size = max(16, int(health_cfg.fft_size))
    clip_thresh = float(health_cfg.clipping_amplitude_threshold)
    near_sil_thresh = float(health_cfg.near_silence_amplitude_threshold)

    audio_hasher = hashlib.sha256()
    audio_hasher.update(f"sr={sr};ch={ch};fmt=f32le;".encode("utf-8"))

    # Maintain bounded-memory streaming resamplers for safe stereo/multichannel selection
    dup_streams: dict[str, tuple[Any, Any, int]] = {}
    if ch == 1 or dup_channels != 1:
        dup_streams["direct"] = (
            soxr.ResampleStream(sr, dup_target_rate, dup_channels, dtype="float32", quality=resampler_quality),
            hashlib.sha256(),
            0,
        )
    elif ch == 2:
        for key in ("left", "right", "mix"):
            dup_streams[key] = (
                soxr.ResampleStream(sr, dup_target_rate, 1, dtype="float32", quality=resampler_quality),
                hashlib.sha256(),
                0,
            )
    else:
        for c in range(ch):
            dup_streams[f"ch{c}"] = (
                soxr.ResampleStream(sr, dup_target_rate, 1, dtype="float32", quality=resampler_quality),
                hashlib.sha256(),
                0,
            )

    def _feed_stream(stream_key: str, samples: np.ndarray, last: bool) -> None:
        res_obj, h_obj, cnt = dup_streams[stream_key]
        out_chunk = res_obj.resample_chunk(samples, last=last)
        if out_chunk.size > 0:
            out_f32 = np.asarray(out_chunk, dtype="<f4")
            h_obj.update(out_f32.tobytes())
            cnt += int(out_f32.shape[0])
        dup_streams[stream_key] = (res_obj, h_obj, cnt)

    frame_bytes = ch * 4
    read_bytes = chunk_frames * frame_bytes
    leftover = b""

    total_frames = 0
    non_finite_samples = 0

    ch_peak_abs = np.zeros(ch, dtype=np.float64)
    ch_sum = np.zeros(ch, dtype=np.float64)
    ch_sum_sq = np.zeros(ch, dtype=np.float64)
    ch_clipping = np.zeros(ch, dtype=np.int64)
    ch_zero_run_cur = np.zeros(ch, dtype=np.int64)
    ch_zero_run_max = np.zeros(ch, dtype=np.int64)
    all_ch_near_silence_frames = 0

    frame_len_25ms = max(1, int(round(0.025 * sr)))
    mc_frame_buf = np.empty((0, ch), dtype=np.float32)
    frame_rms_dbfs: list[float] = []

    hann = np.hanning(fft_size).astype(np.float32)
    spec_accum = np.zeros(fft_size // 2 + 1, dtype=np.float64)
    spec_count = 0
    mc_spec_buf = np.empty((0, ch), dtype=np.float32)

    prev_block_hash: bytes | None = None
    suspicious_repeated_blocks = 0
    mc_rep_buf = np.empty((0, ch), dtype=np.float32)

    sum_lr = 0.0
    rc = -1

    try:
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

            abs_arr = np.abs(arr)
            ch_peak_abs = np.maximum(ch_peak_abs, abs_arr.max(axis=0))
            arr64 = arr.astype(np.float64)
            ch_sum += arr64.sum(axis=0)
            ch_sum_sq += np.sum(arr64 * arr64, axis=0)
            ch_clipping += (abs_arr >= clip_thresh).sum(axis=0)
            all_ch_near_silence_frames += int(np.all(abs_arr < near_sil_thresh, axis=1).sum())

            if ch >= 2:
                sum_lr += float(np.dot(arr64[:, 0], arr64[:, 1]))

            for c in range(ch):
                is_zero = arr[:, c] == 0.0
                if is_zero.all():
                    ch_zero_run_cur[c] += n_frames
                    if ch_zero_run_cur[c] > ch_zero_run_max[c]:
                        ch_zero_run_max[c] = ch_zero_run_cur[c]
                elif is_zero.any():
                    cur = int(ch_zero_run_cur[c])
                    mx = int(ch_zero_run_max[c])
                    for val in is_zero:
                        if val:
                            cur += 1
                            if cur > mx:
                                mx = cur
                        else:
                            cur = 0
                    ch_zero_run_cur[c] = cur
                    ch_zero_run_max[c] = mx
                else:
                    ch_zero_run_cur[c] = 0

            mc_frame_buf = np.concatenate((mc_frame_buf, arr), axis=0)
            n_25 = mc_frame_buf.shape[0] // frame_len_25ms
            if n_25 > 0:
                usable_25 = mc_frame_buf[: n_25 * frame_len_25ms].reshape(n_25, frame_len_25ms, ch)
                rms_vals = np.sqrt(np.mean(usable_25.astype(np.float64) ** 2, axis=(1, 2)) + 1e-24)
                frame_rms_dbfs.extend((20.0 * np.log10(rms_vals)).tolist())
                mc_frame_buf = mc_frame_buf[n_25 * frame_len_25ms :]

            mc_spec_buf = np.concatenate((mc_spec_buf, arr), axis=0)
            n_fft = mc_spec_buf.shape[0] // fft_size
            if n_fft > 0:
                blocks = mc_spec_buf[: n_fft * fft_size].reshape(n_fft, fft_size, ch)
                for c in range(ch):
                    win_c = blocks[:, :, c] * hann
                    spec_accum += (np.abs(np.fft.rfft(win_c, axis=1)) ** 2).sum(axis=0)
                spec_count += n_fft * ch
                mc_spec_buf = mc_spec_buf[n_fft * fft_size :]

            mc_rep_buf = np.concatenate((mc_rep_buf, arr), axis=0)
            n_rep = mc_rep_buf.shape[0] // 1024
            if n_rep > 0:
                rblocks = mc_rep_buf[: n_rep * 1024].reshape(n_rep, 1024, ch)
                for rb in rblocks:
                    if float(np.max(np.abs(rb))) > near_sil_thresh:
                        bh = hashlib.blake2b(rb.tobytes(), digest_size=16).digest()
                        if prev_block_hash == bh:
                            suspicious_repeated_blocks += 1
                        prev_block_hash = bh
                    else:
                        prev_block_hash = None
                mc_rep_buf = mc_rep_buf[n_rep * 1024 :]

            if ch == 1 and dup_channels == 1:
                _feed_stream("direct", np.ascontiguousarray(arr[:, 0], dtype=np.float32), last=False)
            elif ch == 2 and dup_channels == 1:
                _feed_stream("left", np.ascontiguousarray(arr[:, 0], dtype=np.float32), last=False)
                _feed_stream("right", np.ascontiguousarray(arr[:, 1], dtype=np.float32), last=False)
                _feed_stream("mix", np.ascontiguousarray(arr.mean(axis=1, dtype=np.float32), dtype=np.float32), last=False)
            elif dup_channels == 1:
                for c in range(ch):
                    _feed_stream(f"ch{c}", np.ascontiguousarray(arr[:, c], dtype=np.float32), last=False)
            else:
                _feed_stream("direct", np.ascontiguousarray(arr[:, :dup_channels], dtype=np.float32), last=False)

        tail_in = np.empty(0, dtype=np.float32) if dup_channels == 1 else np.empty((0, dup_channels), dtype=np.float32)
        for stream_key in list(dup_streams.keys()):
            _feed_stream(stream_key, tail_in, last=True)

        rc = proc.wait(timeout=15)
    finally:
        timer.cancel()
        try:
            if hasattr(proc, "poll") and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass
        for stream in (proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass
        stderr_thread.join(timeout=5)

    stderr_raw = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
    fatal_err, warn_err = _classify_ffmpeg_stderr(stderr_raw)

    decoded_duration_s = total_frames / float(sr) if sr > 0 else 0.0
    duration_diff_s = decoded_duration_s - probe["header_duration_s"]

    is_exact_container = bool(container_tokens & EXACT_DURATION_CONTAINERS)
    header_dur = probe["header_duration_s"]

    if timed_out.is_set():
        truncation_status = "corrupt_or_failed"
    elif rc != 0 or total_frames == 0:
        truncation_status = "corrupt_or_failed"
    elif container_integrity in {"wav_chunk_truncated", "mp3_frame_truncated"}:
        truncation_status = "truncated"
    elif is_exact_container and header_dur > 0 and abs(duration_diff_s) > health_cfg.exact_duration_tolerance_s:
        truncation_status = "truncated"
    elif (
        not is_exact_container
        and header_dur > 0.1
        and duration_diff_s < -max(health_cfg.lossy_truncation_min_diff_s, health_cfg.lossy_truncation_rel_diff * header_dur)
    ):
        truncation_status = "truncated"
    elif container_integrity == "mp3_trailing_junk":
        truncation_status = "uncertain" if fatal_err else "ok"
    elif fatal_err:
        truncation_status = (
            "truncated" if (header_dur > 0 and duration_diff_s < -health_cfg.lossy_truncation_min_diff_s) else "uncertain"
        )
    else:
        truncation_status = "ok"

    truncation_suspected = truncation_status in {"truncated", "corrupt_or_failed"}

    if timed_out.is_set():
        decode_status = "decode_timeout"
    elif rc != 0:
        decode_status = "decode_error"
    elif total_frames == 0:
        decode_status = "zero_samples"
    elif non_finite_samples > 0:
        decode_status = "non_finite_error"
    else:
        decode_status = "ok"

    # Explicit integrity disposition: 'uncertain' MUST NOT silently become model_eligible=True.
    if decode_status == "ok" and truncation_status == "ok":
        integrity_disposition = "eligible"
        model_eligible = True
        ineligibility_reason = ""
    elif decode_status == "ok" and truncation_status == "uncertain":
        integrity_disposition = "hold_uncertain_integrity"
        model_eligible = False
        ineligibility_reason = (
            f"integrity_disposition={integrity_disposition};truncation_status={truncation_status};"
            f"container={container_integrity};err={fatal_err[:100]}"
        )
    else:
        integrity_disposition = "ineligible_truncated_or_corrupt"
        model_eligible = False
        ineligibility_reason = (
            f"integrity_disposition={integrity_disposition};status={decode_status};"
            f"truncation_status={truncation_status};container={container_integrity};err={fatal_err[:100]}"
        )

    peak_abs = float(ch_peak_abs.max()) if ch > 0 else 0.0
    rms = math.sqrt(float(ch_sum_sq.mean()) / total_frames) if total_frames > 0 else 0.0
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    peak_dbfs = 20.0 * math.log10(max(peak_abs, 1e-12))
    crest_factor_db = peak_dbfs - rms_dbfs
    dc_per_ch = ch_sum / total_frames if total_frames > 0 else np.zeros(ch)
    dc_offset = float(dc_per_ch[int(np.argmax(np.abs(dc_per_ch)))]) if ch > 0 else 0.0
    clipping_samples = int(ch_clipping.sum())
    clipping_fraction = float(ch_clipping.max() / total_frames) if total_frames > 0 else 0.0
    zero_run_max = int(ch_zero_run_max.max()) if ch > 0 else 0
    near_silence_fraction = all_ch_near_silence_frames / total_frames if total_frames > 0 else 1.0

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
        freqs = np.fft.rfftfreq(fft_size, d=1.0 / sr)
        effective_bandwidth_hz = float(freqs[min(idx_95, len(freqs) - 1)])
    else:
        effective_bandwidth_hz = 0.0

    dead_max_db = float(channels_cfg.dead_channel_max_dbfs)
    active_min_db = float(channels_cfg.active_channel_min_dbfs)
    anti_thresh = float(channels_cfg.antiphase_correlation_threshold)
    imb_select_db = float(channels_cfg.imbalance_select_db)
    unusable_db = float(channels_cfg.unusable_rms_dbfs_threshold)
    downmix_policy = str(channels_cfg.downmix_policy)

    if ch >= 2 and total_frames > 0:
        rms_l = math.sqrt(float(ch_sum_sq[0]) / total_frames)
        rms_r = math.sqrt(float(ch_sum_sq[1]) / total_frames)
        peak_l = float(ch_peak_abs[0])
        peak_r = float(ch_peak_abs[1])
        clip_l = int(ch_clipping[0])
        clip_r = int(ch_clipping[1])
        rms_l_db = 20.0 * math.log10(max(rms_l, 1e-12))
        rms_r_db = 20.0 * math.log10(max(rms_r, 1e-12))

        left_dead = rms_l_db < dead_max_db
        right_dead = rms_r_db < dead_max_db
        if left_dead and right_dead:
            dead_channel_flag = True
            dead_channel_side = "both"
            imbalance_db: float | None = None
        elif left_dead and rms_r_db >= active_min_db:
            dead_channel_flag = True
            dead_channel_side = "left"
            imbalance_db = None if rms_l <= 1e-9 else abs(rms_l_db - rms_r_db)
        elif right_dead and rms_l_db >= active_min_db:
            dead_channel_flag = True
            dead_channel_side = "right"
            imbalance_db = None if rms_r <= 1e-9 else abs(rms_l_db - rms_r_db)
        else:
            dead_channel_flag = False
            dead_channel_side = "none"
            imbalance_db = None if (rms_l <= 1e-9 or rms_r <= 1e-9) else abs(rms_l_db - rms_r_db)

        mean_l = float(ch_sum[0]) / total_frames
        mean_r = float(ch_sum[1]) / total_frames
        var_l = max(0.0, float(ch_sum_sq[0]) / total_frames - mean_l * mean_l)
        var_r = max(0.0, float(ch_sum_sq[1]) / total_frames - mean_r * mean_r)
        denom = math.sqrt(var_l * var_r)
        if denom > 1e-18:
            cov = (sum_lr / total_frames) - (mean_l * mean_r)
            channel_corr = max(-1.0, min(1.0, cov / denom))
        else:
            channel_corr = 0.0
        antiphase_risk = channel_corr < anti_thresh
    else:
        rms_l = rms
        rms_r = 0.0
        peak_l = peak_abs
        peak_r = 0.0
        clip_l = clipping_samples
        clip_r = 0
        rms_l_db = rms_dbfs
        rms_r_db = -120.0
        imbalance_db = 0.0
        dead_channel_flag = (ch == 1 and total_frames > 0 and rms_dbfs < dead_max_db)
        dead_channel_side = "left" if dead_channel_flag else "none"
        channel_corr = 1.0 if ch == 1 else 0.0
        antiphase_risk = False

    # Select duplicate-analysis stream strictly following stereo diagnosis and configured policy
    if decode_status != "ok" or total_frames == 0:
        dup_status = "failed"
        dup_samples_total = 0
        dup_pcm_sha256 = ""
        dup_channel_policy = "unavailable_decode_failed"
        stereo_diagnosis = "decode_failed"
    elif rms_dbfs <= unusable_db or peak_abs < 1e-6 or (ch >= 2 and dead_channel_side == "both"):
        dup_status = "unavailable_unusable_audio"
        dup_samples_total = 0
        dup_pcm_sha256 = ""
        dup_channel_policy = "unavailable_silent_or_dead"
        stereo_diagnosis = "both_channels_dead" if ch >= 2 else "silent_mono"
    elif ch == 1:
        _, h_obj, dup_samples_total = dup_streams["direct"]
        dup_pcm_sha256 = h_obj.hexdigest()
        dup_status = "ok"
        dup_channel_policy = "mono_direct"
        stereo_diagnosis = "mono"
    elif dup_channels != 1:
        _, h_obj, dup_samples_total = dup_streams["direct"]
        dup_pcm_sha256 = h_obj.hexdigest()
        dup_status = "ok"
        dup_channel_policy = "multichannel_direct"
        stereo_diagnosis = "stereo" if ch == 2 else "multichannel"
    elif ch == 2:
        if downmix_policy == "select_left":
            if dead_channel_side == "left":
                _, h_obj, dup_samples_total = dup_streams["right"]
                dup_pcm_sha256 = h_obj.hexdigest()
                dup_status = "ok"
                dup_channel_policy = "select_right_dead_left"
                stereo_diagnosis = "dead_channel_left"
            else:
                _, h_obj, dup_samples_total = dup_streams["left"]
                dup_pcm_sha256 = h_obj.hexdigest()
                dup_status = "ok"
                dup_channel_policy = "select_left_configured"
                stereo_diagnosis = "antiphase_select_left" if antiphase_risk else "stereo"
        elif downmix_policy == "select_right":
            if dead_channel_side == "right":
                _, h_obj, dup_samples_total = dup_streams["left"]
                dup_pcm_sha256 = h_obj.hexdigest()
                dup_status = "ok"
                dup_channel_policy = "select_left_dead_right"
                stereo_diagnosis = "dead_channel_right"
            else:
                _, h_obj, dup_samples_total = dup_streams["right"]
                dup_pcm_sha256 = h_obj.hexdigest()
                dup_status = "ok"
                dup_channel_policy = "select_right_configured"
                stereo_diagnosis = "antiphase_select_right" if antiphase_risk else "stereo"
        elif dead_channel_side == "right":
            _, h_obj, dup_samples_total = dup_streams["left"]
            dup_pcm_sha256 = h_obj.hexdigest()
            dup_status = "ok"
            dup_channel_policy = "select_left_dead_right"
            stereo_diagnosis = "dead_channel_right"
        elif dead_channel_side == "left":
            _, h_obj, dup_samples_total = dup_streams["right"]
            dup_pcm_sha256 = h_obj.hexdigest()
            dup_status = "ok"
            dup_channel_policy = "select_right_dead_left"
            stereo_diagnosis = "dead_channel_left"
        elif antiphase_risk:
            raw_diff_db = abs(rms_l_db - rms_r_db)
            if raw_diff_db >= imb_select_db and max(rms_l_db, rms_r_db) >= active_min_db:
                pick = "left" if rms_l_db >= rms_r_db else "right"
                _, h_obj, dup_samples_total = dup_streams[pick]
                dup_pcm_sha256 = h_obj.hexdigest()
                dup_status = "ok"
                dup_channel_policy = f"select_{pick}_antiphase_dominant"
                stereo_diagnosis = f"antiphase_dominant_{pick}"
            else:
                dup_status = "unavailable_ambiguous_antiphase"
                dup_samples_total = 0
                dup_pcm_sha256 = ""
                dup_channel_policy = "unavailable_ambiguous_antiphase"
                stereo_diagnosis = "antiphase_ambiguous"
        elif abs(rms_l_db - rms_r_db) >= imb_select_db:
            pick = "left" if rms_l_db >= rms_r_db else "right"
            _, h_obj, dup_samples_total = dup_streams[pick]
            dup_pcm_sha256 = h_obj.hexdigest()
            dup_status = "ok"
            dup_channel_policy = f"select_{pick}_imbalance"
            stereo_diagnosis = "imbalanced_stereo"
        else:
            _, h_obj, dup_samples_total = dup_streams["mix"]
            dup_pcm_sha256 = h_obj.hexdigest()
            dup_status = "ok"
            dup_channel_policy = "downmix_mean"
            stereo_diagnosis = "balanced_stereo"
    else:
        # Multichannel (>2 channels)
        ch_rms_db = [20.0 * math.log10(max(math.sqrt(float(ch_sum_sq[c]) / total_frames), 1e-12)) for c in range(ch)]
        active_chs = [c for c, db in enumerate(ch_rms_db) if db >= active_min_db]
        dead_chs = [c for c, db in enumerate(ch_rms_db) if db < dead_max_db]
        if len(active_chs) == 1 and len(dead_chs) == ch - 1:
            c0 = active_chs[0]
            _, h_obj, dup_samples_total = dup_streams[f"ch{c0}"]
            dup_pcm_sha256 = h_obj.hexdigest()
            dup_status = "ok"
            dup_channel_policy = f"select_ch{c0}_only_active"
            stereo_diagnosis = "multichannel_single_active"
        else:
            dup_status = "unavailable_ambiguous_multichannel"
            dup_samples_total = 0
            dup_pcm_sha256 = ""
            dup_channel_policy = "unavailable_ambiguous_multichannel"
            stereo_diagnosis = "multichannel"

    recovery_status = "not_needed" if integrity_disposition == "eligible" else "not_attempted"

    return {
        "instance_id": instance_id,
        "decode_status": decode_status,
        "ffmpeg_exit_code": int(rc),
        "ffmpeg_stderr": fatal_err,
        "decoder_warnings": warn_err,
        "container_integrity": container_integrity,
        "truncation_status": truncation_status,
        "truncation_suspected": truncation_suspected,
        "integrity_disposition": integrity_disposition,
        "recovery_attempted": False,
        "recovery_status": recovery_status,
        "model_eligible": model_eligible,
        "ineligibility_reason": ineligibility_reason,
        "decoder_version": ffmpeg_version,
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
        "peak_abs": peak_abs,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "dc_offset": dc_offset,
        "crest_factor_db": crest_factor_db,
        "clipping_samples": clipping_samples,
        "clipping_fraction": clipping_fraction,
        "zero_run_max_samples": zero_run_max,
        "near_silence_fraction": near_silence_fraction,
        "noise_floor_dbfs": noise_floor_dbfs,
        "dynamic_range_db": dynamic_range_db,
        "effective_bandwidth_hz": effective_bandwidth_hz,
        "suspicious_repeated_blocks": int(suspicious_repeated_blocks),
        "is_stereo": ch >= 2,
        "channel_rms_left": rms_l,
        "channel_rms_right": rms_r,
        "channel_peak_left": peak_l,
        "channel_peak_right": peak_r,
        "channel_clipping_left": clip_l,
        "channel_clipping_right": clip_r,
        "channel_imbalance_db": imbalance_db,
        "dead_channel_flag": dead_channel_flag,
        "dead_channel_side": dead_channel_side,
        "channel_correlation": channel_corr,
        "antiphase_risk_flag": antiphase_risk,
        "stereo_diagnosis": stereo_diagnosis,
        "dup_sample_rate_hz": dup_target_rate,
        "dup_channels": dup_channels,
        "dup_resampler": f"soxr_{_get_soxr_version()}_{resampler_quality}",
        "dup_pcm_format": "f32le",
        "dup_channel_policy": dup_channel_policy,
        "dup_samples": int(dup_samples_total),
        "dup_pcm_sha256": dup_pcm_sha256,
        "dup_status": dup_status,
    }


def _failure_record(
    instance_id: str,
    ffmpeg_version: str,
    reason: str,
    probe: dict[str, Any] | None = None,
    dup_target_rate: int = 16000,
    dup_channels: int = 1,
    resampler_quality: str = "VHQ",
) -> dict[str, Any]:
    p = probe or {}
    return {
        "instance_id": instance_id,
        "decode_status": "decode_error",
        "ffmpeg_exit_code": -1,
        "ffmpeg_stderr": reason[:500],
        "decoder_warnings": "",
        "container_integrity": "unknown",
        "truncation_status": "corrupt_or_failed",
        "truncation_suspected": True,
        "integrity_disposition": "ineligible_truncated_or_corrupt",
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
        "channel_peak_left": 0.0,
        "channel_peak_right": 0.0,
        "channel_clipping_left": 0,
        "channel_clipping_right": 0,
        "channel_imbalance_db": 0.0,
        "dead_channel_flag": False,
        "dead_channel_side": "none",
        "channel_correlation": 0.0,
        "antiphase_risk_flag": False,
        "stereo_diagnosis": "decode_failed",
        "dup_sample_rate_hz": dup_target_rate,
        "dup_channels": dup_channels,
        "dup_resampler": f"soxr_{_get_soxr_version()}_{resampler_quality}",
        "dup_pcm_format": "f32le",
        "dup_channel_policy": "unavailable_decode_failed",
        "dup_samples": 0,
        "dup_pcm_sha256": "",
        "dup_status": "failed",
    }


def _get_soxr_version() -> str:
    """Return installed soxr library version string."""
    return str(getattr(soxr, "__version__", "unknown"))


def _build_stage2_fingerprints(
    files_sig: str,
    config_hash: str,
    ffmpeg_version: str,
    dup_rate: int,
    resampler_quality: str,
    downmix_policy: str = "diagnose_stereo_then_select_safe_channel_or_downmix",
) -> dict[str, Any]:
    """Build deterministic Stage 2 fingerprint dictionary including decoder and soxr versions."""
    return {
        "files_signature": files_sig,
        "config_hash": config_hash,
        "decoder_version": ffmpeg_version,
        "dup_sample_rate_hz": dup_rate,
        "resampler_quality": resampler_quality,
        "resampler_version": f"soxr_{_get_soxr_version()}",
        "downmix_policy": downmix_policy,
    }


def _build_decode_report(df: pd.DataFrame, ffmpeg_version: str, dup_rate: int, quality: str) -> str:
    total = len(df)
    ok_cnt = int((df["decode_status"] == "ok").sum()) if total else 0
    elig_cnt = int(df["model_eligible"].sum()) if total else 0
    trunc_cnt = int(df["truncation_suspected"].sum()) if total else 0
    uncertain_cnt = int((df["truncation_status"] == "uncertain").sum()) if total else 0
    total_hours = float(df["decoded_duration_s"].sum() / 3600.0) if total else 0.0
    stereo_cnt = int(df["is_stereo"].sum()) if total else 0
    dead_ch_cnt = int(df["dead_channel_flag"].sum()) if total else 0
    antiphase_cnt = int(df["antiphase_risk_flag"].sum()) if total else 0
    clip_files = int((df["clipping_samples"] > 0).sum()) if total else 0
    dup_ok_cnt = int((df["dup_status"] == "ok").sum()) if total else 0
    dup_unavail_cnt = total - dup_ok_cnt

    lines = [
        "# BioCASE Stage 2 Full Decode & Signal-Health Report",
        "",
        f"- **Decoder:** `{ffmpeg_version}`",
        f"- **Duplicate-Analysis Resampler:** `soxr {_get_soxr_version()} {quality} -> {dup_rate} Hz mono f32le`",
        f"- **Total Audio Files Audited:** {total}",
        f"- **Decode OK:** {ok_cnt}",
        f"- **Model Eligible (`integrity_disposition=eligible`):** {elig_cnt}",
        f"- **Held (`integrity_disposition=hold_uncertain_integrity`):** {uncertain_cnt}",
        f"- **Truncation / Corruption Suspected:** {trunc_cnt}",
        f"- **Total Decoded Duration:** {total_hours:.3f} hours",
        f"- **Files with Clipping Samples:** {clip_files}",
        f"- **Stereo Files:** {stereo_cnt} (dead channel: {dead_ch_cnt}, anti-phase risk: {antiphase_cnt})",
        f"- **Duplicate-Analysis Hash Ready:** {dup_ok_cnt} (unavailable/failed: {dup_unavail_cnt})",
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
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    batch_size: int = 250,
    max_workers: int = 4,
) -> dict[str, Any]:
    """Execute Stage 2: full FFmpeg decode, signal-health audit, and duplicate-analysis hash."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    primary_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    decoder_engine = config.processing.decoder.engine
    ffmpeg_version = _get_tool_version([decoder_engine, "-version"])
    dup_rate = config.processing.duplicate_analysis.sample_rate_hz
    dup_channels = config.processing.duplicate_analysis.channels
    resampler_quality = config.processing.resampler.quality
    decode_timeout_s = config.processing.decoder.timeout_s
    channels_cfg = config.processing.channels
    health_cfg = config.processing.signal_health
    supported_policies = {"diagnose_stereo_then_select_safe_channel_or_downmix", "select_left", "select_right"}
    if channels_cfg.downmix_policy not in supported_policies:
        raise ValueError(f"Unsupported processing.channels.downmix_policy: '{channels_cfg.downmix_policy}'")

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 2 verify-only.")
        # Verify Stage 1 output checksums so tampered files.parquet is caught
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = _build_stage2_fingerprints(
            files_sig=files_sig,
            config_hash=config_hash,
            ffmpeg_version=ffmpeg_version,
            dup_rate=dup_rate,
            resampler_quality=resampler_quality,
            downmix_policy=channels_cfg.downmix_policy,
        )
        verify_stage_checksums(output_resolved, "2", expected_fingerprints=expected_fp)
        audio_rows = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")]
        expected_ids = set(audio_rows["instance_id"])

        # Verify source audio files still match Stage 1 content_id hashes
        verify_inventoried_files_integrity(audio_rows, primary_resolved, label="Source audio file")

        dec_df = verify_parquet_schema(output_resolved / "facts/decode_results.parquet", DECODE_RESULTS_SCHEMA)
        meas_df = verify_parquet_schema(output_resolved / "facts/audio_measurements.parquet", AUDIO_MEASUREMENTS_SCHEMA)
        health_df = verify_parquet_schema(output_resolved / "facts/signal_health.parquet", SIGNAL_HEALTH_SCHEMA)
        stereo_df = verify_parquet_schema(output_resolved / "facts/stereo_diagnostics.parquet", STEREO_DIAGNOSTICS_SCHEMA)
        dup_df = verify_parquet_schema(
            output_resolved / "facts/duplicate_analysis_manifest.parquet", DUPLICATE_ANALYSIS_MANIFEST_SCHEMA
        )

        for name, tbl in [
            ("decode_results", dec_df),
            ("audio_measurements", meas_df),
            ("signal_health", health_df),
            ("stereo_diagnostics", stereo_df),
            ("duplicate_analysis_manifest", dup_df),
        ]:
            if not tbl["instance_id"].is_unique:
                raise AssertionError(f"{name}.parquet instance_id PK is not unique!")
            if set(tbl["instance_id"]) != expected_ids:
                raise AssertionError(f"{name}.parquet instance_id set does not match Stage 1 audio files!")

        LOGGER.info("Stage 2 verify-only passed (%d audio rows, schemas/checksums/source integrity verified).", len(dec_df))
        return {"status": "verified", "audio_files": len(dec_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 2 dry-run: facts/files.parquet not yet generated (will read after Stage 1).")
            return {"status": "dry_run_ok", "queued_audio_files": None}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stage 1 first.")

    if not dry_run:
        # Verify Stage 1 completion AND files.parquet checksum before trusting Stage 1 outputs
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    audio_df = audio_df.sort_values("relative_path").reset_index(drop=True)

    if dry_run:
        LOGGER.info("Stage 2 dry-run: %d audio files queued for decode.", len(audio_df))
        return {"status": "dry_run_ok", "queued_audio_files": len(audio_df)}

    files_sig = compute_files_signature(files_df)
    expected_fp = _build_stage2_fingerprints(
        files_sig=files_sig,
        config_hash=config_hash,
        ffmpeg_version=ffmpeg_version,
        dup_rate=dup_rate,
        resampler_quality=resampler_quality,
        downmix_policy=channels_cfg.downmix_policy,
    )

    if resume and is_stage_completed(
        output_resolved, "2", expected_fingerprints=expected_fp, verify_checksums=True
    ):
        verify_inventoried_files_integrity(audio_df, primary_resolved, label="Source audio file")
        dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
        LOGGER.info(
            "Stage 2 already completed with matching fingerprints and verified source audio (%d rows); skipping.",
            len(dec_df),
        )
        return {"status": "skipped_completed", "audio_files": len(dec_df)}

    mark_stage_started(output_resolved, "2", run_id)

    ckpt_dir = output_resolved / "derived/_checkpoints/stage2"
    ckpt_meta_path = ckpt_dir / "checkpoint_meta.json"
    ckpt_meta_expected = {**expected_fp, "code_fingerprint": get_code_fingerprint(), "batch_size": batch_size}

    if ckpt_dir.exists() and resume and ckpt_meta_path.exists():
        try:
            existing_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8"))
        except Exception:
            existing_meta = {}
        if existing_meta != ckpt_meta_expected:
            LOGGER.warning("Stage 2 checkpoint metadata mismatch; clearing stale batch checkpoints.")
            shutil.rmtree(ckpt_dir, ignore_errors=True)
    elif ckpt_dir.exists() and not resume:
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(ckpt_meta_path, ckpt_meta_expected)

    total = len(audio_df)
    all_batches: list[pd.DataFrame] = []
    num_batches = (total + batch_size - 1) // batch_size

    progress = ProgressReporter(LOGGER, "2", "decode", total, every=batch_size, min_interval_s=15.0, unit="files")
    for b_idx in range(num_batches):
        batch_file = ckpt_dir / f"batch_{b_idx:04d}.parquet"
        batch_sha_file = ckpt_dir / f"batch_{b_idx:04d}.sha256"
        start = b_idx * batch_size
        end = min(total, start + batch_size)
        sub = audio_df.iloc[start:end]
        expected_batch_ids = sub["instance_id"].tolist()

        if resume and batch_file.exists() and batch_sha_file.exists():
            try:
                expected_sha = batch_sha_file.read_text(encoding="utf-8").strip()
                actual_sha = sha256_file(batch_file)
                if actual_sha == expected_sha:
                    bdf = pd.read_parquet(batch_file)
                    if len(bdf) == len(sub) and bdf["instance_id"].tolist() == expected_batch_ids:
                        verify_inventoried_files_integrity(sub, primary_resolved, label="Source audio file")
                        all_batches.append(bdf)
                        progress.update(end - start, extra=f"batch={b_idx + 1}/{num_batches} (resumed)", force=True)
                        continue
                else:
                    LOGGER.warning("Stage 2 batch %d checksum mismatch; re-decoding batch.", b_idx)
            except (AssertionError, FileNotFoundError):
                raise
            except Exception as exc:
                LOGGER.warning("Stage 2 batch %d validation error (%s); re-decoding batch.", b_idx, exc)

        rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    _decode_and_measure_one,
                    row["instance_id"],
                    primary_resolved / row["relative_path"],
                    ffmpeg_version,
                    dup_rate,
                    dup_channels,
                    resampler_quality,
                    decoder_engine,
                    decode_timeout_s,
                    str(row["content_id"]),
                    channels_cfg,
                    health_cfg,
                ): row["instance_id"]
                for _, row in sub.iterrows()
            }
            for fut in as_completed(futs):
                iid = futs[fut]
                try:
                    rows.append(fut.result())
                except Exception as exc:
                    rows.append(
                        _failure_record(
                            iid,
                            ffmpeg_version,
                            f"worker_exception: {exc}",
                            dup_target_rate=dup_rate,
                            dup_channels=dup_channels,
                            resampler_quality=resampler_quality,
                        )
                    )

        bdf = pd.DataFrame(rows)
        ord_sub = {iid: i for i, iid in enumerate(expected_batch_ids)}
        bdf["_ord"] = bdf["instance_id"].map(ord_sub)
        bdf = bdf.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        write_parquet(bdf, batch_file)
        atomic_write_text(batch_sha_file, sha256_file(batch_file) + "\n")
        all_batches.append(bdf)
        progress.update(end - start, extra=f"batch={b_idx + 1}/{num_batches}", force=True)

    full_df = pd.concat(all_batches, ignore_index=True) if all_batches else pd.DataFrame()
    if not full_df.empty:
        full_df = full_df.drop_duplicates(subset=["instance_id"], keep="last")
        order_map = {iid: i for i, iid in enumerate(audio_df["instance_id"])}
        full_df["_ord"] = full_df["instance_id"].map(order_map)
        full_df = full_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        if not full_df["instance_id"].is_unique:
            raise AssertionError("Duplicate instance_id after Stage 2 batch merge!")

    def _select(schema: pa.Schema) -> pd.DataFrame:
        cols = [f.name for f in schema]
        if full_df.empty:
            return pd.DataFrame(columns=cols)
        return full_df[cols]

    write_parquet(_select(DECODE_RESULTS_SCHEMA), output_resolved / "facts/decode_results.parquet", schema=DECODE_RESULTS_SCHEMA)
    write_parquet(_select(AUDIO_MEASUREMENTS_SCHEMA), output_resolved / "facts/audio_measurements.parquet", schema=AUDIO_MEASUREMENTS_SCHEMA)
    write_parquet(_select(SIGNAL_HEALTH_SCHEMA), output_resolved / "facts/signal_health.parquet", schema=SIGNAL_HEALTH_SCHEMA)
    write_parquet(_select(STEREO_DIAGNOSTICS_SCHEMA), output_resolved / "facts/stereo_diagnostics.parquet", schema=STEREO_DIAGNOSTICS_SCHEMA)
    write_parquet(
        _select(DUPLICATE_ANALYSIS_MANIFEST_SCHEMA),
        output_resolved / "facts/duplicate_analysis_manifest.parquet",
        schema=DUPLICATE_ANALYSIS_MANIFEST_SCHEMA,
    )

    report_md = _build_decode_report(full_df, ffmpeg_version, dup_rate, resampler_quality)
    atomic_write_text(output_resolved / "reports/decode_report.md", report_md)

    metrics = {
        "audio_files": int(len(full_df)),
        "decode_ok": int((full_df["decode_status"] == "ok").sum()) if not full_df.empty else 0,
        "model_eligible": int(full_df["model_eligible"].sum()) if not full_df.empty else 0,
        "truncation_suspected": int(full_df["truncation_suspected"].sum()) if not full_df.empty else 0,
        "truncation_uncertain": int((full_df["truncation_status"] == "uncertain").sum()) if not full_df.empty else 0,
        "total_decoded_hours": round(float(full_df["decoded_duration_s"].sum() / 3600.0), 4) if not full_df.empty else 0.0,
    }
    mark_stage_completed(
        output_resolved,
        "2",
        run_id,
        outputs=STAGE2_OUTPUTS,
        metrics=metrics,
        fingerprints=expected_fp,
    )
    LOGGER.info("Stage 2 completed: %s", metrics)
    return {"status": "completed", **metrics}
