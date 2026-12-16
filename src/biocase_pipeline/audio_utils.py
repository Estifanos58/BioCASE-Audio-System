"""Shared bounded-memory audio decoding, channel selection, and consistent resampling utilities."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import numpy as np
import soxr
from scipy.signal import butter, sosfiltfilt


def select_mono_channel(arr: np.ndarray, channel_policy: str = "downmix_mean") -> np.ndarray:
    """Apply Stage 2 stereo diagnosis policy to select a safe mono float32 waveform."""
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    ch = arr.shape[1]
    if ch == 1:
        return np.ascontiguousarray(arr[:, 0], dtype=np.float32)

    if channel_policy.startswith("select_left"):
        return np.ascontiguousarray(arr[:, 0], dtype=np.float32)
    if channel_policy.startswith("select_right") and ch >= 2:
        return np.ascontiguousarray(arr[:, 1], dtype=np.float32)
    if channel_policy.startswith("select_ch"):
        try:
            idx = int(channel_policy.split("_")[1].replace("ch", ""))
            if 0 <= idx < ch:
                return np.ascontiguousarray(arr[:, idx], dtype=np.float32)
        except Exception:
            pass
    return np.ascontiguousarray(arr.mean(axis=1, dtype=np.float32), dtype=np.float32)


def decode_audio_mono_float32(
    path: Path,
    native_sr: int,
    native_channels: int,
    channel_policy: str = "downmix_mean",
    decoder_engine: str = "ffmpeg",
    timeout_s: float = 120.0,
) -> np.ndarray:
    """Decode an audio file via FFmpeg to native-rate mono float32 using the Stage 2 channel policy."""
    if native_sr <= 0 or native_channels <= 0:
        raise ValueError(f"Invalid native stream parameters sr={native_sr}, ch={native_channels} for {path}")

    cmd = [
        decoder_engine,
        "-v",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        try:
            while True:
                blk = proc.stderr.read(4096)
                if not blk:
                    break
                if sum(len(x) for x in stderr_chunks) < 65536:
                    stderr_chunks.append(blk)
        except OSError:
            pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    timed_out = threading.Event()

    def _kill() -> None:
        timed_out.set()
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout_s, _kill)
    timer.start()

    frame_bytes = native_channels * 4
    mono_chunks: list[np.ndarray] = []
    leftover = b""

    try:
        while True:
            raw = proc.stdout.read(32768 * frame_bytes)
            if not raw:
                break
            data = leftover + raw
            usable = (len(data) // frame_bytes) * frame_bytes
            leftover = data[usable:]
            if usable == 0:
                continue
            arr = np.frombuffer(data[:usable], dtype="<f4").reshape(-1, native_channels)
            if not np.isfinite(arr).all():
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
            mono_chunks.append(select_mono_channel(arr, channel_policy=channel_policy))
        rc = proc.wait(timeout=15)
    finally:
        timer.cancel()
        try:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass
        for st in (proc.stdout, proc.stderr):
            try:
                if st is not None:
                    st.close()
            except Exception:
                pass
        err_thread.join(timeout=5)

    if timed_out.is_set():
        raise TimeoutError(f"FFmpeg decode timed out for {path}")
    if rc != 0:
        err_msg = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg decode failed (rc={rc}) for {path}: {err_msg[:300]}")
    if not mono_chunks:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(mono_chunks).astype(np.float32, copy=False)


def resample_with_consistent_passband(
    mono: np.ndarray,
    orig_sr: int,
    target_sr: int,
    quality: str = "VHQ",
    passband_fraction: float = 0.91,
    apply_consistent_filter: bool = True,
) -> np.ndarray:
    """Resample mono float32 directly from original decode and apply consistent Nyquist passband filtering."""
    if mono.size == 0:
        return mono
    y = np.ascontiguousarray(mono, dtype=np.float32)
    if orig_sr != target_sr:
        y = np.asarray(soxr.resample(y, orig_sr, target_sr, quality=quality), dtype=np.float32)

    if apply_consistent_filter and y.size >= 32 and 0.1 < passband_fraction < 0.99:
        cutoff_hz = passband_fraction * (target_sr / 2.0)
        norm_cutoff = min(0.98, max(0.05, cutoff_hz / (target_sr / 2.0)))
        sos = butter(8, norm_cutoff, btype="low", output="sos")
        y = sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)
    return y


def decode_and_resample_mono(
    path: Path,
    native_sr: int,
    native_channels: int,
    target_sr: int,
    channel_policy: str = "downmix_mean",
    quality: str = "VHQ",
    passband_fraction: float = 0.91,
    apply_consistent_filter: bool = False,
    decoder_engine: str = "ffmpeg",
    timeout_s: float = 120.0,
) -> np.ndarray:
    """Decode original audio and resample directly to target_sr mono float32."""
    mono = decode_audio_mono_float32(
        path=path,
        native_sr=native_sr,
        native_channels=native_channels,
        channel_policy=channel_policy,
        decoder_engine=decoder_engine,
        timeout_s=timeout_s,
    )
    return resample_with_consistent_passband(
        mono=mono,
        orig_sr=native_sr,
        target_sr=target_sr,
        quality=quality,
        passband_fraction=passband_fraction,
        apply_consistent_filter=apply_consistent_filter,
    )
