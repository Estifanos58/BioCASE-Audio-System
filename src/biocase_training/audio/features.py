"""Deterministic log-Mel / MFE feature extraction and fingerprinted disk cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt, stft

from biocase_training.registry.run_registry import atomic_write_json, sha256_bytes, sha256_json


@dataclass(frozen=True)
class FeatureConfig:
    """Explicitly recorded acoustic feature parameters (Master Plan Section 5.6).

    Supported `feature_type` values:
    - `log_mel`: natural-log Mel power spectrogram (`ln(max(power_mel, eps))`).
    - `log_mel_db`: decibel-scaled Mel power spectrogram (`10 * log10(max(power_mel, eps))`).
    - `ei_mfe`: Edge-Impulse-style Mel Filterbank Energy frontend with optional 0.97 pre-emphasis,
      Hann window, magnitude/power spectrum, triangular Mel filterbank, and dB noise-floor clipping.
    """

    feature_type: str = "log_mel"  # "log_mel" | "log_mel_db" | "ei_mfe"
    sample_rate_hz: int = 32000
    channels: int = 1
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 320
    n_mels: int = 64
    f_min_hz: float = 100.0
    f_max_hz: float = 14000.0
    eps: float = 1e-6
    pre_emphasis: float = 0.0
    ei_noise_floor_db: float = -52.0
    common_bandwidth_hz: float | None = None  # opt-in waveform ablation
    dtype: str = "float32"

    def fingerprint(self) -> str:
        return sha256_json(asdict(self))[:16]


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(sr: int, n_fft: int, n_mels: int, f_min: float, f_max: float) -> np.ndarray:
    """Build deterministic Slaney-free triangular Mel filterbank matrix [n_mels, n_fft//2 + 1]."""
    f_max_eff = min(float(f_max), sr / 2.0)
    mels = np.linspace(_hz_to_mel(np.array(f_min)), _hz_to_mel(np.array(f_max_eff)), n_mels + 2)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        left = max(0, min(left, n_freqs - 1))
        center = max(left + 1, min(center, n_freqs - 1))
        right = max(center + 1, min(right, n_freqs))
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(center, min(right, n_freqs)):
            fb[m - 1, k] = (right - k) / max(1, right - center)
    return fb


def extract_features(wave: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Extract deterministic [n_mels, n_frames] spectrogram from mono waveform."""
    x = np.asarray(wave, dtype=np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"Expected non-empty 1D mono waveform, got shape {x.shape}.")
    if cfg.common_bandwidth_hz is not None:
        cutoff = float(cfg.common_bandwidth_hz)
        if not 0 < cutoff < cfg.sample_rate_hz / 2:
            raise ValueError("common_bandwidth_hz must lie below Nyquist and above zero.")
        sos = butter(6, cutoff, fs=cfg.sample_rate_hz, output="sos")
        x = sosfiltfilt(sos, x, padlen=min(3 * (2 * len(sos) + 1), len(x) - 1)).astype(np.float32)
    pre = float(cfg.pre_emphasis)
    if cfg.feature_type == "ei_mfe" and pre == 0.0:
        pre = 0.97
    if pre > 0.0 and x.size > 1:
        x = np.concatenate(([x[0]], x[1:] - pre * x[:-1])).astype(np.float32)

    _, _, zxx = stft(
        x,
        fs=cfg.sample_rate_hz,
        window="hann",
        nperseg=cfg.win_length,
        noverlap=max(0, cfg.win_length - cfg.hop_length),
        nfft=cfg.n_fft,
        boundary=None,
        padded=False,
    )
    mag = np.abs(zxx).astype(np.float32)
    power = (mag**2).astype(np.float32)
    fb = build_mel_filterbank(cfg.sample_rate_hz, cfg.n_fft, cfg.n_mels, cfg.f_min_hz, cfg.f_max_hz)
    if cfg.feature_type == "log_mel":
        mel = fb @ power
        out = np.log(np.maximum(mel, cfg.eps))
    elif cfg.feature_type == "log_mel_db":
        mel = fb @ power
        out = 10.0 * np.log10(np.maximum(mel, cfg.eps))
    elif cfg.feature_type == "ei_mfe":
        # Edge-Impulse-style MFE: pre-emphasized magnitude spectrum -> triangular Mel filterbank ->
        # log-energy in dB clipped at noise floor, normalized to [0, 1] over [-floor_db, 0].
        mel = fb @ mag
        energy_db = 20.0 * np.log10(np.maximum(mel, cfg.eps))
        floor_db = float(cfg.ei_noise_floor_db)
        clipped = np.clip(energy_db, floor_db, 0.0)
        out = (clipped - floor_db) / max(1e-6, -floor_db)
    else:
        raise ValueError(
            f"Unsupported feature_type: {cfg.feature_type!r} (expected 'log_mel', 'log_mel_db', or 'ei_mfe'; "
            "note: ambiguous 'mfe' alias was removed)."
        )
    return out.astype(np.dtype(cfg.dtype), copy=False)


def compute_window_signature(
    window_ids: tuple[str, ...] | list[str],
    starts_s: tuple[float, ...] | list[float],
    ends_s: tuple[float, ...] | list[float],
) -> str:
    """Deterministic SHA-256 fingerprint over exact ordered window IDs and start/end timestamps."""
    if not (len(window_ids) == len(starts_s) == len(ends_s)) or len(window_ids) == 0:
        raise ValueError(
            f"Window signature requires non-empty equal-length sequences "
            f"(got ids={len(window_ids)}, starts={len(starts_s)}, ends={len(ends_s)})."
        )
    entries = [
        {"window_id": str(w), "start_s": round(float(s), 6), "end_s": round(float(e), 6)}
        for w, s, e in zip(window_ids, starts_s, ends_s)
    ]
    return sha256_json(entries)[:24]


class FingerprintedFeatureCache:
    """Cache invalidated automatically whenever audio, checkpoint, preprocess, or window IDs/timestamps change."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_key(
        instance_id: str,
        audio_sha256: str,
        checkpoint_sha256: str,
        preprocessing_fingerprint: str,
        window_signature: str = "",
    ) -> str:
        raw = f"{instance_id}|{audio_sha256}|{checkpoint_sha256}|{preprocessing_fingerprint}|{window_signature}".encode(
            "utf-8"
        )
        return sha256_bytes(raw)[:24]

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.npy", self.cache_dir / f"{key}.meta.json"

    def get(
        self,
        instance_id: str,
        audio_sha256: str,
        checkpoint_sha256: str,
        preprocessing_fingerprint: str,
        window_signature: str = "",
        mmap_mode: str | None = None,
    ) -> np.ndarray | None:
        key = self.compute_key(
            instance_id, audio_sha256, checkpoint_sha256, preprocessing_fingerprint, window_signature=window_signature
        )
        arr_p, meta_p = self._paths(key)
        if not arr_p.exists() or not meta_p.exists():
            return None
        import json

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            meta.get("audio_sha256") != audio_sha256
            or meta.get("checkpoint_sha256") != checkpoint_sha256
            or meta.get("preprocessing_fingerprint") != preprocessing_fingerprint
            or meta.get("window_signature", "") != window_signature
        ):
            return None
        return np.load(arr_p, allow_pickle=False, mmap_mode=mmap_mode)

    def put(
        self,
        instance_id: str,
        audio_sha256: str,
        checkpoint_sha256: str,
        preprocessing_fingerprint: str,
        array: np.ndarray,
        window_signature: str = "",
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        key = self.compute_key(
            instance_id, audio_sha256, checkpoint_sha256, preprocessing_fingerprint, window_signature=window_signature
        )
        arr_p, meta_p = self._paths(key)
        tmp_p = arr_p.with_suffix(".tmp.npy")
        np.save(tmp_p, np.asarray(array), allow_pickle=False)
        tmp_p.replace(arr_p)
        meta = {
            "cache_key": key,
            "instance_id": instance_id,
            "audio_sha256": audio_sha256,
            "checkpoint_sha256": checkpoint_sha256,
            "preprocessing_fingerprint": preprocessing_fingerprint,
            "window_signature": window_signature,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            **(extra_meta or {}),
        }
        atomic_write_json(meta_p, meta)
        return arr_p
