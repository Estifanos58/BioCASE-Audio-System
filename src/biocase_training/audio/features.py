"""Deterministic log-Mel / MFE feature extraction and fingerprinted disk cache."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import stft

from biocase_training.registry.run_registry import atomic_write_json, sha256_bytes, sha256_json


@dataclass(frozen=True)
class FeatureConfig:
    """Explicitly recorded acoustic feature parameters (Master Plan Section 5.6)."""

    feature_type: str = "log_mel"  # "log_mel" | "mfe"
    sample_rate_hz: int = 32000
    channels: int = 1
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 320
    n_mels: int = 64
    f_min_hz: float = 100.0
    f_max_hz: float = 14000.0
    eps: float = 1e-6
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
    """Extract deterministic [n_mels, n_frames] log-Mel or MFE spectrogram from mono waveform."""
    x = np.asarray(wave, dtype=np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"Expected non-empty 1D mono waveform, got shape {x.shape}.")
    _, _, zxx = stft(
        x,
        fs=cfg.sample_rate_hz,
        nperseg=cfg.win_length,
        noverlap=max(0, cfg.win_length - cfg.hop_length),
        nfft=cfg.n_fft,
        boundary=None,
        padded=False,
    )
    power = (np.abs(zxx) ** 2).astype(np.float32)
    fb = build_mel_filterbank(cfg.sample_rate_hz, cfg.n_fft, cfg.n_mels, cfg.f_min_hz, cfg.f_max_hz)
    mel = fb @ power
    if cfg.feature_type == "log_mel":
        out = np.log(np.maximum(mel, cfg.eps))
    elif cfg.feature_type == "mfe":
        out = np.log10(np.maximum(mel, cfg.eps)) * 10.0
    else:
        raise ValueError(f"Unsupported feature_type: {cfg.feature_type}")
    return out.astype(np.dtype(cfg.dtype), copy=False)


class FingerprintedFeatureCache:
    """Cache invalidated automatically whenever audio hash, model checkpoint hash, or preprocess hash changes."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_key(
        instance_id: str,
        audio_sha256: str,
        checkpoint_sha256: str,
        preprocessing_fingerprint: str,
    ) -> str:
        raw = f"{instance_id}|{audio_sha256}|{checkpoint_sha256}|{preprocessing_fingerprint}".encode("utf-8")
        return sha256_bytes(raw)[:24]

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.cache_dir / f"{key}.npy", self.cache_dir / f"{key}.meta.json"

    def get(
        self,
        instance_id: str,
        audio_sha256: str,
        checkpoint_sha256: str,
        preprocessing_fingerprint: str,
    ) -> np.ndarray | None:
        key = self.compute_key(instance_id, audio_sha256, checkpoint_sha256, preprocessing_fingerprint)
        arr_p, meta_p = self._paths(key)
        if not arr_p.exists() or not meta_p.exists():
            return None
        import json

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if (
            meta.get("audio_sha256") != audio_sha256
            or meta.get("checkpoint_sha256") != checkpoint_sha256
            or meta.get("preprocessing_fingerprint") != preprocessing_fingerprint
        ):
            return None
        return np.load(arr_p, allow_pickle=False)

    def put(
        self,
        instance_id: str,
        audio_sha256: str,
        checkpoint_sha256: str,
        preprocessing_fingerprint: str,
        array: np.ndarray,
        extra_meta: dict[str, Any] | None = None,
    ) -> Path:
        key = self.compute_key(instance_id, audio_sha256, checkpoint_sha256, preprocessing_fingerprint)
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
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            **(extra_meta or {}),
        }
        atomic_write_json(meta_p, meta)
        return arr_p
