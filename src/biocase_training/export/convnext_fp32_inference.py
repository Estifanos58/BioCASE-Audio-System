"""Standalone unquantized FP32 inference wrapper for BioCASE v2.2.0 ConvNeXt-Small + Attention-MIL.

Zero dependency on private training directories. Matches exact v2.2.0 training preprocessing:
- Sample rate: 32,000 Hz mono
- Window length: 3.0 s (n_fft=1024, hop_length=320, n_mels=128, fmin=100 Hz, fmax=14000 Hz)
- Channels: 3 ([normalized log-mel, delta, delta-delta])
- Targets: ("red_billed_quelea", "village_weaver", "common_bulbul")
- Frozen XC-only thresholds: {"red_billed_quelea": 0.48, "village_weaver": 0.545, "common_bulbul": 0.58}
- Precision: strict unquantized FP32 (torch.float32)
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

TARGETS: tuple[str, ...] = ("red_billed_quelea", "village_weaver", "common_bulbul")
FROZEN_XC_THRESHOLDS: dict[str, float] = {
    "red_billed_quelea": 0.48,
    "village_weaver": 0.545,
    "common_bulbul": 0.58,
}
BACKBONE_NAME = "convnext_small.fb_in22k_ft_in1k"
SAMPLE_RATE_HZ = 32000
WINDOW_LENGTH_S = 3.0
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 320
F_MIN_HZ = 100.0
F_MAX_HZ = 14000.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_convnext_attn_mil_fp32(
    backbone: str = BACKBONE_NAME,
    num_targets: int = len(TARGETS),
    dropout: float = 0.3,
    pretrained: bool = False,
) -> Any:
    """Construct the exact FP32 ConvNeXt-Small + gated attention-MIL architecture used in EXP-05b."""
    import timm
    import torch
    import torch.nn as nn

    class _TimmAttnMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = timm.create_model(
                backbone, pretrained=pretrained, in_chans=3, num_classes=0, global_pool="avg"
            )
            dim = int(self.encoder.num_features)
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(dim, num_targets)

        def forward_windows(self, x: torch.Tensor) -> torch.Tensor:
            b, n, c, h, w = x.shape
            return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

        def forward(
            self, x: torch.Tensor, valid_mask: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            weights = torch.softmax(raw_a, dim=1)
            pooled = (emb * weights.unsqueeze(-1)).sum(dim=1)
            logits = self.head(self.drop(pooled))
            return logits, weights

    return _TimmAttnMIL().float()


def assert_strict_fp32(model: Any) -> dict[str, Any]:
    """Verify every floating-point parameter and buffer is strictly torch.float32."""
    import torch

    bad = []
    n_params = 0
    for name, p in model.named_parameters():
        n_params += p.numel()
        if p.is_floating_point() and p.dtype != torch.float32:
            bad.append((name, str(p.dtype)))
    for name, b in model.named_buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            bad.append((name, str(b.dtype)))
    if bad:
        raise ValueError(f"Non-FP32 tensors detected: {bad[:5]}")
    return {"precision": "FP32", "total_parameters": int(n_params), "fp32_bytes": int(n_params * 4)}


def extract_mel_3ch(
    wave: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
    n_mels: int = N_MELS,
    win_s: float = WINDOW_LENGTH_S,
) -> np.ndarray:
    """Extract normalized 3-channel [log_mel, delta, delta-delta] matching v2.2.0 training."""
    import librosa

    if int(sr) != SAMPLE_RATE_HZ:
        raise ValueError(f"Expected sample_rate={SAMPLE_RATE_HZ} Hz, got {sr} Hz.")
    arr = np.asarray(wave, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    target_len = int(round(sr * win_s))
    if len(arr) < target_len:
        reps = int(math.ceil(target_len / max(1, len(arr))))
        arr = np.tile(arr, reps)[:target_len]
    mel = librosa.feature.melspectrogram(
        y=arr,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=n_mels,
        fmin=F_MIN_HZ,
        fmax=F_MAX_HZ,
    )
    log_m = librosa.power_to_db(mel + 1e-10, ref=np.max).astype(np.float32)
    log_m = (log_m - log_m.mean()) / (log_m.std() + 1e-6)
    d1 = librosa.feature.delta(log_m, order=1).astype(np.float32)
    d2 = librosa.feature.delta(log_m, order=2).astype(np.float32)
    return np.stack([log_m, d1, d2], axis=0)


def build_spectrogram_bag(
    wave: np.ndarray,
    sr: int = SAMPLE_RATE_HZ,
    max_windows: int = 6,
) -> np.ndarray:
    """Slice a mono waveform into up to `max_windows` 3.0 s windows of shape [N, 3, 128, 301]."""
    arr = np.asarray(wave, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    win_len = int(round(sr * WINDOW_LENGTH_S))
    if len(arr) <= win_len:
        return np.expand_dims(extract_mel_3ch(arr, sr), axis=0)
    num_w = min(max_windows, max(2, int(math.ceil(len(arr) / win_len))))
    starts = np.linspace(0, len(arr) - win_len, num=num_w, dtype=int)
    return np.stack([extract_mel_3ch(arr[s : s + win_len], sr) for s in starts], axis=0)


class BioCASEConvNeXtFP32Detector:
    """Verified FP32 inference wrapper supporting a single checkpoint or multi-fold ensemble."""

    def __init__(
        self,
        checkpoint_paths: list[Path],
        expected_sha256: dict[str, str] | None = None,
        thresholds: dict[str, float] | None = None,
        device: str = "cpu",
    ) -> None:
        import torch

        if not checkpoint_paths:
            raise ValueError("At least one FP32 checkpoint path is required.")
        self.device = torch.device(device)
        self.thresholds = dict(thresholds or FROZEN_XC_THRESHOLDS)
        self.models: list[Any] = []
        self.fp32_info: dict[str, Any] = {}
        for cp in checkpoint_paths:
            cp = Path(cp)
            if not cp.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {cp}")
            if expected_sha256 and cp.name in expected_sha256:
                actual = _sha256_file(cp)
                if actual != expected_sha256[cp.name]:
                    raise ValueError(
                        f"Checkpoint SHA-256 mismatch for {cp.name}: expected={expected_sha256[cp.name]}, actual={actual}"
                    )
            model = build_convnext_attn_mil_fp32(pretrained=False)
            state = torch.load(cp, map_location=self.device, weights_only=True)
            model.load_state_dict(state, strict=True)
            model = model.to(device=self.device, dtype=torch.float32).eval()
            self.fp32_info = assert_strict_fp32(model)
            self.models.append(model)

    def predict_waveform(self, wave: np.ndarray, sr: int = SAMPLE_RATE_HZ, max_windows: int = 6) -> dict[str, Any]:
        import torch

        bag = build_spectrogram_bag(wave, sr=sr, max_windows=max_windows)
        x_t = torch.from_numpy(bag.astype(np.float32, copy=True)).unsqueeze(0).to(self.device)
        probs_list: list[np.ndarray] = []
        with torch.no_grad():
            for model in self.models:
                logits, _ = model(x_t)
                p = torch.sigmoid(logits).squeeze(0).cpu().numpy().astype(np.float64)
                if not np.all(np.isfinite(p)) or bool(((p < 0.0) | (p > 1.0)).any()):
                    raise ValueError(f"Invalid probability output: {p}")
                probs_list.append(p)
        mean_p = np.mean(np.stack(probs_list, axis=0), axis=0)
        return {
            "probabilities": {tid: round(float(mean_p[i]), 6) for i, tid in enumerate(TARGETS)},
            "detections": {tid: bool(float(mean_p[i]) >= self.thresholds[tid]) for i, tid in enumerate(TARGETS)},
            "thresholds": dict(self.thresholds),
            "n_windows": int(bag.shape[0]),
            "n_ensemble_models": len(self.models),
            "precision": "FP32",
        }
