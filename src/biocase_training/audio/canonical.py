"""Read-only canonical WAV audio loader with SHA-256 verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from biocase_training.registry.run_registry import sha256_file


def load_canonical_audio(
    release_root: Path,
    relative_path: str,
    expected_sr_hz: int,
    expected_sha256: str | None = None,
) -> tuple[np.ndarray, int]:
    """Load a Dataset v1 canonical mono PCM WAV strictly read-only and verify integrity."""
    if not relative_path:
        raise ValueError("Empty canonical_audio relative_path (recording skipped by Stage 7).")
    root = release_root.resolve()
    full_p = (root / Path(relative_path)).resolve()
    try:
        full_p.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Canonical audio path escapes release root: {relative_path}") from exc
    if not full_p.exists():
        raise FileNotFoundError(f"Canonical audio file missing: {full_p}")
    if expected_sha256:
        actual = sha256_file(full_p)
        if actual != expected_sha256:
            raise AssertionError(
                f"Canonical audio SHA-256 mismatch for '{relative_path}': expected={expected_sha256}, actual={actual}"
            )
    wave, sr = sf.read(str(full_p), dtype="float32", always_2d=False)
    if int(sr) != int(expected_sr_hz):
        raise ValueError(f"Unexpected sample rate {sr} Hz for '{relative_path}'; expected {expected_sr_hz} Hz.")
    if wave.ndim != 1:
        raise ValueError(f"Expected mono canonical audio for '{relative_path}', got shape {wave.shape}.")
    return np.asarray(wave, dtype=np.float32), int(sr)
