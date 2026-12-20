"""Phase 3/4: Fold-specific Stage 12 augmentation pool filtering and conservative transforms."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.registry.run_registry import sha256_json


@dataclass(frozen=True)
class SyntheticMixProvenance:
    """Required provenance record for any approved synthetic target/background mixture."""

    source_foreground_instance_id: str
    source_foreground_sha256: str
    source_background_instance_id: str
    source_background_sha256: str
    target_id: str
    crop_interval_s: tuple[float, float]
    relative_gain_db: float
    snr_db: float
    transform_chain: list[str]
    seed: int
    generated_artifact_sha256: str
    eval_label_basis: str = "synthetic_constructed"
    foreground_purity: str = "unverified"


def build_fold_augmentation_pool(
    aug_pool_df: pd.DataFrame,
    split_assignments_df: pd.DataFrame,
    held_out_fold: int,
    allow_validation_role_sources: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter Stage 12 augmentation pool strictly to fold-safe training groups.

    Master Plan Section 8.3:
    - Raw Stage 12 manifest is restricted to split_role == 'train', NOT development folds.
    - Join to split_assignments for development_fold and group IDs.
    - Exclude every source with development_fold == held_out_fold, locked_test, or excluded.
    - Assert zero overlap on split_group_id, hard_group_id, session_cluster_id against held-out fold.
    - Validation-role rows stay forbidden unless an explicit policy decision sets allow_validation_role_sources=True.
    """
    sa_cols = ["instance_id", "development_fold", "split_role", "formal_use_status", "split_group_id", "hard_group_id", "session_cluster_id"]
    sa_sub = split_assignments_df[sa_cols].rename(
        columns={
            "split_role": "_sa_split_role",
            "formal_use_status": "_sa_formal_use_status",
            "split_group_id": "_sa_split_group_id",
            "hard_group_id": "_sa_hard_group_id",
            "session_cluster_id": "_sa_session_cluster_id",
        }
    )
    joined = aug_pool_df.merge(sa_sub, on="instance_id", how="inner", validate="many_to_one")
    if len(joined) != len(aug_pool_df):
        raise AssertionError(
            f"Augmentation pool join to split_assignments dropped rows: {len(aug_pool_df)} -> {len(joined)}."
        )

    allowed_roles = {"train", "validation"} if allow_validation_role_sources else {"train"}
    filtered = joined[
        (joined["_sa_formal_use_status"] == "permitted")
        & (joined["_sa_split_role"].isin(allowed_roles))
        & (joined["development_fold"] != int(held_out_fold))
        & (joined["development_fold"] >= 0)
    ].copy()

    # Strict leakage assertions against held-out fold groups
    held = split_assignments_df[
        (split_assignments_df["development_fold"] == int(held_out_fold))
        | (split_assignments_df["split_role"].isin(["locked_test", "excluded"]))
    ]
    for pool_col, sa_col in (
        ("_sa_split_group_id", "split_group_id"),
        ("_sa_hard_group_id", "hard_group_id"),
        ("_sa_session_cluster_id", "session_cluster_id"),
    ):
        overlap = set(filtered[pool_col].astype(str)) & set(held[sa_col].astype(str))
        if overlap:
            raise AssertionError(
                f"Fold {held_out_fold} augmentation pool leakage on '{sa_col}': {len(overlap)} shared group(s)."
            )

    out_cols = [c for c in aug_pool_df.columns] + ["development_fold"]
    out_df = filtered[out_cols].sort_values(["pool_role", "target_id", "instance_id"]).reset_index(drop=True)
    pool_hash = sha256_json(
        {
            "held_out_fold": int(held_out_fold),
            "allow_validation_role_sources": bool(allow_validation_role_sources),
            "instance_ids": out_df["instance_id"].astype(str).tolist(),
            "pool_roles": out_df["pool_role"].astype(str).tolist(),
        }
    )
    meta = {
        "held_out_fold": int(held_out_fold),
        "raw_stage12_entries": len(aug_pool_df),
        "fold_safe_entries": len(out_df),
        "foreground_entries": int((out_df["pool_role"] == "foreground_target").sum()) if not out_df.empty else 0,
        "background_entries": int((out_df["pool_role"] != "foreground_target").sum()) if not out_df.empty else 0,
        "unique_split_groups": int(out_df["split_group_id"].nunique()) if not out_df.empty else 0,
        "allow_validation_role_sources": bool(allow_validation_role_sources),
        "pool_manifest_sha256": pool_hash,
    }
    return out_df, meta


def apply_conservative_gain(wave: np.ndarray, seed: int, gain_db_range: tuple[float, float] = (-6.0, 6.0)) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic identity-preserving gain jitter."""
    rng = np.random.default_rng(int(seed))
    gain_db = float(rng.uniform(gain_db_range[0], gain_db_range[1]))
    scale = float(10.0 ** (gain_db / 20.0))
    out = np.clip(np.asarray(wave, dtype=np.float32) * scale, -1.0, 1.0)
    return out, {"transform": "gain", "gain_db": round(gain_db, 4), "seed": int(seed)}


def apply_small_time_shift(wave: np.ndarray, sr_hz: int, seed: int, max_shift_ms: float = 250.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic bounded zero-padded/cropped shift (no wrap-around artifact)."""
    rng = np.random.default_rng(int(seed))
    max_smp = int(round(sr_hz * max_shift_ms / 1000.0))
    shift = int(rng.integers(-max_smp, max_smp + 1)) if max_smp > 0 else 0
    x = np.asarray(wave, dtype=np.float32)
    out = np.zeros_like(x)
    if shift == 0:
        out[:] = x
    elif shift > 0 and shift < x.size:
        out[shift:] = x[:-shift]
    elif shift < 0 and (-shift) < x.size:
        out[:shift] = x[-shift:]
    return out, {"transform": "time_shift", "shift_samples": shift, "shift_ms": round(1000.0 * shift / sr_hz, 2), "seed": int(seed)}


def apply_spec_augment(
    spec: np.ndarray,
    seed: int,
    max_freq_mask: int = 8,
    max_time_mask: int = 16,
    num_freq_masks: int = 1,
    num_time_masks: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministic feature-space SpecAugment on [n_mels, n_frames] training spectrograms."""
    rng = np.random.default_rng(int(seed))
    out = np.array(spec, dtype=np.float32, copy=True)
    n_mels, n_frames = out.shape
    fill_val = float(out.mean()) if out.size else 0.0
    freq_masks: list[tuple[int, int]] = []
    time_masks: list[tuple[int, int]] = []
    for _ in range(int(num_freq_masks)):
        fw = int(rng.integers(0, min(max_freq_mask, n_mels) + 1)) if n_mels > 0 else 0
        if fw > 0:
            f0 = int(rng.integers(0, max(1, n_mels - fw + 1)))
            out[f0 : f0 + fw, :] = fill_val
            freq_masks.append((f0, f0 + fw))
    for _ in range(int(num_time_masks)):
        tw = int(rng.integers(0, min(max_time_mask, n_frames) + 1)) if n_frames > 0 else 0
        if tw > 0:
            t0 = int(rng.integers(0, max(1, n_frames - tw + 1)))
            out[:, t0 : t0 + tw] = fill_val
            time_masks.append((t0, t0 + tw))
    return out, {"transform": "spec_augment", "freq_masks": freq_masks, "time_masks": time_masks, "seed": int(seed)}


def mix_with_provenance(
    foreground: np.ndarray,
    background: np.ndarray,
    fg_meta: dict[str, str],
    bg_meta: dict[str, str],
    target_id: str,
    crop_interval_s: tuple[float, float],
    snr_db: float,
    seed: int,
) -> tuple[np.ndarray, SyntheticMixProvenance]:
    """Mix training-only foreground & background waveforms with full synthetic provenance."""
    from biocase_training.registry.run_registry import sha256_bytes

    fg = np.asarray(foreground, dtype=np.float32)
    bg = np.asarray(background, dtype=np.float32)
    n = min(fg.size, bg.size)
    if n <= 0:
        raise ValueError("Empty waveform supplied to mix_with_provenance.")
    fg_c, bg_c = fg[:n], bg[:n]
    fg_rms = float(np.sqrt(np.mean(fg_c**2)))
    bg_rms = float(np.sqrt(np.mean(bg_c**2)))
    if bg_rms > 1e-8 and fg_rms > 1e-8:
        desired_bg_rms = fg_rms / (10.0 ** (float(snr_db) / 20.0))
        scale = desired_bg_rms / bg_rms
        mixed = np.clip(fg_c + bg_c * scale, -1.0, 1.0).astype(np.float32)
        rel_gain_db = float(20.0 * np.log10(max(scale, 1e-12)))
    else:
        mixed = np.clip(fg_c, -1.0, 1.0).astype(np.float32)
        rel_gain_db = 0.0
    prov = SyntheticMixProvenance(
        source_foreground_instance_id=fg_meta["instance_id"],
        source_foreground_sha256=fg_meta["sha256"],
        source_background_instance_id=bg_meta["instance_id"],
        source_background_sha256=bg_meta["sha256"],
        target_id=target_id,
        crop_interval_s=crop_interval_s,
        relative_gain_db=round(rel_gain_db, 4),
        snr_db=float(snr_db),
        transform_chain=["rms_snr_mix", "clip_pm1"],
        seed=int(seed),
        generated_artifact_sha256=sha256_bytes(mixed.tobytes()),
    )
    return mixed, prov
