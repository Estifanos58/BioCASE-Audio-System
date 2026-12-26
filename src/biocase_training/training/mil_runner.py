"""Phase 4: Complete PyTorch MIL training, checkpoint/resume, validation, and sensitivity reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from biocase_training.audio.features import extract_features
from biocase_training.augmentation.fold_pool import (
    apply_conservative_gain,
    apply_small_time_shift,
    apply_spec_augment,
)
from biocase_training.evaluation.confounding_eval import (
    evaluate_xc_primary_and_cross_source,
    make_xc_primary_headline_summary,
)
from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_cohort_metrics,
    cross_target_diagnostics,
    compute_nested_oof_threshold_metrics,
    evaluate_full_and_candidate_clean,
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
)
from biocase_training.labels.policy import DEFAULT_TARGETS, PolicyBlockedError, TrainingLabelPolicy, derive_training_masks
from biocase_training.losses.masked_bce import masked_bce_with_logits_torch, validate_supervised_fold_support
from biocase_training.mil.pooling import compute_pooling_diagnostics
from biocase_training.registry.run_registry import (
    atomic_write_json,
    atomic_write_text,
    get_training_code_fingerprint,
    sha256_file,
    sha256_json,
)
from biocase_training.training.trainer import deterministic_group_epoch_order, load_torch_checkpoint, save_torch_checkpoint


@dataclass(frozen=True)
class AugmentationConfig:
    """Explicit training-only waveform + feature augmentation configuration."""

    training_only: bool = True
    fold_specific_filtering_required: bool = True
    allow_validation_role_sources: bool = False
    synthetic_mixing_enabled: bool = False
    gain_db_range: tuple[float, float] = (0.0, 0.0)
    max_time_shift_ms: float = 0.0
    spec_augment_enabled: bool = False
    max_freq_mask: int = 8
    max_time_mask: int = 16
    num_freq_masks: int = 1
    num_time_masks: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "training_only": bool(self.training_only),
            "fold_specific_filtering_required": bool(self.fold_specific_filtering_required),
            "allow_validation_role_sources": bool(self.allow_validation_role_sources),
            "synthetic_mixing_enabled": bool(self.synthetic_mixing_enabled),
            "gain_db_range": [float(self.gain_db_range[0]), float(self.gain_db_range[1])],
            "max_time_shift_ms": float(self.max_time_shift_ms),
            "spec_augment_enabled": bool(self.spec_augment_enabled),
            "max_freq_mask": int(self.max_freq_mask),
            "max_time_mask": int(self.max_time_mask),
            "num_freq_masks": int(self.num_freq_masks),
            "num_time_masks": int(self.num_time_masks),
        }

    @property
    def has_waveform_transforms(self) -> bool:
        lo, hi = float(self.gain_db_range[0]), float(self.gain_db_range[1])
        return (lo != 0.0 or hi != 0.0) or float(self.max_time_shift_ms) > 0.0


class TrainingPausedForTimeBudget(RuntimeError):
    """Raised cleanly at an epoch boundary after saving an atomic checkpoint."""

    def __init__(self, message: str, *, fold: int, epoch: int, seed: int) -> None:
        super().__init__(message)
        self.fold = int(fold)
        self.epoch = int(epoch)
        self.seed = int(seed)


@dataclass(frozen=True)
class BagTensorSample:
    """In-memory single-recording bag tensor record for training/validation."""

    instance_id: str
    split_group_id: str
    hard_group_id: str
    session_cluster_id: str
    split_role: str
    development_fold: int
    source_cohort: str
    features: np.ndarray  # [N_windows, D] for embedding MIL OR [N_windows, n_mels, n_frames] for CRNN/DS-CNN
    y: np.ndarray  # [C] float32 (NaN allowed for unknown when mask==0)
    mask: np.ndarray  # [C] float32 (0 or 1)
    weights: np.ndarray  # [C] float32
    decoded_duration_s: float = 0.0
    possible_overlap_cross_split: bool = False
    teacher_soft_targets: np.ndarray | None = None  # [N_windows, C] optional OOF teacher probs
    teacher_alignment_mask: np.ndarray | None = None  # [N_windows] optional 0/1 mask
    window_ids: tuple[str, ...] = ()
    window_starts_s: tuple[float, ...] = ()
    window_ends_s: tuple[float, ...] = ()
    raw_windows: np.ndarray | None = None  # optional [N_windows, N_samples] for train-only waveform aug
    sample_rate_hz: int | None = None
    feature_cfg_for_aug: Any | None = None
    release_root: Path | None = None
    audio_relative_path: str | None = None
    audio_sha256: str | None = None
    lazy_raw_waveforms: bool = False
    overlay_group_id: str | None = None
    overlay_development_fold: int | None = None
    rw_stream_key: str | None = None
    v1_split_group_id: str | None = None
    v1_development_fold: int | None = None
    eval_y: np.ndarray | None = None  # optional cross-source eval labels (defaults to y)
    eval_mask: np.ndarray | None = None  # optional cross-source eval mask (defaults to mask)


def _sample_group_id(b: BagTensorSample, group_key: str) -> str:
    if group_key == "overlay_group_id":
        if not b.overlay_group_id:
            raise ValueError(f"BagTensorSample '{b.instance_id}' is missing required 'overlay_group_id'.")
        return str(b.overlay_group_id)
    return str(b.split_group_id)


def _sample_fold(b: BagTensorSample, fold_col: str) -> int:
    if fold_col == "overlay_development_fold":
        if b.overlay_development_fold is None:
            raise ValueError(f"BagTensorSample '{b.instance_id}' is missing required 'overlay_development_fold'.")
        return int(b.overlay_development_fold)
    return int(b.development_fold)


@dataclass(frozen=True)
class MILTrainConfig:
    """Hyperparameters for reproducible recording-level MIL training."""

    experiment_id: str = "mil_experiment"
    model_family: str = "task_trained_mil"
    pooling_mode: str = "mean"
    epochs: int = 5
    batch_size_bags: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 202604
    spec_augment_train_only: bool = False
    augmentation_config: AugmentationConfig | None = None
    balancing_strategy: str = "none"  # "none" | "inverse_frequency"
    threshold_method: str = "max_f1"  # "max_f1" | "youden_j"
    kd_weight: float = 0.0
    kd_temperature: float = 2.0
    bootstrap_replicates: int = 200
    target_ids: tuple[str, ...] = DEFAULT_TARGETS
    checkpoint_selection_mode: str = "fixed_epoch"  # "fixed_epoch" | "inner_group_val" (NEVER outer val!)
    inner_val_fraction: float = 0.2
    dataset_release_id: str | None = None
    dataset_manifest_sha256: str | None = None
    dataset_schema_version: str | None = None
    split_fold_protocol: str | None = None
    policy_versions_and_hashes: dict[str, Any] = field(default_factory=dict)
    preprocessing_config: dict[str, Any] = field(default_factory=dict)
    model_config: dict[str, Any] = field(default_factory=dict)
    source_teacher_oof_sha256: str | None = None
    training_windows_per_bag: int | None = None
    device: str = "auto"
    grouping_overlay_version: str | None = None
    overlay_manifest_sha256: str | None = None
    group_key: str = "split_group_id"
    fold_col: str = "development_fold"
    primary_metric: str = "macro_average_precision"
    threshold_source: str | None = None
    eval_window_chunk_size: int = 64
    time_budget_deadline: float | None = None  # monotonic deadline; never hashed into resume_config_hash
    extra: dict[str, Any] = field(default_factory=dict)


def resolve_training_device(requested: str = "auto") -> Any:
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA explicitly requested but unavailable.")
    return device


def _batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    return {k: (v.pin_memory() if device.type == "cuda" else v).to(device, non_blocking=device.type == "cuda")
            for k, v in batch.items()}


def sample_training_windows(b: BagTensorSample, count: int | None, seed: int, epoch: int) -> BagTensorSample:
    """Draw one window per temporal stratum with a recording-specific epoch seed."""
    import hashlib
    n = len(b.features)
    if count is None or n <= count:
        return b
    if count < 1:
        raise ValueError("training window count must be positive")
    digest = hashlib.sha256(f"{seed}:{epoch}:{b.instance_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    edges = np.linspace(0, n, count + 1, dtype=int)
    idx = np.array([rng.integers(edges[i], edges[i + 1]) for i in range(count)])
    def subset(value: Any) -> Any:
        return None if value is None else value[idx]
    def metadata(value: tuple) -> tuple:
        return tuple(value[i] for i in idx) if value else ()
    return replace(b, features=b.features[idx], raw_windows=subset(b.raw_windows),
                   teacher_soft_targets=subset(b.teacher_soft_targets),
                   teacher_alignment_mask=subset(b.teacher_alignment_mask),
                   window_ids=metadata(b.window_ids), window_starts_s=metadata(b.window_starts_s),
                   window_ends_s=metadata(b.window_ends_s))


def validate_baseline_before_training(samples: list[BagTensorSample], cfg: MILTrainConfig,
                                      baseline: pd.DataFrame | None, audit: dict | None) -> None:
    if baseline is None:
        if audit is not None:
            raise ValueError("Baseline audit supplied without predictions.")
        return
    if not samples:
        raise ValueError("Cannot validate baseline before training: evaluation sample list is empty.")
    assert_locked_test_excluded(pd.Series([b.split_role for b in samples]), "validate_baseline_before_training")
    cohort_counts: dict[str, int] = {}
    rows = []
    for b in samples:
        cohort = str(b.source_cohort)
        cohort_counts[cohort] = cohort_counts.get(cohort, 0) + 1
        gid = _sample_group_id(b, cfg.group_key)
        fld = _sample_fold(b, cfg.fold_col)
        ev_y = b.eval_y if b.eval_y is not None else b.y
        ev_m = b.eval_mask if b.eval_mask is not None else b.mask
        for c, tid in enumerate(cfg.target_ids):
            if float(ev_m[c]) > 0.0:
                if not np.isfinite(float(ev_y[c])) or int(ev_y[c]) not in (0, 1):
                    raise ValueError(
                        f"Invalid evaluation label y={ev_y[c]!r} for instance '{b.instance_id}' target '{tid}'."
                    )
                rec = {
                    "instance_id": b.instance_id,
                    "target_id": tid,
                    "split_group_id": gid,
                    "development_fold": fld,
                    "split_role": b.split_role,
                    "source_cohort": cohort,
                    "y": int(ev_y[c]),
                }
                if cfg.group_key == "overlay_group_id":
                    rec["overlay_group_id"] = gid
                if cfg.fold_col == "overlay_development_fold":
                    rec["overlay_development_fold"] = fld
                rows.append(rec)
    if not rows:
        raise ValueError(
            "Cannot validate baseline before training: zero evaluation rows have eval_mask > 0 "
            f"(sample_cohorts={cohort_counts})."
        )
    eval_df = pd.DataFrame(rows)
    baseline_id = str((audit or {}).get("baseline_id") or "")
    cohort_scope = str((audit or {}).get("cohort_scope") or "")
    if baseline_id.startswith("within_xc_") or cohort_scope == "xeno-canto":
        xc_eval = eval_df[eval_df["source_cohort"].astype(str) == "xeno-canto"]
        if xc_eval.empty:
            raise ValueError(
                f"Pre-training check failed for XC-only baseline '{baseline_id}': "
                f"zero xeno-canto evaluation rows found (sample_cohorts={cohort_counts}, "
                f"eval_cohorts={eval_df['source_cohort'].astype(str).value_counts().to_dict()})."
            )
        missing_targets = sorted(set(DEFAULT_TARGETS) - set(xc_eval["target_id"].astype(str)))
        if missing_targets:
            raise ValueError(
                f"Pre-training check failed for XC-only baseline '{baseline_id}': "
                f"missing xeno-canto target(s) {missing_targets}."
            )
        expected_folds = set(pd.to_numeric(baseline["development_fold"], errors="coerce").dropna().astype(int).unique())
        actual_folds = set(xc_eval["development_fold"].astype(int).unique())
        if expected_folds and not expected_folds.issubset(actual_folds):
            raise ValueError(
                f"Pre-training check failed for XC-only baseline '{baseline_id}': "
                f"missing xeno-canto fold(s) {sorted(expected_folds - actual_folds)}."
            )
    validate_baseline_oof_against_eval(
        eval_df,
        baseline,
        audit,
        cfg.dataset_manifest_sha256,
        cfg.dataset_release_id,
        cfg.dataset_schema_version,
        dict(cfg.policy_versions_and_hashes),
        expected_overlay_manifest_sha256=cfg.overlay_manifest_sha256,
        expected_grouping_overlay_version=cfg.grouping_overlay_version,
    )


def _load_lazy_waveform_windows(b: BagTensorSample) -> np.ndarray | None:
    """Decode only the selected window segments from canonical PCM WAV via soundfile seeking."""
    if not (b.lazy_raw_waveforms and b.release_root is not None and b.audio_relative_path and b.sample_rate_hz):
        return None
    if not (b.window_starts_s and b.window_ends_s and len(b.window_starts_s) == len(b.window_ends_s)):
        return None
    import soundfile as sf

    root = Path(b.release_root).resolve()
    audio_path = (root / str(b.audio_relative_path)).resolve()
    if root not in audio_path.parents or not audio_path.is_file():
        raise ValueError(f"Lazy audio path escapes root or is missing: {b.audio_relative_path}")
    segs: list[np.ndarray] = []
    with sf.SoundFile(str(audio_path), mode="r") as handle:
        sr = int(handle.samplerate)
        if sr != int(b.sample_rate_hz):
            raise ValueError(f"Expected sample rate {b.sample_rate_hz} Hz for {b.audio_relative_path}, got {sr} Hz.")
        for s_s, e_s in zip(b.window_starts_s, b.window_ends_s):
            start_idx = int(round(float(s_s) * sr))
            end_idx = int(round(float(e_s) * sr))
            frames = max(0, end_idx - start_idx)
            handle.seek(start_idx)
            seg = handle.read(frames, dtype="float32", always_2d=False)
            if seg.ndim > 1:
                seg = seg.mean(axis=1)
            segs.append(np.asarray(seg, dtype=np.float32))
    return np.stack(segs, axis=0)


def _collate_bags(
    batch: list[BagTensorSample],
    apply_spec_aug: bool,
    rng_seed: int,
    aug_cfg: AugmentationConfig | None = None,
) -> dict[str, Any]:
    import torch

    max_n = max(int(b.features.shape[0]) for b in batch)
    feat_shape = batch[0].features.shape[1:]
    c = batch[0].y.shape[0]
    bs = len(batch)

    x_arr = np.zeros((bs, max_n, *feat_shape), dtype=np.float32)
    valid_arr = np.zeros((bs, max_n), dtype=bool)
    y_arr = np.zeros((bs, c), dtype=np.float32)
    m_arr = np.zeros((bs, c), dtype=np.float32)
    w_arr = np.zeros((bs, c), dtype=np.float32)
    has_kd = all(b.teacher_soft_targets is not None and b.teacher_alignment_mask is not None for b in batch)
    kd_q = np.zeros((bs, max_n, c), dtype=np.float32) if has_kd else None
    kd_m = np.zeros((bs, max_n), dtype=np.float32) if has_kd else None

    do_wave_aug = bool(
        aug_cfg is not None and aug_cfg.training_only and aug_cfg.has_waveform_transforms
    )
    do_spec_aug = bool(
        apply_spec_aug or (aug_cfg is not None and aug_cfg.training_only and aug_cfg.spec_augment_enabled)
    )

    for i, b in enumerate(batch):
        n = int(b.features.shape[0])
        feats = b.features
        if (
            do_wave_aug
            and aug_cfg is not None
            and feats.ndim == 3
            and b.sample_rate_hz is not None
            and b.feature_cfg_for_aug is not None
        ):
            raw_wins = b.raw_windows if b.raw_windows is not None else _load_lazy_waveform_windows(b)
            if raw_wins is not None:
                wave_specs = []
                for j in range(n):
                    wj = raw_wins[j]
                    if aug_cfg.gain_db_range != (0.0, 0.0):
                        wj, _ = apply_conservative_gain(wj, seed=rng_seed + i * 53 + j * 7, gain_db_range=aug_cfg.gain_db_range)
                    if float(aug_cfg.max_time_shift_ms) > 0.0:
                        wj, _ = apply_small_time_shift(wj, int(b.sample_rate_hz), seed=rng_seed + i * 71 + j * 11, max_shift_ms=float(aug_cfg.max_time_shift_ms))
                    wave_specs.append(extract_features(wj, b.feature_cfg_for_aug))
                feats = np.stack(wave_specs, axis=0)
        if do_spec_aug and feats.ndim == 3:
            aug_f = []
            mf = aug_cfg.max_freq_mask if aug_cfg is not None else 8
            mt = aug_cfg.max_time_mask if aug_cfg is not None else 16
            nf = aug_cfg.num_freq_masks if aug_cfg is not None else 1
            nt = aug_cfg.num_time_masks if aug_cfg is not None else 1
            for j in range(n):
                sp, _ = apply_spec_augment(
                    feats[j],
                    seed=rng_seed + i * 31 + j,
                    max_freq_mask=mf,
                    max_time_mask=mt,
                    num_freq_masks=nf,
                    num_time_masks=nt,
                )
                aug_f.append(sp)
            feats = np.stack(aug_f, axis=0)
        x_arr[i, :n] = feats
        valid_arr[i, :n] = True
        y_arr[i] = np.where(b.mask > 0.0, b.y, 0.0)
        m_arr[i] = b.mask
        w_arr[i] = b.weights
        if has_kd and kd_q is not None and kd_m is not None:
            kd_q[i, :n] = np.asarray(b.teacher_soft_targets, dtype=np.float32)
            kd_m[i, :n] = np.asarray(b.teacher_alignment_mask, dtype=np.float32)

    out = {
        "x": torch.from_numpy(x_arr),
        "valid_mask": torch.from_numpy(valid_arr),
        "y": torch.from_numpy(y_arr),
        "mask": torch.from_numpy(m_arr),
        "weights": torch.from_numpy(w_arr),
    }
    if kd_q is not None and kd_m is not None:
        out["kd_targets"] = torch.from_numpy(kd_q)
        out["kd_mask"] = torch.from_numpy(kd_m)
    return out


def _fn_accepts_valid_mask(fn: Any) -> bool:
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "valid_mask" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _compute_window_logits_if_supported(
    model: Any,
    x: Any,
    valid_mask: Any | None = None,
) -> Any | None:
    """Compute genuine per-window logits [B, N, C] if the model exposes them; otherwise return None."""
    if hasattr(model, "forward_window_logits"):
        fn = model.forward_window_logits
        if valid_mask is not None and _fn_accepts_valid_mask(fn):
            return fn(x, valid_mask=valid_mask)
        return fn(x)
    if hasattr(model, "forward_windows") and hasattr(model, "mil_head"):
        fw = model.forward_windows
        if valid_mask is not None and _fn_accepts_valid_mask(fw):
            emb = fw(x, valid_mask=valid_mask)
        else:
            emb = fw(x)
        logits = model.mil_head.classifier(emb)
        if valid_mask is not None:
            mask = valid_mask.to(device=logits.device, dtype=bool).unsqueeze(-1)
            logits = logits.masked_fill(~mask, 0.0)
        return logits
    if hasattr(model, "classifier") and x.ndim == 3:
        logits = model.classifier(x)
        if valid_mask is not None:
            mask = valid_mask.to(device=logits.device, dtype=bool).unsqueeze(-1)
            logits = logits.masked_fill(~mask, 0.0)
        return logits
    return None


def _predict_bags_chunked_mean(
    model: Any,
    samples: list[BagTensorSample],
    window_chunk_size: int,
    device: Any,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray | None]]:
    """Bounded, exact mean-MIL evaluation: accumulate per-window logits, average logits, then sigmoid."""
    import torch

    chunk = max(1, int(window_chunk_size))
    all_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    all_win_probs: list[np.ndarray | None] = []
    with torch.no_grad():
        for b in samples:
            n = int(b.features.shape[0])
            if n == 0:
                raise ValueError(f"Instance '{b.instance_id}' has zero windows during evaluation.")
            logit_chunks: list[Any] = []
            for w_start in range(0, n, chunk):
                w_end = min(n, w_start + chunk)
                sub_arr = np.array(b.features[w_start:w_end], dtype=np.float32, copy=True)
                x_t = torch.from_numpy(sub_arr).unsqueeze(0)
                if device.type == "cuda":
                    x_t = x_t.pin_memory()
                x_t = x_t.to(device, non_blocking=device.type == "cuda")
                vm_t = torch.ones((1, w_end - w_start), dtype=torch.bool, device=device)
                wl = _compute_window_logits_if_supported(model, x_t, valid_mask=vm_t)
                if wl is None:
                    raise ValueError(
                        f"Model '{type(model).__name__}' does not expose genuine per-window logits for chunked mean-MIL eval."
                    )
                logit_chunks.append(wl.squeeze(0).detach().cpu())
            win_logits = torch.cat(logit_chunks, dim=0)  # [N, C] in original window order
            bag_logit = win_logits.mean(dim=0, keepdim=True)  # exact mean over logits (NOT probs)
            bag_prob = torch.sigmoid(bag_logit).numpy()
            win_probs = torch.sigmoid(win_logits).numpy()
            if not np.all(np.isfinite(win_probs)) or not np.all(np.isfinite(bag_prob)):
                raise ValueError(f"Non-finite probabilities produced for instance '{b.instance_id}'.")
            all_probs.append(bag_prob)
            all_weights.append(np.full(n, 1.0 / n, dtype=np.float32))
            all_win_probs.append(win_probs)
    return np.concatenate(all_probs, axis=0), all_weights, all_win_probs


def _predict_bags(
    model: Any,
    samples: list[BagTensorSample],
    batch_size: int,
    require_window_logits: bool = False,
    window_chunk_size: int = 64,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray | None]]:
    """Run deterministic eval forward pass; returns (bag_probs [M, C], attn_weights_list, win_probs_list).

    Never repeats bag probabilities across windows: when a model does not expose genuine
    per-window logits, returns `None` for that bag (or raises ValueError if `require_window_logits=True`).
    For mean-MIL models exposing genuine per-window logits, uses bounded chunked logit accumulation.
    """
    import torch

    model.eval()
    device = next(model.parameters(), torch.empty(0)).device
    mil_head = getattr(model, "mil_head", None)
    if (
        getattr(mil_head, "mode", None) == "mean"
        and window_chunk_size > 0
        and (hasattr(model, "forward_window_logits") or hasattr(model, "forward_windows"))
        and len(samples) > 0
    ):
        return _predict_bags_chunked_mean(model, samples, window_chunk_size=window_chunk_size, device=device)
    all_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    all_win_probs: list[np.ndarray | None] = []
    with torch.no_grad():
        for start in range(0, len(samples), max(1, int(batch_size))):
            sub = samples[start : start + max(1, int(batch_size))]
            col = _batch_to_device(_collate_bags(sub, apply_spec_aug=False, rng_seed=0), device)
            logits, weights = model(col["x"], valid_mask=col["valid_mask"])
            probs = torch.sigmoid(logits).cpu().numpy()
            w_np = weights.cpu().numpy()
            all_probs.append(probs)

            win_logits_batch = _compute_window_logits_if_supported(model, col["x"], valid_mask=col["valid_mask"])
            if win_logits_batch is None and require_window_logits:
                raise ValueError(
                    f"Model '{type(model).__name__}' does not expose genuine per-window logits "
                    "(implement `forward_window_logits` or `forward_windows` + `mil_head.classifier`). "
                    "Refusing to repeat recording-level probabilities across windows."
                )
            win_p_batch = torch.sigmoid(win_logits_batch).cpu().numpy() if win_logits_batch is not None else None
            for i, b in enumerate(sub):
                n = int(b.features.shape[0])
                all_weights.append(w_np[i, :n])
                if win_p_batch is not None:
                    wp = win_p_batch[i, :n]
                    if not np.all(np.isfinite(wp)):
                        raise ValueError(f"Non-finite window probabilities produced for instance '{b.instance_id}'.")
                    all_win_probs.append(wp)
                else:
                    all_win_probs.append(None)
    return np.concatenate(all_probs, axis=0), all_weights, all_win_probs


def _split_inner_group_validation(
    train_samples: list[BagTensorSample],
    val_fraction: float,
    seed: int,
    group_key: str = "split_group_id",
) -> tuple[list[BagTensorSample], list[BagTensorSample]]:
    """Split training-fold samples into disjoint (inner_train, inner_val) by effective group_key."""
    groups = sorted({_sample_group_id(b, group_key) for b in train_samples})
    if len(groups) < 2:
        raise ValueError(f"Need >= 2 {group_key} values inside train fold for inner_group_val selection.")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(groups))
    n_val = max(1, min(len(groups) - 1, int(round(len(groups) * float(val_fraction)))))
    val_g = {groups[int(i)] for i in perm[:n_val]}
    inner_tr = [b for b in train_samples if _sample_group_id(b, group_key) not in val_g]
    inner_va = [b for b in train_samples if _sample_group_id(b, group_key) in val_g]
    # Guard against hard_group_id / session_cluster_id / overlay_group_id leakage inside the inner split
    guard_attrs = ["hard_group_id", "session_cluster_id"]
    if group_key == "overlay_group_id":
        guard_attrs.append("overlay_group_id")
    for attr in guard_attrs:
        ov = {str(getattr(b, attr)) for b in inner_tr if getattr(b, attr) is not None} & {
            str(getattr(b, attr)) for b in inner_va if getattr(b, attr) is not None
        }
        if ov:
            move_ids = {_sample_group_id(b, group_key) for b in inner_tr if str(getattr(b, attr)) in ov}
            cand_tr = [b for b in inner_tr if _sample_group_id(b, group_key) not in move_ids]
            if cand_tr:
                inner_tr = cand_tr
                inner_va = [
                    b
                    for b in train_samples
                    if _sample_group_id(b, group_key) not in {_sample_group_id(x, group_key) for x in inner_tr}
                ]
            else:
                raise ValueError(f"Inner validation split cannot separate '{attr}' inside training fold.")
    return inner_tr, inner_va


def _macro_ap_from_samples(samples: list[BagTensorSample], probs: np.ndarray, target_ids: tuple[str, ...]) -> float | None:
    aps: list[float] = []
    y_mat = np.stack([b.y for b in samples], axis=0)
    m_mat = np.stack([b.mask for b in samples], axis=0) > 0.0
    for c, _ in enumerate(target_ids):
        mc = m_mat[:, c]
        if int(mc.sum()) == 0:
            continue
        m = compute_binary_target_metrics(y_mat[mc, c].astype(np.int64), probs[mc, c])
        if m["average_precision"] is not None:
            aps.append(float(m["average_precision"]))
    return round(float(np.mean(aps)), 5) if aps else None


def train_single_fold_mil(
    train_samples: list[BagTensorSample],
    val_samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    cfg: MILTrainConfig,
    output_dir: Path,
    held_out_fold: int,
    resume: bool = False,
    min_pos_per_target: int = 1,
    min_neg_per_target: int = 1,
) -> dict[str, Any]:
    """Train one frozen development fold with masked MIL loss, atomic checkpointing & resume."""
    import torch
    import torch.nn.functional as F

    # Strict leakage & locked_test protection BEFORE training
    assert_locked_test_excluded(pd.Series([b.split_role for b in train_samples]), f"train_fold_{held_out_fold}")
    assert_locked_test_excluded(pd.Series([b.split_role for b in val_samples]), f"val_fold_{held_out_fold}")
    leak_attrs = ["split_group_id", "hard_group_id", "session_cluster_id"]
    if cfg.group_key == "overlay_group_id":
        leak_attrs.append("overlay_group_id")
    for attr in leak_attrs:
        ov = {str(getattr(b, attr)) for b in train_samples if getattr(b, attr) is not None} & {
            str(getattr(b, attr)) for b in val_samples if getattr(b, attr) is not None
        }
        if ov:
            raise AssertionError(f"Fold {held_out_fold} group leakage on '{attr}': {len(ov)} shared group(s).")

    sel_mode = str(cfg.checkpoint_selection_mode)
    if sel_mode not in {"fixed_epoch", "inner_group_val"}:
        raise ValueError(
            f"Unsupported checkpoint_selection_mode={sel_mode!r}; expected 'fixed_epoch' or 'inner_group_val'. "
            "Outer held-out fold labels are NEVER permitted for checkpoint selection."
        )
    if sel_mode == "inner_group_val":
        fit_samples, inner_val_samples = _split_inner_group_validation(
            train_samples,
            val_fraction=float(cfg.inner_val_fraction),
            seed=int(cfg.seed) + 101 * int(held_out_fold),
            group_key=cfg.group_key,
        )
    else:
        fit_samples = list(train_samples)
        inner_val_samples = []

    # Fail closed if unapproved synthetic mixing is requested
    if cfg.augmentation_config is not None and cfg.augmentation_config.synthetic_mixing_enabled:
        raise PolicyBlockedError(
            "synthetic_mixing_enabled=true requires a separately approved mixing policy and is blocked on the primary path."
        )
    if float(cfg.kd_weight) > 0.0:
        if not np.isfinite(float(cfg.kd_temperature)) or float(cfg.kd_temperature) <= 0.0:
            raise ValueError(f"kd_temperature must be positive and finite; got {cfg.kd_temperature!r}.")

    # Fail closed if any target lacks both classes in the fitting set
    y_tr = np.stack([b.y for b in fit_samples], axis=0)
    m_tr = np.stack([b.mask for b in fit_samples], axis=0)
    support = validate_supervised_fold_support(y_tr, m_tr, cfg.target_ids, min_pos=min_pos_per_target, min_neg=min_neg_per_target)

    # Fold-train-only inverse-frequency class balancing (never uses validation labels!)
    class_bal_pos_w = np.ones(len(cfg.target_ids), dtype=np.float32)
    class_bal_neg_w = np.ones(len(cfg.target_ids), dtype=np.float32)
    if str(cfg.balancing_strategy) == "inverse_frequency":
        for c in range(len(cfg.target_ids)):
            mc = m_tr[:, c] > 0.0
            n_pos = float((y_tr[mc, c] == 1.0).sum())
            n_neg = float((y_tr[mc, c] == 0.0).sum())
            n_tot = n_pos + n_neg
            if n_pos > 0.0 and n_neg > 0.0:
                class_bal_pos_w[c] = float(n_tot / (2.0 * n_pos))
                class_bal_neg_w[c] = float(n_tot / (2.0 * n_neg))
    elif str(cfg.balancing_strategy) != "none":
        raise PolicyBlockedError(f"Unsupported balancing_strategy={cfg.balancing_strategy!r}.")

    torch.manual_seed(int(cfg.seed) + int(held_out_fold))
    np.random.seed(int(cfg.seed) + int(held_out_fold))

    device = resolve_training_device(cfg.device)
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.learning_rate), weight_decay=float(cfg.weight_decay))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(cfg.epochs)))

    ckpt_dir = output_dir / f"fold_{held_out_fold}" / "checkpoints"
    code_fp = get_training_code_fingerprint()
    data_hash = sha256_json(
        {
            "fold": int(held_out_fold),
            "train_ids": sorted(b.instance_id for b in train_samples),
            "val_ids": sorted(b.instance_id for b in val_samples),
        }
    )
    resume_hash = sha256_json(
        {
            "training_code_fingerprint": code_fp,
            "data_manifest_hash": data_hash,
            "dataset_release_id": cfg.dataset_release_id,
            "dataset_manifest_sha256": cfg.dataset_manifest_sha256,
            "dataset_schema_version": cfg.dataset_schema_version,
            "grouping_overlay_version": cfg.grouping_overlay_version,
            "overlay_manifest_sha256": cfg.overlay_manifest_sha256,
            "group_key": cfg.group_key,
            "fold_col": cfg.fold_col,
            "policy_versions_and_hashes": dict(cfg.policy_versions_and_hashes),
            "preprocessing_config": dict(cfg.preprocessing_config),
            "model_config": dict(cfg.model_config),
            "augmentation_config": cfg.augmentation_config.to_dict() if cfg.augmentation_config is not None else {"spec_augment_train_only": bool(cfg.spec_augment_train_only)},
            "model_family": cfg.model_family,
            "split_fold_protocol": cfg.split_fold_protocol,
            "pooling_mode": cfg.pooling_mode,
            "target_ids": list(cfg.target_ids),
            "balancing_strategy": cfg.balancing_strategy,
            "learning_rate": float(cfg.learning_rate),
            "weight_decay": float(cfg.weight_decay),
            "batch_size_bags": int(cfg.batch_size_bags),
            "seed": int(cfg.seed),
            "training_windows_per_bag": cfg.training_windows_per_bag,
            "kd_weight": float(cfg.kd_weight),
            "kd_temperature": float(cfg.kd_temperature),
            "checkpoint_selection_mode": sel_mode,
            "inner_val_fraction": float(cfg.inner_val_fraction),
            "source_teacher_oof_sha256": cfg.source_teacher_oof_sha256,
        }
    )

    start_epoch = 0
    best_val_ap = -1.0
    best_epoch = -1
    best_state_dict = None
    history: list[dict[str, Any]] = []
    run_id = f"{cfg.experiment_id}_f{held_out_fold}_s{cfg.seed}"

    if resume and (ckpt_dir / "latest.json").exists():
        loaded = load_torch_checkpoint(
            ckpt_dir,
            model,
            optimizer,
            expected_code_fingerprint=code_fp,
            expected_data_hash=data_hash,
            expected_resume_hash=resume_hash,
            expected_dataset_manifest_sha256=cfg.dataset_manifest_sha256,
            scheduler=scheduler,
        )
        start_epoch = int(loaded["epoch"]) + 1
        meta_l = loaded.get("metadata", {})
        best_val_ap = float(meta_l.get("best_val_ap", -1.0))
        history = list(meta_l.get("history", []))
        if loaded.get("best_state_dict") is not None:
            best_state_dict = {k: v.detach().clone() for k, v in loaded["best_state_dict"].items()}
            best_epoch = int(loaded.get("best_epoch", loaded["epoch"]))
        else:
            raise AssertionError(
                f"Resume checkpoint {ckpt_dir / 'latest.json'} is missing best_model.pt; cannot guarantee best-state restoration."
            )

    # Index fit_samples ONLY by effective group_key for group-level epoch shuffling.
    # Strictly exclude samples whose training mask is all-zero (e.g. non-XC cohorts under xeno_canto_only).
    active_fit_samples = [b for b in fit_samples if float(np.asarray(b.mask).sum()) > 0.0]
    by_group: dict[str, list[BagTensorSample]] = {}
    for b in active_fit_samples:
        by_group.setdefault(_sample_group_id(b, cfg.group_key), []).append(b)
    all_groups = list(by_group.keys())

    bs = max(1, int(cfg.batch_size_bags))
    kd_w = float(cfg.kd_weight)
    kd_tau = float(cfg.kd_temperature)
    pos_w_t = torch.tensor(class_bal_pos_w, dtype=torch.float32, device=device)
    neg_w_t = torch.tensor(class_bal_neg_w, dtype=torch.float32, device=device)

    for epoch in range(start_epoch, int(cfg.epochs)):
        model.train()
        g_order = deterministic_group_epoch_order(all_groups, seed=cfg.seed + held_out_fold, epoch=epoch)
        ordered_bags: list[BagTensorSample] = []
        for gid in g_order:
            ordered_bags.extend(sorted(by_group[gid], key=lambda x: x.instance_id))

        epoch_losses: list[float] = []
        for step_i, start in enumerate(range(0, len(ordered_bags), bs)):
            sub = [sample_training_windows(b, cfg.training_windows_per_bag, cfg.seed + held_out_fold, epoch) for b in ordered_bags[start : start + bs]]
            col = _collate_bags(
                sub,
                apply_spec_aug=cfg.spec_augment_train_only,
                rng_seed=cfg.seed + epoch * 997 + step_i * 13,
                aug_cfg=cfg.augmentation_config,
            )
            col = _batch_to_device(col, device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(col["x"], valid_mask=col["valid_mask"])
            eff_w = col["weights"] * torch.where(col["y"] > 0.5, pos_w_t.unsqueeze(0), neg_w_t.unsqueeze(0))
            loss = masked_bce_with_logits_torch(logits, col["y"], col["mask"], target_weights=eff_w)

            if kd_w > 0.0 and "kd_targets" in col:
                raw_win_logits = _compute_window_logits_if_supported(model, col["x"], valid_mask=col["valid_mask"])
                if raw_win_logits is None:
                    raise ValueError(
                        f"Distillation (kd_weight={kd_w}) requires genuine per-window logits on '{type(model).__name__}'."
                    )
                t_probs = col["kd_targets"]
                if not bool(torch.isfinite(t_probs).all()):
                    raise ValueError("Distillation teacher soft targets contain non-finite values.")
                if float(t_probs.min().item()) < 0.0 or float(t_probs.max().item()) > 1.0:
                    raise ValueError("Distillation teacher soft targets must lie in [0.0, 1.0].")
                # Hinton-style temperature softening: soften BOTH student logits and teacher probs (converted from T=1)
                t_clamped = t_probs.clamp(min=1e-6, max=1.0 - 1e-6)
                t_logits = torch.log(t_clamped / (1.0 - t_clamped))
                q_soft = torch.sigmoid(t_logits / kd_tau)
                win_logits = raw_win_logits / kd_tau
                # Apply window alignment mask, valid-window mask, AND per-target student label mask!
                win_m = (col["kd_mask"] * col["valid_mask"].to(col["kd_mask"].dtype)).unsqueeze(-1)
                tgt_m = col["mask"].unsqueeze(1)
                kd_m = win_m * tgt_m
                kd_bce = F.binary_cross_entropy_with_logits(win_logits, q_soft, reduction="none")
                denom = kd_m.sum()
                if denom.item() > 0.0:
                    kd_loss = ((kd_bce * kd_m).sum() / denom) * (kd_tau**2)
                    loss = loss + kd_w * kd_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            epoch_losses.append(float(loss.item()))
        scheduler.step()

        # STRICT OOF ISOLATION: NEVER read outer held-out fold labels (`val_samples`) during training!
        if sel_mode == "inner_group_val":
            inner_probs, _, _ = _predict_bags(model, inner_val_samples, batch_size=bs)
            inner_ap = _macro_ap_from_samples(inner_val_samples, inner_probs, cfg.target_ids)
            score = inner_ap if inner_ap is not None else -1.0
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(epoch_losses)), 5),
                    "inner_val_macro_ap": inner_ap,
                    "outer_val_used_for_selection": False,
                }
            )
            if score >= best_val_ap:
                best_val_ap = score
                best_epoch = epoch
                best_state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            # Pre-registered fixed epoch schedule: always keep the completed epoch state (zero val peeking!)
            best_val_ap = -1.0
            best_epoch = epoch
            best_state_dict = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(epoch_losses)), 5),
                    "inner_val_macro_ap": None,
                    "outer_val_used_for_selection": False,
                }
            )

        save_torch_checkpoint(
            ckpt_dir=ckpt_dir,
            run_id=run_id,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            sampler_state={"epoch_group_order_len": len(g_order), "last_epoch": epoch},
            best_state_dict=best_state_dict,
            best_epoch=best_epoch,
            metadata={
                "training_code_fingerprint": code_fp,
                "data_manifest_hash": data_hash,
                "resume_config_hash": resume_hash,
                "dataset_release_id": cfg.dataset_release_id,
                "dataset_manifest_sha256": cfg.dataset_manifest_sha256,
                "dataset_schema_version": cfg.dataset_schema_version,
                "model_family": cfg.model_family,
                "model_architecture": cfg.model_family,
                "model_config": dict(cfg.model_config),
                "split_fold_protocol": cfg.split_fold_protocol,
                "policy_versions_and_hashes": dict(cfg.policy_versions_and_hashes),
                "preprocessing_config": dict(cfg.preprocessing_config),
                "source_teacher_oof_sha256": cfg.source_teacher_oof_sha256,
                "held_out_fold": int(held_out_fold),
                "group_key": cfg.group_key,
                "fold_col": cfg.fold_col,
                "grouping_overlay_version": cfg.grouping_overlay_version,
                "overlay_manifest_sha256": cfg.overlay_manifest_sha256,
                "train_split_groups": sorted({_sample_group_id(b, cfg.group_key) for b in train_samples}),
                "val_split_groups": sorted({_sample_group_id(b, cfg.group_key) for b in val_samples}),
                "inner_val_split_groups": sorted({_sample_group_id(b, cfg.group_key) for b in inner_val_samples}),
                "checkpoint_selection_mode": sel_mode,
                "outer_val_used_for_selection": False,
                "best_val_ap": best_val_ap,
                "best_epoch": best_epoch,
                "history": history,
            },
        )
        if cfg.time_budget_deadline is not None:
            import time

            if time.monotonic() >= float(cfg.time_budget_deadline) and (epoch + 1) < int(cfg.epochs):
                raise TrainingPausedForTimeBudget(
                    f"Controlled time-budget pause after seed={cfg.seed} fold={held_out_fold} epoch={epoch}.",
                    fold=held_out_fold,
                    epoch=epoch,
                    seed=cfg.seed,
                )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Evaluate outer held-out fold ONCE strictly AFTER training & checkpoint selection are complete
    val_probs, val_weights, val_win_probs = _predict_bags(
        model, val_samples, batch_size=bs, window_chunk_size=cfg.eval_window_chunk_size
    )
    oof_rows: list[dict[str, Any]] = []
    win_rows: list[dict[str, Any]] = []
    window_preds_available = True
    for idx, b in enumerate(val_samples):
        eff_gid = _sample_group_id(b, cfg.group_key)
        ev_y = b.eval_y if b.eval_y is not None else b.y
        ev_m = b.eval_mask if b.eval_mask is not None else b.mask
        v1_gid = str(b.v1_split_group_id) if b.v1_split_group_id is not None else str(b.split_group_id)
        v1_fld = int(b.v1_development_fold) if b.v1_development_fold is not None else int(b.development_fold)
        for c, tid in enumerate(cfg.target_ids):
            if float(ev_m[c]) <= 0.0:
                continue
            row_o: dict[str, Any] = {
                "instance_id": b.instance_id,
                "split_group_id": eff_gid,
                "development_fold": int(held_out_fold),
                "v1_split_group_id": v1_gid,
                "v1_development_fold": v1_fld,
                "split_role": b.split_role,
                "source_cohort": b.source_cohort,
                "target_id": tid,
                "y": int(ev_y[c]),
                "prob": float(val_probs[idx, c]),
                "in_training_scope": bool(float(b.mask[c]) > 0.0),
                "decoded_duration_s": float(b.decoded_duration_s),
                "possible_overlap_cross_split": bool(b.possible_overlap_cross_split),
                "n_windows": int(b.features.shape[0]),
            }
            if cfg.group_key == "overlay_group_id":
                row_o["overlay_group_id"] = eff_gid
            if cfg.fold_col == "overlay_development_fold":
                row_o["overlay_development_fold"] = int(held_out_fold)
            if b.rw_stream_key is not None:
                row_o["rw_stream_key"] = str(b.rw_stream_key)
            oof_rows.append(row_o)
        wp = val_win_probs[idx]
        if wp is None:
            window_preds_available = False
            continue
        n_w = int(wp.shape[0])
        if (
            len(b.window_ids) != n_w
            or len(b.window_starts_s) != n_w
            or len(b.window_ends_s) != n_w
        ):
            raise ValueError(
                f"Instance '{b.instance_id}' is missing exact Dataset v1 window IDs/timestamps "
                f"(got window_ids={len(b.window_ids)}, starts={len(b.window_starts_s)}, ends={len(b.window_ends_s)}, "
                f"expected {n_w}). Refusing to fabricate artificial timestamps."
            )
        v1_gid = str(b.v1_split_group_id) if b.v1_split_group_id is not None else str(b.split_group_id)
        v1_fld = int(b.v1_development_fold) if b.v1_development_fold is not None else int(b.development_fold)
        for w_i in range(n_w):
            row_w: dict[str, Any] = {
                "window_id": str(b.window_ids[w_i]),
                "instance_id": b.instance_id,
                "development_fold": int(held_out_fold),
                "v1_split_group_id": v1_gid,
                "v1_development_fold": v1_fld,
                "window_index": int(w_i),
                "start_s": float(b.window_starts_s[w_i]),
                "end_s": float(b.window_ends_s[w_i]),
                "is_zero_shot_native": False,
            }
            if cfg.group_key == "overlay_group_id":
                row_w["overlay_group_id"] = eff_gid
            if cfg.fold_col == "overlay_development_fold":
                row_w["overlay_development_fold"] = int(held_out_fold)
            for c, tid in enumerate(cfg.target_ids):
                row_w[f"prob_{tid}"] = float(wp[w_i, c])
            win_rows.append(row_w)

    pool_diag = compute_pooling_diagnostics(
        val_probs,
        np.array([b.features.shape[0] for b in val_samples], dtype=np.float64),
        np.array([b.decoded_duration_s for b in val_samples], dtype=np.float64),
        attention_weights_list=val_weights if cfg.pooling_mode == "attention" else None,
    )
    return {
        "fold": int(held_out_fold),
        "run_id": run_id,
        "train_support": support,
        "history": history,
        "best_epoch": int(best_epoch),
        "checkpoint_selection_mode": sel_mode,
        "outer_val_used_for_selection": False,
        "best_val_macro_ap": best_val_ap if best_val_ap >= 0 else None,
        "window_predictions_available": bool(window_preds_available),
        "oof_rows": oof_rows,
        "window_rows": win_rows,
        "pooling_diagnostics": pool_diag,
        "train_split_groups": sorted({_sample_group_id(b, cfg.group_key) for b in train_samples}),
        "data_manifest_hash": data_hash,
        "latest_checkpoint_json": str(ckpt_dir / "latest.json"),
    }


def validate_baseline_oof_against_eval(
    oof_df: pd.DataFrame,
    baseline_oof_df: pd.DataFrame,
    baseline_audit: dict[str, Any] | None = None,
    expected_dataset_manifest_sha256: str | None = None,
    expected_dataset_release_id: str | None = None,
    expected_dataset_schema_version: str | None = None,
    expected_policy_hashes: dict[str, Any] | None = None,
    expected_overlay_manifest_sha256: str | None = None,
    expected_grouping_overlay_version: str | None = None,
) -> pd.DataFrame:
    """Strictly validate baseline OOF predictions and enforce exact 100% coverage against model OOF rows."""
    required = {
        "instance_id",
        "target_id",
        "split_group_id",
        "development_fold",
        "split_role",
        "y",
        "prob",
    }
    missing = sorted(required - set(baseline_oof_df.columns))
    if missing:
        raise ValueError(f"Baseline OOF table missing required columns: {missing}")
    if not isinstance(baseline_audit, dict):
        raise ValueError("Baseline OOF comparisons require a complete baseline provenance audit.")
    if (
        not expected_dataset_release_id
        or not expected_dataset_manifest_sha256
        or not expected_dataset_schema_version
        or not expected_policy_hashes
    ):
        raise ValueError("Baseline OOF comparisons require active Dataset v1 and approved policy provenance.")
    if "split_role" in baseline_oof_df.columns:
        assert_locked_test_excluded(baseline_oof_df["split_role"], "baseline_oof")

    for key, expected in (
        ("dataset_release_id", expected_dataset_release_id),
        ("dataset_manifest_sha256", expected_dataset_manifest_sha256),
        ("dataset_schema_version", expected_dataset_schema_version),
    ):
        actual = str(baseline_audit.get(key) or "")
        if expected is not None and actual != str(expected):
            raise ValueError(f"Baseline OOF {key} mismatch: audit={actual!r}, current={expected!r}.")
        if not actual:
            raise ValueError(f"Baseline OOF audit missing {key}.")
    if baseline_audit.get("policy_versions_and_hashes") != expected_policy_hashes:
        raise ValueError("Baseline OOF policy hashes do not match the active approved policy set.")
    if expected_overlay_manifest_sha256 is not None:
        actual_ov_sha = str(baseline_audit.get("overlay_manifest_sha256") or "")
        if actual_ov_sha != str(expected_overlay_manifest_sha256):
            raise ValueError(
                f"Baseline OOF overlay_manifest_sha256 mismatch: audit={actual_ov_sha!r}, expected={expected_overlay_manifest_sha256!r}."
            )
    if expected_grouping_overlay_version is not None:
        actual_ov_ver = str(baseline_audit.get("grouping_overlay_version") or "")
        if actual_ov_ver != str(expected_grouping_overlay_version):
            raise ValueError(
                f"Baseline OOF grouping_overlay_version mismatch: audit={actual_ov_ver!r}, expected={expected_grouping_overlay_version!r}."
            )
    baseline_id = str(baseline_audit.get("baseline_id") or "")
    baseline_config = baseline_audit.get("baseline_config")
    baseline_config_sha = str(baseline_audit.get("baseline_config_sha256") or "")
    code_fp = str(baseline_audit.get("code_fingerprint") or "")
    historical = baseline_audit.get("generation_provenance") is not None
    if historical:
        from biocase_training.registry.historical_evidence import validate_historical_audit
        validate_historical_audit(baseline_audit)
    if (
        not baseline_id
        or not isinstance(baseline_config, dict)
        or not baseline_config
        or sha256_json(baseline_config) != baseline_config_sha
        or (not historical and code_fp != get_training_code_fingerprint())
    ):
        raise ValueError("Baseline OOF audit has missing or inconsistent baseline identity/configuration provenance.")
    expected_identity = sha256_json(
        {
            "baseline_id": baseline_id,
            "baseline_config_sha256": baseline_config_sha,
            "code_fingerprint": code_fp,
        }
    )
    if str(baseline_audit.get("baseline_identity_sha256") or "") != expected_identity:
        raise ValueError("Baseline OOF baseline_identity_sha256 does not match its configuration and code identity.")

    bdf = baseline_oof_df[list(required)].copy()
    bdf["instance_id"] = bdf["instance_id"].astype(str)
    bdf["target_id"] = bdf["target_id"].astype(str)
    bdf["split_group_id"] = bdf["split_group_id"].astype(str)
    bdf["split_role"] = bdf["split_role"].astype(str)
    bdf["development_fold"] = pd.to_numeric(bdf["development_fold"], errors="coerce")
    bdf["y"] = pd.to_numeric(bdf["y"], errors="coerce")
    prob_num = pd.to_numeric(bdf["prob"], errors="coerce")
    bad_nan_inf = (
        bdf["development_fold"].isna()
        | bdf["y"].isna()
        | prob_num.isna()
        | ~np.isfinite(bdf["development_fold"].to_numpy(dtype=np.float64))
        | ~np.isfinite(bdf["y"].to_numpy(dtype=np.float64))
        | ~np.isfinite(prob_num.to_numpy(dtype=np.float64))
    )
    if bool(bad_nan_inf.any()):
        raise ValueError(f"Baseline OOF contains {int(bad_nan_inf.sum())} non-numeric/NaN/infinite value(s).")
    if not bdf["y"].isin([0, 1]).all() or not bdf["development_fold"].eq(np.floor(bdf["development_fold"])).all():
        raise ValueError("Baseline OOF labels must be binary and development_fold values must be integers.")
    bdf["development_fold"] = bdf["development_fold"].astype(int)
    bdf["y"] = bdf["y"].astype(int)
    pv = prob_num.to_numpy(dtype=np.float64)
    if bool(((pv < 0.0) | (pv > 1.0)).any()):
        raise ValueError("Baseline OOF contains probability value(s) outside [0.0, 1.0].")
    bdf["prob"] = pv

    dup = bdf.duplicated(subset=["instance_id", "target_id"], keep=False)
    if bool(dup.any()):
        raise ValueError(f"Baseline OOF contains {int(dup.sum())} duplicate (instance_id, target_id) row(s).")
    target_ids = sorted(bdf["target_id"].unique().tolist())
    if target_ids != sorted(DEFAULT_TARGETS) or sorted(baseline_audit.get("target_ids", [])) != sorted(DEFAULT_TARGETS):
        raise ValueError("Baseline OOF must cover exactly the three configured targets.")
    fold_assignments = (
        bdf[["instance_id", "development_fold"]]
        .drop_duplicates()
        .sort_values("instance_id")
    )
    if fold_assignments["instance_id"].duplicated().any():
        raise ValueError("Baseline OOF assigns an instance to multiple development folds.")
    expected_fold_assignments = {
        str(row.instance_id): int(row.development_fold) for row in fold_assignments.itertuples(index=False)
    }
    if baseline_audit.get("fold_assignments") != expected_fold_assignments:
        raise ValueError("Baseline OOF fold assignments do not match the provenance audit.")
    rows_digest = _baseline_oof_rows_sha256(bdf)
    if str(baseline_audit.get("oof_rows_sha256") or "") != rows_digest:
        raise ValueError("Baseline OOF prediction content hash does not match the provenance audit.")

    odf = oof_df.copy()
    odf["instance_id"] = odf["instance_id"].astype(str)
    odf["target_id"] = odf["target_id"].astype(str)
    is_xc_only_baseline = bool(
        baseline_id.startswith("within_xc_") or str(baseline_audit.get("cohort_scope") or "") == "xeno-canto"
    )
    if is_xc_only_baseline:
        if "source_cohort" in baseline_oof_df.columns:
            non_xc = baseline_oof_df[baseline_oof_df["source_cohort"].astype(str) != "xeno-canto"]
            if not non_xc.empty:
                raise ValueError(
                    f"XC-only baseline '{baseline_id}' contains {len(non_xc)} non-xeno-canto row(s)."
                )
        if "source_cohort" in odf.columns:
            observed_cohorts = odf["source_cohort"].astype(str).value_counts(dropna=False).to_dict()
            total_rows = len(odf)
            odf = odf[odf["source_cohort"].astype(str) == "xeno-canto"].copy()
            if odf.empty:
                raise ValueError(
                    f"XC-only baseline '{baseline_id}' supplied, but model OOF has zero xeno-canto rows "
                    f"(total_rows={total_rows}, observed_source_cohorts={observed_cohorts})."
                )
    key_cols = ["instance_id", "target_id"]
    expected_keys = set(map(tuple, odf[key_cols].to_numpy()))
    actual_keys = set(map(tuple, bdf[key_cols].to_numpy()))
    if expected_keys != actual_keys:
        missing_keys = sorted(expected_keys - actual_keys)
        extra_keys = sorted(actual_keys - expected_keys)
        raise ValueError(
            "Baseline OOF exact instance/target coverage mismatch: "
            f"missing={len(missing_keys)}, extra={len(extra_keys)}, "
            f"sample_missing={missing_keys[:5]}, sample_extra={extra_keys[:5]}."
        )
    bdf = bdf.rename(columns={"prob": "base_prob", "y": "baseline_y"})
    merged = odf.merge(
        bdf,
        on=["instance_id", "target_id"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_baseline"),
    )
    for column in ("split_group_id", "development_fold", "split_role"):
        if column not in merged or f"{column}_baseline" not in merged or not (
            merged[column].astype(str) == merged[f"{column}_baseline"].astype(str)
        ).all():
            raise ValueError(f"Baseline OOF {column} assignments mismatch against model OOF predictions.")
    if "y" not in merged or not np.array_equal(
        pd.to_numeric(merged["y"], errors="coerce").to_numpy(dtype=np.float64),
        pd.to_numeric(merged["baseline_y"], errors="coerce").to_numpy(dtype=np.float64),
    ):
        raise ValueError("Baseline OOF labels mismatch against model OOF predictions.")
    return merged


def _baseline_oof_rows_sha256(baseline_oof_df: pd.DataFrame) -> str:
    rows = []
    for row in baseline_oof_df.sort_values(["instance_id", "target_id"]).itertuples(index=False):
        rows.append(
            {
                "instance_id": str(row.instance_id),
                "target_id": str(row.target_id),
                "split_group_id": str(row.split_group_id),
                "development_fold": int(row.development_fold),
                "split_role": str(row.split_role),
                "y": int(row.y),
                "prob": float(row.prob),
            }
        )
    return sha256_json(rows)


def build_baseline_oof_audit(
    baseline_oof_df: pd.DataFrame,
    baseline_id: str,
    baseline_config: dict[str, Any],
    dataset_release_id: str,
    dataset_manifest_sha256: str,
    dataset_schema_version: str,
    policy_versions_and_hashes: dict[str, Any],
    oof_predictions_sha256: str | None = None,
    grouping_overlay_version: str | None = None,
    overlay_manifest_sha256: str | None = None,
    group_key: str | None = None,
    fold_col: str | None = None,
) -> dict[str, Any]:
    """Create the content-bound provenance record required before baseline OOF comparisons."""
    required = {
        "instance_id",
        "target_id",
        "split_group_id",
        "development_fold",
        "split_role",
        "y",
        "prob",
    }
    if not required.issubset(baseline_oof_df.columns):
        raise ValueError(f"Baseline OOF audit input missing columns: {sorted(required - set(baseline_oof_df.columns))}")
    if not baseline_id.strip() or not baseline_config:
        raise ValueError("Baseline identity and non-empty baseline configuration are required.")
    if baseline_oof_df.duplicated(["instance_id", "target_id"]).any():
        raise ValueError("Cannot audit duplicate baseline OOF instance/target rows.")
    normalized = baseline_oof_df[list(required)].copy()
    normalized["instance_id"] = normalized["instance_id"].astype(str)
    normalized["target_id"] = normalized["target_id"].astype(str)
    normalized["split_group_id"] = normalized["split_group_id"].astype(str)
    normalized["split_role"] = normalized["split_role"].astype(str)
    normalized["development_fold"] = pd.to_numeric(normalized["development_fold"], errors="raise").astype(int)
    normalized["y"] = pd.to_numeric(normalized["y"], errors="raise").astype(int)
    normalized["prob"] = pd.to_numeric(normalized["prob"], errors="raise").astype(float)
    if not normalized["y"].isin([0, 1]).all() or not np.isfinite(normalized["prob"]).all():
        raise ValueError("Baseline OOF audit input contains invalid labels or probabilities.")
    if not np.isfinite(normalized["prob"]).all() or bool(
        ((normalized["prob"] < 0.0) | (normalized["prob"] > 1.0)).any()
    ):
        raise ValueError("Baseline OOF audit probabilities must be finite values in [0.0, 1.0].")
    assignments = normalized[["instance_id", "development_fold"]].drop_duplicates()
    if assignments["instance_id"].duplicated().any():
        raise ValueError("Baseline OOF audit input assigns an instance to multiple folds.")
    fold_assignments = {
        str(row.instance_id): int(row.development_fold)
        for row in assignments.sort_values("instance_id").itertuples(index=False)
    }
    config_sha = sha256_json(baseline_config)
    code_fp = get_training_code_fingerprint()
    cohort_scope = "xeno-canto" if str(baseline_id).startswith("within_xc_") else None
    record: dict[str, Any] = {
        "baseline_id": baseline_id,
        "baseline_config": baseline_config,
        "baseline_config_sha256": config_sha,
        "baseline_identity_sha256": sha256_json(
            {
                "baseline_id": baseline_id,
                "baseline_config_sha256": config_sha,
                "code_fingerprint": code_fp,
            }
        ),
        "code_fingerprint": code_fp,
        "dataset_release_id": dataset_release_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_schema_version": dataset_schema_version,
        "policy_versions_and_hashes": dict(policy_versions_and_hashes),
        "target_ids": sorted(normalized["target_id"].unique().tolist()),
        "fold_assignments": fold_assignments,
        "oof_rows_sha256": _baseline_oof_rows_sha256(normalized),
    }
    if cohort_scope is not None:
        record["cohort_scope"] = cohort_scope
    if oof_predictions_sha256 is not None:
        record["oof_predictions_sha256"] = oof_predictions_sha256
    if grouping_overlay_version is not None:
        record["grouping_overlay_version"] = str(grouping_overlay_version)
    if overlay_manifest_sha256 is not None:
        record["overlay_manifest_sha256"] = str(overlay_manifest_sha256)
    if group_key is not None:
        record["group_key"] = str(group_key)
    if fold_col is not None:
        record["fold_col"] = str(fold_col)
    return record


def run_mil_cross_validation(
    all_samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    cfg: MILTrainConfig,
    output_dir: Path,
    resume: bool = False,
    baseline_oof_df: pd.DataFrame | None = None,
    baseline_audit: dict[str, Any] | None = None,
    practical_delta_macro_ap: float | None = None,
    candidate_excluded_ids: set[str] | None = None,
    train_samples_override_by_fold: dict[int, list[BagTensorSample]] | None = None,
    data_loading_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete frozen-fold MIL CV with OOF metrics, CIs, overlap sensitivity, and shortcut gate."""
    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in all_samples]), "run_mil_cross_validation")

    validate_baseline_before_training(all_samples, cfg, baseline_oof_df, baseline_audit)
    folds = sorted({_sample_fold(b, cfg.fold_col) for b in all_samples if _sample_fold(b, cfg.fold_col) >= 0})
    if len(folds) < 2:
        raise ValueError(f"Need >= 2 frozen development folds for CV; found {folds} (fold_col={cfg.fold_col}).")

    oof_rows: list[dict[str, Any]] = []
    win_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    fit_groups_by_fold: dict[str, list[str]] = {}
    fold_oof_bindings: dict[str, dict[str, Any]] = {}
    fold_ckpt_hashes: dict[str, str] = {}
    fold_ckpt_paths: dict[str, str] = {}

    for f in folds:
        if train_samples_override_by_fold is not None and f in train_samples_override_by_fold:
            tr = list(train_samples_override_by_fold[f])
        else:
            tr = [b for b in all_samples if _sample_fold(b, cfg.fold_col) != f]
        va = [b for b in all_samples if _sample_fold(b, cfg.fold_col) == f]
        res = train_single_fold_mil(tr, va, model_factory, cfg, output_dir, held_out_fold=f, resume=resume)
        oof_rows.extend(res["oof_rows"])
        win_rows.extend(res["window_rows"])
        fit_groups_by_fold[str(f)] = res["train_split_groups"]
        latest_p = Path(res["latest_checkpoint_json"])
        latest_meta = json.loads(latest_p.read_text(encoding="utf-8"))
        best_file = str(latest_meta.get("best_model_file") or "")
        best_p = latest_p.parent / best_file
        best_sha = sha256_file(best_p) if best_file and best_p.is_file() else ""
        if best_sha and str(latest_meta.get("best_model_sha256") or "") != best_sha:
            raise AssertionError(f"Fold {f} best_model.pt SHA-256 mismatch after training.")
        fold_key = f"fold_{int(f)}"
        if best_sha:
            fold_ckpt_hashes[fold_key] = best_sha
            fold_ckpt_paths[fold_key] = f"{fold_key}/checkpoints/{best_file}"
            from biocase_training.training.teacher_pipeline import compute_oof_fold_rows_sha256

            fold_oof_df = pd.DataFrame(res["oof_rows"])
            fold_oof_bindings[fold_key] = {
                "fold": int(f),
                "checkpoint_sha256": best_sha,
                "oof_rows_sha256": compute_oof_fold_rows_sha256(fold_oof_df),
                "row_count": int(len(fold_oof_df)),
            }
        fold_summaries.append(
            {
                "fold": f,
                "best_epoch": res["best_epoch"],
                "best_val_macro_ap": res["best_val_macro_ap"],
                "train_support": res["train_support"],
                "pooling_diagnostics": res["pooling_diagnostics"],
                "epochs_run": len(res["history"]),
                "history": res["history"],
                "data_manifest_hash": res["data_manifest_hash"],
                "latest_checkpoint_json": res["latest_checkpoint_json"],
            }
        )

    oof_df = pd.DataFrame(oof_rows)
    oof_path = output_dir / "oof_predictions.parquet"
    oof_df.to_parquet(oof_path, index=False)
    oof_sha = sha256_file(oof_path)

    eff_group_col = cfg.group_key if cfg.group_key in oof_df.columns else "split_group_id"
    eff_fold_col = cfg.fold_col if cfg.fold_col in oof_df.columns else "development_fold"

    thresholds: dict[str, float] = {}
    per_target: dict[str, Any] = {}
    aps: list[float] = []
    for tid in sorted(oof_df["target_id"].unique().tolist()):
        tdf = oof_df[oof_df["target_id"] == tid]
        m = compute_nested_oof_threshold_metrics(
            tdf,
            method=str(cfg.threshold_method),
            n_groups=int(tdf[eff_group_col].nunique()),
            eligible_hours=float(tdf["decoded_duration_s"].sum() / 3600.0),
        )
        thresholds[tid] = float(m["deployment_threshold"])
        per_target[tid] = m
        if m["average_precision"] is not None:
            aps.append(float(m["average_precision"]))

    ci = cluster_bootstrap_macro_ap(
        oof_df,
        prob_col="prob",
        group_col=eff_group_col,
        replicates=cfg.bootstrap_replicates,
        seed=cfg.seed,
    )
    excl_ids = set(candidate_excluded_ids or set())
    if "possible_overlap_cross_split" in oof_df.columns:
        excl_ids |= set(oof_df.loc[oof_df["possible_overlap_cross_split"].astype(bool), "instance_id"].astype(str))
    overlap_sens = evaluate_full_and_candidate_clean(oof_df, prob_col="prob", candidate_excluded_ids=excl_ids, thresholds=thresholds)
    cohort_res = compute_cohort_metrics(oof_df, prob_col="prob")
    support_summary = {
        "per_target_per_fold": [
            {
                "target_id": str(tid),
                "development_fold": int(fold),
                "positive_groups": int(g.loc[g["y"] == 1, eff_group_col].nunique()),
                "negative_groups": int(g.loc[g["y"] == 0, eff_group_col].nunique()),
            }
            for (tid, fold), g in oof_df.groupby(["target_id", eff_fold_col], sort=True)
        ],
        "per_target_per_cohort": [
            {
                "target_id": str(tid),
                "source_cohort": str(cohort),
                "positive_groups": int(g.loc[g["y"] == 1, eff_group_col].nunique()),
                "negative_groups": int(g.loc[g["y"] == 0, eff_group_col].nunique()),
            }
            for (tid, cohort), g in oof_df.groupby(["target_id", "source_cohort"], sort=True)
        ],
    }

    shortcut_comp: dict[str, Any] = {"status": "no_baseline_supplied"}
    shortcut_gate: dict[str, Any] = {"status": "inconclusive_no_baseline", "passed": False}
    within_cohort_comp: dict[str, Any] = {"status": "no_baseline_supplied", "passed": False}
    if baseline_oof_df is not None:
        merged = validate_baseline_oof_against_eval(
            oof_df,
            baseline_oof_df,
            baseline_audit=baseline_audit,
            expected_dataset_manifest_sha256=cfg.dataset_manifest_sha256,
            expected_dataset_release_id=cfg.dataset_release_id,
            expected_dataset_schema_version=cfg.dataset_schema_version,
            expected_policy_hashes=dict(cfg.policy_versions_and_hashes),
            expected_overlay_manifest_sha256=cfg.overlay_manifest_sha256,
            expected_grouping_overlay_version=cfg.grouping_overlay_version,
        )
        is_xc_only_base = bool(
            isinstance(baseline_audit, dict)
            and (
                str(baseline_audit.get("baseline_id") or "").startswith("within_xc_")
                or str(baseline_audit.get("cohort_scope") or "") == "xeno-canto"
            )
        )
        if is_xc_only_base:
            shortcut_comp = {"status": "not_applicable_xc_only_baseline", "baseline_id": str(baseline_audit.get("baseline_id"))}
            xc = merged.copy()
        else:
            shortcut_comp = paired_cluster_bootstrap_delta_ap(
                merged,
                model_prob_col="prob",
                baseline_prob_col="base_prob",
                replicates=cfg.bootstrap_replicates,
                seed=cfg.seed,
            )
            xc = merged[merged["source_cohort"].astype(str) == "xeno-canto"].copy()
        within_delta = paired_cluster_bootstrap_delta_ap(
            xc,
            model_prob_col="prob",
            baseline_prob_col="base_prob",
            replicates=cfg.bootstrap_replicates,
            seed=cfg.seed,
        ) if not xc.empty else {"status": "insufficient_xeno_canto_rows"}
        within_cohort_comp = {
            **evaluate_shortcut_gate(within_delta, practical_delta_macro_ap=practical_delta_macro_ap),
            "status": within_delta.get("status"),
            "paired_comparison": within_delta,
            "cohort": "xeno-canto",
            "baseline_id": str(baseline_audit.get("baseline_id") or "") if isinstance(baseline_audit, dict) else None,
        }
        use_xc_gate = bool(
            is_xc_only_base
            or cfg.primary_metric == "within_xc_macro_average_precision"
            or cfg.threshold_source == "xeno-canto_oof_only"
        )
        shortcut_gate = evaluate_shortcut_gate(
            within_delta if use_xc_gate else shortcut_comp,
            practical_delta_macro_ap=practical_delta_macro_ap,
        )

    xc_primary_eval: dict[str, Any] | None = None
    xc_primary_headline: dict[str, Any] | None = None
    if "source_cohort" in oof_df.columns and (oof_df["source_cohort"].astype(str) == "xeno-canto").any():
        xc_primary_eval = evaluate_xc_primary_and_cross_source(
            oof_df,
            threshold_method=str(cfg.threshold_method),
            fold_col=eff_fold_col,
            cluster_col=eff_group_col,
            rw_stream_col="rw_stream_key" if "rw_stream_key" in oof_df.columns else None,
            bootstrap_replicates=cfg.bootstrap_replicates,
            seed=cfg.seed,
        )
        xc_primary_headline = make_xc_primary_headline_summary(xc_primary_eval)

    v2_thresholds_active = bool(
        xc_primary_eval is not None
        and (
            cfg.threshold_source == "xeno-canto_oof_only"
            or cfg.primary_metric == "within_xc_macro_average_precision"
            or cfg.overlay_manifest_sha256 is not None
        )
    )
    canonical_thresholds = (
        dict(xc_primary_headline["xc_thresholds"])
        if v2_thresholds_active and xc_primary_headline is not None
        else dict(thresholds)
    )
    canonical_threshold_source = "xeno-canto_oof_only" if v2_thresholds_active else "pooled_oof_legacy"

    summary = {
        "experiment_id": cfg.experiment_id,
        "model_family": cfg.model_family,
        "pooling_mode": cfg.pooling_mode,
        "seed": int(cfg.seed),
        "device": str(resolve_training_device(cfg.device)),
        "n_seeds": 1,
        "kd_weight": float(cfg.kd_weight),
        "kd_temperature": float(cfg.kd_temperature),
        "balancing_strategy": str(cfg.balancing_strategy),
        "threshold_method": str(cfg.threshold_method),
        "threshold_eval_mode": "nested_out_of_fold",
        "threshold_source": canonical_threshold_source,
        "primary_metric": str(cfg.primary_metric),
        "headline_evaluation_protocol": (
            "within_xc_primary_separate_cross_source_v2" if xc_primary_eval is not None else "legacy_pooled_no_xc_cohort"
        ),
        "primary_within_xc_headline": xc_primary_headline,
        "xc_primary_and_cross_source": xc_primary_eval,
        "pooled_is_headline_metric": False,
        "grouping_overlay_version": cfg.grouping_overlay_version,
        "overlay_manifest_sha256": cfg.overlay_manifest_sha256,
        "group_key": cfg.group_key,
        "fold_col": cfg.fold_col,
        "dataset_release_id": cfg.dataset_release_id,
        "dataset_manifest_sha256": cfg.dataset_manifest_sha256,
        "dataset_schema_version": cfg.dataset_schema_version,
        "split_fold_protocol": cfg.split_fold_protocol,
        "policy_versions_and_hashes": dict(cfg.policy_versions_and_hashes),
        "augmentation_config": cfg.augmentation_config.to_dict() if cfg.augmentation_config is not None else None,
        "data_loading_report": data_loading_report,
        "folds": folds,
        "macro_average_precision": round(float(np.mean(aps)), 5) if aps else None,
        "within_xc_macro_average_precision": (
            xc_primary_headline["primary_xc_macro_ap"] if xc_primary_headline is not None else None
        ),
        "thresholds_oof": canonical_thresholds,
        "deployment_thresholds_oof": canonical_thresholds,
        "pooled_diagnostic_thresholds_oof": thresholds,
        "per_target": per_target,
        "cluster_bootstrap": ci,
        "overlap_sensitivity": overlap_sens,
        "source_confounding_warning": "Pooled scores may reflect source differences; inspect separate within-cohort metrics.",
        "cohort_metrics": cohort_res,
        "cross_target_diagnostics": cross_target_diagnostics(oof_df),
        "support_summary": support_summary,
        "shortcut_comparison": shortcut_comp,
        "shortcut_gate": shortcut_gate,
        "within_cohort_shortcut_comparison": within_cohort_comp,
        "fit_groups_by_fold": fit_groups_by_fold,
        "fold_summaries": fold_summaries,
        "checkpoint_hashes": fold_ckpt_hashes,
        "checkpoint_paths": fold_ckpt_paths,
        "fold_oof_bindings": fold_oof_bindings,
        "oof_predictions_path": str(oof_path),
        "oof_predictions_sha256": oof_sha,
        "window_predictions_count": len(win_rows),
    }
    atomic_write_json(output_dir / "cv_summary.json", summary)
    atomic_write_json(output_dir / "fit_groups_by_fold.json", fit_groups_by_fold)
    if win_rows:
        pd.DataFrame(win_rows).to_parquet(output_dir / "oof_window_predictions.parquet", index=False)

    md_lines = [
        f"# BioCASE MIL CV Summary — `{cfg.experiment_id}`",
        "",
        f"- **Model Family:** `{cfg.model_family}` | **Pooling:** `{cfg.pooling_mode}` | **Seed:** `{cfg.seed}` | **KD Weight:** `{cfg.kd_weight}`",
        f"- **Threshold Evaluation Mode:** `nested_out_of_fold` (`method={cfg.threshold_method}`)",
        *(
            [
                f"- **HEADLINE — Within-Xeno-canto Macro-AP:** `{xc_primary_headline['primary_xc_macro_ap']}` "
                f"(95% CI: `[{xc_primary_headline['primary_xc_ci_low']}, {xc_primary_headline['primary_xc_ci_high']}]`, XC-only thresholds: `{xc_primary_headline['xc_thresholds']}`)",
                f"- **Cross-Source Rwandan Recall (at XC thresholds):** `{xc_primary_headline['rw_recall_by_target']}`",
                f"- **Cross-Source ESC-50 FPR / FP-per-hour (at XC thresholds):** `{xc_primary_headline['esc50_fpr_by_target']}` / `{xc_primary_headline['esc50_fp_per_hour_by_target']}`",
                f"- **Secondary Pooled Diagnostic Macro-AP (NOT headline, source-confounded):** `{summary['macro_average_precision']}`",
            ]
            if xc_primary_headline is not None
            else [
                f"- **Pooled Diagnostic Macro-AP (NOT headline):** `{summary['macro_average_precision']}` (95% cluster-bootstrap CI: `[{ci.get('macro_ap', {}).get('ci_low')}, {ci.get('macro_ap', {}).get('ci_high')}]`)",
            ]
        ),
        f"- **Shortcut Gate:** `{shortcut_gate.get('status')}` (`passed={shortcut_gate.get('passed')}`)",
        f"- **Locked Test Accessed:** `False`",
        "",
    ]
    atomic_write_text(output_dir / "cv_summary.md", "\n".join(md_lines))
    return summary


MULTI_SEED_OOF_REQUIRED_COLS: tuple[str, ...] = ("instance_id", "target_id", "prob")
MULTI_SEED_OOF_KNOWN_METADATA_COLS: tuple[str, ...] = (
    "split_group_id",
    "development_fold",
    "v1_split_group_id",
    "v1_development_fold",
    "overlay_group_id",
    "overlay_development_fold",
    "rw_stream_key",
    "in_training_scope",
    "split_role",
    "source_cohort",
    "y",
    "decoded_duration_s",
    "possible_overlap_cross_split",
    "n_windows",
)


def _series_dtype_family(series: pd.Series) -> str:
    """Classify a pandas Series into a coarse dtype family for strict cross-seed schema checks."""
    if bool(series.isna().all()):
        return "all_null"
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
        return "string"
    return str(series.dtype)


def aggregate_multi_seed_oof(
    oof_dfs: list[pd.DataFrame],
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """Strictly align and average OOF probabilities across seeds WITHOUT dropping nullable metadata rows.

    Enforces exact column-set equality across all seeds (no silent column intersection/dropping),
    rejects unexpected extra columns and incompatible dtype families across seeds, validates exact
    `(instance_id, target_id)` key alignment and metadata equality (treating NaN == NaN), preserves
    nullable columns (such as `rw_stream_key`) and exact source-cohort counts, and averages `prob`
    strictly per aligned key.
    """
    if not oof_dfs:
        raise ValueError("Cannot aggregate multi-seed OOF: no seed OOF DataFrames supplied.")
    seed_labels = (
        [str(s) for s in seeds]
        if seeds is not None and len(seeds) == len(oof_dfs)
        else [f"idx_{i}" for i in range(len(oof_dfs))]
    )
    required = set(MULTI_SEED_OOF_REQUIRED_COLS)
    allowed_cols = required | set(MULTI_SEED_OOF_KNOWN_METADATA_COLS)
    aligned: list[pd.DataFrame] = []
    ref_keys: list[tuple[str, str]] | None = None
    ref_col_set: set[str] | None = None
    for label, df in zip(seed_labels, oof_dfs):
        missing_cols = sorted(required - set(df.columns))
        if missing_cols:
            raise ValueError(f"Seed {label} OOF missing required column(s): {missing_cols}")
        unexpected_cols = sorted(set(df.columns) - allowed_cols)
        if unexpected_cols:
            raise ValueError(
                f"Seed {label} OOF contains unexpected column(s) outside approved OOF schema: {unexpected_cols}."
            )
        cur_col_set = set(df.columns)
        if ref_col_set is None:
            ref_col_set = cur_col_set
        elif cur_col_set != ref_col_set:
            missing_vs_ref = sorted(ref_col_set - cur_col_set)
            extra_vs_ref = sorted(cur_col_set - ref_col_set)
            raise ValueError(
                f"Seed {label} OOF schema does not match seed {seed_labels[0]}: "
                f"missing={missing_vs_ref}, extra={extra_vs_ref}."
            )
        if df.empty:
            raise ValueError(f"Seed {label} OOF is empty.")
        work = df.copy()
        work["instance_id"] = work["instance_id"].astype(str)
        work["target_id"] = work["target_id"].astype(str)
        dup_mask = work.duplicated(subset=["instance_id", "target_id"], keep=False)
        if bool(dup_mask.any()):
            dup_sample = (
                work.loc[dup_mask, ["instance_id", "target_id"]]
                .drop_duplicates()
                .head(5)
                .to_dict(orient="records")
            )
            raise ValueError(
                f"Seed {label} OOF contains {int(dup_mask.sum())} duplicate (instance_id, target_id) row(s): "
                f"{dup_sample}."
            )
        probs = pd.to_numeric(work["prob"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(probs)) or bool(((probs < 0.0) | (probs > 1.0)).any()):
            raise ValueError(f"Seed {label} OOF contains invalid (non-finite or out-of-[0,1]) probabilities.")
        work["prob"] = probs
        work = work.sort_values(["instance_id", "target_id"], kind="mergesort").reset_index(drop=True)
        keys = list(zip(work["instance_id"].tolist(), work["target_id"].tolist()))
        if ref_keys is None:
            ref_keys = keys
        elif keys != ref_keys:
            ref_set = set(ref_keys)
            cur_set = set(keys)
            raise ValueError(
                f"Seed {label} OOF (instance_id, target_id) keys do not match seed {seed_labels[0]}: "
                f"missing={len(ref_set - cur_set)}, extra={len(cur_set - ref_set)}."
            )
        aligned.append(work)

    ref = aligned[0]
    metadata_cols = [c for c in MULTI_SEED_OOF_KNOWN_METADATA_COLS if c in ref.columns]
    for col in metadata_cols:
        ref_s = ref[col]
        ref_fam = _series_dtype_family(ref_s)
        for label, other in zip(seed_labels[1:], aligned[1:]):
            oth_s = other[col]
            oth_fam = _series_dtype_family(oth_s)
            if ref_fam != "all_null" and oth_fam != "all_null" and ref_fam != oth_fam:
                raise ValueError(
                    f"Seed {label} OOF column '{col}' dtype family '{oth_fam}' ({oth_s.dtype}) "
                    f"does not match seed {seed_labels[0]} dtype family '{ref_fam}' ({ref_s.dtype})."
                )
            if ref_fam == "all_null" and oth_fam == "all_null":
                continue
            if ref_fam == "numeric" and oth_fam == "numeric":
                r_arr = pd.to_numeric(ref_s, errors="coerce").to_numpy(dtype=np.float64)
                o_arr = pd.to_numeric(oth_s, errors="coerce").to_numpy(dtype=np.float64)
                equal_mask = (np.isnan(r_arr) & np.isnan(o_arr)) | np.isclose(r_arr, o_arr, rtol=1e-6, atol=1e-9)
            elif ref_fam == "bool" and oth_fam == "bool":
                equal_mask = ref_s.to_numpy(dtype=bool) == oth_s.to_numpy(dtype=bool)
            else:
                r_na = ref_s.isna().to_numpy()
                o_na = oth_s.isna().to_numpy()
                equal_mask = (r_na & o_na) | (~r_na & ~o_na & (ref_s.astype(str).to_numpy() == oth_s.astype(str).to_numpy()))
            if not bool(equal_mask.all()):
                bad_idx = int(np.flatnonzero(~equal_mask)[0])
                raise ValueError(
                    f"Seed {label} OOF metadata column '{col}' conflicts with seed {seed_labels[0]} "
                    f"at ({ref.at[bad_idx, 'instance_id']!r}, {ref.at[bad_idx, 'target_id']!r}): "
                    f"{oth_s.iat[bad_idx]!r} != {ref_s.iat[bad_idx]!r}."
                )

    out_cols = ["instance_id", "target_id", *metadata_cols]
    agg_oof = ref[out_cols].copy()
    prob_matrix = np.stack([df["prob"].to_numpy(dtype=np.float64) for df in aligned], axis=0)
    agg_oof["prob"] = np.mean(prob_matrix, axis=0)
    if len(agg_oof) != len(ref):
        raise ValueError(f"Multi-seed aggregation row count mismatch: expected {len(ref)}, got {len(agg_oof)}.")
    if "source_cohort" in ref.columns:
        ref_cohorts = ref["source_cohort"].astype(str).value_counts(dropna=False).sort_index().to_dict()
        agg_cohorts = agg_oof["source_cohort"].astype(str).value_counts(dropna=False).sort_index().to_dict()
        if ref_cohorts != agg_cohorts:
            raise ValueError(
                f"Multi-seed aggregation altered source_cohort counts: expected {ref_cohorts}, got {agg_cohorts}."
            )
    return agg_oof


def run_multi_seed_mil_cv(
    all_samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    base_cfg: MILTrainConfig,
    seeds: list[int],
    output_dir: Path,
    resume: bool = False,
    baseline_oof_df: pd.DataFrame | None = None,
    baseline_audit: dict[str, Any] | None = None,
    practical_delta_macro_ap: float | None = None,
    candidate_excluded_ids: set[str] | None = None,
    train_samples_override_by_fold: dict[int, list[BagTensorSample]] | None = None,
    data_loading_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute genuine multi-seed CV runs and aggregate mean OOF predictions & across-seed statistics."""
    clean_seeds = [int(s) for s in seeds]
    if not clean_seeds or len(set(clean_seeds)) != len(clean_seeds):
        raise ValueError(f"Expected non-empty unique seed list; got {seeds!r}.")
    if len(clean_seeds) == 1:
        single_cfg = MILTrainConfig(**{**base_cfg.__dict__, "seed": clean_seeds[0]})
        return run_mil_cross_validation(
            all_samples,
            model_factory,
            single_cfg,
            output_dir,
            resume=resume,
            baseline_oof_df=baseline_oof_df,
            baseline_audit=baseline_audit,
            practical_delta_macro_ap=practical_delta_macro_ap,
            candidate_excluded_ids=candidate_excluded_ids,
            train_samples_override_by_fold=train_samples_override_by_fold,
            data_loading_report=data_loading_report,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    seed_results: list[dict[str, Any]] = []
    oof_dfs: list[pd.DataFrame] = []
    seed_aps: list[float] = []
    for s in clean_seeds:
        s_cfg = MILTrainConfig(**{**base_cfg.__dict__, "seed": s, "experiment_id": f"{base_cfg.experiment_id}_s{s}"})
        s_dir = output_dir / f"seed_{s}"
        s_res = run_mil_cross_validation(
            all_samples,
            model_factory,
            s_cfg,
            s_dir,
            resume=resume,
            baseline_oof_df=baseline_oof_df,
            baseline_audit=baseline_audit,
            practical_delta_macro_ap=practical_delta_macro_ap,
            candidate_excluded_ids=candidate_excluded_ids,
            train_samples_override_by_fold=train_samples_override_by_fold,
            data_loading_report=data_loading_report,
        )
        seed_results.append(
            {
                "seed": s,
                "macro_average_precision": s_res["macro_average_precision"],
                "shortcut_gate": s_res["shortcut_gate"],
                "summary_path": str(s_dir / "cv_summary.json"),
                "oof_predictions_path": s_res["oof_predictions_path"],
                "oof_predictions_sha256": s_res["oof_predictions_sha256"],
                "fold_oof_bindings": s_res["fold_oof_bindings"],
                "checkpoint_hashes": s_res["checkpoint_hashes"],
            }
        )
        if s_res["macro_average_precision"] is not None:
            seed_aps.append(float(s_res["macro_average_precision"]))
        oof_dfs.append(pd.read_parquet(s_res["oof_predictions_path"]))

    # Ensemble/mean OOF probability across seeds strictly on aligned keys (never drop nullable rw_stream_key rows).
    agg_oof = aggregate_multi_seed_oof(oof_dfs, seeds=clean_seeds)
    agg_oof_path = output_dir / "oof_predictions.parquet"
    agg_oof.to_parquet(agg_oof_path, index=False)

    per_target: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    aps: list[float] = []
    for tid in sorted(agg_oof["target_id"].unique().tolist()):
        tdf = agg_oof[agg_oof["target_id"] == tid]
        m = compute_nested_oof_threshold_metrics(
            tdf,
            method=str(base_cfg.threshold_method),
            n_groups=int(tdf["split_group_id"].nunique()),
            eligible_hours=float(tdf["decoded_duration_s"].sum() / 3600.0),
        )
        per_target[tid] = m
        thresholds[tid] = float(m["deployment_threshold"])
        if m["average_precision"] is not None:
            aps.append(float(m["average_precision"]))

    ci = cluster_bootstrap_macro_ap(agg_oof, prob_col="prob", replicates=base_cfg.bootstrap_replicates, seed=clean_seeds[0])
    support_summary = {
        "per_target_per_fold": [
            {
                "target_id": str(tid),
                "development_fold": int(fold),
                "positive_groups": int(g.loc[g["y"] == 1, "split_group_id"].nunique()),
                "negative_groups": int(g.loc[g["y"] == 0, "split_group_id"].nunique()),
            }
            for (tid, fold), g in agg_oof.groupby(["target_id", "development_fold"], sort=True)
        ],
        "per_target_per_cohort": [
            {
                "target_id": str(tid),
                "source_cohort": str(cohort),
                "positive_groups": int(g.loc[g["y"] == 1, "split_group_id"].nunique()),
                "negative_groups": int(g.loc[g["y"] == 0, "split_group_id"].nunique()),
            }
            for (tid, cohort), g in agg_oof.groupby(["target_id", "source_cohort"], sort=True)
        ],
    }
    shortcut_comp: dict[str, Any] = {"status": "no_baseline_supplied"}
    shortcut_gate: dict[str, Any] = {"status": "inconclusive_no_baseline", "passed": False}
    within_cohort_comp: dict[str, Any] = {"status": "no_baseline_supplied", "passed": False}
    if baseline_oof_df is not None:
        merged = validate_baseline_oof_against_eval(
            agg_oof,
            baseline_oof_df,
            baseline_audit=baseline_audit,
            expected_dataset_manifest_sha256=base_cfg.dataset_manifest_sha256,
            expected_dataset_release_id=base_cfg.dataset_release_id,
            expected_dataset_schema_version=base_cfg.dataset_schema_version,
            expected_policy_hashes=dict(base_cfg.policy_versions_and_hashes),
            expected_overlay_manifest_sha256=base_cfg.overlay_manifest_sha256,
            expected_grouping_overlay_version=base_cfg.grouping_overlay_version,
        )
        is_xc_only_base = bool(
            isinstance(baseline_audit, dict)
            and (
                str(baseline_audit.get("baseline_id") or "").startswith("within_xc_")
                or str(baseline_audit.get("cohort_scope") or "") == "xeno-canto"
            )
        )
        if is_xc_only_base:
            shortcut_comp = {"status": "not_applicable_xc_only_baseline", "baseline_id": str(baseline_audit.get("baseline_id"))}
            xc = merged.copy()
        else:
            shortcut_comp = paired_cluster_bootstrap_delta_ap(
                merged,
                model_prob_col="prob",
                baseline_prob_col="base_prob",
                replicates=base_cfg.bootstrap_replicates,
                seed=clean_seeds[0],
            )
            xc = merged[merged["source_cohort"].astype(str) == "xeno-canto"].copy()
        within_delta = paired_cluster_bootstrap_delta_ap(
            xc,
            model_prob_col="prob",
            baseline_prob_col="base_prob",
            replicates=base_cfg.bootstrap_replicates,
            seed=clean_seeds[0],
        ) if not xc.empty else {"status": "insufficient_xeno_canto_rows"}
        within_cohort_comp = {
            **evaluate_shortcut_gate(within_delta, practical_delta_macro_ap=practical_delta_macro_ap),
            "status": within_delta.get("status"),
            "paired_comparison": within_delta,
            "cohort": "xeno-canto",
            "baseline_id": str(baseline_audit.get("baseline_id") or "") if isinstance(baseline_audit, dict) else None,
        }
        use_xc_gate = bool(
            is_xc_only_base
            or base_cfg.primary_metric == "within_xc_macro_average_precision"
            or base_cfg.threshold_source == "xeno-canto_oof_only"
        )
        shortcut_gate = evaluate_shortcut_gate(
            within_delta if use_xc_gate else shortcut_comp,
            practical_delta_macro_ap=practical_delta_macro_ap,
        )

    ms_xc_primary_eval: dict[str, Any] | None = None
    ms_xc_primary_headline: dict[str, Any] | None = None
    if "source_cohort" in agg_oof.columns and (agg_oof["source_cohort"].astype(str) == "xeno-canto").any():
        ms_xc_primary_eval = evaluate_xc_primary_and_cross_source(
            agg_oof,
            threshold_method=str(base_cfg.threshold_method),
            fold_col="development_fold",
            cluster_col="split_group_id",
            rw_stream_col="rw_stream_key" if "rw_stream_key" in agg_oof.columns else None,
            bootstrap_replicates=base_cfg.bootstrap_replicates,
            seed=clean_seeds[0],
        )
        ms_xc_primary_headline = make_xc_primary_headline_summary(ms_xc_primary_eval)

    ms_v2_thresholds_active = bool(
        ms_xc_primary_eval is not None
        and (
            base_cfg.threshold_source == "xeno-canto_oof_only"
            or base_cfg.primary_metric == "within_xc_macro_average_precision"
            or base_cfg.overlay_manifest_sha256 is not None
        )
    )
    ms_canonical_thresholds = (
        dict(ms_xc_primary_headline["xc_thresholds"])
        if ms_v2_thresholds_active and ms_xc_primary_headline is not None
        else dict(thresholds)
    )
    ms_canonical_threshold_source = "xeno-canto_oof_only" if ms_v2_thresholds_active else "pooled_oof_legacy"

    summary = {
        "experiment_id": base_cfg.experiment_id,
        "model_family": base_cfg.model_family,
        "pooling_mode": base_cfg.pooling_mode,
        "seeds": clean_seeds,
        "n_seeds": len(clean_seeds),
        "headline_evaluation_protocol": (
            "within_xc_primary_separate_cross_source_v2" if ms_xc_primary_eval is not None else "legacy_pooled_no_xc_cohort"
        ),
        "primary_metric": str(base_cfg.primary_metric),
        "primary_within_xc_headline": ms_xc_primary_headline,
        "xc_primary_and_cross_source": ms_xc_primary_eval,
        "pooled_is_headline_metric": False,
        "grouping_overlay_version": base_cfg.grouping_overlay_version,
        "overlay_manifest_sha256": base_cfg.overlay_manifest_sha256,
        "group_key": base_cfg.group_key,
        "fold_col": base_cfg.fold_col,
        "cohort_metrics": compute_cohort_metrics(agg_oof, prob_col="prob"),
        "cross_target_diagnostics": cross_target_diagnostics(agg_oof),
        "seed_summaries": seed_results,
        "mean_seed_macro_ap": round(float(np.mean(seed_aps)), 5) if seed_aps else None,
        "std_seed_macro_ap": round(float(np.std(seed_aps)), 5) if seed_aps else None,
        "min_seed_macro_ap": round(float(np.min(seed_aps)), 5) if seed_aps else None,
        "max_seed_macro_ap": round(float(np.max(seed_aps)), 5) if seed_aps else None,
        "macro_average_precision": round(float(np.mean(aps)), 5) if aps else None,
        "within_xc_macro_average_precision": (
            ms_xc_primary_headline["primary_xc_macro_ap"] if ms_xc_primary_headline is not None else None
        ),
        "threshold_eval_mode": "nested_out_of_fold",
        "threshold_source": ms_canonical_threshold_source,
        "thresholds_oof": ms_canonical_thresholds,
        "deployment_thresholds_oof": ms_canonical_thresholds,
        "pooled_diagnostic_thresholds_oof": thresholds,
        "per_target": per_target,
        "cluster_bootstrap": ci,
        "shortcut_comparison": shortcut_comp,
        "shortcut_gate": shortcut_gate,
        "within_cohort_shortcut_comparison": within_cohort_comp,
        "support_summary": support_summary,
        "dataset_release_id": base_cfg.dataset_release_id,
        "dataset_manifest_sha256": base_cfg.dataset_manifest_sha256,
        "dataset_schema_version": base_cfg.dataset_schema_version,
        "split_fold_protocol": base_cfg.split_fold_protocol,
        "policy_versions_and_hashes": dict(base_cfg.policy_versions_and_hashes),
        "preprocessing_config": dict(base_cfg.preprocessing_config),
        "model_config": dict(base_cfg.model_config),
        "data_loading_report": data_loading_report,
        "folds": sorted({_sample_fold(b, base_cfg.fold_col) for b in all_samples if _sample_fold(b, base_cfg.fold_col) >= 0}),
        "oof_predictions_path": str(agg_oof_path),
    }
    atomic_write_json(output_dir / "cv_summary.json", summary)
    atomic_write_json(output_dir / "multi_seed_summary.json", summary)
    return summary
