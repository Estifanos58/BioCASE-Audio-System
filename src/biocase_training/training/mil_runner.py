"""Phase 4: Complete PyTorch MIL training, checkpoint/resume, validation, and sensitivity reporting."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from biocase_training.augmentation.fold_pool import apply_spec_augment
from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_cohort_metrics,
    evaluate_full_and_candidate_clean,
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
    select_oof_threshold,
)
from biocase_training.labels.policy import DEFAULT_TARGETS, TrainingLabelPolicy, derive_training_masks
from biocase_training.losses.masked_bce import masked_bce_with_logits_torch, validate_supervised_fold_support
from biocase_training.mil.pooling import compute_pooling_diagnostics
from biocase_training.registry.run_registry import (
    atomic_write_json,
    atomic_write_text,
    get_training_code_fingerprint,
    sha256_json,
)
from biocase_training.training.trainer import deterministic_group_epoch_order, load_torch_checkpoint, save_torch_checkpoint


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
    source_teacher_oof_sha256: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _collate_bags(batch: list[BagTensorSample], apply_spec_aug: bool, rng_seed: int) -> dict[str, Any]:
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

    for i, b in enumerate(batch):
        n = int(b.features.shape[0])
        feats = b.features
        if apply_spec_aug and feats.ndim == 3:
            aug_f = []
            for j in range(n):
                sp, _ = apply_spec_augment(feats[j], seed=rng_seed + i * 31 + j)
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
        "x": torch.tensor(x_arr, dtype=torch.float32),
        "valid_mask": torch.tensor(valid_arr, dtype=torch.bool),
        "y": torch.tensor(y_arr, dtype=torch.float32),
        "mask": torch.tensor(m_arr, dtype=torch.float32),
        "weights": torch.tensor(w_arr, dtype=torch.float32),
    }
    if kd_q is not None and kd_m is not None:
        out["kd_targets"] = torch.tensor(kd_q, dtype=torch.float32)
        out["kd_mask"] = torch.tensor(kd_m, dtype=torch.float32)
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


def _predict_bags(
    model: Any,
    samples: list[BagTensorSample],
    batch_size: int,
    require_window_logits: bool = False,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray | None]]:
    """Run deterministic eval forward pass; returns (bag_probs [M, C], attn_weights_list, win_probs_list).

    Never repeats bag probabilities across windows: when a model does not expose genuine
    per-window logits, returns `None` for that bag (or raises ValueError if `require_window_logits=True`).
    """
    import torch

    model.eval()
    all_probs: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    all_win_probs: list[np.ndarray | None] = []
    with torch.no_grad():
        for start in range(0, len(samples), max(1, int(batch_size))):
            sub = samples[start : start + max(1, int(batch_size))]
            col = _collate_bags(sub, apply_spec_aug=False, rng_seed=0)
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
) -> tuple[list[BagTensorSample], list[BagTensorSample]]:
    """Split training-fold samples into disjoint (inner_train, inner_val) by split_group_id ONLY."""
    groups = sorted({str(b.split_group_id) for b in train_samples})
    if len(groups) < 2:
        raise ValueError("Need >= 2 split_group_id values inside train fold for inner_group_val selection.")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(groups))
    n_val = max(1, min(len(groups) - 1, int(round(len(groups) * float(val_fraction)))))
    val_g = {groups[int(i)] for i in perm[:n_val]}
    inner_tr = [b for b in train_samples if str(b.split_group_id) not in val_g]
    inner_va = [b for b in train_samples if str(b.split_group_id) in val_g]
    # Guard against hard_group_id / session_cluster_id leakage inside the inner split
    for attr in ("hard_group_id", "session_cluster_id"):
        ov = {str(getattr(b, attr)) for b in inner_tr} & {str(getattr(b, attr)) for b in inner_va}
        if ov:
            # Pull overlapping clusters together into inner_va (or inner_tr if inner_va would become all)
            move_ids = {str(b.split_group_id) for b in inner_tr if str(getattr(b, attr)) in ov}
            cand_tr = [b for b in inner_tr if str(b.split_group_id) not in move_ids]
            if cand_tr:
                inner_tr = cand_tr
                inner_va = [b for b in train_samples if str(b.split_group_id) not in {str(x.split_group_id) for x in inner_tr}]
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
    for attr in ("split_group_id", "hard_group_id", "session_cluster_id"):
        ov = {str(getattr(b, attr)) for b in train_samples} & {str(getattr(b, attr)) for b in val_samples}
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
        )
    else:
        fit_samples = list(train_samples)
        inner_val_samples = []

    # Fail closed if any target lacks both classes in the fitting set
    y_tr = np.stack([b.y for b in fit_samples], axis=0)
    m_tr = np.stack([b.mask for b in fit_samples], axis=0)
    support = validate_supervised_fold_support(y_tr, m_tr, cfg.target_ids, min_pos=min_pos_per_target, min_neg=min_neg_per_target)

    torch.manual_seed(int(cfg.seed) + int(held_out_fold))
    np.random.seed(int(cfg.seed) + int(held_out_fold))

    model = model_factory()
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

    # Index fit_samples ONLY by split_group_id for group-level epoch shuffling
    by_group: dict[str, list[BagTensorSample]] = {}
    for b in fit_samples:
        by_group.setdefault(b.split_group_id, []).append(b)
    all_groups = list(by_group.keys())

    bs = max(1, int(cfg.batch_size_bags))
    kd_w = float(cfg.kd_weight)
    kd_tau = max(1e-3, float(cfg.kd_temperature))

    for epoch in range(start_epoch, int(cfg.epochs)):
        model.train()
        g_order = deterministic_group_epoch_order(all_groups, seed=cfg.seed + held_out_fold, epoch=epoch)
        ordered_bags: list[BagTensorSample] = []
        for gid in g_order:
            ordered_bags.extend(sorted(by_group[gid], key=lambda x: x.instance_id))

        epoch_losses: list[float] = []
        for step_i, start in enumerate(range(0, len(ordered_bags), bs)):
            sub = ordered_bags[start : start + bs]
            col = _collate_bags(sub, apply_spec_aug=cfg.spec_augment_train_only, rng_seed=cfg.seed + epoch * 997 + step_i * 13)
            optimizer.zero_grad()
            logits, _ = model(col["x"], valid_mask=col["valid_mask"])
            loss = masked_bce_with_logits_torch(logits, col["y"], col["mask"], target_weights=col["weights"])

            if kd_w > 0.0 and "kd_targets" in col:
                raw_win_logits = _compute_window_logits_if_supported(model, col["x"], valid_mask=col["valid_mask"])
                if raw_win_logits is None:
                    raise ValueError(
                        f"Distillation (kd_weight={kd_w}) requires genuine per-window logits on '{type(model).__name__}'."
                    )
                win_logits = raw_win_logits / kd_tau
                valid_kd = col["kd_mask"] * col["valid_mask"].to(col["kd_mask"].dtype)
                kd_m = valid_kd.unsqueeze(-1).expand_as(win_logits)
                kd_bce = F.binary_cross_entropy_with_logits(win_logits, col["kd_targets"], reduction="none")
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
                "dataset_release_id": cfg.dataset_release_id,
                "dataset_manifest_sha256": cfg.dataset_manifest_sha256,
                "dataset_schema_version": cfg.dataset_schema_version,
                "split_fold_protocol": cfg.split_fold_protocol,
                "policy_versions_and_hashes": dict(cfg.policy_versions_and_hashes),
                "preprocessing_config": dict(cfg.preprocessing_config),
                "source_teacher_oof_sha256": cfg.source_teacher_oof_sha256,
                "held_out_fold": int(held_out_fold),
                "train_split_groups": sorted({str(b.split_group_id) for b in train_samples}),
                "val_split_groups": sorted({str(b.split_group_id) for b in val_samples}),
                "inner_val_split_groups": sorted({str(b.split_group_id) for b in inner_val_samples}),
                "checkpoint_selection_mode": sel_mode,
                "outer_val_used_for_selection": False,
                "best_val_ap": best_val_ap,
                "best_epoch": best_epoch,
                "history": history,
            },
        )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # Evaluate outer held-out fold ONCE strictly AFTER training & checkpoint selection are complete
    val_probs, val_weights, val_win_probs = _predict_bags(model, val_samples, batch_size=bs)
    oof_rows: list[dict[str, Any]] = []
    win_rows: list[dict[str, Any]] = []
    window_preds_available = True
    for idx, b in enumerate(val_samples):
        for c, tid in enumerate(cfg.target_ids):
            if float(b.mask[c]) <= 0.0:
                continue
            oof_rows.append(
                {
                    "instance_id": b.instance_id,
                    "split_group_id": b.split_group_id,
                    "development_fold": int(held_out_fold),
                    "split_role": b.split_role,
                    "source_cohort": b.source_cohort,
                    "target_id": tid,
                    "y": int(b.y[c]),
                    "prob": float(val_probs[idx, c]),
                    "decoded_duration_s": float(b.decoded_duration_s),
                    "possible_overlap_cross_split": bool(b.possible_overlap_cross_split),
                    "n_windows": int(b.features.shape[0]),
                }
            )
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
        for w_i in range(n_w):
            row_w: dict[str, Any] = {
                "window_id": str(b.window_ids[w_i]),
                "instance_id": b.instance_id,
                "development_fold": int(held_out_fold),
                "window_index": int(w_i),
                "start_s": float(b.window_starts_s[w_i]),
                "end_s": float(b.window_ends_s[w_i]),
                "is_zero_shot_native": False,
            }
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
        "train_split_groups": sorted({b.split_group_id for b in train_samples}),
        "data_manifest_hash": data_hash,
        "latest_checkpoint_json": str(ckpt_dir / "latest.json"),
    }


def run_mil_cross_validation(
    all_samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    cfg: MILTrainConfig,
    output_dir: Path,
    resume: bool = False,
    baseline_oof_df: pd.DataFrame | None = None,
    practical_delta_macro_ap: float | None = None,
    candidate_excluded_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Run complete frozen-fold MIL CV with OOF metrics, CIs, overlap sensitivity, and shortcut gate."""
    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in all_samples]), "run_mil_cross_validation")

    folds = sorted({int(b.development_fold) for b in all_samples if int(b.development_fold) >= 0})
    if len(folds) < 2:
        raise ValueError(f"Need >= 2 frozen development folds for CV; found {folds}.")

    oof_rows: list[dict[str, Any]] = []
    win_rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    fit_groups_by_fold: dict[str, list[str]] = {}

    for f in folds:
        tr = [b for b in all_samples if int(b.development_fold) != f]
        va = [b for b in all_samples if int(b.development_fold) == f]
        res = train_single_fold_mil(tr, va, model_factory, cfg, output_dir, held_out_fold=f, resume=resume)
        oof_rows.extend(res["oof_rows"])
        win_rows.extend(res["window_rows"])
        fit_groups_by_fold[str(f)] = res["train_split_groups"]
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

    thresholds: dict[str, float] = {}
    per_target: dict[str, Any] = {}
    aps: list[float] = []
    for tid in sorted(oof_df["target_id"].unique().tolist()):
        tdf = oof_df[oof_df["target_id"] == tid]
        th = select_oof_threshold(tdf["y"].to_numpy(), tdf["prob"].to_numpy(), split_roles=tdf["split_role"])
        thresholds[tid] = th
        m = compute_binary_target_metrics(
            tdf["y"].to_numpy(),
            tdf["prob"].to_numpy(),
            threshold=th,
            n_groups=int(tdf["split_group_id"].nunique()),
            eligible_hours=float(tdf["decoded_duration_s"].sum() / 3600.0),
        )
        per_target[tid] = m
        if m["average_precision"] is not None:
            aps.append(float(m["average_precision"]))

    ci = cluster_bootstrap_macro_ap(oof_df, prob_col="prob", replicates=cfg.bootstrap_replicates, seed=cfg.seed)
    excl_ids = set(candidate_excluded_ids or set())
    if "possible_overlap_cross_split" in oof_df.columns:
        excl_ids |= set(oof_df.loc[oof_df["possible_overlap_cross_split"].astype(bool), "instance_id"].astype(str))
    overlap_sens = evaluate_full_and_candidate_clean(oof_df, prob_col="prob", candidate_excluded_ids=excl_ids, thresholds=thresholds)
    cohort_res = compute_cohort_metrics(oof_df, prob_col="prob")

    shortcut_comp: dict[str, Any] = {"status": "no_baseline_supplied"}
    shortcut_gate: dict[str, Any] = {"status": "inconclusive_no_baseline", "passed": False}
    if baseline_oof_df is not None and not baseline_oof_df.empty:
        merged = oof_df.merge(
            baseline_oof_df[["instance_id", "target_id", "prob"]].rename(columns={"prob": "base_prob"}),
            on=["instance_id", "target_id"],
            how="inner",
        )
        if not merged.empty:
            shortcut_comp = paired_cluster_bootstrap_delta_ap(
                merged,
                model_prob_col="prob",
                baseline_prob_col="base_prob",
                replicates=cfg.bootstrap_replicates,
                seed=cfg.seed,
            )
            shortcut_gate = evaluate_shortcut_gate(shortcut_comp, practical_delta_macro_ap=practical_delta_macro_ap)

    summary = {
        "experiment_id": cfg.experiment_id,
        "model_family": cfg.model_family,
        "pooling_mode": cfg.pooling_mode,
        "seed": int(cfg.seed),
        "kd_weight": float(cfg.kd_weight),
        "dataset_release_id": cfg.dataset_release_id,
        "dataset_manifest_sha256": cfg.dataset_manifest_sha256,
        "dataset_schema_version": cfg.dataset_schema_version,
        "split_fold_protocol": cfg.split_fold_protocol,
        "policy_versions_and_hashes": dict(cfg.policy_versions_and_hashes),
        "folds": folds,
        "macro_average_precision": round(float(np.mean(aps)), 5) if aps else None,
        "thresholds_oof": thresholds,
        "per_target": per_target,
        "cluster_bootstrap": ci,
        "overlap_sensitivity": overlap_sens,
        "cohort_metrics": cohort_res,
        "shortcut_comparison": shortcut_comp,
        "shortcut_gate": shortcut_gate,
        "fit_groups_by_fold": fit_groups_by_fold,
        "fold_summaries": fold_summaries,
        "oof_predictions_path": str(oof_path),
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
        f"- **Macro-AP:** `{summary['macro_average_precision']}` (95% cluster-bootstrap CI: `[{ci.get('macro_ap', {}).get('ci_low')}, {ci.get('macro_ap', {}).get('ci_high')}]`)",
        f"- **Shortcut Gate:** `{shortcut_gate.get('status')}` (`passed={shortcut_gate.get('passed')}`)",
        f"- **Locked Test Accessed:** `False`",
        "",
    ]
    atomic_write_text(output_dir / "cv_summary.md", "\n".join(md_lines))
    return summary
