"""Numerically stable masked multi-label BCE loss with per-target masks and fold support guards."""

from __future__ import annotations

from typing import Any

import numpy as np


class SingleClassFoldError(ValueError):
    """Raised when a supervised target/fold lacks both positive and negative authorized bags."""


def validate_supervised_fold_support(
    targets: np.ndarray,
    masks: np.ndarray,
    target_names: list[str] | tuple[str, ...],
    min_pos: int = 1,
    min_neg: int = 1,
) -> dict[str, dict[str, Any]]:
    """Verify every target has >= min_pos positives and >= min_neg negatives among masked-in rows."""
    y = np.asarray(targets, dtype=np.float64)
    m = np.asarray(masks, dtype=np.float64) > 0.0
    if y.shape != m.shape:
        raise ValueError(f"targets shape {y.shape} != masks shape {m.shape}.")
    stats: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for c, name in enumerate(target_names):
        mc = m[:, c]
        yc = y[mc, c]
        if np.isnan(yc).any():
            raise ValueError(f"Masked-in NaN target detected for '{name}'.")
        pos = int((yc == 1.0).sum())
        neg = int((yc == 0.0).sum())
        stats[str(name)] = {"positives": pos, "negatives": neg, "masked_in": pos + neg, "masked_out": int((~mc).sum())}
        if pos < int(min_pos) or neg < int(min_neg):
            failures.append(f"{name}: pos={pos} (min={min_pos}), neg={neg} (min={min_neg})")
    if failures:
        raise SingleClassFoldError("Insufficient supervised class support: " + "; ".join(failures))
    return stats


def masked_bce_with_logits_numpy(
    logits: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
    target_weights: np.ndarray | None = None,
) -> tuple[float, dict[str, Any]]:
    """Compute numerically stable masked multi-label BCE loss in NumPy.

    Unknown/NaN target entries MUST have mask==0; they contribute strictly 0.0 to loss and gradients.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    m = np.asarray(masks, dtype=np.float64)
    if z.shape != y.shape or z.shape != m.shape:
        raise ValueError(f"Shape mismatch: logits={z.shape}, targets={y.shape}, masks={m.shape}.")
    w = np.ones_like(m) if target_weights is None else np.asarray(target_weights, dtype=np.float64)
    eff_w = np.where(m > 0.0, m * w, 0.0)
    # Replace NaNs on masked-out cells ONLY so 0 * NaN never poisons arithmetic.
    y_safe = np.where(m > 0.0, y, 0.0)
    if np.isnan(y_safe).any():
        raise ValueError("NaN target value found on an unmasked (mask > 0) entry.")

    # max(z, 0) - z*y + log(1 + exp(-|z|))
    bce = np.maximum(z, 0.0) - z * y_safe + np.log1p(np.exp(-np.abs(z)))
    weighted = bce * eff_w
    denom = float(eff_w.sum())
    if denom <= 0.0:
        return 0.0, {"active_weight_sum": 0.0, "active_entries": 0, "per_target_loss": []}
    per_t = []
    for c in range(z.shape[1]):
        dc = float(eff_w[:, c].sum())
        per_t.append(float(weighted[:, c].sum() / dc) if dc > 0.0 else None)
    return float(weighted.sum() / denom), {
        "active_weight_sum": denom,
        "active_entries": int((eff_w > 0.0).sum()),
        "per_target_loss": per_t,
    }


def masked_bce_with_logits_torch(
    logits: Any,
    targets: Any,
    masks: Any,
    target_weights: Any | None = None,
    pos_weight: Any | None = None,
    focal_gamma: float = 0.0,
) -> Any:
    """PyTorch masked multi-label BCE (optionally class-weighted/focal); recording-level, unknown-safe."""
    import torch
    import torch.nn.functional as F

    m = masks.to(dtype=logits.dtype)
    w = torch.ones_like(m) if target_weights is None else target_weights.to(dtype=logits.dtype)
    eff_w = torch.where(m > 0.0, m * w, torch.zeros_like(m))
    y_safe = torch.where(m > 0.0, targets.to(dtype=logits.dtype), torch.zeros_like(targets, dtype=logits.dtype))
    pw = pos_weight.to(device=logits.device, dtype=logits.dtype) if pos_weight is not None else None
    bce = F.binary_cross_entropy_with_logits(logits, y_safe, reduction="none", pos_weight=pw)
    gamma = float(focal_gamma)
    if gamma > 0.0:
        probs = torch.sigmoid(logits).detach()
        pt = torch.where(y_safe > 0.5, probs, 1.0 - probs).clamp(1e-6, 1.0 - 1e-6)
        bce = bce * ((1.0 - pt) ** gamma)
    denom = eff_w.sum()
    if denom.item() <= 0.0:
        return logits.sum() * 0.0
    return (bce * eff_w).sum() / denom
