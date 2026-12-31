"""BioCASE v2.9.0 core module implementing all Phase 2 audit fixes.

Fixes addressed (isolated under v2.9.0 so historical v2.2-v2.8 reproduction is untouched):
  - A & B: Per-window 3-way sigmoid head + single deterministic pooling rule over REAL windows only
           (no untrained softmax attention; no repeat-to-6 padding mismatch).
  - C: Fixed predeclared epoch count + EMA weights (no best-epoch selection on the scored fold).
  - D: True weight + activation (+ optional INT32 bias) fake-quantization QAT with BatchNorm folding
       and persistent registered quantization range buffers (no discarded input-only act_clip_ema).
  - E: Per-species MixUp (pos if either known pos; neg only if both known neg; else unknown),
       probability-space teacher target mixing, and decoupled KD mask.
  - G: Stratified INT8 calibration across species, window positions, and training-side ESC-50
       background (training folds only) with full sample provenance.
  - H: Explicit teacher-leakage tagging ("none", "fold_excluded", "teacher-second-order-leak").
  - I: Seeding helper called before model instantiation and before every fold/seed.
  - J: True elementwise INT8 LSB parity statistics + explicit failing 1 LSB deployment gate.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any

import numpy as np

from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.losses.masked_bce import masked_bce_with_logits_torch

TARGETS_V290: tuple[str, ...] = tuple(DEFAULT_TARGETS)
VALID_POOLING_MODES_V290: tuple[str, ...] = ("mean", "max", "log_mean_exp")
VALID_TEACHER_LEAK_LABELS: tuple[str, ...] = ("none", "fold_excluded", "teacher-second-order-leak")
EXPECTED_OVERLAY_V210_SHA256 = "add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8"


def seed_everything_v290(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) BEFORE model construction."""
    import torch

    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ---------------------------------------------------------------------------
# A & B: Deterministic pooling over REAL (unpadded) windows only
# ---------------------------------------------------------------------------

def pool_window_logits_numpy(
    window_logits: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    mode: str = "mean",
    lme_temperature: float = 1.0,
) -> np.ndarray:
    """Pool [N_w, C] per-window logits into [C] bag logits over valid (real) windows only.

    Identical formula to `pool_window_logits_torch`, ensuring FP32/PTQ/QAT/TFLite/TFLM parity.
    """
    if mode not in VALID_POOLING_MODES_V290:
        raise ValueError(f"Unsupported pooling mode {mode!r}; allowed={VALID_POOLING_MODES_V290}")
    x = np.asarray(window_logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D [N_w, C] array, got shape {x.shape}.")
    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if m.shape[0] != x.shape[0]:
            raise ValueError(f"valid_mask length {m.shape[0]} != N_w {x.shape[0]}.")
        if not bool(m.any()):
            raise ValueError("valid_mask must contain at least one real window.")
        x = x[m]

    if mode == "mean":
        return x.mean(axis=0)
    if mode == "max":
        return x.max(axis=0)
    # log_mean_exp: tau * (logsumexp(x / tau) - log(N_real))
    tau = max(1e-4, float(lme_temperature))
    scaled = x / tau
    m_max = scaled.max(axis=0, keepdims=True)
    return tau * (m_max.squeeze(0) + np.log(np.mean(np.exp(scaled - m_max), axis=0)))


def pool_window_logits_torch(
    window_logits: Any,
    valid_mask: Any | None = None,
    *,
    mode: str = "mean",
    lme_temperature: float = 1.0,
) -> Any:
    """Pool [B, N_w, C] per-window logits into [B, C] bag logits over valid (real) windows only."""
    import torch

    if mode not in VALID_POOLING_MODES_V290:
        raise ValueError(f"Unsupported pooling mode {mode!r}; allowed={VALID_POOLING_MODES_V290}")
    if window_logits.ndim != 3 or window_logits.shape[1] == 0:
        raise ValueError(f"Expected non-empty 3D [B, N_w, C] tensor, got {tuple(window_logits.shape)}.")
    b, n, _ = window_logits.shape
    if valid_mask is None:
        mask = torch.ones((b, n), dtype=torch.bool, device=window_logits.device)
    else:
        mask = valid_mask.to(device=window_logits.device, dtype=torch.bool)
        if mask.shape != (b, n):
            raise ValueError(f"valid_mask shape {tuple(mask.shape)} != {(b, n)}.")
        if not bool(mask.any(dim=1).all()):
            raise ValueError("Every bag in batch must have at least one valid window.")

    mf = mask.unsqueeze(-1).to(dtype=window_logits.dtype)
    if mode == "mean":
        denom = mf.sum(dim=1).clamp_min(1.0)
        return (window_logits * mf).sum(dim=1) / denom
    if mode == "max":
        masked = window_logits.masked_fill(~mask.unsqueeze(-1), -1e9)
        return masked.max(dim=1).values
    tau = max(1e-4, float(lme_temperature))
    scaled = (window_logits / tau).masked_fill(~mask.unsqueeze(-1), -1e9)
    count = mf.sum(dim=1).clamp_min(1.0)
    return tau * (torch.logsumexp(scaled, dim=1) - torch.log(count))


# ---------------------------------------------------------------------------
# E: Per-species MixUp + consistent probability-space teacher mixing
# ---------------------------------------------------------------------------

def mixup_batch_v290(
    x: Any,
    y: Any,
    mask: Any,
    teacher_logits: Any | None,
    perm: Any,
    lam: float,
    *,
    kd_temp: float = 2.0,
) -> tuple[Any, Any, Any, Any | None]:
    """MixUp obeying Phase 2 per-species label rules:

      - Positive (1.0) if either source is a known positive.
      - Negative (0.0) only if both sources are known negatives.
      - Otherwise unknown (mask = 0.0).
      - Teacher targets are mixed consistently in probability space at temperature `kd_temp`
        and NEVER overwrite known hard labels.
    """
    import torch

    lam_f = float(lam)
    x_mix = lam_f * x + (1.0 - lam_f) * x[perm]

    m_a = mask > 0.0
    m_b = mask[perm] > 0.0
    pos_a = m_a & (y >= 0.5)
    pos_b = m_b & (y[perm] >= 0.5)
    neg_a = m_a & (y < 0.5)
    neg_b = m_b & (y[perm] < 0.5)

    is_pos = pos_a | pos_b
    is_neg = neg_a & neg_b
    m_mix = (is_pos | is_neg).to(dtype=mask.dtype)
    y_mix = is_pos.to(dtype=y.dtype)

    teacher_probs_mix = None
    if teacher_logits is not None:
        t = max(1e-4, float(kd_temp))
        pa = torch.sigmoid(teacher_logits / t)
        pb = torch.sigmoid(teacher_logits[perm] / t)
        teacher_probs_mix = lam_f * pa + (1.0 - lam_f) * pb

    return x_mix, y_mix, m_mix, teacher_probs_mix


def compute_kd_loss_v290(
    logits: Any,
    hard_targets: Any,
    hard_mask: Any,
    *,
    teacher_logits: Any | None = None,
    teacher_probs: Any | None = None,
    pos_weight: Any | None = None,
    kd_weight: float = 0.5,
    kd_temp: float = 2.0,
    focal_gamma: float = 1.5,
    allow_kd_on_unknown: bool = False,
    teacher_leak_label: str = "none",
) -> tuple[Any, dict[str, float]]:
    """Compute masked supervised loss + decoupled soft-KD loss (never applying pos_weight to KD).

    If `allow_kd_on_unknown=True` (must be authorized in v2.9.0 authorization.yaml), KD supplies
    targets for species whose hard label is unknown without altering `hard_targets`/`hard_mask`.
    If `allow_kd_on_unknown=False`, KD applies only where `hard_mask > 0`.
    """
    import torch
    import torch.nn.functional as F

    if teacher_leak_label not in VALID_TEACHER_LEAK_LABELS:
        raise ValueError(f"Invalid teacher_leak_label {teacher_leak_label!r}; allowed={VALID_TEACHER_LEAK_LABELS}")

    loss_sup = masked_bce_with_logits_torch(
        logits, hard_targets, hard_mask, pos_weight=pos_weight, focal_gamma=focal_gamma
    )
    use_kd = (float(kd_weight) > 0.0) and (teacher_logits is not None or teacher_probs is not None)
    if not use_kd:
        return loss_sup, {"loss_sup": float(loss_sup.detach().item()), "loss_kd": 0.0}
    if teacher_leak_label == "none":
        raise ValueError("Cannot apply KD when teacher_leak_label == 'none'; label teacher provenance explicitly.")

    t = max(1e-4, float(kd_temp))
    if teacher_probs is not None:
        soft_t = teacher_probs.to(dtype=logits.dtype)
    else:
        assert teacher_logits is not None
        soft_t = torch.sigmoid(teacher_logits.to(dtype=logits.dtype) / t)

    kd_el = F.binary_cross_entropy_with_logits(logits / t, soft_t, reduction="none") * (t ** 2)
    kd_mask = torch.ones_like(hard_mask, dtype=logits.dtype) if allow_kd_on_unknown else (hard_mask > 0.0).to(dtype=logits.dtype)
    loss_kd = (kd_el * kd_mask).sum() / kd_mask.sum().clamp_min(1.0)
    total = (1.0 - float(kd_weight)) * loss_sup + float(kd_weight) * loss_kd
    return total, {"loss_sup": float(loss_sup.detach().item()), "loss_kd": float(loss_kd.detach().item())}


# ---------------------------------------------------------------------------
# C: Fixed-epoch EMA weights (no best-epoch selection on scored fold)
# ---------------------------------------------------------------------------

class ModelEMA:
    """Exponential moving average of floating-point model parameters & buffers for fixed-epoch runs."""

    def __init__(self, model: Any, decay: float = 0.995) -> None:
        if not (0.0 < float(decay) < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}.")
        self.decay = float(decay)
        self.shadow: dict[str, Any] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self.updates = 0

    def update(self, model: Any) -> None:
        import torch

        self.updates += 1
        d = self.decay
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
                else:
                    self.shadow[k].copy_(v.detach())

    def apply_to(self, model: Any) -> None:
        model.load_state_dict(copy.deepcopy(self.shadow), strict=True)


# ---------------------------------------------------------------------------
# D: Genuine Weight + Activation (+ optional INT32 Bias) Fake-Quantization QAT
#    with exact BatchNorm folding matching TFLite export
# ---------------------------------------------------------------------------

def _calc_affine_qparams(min_val: float, max_val: float) -> tuple[float, int]:
    """Compute INT8 [-128, 127] affine (scale, zero_point) ensuring 0.0 is representable."""
    lo = min(float(min_val), 0.0)
    hi = max(float(max_val), 0.0)
    scale = max((hi - lo) / 255.0, 1e-8)
    zp = int(round(-128.0 - lo / scale))
    zp = max(-128, min(127, zp))
    return float(scale), zp


def _ste_fake_quant_affine_int8(x: Any, scale: float, zp: int) -> Any:
    import torch

    q = torch.clamp(torch.round(x / scale) + zp, -128.0, 127.0)
    dq = (q - zp) * scale
    return x + (dq - x).detach()


def _ste_fake_quant_sym_int8_per_channel(w: Any) -> tuple[Any, Any]:
    import torch

    dims = tuple(range(1, w.ndim))
    max_abs = w.detach().abs().amax(dim=dims, keepdim=True).clamp_min(1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(w / scale), -127.0, 127.0) * scale
    return w + (q - w).detach(), scale.reshape(-1)


def _ste_fake_quant_bias_int32(b: Any, bias_scale: Any) -> Any:
    import torch

    s = bias_scale.clamp_min(1e-12)
    q = torch.clamp(torch.round(b / s), -(2**31 - 1), 2**31 - 1) * s
    return b + (q - b).detach()


_QAT_CLASSES_CACHE: tuple[Any, Any, Any, Any, Any] | None = None


def _build_qat_classes() -> tuple[Any, Any, Any, Any, Any]:
    global _QAT_CLASSES_CACHE
    if _QAT_CLASSES_CACHE is not None:
        return _QAT_CLASSES_CACHE

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _FakeQuantAct(nn.Module):
        """Per-tensor affine INT8 activation fake-quantizer with persistent EMA range buffers."""

        def __init__(self, ema_momentum: float = 0.05) -> None:
            super().__init__()
            self.ema_momentum = float(ema_momentum)
            self.register_buffer("min_val", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("max_val", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("initialized", torch.tensor(0, dtype=torch.int64))
            self.register_buffer("scale", torch.tensor(1.0 / 255.0, dtype=torch.float32))
            self.register_buffer("zero_point", torch.tensor(-128, dtype=torch.int64))

        def observe(self, x: torch.Tensor) -> None:
            with torch.no_grad():
                cur_min = float(x.detach().min().item())
                cur_max = float(x.detach().max().item())
                if int(self.initialized.item()) == 0:
                    self.min_val.fill_(cur_min)
                    self.max_val.fill_(cur_max)
                    self.initialized.fill_(1)
                else:
                    m = self.ema_momentum
                    self.min_val.mul_(1.0 - m).add_(cur_min * m)
                    self.max_val.mul_(1.0 - m).add_(cur_max * m)
                s, zp = _calc_affine_qparams(float(self.min_val.item()), float(self.max_val.item()))
                self.scale.fill_(s)
                self.zero_point.fill_(zp)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.training or int(self.initialized.item()) == 0:
                if self.training:
                    self.observe(x)
            return _ste_fake_quant_affine_int8(x, float(self.scale.item()), int(self.zero_point.item()))

    class _FakeQuantAdd(nn.Module):
        """Quantization-aware elementwise ADD observing inputs & fake-quantizing output."""

        def __init__(self, ema_momentum: float = 0.05) -> None:
            super().__init__()
            self.act_fq = _FakeQuantAct(ema_momentum=ema_momentum)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.act_fq(a + b)

    class _FakeQuantMul(nn.Module):
        """Quantization-aware elementwise MUL (e.g., SE channel gating) fake-quantizing output."""

        def __init__(self, ema_momentum: float = 0.05) -> None:
            super().__init__()
            self.act_fq = _FakeQuantAct(ema_momentum=ema_momentum)

        def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return self.act_fq(a * b)

    class _FakeQuantConv2dBN(nn.Module):
        """Conv2d + BatchNorm2d with exact BN folding during forward, INT8 weights, optional INT32 bias, and INT8 output."""

        def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d | None = None, *, quantize_bias: bool = True) -> None:
            super().__init__()
            self.conv = conv
            self.bn = bn
            self.quantize_bias = bool(quantize_bias)
            self.in_scale_fallback = 1.0 / 127.0
            self.act_fq = _FakeQuantAct()

        def folded_params(self) -> tuple[torch.Tensor, torch.Tensor]:
            w = self.conv.weight
            b = self.conv.bias if self.conv.bias is not None else torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
            if self.bn is None:
                return w, b
            # Fold using detached running statistics updated just before calling folded_params()
            # in training mode (stable for small batches and consistent with eval/export folding).
            mean = self.bn.running_mean.detach() if self.training else self.bn.running_mean
            var = self.bn.running_var.detach() if self.training else self.bn.running_var
            inv_std = torch.rsqrt(var + self.bn.eps)
            gamma = self.bn.weight if self.bn.weight is not None else torch.ones_like(inv_std)
            beta = self.bn.bias if self.bn.bias is not None else torch.zeros_like(inv_std)
            scale_factor = gamma * inv_std
            w_fold = w * scale_factor.reshape(-1, 1, 1, 1)
            b_fold = (b - mean) * scale_factor + beta
            return w_fold, b_fold

        def forward(self, x: torch.Tensor, input_scale: float | None = None) -> torch.Tensor:
            if self.bn is not None and self.training:
                # Keep running stats updated cleanly while computing folded fake-quantized forward.
                with torch.no_grad():
                    y_fp = F.conv2d(
                        x, self.conv.weight, self.conv.bias,
                        self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups,
                    )
                    self.bn(y_fp)
            w_fold, b_fold = self.folded_params()
            w_q, w_scale = _ste_fake_quant_sym_int8_per_channel(w_fold)
            if self.quantize_bias:
                s_in = float(input_scale) if input_scale is not None else self.in_scale_fallback
                b_q = _ste_fake_quant_bias_int32(b_fold, w_scale * s_in)
            else:
                b_q = b_fold
            y = F.conv2d(
                x, w_q, b_q,
                self.conv.stride, self.conv.padding, self.conv.dilation, self.conv.groups,
            )
            return self.act_fq(y)

    class _FakeQuantLinear(nn.Module):
        """Linear with INT8 per-channel weights, optional INT32 bias, and INT8 output fake-quantization."""

        def __init__(self, linear: nn.Linear, *, quantize_bias: bool = True) -> None:
            super().__init__()
            self.linear = linear
            self.quantize_bias = bool(quantize_bias)
            self.in_scale_fallback = 1.0 / 127.0
            self.act_fq = _FakeQuantAct()

        def forward(self, x: torch.Tensor, input_scale: float | None = None) -> torch.Tensor:
            w_q, w_scale = _ste_fake_quant_sym_int8_per_channel(self.linear.weight)
            if self.linear.bias is not None:
                if self.quantize_bias:
                    s_in = float(input_scale) if input_scale is not None else self.in_scale_fallback
                    b_q = _ste_fake_quant_bias_int32(self.linear.bias, w_scale * s_in)
                else:
                    b_q = self.linear.bias
            else:
                b_q = None
            return self.act_fq(F.linear(x, w_q, b_q))

    _QAT_CLASSES_CACHE = (_FakeQuantAct, _FakeQuantConv2dBN, _FakeQuantLinear, _FakeQuantAdd, _FakeQuantMul)
    return _QAT_CLASSES_CACHE


class FakeQuantAct:
    def __new__(cls, ema_momentum: float = 0.05) -> Any:
        return _build_qat_classes()[0](ema_momentum=ema_momentum)


class FakeQuantConv2dBN:
    def __new__(cls, conv: Any, bn: Any | None = None, *, quantize_bias: bool = True) -> Any:
        return _build_qat_classes()[1](conv, bn, quantize_bias=quantize_bias)


class FakeQuantLinear:
    def __new__(cls, linear: Any, *, quantize_bias: bool = True) -> Any:
        return _build_qat_classes()[2](linear, quantize_bias=quantize_bias)


class FakeQuantAdd:
    def __new__(cls, ema_momentum: float = 0.05) -> Any:
        return _build_qat_classes()[3](ema_momentum=ema_momentum)


class FakeQuantMul:
    def __new__(cls, ema_momentum: float = 0.05) -> Any:
        return _build_qat_classes()[4](ema_momentum=ema_momentum)


# ---------------------------------------------------------------------------
# A & B: v2.9.0 per-window 3-way sigmoid student builder
# ---------------------------------------------------------------------------

def build_v290_student(
    encoder: Any,
    emb_dim: int,
    *,
    num_targets: int = len(TARGETS_V290),
    pooling_mode: str = "mean",
    lme_temperature: float = 1.0,
    dropout: float = 0.2,
) -> Any:
    """Wrap any encoder with a per-window 3-way sigmoid head + deterministic real-window pooling."""
    import torch
    import torch.nn as nn

    if pooling_mode not in VALID_POOLING_MODES_V290:
        raise ValueError(f"Invalid pooling_mode {pooling_mode!r}; allowed={VALID_POOLING_MODES_V290}")

    class _V290PerWindowStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = encoder
            self.emb_dim = int(emb_dim)
            self.pooling_mode = pooling_mode
            self.lme_temperature = float(lme_temperature)
            self.drop = nn.Dropout(p=float(dropout))
            self.head = nn.Linear(self.emb_dim, int(num_targets))

        def forward_encoder_single(self, x_nchw: torch.Tensor) -> torch.Tensor:
            y = self.encoder(x_nchw)
            return y.reshape(y.shape[0], -1)

        def forward_window_logits(
            self,
            x: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # x: [B, N_w, C, H, W] -> [B, N_w, num_targets]
            b, n, c, h, w = x.shape
            emb = self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)
            logits = self.head(self.drop(emb))
            if valid_mask is not None:
                m = valid_mask.to(device=logits.device, dtype=torch.bool).unsqueeze(-1)
                logits = torch.where(m, logits, logits.new_zeros(()))
            return logits

        def forward(
            self,
            x: torch.Tensor,
            valid_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            win_logits = self.forward_window_logits(x, valid_mask=valid_mask)
            bag_logits = pool_window_logits_torch(
                win_logits,
                valid_mask=valid_mask,
                mode=self.pooling_mode,
                lme_temperature=self.lme_temperature,
            )
            return bag_logits, win_logits

    return _V290PerWindowStudent().float()


# ---------------------------------------------------------------------------
# G: Stratified INT8 calibration across species, window positions, & background
# ---------------------------------------------------------------------------

def select_stratified_calibration_windows(
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    held_out_fold: int,
    *,
    max_samples: int = 240,
    seed: int = 202604,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Select training-only calibration windows stratified by species, window position, and ESC-50 background.

    Unlike v2.5-v2.8 (which always took window index 0), this rotates across window positions
    (first, middle, last, etc.) and records the exact (instance_id, window_index, stratum) list.
    """
    eligible: list[dict[str, Any]] = []
    for r in records:
        role = str(r.get("split_role", ""))
        cohort = str(r.get("source_cohort", ""))
        fold = int(r.get("development_fold", -1))
        if role in {"locked_test", "excluded", "unknown", "validation"}:
            continue
        if cohort == "xeno-canto" and fold != held_out_fold:
            eligible.append(r)
        elif cohort == "esc50" and bool(r.get("is_esc_train")) and not bool(r.get("is_esc_eval")):
            eligible.append(r)
    if not eligible:
        raise ValueError(f"No eligible training-only calibration records for held_out_fold={held_out_fold}.")

    rng = np.random.default_rng(int(seed) + int(held_out_fold))
    strata_buckets: dict[str, list[dict[str, Any]]] = {
        f"pos_{t}": [] for t in TARGETS_V290
    }
    strata_buckets["xc_clean_neg"] = []
    strata_buckets["esc50_train_bg"] = []

    for r in eligible:
        if str(r.get("source_cohort")) == "esc50":
            strata_buckets["esc50_train_bg"].append(r)
            continue
        y = r["y"]
        m = r["eval_mask"]
        matched_pos = False
        for ci, t in enumerate(TARGETS_V290):
            if float(m[ci]) > 0.0 and float(y[ci]) >= 0.5:
                strata_buckets[f"pos_{t}"].append(r)
                matched_pos = True
        if not matched_pos:
            strata_buckets["xc_clean_neg"].append(r)

    for bucket in strata_buckets.values():
        rng.shuffle(bucket)

    active_strata = [k for k, v in strata_buckets.items() if v]
    per_stratum = max(1, int(math.ceil(max_samples / max(1, len(active_strata)))))
    pos_counts: dict[str, int] = {k: 0 for k in active_strata}
    samples: list[np.ndarray] = []
    provenance: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    # Round-robin across strata and across window positions (first, middle, last, ...)
    cursors = {k: 0 for k in active_strata}
    while len(samples) < max_samples:
        added_any = False
        for sk in active_strata:
            if len(samples) >= max_samples:
                break
            if pos_counts[sk] >= per_stratum:
                continue
            bucket = strata_buckets[sk]
            if not bucket:
                continue
            idx = cursors[sk] % len(bucket)
            cursors[sk] += 1
            r = bucket[idx]
            iid = str(r["instance_id"])
            arr = specs[iid]
            n_w = int(arr.shape[0])
            # Cycle window position deterministically across first / middle / last / intermediate
            if n_w == 1:
                wi = 0
            elif n_w == 2:
                wi = pos_counts[sk] % 2
            else:
                order = [0, n_w - 1, n_w // 2] + [i for i in range(n_w) if i not in {0, n_w - 1, n_w // 2}]
                wi = order[pos_counts[sk] % n_w]
            if (iid, wi) in seen_keys and cursors[sk] <= len(bucket) * n_w:
                continue
            # Fail-closed contamination check
            if str(r.get("split_role")) in {"locked_test", "excluded", "validation"}:
                raise PermissionError(f"Forbidden calibration role: {iid} ({r.get('split_role')})")
            if str(r.get("source_cohort")) == "xeno-canto" and int(r["development_fold"]) == held_out_fold:
                raise PermissionError(f"Held-out fold leakage into calibration: {iid} fold={held_out_fold}")
            if str(r.get("source_cohort")) == "esc50" and bool(r.get("is_esc_eval")):
                raise PermissionError(f"ESC-50 eval leakage into calibration: {iid}")

            seen_keys.add((iid, wi))
            samples.append(arr[wi : wi + 1].astype(np.float32))
            provenance.append({
                "instance_id": iid,
                "window_index": int(wi),
                "n_windows": n_w,
                "stratum": sk,
                "source_cohort": str(r["source_cohort"]),
                "development_fold": int(r.get("development_fold", -1)),
                "is_esc_train": bool(r.get("is_esc_train", False)),
            })
            pos_counts[sk] += 1
            added_any = True
        if not added_any:
            break

    return samples, provenance


# ---------------------------------------------------------------------------
# J: True elementwise INT8 LSB parity stats & strict failing 1 LSB gate
# ---------------------------------------------------------------------------

def compute_lsb_parity_stats(
    tfl_outputs: list[np.ndarray],
    tflm_outputs: list[np.ndarray],
    *,
    tolerance_lsb: int = 1,
    first_diverging_op: str | None = None,
) -> dict[str, Any]:
    """Compute true elementwise INT8 LSB difference statistics (NOT mean of per-window maxima)."""
    if len(tfl_outputs) != len(tflm_outputs) or not tfl_outputs:
        raise ValueError("tfl_outputs and tflm_outputs must be non-empty equal-length lists.")
    all_diffs = []
    win_maxes = []
    for a, b in zip(tfl_outputs, tflm_outputs):
        da = np.asarray(a, dtype=np.int32).reshape(-1)
        db = np.asarray(b, dtype=np.int32).reshape(-1)
        if da.shape != db.shape:
            raise ValueError(f"Output shape mismatch: {da.shape} vs {db.shape}.")
        d = np.abs(da - db)
        all_diffs.append(d)
        win_maxes.append(int(d.max()))
    flat = np.concatenate(all_diffs, axis=0)
    max_lsb = int(flat.max())
    gate_passed = bool(max_lsb <= int(tolerance_lsb))
    return {
        "n_windows": len(tfl_outputs),
        "n_elements": int(flat.size),
        "tolerance_lsb": int(tolerance_lsb),
        "max_abs_lsb": max_lsb,
        "elementwise_mean_abs_lsb": round(float(flat.mean()), 4),
        "elementwise_median_abs_lsb": round(float(np.median(flat)), 4),
        "elementwise_p95_abs_lsb": round(float(np.percentile(flat, 95)), 4),
        "elementwise_p99_abs_lsb": round(float(np.percentile(flat, 99)), 4),
        "fraction_gt_tolerance_lsb": round(float((flat > int(tolerance_lsb)).mean()), 6),
        "mean_of_window_max_lsb_legacy": round(float(np.mean(win_maxes)), 4),
        "gate_passed": gate_passed,
        "status": "PASS" if gate_passed else "FAIL",
        "blocks_deployment_claims": not gate_passed,
        "first_diverging_op": first_diverging_op if not gate_passed else None,
    }


def evaluate_parity_gate(
    parity_stats: dict[str, Any],
    *,
    raise_on_fail: bool = False,
) -> dict[str, Any]:
    """Explicitly report PASS/FAIL for the 1 LSB parity gate; optionally fail closed."""
    if not parity_stats.get("gate_passed", False):
        msg = (
            f"PARITY GATE FAILED: max_abs_lsb={parity_stats.get('max_abs_lsb')} "
            f"> tolerance={parity_stats.get('tolerance_lsb')} "
            f"(elementwise_mean={parity_stats.get('elementwise_mean_abs_lsb')}, "
            f"first_diverging_op={parity_stats.get('first_diverging_op')}). "
            f"Deployment claims are BLOCKED."
        )
        out = dict(parity_stats, message=msg)
        if raise_on_fail:
            raise AssertionError(msg)
        return out
    return dict(parity_stats, message="PARITY GATE PASSED.")


# ---------------------------------------------------------------------------
# Strict nested metrics & paired cluster bootstrap over overlay_group_id
# ---------------------------------------------------------------------------

def _find_best_f1_thr_v290(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.05, 0.99, 189)
    scores = [float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)) for thr in grid]
    best = max(scores)
    tied = [float(t) for t, s in zip(grid, scores) if s >= best - 1e-12]
    return float(round(float(np.median(tied)), 4))


def compute_v290_masked_nested_metrics(
    y_all: np.ndarray,
    m_all: np.ndarray,
    p_all: np.ndarray,
    folds: np.ndarray,
    *,
    targets: tuple[str, ...] = TARGETS_V290,
) -> dict[str, Any]:
    """Compute masked metrics with strictly nested fold-held-out F1 thresholds."""
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

    aps, aucs, f1s_n = [], [], []
    per_sp: dict[str, Any] = {}
    thr_global: dict[str, float] = {}
    for ci, name in enumerate(targets):
        valid = m_all[:, ci] > 0.0
        yt = y_all[valid, ci].astype(int)
        yp = p_all[valid, ci].astype(float)
        fd = folds[valid]
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0

        nested_preds = np.zeros_like(yt)
        fold_thrs: dict[str, float] = {}
        for f in sorted(int(x) for x in np.unique(fd)):
            va = fd == f
            tr = ~va
            tf = _find_best_f1_thr_v290(yt[tr], yp[tr])
            fold_thrs[str(f)] = tf
            nested_preds[va] = (yp[va] >= tf).astype(int)

        f1_n = float(f1_score(yt, nested_preds, zero_division=0))
        tg = _find_best_f1_thr_v290(yt, yp)
        thr_global[name] = tg
        per_sp[name] = {
            "n_eval": int(valid.sum()),
            "n_pos": int(yt.sum()),
            "ap": round(ap, 5),
            "roc_auc": round(auc, 5),
            "f1_nested_oof": round(f1_n, 5),
            "precision_nested_oof": round(float(precision_score(yt, nested_preds, zero_division=0)), 5),
            "recall_nested_oof": round(float(recall_score(yt, nested_preds, zero_division=0)), 5),
            "brier": round(float(brier_score_loss(yt, yp)), 5),
            "nested_fold_thresholds": fold_thrs,
            "deployment_threshold_xc_oof": tg,
        }
        aps.append(ap)
        aucs.append(auc)
        f1s_n.append(f1_n)

    return {
        "within_xc_macro_ap": round(float(np.mean(aps)), 5),
        "within_xc_macro_f1_nested": round(float(np.mean(f1s_n)), 5),
        "within_xc_macro_roc_auc": round(float(np.mean(aucs)), 5),
        "thresholds_xc_oof": thr_global,
        "per_species": per_sp,
    }


def paired_group_bootstrap(
    y_all: np.ndarray,
    m_all: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    group_ids: list[str] | np.ndarray,
    *,
    metric_fn: Any | None = None,
    n_resamples: int = 1000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Paired cluster bootstrap over `overlay_group_id` for delta = metric(B) - metric(A)."""
    from sklearn.metrics import average_precision_score

    if metric_fn is None:
        def _macro_ap(y: np.ndarray, m: np.ndarray, p: np.ndarray) -> float:
            vals = []
            for c in range(y.shape[1]):
                v = m[:, c] > 0.0
                if len(np.unique(y[v, c])) > 1:
                    vals.append(float(average_precision_score(y[v, c], p[v, c])))
            return float(np.mean(vals)) if vals else 0.0
        metric_fn = _macro_ap

    g_arr = np.asarray(group_ids)
    uniq = sorted(set(g_arr.tolist()))
    g_to_idx = {g: np.where(g_arr == g)[0] for g in uniq}
    rng = np.random.default_rng(int(seed))
    obs_a = float(metric_fn(y_all, m_all, p_a))
    obs_b = float(metric_fn(y_all, m_all, p_b))
    deltas = []
    for _ in range(int(n_resamples)):
        sampled = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([g_to_idx[g] for g in sampled])
        deltas.append(float(metric_fn(y_all[idx], m_all[idx], p_b[idx]) - metric_fn(y_all[idx], m_all[idx], p_a[idx])))
    d_arr = np.asarray(deltas, dtype=np.float64)
    return {
        "metric_a": round(obs_a, 5),
        "metric_b": round(obs_b, 5),
        "delta_b_minus_a": round(obs_b - obs_a, 5),
        "ci_95_low": round(float(np.percentile(d_arr, 2.5)), 5),
        "ci_95_high": round(float(np.percentile(d_arr, 97.5)), 5),
        "prob_b_gt_a": round(float((d_arr > 0.0).mean()), 4),
        "n_groups": len(uniq),
        "n_resamples": int(n_resamples),
    }
