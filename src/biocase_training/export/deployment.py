"""Phase 9: Hardware decision gate and quantization drift reporting (ESP32 path)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


class HardwareGateBlockedError(RuntimeError):
    """Raised when final student architecture/quantization is attempted before hardware specs are frozen."""


@dataclass(frozen=True)
class HardwareDecisionSpec:
    """Required Phase 9 target hardware contract (left unset until board/mic/runtime are selected)."""

    board_variant: str | None = None
    flash_budget_kb: int | None = None
    tensor_arena_ram_kb: int | None = None
    psram_available_kb: int | None = None
    microphone_model: str | None = None
    inference_runtime: str | None = None
    max_window_latency_ms: float | None = None
    owner_approved: bool = False

    def validate(self) -> None:
        missing: list[str] = []
        if not self.owner_approved:
            missing.append("owner_approved=false")
        if not self.board_variant:
            missing.append("board_variant")
        if self.flash_budget_kb is None:
            missing.append("flash_budget_kb")
        if self.tensor_arena_ram_kb is None:
            missing.append("tensor_arena_ram_kb")
        if not self.microphone_model:
            missing.append("microphone_model")
        if not self.inference_runtime:
            missing.append("inference_runtime")
        if self.max_window_latency_ms is None:
            missing.append("max_window_latency_ms")
        if missing:
            raise HardwareGateBlockedError(
                "Phase 9 hardware decision gate blocked; unset/unapproved fields: " + ", ".join(missing)
            )


def compute_quantization_drift(
    fp32_probs: np.ndarray,
    quant_probs: np.ndarray,
    target_names: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Compare FP32 vs quantized (e.g. INT8) per-window/bag score drift per target."""
    a = np.asarray(fp32_probs, dtype=np.float64)
    b = np.asarray(quant_probs, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Quantization drift shape mismatch: fp32={a.shape}, quant={b.shape}.")
    diff = np.abs(a - b)
    per_target: dict[str, dict[str, float]] = {}
    for i, name in enumerate(target_names):
        d = diff[:, i]
        per_target[str(name)] = {
            "mean_abs_diff": round(float(d.mean()), 6),
            "p95_abs_diff": round(float(np.quantile(d, 0.95)), 6),
            "max_abs_diff": round(float(d.max()), 6),
            "corr": round(float(np.corrcoef(a[:, i], b[:, i])[0, 1]), 6)
            if np.std(a[:, i]) > 1e-12 and np.std(b[:, i]) > 1e-12
            else 1.0,
        }
    return {
        "overall_mean_abs_diff": round(float(diff.mean()), 6),
        "overall_max_abs_diff": round(float(diff.max()), 6),
        "per_target": per_target,
    }
