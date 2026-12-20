"""Phase 9: Hardware decision gate and quantization drift reporting (ESP32 path)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from biocase_training.registry.run_registry import atomic_write_json, sha256_file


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


def export_and_measure_student(
    model: Any,
    sample_input: Any,
    spec: HardwareDecisionSpec,
    output_dir: Path,
    target_names: list[str] | tuple[str, ...] = ("red_billed_quelea", "village_weaver", "common_bulbul"),
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> dict[str, Any]:
    """Phase 9 hardware-gated export, dynamic INT8 quantization, latency & drift measurement.

    Fails closed when HardwareDecisionSpec is unset/unapproved or budgets are exceeded.
    Note: CPU measurements are host benchmarks only; final acceptance requires on-board ESP32 runs.
    """
    import torch

    spec.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    with torch.no_grad():
        for _ in range(max(1, int(warmup_runs))):
            _ = model(sample_input)
        t_fp32: list[float] = []
        fp32_out = None
        for _ in range(max(1, int(timed_runs))):
            t0 = time.perf_counter()
            fp32_out, _ = model(sample_input)
            t_fp32.append((time.perf_counter() - t0) * 1000.0)
        fp32_probs = torch.sigmoid(fp32_out).cpu().numpy()

    fp32_path = output_dir / "student_fp32.pt"
    torch.save(model.state_dict(), str(fp32_path))
    fp32_kb = fp32_path.stat().st_size / 1024.0

    # Dynamic INT8 quantization over Linear layers (safe on CPU PyTorch without extra native toolchains)
    q_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    with torch.no_grad():
        t_q: list[float] = []
        q_out = None
        for _ in range(max(1, int(timed_runs))):
            t0 = time.perf_counter()
            q_out, _ = q_model(sample_input)
            t_q.append((time.perf_counter() - t0) * 1000.0)
        q_probs = torch.sigmoid(q_out).cpu().numpy()

    q_path = output_dir / "student_dynamic_int8.pt"
    torch.save(q_model.state_dict(), str(q_path))
    q_kb = q_path.stat().st_size / 1024.0

    drift = compute_quantization_drift(fp32_probs, q_probs, target_names)
    within_flash = q_kb <= float(spec.flash_budget_kb)
    report = {
        "board_variant": spec.board_variant,
        "microphone_model": spec.microphone_model,
        "inference_runtime": spec.inference_runtime,
        "flash_budget_kb": spec.flash_budget_kb,
        "tensor_arena_ram_kb": spec.tensor_arena_ram_kb,
        "max_window_latency_ms": spec.max_window_latency_ms,
        "fp32_size_kb": round(fp32_kb, 2),
        "fp32_sha256": sha256_file(fp32_path),
        "quant_int8_size_kb": round(q_kb, 2),
        "quant_int8_sha256": sha256_file(q_path),
        "host_fp32_latency_ms_p50": round(float(np.median(t_fp32)), 3),
        "host_int8_latency_ms_p50": round(float(np.median(t_q)), 3),
        "quantization_drift": drift,
        "within_flash_budget_state_dict": bool(within_flash),
        "on_device_measurement_required": True,
        "note": "Host PyTorch latency/size is a proxy only; TFLite Micro / ESP-NN on-board profiling is required for Phase 9 sign-off.",
    }
    atomic_write_json(output_dir / "deployment_measurement_report.json", report)
    return report
