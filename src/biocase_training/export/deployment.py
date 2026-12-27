"""Phase 9: Hardware decision gate, host dynamic-INT8 proxy, and explicit ESP32 export gate."""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from biocase_training.registry.run_registry import atomic_write_json, sha256_file


class HardwareGateBlockedError(RuntimeError):
    """Raised when ESP32 export/quantization is attempted before hardware specs or target runtime are ready."""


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


def export_host_dynamic_int8_proxy(
    model: Any,
    sample_input: Any,
    spec: HardwareDecisionSpec,
    output_dir: Path,
    target_names: list[str] | tuple[str, ...] = ("red_billed_quelea", "village_weaver", "common_bulbul"),
    warmup_runs: int = 3,
    timed_runs: int = 10,
    source_checkpoint_sha256: str | None = None,
    dataset_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Host-side PyTorch dynamic INT8 Linear-layer proxy benchmark (NOT ESP32-deployable!).

    Measures host FP32 vs dynamic-INT8 Linear score drift and state-dict sizes only.
    Always marks `export_target="host_pytorch_proxy_only"` and `esp32_deployable=False`.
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

    fp32_path = output_dir / "student_fp32_host_proxy.pt"
    torch.save(model.state_dict(), str(fp32_path))
    fp32_kb = fp32_path.stat().st_size / 1024.0

    # Host-only dynamic INT8 over Linear layers (Conv2d remains FP32; NOT compatible with ESP32 TFLite Micro!)
    q_model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    with torch.no_grad():
        t_q: list[float] = []
        q_out = None
        for _ in range(max(1, int(timed_runs))):
            t0 = time.perf_counter()
            q_out, _ = q_model(sample_input)
            t_q.append((time.perf_counter() - t0) * 1000.0)
        q_probs = torch.sigmoid(q_out).cpu().numpy()

    q_path = output_dir / "student_dynamic_int8_host_proxy.pt"
    torch.save(q_model.state_dict(), str(q_path))
    q_kb = q_path.stat().st_size / 1024.0

    drift = compute_quantization_drift(fp32_probs, q_probs, target_names)
    within_flash = q_kb <= float(spec.flash_budget_kb)
    report = {
        "export_target": "host_pytorch_proxy_only",
        "esp32_deployable": False,
        "runtime_compatibility": "not_esp32_compatible_linear_only_dynamic_quant",
        "board_variant": spec.board_variant,
        "microphone_model": spec.microphone_model,
        "target_inference_runtime": spec.inference_runtime,
        "flash_budget_kb": spec.flash_budget_kb,
        "tensor_arena_ram_kb": spec.tensor_arena_ram_kb,
        "max_window_latency_ms": spec.max_window_latency_ms,
        "fp32_size_kb": round(fp32_kb, 2),
        "fp32_sha256": sha256_file(fp32_path),
        "host_dynamic_int8_size_kb": round(q_kb, 2),
        "host_dynamic_int8_sha256": sha256_file(q_path),
        "host_fp32_latency_ms_p50": round(float(np.median(t_fp32)), 3),
        "host_int8_latency_ms_p50": round(float(np.median(t_q)), 3),
        "quantization_drift": drift,
        "within_flash_budget_state_dict_proxy": bool(within_flash),
        "on_device_measurement_required": True,
        "source_checkpoint_sha256": str(source_checkpoint_sha256) if source_checkpoint_sha256 else None,
        "dataset_provenance": dict(dataset_provenance) if dataset_provenance else {},
        "note": "Host-side PyTorch dynamic INT8 Linear quantization is NOT an ESP32 artifact. Use export_esp32_tflite_int8 once target toolchain & hardware are ready.",
    }
    atomic_write_json(output_dir / "host_proxy_measurement_report.json", report)
    return report


def export_esp32_tflite_int8(
    model: Any,
    sample_input: Any,
    spec: HardwareDecisionSpec,
    output_dir: Path,
    *,
    calibration_data: np.ndarray | None = None,
    eval_data: np.ndarray | None = None,
    emit_c_dir: Path | None = None,
    num_targets: int = 3,
    tolerances: dict[str, float] | None = None,
    source_checkpoint_sha256: str | None = None,
    dataset_provenance: dict[str, Any] | None = None,
    calibration_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate real ESP32-compatible TFLite Micro / ESP-NN full-INT8 export behind hardware & toolchain checks.

    Supports the direct BatchNorm-folded PyTorch -> NHWC Keras/TF -> `TFLITE_BUILTINS_INT8`
    backend when `tensorflow` is installed. Never substitutes synthetic calibration data for a
    trained model: callers must pass representative `calibration_data` (NHWC float32
    `[N, n_mels, n_frames, 1]`) from approved training folds.

    When `eval_data` is omitted, parity checks use an in-distribution deterministic subset of
    `calibration_data` (up to 32 samples) instead of out-of-distribution random `torch.randn`.
    """
    spec.validate()
    has_tf = importlib.util.find_spec("tensorflow") is not None
    has_onnx = importlib.util.find_spec("onnx") is not None
    has_onnx2tf = importlib.util.find_spec("onnx2tf") is not None
    has_ai_edge_torch = importlib.util.find_spec("ai_edge_torch") is not None
    if not (has_tf or has_ai_edge_torch or (has_onnx and has_onnx2tf)):
        raise HardwareGateBlockedError(
            "ESP32-compatible TFLite INT8 export blocked: missing conversion toolchain "
            f"(tensorflow={has_tf}, ai_edge_torch={has_ai_edge_torch}, onnx={has_onnx}, onnx2tf={has_onnx2tf}). "
            "Host-side PyTorch dynamic INT8 is NOT ESP32-compatible; run with `--mode host-proxy` only for host drift checks."
        )
    if calibration_data is None:
        raise HardwareGateBlockedError(
            "ESP32 TFLite Micro full-INT8 export requires representative calibration data from approved training folds "
            "(pass calibration_data / --calibration-npy with --calibration-manifest) and on-board latency/arena profiling "
            "on the target board before Phase 9 sign-off."
        )
    if not has_tf:
        raise HardwareGateBlockedError(
            "ESP32-compatible TFLite INT8 export backend currently requires TensorFlow (`tensorflow`) "
            f"(tensorflow={has_tf}, ai_edge_torch={has_ai_edge_torch}, onnx={has_onnx}, onnx2tf={has_onnx2tf})."
        )

    from biocase_training.export.tflite_int8 import export_dscnn_full_int8_tflite

    # Derive [n_mels, n_frames] from sample_input [B, N, n_mels, n_frames].
    x_np = sample_input.detach().cpu().numpy() if hasattr(sample_input, "detach") else np.asarray(sample_input)
    if x_np.ndim != 4:
        raise ValueError(f"Expected 4D sample_input [B, N, n_mels, n_frames], got shape {x_np.shape}.")
    n_mels, n_frames = int(x_np.shape[2]), int(x_np.shape[3])

    cal_arr = np.asarray(calibration_data, dtype=np.float32)
    if eval_data is not None:
        eval_nhwc = np.asarray(eval_data, dtype=np.float32)
        parity_eval_source = "explicit_eval_data"
        parity_eval_is_independent: bool | None = None
        parity_eval_note = "Caller-supplied eval_data (must be non-locked-test)."
    else:
        n_eval = min(32, int(cal_arr.shape[0]))
        eval_nhwc = cal_arr[:n_eval]
        parity_eval_source = "calibration_subset_in_distribution"
        parity_eval_is_independent = False
        parity_eval_note = "Conversion smoke check on calibration subset ONLY; NOT an independent evaluation."

    target_c_dir = emit_c_dir if emit_c_dir is not None else (output_dir / "firmware")
    res = export_dscnn_full_int8_tflite(
        model,
        n_mels=n_mels,
        n_frames=n_frames,
        calibration_data_nhwc=cal_arr,
        eval_data_nhwc=eval_nhwc,
        output_dir=output_dir,
        num_targets=num_targets,
        tolerances=tolerances,
        emit_c_dir=target_c_dir,
    )
    res["parity"]["eval_source"] = parity_eval_source
    res["parity"]["eval_is_independent"] = parity_eval_is_independent
    res["parity"]["eval_note"] = parity_eval_note
    res["parity"]["n_eval_samples"] = int(eval_nhwc.shape[0])

    int8_bytes = int(res["int8_tflite"]["size_bytes"])
    flash_budget_bytes = int(spec.flash_budget_kb) * 1024 if spec.flash_budget_kb is not None else None
    report = {
        "export_target": "esp32_tflite_micro_full_int8",
        "backend": "direct_pytorch_bn_fold_tf_lite_builtins_int8",
        "esp32_deployable_candidate": True,
        "on_device_measurement_required": True,
        "board_variant": spec.board_variant,
        "microphone_model": spec.microphone_model,
        "target_inference_runtime": spec.inference_runtime,
        "flash_budget_kb": spec.flash_budget_kb,
        "tensor_arena_ram_kb": spec.tensor_arena_ram_kb,
        "max_window_latency_ms": spec.max_window_latency_ms,
        "derived_single_window_shape_nhwc": [1, n_mels, n_frames, 1],
        "derived_single_window_shape_nchw": [1, 1, n_mels, n_frames],
        "within_flash_budget_model_only": (
            bool(int8_bytes <= flash_budget_bytes) if flash_budget_bytes is not None else None
        ),
        "calibration_samples": int(cal_arr.shape[0]),
        "calibration_provenance": dict(calibration_provenance) if calibration_provenance else {"verified": False},
        "source_checkpoint_sha256": str(source_checkpoint_sha256) if source_checkpoint_sha256 else None,
        "dataset_provenance": dict(dataset_provenance) if dataset_provenance else {},
        **res,
    }
    atomic_write_json(output_dir / "esp32_tflite_export_report.json", report)
    return report


# Backward-compatible alias explicitly delegating to the host proxy report.
export_and_measure_student = export_host_dynamic_int8_proxy
