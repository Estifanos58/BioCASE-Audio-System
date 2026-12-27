"""ESP32-S3 Full-INT8 DS-CNN Toolchain Feasibility Spike (random weights, synthetic calibration ONLY).

Does NOT touch any dataset audio, trained model, ConvNeXt champion, or authorization/policy file.
Pipeline:
  1. Derive exact single-window input shape [n_mels, n_frames] by RUNNING extract_features().
  2. Build randomly initialized DS-CNN single-window graph (backbone + per-window classifier, NO bag pooling).
  3. Transfer exact BatchNorm-folded weights to an equivalent NHWC Keras/TF model.
  4. Export FP32 TFLite and full-INT8 TFLite (INT8 weights, activations, input, AND output).
  5. Fail closed if ANY float tensor or non-ESP-NN/TFLM operator remains in the INT8 flatbuffer.
  6. Run numerical parity checks: PyTorch FP32 vs TFLite FP32, and TFLite FP32 vs TFLite INT8.
  7. Emit C array header/source for firmware/esp32s3_dscnn_spike/main/ and JSON spike report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from biocase_training.audio.features import FeatureConfig, extract_features
from biocase_training.models.student.models import build_dscnn_student

DEFAULT_CONFIG = REPO_ROOT / "configs/hardware/esp32s3_dscnn_spike_provisional.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "reports/hardware_spike/esp32s3_dscnn_int8"
DEFAULT_FW_MAIN = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main"

# Strictly allowed TFLite Micro / ESP-NN full-INT8 operators for DS-CNN.
ALLOWED_TFLM_INT8_OPS = frozenset({
    "CONV_2D",
    "DEPTHWISE_CONV_2D",
    "MEAN",
    "FULLY_CONNECTED",
    "RESHAPE",
    "PAD",
    "ADD",
    "QUANTIZE",
    "DEQUANTIZE",
})
# Core compute ops MUST contain zero float fallback / flex ops.
FORBIDDEN_OPS_SUBSTRINGS = ("FLEX", "SELECT_TF", "CUSTOM", "FLOAT")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derive_single_window_shape(pp_cfg: dict[str, Any]) -> tuple[int, int]:
    """Derive exact [n_mels, n_frames] by ACTUALLY RUNNING extract_features() on synthetic silence."""
    sr = int(pp_cfg["sample_rate_hz"])
    win_s = float(pp_cfg["window_length_s"])
    fcfg = FeatureConfig(
        feature_type=str(pp_cfg["feature_type"]),
        sample_rate_hz=sr,
        n_fft=int(pp_cfg["n_fft"]),
        win_length=int(pp_cfg["win_length"]),
        hop_length=int(pp_cfg["hop_length"]),
        n_mels=int(pp_cfg["n_mels"]),
        f_min_hz=float(pp_cfg["f_min_hz"]),
        f_max_hz=float(pp_cfg["f_max_hz"]),
    )
    wave = np.zeros(int(round(sr * win_s)), dtype=np.float32)
    feat = extract_features(wave, fcfg)
    if feat.ndim != 2:
        raise ValueError(f"Expected 2D spectrogram from extract_features, got {feat.shape}.")
    return int(feat.shape[0]), int(feat.shape[1])


def _fold_conv_bn_to_nhwc(conv: Any, bn: Any) -> tuple[np.ndarray, np.ndarray]:
    """Fold Conv2d(bias=False) + BatchNorm2d into equivalent NHWC/HWIO weights + bias."""
    import torch

    w = conv.weight.detach().cpu().to(torch.float64).numpy()  # [O, I, kH, kW]
    gamma = bn.weight.detach().cpu().to(torch.float64).numpy()
    beta = bn.bias.detach().cpu().to(torch.float64).numpy()
    mean = bn.running_mean.detach().cpu().to(torch.float64).numpy()
    var = bn.running_var.detach().cpu().to(torch.float64).numpy()
    eps = float(bn.eps)
    scale = gamma / np.sqrt(var + eps)
    bias = beta - mean * scale

    if conv.groups == 1:
        # Standard Conv2d / pointwise 1x1: PyTorch [O, I, kH, kW] -> Keras [kH, kW, I, O]
        w_folded = w * scale[:, None, None, None]
        w_keras = np.transpose(w_folded, (2, 3, 1, 0)).astype(np.float32)
    elif conv.groups == conv.in_channels == conv.out_channels:
        # Depthwise Conv2d: PyTorch [C, 1, kH, kW] -> Keras DepthwiseConv2D [kH, kW, C, 1]
        w_folded = w * scale[:, None, None, None]
        w_keras = np.transpose(w_folded, (2, 3, 0, 1)).astype(np.float32)
    else:
        raise ValueError(f"Unsupported conv groups={conv.groups} (in={conv.in_channels}, out={conv.out_channels}).")
    return w_keras, bias.astype(np.float32)


def build_equivalent_keras_dscnn(pt_model: Any, n_mels: int, n_frames: int, num_targets: int = 3) -> Any:
    """Build exact BatchNorm-folded NHWC Keras/TF model matching DS-CNN single-window logits."""
    import tensorflow as tf

    pt_model.eval()
    inputs = tf.keras.Input(shape=(n_mels, n_frames, 1), batch_size=1, name="spec_nhwc")
    x = inputs

    # Stem: Conv2d(stride=2, padding=1) -> BN -> ReLU
    stem_conv, stem_bn = pt_model.backbone[0], pt_model.backbone[1]
    w_k, b_k = _fold_conv_bn_to_nhwc(stem_conv, stem_bn)
    x = tf.keras.layers.ZeroPadding2D(padding=(1, 1), name="stem_pad")(x)
    x = tf.keras.layers.Conv2D(
        filters=w_k.shape[-1],
        kernel_size=(3, 3),
        strides=(2, 2),
        padding="valid",
        use_bias=True,
        activation="relu",
        name="stem_conv",
    )(x)

    weights_map: dict[str, list[np.ndarray]] = {"stem_conv": [w_k, b_k]}
    # backbone[0..2] is Conv2d + BatchNorm2d + ReLU stem; _DSBlocks start at index 3.
    for ds_idx, bi in enumerate(range(3, len(pt_model.backbone)), start=1):
        blk = pt_model.backbone[bi].net
        dw_conv, dw_bn = blk[0], blk[1]
        pw_conv, pw_bn = blk[3], blk[4]
        stride = int(dw_conv.stride[0])
        dw_w, dw_b = _fold_conv_bn_to_nhwc(dw_conv, dw_bn)
        pw_w, pw_b = _fold_conv_bn_to_nhwc(pw_conv, pw_bn)

        dw_name = f"ds{ds_idx}_dw"
        pw_name = f"ds{ds_idx}_pw"
        x = tf.keras.layers.ZeroPadding2D(padding=(1, 1), name=f"ds{ds_idx}_pad")(x)
        x = tf.keras.layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            strides=(stride, stride),
            padding="valid",
            use_bias=True,
            activation="relu",
            name=dw_name,
        )(x)
        x = tf.keras.layers.Conv2D(
            filters=pw_w.shape[-1],
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="valid",
            use_bias=True,
            activation="relu",
            name=pw_name,
        )(x)
        weights_map[dw_name] = [dw_w, dw_b]
        weights_map[pw_name] = [pw_w, pw_b]

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    cls_w = pt_model.mil_head.classifier.weight.detach().cpu().numpy().T.astype(np.float32)  # [C, 3]
    cls_b = pt_model.mil_head.classifier.bias.detach().cpu().numpy().astype(np.float32)
    outputs = tf.keras.layers.Dense(num_targets, use_bias=True, name="classifier")(x)
    weights_map["classifier"] = [cls_w, cls_b]

    k_model = tf.keras.Model(inputs=inputs, outputs=outputs, name="dscnn_student_single_window")
    for lname, wlist in weights_map.items():
        k_model.get_layer(lname).set_weights(wlist)
    return k_model


def audit_tflite_model(tflite_path: Path, *, require_full_int8: bool) -> dict[str, Any]:
    """Inspect operators and tensor dtypes in a TFLite flatbuffer; fail closed on float fallback."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_det = interp.get_input_details()
    out_det = interp.get_output_details()
    ops_det = interp._get_ops_details()
    ten_det = interp.get_tensor_details()

    op_names = sorted({str(op["op_name"]) for op in ops_det})
    op_counts: dict[str, int] = {}
    for op in ops_det:
        n = str(op["op_name"])
        op_counts[n] = op_counts.get(n, 0) + 1
    tensor_dtypes = sorted({np.dtype(t["dtype"]).name for t in ten_det})
    in_dtype = np.dtype(in_det[0]["dtype"]).name
    out_dtype = np.dtype(out_det[0]["dtype"]).name

    if require_full_int8:
        if in_dtype != "int8" or out_dtype != "int8":
            raise ValueError(f"Expected INT8 input/output, got input={in_dtype}, output={out_dtype}.")
        float_tensors = [t["name"] for t in ten_det if np.dtype(t["dtype"]) in (np.float32, np.float16, np.float64)]
        if float_tensors:
            raise ValueError(f"Float fallback tensor(s) detected in INT8 model: {float_tensors[:5]}")
        bad_ops = [n for n in op_names if n not in ALLOWED_TFLM_INT8_OPS or any(s in n.upper() for s in FORBIDDEN_OPS_SUBSTRINGS)]
        if bad_ops:
            raise ValueError(f"Unsupported/non-ESP-NN operator(s) in INT8 model: {bad_ops}")
        if "QUANTIZE" in op_names or "DEQUANTIZE" in op_names:
            raise ValueError(f"Unexpected QUANTIZE/DEQUANTIZE boundary op(s) in INT8 model: {op_names}")

    return {
        "path": str(tflite_path),
        "size_bytes": int(tflite_path.stat().st_size),
        "sha256": sha256_file(tflite_path),
        "input_shape": [int(x) for x in in_det[0]["shape"]],
        "input_dtype": in_dtype,
        "output_shape": [int(x) for x in out_det[0]["shape"]],
        "output_dtype": out_dtype,
        "input_quant": {
            "scale": float(in_det[0]["quantization"][0]),
            "zero_point": int(in_det[0]["quantization"][1]),
        },
        "output_quant": {
            "scale": float(out_det[0]["quantization"][0]),
            "zero_point": int(out_det[0]["quantization"][1]),
        },
        "op_names": op_names,
        "op_counts": op_counts,
        "tensor_dtypes": tensor_dtypes,
    }


def _run_tflite(tflite_path: Path, x_nhwc_batch: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    is_int8_in = np.dtype(in_det["dtype"]) == np.int8
    is_int8_out = np.dtype(out_det["dtype"]) == np.int8
    outs = []
    for i in range(x_nhwc_batch.shape[0]):
        xi = x_nhwc_batch[i : i + 1]
        if is_int8_in:
            q = np.clip(np.round(xi / in_scale + in_zp), -128, 127).astype(np.int8)
            interp.set_tensor(in_det["index"], q)
        else:
            interp.set_tensor(in_det["index"], xi.astype(np.float32))
        interp.invoke()
        yi = interp.get_tensor(out_det["index"])
        if is_int8_out:
            yi = (yi.astype(np.float32) - out_zp) * out_scale
        outs.append(yi[0])
    return np.stack(outs, axis=0)


def _parity_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    corr = float(np.corrcoef(fa, fb)[0, 1]) if np.std(fa) > 1e-12 and np.std(fb) > 1e-12 else 1.0
    return {
        "max_abs_diff": round(float(diff.max()), 7),
        "mean_abs_diff": round(float(diff.mean()), 7),
        "p95_abs_diff": round(float(np.quantile(diff, 0.95)), 7),
        "corr": round(corr, 7),
    }


def emit_c_model_files(tflite_path: Path, fw_main_dir: Path, symbol_prefix: str = "g_dscnn_int8_model") -> None:
    fw_main_dir.mkdir(parents=True, exist_ok=True)
    data = tflite_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    hdr = f"""#pragma once
#include <cstddef>
#include <cstdint>

// Auto-generated from {tflite_path.name} (SHA-256: {digest})
// Random weights, synthetic calibration ONLY. Toolchain feasibility spike.
extern const unsigned char {symbol_prefix}_data[];
extern const std::size_t {symbol_prefix}_data_len;
"""
    hex_lines = []
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 12])
        hex_lines.append(f"    {chunk},")
    src = f"""#include "model_data.h"

alignas(16) const unsigned char {symbol_prefix}_data[] = {{
{chr(10).join(hex_lines)}
}};
const std::size_t {symbol_prefix}_data_len = {len(data)};
"""
    (fw_main_dir / "model_data.h").write_text(hdr, encoding="utf8")
    (fw_main_dir / "model_data.cc").write_text(src, encoding="utf8")


def run_spike(config_path: Path = DEFAULT_CONFIG, out_dir: Path = DEFAULT_OUT_DIR, emit_fw: bool = True) -> dict[str, Any]:
    import tensorflow as tf
    import torch

    cfg = yaml.safe_load(config_path.read_text(encoding="utf8"))
    assert cfg.get("provisional") is True
    assert cfg.get("dataset_audio_used") is False

    n_mels, n_frames = derive_single_window_shape(cfg["preprocessing_provisional"])
    arch = cfg["student_architecture"]
    seed = 20261227
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Random DS-CNN student (NO training, NO distillation, NO dataset audio!).
    pt_model = build_dscnn_student(
        n_mels=n_mels,
        num_targets=int(arch["num_targets"]),
        width=int(arch["width"]),
        num_blocks=int(arch["num_blocks"]),
        pooling_mode=str(arch["pooling_mode"]),
        dropout=float(arch["dropout"]),
    ).eval()

    # Exact single-window PyTorch forward (backbone + per-window classifier, NO bag pooling).
    n_test = 32
    x_nchw = rng.uniform(0.0, 1.0, size=(n_test, 1, n_mels, n_frames)).astype(np.float32)
    x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1))
    with torch.no_grad():
        pt_logits = pt_model.forward_window_logits(torch.from_numpy(x_nchw)).squeeze(1).numpy()

    k_model = build_equivalent_keras_dscnn(pt_model, n_mels, n_frames, num_targets=int(arch["num_targets"]))
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export FP32 TFLite
    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(k_model)
    fp32_bytes = conv_fp32.convert()
    fp32_path = out_dir / "dscnn_single_window_random_fp32.tflite"
    fp32_path.write_bytes(fp32_bytes)
    fp32_audit = audit_tflite_model(fp32_path, require_full_int8=False)

    # 2. Export Full-INT8 TFLite (INT8 weights, activations, input, AND output; synthetic calibration only!)
    cal_data = rng.uniform(0.0, 1.0, size=(128, n_mels, n_frames, 1)).astype(np.float32)

    def rep_dataset():
        for i in range(cal_data.shape[0]):
            yield [cal_data[i : i + 1]]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(k_model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = rep_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    int8_bytes = conv_int8.convert()
    int8_path = out_dir / "dscnn_single_window_random_full_int8.tflite"
    int8_path.write_bytes(int8_bytes)
    int8_audit = audit_tflite_model(int8_path, require_full_int8=True)

    # 3. Numerical parity checks
    tf_fp32_logits = _run_tflite(fp32_path, x_nhwc)
    tf_int8_logits = _run_tflite(int8_path, x_nhwc)
    p_pt_vs_fp32 = _parity_metrics(pt_logits, tf_fp32_logits)
    p_fp32_vs_int8 = _parity_metrics(tf_fp32_logits, tf_int8_logits)
    tol = cfg["parity_tolerances"]
    assert p_pt_vs_fp32["max_abs_diff"] <= float(tol["pytorch_fp32_vs_tflite_fp32_max_abs_diff"]), f"PT vs TFLite FP32 failed: {p_pt_vs_fp32}"
    assert p_pt_vs_fp32["corr"] >= float(tol["pytorch_fp32_vs_tflite_fp32_min_corr"]), f"PT vs TFLite FP32 corr failed: {p_pt_vs_fp32}"
    assert p_fp32_vs_int8["max_abs_diff"] <= float(tol["tflite_fp32_vs_tflite_int8_max_abs_diff"]), f"FP32 vs INT8 max diff failed: {p_fp32_vs_int8}"
    assert p_fp32_vs_int8["mean_abs_diff"] <= float(tol["tflite_fp32_vs_tflite_int8_mean_abs_diff"]), f"FP32 vs INT8 mean diff failed: {p_fp32_vs_int8}"
    assert p_fp32_vs_int8["corr"] >= float(tol["tflite_fp32_vs_tflite_int8_min_corr"]), f"FP32 vs INT8 corr failed: {p_fp32_vs_int8}"

    if emit_fw:
        emit_c_model_files(int8_path, DEFAULT_FW_MAIN)

    flash_budget = int(cfg["target_hardware"]["flash_budget_bytes"])
    report = {
        "spike_id": cfg["spike_id"],
        "provisional": True,
        "dataset_audio_used": False,
        "weights_source": "random_init_seed_20261227",
        "accuracy_claim": "NONE (toolchain feasibility spike only)",
        "derived_input_shape_nchw": [1, 1, n_mels, n_frames],
        "derived_input_shape_nhwc": [1, n_mels, n_frames, 1],
        "cli_hardcoded_frame_mismatch_confirmed": (n_frames != 64),
        "cli_hardcoded_frames": 64,
        "actual_extracted_frames": n_frames,
        "fp32_tflite": fp32_audit,
        "int8_tflite": int8_audit,
        "int8_within_provisional_flash_budget_model_only": int8_audit["size_bytes"] < flash_budget,
        "parity": {
            "tolerances": tol,
            "pytorch_fp32_vs_tflite_fp32": p_pt_vs_fp32,
            "tflite_fp32_vs_tflite_int8": p_fp32_vs_int8,
            "host_tflite_vs_host_tflm": "UNVERIFIED (host tflite-micro binary not installed)",
        },
        "on_board_measurements": {
            "board": "no board available",
            "esp_idf_compile": "UNVERIFIED (idf.py / xtensa-esp32s3-elf-gcc not installed on host)",
            "tensor_arena_used_bytes": "UNMEASURED",
            "latency_median_ms": "UNMEASURED",
            "latency_worst_ms": "UNMEASURED",
            "flash_used_bytes": "UNMEASURED",
            "ram_used_bytes": "UNMEASURED",
            "on_board_vs_host_parity": "UNMEASURED",
        },
    }
    (out_dir / "spike_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-emit-fw", action="store_true")
    args = parser.parse_args()
    rep = run_spike(args.config, args.output_dir, emit_fw=not args.no_emit_fw)
    print(json.dumps(rep, indent=2))
