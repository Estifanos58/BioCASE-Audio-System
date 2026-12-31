"""Per-operator TFLite INT8 vs pinned TFLite Micro (0afb6241) first-divergence tracer.

Builds real-architecture synthetic TFLite INT8 models (zero dataset audio):
  1. MobileNetV3-Large inverted-residual block WITH Squeeze-and-Excitation (ReLU6 HS gate)
  2. BioCASENet inverted-residual block (SE-free, ReLU6-only)
  3. Deep 6-block MobileNetV3-SE stack vs 6-block BioCASENet stack

For every step/prefix in topological order:
  - Exports a full-INT8 TFLite FlatBuffer with identical calibration data & seed.
  - Inspects quantization parameters (scale, zero_point, per-channel vs per-tensor, INT32 biases).
  - Runs BOTH tf.lite.Interpreter(BUILTIN_WITHOUT_DEFAULT_DELEGATES) and pinned
    `tflm_host_validator --mode mobilenetv3` (0afb6241).
  - Reports exact elementwise LSB stats (max, mean, p95, p99, fraction > 1 LSB).
  - Identifies the exact FIRST diverging operator (op index, op name, tensor quant params).
  - Verifies input-buffer mutation behavior and safe repeated invocation.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _run_tflm(
    validator: Path,
    model_path: Path,
    in_bin: Path,
    arena_bytes: int = 1024 * 1024,
    benchmark_runs: int = 1,
) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [
            str(validator),
            "--mode", "mobilenetv3",
            "--model", str(model_path),
            "--input-bin", str(in_bin),
            "--arena-bytes", str(arena_bytes),
            "--benchmark-runs", str(benchmark_runs),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1]) if lines else {"status": "no_json", "stdout": proc.stdout[-400:]}
    if proc.returncode != 0 and proc.stderr:
        payload["stderr"] = proc.stderr[-400:]
    return proc.returncode, payload


def _convert_int8(model: Any, shape: tuple[int, ...], seed: int, out_path: Path) -> None:
    import tensorflow as tf

    rng = np.random.default_rng(seed)
    rep = [rng.standard_normal(shape).astype(np.float32) for _ in range(24)]
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv.representative_dataset = lambda: ([x] for x in rep)
    out_path.write_bytes(conv.convert())


def _inspect_model_contract(interp: Any) -> dict[str, Any]:
    t_details = interp.get_tensor_details()
    ops = [str(op.get("op_name", "")) for op in interp._get_ops_details()]
    float_tensors = [
        td["name"] for td in t_details
        if np.dtype(td["dtype"]).name in {"float32", "float16", "bfloat16"}
    ]
    int32_biases = sum(
        1 for td in t_details if np.dtype(td["dtype"]) == np.int32 and len(td["shape"]) == 1
    )
    per_channel = sum(
        1 for td in t_details
        if np.dtype(td["dtype"]) == np.int8 and len(td.get("quantization_parameters", {}).get("scales", [])) > 1
    )
    out_d = interp.get_output_details()[0]
    in_d = interp.get_input_details()[0]
    return {
        "ops": ops,
        "unique_ops": sorted(set(ops)),
        "float_tensor_count": len(float_tensors),
        "int32_bias_count": int32_biases,
        "per_channel_weight_count": per_channel,
        "input_quant": {"scale": float(in_d["quantization"][0]), "zero_point": int(in_d["quantization"][1])},
        "output_quant": {"scale": float(out_d["quantization"][0]), "zero_point": int(out_d["quantization"][1])},
    }


def _eval_prefix(
    name: str,
    model: Any,
    shape: tuple[int, ...],
    validator: Path,
    td: Path,
    seed: int = 20261231,
    arena_bytes: int = 1024 * 1024,
) -> dict[str, Any]:
    import tensorflow as tf

    m_path = td / f"{name}.tflite"
    _convert_int8(model, shape, seed, m_path)
    interp = tf.lite.Interpreter(
        model_path=str(m_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    contract = _inspect_model_contract(interp)
    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])

    rng = np.random.default_rng(seed + 99)
    diffs_all = []
    mutated = False
    repeat_identical = True
    for i in range(4):
        x_f = rng.standard_normal(shape).astype(np.float32)
        x_q = np.clip(np.round(x_f / in_s) + in_zp, -128, 127).astype(np.int8)
        in_bin = td / f"{name}_{i}.bin"
        in_bin.write_bytes(x_q.tobytes())
        interp.set_tensor(in_d["index"], x_q)
        interp.invoke()
        tfl_q = interp.get_tensor(out_d["index"]).reshape(-1).astype(np.int32)
        rc, res = _run_tflm(validator, m_path, in_bin, arena_bytes=arena_bytes, benchmark_runs=(2 if i == 0 else 1))
        if rc != 0 or res.get("status") != "ok":
            return {"step": name, "status": "error", "rc": rc, "res": res, "contract": contract}
        tflm_q = np.asarray(res["outputs_int8"], dtype=np.int32).reshape(-1)
        diffs_all.append(np.abs(tfl_q - tflm_q))
        mutated = mutated or bool(res.get("input_mutated_by_invoke", False))
        if i == 0:
            # Verify repeated invocation with restored input gives identical output
            rc2, res2 = _run_tflm(validator, m_path, in_bin, arena_bytes=arena_bytes, benchmark_runs=1)
            if rc2 == 0 and res2.get("status") == "ok":
                tflm_q2 = np.asarray(res2["outputs_int8"], dtype=np.int32).reshape(-1)
                repeat_identical = bool(np.array_equal(tflm_q, tflm_q2))

    flat = np.concatenate(diffs_all, axis=0)
    return {
        "step": name,
        "status": "ok",
        "max_abs_lsb": int(flat.max()),
        "elementwise_mean_lsb": round(float(flat.mean()), 4),
        "elementwise_p95_lsb": round(float(np.percentile(flat, 95)), 4),
        "elementwise_p99_lsb": round(float(np.percentile(flat, 99)), 4),
        "frac_gt_1lsb": round(float((flat > 1).mean()), 6),
        "n_elements": int(flat.size),
        "input_mutated_by_invoke": mutated,
        "repeat_invoke_restored_identical": repeat_identical,
        "last_op": contract["ops"][-1] if contract["ops"] else None,
        "n_ops_total": len(contract["ops"]),
        "unique_ops": contract["unique_ops"],
        "float_tensor_count": contract["float_tensor_count"],
        "int32_bias_count": contract["int32_bias_count"],
        "per_channel_weight_count": contract["per_channel_weight_count"],
        "output_quant": contract["output_quant"],
    }


def _build_mbv3_se_block_stages(tf: Any, shape: tuple[int, ...]) -> list[tuple[str, Any]]:
    tf.keras.utils.set_random_seed(20261231)
    inp = tf.keras.Input(batch_shape=shape, dtype=tf.float32)
    h1 = tf.keras.layers.Conv2D(24, 1, padding="same", use_bias=True, name="expand_conv")(inp)
    h2 = tf.keras.layers.ReLU(max_value=6.0, name="expand_relu6")(h1)
    h3 = tf.keras.layers.DepthwiseConv2D(3, padding="same", use_bias=True, name="dw_conv")(h2)
    h4 = tf.keras.layers.ReLU(max_value=6.0, name="dw_relu6")(h3)
    se_gap = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name="se_gap")(h4)
    se_red = tf.keras.layers.Conv2D(8, 1, activation="relu", name="se_reduce")(se_gap)
    se_exp = tf.keras.layers.Conv2D(24, 1, name="se_expand")(se_red)
    se_gate = tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0, name="se_hardsigmoid_relu6")(se_exp)
    h5 = tf.keras.layers.Multiply(name="se_mul")([h4, se_gate])
    h6 = tf.keras.layers.Conv2D(8, 1, padding="same", use_bias=True, name="proj_conv")(h5)
    h7 = tf.keras.layers.Add(name="residual_add")([inp, h6])
    return [
        ("mbv3_01_expand_conv", tf.keras.Model(inp, h1)),
        ("mbv3_02_expand_relu6", tf.keras.Model(inp, h2)),
        ("mbv3_03_dw_conv", tf.keras.Model(inp, h3)),
        ("mbv3_04_dw_relu6", tf.keras.Model(inp, h4)),
        ("mbv3_05_se_gap", tf.keras.Model(inp, se_gap)),
        ("mbv3_06_se_reduce", tf.keras.Model(inp, se_red)),
        ("mbv3_07_se_expand", tf.keras.Model(inp, se_exp)),
        ("mbv3_08_se_gate_relu6", tf.keras.Model(inp, se_gate)),
        ("mbv3_09_se_mul", tf.keras.Model(inp, h5)),
        ("mbv3_10_proj_conv", tf.keras.Model(inp, h6)),
        ("mbv3_11_residual_add", tf.keras.Model(inp, h7)),
    ]


def _build_biocasenet_block_stages(tf: Any, shape: tuple[int, ...]) -> list[tuple[str, Any]]:
    tf.keras.utils.set_random_seed(20261231)
    inp = tf.keras.Input(batch_shape=shape, dtype=tf.float32)
    h1 = tf.keras.layers.Conv2D(24, 1, padding="same", use_bias=True, name="bcn_expand_conv")(inp)
    h2 = tf.keras.layers.ReLU(max_value=6.0, name="bcn_expand_relu6")(h1)
    h3 = tf.keras.layers.DepthwiseConv2D(3, padding="same", use_bias=True, name="bcn_dw_conv")(h2)
    h4 = tf.keras.layers.ReLU(max_value=6.0, name="bcn_dw_relu6")(h3)
    h5 = tf.keras.layers.Conv2D(8, 1, padding="same", use_bias=True, name="bcn_proj_conv")(h4)
    h6 = tf.keras.layers.Add(name="bcn_residual_add")([inp, h5])
    return [
        ("bcn_01_expand_conv", tf.keras.Model(inp, h1)),
        ("bcn_02_expand_relu6", tf.keras.Model(inp, h2)),
        ("bcn_03_dw_conv", tf.keras.Model(inp, h3)),
        ("bcn_04_dw_relu6", tf.keras.Model(inp, h4)),
        ("bcn_05_proj_conv", tf.keras.Model(inp, h5)),
        ("bcn_06_residual_add", tf.keras.Model(inp, h6)),
    ]


def _build_deep_stack(tf: Any, shape: tuple[int, ...], n_blocks: int, use_se: bool, use_hardswish: bool) -> Any:
    tf.keras.utils.set_random_seed(20261231)
    inp = tf.keras.Input(batch_shape=shape, dtype=tf.float32)
    x = inp
    ch = shape[-1]
    for bi in range(n_blocks):
        h = tf.keras.layers.Conv2D(ch * 3, 1, padding="same", use_bias=True, name=f"b{bi}_exp")(x)
        if use_hardswish:
            h = tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t), name=f"b{bi}_hs1")(h)
        else:
            h = tf.keras.layers.ReLU(max_value=6.0, name=f"b{bi}_r1")(h)
        h = tf.keras.layers.DepthwiseConv2D(3, padding="same", use_bias=True, name=f"b{bi}_dw")(h)
        if use_hardswish:
            h = tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t), name=f"b{bi}_hs2")(h)
        else:
            h = tf.keras.layers.ReLU(max_value=6.0, name=f"b{bi}_r2")(h)
        if use_se:
            g = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name=f"b{bi}_se_gap")(h)
            g = tf.keras.layers.Conv2D(max(4, ch), 1, activation="relu", name=f"b{bi}_se_r")(g)
            g = tf.keras.layers.Conv2D(ch * 3, 1, name=f"b{bi}_se_e")(g)
            g = tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0, name=f"b{bi}_se_hs")(g)
            h = tf.keras.layers.Multiply(name=f"b{bi}_se_mul")([h, g])
        h = tf.keras.layers.Conv2D(ch, 1, padding="same", use_bias=True, name=f"b{bi}_proj")(h)
        x = tf.keras.layers.Add(name=f"b{bi}_add")([x, h])
    out = tf.keras.layers.GlobalAveragePooling2D(name="out_gap")(x)
    out = tf.keras.layers.Dense(3, name="out_logits")(out)
    return tf.keras.Model(inp, out)


def _find_first_divergence(trace: list[dict[str, Any]], threshold_lsb: int = 1) -> dict[str, Any] | None:
    for row in trace:
        if row.get("status") == "ok" and int(row.get("max_abs_lsb", 0)) >= threshold_lsb:
            return {
                "step": row["step"],
                "last_op": row["last_op"],
                "max_abs_lsb": row["max_abs_lsb"],
                "elementwise_mean_lsb": row["elementwise_mean_lsb"],
                "n_ops_total": row["n_ops_total"],
            }
    return None


def main() -> None:
    import tensorflow as tf

    p = argparse.ArgumentParser()
    p.add_argument("--validator", type=Path, required=True)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    shape = (1, 16, 16, 8)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mbv3_trace = [
            _eval_prefix(name, m, shape, args.validator, td_p)
            for name, m in _build_mbv3_se_block_stages(tf, shape)
        ]
        bcn_trace = [
            _eval_prefix(name, m, shape, args.validator, td_p)
            for name, m in _build_biocasenet_block_stages(tf, shape)
        ]
        deep_results = {
            "mbv3_6block_se_hswish": _eval_prefix(
                "deep_mbv3_se_hs", _build_deep_stack(tf, shape, 6, use_se=True, use_hardswish=True),
                shape, args.validator, td_p, arena_bytes=2 * 1024 * 1024,
            ),
            "mbv3_6block_se_relu6": _eval_prefix(
                "deep_mbv3_se_r6", _build_deep_stack(tf, shape, 6, use_se=True, use_hardswish=False),
                shape, args.validator, td_p, arena_bytes=2 * 1024 * 1024,
            ),
            "biocasenet_6block_nose_relu6": _eval_prefix(
                "deep_bcn_nose_r6", _build_deep_stack(tf, shape, 6, use_se=False, use_hardswish=False),
                shape, args.validator, td_p, arena_bytes=2 * 1024 * 1024,
            ),
        }

    report = {
        "runtime": "host_linux_x86_64_tflite_micro_0afb6241",
        "mbv3_se_block_trace": mbv3_trace,
        "mbv3_se_first_nonzero_diff": _find_first_divergence(mbv3_trace, threshold_lsb=1),
        "mbv3_se_first_gt1lsb_diff": _find_first_divergence(mbv3_trace, threshold_lsb=2),
        "biocasenet_block_trace": bcn_trace,
        "biocasenet_first_nonzero_diff": _find_first_divergence(bcn_trace, threshold_lsb=1),
        "biocasenet_first_gt1lsb_diff": _find_first_divergence(bcn_trace, threshold_lsb=2),
        "deep_stack_comparison": deep_results,
    }
    text = json.dumps(report, indent=2)
    print(text, flush=True)
    if args.out_json is not None:
        args.out_json.write_text(text + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
