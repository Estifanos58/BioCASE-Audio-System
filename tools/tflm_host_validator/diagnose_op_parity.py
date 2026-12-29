"""Isolate TFLite vs pinned TFLite Micro INT8 parity operator-by-operator.

Builds minimal single-op full-INT8 TFLite models (synthetic random weights, zero dataset audio)
for every operator used by BioCASE MobileNetV3-Large (ReLU6 SE) and gated attention MIL head,
runs each through both `tf.lite.Interpreter` (BUILTIN_WITHOUT_DEFAULT_DELEGATES) and
`tflm_host_validator --mode mobilenetv3`, and reports exact INT8 LSB differences.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _run_tflm(validator: Path, model_path: Path, in_bin: Path, arena_bytes: int = 262144) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [
            str(validator),
            "--mode", "mobilenetv3",
            "--model", str(model_path),
            "--input-bin", str(in_bin),
            "--arena-bytes", str(arena_bytes),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1]) if lines else {"status": "no_json", "stdout": proc.stdout}
    if proc.returncode != 0 and proc.stderr:
        payload["stderr"] = proc.stderr[-800:]
    return proc.returncode, payload


def _convert_int8(model: Any, shape: tuple[int, ...], rng: np.random.Generator, out_path: Path) -> None:
    import tensorflow as tf

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv.representative_dataset = lambda: ([rng.standard_normal(shape).astype(np.float32)] for _ in range(16))
    out_path.write_bytes(conv.convert())


def _test_model(name: str, model: Any, shape: tuple[int, ...], validator: Path, td: Path, rng: np.random.Generator) -> dict[str, Any]:
    import tensorflow as tf

    model_path = td / f"{name}.tflite"
    _convert_int8(model, shape, rng, model_path)
    interp = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    ops = sorted({str(op.get("op_name", "")) for op in interp._get_ops_details()})
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    max_lsb = 0
    mean_lsb = 0.0
    sample_tfl: list[int] = []
    sample_tflm: list[int] = []
    for i in range(4):
        x_q = rng.integers(-128, 128, size=list(in_det["shape"]), dtype=np.int8)
        in_bin = td / f"{name}_{i}.bin"
        in_bin.write_bytes(x_q.tobytes())
        interp.set_tensor(in_det["index"], x_q)
        interp.invoke()
        tfl_q = interp.get_tensor(out_det["index"]).reshape(-1).astype(np.int32)
        rc, res = _run_tflm(validator, model_path, in_bin)
        if rc != 0 or res.get("status") != "ok":
            return {"name": name, "ops": ops, "status": "error", "rc": rc, "res": res}
        tflm_q = np.asarray(res["outputs_int8"], dtype=np.int32).reshape(-1)
        assert tfl_q.shape == tflm_q.shape, f"{name}: shape mismatch tfl={tfl_q.shape} tflm={tflm_q.shape}"
        diff = np.abs(tfl_q - tflm_q)
        if i == 0:
            sample_tfl = tfl_q[:8].tolist()
            sample_tflm = tflm_q[:8].tolist()
        max_lsb = max(max_lsb, int(np.max(diff)))
        mean_lsb = max(mean_lsb, float(np.mean(diff)))

    return {
        "name": name,
        "ops": ops,
        "status": "ok",
        "max_abs_lsb_diff": max_lsb,
        "max_mean_lsb_diff": round(mean_lsb, 3),
        "out_shape": [int(x) for x in out_det["shape"]],
        "in_quant": [float(in_det["quantization"][0]), int(in_det["quantization"][1])],
        "out_quant": [float(out_det["quantization"][0]), int(out_det["quantization"][1])],
        "sample_tfl_int8": sample_tfl,
        "sample_tflm_int8": sample_tflm,
    }


def run_diagnostics(validator: Path) -> list[dict[str, Any]]:
    import tensorflow as tf

    rng = np.random.default_rng(20261229)
    specs: list[tuple[str, tuple[int, ...], Callable[[Any], Any]]] = [
        ("conv2d_s2", (1, 16, 16, 3), lambda x: tf.keras.layers.Conv2D(8, 3, strides=2, padding="same")(x)),
        ("hard_swish_only", (1, 8, 8, 8), lambda x: tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(x)),
        ("hard_swish_gap", (1, 16, 16, 8), lambda x: tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(x))),
        ("relu6_hardsigmoid", (1, 1, 1, 16), lambda x: tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(x)),
        ("se_mul_relu6_gap", (1, 8, 8, 8), lambda x: tf.keras.layers.GlobalAveragePooling2D()(
            tf.keras.layers.Multiply()([
                x,
                tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(
                    tf.keras.layers.Conv2D(8, 1)(tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(x))
                ),
            ])
        )),
        ("conv_hswish_dw_gap", (1, 32, 32, 3), lambda x: tf.keras.layers.GlobalAveragePooling2D()(
            tf.keras.layers.DepthwiseConv2D(3, padding="same")(
                tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(
                    tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(x)
                )
            )
        )),
        ("conv_hswish_add_gap", (1, 32, 32, 3), lambda x: (lambda h: tf.keras.layers.GlobalAveragePooling2D()(
            tf.keras.layers.Add()([h, tf.keras.layers.DepthwiseConv2D(3, padding="same")(h)])
        ))(tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(
            tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(x)
        ))),
        ("dense_tanh_fc", (1, 6, 16), lambda x: tf.keras.layers.Dense(8, activation="tanh")(x)),
        ("softmax_only", (1, 6), lambda x: tf.keras.layers.Softmax(axis=-1)(x)),
        ("mil_sum_only", (1, 6, 16), lambda x: tf.keras.layers.Lambda(lambda t: tf.reduce_sum(t, axis=1))(x)),
        ("conv_relu6_se_full_no_hswish", (1, 32, 32, 3), lambda x: (lambda h: (lambda dw: (lambda se:
            tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Add()([h, tf.keras.layers.Multiply()([dw, se])]))
        )(tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(
            tf.keras.layers.Conv2D(16, 1)(tf.keras.layers.Conv2D(8, 1, activation="relu")(tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(dw)))
        )))(tf.keras.layers.DepthwiseConv2D(3, padding="same")(h)))(tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(x))),
        ("conv_hswish_se_full", (1, 32, 32, 3), lambda x: (lambda h: (lambda dw: (lambda se:
            tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Add()([h, tf.keras.layers.Multiply()([dw, se])]))
        )(tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(
            tf.keras.layers.Conv2D(16, 1)(tf.keras.layers.Conv2D(8, 1, activation="relu")(tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(dw)))
        )))(tf.keras.layers.DepthwiseConv2D(3, padding="same")(h)))(
            tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(x))
        )),
        ("conv_hswish_decomposed_se_full", (1, 32, 32, 3), lambda x: (lambda h: (lambda dw: (lambda se:
            tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Add()([h, tf.keras.layers.Multiply()([dw, se])]))
        )(tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(
            tf.keras.layers.Conv2D(16, 1)(tf.keras.layers.Conv2D(8, 1, activation="relu")(tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(dw)))
        )))(tf.keras.layers.DepthwiseConv2D(3, padding="same")(h)))(
            tf.keras.layers.Lambda(lambda t: t * tf.nn.relu6(t + 3.0) / 6.0)(tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(x))
        )),
    ]

    results = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for name, shape, fn in specs:
            inp = tf.keras.Input(batch_shape=shape, dtype=tf.float32)
            model = tf.keras.Model(inp, fn(inp))
            res = _test_model(name, model, shape, validator, td_p, rng)
            results.append(res)
            print(json.dumps(res), flush=True)

        # Isolate the exact synthetic_mbv3_encoder_int8.tflite wrap-around (255 LSB -> +127 vs -128)
        rng_e = np.random.default_rng(20261229)
        inp = tf.keras.Input(batch_shape=(1, 32, 32, 3), dtype=tf.float32)
        x0 = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(inp)
        x1 = tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(x0)
        dw = tf.keras.layers.DepthwiseConv2D(3, padding="same")(x1)
        se0 = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(dw)
        se1 = tf.keras.layers.Conv2D(8, 1, activation="relu")(se0)
        se2 = tf.keras.layers.Conv2D(16, 1)(se1)
        se3 = tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(se2)
        mul_out = tf.keras.layers.Multiply()([dw, se3])
        add_out = tf.keras.layers.Add()([x1, mul_out])
        gap_out = tf.keras.layers.GlobalAveragePooling2D()(add_out)

        # Use the exact same seed & representative dataset, probing add_out vs gap_out
        for probe_name, out_t in [("exact_enc_add_out", add_out), ("exact_enc_mul_out", mul_out), ("exact_enc_gap_out", gap_out)]:
            rng_p = np.random.default_rng(20261229)
            m_probe = tf.keras.Model(inp, out_t)
            # Re-test both full-range [-128,127] and in-distribution quantized normal inputs
            p_path = td_p / f"{probe_name}.tflite"
            _convert_int8(m_probe, (1, 32, 32, 3), rng_p, p_path)
            it = tf.lite.Interpreter(
                model_path=str(p_path),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            it.allocate_tensors()
            in_d, out_d = it.get_input_details()[0], it.get_output_details()[0]
            in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
            for mode_lbl, x_q in [
                ("uniform_full_int8", np.random.default_rng(20261229).integers(-128, 128, size=list(in_d["shape"]), dtype=np.int8)),
                ("in_dist_gaussian", np.clip(np.round(np.random.default_rng(20261229).standard_normal(list(in_d["shape"])) / in_s) + in_zp, -128, 127).astype(np.int8)),
            ]:
                in_bin = td_p / f"{probe_name}_{mode_lbl}.bin"
                in_bin.write_bytes(x_q.tobytes())
                it.set_tensor(in_d["index"], x_q)
                it.invoke()
                tfl_q = it.get_tensor(out_d["index"]).reshape(-1).astype(np.int32)
                rc, res = _run_tflm(validator, p_path, in_bin, arena_bytes=524288)
                if rc == 0 and res.get("status") == "ok":
                    tflm_q = np.asarray(res["outputs_int8"], dtype=np.int32).reshape(-1)
                    d = np.abs(tfl_q - tflm_q)
                    print(json.dumps({
                        "probe": probe_name,
                        "input_mode": mode_lbl,
                        "out_quant": [float(out_d["quantization"][0]), int(out_d["quantization"][1])],
                        "max_abs_lsb": int(np.max(d)),
                        "n_gt1": int(np.sum(d > 1)),
                        "n_total": int(d.size),
                        "first_mismatch_idx": (int(np.argmax(d)) if int(np.max(d)) > 1 else -1),
                        "tfl_at_max": int(tfl_q[int(np.argmax(d))]),
                        "tflm_at_max": int(tflm_q[int(np.argmax(d))]),
                    }), flush=True)
                else:
                    print(json.dumps({"probe": probe_name, "input_mode": mode_lbl, "error": res}), flush=True)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validator", type=Path, required=True)
    args = p.parse_args()
    run_diagnostics(args.validator)
