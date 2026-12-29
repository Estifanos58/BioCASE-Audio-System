"""Generate a synthetic random-weight full-INT8 encoder + gated-attention MIL head pair
emitting the exact TFLM-compatible MobileNetV3-Large + MIL operator set (zero RELU_0_TO_1).

Used strictly by CI to validate end-to-end two-subgraph execution in pinned tflite-micro.
Uses zero dataset audio and zero private checkpoints.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def build_synthetic_pair(out_dir: Path) -> tuple[Path, Path]:
    import tensorflow as tf

    out_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(20261229)
    rng = np.random.default_rng(20261229)

    # 1. Encoder exercising ADD, CONV_2D, DEPTHWISE_CONV_2D, HARD_SWISH, MEAN, MUL, PAD, RESHAPE
    inp = tf.keras.Input(batch_shape=(1, 32, 32, 3), dtype=tf.float32)
    x = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(inp)
    x = tf.keras.layers.Lambda(lambda t: tf.keras.activations.hard_swish(t))(x)
    dw = tf.keras.layers.DepthwiseConv2D(3, padding="same")(x)
    se = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(dw)
    se = tf.keras.layers.Conv2D(8, 1, activation="relu")(se)
    se = tf.keras.layers.Conv2D(16, 1)(se)
    # TFLM-compatible Hardsigmoid: ReLU6(x + 3) / 6 (NO RELU_0_TO_1!)
    se = tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(se)
    x = tf.keras.layers.Add()([x, tf.keras.layers.Multiply()([dw, se])])
    emb = tf.keras.layers.GlobalAveragePooling2D()(x)
    enc_model = tf.keras.Model(inp, emb)

    enc_conv = tf.lite.TFLiteConverter.from_keras_model(enc_model)
    enc_conv.optimizations = [tf.lite.Optimize.DEFAULT]
    enc_conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    enc_conv.inference_input_type = tf.int8
    enc_conv.inference_output_type = tf.int8
    enc_conv.representative_dataset = lambda: ([rng.standard_normal((1, 32, 32, 3)).astype(np.float32)] for _ in range(16))
    enc_p = out_dir / "synthetic_mbv3_encoder_int8.tflite"
    enc_p.write_bytes(enc_conv.convert())

    # 2. Gated attention MIL head exercising FULLY_CONNECTED, MUL, RESHAPE, SOFTMAX, SUM, TANH
    h_in = tf.keras.Input(batch_shape=(1, 6, 16), dtype=tf.float32)
    a = tf.keras.layers.Dense(8, activation="tanh")(h_in)
    a = tf.keras.layers.Dense(1)(a)
    a = tf.keras.layers.Reshape((6,))(a)
    w = tf.keras.layers.Softmax(axis=-1)(a)
    w = tf.keras.layers.Reshape((6, 1))(w)
    pooled = tf.keras.layers.Lambda(lambda t: tf.reduce_sum(t[0] * t[1], axis=1))([h_in, w])
    logits = tf.keras.layers.Dense(3)(pooled)
    head_model = tf.keras.Model(h_in, logits)

    head_conv = tf.lite.TFLiteConverter.from_keras_model(head_model)
    head_conv.optimizations = [tf.lite.Optimize.DEFAULT]
    head_conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    head_conv.inference_input_type = tf.int8
    head_conv.inference_output_type = tf.int8
    head_conv.representative_dataset = lambda: ([rng.standard_normal((1, 6, 16)).astype(np.float32)] for _ in range(16))
    head_p = out_dir / "synthetic_mil_head_int8.tflite"
    head_p.write_bytes(head_conv.convert())
    return enc_p, head_p


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    e, h = build_synthetic_pair(args.out_dir)
    print(f"Generated {e} ({e.stat().st_size} B) and {h} ({h.stat().st_size} B)")
