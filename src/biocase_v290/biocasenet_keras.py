"""Native TensorFlow/Keras SE-free, ReLU6-only BioCASENet with genuine full-model QAT.

Mirrors `src/biocase_training/models/student/compact_audio.py::build_biocase_net_student`
in pure TensorFlow/Keras (NHWC) so that:
  1. Both standard stem `stride=(1, 2)` and compact `stride=(2, 2)` stem variants share
     identical blocks, depths, widths, and training/evaluation logic.
  2. Every operator is strictly TFLite Micro-native (CONV_2D, DEPTHWISE_CONV_2D, ADD, MEAN,
     FULLY_CONNECTED, PAD) — zero HARD_SWISH, zero MUL (no SE), zero RELU_0_TO_1.
  3. Genuine full-model weight + activation + BN-folded QAT uses native
     `tf.quantization.fake_quant_with_min_max_vars` and
     `tf.quantization.fake_quant_with_min_max_vars_per_channel` so learned quantization
     parameters can be lowered directly into persistent TFLite FlatBuffer quantization
     tensors (NO PyTorch->ONNX->onnx2tf range stripping).
  4. `export_biocasenet_qat_to_int8_tflite` explicitly audits whether learned QAT scales
     and zero points survived conversion into the FlatBuffer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

# Exact BioCASENet-v1 block specification matching compact_audio.py
BIOCASENET_BLOCK_SPECS: tuple[tuple[int, int, int, tuple[int, int], tuple[int, int]], ...] = (
    # (c_in, c_out, expand, stride, kernel_size)
    (32, 48, 2, (2, 2), (3, 3)),
    (48, 48, 3, (1, 1), (3, 3)),   # residual ADD
    (48, 64, 3, (2, 2), (5, 3)),   # asymmetric spectral-temporal kernel
    (64, 64, 3, (1, 1), (3, 3)),   # residual ADD
    (64, 128, 4, (2, 2), (3, 3)),
    (128, 128, 4, (1, 1), (3, 5)), # residual ADD
    (128, 192, 4, (2, 2), (3, 3)),
    (192, 192, 3, (1, 1), (3, 3)), # residual ADD
)


def _ch(c: int, width_mult: float) -> int:
    return max(16, int(round((c * width_mult) / 8.0)) * 8)


def calc_int8_affine_qparams(min_val: float, max_val: float) -> tuple[float, int]:
    """Compute INT8 [-128, 127] affine (scale, zero_point) ensuring 0.0 is representable."""
    lo = min(float(min_val), 0.0)
    hi = max(float(max_val), 0.0)
    scale = max((hi - lo) / 255.0, 1e-8)
    zp = int(round(-128.0 - lo / scale))
    zp = max(-128, min(127, zp))
    return float(scale), zp


def estimate_biocasenet_macs_and_params(
    *,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    stem_stride: tuple[int, int] = (1, 2),
    width_mult: float = 1.0,
    emb_dim: int = 320,
    num_targets: int = 3,
) -> dict[str, Any]:
    """Compute analytical MACs, parameter count, and peak spatial tensor size for BioCASENet."""
    import math

    h, w, c_in = input_shape
    total_macs = 0
    total_params = 0
    peak_act_bytes = h * w * c_in  # int8 (1 byte/elem)

    def _conv(ci: int, co: int, kh: int, kw: int, sh: int, sw: int, groups: int = 1, has_bias: bool = False) -> None:
        nonlocal h, w, total_macs, total_params, peak_act_bytes
        h_out = math.ceil(h / sh)
        w_out = math.ceil(w / sw)
        macs = h_out * w_out * co * (ci // groups) * kh * kw
        params = co * (ci // groups) * kh * kw + (co if has_bias else 0)
        total_macs += macs
        total_params += params
        # Track approximate 2-tensor live activation footprint (int8)
        pair_bytes = h * w * ci + h_out * w_out * co
        if pair_bytes > peak_act_bytes:
            peak_act_bytes = pair_bytes
        h, w = h_out, w_out

    c0 = _ch(32, width_mult)
    # Stem Conv + BN (folded bias=True at export)
    _conv(c_in, c0, 3, 3, stem_stride[0], stem_stride[1], groups=1, has_bias=True)
    stem_out_shape = [h, w, c0]
    stem_out_bytes = h * w * c0

    for ci_raw, co_raw, expand, (sh, sw), (kh, kw) in BIOCASENET_BLOCK_SPECS:
        ci = _ch(ci_raw, width_mult)
        co = _ch(co_raw, width_mult)
        mid = ci * expand
        if expand != 1:
            _conv(ci, mid, 1, 1, 1, 1, groups=1, has_bias=True)
        _conv(mid, mid, kh, kw, sh, sw, groups=mid, has_bias=True)
        _conv(mid, co, 1, 1, 1, 1, groups=1, has_bias=True)

    c_last = _ch(192, width_mult)
    _conv(c_last, emb_dim, 1, 1, 1, 1, groups=1, has_bias=True)
    # Classifier Dense
    total_macs += emb_dim * num_targets
    total_params += emb_dim * num_targets + num_targets

    return {
        "input_shape": list(input_shape),
        "stem_stride": list(stem_stride),
        "stem_output_shape": stem_out_shape,
        "stem_output_int8_bytes": int(stem_out_bytes),
        "peak_pair_activation_int8_bytes": int(peak_act_bytes),
        "total_macs": int(total_macs),
        "total_mmacs": round(total_macs / 1e6, 2),
        "folded_params": int(total_params),
        "estimated_int8_weights_bytes": int(total_params),
    }


@dataclass
class QATQuantRecord:
    """Learned activation quantization range for a single tensor boundary."""
    name: str
    min_val: float
    max_val: float
    scale: float
    zero_point: int


def get_keras_qat_layers() -> tuple[Any, Any, Any, Any, Any]:
    """Return the canonical native Keras full-model QAT layer classes.

    Returns:
      `(FakeQuantActKeras, PerChannelWeightFakeQuant, QATConv2DBN, QATDepthwiseConv2DBN, QATDense)`

    Reused across BioCASENet and MobileNetV2 so there is a single working QAT implementation.
    """
    import tensorflow as tf

    class FakeQuantActKeras(tf.keras.layers.Layer):
        """Per-tensor affine INT8 fake-quantization layer with persistent EMA range variables."""

        def __init__(self, momentum: float = 0.05, init_min: float = -1.0, init_max: float = 1.0, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.momentum = float(momentum)
            self.init_min = float(init_min)
            self.init_max = float(init_max)

        def build(self, input_shape_: Any) -> None:
            self.min_val = self.add_weight(
                name="min_val", shape=(), dtype=tf.float32,
                initializer=tf.keras.initializers.Constant(self.init_min), trainable=False,
            )
            self.max_val = self.add_weight(
                name="max_val", shape=(), dtype=tf.float32,
                initializer=tf.keras.initializers.Constant(self.init_max), trainable=False,
            )
            self.initialized = self.add_weight(
                name="initialized", shape=(), dtype=tf.float32,
                initializer=tf.keras.initializers.Constant(0.0), trainable=False,
            )
            super().build(input_shape_)

        def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
            if training:
                b_min = tf.minimum(tf.reduce_min(inputs), 0.0)
                b_max = tf.maximum(tf.reduce_max(inputs), 0.0)
                new_min = tf.where(
                    self.initialized > 0.5,
                    (1.0 - self.momentum) * self.min_val + self.momentum * b_min,
                    b_min,
                )
                new_max = tf.where(
                    self.initialized > 0.5,
                    (1.0 - self.momentum) * self.max_val + self.momentum * b_max,
                    b_max,
                )
                self.min_val.assign(new_min)
                self.max_val.assign(tf.maximum(new_max, new_min + 1e-6))
                self.initialized.assign(1.0)
            lo = tf.minimum(self.min_val, 0.0)
            hi = tf.maximum(self.max_val, lo + 1e-6)
            return tf.quantization.fake_quant_with_min_max_vars(
                inputs, min=lo, max=hi, num_bits=8, narrow_range=False,
            )

    class PerChannelWeightFakeQuant(tf.keras.layers.Layer):
        """Per-channel symmetric INT8 weight fake-quantization matching TFLite INT8 conv weights."""

        def __init__(self, channel_axis: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.channel_axis = int(channel_axis)

        def call(self, w: tf.Tensor) -> tf.Tensor:
            # TF's fake_quant_with_min_max_vars_per_channel always quantizes along the LAST axis.
            rank = len(w.shape)
            axis = self.channel_axis if self.channel_axis >= 0 else rank + self.channel_axis
            if axis != rank - 1:
                perm = [i for i in range(rank) if i != axis] + [axis]
                inv_perm = [perm.index(i) for i in range(rank)]
                w_last = tf.transpose(w, perm)
                max_abs = tf.maximum(tf.reduce_max(tf.abs(w_last), axis=list(range(rank - 1))), 1e-8)
                q_last = tf.quantization.fake_quant_with_min_max_vars_per_channel(
                    w_last, min=-max_abs, max=max_abs, num_bits=8, narrow_range=True,
                )
                return tf.transpose(q_last, inv_perm)
            axes = list(range(rank - 1))
            max_abs = tf.maximum(tf.reduce_max(tf.abs(w), axis=axes), 1e-8)
            return tf.quantization.fake_quant_with_min_max_vars_per_channel(
                w, min=-max_abs, max=max_abs, num_bits=8, narrow_range=True,
            )

    class QATConv2DBN(tf.keras.layers.Layer):
        """Conv2D + BatchNorm2d with analytical BN folding + per-channel INT8 weight fake-quant."""

        def __init__(
            self,
            filters: int,
            kernel_size: tuple[int, int] | int,
            strides: tuple[int, int] | int = (1, 1),
            padding: str = "same",
            bn_momentum: float = 0.9,
            bn_epsilon: float = 1e-5,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self.filters = int(filters)
            self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
            self.strides = (strides, strides) if isinstance(strides, int) else tuple(strides)
            self.padding = padding.upper()
            self.bn_momentum = float(bn_momentum)
            self.bn_epsilon = float(bn_epsilon)
            self.conv = tf.keras.layers.Conv2D(
                self.filters, self.kernel_size, strides=self.strides,
                padding=padding, use_bias=False, name=f"{self.name}_conv",
            )
            self.bn = tf.keras.layers.BatchNormalization(
                momentum=self.bn_momentum, epsilon=self.bn_epsilon, name=f"{self.name}_bn"
            )
            self.w_fq = PerChannelWeightFakeQuant(channel_axis=3, name=f"{self.name}_wfq")

        def build(self, input_shape_: Any) -> None:
            self.conv.build(input_shape_)
            out_shape = self.conv.compute_output_shape(input_shape_)
            self.bn.build(out_shape)
            super().build(input_shape_)

        def folded_weights(self) -> tuple[tf.Tensor, tf.Tensor]:
            inv_std = tf.math.rsqrt(self.bn.moving_variance + self.bn.epsilon)
            scale = self.bn.gamma * inv_std
            w_fold = self.conv.kernel * tf.reshape(scale, (1, 1, 1, -1))
            b_fold = -self.bn.moving_mean * scale + self.bn.beta
            return w_fold, b_fold

        def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
            if training:
                y_fp = self.conv(x)
                _ = self.bn(y_fp, training=True)
            w_fold, b_fold = self.folded_weights()
            w_q = self.w_fq(w_fold)
            y = tf.nn.conv2d(x, w_q, strides=[1, self.strides[0], self.strides[1], 1], padding=self.padding)
            return tf.nn.bias_add(y, b_fold)

    class QATDepthwiseConv2DBN(tf.keras.layers.Layer):
        """DepthwiseConv2D + BatchNorm2d with analytical BN folding + per-channel INT8 weight fake-quant."""

        def __init__(
            self,
            kernel_size: tuple[int, int] | int,
            strides: tuple[int, int] | int = (1, 1),
            padding: str = "same",
            bn_momentum: float = 0.9,
            bn_epsilon: float = 1e-5,
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self.kernel_size = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
            self.strides = (strides, strides) if isinstance(strides, int) else tuple(strides)
            self.padding = padding.upper()
            self.bn_momentum = float(bn_momentum)
            self.bn_epsilon = float(bn_epsilon)
            self.dw = tf.keras.layers.DepthwiseConv2D(
                self.kernel_size, strides=self.strides,
                padding=padding, use_bias=False, name=f"{self.name}_dw",
            )
            self.bn = tf.keras.layers.BatchNormalization(
                momentum=self.bn_momentum, epsilon=self.bn_epsilon, name=f"{self.name}_bn"
            )
            self.w_fq = PerChannelWeightFakeQuant(channel_axis=2, name=f"{self.name}_wfq")

        def build(self, input_shape_: Any) -> None:
            self.dw.build(input_shape_)
            out_shape = self.dw.compute_output_shape(input_shape_)
            self.bn.build(out_shape)
            super().build(input_shape_)

        def folded_weights(self) -> tuple[tf.Tensor, tf.Tensor]:
            inv_std = tf.math.rsqrt(self.bn.moving_variance + self.bn.epsilon)
            scale = self.bn.gamma * inv_std
            dw_k = getattr(self.dw, "depthwise_kernel", None)
            if dw_k is None:
                dw_k = self.dw.kernel
            w_fold = dw_k * tf.reshape(scale, (1, 1, -1, 1))
            b_fold = -self.bn.moving_mean * scale + self.bn.beta
            return w_fold, b_fold

        def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
            if training:
                y_fp = self.dw(x)
                _ = self.bn(y_fp, training=True)
            w_fold, b_fold = self.folded_weights()
            w_q = self.w_fq(w_fold)
            y = tf.nn.depthwise_conv2d(x, w_q, strides=[1, self.strides[0], self.strides[1], 1], padding=self.padding)
            return tf.nn.bias_add(y, b_fold)

    class QATDense(tf.keras.layers.Layer):
        """Dense layer with per-channel symmetric INT8 weight fake-quantization."""

        def __init__(self, units: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.dense = tf.keras.layers.Dense(int(units), use_bias=True, name=f"{self.name}_fc")
            self.w_fq = PerChannelWeightFakeQuant(channel_axis=1, name=f"{self.name}_wfq")

        def build(self, input_shape_: Any) -> None:
            self.dense.build(input_shape_)
            super().build(input_shape_)

        def call(self, x: tf.Tensor) -> tf.Tensor:
            w_q = self.w_fq(self.dense.kernel)
            return tf.matmul(x, w_q) + self.dense.bias

    return FakeQuantActKeras, PerChannelWeightFakeQuant, QATConv2DBN, QATDepthwiseConv2DBN, QATDense


def build_biocasenet_keras(
    *,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    stem_stride: tuple[int, int] = (1, 2),
    width_mult: float = 1.0,
    emb_dim: int = 320,
    num_targets: int = 3,
    dropout: float = 0.2,
    qat_mode: bool = False,
    ema_momentum: float = 0.05,
    name_prefix: str = "biocasenet",
) -> Any:
    """Build native Keras SE-free, ReLU6-only BioCASENet (FP32 or genuine full-model QAT).

    When `qat_mode=True`:
      - Every activation boundary uses a dedicated `FakeQuantActKeras` layer wrapping
        `tf.quantization.fake_quant_with_min_max_vars` with persistent EMA (min_val, max_val).
      - Every Conv2D / DepthwiseConv2D / Dense layer uses per-channel symmetric INT8 fake-quant
        weights (`tf.quantization.fake_quant_with_min_max_vars_per_channel`) during forward.
      - BatchNormalization layers are folded analytically during export (and stay in standard
        Keras Conv->BN order during FP32 training for exact weight transfer into QAT).
    """
    import tensorflow as tf

    FakeQuantActKeras, _PerChannelWeightFakeQuant, QATConv2DBN, QATDepthwiseConv2DBN, QATDense = get_keras_qat_layers()

    def _fq(x: Any, layer_name: str, init_min: float = -1.0, init_max: float = 1.0) -> Any:
        if not qat_mode:
            return x
        return FakeQuantActKeras(
            momentum=ema_momentum, init_min=init_min, init_max=init_max, name=f"{layer_name}_fq"
        )(x)

    def _conv_bn_relu6(x: Any, ch: int, k: tuple[int, int] | int, s: tuple[int, int], lname: str, act: bool = True) -> Any:
        if qat_mode:
            y = QATConv2DBN(ch, k, strides=s, padding="same", name=lname)(x)
        else:
            y = tf.keras.layers.Conv2D(ch, k, strides=s, padding="same", use_bias=False, name=f"{lname}_conv")(x)
            y = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name=f"{lname}_bn")(y)
        if act:
            y = tf.keras.layers.ReLU(max_value=6.0, name=f"{lname}_relu6")(y)
            y = _fq(y, lname, init_min=0.0, init_max=6.0)
        else:
            y = _fq(y, lname, init_min=-3.0, init_max=3.0)
        return y

    def _dw_bn_relu6(x: Any, k: tuple[int, int], s: tuple[int, int], lname: str) -> Any:
        if qat_mode:
            y = QATDepthwiseConv2DBN(k, strides=s, padding="same", name=lname)(x)
        else:
            y = tf.keras.layers.DepthwiseConv2D(k, strides=s, padding="same", use_bias=False, name=f"{lname}_dw")(x)
            y = tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5, name=f"{lname}_bn")(y)
        y = tf.keras.layers.ReLU(max_value=6.0, name=f"{lname}_relu6")(y)
        return _fq(y, lname, init_min=0.0, init_max=6.0)

    inp = tf.keras.Input(shape=input_shape, dtype=tf.float32, name="spec_nhwc")
    x = _fq(inp, f"{name_prefix}_input", init_min=-3.0, init_max=3.0)

    c0 = _ch(32, width_mult)
    x = _conv_bn_relu6(x, c0, (3, 3), stem_stride, f"{name_prefix}_stem", act=True)

    for bi, (ci_raw, co_raw, expand, stride, ksize) in enumerate(BIOCASENET_BLOCK_SPECS):
        ci = _ch(ci_raw, width_mult)
        co = _ch(co_raw, width_mult)
        use_res = (ci == co and stride == (1, 1))
        mid = ci * expand
        h = x
        if expand != 1:
            h = _conv_bn_relu6(h, mid, (1, 1), (1, 1), f"{name_prefix}_b{bi}_exp", act=True)
        h = _dw_bn_relu6(h, ksize, stride, f"{name_prefix}_b{bi}_dw")
        h = _conv_bn_relu6(h, co, (1, 1), (1, 1), f"{name_prefix}_b{bi}_proj", act=False)
        if use_res:
            x = tf.keras.layers.Add(name=f"{name_prefix}_b{bi}_add")([x, h])
            x = _fq(x, f"{name_prefix}_b{bi}_add", init_min=-4.0, init_max=4.0)
        else:
            x = h

    x = _conv_bn_relu6(x, emb_dim, (1, 1), (1, 1), f"{name_prefix}_head_conv", act=True)
    x = tf.keras.layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    x = _fq(x, f"{name_prefix}_gap", init_min=0.0, init_max=6.0)
    if dropout > 0.0:
        x = tf.keras.layers.Dropout(float(dropout), name=f"{name_prefix}_drop")(x)
    if qat_mode:
        logits = QATDense(num_targets, name=f"{name_prefix}_head")(x)
    else:
        logits = tf.keras.layers.Dense(num_targets, use_bias=True, name=f"{name_prefix}_head_fc")(x)
    logits = _fq(logits, f"{name_prefix}_logits", init_min=-6.0, init_max=6.0)

    return tf.keras.Model(inp, logits, name=f"{name_prefix}_{'qat' if qat_mode else 'fp32'}")


def copy_fp32_weights_to_qat_biocasenet(fp32_model: Any, qat_model: Any) -> int:
    """Copy trained FP32 BioCASENet Conv/DWConv/BN/Dense weights into a matching QAT model."""
    copied = 0
    for q_layer in qat_model.layers:
        cname = q_layer.__class__.__name__
        if cname == "QATConv2DBN":
            src_c = fp32_model.get_layer(f"{q_layer.name}_conv")
            src_b = fp32_model.get_layer(f"{q_layer.name}_bn")
            # Ensure sublayers are built
            if not q_layer.built:
                continue
            q_layer.conv.set_weights(src_c.get_weights())
            q_layer.bn.set_weights(src_b.get_weights())
            copied += 1
        elif cname == "QATDepthwiseConv2DBN":
            src_d = fp32_model.get_layer(f"{q_layer.name}_dw")
            src_b = fp32_model.get_layer(f"{q_layer.name}_bn")
            q_layer.dw.set_weights(src_d.get_weights())
            q_layer.bn.set_weights(src_b.get_weights())
            copied += 1
        elif cname == "QATDense":
            src_f = fp32_model.get_layer(f"{q_layer.name}_fc")
            q_layer.dense.set_weights(src_f.get_weights())
            copied += 1
    return copied


def export_biocasenet_qat_to_int8_tflite(
    qat_model: Any,
    *,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    stem_stride: tuple[int, int] = (1, 2),
    width_mult: float = 1.0,
    emb_dim: int = 320,
    num_targets: int = 3,
    name_prefix: str = "biocasenet",
    representative_samples: list[np.ndarray] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export a trained native Keras QAT BioCASENet to full-INT8 TFLite with range survival audit.

    Analytically folds every Conv+BN and DWConv+BN into plain bias-enabled Conv2D / DepthwiseConv2D
    layers, embeds learned `(min_val, max_val)` constants as `tf.quantization.fake_quant_with_min_max_vars`
    nodes inside the exported graph, converts via `TFLITE_BUILTINS_INT8` (zero float tensors,
    INT8 I/O, INT32 biases), and verifies that learned QAT quantization parameters survived into
    the final FlatBuffer.
    """
    import tensorflow as tf

    learned_ranges: dict[str, tuple[float, float]] = {}
    for layer in qat_model.layers:
        if layer.__class__.__name__ == "FakeQuantActKeras":
            lo = min(float(layer.min_val.numpy()), 0.0)
            hi = max(float(layer.max_val.numpy()), lo + 1e-6)
            learned_ranges[layer.name] = (lo, hi)

    def _const_fq(x: tf.Tensor, fq_name: str) -> tf.Tensor:
        lo, hi = learned_ranges.get(fq_name, (-1.0, 1.0))
        return tf.keras.layers.Lambda(
            lambda t, _lo=lo, _hi=hi: tf.quantization.fake_quant_with_min_max_vars(
                t, min=_lo, max=_hi, num_bits=8, narrow_range=False
            ),
            name=f"{fq_name}_const",
        )(x)

    # Build clean BN-folded inference model with embedded constant fake-quant nodes
    inp = tf.keras.Input(batch_shape=(1, *input_shape), dtype=tf.float32, name="spec_nhwc")
    x = _const_fq(inp, f"{name_prefix}_input_fq")

    c0 = _ch(32, width_mult)
    stem_l = tf.keras.layers.Conv2D(c0, (3, 3), strides=stem_stride, padding="same", use_bias=True, name=f"{name_prefix}_stem_folded")
    x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_stem_relu6")(stem_l(x))
    x = _const_fq(x, f"{name_prefix}_stem_fq")
    w_s, b_s = qat_model.get_layer(f"{name_prefix}_stem").folded_weights()
    stem_l.set_weights([w_s.numpy(), b_s.numpy()])

    for bi, (ci_raw, co_raw, expand, stride, ksize) in enumerate(BIOCASENET_BLOCK_SPECS):
        ci = _ch(ci_raw, width_mult)
        co = _ch(co_raw, width_mult)
        use_res = (ci == co and stride == (1, 1))
        mid = ci * expand
        h = x
        if expand != 1:
            el = tf.keras.layers.Conv2D(mid, (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_b{bi}_exp_folded")
            h = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_b{bi}_exp_relu6")(el(h))
            h = _const_fq(h, f"{name_prefix}_b{bi}_exp_fq")
            we, be = qat_model.get_layer(f"{name_prefix}_b{bi}_exp").folded_weights()
            el.set_weights([we.numpy(), be.numpy()])

        dl = tf.keras.layers.DepthwiseConv2D(ksize, strides=stride, padding="same", use_bias=True, name=f"{name_prefix}_b{bi}_dw_folded")
        h = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_b{bi}_dw_relu6")(dl(h))
        h = _const_fq(h, f"{name_prefix}_b{bi}_dw_fq")
        wd, bd = qat_model.get_layer(f"{name_prefix}_b{bi}_dw").folded_weights()
        dl.set_weights([wd.numpy(), bd.numpy()])

        pl = tf.keras.layers.Conv2D(co, (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_b{bi}_proj_folded")
        h = _const_fq(pl(h), f"{name_prefix}_b{bi}_proj_fq")
        wp, bp = qat_model.get_layer(f"{name_prefix}_b{bi}_proj").folded_weights()
        pl.set_weights([wp.numpy(), bp.numpy()])

        if use_res:
            x = tf.keras.layers.Add(name=f"{name_prefix}_b{bi}_add")([x, h])
            x = _const_fq(x, f"{name_prefix}_b{bi}_add_fq")
        else:
            x = h

    hl = tf.keras.layers.Conv2D(emb_dim, (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_head_conv_folded")
    x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_head_conv_relu6")(hl(x))
    x = _const_fq(x, f"{name_prefix}_head_conv_fq")
    wh, bh = qat_model.get_layer(f"{name_prefix}_head_conv").folded_weights()
    hl.set_weights([wh.numpy(), bh.numpy()])

    x = tf.keras.layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    x = _const_fq(x, f"{name_prefix}_gap_fq")

    fc = tf.keras.layers.Dense(num_targets, use_bias=True, name=f"{name_prefix}_head_folded")
    out = _const_fq(fc(x), f"{name_prefix}_logits_fq")
    src_fc = qat_model.get_layer(f"{name_prefix}_head").dense
    fc.set_weights(src_fc.get_weights())

    export_model = tf.keras.Model(inp, out, name=f"{name_prefix}_folded_export")

    # Convert to full-INT8 TFLite.
    # Because constant fake-quant nodes embed learned (min, max) directly in the graph,
    # TFLite lowers them straight into FlatBuffer quantization parameters.
    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    if representative_samples is not None:
        converter.representative_dataset = lambda: ([s.astype(np.float32)] for s in representative_samples)
    tflite_bytes = converter.convert()

    # Audit FlatBuffer contract & verify learned input/output scale survival
    interp = tf.lite.Interpreter(
        model_content=tflite_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    t_details = interp.get_tensor_details()
    ops = sorted({str(op.get("op_name", "")) for op in interp._get_ops_details()})
    float_tensors = [
        td["name"] for td in t_details
        if np.dtype(td["dtype"]).name in {"float32", "float16", "bfloat16"}
    ]
    int32_biases = sum(1 for td in t_details if np.dtype(td["dtype"]) == np.int32 and len(td["shape"]) == 1)

    in_lo, in_hi = learned_ranges.get(f"{name_prefix}_input_fq", (-1.0, 1.0))
    exp_in_s, exp_in_zp = calc_int8_affine_qparams(in_lo, in_hi)
    out_lo, out_hi = learned_ranges.get(f"{name_prefix}_logits_fq", (-1.0, 1.0))
    exp_out_s, exp_out_zp = calc_int8_affine_qparams(out_lo, out_hi)

    act_in_s, act_in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
    act_out_s, act_out_zp = float(out_d["quantization"][0]), int(out_d["quantization"][1])

    in_scale_ratio = act_in_s / max(exp_in_s, 1e-12)
    out_scale_ratio = act_out_s / max(exp_out_s, 1e-12)
    io_scales_survived = (
        abs(in_scale_ratio - 1.0) <= 0.05
        and abs(out_scale_ratio - 1.0) <= 0.05
        and abs(act_in_zp - exp_in_zp) <= 2
        and abs(act_out_zp - exp_out_zp) <= 2
    )

    # Topological intermediate activation scale audit:
    # MLIR/TFLite strips Lambda fake-quant layer names, so match exported op output tensors
    # in execution order against learned FakeQuantActKeras records (excluding input_fq).
    ordered_fq_names = [f"{name_prefix}_stem_fq"]
    for bi, (ci_raw, co_raw, expand, stride, _ksize) in enumerate(BIOCASENET_BLOCK_SPECS):
        ci = _ch(ci_raw, width_mult)
        co = _ch(co_raw, width_mult)
        if expand != 1:
            ordered_fq_names.append(f"{name_prefix}_b{bi}_exp_fq")
        ordered_fq_names.append(f"{name_prefix}_b{bi}_dw_fq")
        ordered_fq_names.append(f"{name_prefix}_b{bi}_proj_fq")
        if ci == co and stride == (1, 1):
            ordered_fq_names.append(f"{name_prefix}_b{bi}_add_fq")
    ordered_fq_names.extend([f"{name_prefix}_head_conv_fq", f"{name_prefix}_gap_fq", f"{name_prefix}_logits_fq"])

    t_by_idx = {int(td["index"]): td for td in t_details}
    op_out_details = [
        t_by_idx[int(op["outputs"][0])]
        for op in interp._get_ops_details()
        if len(op.get("outputs", [])) == 1 and int(op["outputs"][0]) in t_by_idx
        and str(op.get("op_name", "")) in {"CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "MEAN", "FULLY_CONNECTED"}
    ]
    inter_checks: list[dict[str, Any]] = []
    n_inter_survived = 0
    max_ratio_err = 0.0
    max_zp_err = 0
    for fq_name, td in zip(ordered_fq_names, op_out_details):
        lo, hi = learned_ranges.get(fq_name, (-1.0, 1.0))
        ls, lzp = calc_int8_affine_qparams(lo, hi)
        es = float(td["quantization"][0])
        ezp = int(td["quantization"][1])
        ratio = es / max(ls, 1e-12)
        ratio_err = abs(ratio - 1.0)
        zp_err = abs(ezp - lzp)
        ok = (ratio_err <= 0.05) and (zp_err <= 2)
        if ok:
            n_inter_survived += 1
        max_ratio_err = max(max_ratio_err, ratio_err)
        max_zp_err = max(max_zp_err, zp_err)
        inter_checks.append({
            "fq_name": fq_name,
            "learned_scale": round(ls, 8),
            "exported_scale": round(es, 8),
            "scale_ratio": round(ratio, 5),
            "learned_zp": lzp,
            "exported_zp": ezp,
            "survived": bool(ok),
        })
    topo_count_match = (len(op_out_details) == len(ordered_fq_names))
    all_inter_survived = bool(topo_count_match and n_inter_survived == len(ordered_fq_names))

    report = {
        "tflite_bytes": len(tflite_bytes),
        "tflite_mb": round(len(tflite_bytes) / (1024 * 1024), 4),
        "ops": ops,
        "n_ops": len(ops),
        "float_tensor_count": len(float_tensors),
        "int32_bias_count": int32_biases,
        "has_relu_0_to_1": "RELU_0_TO_1" in ops,
        "has_hard_swish": "HARD_SWISH" in ops,
        "has_mul": "MUL" in ops,
        "n_learned_fq_ranges": len(learned_ranges),
        "input_quant_expected": {"scale": round(exp_in_s, 8), "zero_point": exp_in_zp},
        "input_quant_exported": {"scale": round(act_in_s, 8), "zero_point": act_in_zp},
        "input_scale_ratio": round(in_scale_ratio, 5),
        "output_quant_expected": {"scale": round(exp_out_s, 8), "zero_point": exp_out_zp},
        "output_quant_exported": {"scale": round(act_out_s, 8), "zero_point": act_out_zp},
        "output_scale_ratio": round(out_scale_ratio, 5),
        "io_scales_survived": bool(io_scales_survived),
        "intermediate_scale_audit": {
            "topo_count_match": topo_count_match,
            "n_expected_layers": len(ordered_fq_names),
            "n_exported_ops_matched": len(op_out_details),
            "n_survived": n_inter_survived,
            "max_scale_ratio_err": round(max_ratio_err, 5),
            "max_zp_err": int(max_zp_err),
            "all_survived": all_inter_survived,
            "drifted_layers": [c for c in inter_checks if not c["survived"]][:10],
        },
        "contract_passed": (
            np.dtype(in_d["dtype"]) == np.int8
            and np.dtype(out_d["dtype"]) == np.int8
            and len(float_tensors) == 0
            and "RELU_0_TO_1" not in ops
        ),
    }
    return tflite_bytes, report
