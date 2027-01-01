"""Native TensorFlow/Keras ImageNet-pretrained MobileNetV2 with full-model QAT & compact bird head.

Reuses the exact canonical native Keras QAT layer classes from
`biocase_v290.biocasenet_keras.get_keras_qat_layers()` so there is a single working
QAT implementation across the repository.

Key properties:
  - Pure TFLite Micro-native ops: CONV_2D, DEPTHWISE_CONV_2D, ADD, MEAN, PAD, FULLY_CONNECTED.
  - Zero SE (`MUL`), zero `HARD_SWISH`, zero `RELU_0_TO_1` (ReLU6 only).
  - Supports ImageNet-pretrained weights ONLY (zero BirdNET / Perch / BirdSet checkpoints).
  - Exact Keras `correct_pad` + `VALID` padding for stride-2 convolutions so ImageNet weights
    transfer with zero feature-map mismatch.
  - Optional removal of the heavy 1280-channel final `Conv_1` expansion layer to keep
    `alpha=0.5` and `alpha=0.75` compact (well below 2 MB INT8).
  - Full topological intermediate activation quantization scale survival audit on export.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from biocase_v290.biocasenet_keras import calc_int8_affine_qparams, get_keras_qat_layers

# Exact Keras MobileNetV2 inverted residual schedule: (block_id, expansion, out_filters_raw, stride)
MOBILENETV2_BLOCK_SPECS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 16, 1),
    (1, 6, 24, 2),
    (2, 6, 24, 1),
    (3, 6, 32, 2),
    (4, 6, 32, 1),
    (5, 6, 32, 1),
    (6, 6, 64, 2),
    (7, 6, 64, 1),
    (8, 6, 64, 1),
    (9, 6, 64, 1),
    (10, 6, 96, 1),
    (11, 6, 96, 1),
    (12, 6, 96, 1),
    (13, 6, 160, 2),
    (14, 6, 160, 1),
    (15, 6, 160, 1),
    (16, 6, 320, 1),
)


def make_divisible_mnv2(v: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Exact channel rounding used by `tf.keras.applications.MobileNetV2`."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return int(new_v)


def correct_pad_2d(h: int, w: int, kernel_size: int = 3) -> tuple[tuple[int, int], tuple[int, int]]:
    """Exact asymmetric zero padding matching `keras.applications.imagenet_utils.correct_pad`."""
    adjust = (1 - h % 2, 1 - w % 2)
    k = (kernel_size, kernel_size)
    correct = (k[0] // 2, k[1] // 2)
    return (
        (correct[0] - adjust[0], correct[0]),
        (correct[1] - adjust[1], correct[1]),
    )


def estimate_mobilenetv2_macs_and_params(
    *,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    alpha: float = 0.5,
    emb_dim: int | None = 256,
    num_targets: int = 3,
    use_original_1280_head: bool = False,
) -> dict[str, Any]:
    """Compute analytical MACs, folded parameter count, and estimated INT8 weight bytes."""
    h, w, c_in = input_shape
    total_macs = 0
    total_params = 0

    def _conv(ci: int, co: int, kh: int, kw: int, sh: int, sw: int, groups: int = 1, valid_pad: bool = False) -> None:
        nonlocal h, w, total_macs, total_params
        if valid_pad:
            pt, pb = correct_pad_2d(h, w, kh)[0]
            pl, pr = correct_pad_2d(h, w, kw)[1]
            h_out = (h + pt + pb - kh) // sh + 1
            w_out = (w + pl + pr - kw) // sw + 1
        else:
            h_out = math.ceil(h / sh)
            w_out = math.ceil(w / sw)
        total_macs += h_out * w_out * co * (ci // groups) * kh * kw
        total_params += co * (ci // groups) * kh * kw + co
        h, w = h_out, w_out

    first_f = make_divisible_mnv2(32 * alpha, 8)
    _conv(c_in, first_f, 3, 3, 2, 2, groups=1, valid_pad=True)
    ci = first_f

    for _bid, expansion, out_raw, stride in MOBILENETV2_BLOCK_SPECS:
        co = make_divisible_mnv2(out_raw * alpha, 8)
        if expansion != 1:
            mid = ci * expansion
            _conv(ci, mid, 1, 1, 1, 1, groups=1, valid_pad=False)
        else:
            mid = ci
        _conv(mid, mid, 3, 3, stride, stride, groups=mid, valid_pad=(stride == 2))
        _conv(mid, co, 1, 1, 1, 1, groups=1, valid_pad=False)
        ci = co

    if use_original_1280_head:
        last_f = make_divisible_mnv2(1280 * alpha, 8) if alpha > 1.0 else 1280
        _conv(ci, last_f, 1, 1, 1, 1, groups=1, valid_pad=False)
        ci = last_f
    elif emb_dim is not None:
        _conv(ci, int(emb_dim), 1, 1, 1, 1, groups=1, valid_pad=False)
        ci = int(emb_dim)

    total_macs += ci * num_targets
    total_params += ci * num_targets + num_targets

    return {
        "input_shape": list(input_shape),
        "alpha": float(alpha),
        "emb_dim": int(ci),
        "use_original_1280_head": bool(use_original_1280_head),
        "total_macs": int(total_macs),
        "total_mmacs": round(total_macs / 1e6, 2),
        "folded_params": int(total_params),
        "estimated_int8_weights_mb": round(total_params / (1024 * 1024), 4),
    }


def _block_spec_layers(alpha: float) -> list[tuple[int, int, int, int, bool]]:
    """Return `(block_id, ci, co, expansion, stride, use_res)` list for given alpha."""
    out = []
    ci = make_divisible_mnv2(32 * alpha, 8)
    for bid, expansion, out_raw, stride in MOBILENETV2_BLOCK_SPECS:
        co = make_divisible_mnv2(out_raw * alpha, 8)
        use_res = (ci == co and stride == 1 and bid > 0)
        out.append((bid, ci, co, expansion, stride, use_res))
        ci = co
    return out


def build_mobilenetv2_keras(
    *,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    alpha: float = 0.5,
    emb_dim: int | None = 256,
    num_targets: int = 3,
    dropout: float = 0.25,
    use_original_1280_head: bool = False,
    qat_mode: bool = False,
    ema_momentum: float = 0.05,
    name_prefix: str = "mnv2",
) -> Any:
    """Build native Keras MobileNetV2 (FP32 or genuine full-model QAT) with compact bird head."""
    import tensorflow as tf

    FakeQuantActKeras, _PerChannelWeightFakeQuant, QATConv2DBN, QATDepthwiseConv2DBN, QATDense = get_keras_qat_layers()

    def _fq(x: Any, layer_name: str, init_min: float = -1.0, init_max: float = 1.0) -> Any:
        if not qat_mode:
            return x
        return FakeQuantActKeras(
            momentum=ema_momentum, init_min=init_min, init_max=init_max, name=f"{layer_name}_fq"
        )(x)

    def _conv_bn(x: Any, ch: int, k: tuple[int, int], s: tuple[int, int], pad: str, lname: str, act: bool) -> Any:
        if qat_mode:
            y = QATConv2DBN(ch, k, strides=s, padding=pad, bn_momentum=0.999, bn_epsilon=1e-3, name=lname)(x)
        else:
            y = tf.keras.layers.Conv2D(ch, k, strides=s, padding=pad, use_bias=False, name=f"{lname}_conv")(x)
            y = tf.keras.layers.BatchNormalization(momentum=0.999, epsilon=1e-3, name=f"{lname}_bn")(y)
        if act:
            y = tf.keras.layers.ReLU(max_value=6.0, name=f"{lname}_relu6")(y)
            return _fq(y, lname, init_min=0.0, init_max=6.0)
        return _fq(y, lname, init_min=-3.0, init_max=3.0)

    def _dw_bn(x: Any, k: tuple[int, int], s: tuple[int, int], pad: str, lname: str) -> Any:
        if qat_mode:
            y = QATDepthwiseConv2DBN(k, strides=s, padding=pad, bn_momentum=0.999, bn_epsilon=1e-3, name=lname)(x)
        else:
            y = tf.keras.layers.DepthwiseConv2D(k, strides=s, padding=pad, use_bias=False, name=f"{lname}_dw")(x)
            y = tf.keras.layers.BatchNormalization(momentum=0.999, epsilon=1e-3, name=f"{lname}_bn")(y)
        y = tf.keras.layers.ReLU(max_value=6.0, name=f"{lname}_relu6")(y)
        return _fq(y, lname, init_min=0.0, init_max=6.0)

    inp = tf.keras.Input(shape=input_shape, dtype=tf.float32, name="spec_nhwc")
    x = _fq(inp, f"{name_prefix}_input", init_min=-3.0, init_max=3.0)

    first_f = make_divisible_mnv2(32 * alpha, 8)
    pad0 = correct_pad_2d(int(x.shape[1]), int(x.shape[2]), 3)
    x = tf.keras.layers.ZeroPadding2D(padding=pad0, name=f"{name_prefix}_stem_pad")(x)
    x = _conv_bn(x, first_f, (3, 3), (2, 2), "valid", f"{name_prefix}_stem", act=True)

    for bid, ci, co, expansion, stride, use_res in _block_spec_layers(alpha):
        h = x
        if expansion != 1:
            h = _conv_bn(h, ci * expansion, (1, 1), (1, 1), "same", f"{name_prefix}_b{bid}_exp", act=True)
        if stride == 2:
            pad_b = correct_pad_2d(int(h.shape[1]), int(h.shape[2]), 3)
            h = tf.keras.layers.ZeroPadding2D(padding=pad_b, name=f"{name_prefix}_b{bid}_pad")(h)
            h = _dw_bn(h, (3, 3), (2, 2), "valid", f"{name_prefix}_b{bid}_dw")
        else:
            h = _dw_bn(h, (3, 3), (1, 1), "same", f"{name_prefix}_b{bid}_dw")
        h = _conv_bn(h, co, (1, 1), (1, 1), "same", f"{name_prefix}_b{bid}_proj", act=False)
        if use_res:
            x = tf.keras.layers.Add(name=f"{name_prefix}_b{bid}_add")([x, h])
            x = _fq(x, f"{name_prefix}_b{bid}_add", init_min=-4.0, init_max=4.0)
        else:
            x = h

    if use_original_1280_head:
        last_f = make_divisible_mnv2(1280 * alpha, 8) if alpha > 1.0 else 1280
        x = _conv_bn(x, last_f, (1, 1), (1, 1), "same", f"{name_prefix}_head_conv", act=True)
    elif emb_dim is not None:
        x = _conv_bn(x, int(emb_dim), (1, 1), (1, 1), "same", f"{name_prefix}_head_conv", act=True)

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


def load_imagenet_weights_into_mobilenetv2_fp32(
    model: Any,
    *,
    alpha: float = 0.5,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    name_prefix: str = "mnv2",
    weights: str | None = "imagenet",
    copy_original_1280_head: bool = False,
) -> dict[str, Any]:
    """Transfer clean ImageNet-pretrained weights from `tf.keras.applications.MobileNetV2`.

    Explicitly avoids BirdNET/Perch/BirdSet or any bird-audio checkpoints.
    """
    import tensorflow as tf

    ref = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, alpha=alpha, include_top=False, weights=weights
    )

    pairs: list[tuple[str, str]] = [
        ("Conv1", f"{name_prefix}_stem_conv"),
        ("bn_Conv1", f"{name_prefix}_stem_bn"),
    ]
    for bid, _ci, _co, expansion, _stride, _use_res in _block_spec_layers(alpha):
        if bid == 0:
            pairs.extend([
                ("expanded_conv_depthwise", f"{name_prefix}_b0_dw_dw"),
                ("expanded_conv_depthwise_BN", f"{name_prefix}_b0_dw_bn"),
                ("expanded_conv_project", f"{name_prefix}_b0_proj_conv"),
                ("expanded_conv_project_BN", f"{name_prefix}_b0_proj_bn"),
            ])
        else:
            if expansion != 1:
                pairs.extend([
                    (f"block_{bid}_expand", f"{name_prefix}_b{bid}_exp_conv"),
                    (f"block_{bid}_expand_BN", f"{name_prefix}_b{bid}_exp_bn"),
                ])
            pairs.extend([
                (f"block_{bid}_depthwise", f"{name_prefix}_b{bid}_dw_dw"),
                (f"block_{bid}_depthwise_BN", f"{name_prefix}_b{bid}_dw_bn"),
                (f"block_{bid}_project", f"{name_prefix}_b{bid}_proj_conv"),
                (f"block_{bid}_project_BN", f"{name_prefix}_b{bid}_proj_bn"),
            ])
    if copy_original_1280_head:
        pairs.extend([
            ("Conv_1", f"{name_prefix}_head_conv_conv"),
            ("Conv_1_bn", f"{name_prefix}_head_conv_bn"),
        ])

    copied = 0
    mismatches: list[str] = []
    for src_name, dst_name in pairs:
        try:
            src_l = ref.get_layer(src_name)
            dst_l = model.get_layer(dst_name)
            sw = src_l.get_weights()
            dw = dst_l.get_weights()
            if len(sw) != len(dw) or any(a.shape != b.shape for a, b in zip(sw, dw)):
                mismatches.append(f"{src_name}->{dst_name}: shape mismatch {[a.shape for a in sw]} vs {[b.shape for b in dw]}")
                continue
            dst_l.set_weights(sw)
            copied += 1
        except Exception as exc:
            mismatches.append(f"{src_name}->{dst_name}: {type(exc).__name__}: {exc}")

    return {
        "weights_source": f"keras_applications_MobileNetV2_{weights}",
        "alpha": float(alpha),
        "n_pairs_expected": len(pairs),
        "n_layers_copied": copied,
        "mismatches": mismatches,
        "transfer_ok": (copied == len(pairs) and len(mismatches) == 0),
    }


def copy_fp32_weights_to_qat_mobilenetv2(fp32_model: Any, qat_model: Any) -> int:
    """Copy trained FP32 MobileNetV2 Conv/DWConv/BN/Dense weights into a matching QAT model."""
    copied = 0
    for q_layer in qat_model.layers:
        cname = q_layer.__class__.__name__
        if cname == "QATConv2DBN":
            src_c = fp32_model.get_layer(f"{q_layer.name}_conv")
            src_b = fp32_model.get_layer(f"{q_layer.name}_bn")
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


def export_mobilenetv2_qat_to_int8_tflite(
    qat_model: Any,
    *,
    input_shape: tuple[int, int, int] = (128, 301, 3),
    alpha: float = 0.5,
    emb_dim: int | None = 256,
    num_targets: int = 3,
    use_original_1280_head: bool = False,
    name_prefix: str = "mnv2",
    representative_samples: list[np.ndarray] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Export a native Keras QAT MobileNetV2 to full-INT8 TFLite with topological scale survival audit."""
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

    inp = tf.keras.Input(batch_shape=(1, *input_shape), dtype=tf.float32, name="spec_nhwc")
    x = _const_fq(inp, f"{name_prefix}_input_fq")

    first_f = make_divisible_mnv2(32 * alpha, 8)
    pad0 = correct_pad_2d(int(x.shape[1]), int(x.shape[2]), 3)
    x = tf.keras.layers.ZeroPadding2D(padding=pad0, name=f"{name_prefix}_stem_pad")(x)
    stem_l = tf.keras.layers.Conv2D(first_f, (3, 3), strides=(2, 2), padding="valid", use_bias=True, name=f"{name_prefix}_stem_folded")
    x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_stem_relu6")(stem_l(x))
    x = _const_fq(x, f"{name_prefix}_stem_fq")
    ws, bs = qat_model.get_layer(f"{name_prefix}_stem").folded_weights()
    stem_l.set_weights([ws.numpy(), bs.numpy()])

    ordered_fq_names = [f"{name_prefix}_stem_fq"]
    for bid, ci, co, expansion, stride, use_res in _block_spec_layers(alpha):
        h = x
        if expansion != 1:
            el = tf.keras.layers.Conv2D(ci * expansion, (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_b{bid}_exp_folded")
            h = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_b{bid}_exp_relu6")(el(h))
            h = _const_fq(h, f"{name_prefix}_b{bid}_exp_fq")
            we, be = qat_model.get_layer(f"{name_prefix}_b{bid}_exp").folded_weights()
            el.set_weights([we.numpy(), be.numpy()])
            ordered_fq_names.append(f"{name_prefix}_b{bid}_exp_fq")

        if stride == 2:
            pad_b = correct_pad_2d(int(h.shape[1]), int(h.shape[2]), 3)
            h = tf.keras.layers.ZeroPadding2D(padding=pad_b, name=f"{name_prefix}_b{bid}_pad")(h)
            dl = tf.keras.layers.DepthwiseConv2D((3, 3), strides=(2, 2), padding="valid", use_bias=True, name=f"{name_prefix}_b{bid}_dw_folded")
        else:
            dl = tf.keras.layers.DepthwiseConv2D((3, 3), strides=(1, 1), padding="same", use_bias=True, name=f"{name_prefix}_b{bid}_dw_folded")
        h = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_b{bid}_dw_relu6")(dl(h))
        h = _const_fq(h, f"{name_prefix}_b{bid}_dw_fq")
        wd, bd = qat_model.get_layer(f"{name_prefix}_b{bid}_dw").folded_weights()
        dl.set_weights([wd.numpy(), bd.numpy()])
        ordered_fq_names.append(f"{name_prefix}_b{bid}_dw_fq")

        pl = tf.keras.layers.Conv2D(co, (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_b{bid}_proj_folded")
        h = _const_fq(pl(h), f"{name_prefix}_b{bid}_proj_fq")
        wp, bp = qat_model.get_layer(f"{name_prefix}_b{bid}_proj").folded_weights()
        pl.set_weights([wp.numpy(), bp.numpy()])
        ordered_fq_names.append(f"{name_prefix}_b{bid}_proj_fq")

        if use_res:
            x = tf.keras.layers.Add(name=f"{name_prefix}_b{bid}_add")([x, h])
            x = _const_fq(x, f"{name_prefix}_b{bid}_add_fq")
            ordered_fq_names.append(f"{name_prefix}_b{bid}_add_fq")
        else:
            x = h

    if use_original_1280_head:
        last_f = make_divisible_mnv2(1280 * alpha, 8) if alpha > 1.0 else 1280
        hl = tf.keras.layers.Conv2D(last_f, (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_head_conv_folded")
        x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_head_conv_relu6")(hl(x))
        x = _const_fq(x, f"{name_prefix}_head_conv_fq")
        wh, bh = qat_model.get_layer(f"{name_prefix}_head_conv").folded_weights()
        hl.set_weights([wh.numpy(), bh.numpy()])
        ordered_fq_names.append(f"{name_prefix}_head_conv_fq")
    elif emb_dim is not None:
        hl = tf.keras.layers.Conv2D(int(emb_dim), (1, 1), padding="same", use_bias=True, name=f"{name_prefix}_head_conv_folded")
        x = tf.keras.layers.ReLU(max_value=6.0, name=f"{name_prefix}_head_conv_relu6")(hl(x))
        x = _const_fq(x, f"{name_prefix}_head_conv_fq")
        wh, bh = qat_model.get_layer(f"{name_prefix}_head_conv").folded_weights()
        hl.set_weights([wh.numpy(), bh.numpy()])
        ordered_fq_names.append(f"{name_prefix}_head_conv_fq")

    x = tf.keras.layers.GlobalAveragePooling2D(name=f"{name_prefix}_gap")(x)
    x = _const_fq(x, f"{name_prefix}_gap_fq")
    ordered_fq_names.append(f"{name_prefix}_gap_fq")

    fc = tf.keras.layers.Dense(num_targets, use_bias=True, name=f"{name_prefix}_head_folded")
    out = _const_fq(fc(x), f"{name_prefix}_logits_fq")
    fc.set_weights(qat_model.get_layer(f"{name_prefix}_head").dense.get_weights())
    ordered_fq_names.append(f"{name_prefix}_logits_fq")

    export_model = tf.keras.Model(inp, out, name=f"{name_prefix}_folded_export")

    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    if representative_samples is not None:
        converter.representative_dataset = lambda: ([s.astype(np.float32)] for s in representative_samples)
    tflite_bytes = converter.convert()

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

    io_scales_survived = (
        abs(act_in_s / max(exp_in_s, 1e-12) - 1.0) <= 0.05
        and abs(act_out_s / max(exp_out_s, 1e-12) - 1.0) <= 0.05
        and abs(act_in_zp - exp_in_zp) <= 2
        and abs(act_out_zp - exp_out_zp) <= 2
    )

    t_by_idx = {int(td["index"]): td for td in t_details}
    op_out_details = [
        t_by_idx[int(op["outputs"][0])]
        for op in interp._get_ops_details()
        if len(op.get("outputs", [])) == 1 and int(op["outputs"][0]) in t_by_idx
        and str(op.get("op_name", "")) in {"CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "MEAN", "FULLY_CONNECTED"}
    ]
    n_inter_survived = 0
    max_ratio_err = 0.0
    max_zp_err = 0
    drifted: list[dict[str, Any]] = []
    for fq_name, td in zip(ordered_fq_names, op_out_details):
        lo, hi = learned_ranges.get(fq_name, (-1.0, 1.0))
        ls, lzp = calc_int8_affine_qparams(lo, hi)
        es, ezp = float(td["quantization"][0]), int(td["quantization"][1])
        ratio_err = abs(es / max(ls, 1e-12) - 1.0)
        zp_err = abs(ezp - lzp)
        ok = (ratio_err <= 0.05) and (zp_err <= 2)
        if ok:
            n_inter_survived += 1
        else:
            drifted.append({
                "fq_name": fq_name,
                "scale_ratio": round(es / max(ls, 1e-12), 5),
                "learned_zp": lzp,
                "exported_zp": ezp,
            })
        max_ratio_err = max(max_ratio_err, ratio_err)
        max_zp_err = max(max_zp_err, zp_err)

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
        "io_scales_survived": bool(io_scales_survived),
        "intermediate_scale_audit": {
            "topo_count_match": topo_count_match,
            "n_expected_layers": len(ordered_fq_names),
            "n_exported_ops_matched": len(op_out_details),
            "n_survived": n_inter_survived,
            "max_scale_ratio_err": round(max_ratio_err, 5),
            "max_zp_err": int(max_zp_err),
            "all_survived": all_inter_survived,
            "drifted_layers": drifted[:10],
        },
        "contract_passed": (
            np.dtype(in_d["dtype"]) == np.int8
            and np.dtype(out_d["dtype"]) == np.int8
            and len(float_tensors) == 0
            and "RELU_0_TO_1" not in ops
            and "HARD_SWISH" not in ops
            and "MUL" not in ops
        ),
    }
    return tflite_bytes, report
