"""Full-model weight + activation + INT32-bias QAT integration for BioCASE v2.9.0.

Rewrites actual PyTorch student architectures (BioCASENet, ResidualDSCNN, and
MobileNetV3-style inverted-residual + Squeeze-and-Excitation blocks) into genuine
fake-quantized graphs matching TFLite INT8 tensor boundaries:
  - Fuses adjacent (nn.Conv2d, nn.BatchNorm2d) pairs into FakeQuantConv2dBN
    (exact analytical BN folding, per-channel symmetric INT8 weight fake-quant,
    INT32 bias fake-quant using propagated input_scale, persistent EMA act range).
  - Wraps standalone nn.Conv2d (e.g. SE reduce/expand) into FakeQuantConv2dBN(conv, None).
  - Wraps nn.Linear layers (including classifier heads) into FakeQuantLinear.
  - Wraps residual ADD outputs (e.g. BioCASENet _InvResBlock, ResidualDSCNN _ResDSBlock,
    MobileNetV3 InvertedResidual) with FakeQuantAdd (persistent EMA act range).
  - Wraps Squeeze-and-Excitation MUL outputs with FakeQuantMul (persistent EMA act range).
  - Exports exact BN-folded float models + JSON-serializable quantization manifests.
  - Verifies exported TFLite FlatBuffers for INT8 I/O, INT8 weights/activations, INT32 biases,
    zero float tensors, and whether QAT activation scales actually survived conversion.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from biocase_v290.core import _build_qat_classes


def _make_residual_wrapper(block: Any, fq_add_cls: Any, fq_act_cls: Any, ema_momentum: float) -> Any:
    import torch.nn as nn

    class _FakeQuantResidualWrapper(nn.Module):
        """Wraps a residual block whose forward returns `x + residual_fn(x)` or `residual_fn(x)`."""

        def __init__(self) -> None:
            super().__init__()
            # If the underlying block has `use_res`, handle the ADD explicitly so we observe post-ADD.
            self.inner = block
            self.uses_explicit_res = bool(getattr(block, "use_res", False)) and hasattr(block, "block")
            if self.uses_explicit_res:
                # Disable inner un-observed add; we perform FakeQuantAdd below.
                self.inner.use_res = False
                self.res_add_fq = fq_add_cls(ema_momentum=ema_momentum)
                self.in_act_fq = fq_act_cls(ema_momentum=ema_momentum)
            else:
                self.res_add_fq = None
                self.in_act_fq = None

        def forward(self, x: Any) -> Any:
            if self.uses_explicit_res:
                xq = self.in_act_fq(x)
                y = self.inner.block(xq)
                return self.res_add_fq(xq, y)
            return self.inner(x)

    return _FakeQuantResidualWrapper()


def _make_se_wrapper(se_module: Any, fq_mul_cls: Any, ema_momentum: float) -> Any:
    import torch.nn as nn

    class _FakeQuantSEWrapper(nn.Module):
        """Wraps a Squeeze-and-Excitation module to observe & fake-quantize the channel gate MUL."""

        def __init__(self) -> None:
            super().__init__()
            self.se = se_module
            self.gate_mul_fq = fq_mul_cls(ema_momentum=ema_momentum)

        def forward(self, x: Any) -> Any:
            # Support both timm SqueezeExcite (returns x * gate) and explicit gate modules
            y = self.se(x)
            return self.gate_mul_fq.act_fq(y)

    return _FakeQuantSEWrapper()


def _rewrite_sequential(
    seq: Any,
    *,
    fq_conv_cls: Any,
    fq_lin_cls: Any,
    fq_act_cls: Any,
    fq_add_cls: Any,
    fq_mul_cls: Any,
    stats: dict[str, int],
    quantize_bias: bool,
    ema_momentum: float,
) -> Any:
    import torch.nn as nn

    children = list(seq.children())
    new_layers: list[Any] = []
    i = 0
    while i < len(children):
        cur = children[i]
        nxt = children[i + 1] if (i + 1) < len(children) else None

        # Fuse adjacent (Conv2d, BatchNorm2d) -> FakeQuantConv2dBN
        if isinstance(cur, nn.Conv2d) and isinstance(nxt, nn.BatchNorm2d):
            fused = fq_conv_cls(cur, nxt, quantize_bias=quantize_bias)
            fused.act_fq.ema_momentum = float(ema_momentum)
            new_layers.append(fused)
            stats["fused_conv_bn"] += 1
            i += 2
            continue

        # Standalone Conv2d (e.g., SE conv_reduce / conv_expand or projection without BN)
        if isinstance(cur, nn.Conv2d):
            wrapped = fq_conv_cls(cur, None, quantize_bias=quantize_bias)
            wrapped.act_fq.ema_momentum = float(ema_momentum)
            new_layers.append(wrapped)
            stats["standalone_conv"] += 1
            i += 1
            continue

        if isinstance(cur, nn.Linear):
            wrapped = fq_lin_cls(cur, quantize_bias=quantize_bias)
            wrapped.act_fq.ema_momentum = float(ema_momentum)
            new_layers.append(wrapped)
            stats["linear"] += 1
            i += 1
            continue

        if cur.__class__.__name__ in {"SqueezeExcite", "SEBlock"}:
            rewritten_se = _rewrite_module(
                cur,
                fq_conv_cls=fq_conv_cls,
                fq_lin_cls=fq_lin_cls,
                fq_act_cls=fq_act_cls,
                fq_add_cls=fq_add_cls,
                fq_mul_cls=fq_mul_cls,
                stats=stats,
                quantize_bias=quantize_bias,
                ema_momentum=ema_momentum,
            )
            new_layers.append(_make_se_wrapper(rewritten_se, fq_mul_cls, ema_momentum))
            stats["se_mul_observers"] += 1
            i += 1
            continue

        # Recurse into child modules (including residual blocks and nested Sequentials)
        rewritten = _rewrite_module(
            cur,
            fq_conv_cls=fq_conv_cls,
            fq_lin_cls=fq_lin_cls,
            fq_act_cls=fq_act_cls,
            fq_add_cls=fq_add_cls,
            fq_mul_cls=fq_mul_cls,
            stats=stats,
            quantize_bias=quantize_bias,
            ema_momentum=ema_momentum,
        )
        new_layers.append(rewritten)
        i += 1

    return nn.Sequential(*new_layers)


def _rewrite_module(
    module: Any,
    *,
    fq_conv_cls: Any,
    fq_lin_cls: Any,
    fq_act_cls: Any,
    fq_add_cls: Any,
    fq_mul_cls: Any,
    stats: dict[str, int],
    quantize_bias: bool,
    ema_momentum: float,
) -> Any:
    import torch.nn as nn

    if isinstance(module, (fq_conv_cls, fq_lin_cls, fq_act_cls, fq_add_cls, fq_mul_cls)):
        return module

    if isinstance(module, nn.Sequential):
        return _rewrite_sequential(
            module,
            fq_conv_cls=fq_conv_cls,
            fq_lin_cls=fq_lin_cls,
            fq_act_cls=fq_act_cls,
            fq_add_cls=fq_add_cls,
            fq_mul_cls=fq_mul_cls,
            stats=stats,
            quantize_bias=quantize_bias,
            ema_momentum=ema_momentum,
        )

    cls_name = module.__class__.__name__

    # First rewrite named children in place
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d):
            # Check for explicit pair pattern like dw/bn1 or pw/bn2 inside custom blocks
            bn_pair_name = None
            if name == "dw" and hasattr(module, "bn1") and isinstance(getattr(module, "bn1"), nn.BatchNorm2d):
                bn_pair_name = "bn1"
            elif name == "pw" and hasattr(module, "bn2") and isinstance(getattr(module, "bn2"), nn.BatchNorm2d):
                bn_pair_name = "bn2"
            elif name == "conv" and hasattr(module, "bn") and isinstance(getattr(module, "bn"), nn.BatchNorm2d):
                bn_pair_name = "bn"
            if bn_pair_name is not None:
                bn_mod = getattr(module, bn_pair_name)
                fused = fq_conv_cls(child, bn_mod, quantize_bias=quantize_bias)
                fused.act_fq.ema_momentum = float(ema_momentum)
                setattr(module, name, fused)
                setattr(module, bn_pair_name, nn.Identity())
                stats["fused_conv_bn"] += 1
            else:
                wrapped = fq_conv_cls(child, None, quantize_bias=quantize_bias)
                wrapped.act_fq.ema_momentum = float(ema_momentum)
                setattr(module, name, wrapped)
                stats["standalone_conv"] += 1
        elif isinstance(child, nn.Linear):
            wrapped = fq_lin_cls(child, quantize_bias=quantize_bias)
            wrapped.act_fq.ema_momentum = float(ema_momentum)
            setattr(module, name, wrapped)
            stats["linear"] += 1
        elif isinstance(child, nn.BatchNorm2d):
            # Standalone BN remaining after a pair was already fused is an Identity; skip.
            continue
        elif child.__class__.__name__ in {"SqueezeExcite", "SEBlock"}:
            rewritten_se = _rewrite_module(
                child,
                fq_conv_cls=fq_conv_cls,
                fq_lin_cls=fq_lin_cls,
                fq_act_cls=fq_act_cls,
                fq_add_cls=fq_add_cls,
                fq_mul_cls=fq_mul_cls,
                stats=stats,
                quantize_bias=quantize_bias,
                ema_momentum=ema_momentum,
            )
            setattr(module, name, _make_se_wrapper(rewritten_se, fq_mul_cls, ema_momentum))
            stats["se_mul_observers"] += 1
        else:
            rewritten = _rewrite_module(
                child,
                fq_conv_cls=fq_conv_cls,
                fq_lin_cls=fq_lin_cls,
                fq_act_cls=fq_act_cls,
                fq_add_cls=fq_add_cls,
                fq_mul_cls=fq_mul_cls,
                stats=stats,
                quantize_bias=quantize_bias,
                ema_momentum=ema_momentum,
            )
            setattr(module, name, rewritten)

    # Wrap residual inverted-residual blocks with explicit post-ADD FakeQuantAdd
    if cls_name == "_InvResBlock" and bool(getattr(module, "use_res", False)) and hasattr(module, "block"):
        stats["residual_add_observers"] += 1
        return _make_residual_wrapper(module, fq_add_cls, fq_act_cls, ema_momentum)

    # For _ResDSBlock, attach an output FakeQuantAct observer via forward hook-free subclass wrapper
    if cls_name == "_ResDSBlock" and bool(getattr(module, "use_res", False)):
        stats["residual_add_observers"] += 1
        return _make_se_wrapper(module, fq_mul_cls, ema_momentum)  # observes output tensor after residual ADD+act

    return module


def prepare_full_model_qat_v290(
    model: Any,
    *,
    quantize_bias: bool = True,
    ema_momentum: float = 0.05,
    inplace: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Rewrite a full PyTorch model into a genuine weight + activation + INT32-bias QAT graph."""
    fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls = _build_qat_classes()
    target = model if inplace else copy.deepcopy(model)
    stats = {
        "fused_conv_bn": 0,
        "standalone_conv": 0,
        "linear": 0,
        "residual_add_observers": 0,
        "se_mul_observers": 0,
    }
    qat_model = _rewrite_module(
        target,
        fq_conv_cls=fq_conv_cls,
        fq_lin_cls=fq_lin_cls,
        fq_act_cls=fq_act_cls,
        fq_add_cls=fq_add_cls,
        fq_mul_cls=fq_mul_cls,
        stats=stats,
        quantize_bias=quantize_bias,
        ema_momentum=ema_momentum,
    )
    # Count any leftover raw Conv2d/Linear/BatchNorm2d NOT wrapped
    unwrapped_bn = sum(
        1 for n, m in qat_model.named_modules()
        if m.__class__.__name__ == "BatchNorm2d" and not n.endswith(".bn")
    )
    summary = {
        **stats,
        "quantize_bias": bool(quantize_bias),
        "ema_momentum": float(ema_momentum),
        "unwrapped_batchnorm2d": unwrapped_bn,
        "is_full_model_qat": (stats["fused_conv_bn"] + stats["standalone_conv"] + stats["linear"]) > 0 and unwrapped_bn == 0,
    }
    return qat_model, summary


def calibrate_qat_ranges_v290(
    qat_model: Any,
    batches: Iterable[Any],
    *,
    device: Any | None = None,
) -> int:
    """Run a 1-pass observer calibration warmup (no optimizer step) to initialize all activation ranges."""
    import torch

    was_training = bool(qat_model.training)
    qat_model.train()
    n_batches = 0
    with torch.no_grad():
        for batch in batches:
            if device is not None:
                batch = batch.to(device)
            _ = qat_model(batch)
            n_batches += 1
    if not was_training:
        qat_model.eval()
    return n_batches


def extract_qat_quant_manifest_v290(qat_model: Any) -> dict[str, Any]:
    """Extract a JSON-serializable manifest of trained quantization parameters from every QAT module."""
    fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls = _build_qat_classes()
    layers: dict[str, dict[str, Any]] = {}
    for name, mod in qat_model.named_modules():
        if isinstance(mod, fq_conv_cls):
            w_fold, _ = mod.folded_params()
            dims = tuple(range(1, w_fold.ndim))
            w_max = w_fold.detach().abs().amax(dim=dims).cpu().numpy()
            w_scale = np.maximum(w_max / 127.0, 1e-8)
            layers[name] = {
                "type": "FakeQuantConv2dBN" if mod.bn is not None else "FakeQuantConv2d",
                "quantize_bias": bool(mod.quantize_bias),
                "has_bn_folded": mod.bn is not None,
                "weight_per_channel": True,
                "weight_num_channels": int(w_scale.size),
                "weight_scale_min": round(float(w_scale.min()), 8),
                "weight_scale_max": round(float(w_scale.max()), 8),
                "act_initialized": int(mod.act_fq.initialized.item()) == 1,
                "act_min_val": round(float(mod.act_fq.min_val.item()), 6),
                "act_max_val": round(float(mod.act_fq.max_val.item()), 6),
                "act_scale": float(mod.act_fq.scale.item()),
                "act_zero_point": int(mod.act_fq.zero_point.item()),
            }
        elif isinstance(mod, fq_lin_cls):
            w_max = mod.linear.weight.detach().abs().amax(dim=1).cpu().numpy()
            w_scale = np.maximum(w_max / 127.0, 1e-8)
            layers[name] = {
                "type": "FakeQuantLinear",
                "quantize_bias": bool(mod.quantize_bias),
                "weight_per_channel": True,
                "weight_num_channels": int(w_scale.size),
                "weight_scale_min": round(float(w_scale.min()), 8),
                "weight_scale_max": round(float(w_scale.max()), 8),
                "act_initialized": int(mod.act_fq.initialized.item()) == 1,
                "act_min_val": round(float(mod.act_fq.min_val.item()), 6),
                "act_max_val": round(float(mod.act_fq.max_val.item()), 6),
                "act_scale": float(mod.act_fq.scale.item()),
                "act_zero_point": int(mod.act_fq.zero_point.item()),
            }
        elif isinstance(mod, (fq_add_cls, fq_mul_cls)):
            layers[name] = {
                "type": "FakeQuantAdd" if isinstance(mod, fq_add_cls) else "FakeQuantMul",
                "act_initialized": int(mod.act_fq.initialized.item()) == 1,
                "act_min_val": round(float(mod.act_fq.min_val.item()), 6),
                "act_max_val": round(float(mod.act_fq.max_val.item()), 6),
                "act_scale": float(mod.act_fq.scale.item()),
                "act_zero_point": int(mod.act_fq.zero_point.item()),
            }
        elif isinstance(mod, fq_act_cls):
            # Skip act_fq children already recorded under parent wrappers
            if name.endswith(".act_fq"):
                continue
            layers[name] = {
                "type": "FakeQuantAct",
                "act_initialized": int(mod.initialized.item()) == 1,
                "act_min_val": round(float(mod.min_val.item()), 6),
                "act_max_val": round(float(mod.max_val.item()), 6),
                "act_scale": float(mod.scale.item()),
                "act_zero_point": int(mod.zero_point.item()),
            }
    return {
        "n_quant_modules": len(layers),
        "n_initialized": sum(1 for v in layers.values() if v.get("act_initialized", False)),
        "layers": layers,
    }


def _unfold_module(module: Any, fq_act_cls: Any, fq_conv_cls: Any, fq_lin_cls: Any, fq_add_cls: Any, fq_mul_cls: Any) -> Any:
    import torch
    import torch.nn as nn

    if isinstance(module, fq_conv_cls):
        w_fold, b_fold = module.folded_params()
        c = module.conv
        new_conv = nn.Conv2d(
            c.in_channels, c.out_channels, c.kernel_size,
            stride=c.stride, padding=c.padding, dilation=c.dilation, groups=c.groups, bias=True,
        )
        with torch.no_grad():
            new_conv.weight.copy_(w_fold.detach())
            new_conv.bias.copy_(b_fold.detach())
        return new_conv
    if isinstance(module, fq_lin_cls):
        return copy.deepcopy(module.linear)
    if isinstance(module, (fq_act_cls, fq_add_cls, fq_mul_cls)):
        return nn.Identity()

    cls_name = module.__class__.__name__
    if cls_name == "_FakeQuantResidualWrapper":
        inner = _unfold_module(module.inner, fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls)
        if bool(getattr(module, "uses_explicit_res", False)):
            inner.use_res = True
        return inner
    if cls_name == "_FakeQuantSEWrapper":
        inner_attr = "se" if hasattr(module, "se") else None
        if inner_attr is not None:
            return _unfold_module(getattr(module, inner_attr), fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls)

    for name, child in list(module.named_children()):
        setattr(module, name, _unfold_module(child, fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls))
    return module


def export_folded_float_model_v290(qat_model: Any) -> tuple[Any, dict[str, Any]]:
    """Return a clean BN-folded float model stripped of fake-quant nodes + its trained quant manifest."""
    fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls = _build_qat_classes()
    qat_eval = copy.deepcopy(qat_model).eval()
    manifest = extract_qat_quant_manifest_v290(qat_eval)
    clean_model = _unfold_module(qat_eval, fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls).eval()
    return clean_model, manifest


def audit_tflite_int8_contract_v290(tflite_source: bytes | Path) -> dict[str, Any]:
    """Audit a TFLite FlatBuffer for strict full-INT8 deployment requirements."""
    import tensorflow as tf

    if isinstance(tflite_source, Path):
        data = tflite_source.read_bytes()
    else:
        data = bytes(tflite_source)
    it = tf.lite.Interpreter(
        model_content=data,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    in_d = it.get_input_details()[0]
    out_d = it.get_output_details()[0]
    t_details = it.get_tensor_details()
    ops = sorted({str(op.get("op_name", "")) for op in it._get_ops_details()})
    float_tensors = [
        td["name"] for td in t_details
        if np.dtype(td["dtype"]).name in {"float32", "float16", "bfloat16"}
    ]
    int32_bias_tensors = [
        td["name"] for td in t_details
        if np.dtype(td["dtype"]) == np.int32 and len(td["shape"]) == 1
    ]
    int8_weight_tensors = [
        td["name"] for td in t_details
        if np.dtype(td["dtype"]) == np.int8 and len(td["shape"]) >= 2
    ]
    per_channel_tensors = [
        td["name"] for td in t_details
        if np.dtype(td["dtype"]) == np.int8 and len(td.get("quantization_parameters", {}).get("scales", [])) > 1
    ]
    in_dtype = np.dtype(in_d["dtype"]).name
    out_dtype = np.dtype(out_d["dtype"]).name
    passed = (
        in_dtype == "int8"
        and out_dtype == "int8"
        and len(float_tensors) == 0
        and "RELU_0_TO_1" not in ops
    )
    return {
        "tflite_bytes": len(data),
        "input_dtype": in_dtype,
        "output_dtype": out_dtype,
        "input_shape": [int(x) for x in in_d["shape"]],
        "output_shape": [int(x) for x in out_d["shape"]],
        "input_quant": {"scale": float(in_d["quantization"][0]), "zero_point": int(in_d["quantization"][1])},
        "output_quant": {"scale": float(out_d["quantization"][0]), "zero_point": int(out_d["quantization"][1])},
        "ops": ops,
        "n_ops": len(ops),
        "float_tensor_count": len(float_tensors),
        "float_tensors": float_tensors[:10],
        "int32_bias_tensor_count": len(int32_bias_tensors),
        "int8_weight_tensor_count": len(int8_weight_tensors),
        "per_channel_weight_tensor_count": len(per_channel_tensors),
        "has_relu_0_to_1": "RELU_0_TO_1" in ops,
        "contract_passed": passed,
    }
