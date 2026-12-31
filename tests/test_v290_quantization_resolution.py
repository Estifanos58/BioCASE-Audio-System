"""Regression tests for BioCASE v2.9.0 quantization resolution, full-model QAT, and fold-excluded KD."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def test_qat_classes_are_cached_and_support_isinstance() -> None:
    """Ensure cached QAT classes return consistent types so isinstance checks work across calls."""
    pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_v290.core import _build_qat_classes

    fq_act_cls, fq_conv_cls, fq_lin_cls, fq_add_cls, fq_mul_cls = _build_qat_classes()
    from biocase_v290 import FakeQuantAct, FakeQuantAdd, FakeQuantConv2dBN, FakeQuantLinear, FakeQuantMul

    a = FakeQuantAct()
    c = FakeQuantConv2dBN(nn.Conv2d(2, 4, 3, padding=1), nn.BatchNorm2d(4))
    l = FakeQuantLinear(nn.Linear(4, 3))
    ad = FakeQuantAdd()
    mu = FakeQuantMul()
    assert isinstance(a, fq_act_cls)
    assert isinstance(c, fq_conv_cls)
    assert isinstance(l, fq_lin_cls)
    assert isinstance(ad, fq_add_cls)
    assert isinstance(mu, fq_mul_cls)


def test_fake_quant_add_and_mul_observe_and_backprop() -> None:
    """Residual ADD and SE MUL fake-quantizers observe ranges and pass STE gradients."""
    torch = pytest.importorskip("torch")
    from biocase_v290 import FakeQuantAdd, FakeQuantMul

    torch.manual_seed(0)
    fq_add = FakeQuantAdd(ema_momentum=0.2)
    fq_mul = FakeQuantMul(ema_momentum=0.2)
    fq_add.train()
    fq_mul.train()

    a = torch.randn(2, 8, 6, 6, requires_grad=True)
    b = torch.randn(2, 8, 6, 6, requires_grad=True)
    g_raw = torch.randn(2, 8, 1, 1, requires_grad=True)
    g = torch.sigmoid(g_raw)

    y = fq_add(a, fq_mul(b, g))
    y.pow(2).sum().backward()

    assert int(fq_add.act_fq.initialized.item()) == 1
    assert int(fq_mul.act_fq.initialized.item()) == 1
    assert float(fq_add.act_fq.scale.item()) > 0.0
    assert float(fq_mul.act_fq.scale.item()) > 0.0
    assert a.grad is not None and float(a.grad.abs().max().item()) > 0.0
    assert b.grad is not None and float(b.grad.abs().max().item()) > 0.0
    assert g_raw.grad is not None and float(g_raw.grad.abs().max().item()) > 0.0


def test_full_biocasenet_qat_prepare_calibrate_backprop_and_fold() -> None:
    """Full BioCASENet (~746K params) integrates cleanly into weight+act+INT32-bias QAT and folds BN."""
    torch = pytest.importorskip("torch")
    from biocase_training.models.student.compact_audio import build_biocase_net_student
    from biocase_v290 import (
        calibrate_qat_ranges_v290,
        export_folded_float_model_v290,
        prepare_full_model_qat_v290,
    )

    torch.manual_seed(20261231)
    model = build_biocase_net_student(in_chans=3, num_targets=3, width_mult=1.0, emb_dim=320, dropout=0.0)
    qat_model, summary = prepare_full_model_qat_v290(model, quantize_bias=True, ema_momentum=0.1)

    assert summary["is_full_model_qat"] is True
    assert summary["unwrapped_batchnorm2d"] == 0
    assert summary["fused_conv_bn"] >= 20
    assert summary["residual_add_observers"] >= 4
    assert summary["linear"] >= 2

    cal_batches = [torch.randn(1, 2, 3, 64, 151) for _ in range(2)]
    assert calibrate_qat_ranges_v290(qat_model, cal_batches) == 2

    qat_model.train()
    x = torch.randn(1, 2, 3, 64, 151)
    out, _ = qat_model(x)
    out.pow(2).sum().backward()
    grads_nonzero = sum(
        1 for p in qat_model.parameters()
        if p.grad is not None and float(p.grad.abs().max().item()) > 0.0
    )
    assert grads_nonzero > 30

    folded, manifest = export_folded_float_model_v290(qat_model)
    assert manifest["n_quant_modules"] > 20
    assert manifest["n_initialized"] == manifest["n_quant_modules"]
    # Verify folded model runs cleanly with zero BatchNorm2d layers remaining
    assert sum(1 for m in folded.modules() if m.__class__.__name__ == "BatchNorm2d") == 0
    with torch.no_grad():
        y_f, _ = folded(torch.randn(1, 2, 3, 64, 151))
    assert y_f.shape == (1, 3)


def test_mbv3_se_block_qat_and_fold() -> None:
    """Real MobileNetV3-style inverted-residual block with SEBlock integrates with QAT and folds cleanly."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_v290 import (
        calibrate_qat_ranges_v290,
        export_folded_float_model_v290,
        prepare_full_model_qat_v290,
    )

    class SEBlock(nn.Module):
        def __init__(self, ch: int, rd: int = 8) -> None:
            super().__init__()
            self.conv_reduce = nn.Conv2d(ch, rd, 1, bias=True)
            self.act = nn.ReLU(inplace=False)
            self.conv_expand = nn.Conv2d(rd, ch, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            g = x.mean(dim=(-2, -1), keepdim=True)
            g = self.conv_expand(self.act(self.conv_reduce(g)))
            return x * (torch.clamp(g + 3.0, 0.0, 6.0) / 6.0)

    class MBV3SEBlock(nn.Module):
        def __init__(self, ch: int = 16, exp: int = 48) -> None:
            super().__init__()
            self.use_res = True
            self.block = nn.Sequential(
                nn.Conv2d(ch, exp, 1, bias=False),
                nn.BatchNorm2d(exp),
                nn.ReLU6(inplace=False),
                nn.Conv2d(exp, exp, 3, padding=1, groups=exp, bias=False),
                nn.BatchNorm2d(exp),
                nn.ReLU6(inplace=False),
                SEBlock(exp, rd=12),
                nn.Conv2d(exp, ch, 1, bias=False),
                nn.BatchNorm2d(ch),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.block(x)

    torch.manual_seed(0)
    qat_se, summary = prepare_full_model_qat_v290(MBV3SEBlock(), quantize_bias=True, ema_momentum=0.1)
    assert summary["fused_conv_bn"] == 3
    assert summary["standalone_conv"] == 2  # SE conv_reduce, conv_expand
    assert summary["se_mul_observers"] == 1
    assert summary["unwrapped_batchnorm2d"] == 0

    calibrate_qat_ranges_v290(qat_se, [torch.randn(2, 16, 16, 16) for _ in range(3)])
    folded, manifest = export_folded_float_model_v290(qat_se)
    assert manifest["n_initialized"] == manifest["n_quant_modules"]
    with torch.no_grad():
        y = folded(torch.randn(1, 16, 16, 16))
    assert y.shape == (1, 16, 16, 16)


def test_real_block_keras_int8_contract_zero_float_and_int32_bias() -> None:
    """Exported MobileNetV3-SE and BioCASENet blocks have INT8 I/O, INT8 weights, INT32 biases, 0 float tensors."""
    tf = pytest.importorskip("tensorflow")
    from biocase_v290 import audit_tflite_int8_contract_v290

    tf.keras.utils.set_random_seed(20261231)
    rng = np.random.default_rng(20261231)
    shape = (1, 16, 16, 8)
    rep = [rng.standard_normal(shape).astype(np.float32) for _ in range(16)]

    inp = tf.keras.Input(batch_shape=shape, dtype=tf.float32)
    h = tf.keras.layers.Conv2D(24, 1, padding="same", use_bias=True)(inp)
    h = tf.keras.layers.ReLU(max_value=6.0)(h)
    h = tf.keras.layers.DepthwiseConv2D(3, padding="same", use_bias=True)(h)
    h = tf.keras.layers.ReLU(max_value=6.0)(h)
    g = tf.keras.layers.GlobalAveragePooling2D(keepdims=True)(h)
    g = tf.keras.layers.Conv2D(8, 1, activation="relu")(g)
    g = tf.keras.layers.Conv2D(24, 1)(g)
    g = tf.keras.layers.Lambda(lambda t: tf.nn.relu6(t + 3.0) / 6.0)(g)
    h = tf.keras.layers.Multiply()([h, g])
    h = tf.keras.layers.Conv2D(8, 1, padding="same", use_bias=True)(h)
    out = tf.keras.layers.Add()([inp, h])
    model = tf.keras.Model(inp, out)

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv.representative_dataset = lambda: ([x] for x in rep)
    tfl_bytes = conv.convert()

    audit = audit_tflite_int8_contract_v290(tfl_bytes)
    assert audit["contract_passed"] is True
    assert audit["float_tensor_count"] == 0
    assert audit["input_dtype"] == "int8"
    assert audit["output_dtype"] == "int8"
    assert audit["int32_bias_tensor_count"] >= 4
    assert audit["per_channel_weight_tensor_count"] >= 3
    assert audit["has_relu_0_to_1"] is False


def test_fold_excluded_teacher_verification_blocks_leakage() -> None:
    """Fold-excluded teacher verifier enforces zero overlap, zero locked_test, and exact overlay SHA."""
    from biocase_v290 import (
        align_window_teacher_targets,
        estimate_fold_excluded_teacher_budget,
        verify_teacher_fold_exclusion,
    )
    from biocase_v290.core import EXPECTED_OVERLAY_V210_SHA256

    good = {
        "locked_test_used": False,
        "esc50_eval_used": False,
        "grouping_overlay_v210_sha256": EXPECTED_OVERLAY_V210_SHA256,
        "train_group_ids": ["g1", "g2", "g3"],
        "excluded_group_ids": ["g4", "g5"],
    }
    res = verify_teacher_fold_exclusion(good, held_out_fold=0, held_out_group_ids={"g4", "g5"})
    assert res["verified"] is True
    assert res["overlap_count"] == 0
    assert res["teacher_leak_label"] == "fold_excluded"

    bad_overlap = dict(good, train_group_ids=["g1", "g2", "g4"])
    with pytest.raises(PermissionError, match="Second-order leakage"):
        verify_teacher_fold_exclusion(bad_overlap, held_out_fold=0, held_out_group_ids={"g4", "g5"})

    bad_locked = dict(good, locked_test_used=True)
    with pytest.raises(PermissionError, match="locked_test"):
        verify_teacher_fold_exclusion(bad_locked, held_out_fold=0, held_out_group_ids={"g4", "g5"})

    bad_esc = dict(good, esc50_eval_used=True)
    with pytest.raises(PermissionError, match="ESC-50 eval"):
        verify_teacher_fold_exclusion(bad_esc, held_out_fold=0, held_out_group_ids={"g4", "g5"})

    budget = estimate_fold_excluded_teacher_budget(outer_folds=5, inner_folds=4, minutes_per_inner_fold=7.5)
    assert budget["total_teacher_checkpoints"] == 20
    assert budget["estimated_gpu_hours"] == 2.5

    aligned, n = align_window_teacher_targets([("recA", 0), ("recA", 1)], {("recA", 0): [1, 2, 3], ("recA", 1): [4, 5, 6]})
    assert n == 2 and aligned[1] == [4, 5, 6]
    with pytest.raises(KeyError, match="missing"):
        align_window_teacher_targets([("recA", 0), ("recB", 0)], {("recA", 0): [1, 2, 3]})


def test_parity_gate_strictly_fails_when_max_gt_1_even_if_mean_low() -> None:
    """Parity gate must fail closed whenever max_abs_lsb > 1, regardless of elementwise mean."""
    from biocase_v290 import compute_lsb_parity_stats, evaluate_parity_gate

    tfl = [np.zeros(100, dtype=np.int8)]
    tflm = [np.zeros(100, dtype=np.int8)]
    tflm[0][42] = 2  # elementwise mean = 0.02, max = 2
    stats = compute_lsb_parity_stats(tfl, tflm, tolerance_lsb=1, first_diverging_op="CONV_2D")
    assert stats["elementwise_mean_abs_lsb"] < 0.1
    assert stats["max_abs_lsb"] == 2
    assert stats["gate_passed"] is False
    assert stats["blocks_deployment_claims"] is True
    with pytest.raises(AssertionError, match="PARITY GATE FAILED"):
        evaluate_parity_gate(stats, raise_on_fail=True)
