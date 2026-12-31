"""Regression tests for native TensorFlow/Keras SE-free ReLU6-only BioCASENet & QAT."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def test_biocasenet_macs_and_2x2_stem_reduces_activation_footprint() -> None:
    """2x2 stem variant cuts stem output tensor bytes in half and lowers MACs vs std (1,2) stem."""
    from biocase_v290.biocasenet_keras import estimate_biocasenet_macs_and_params

    std = estimate_biocasenet_macs_and_params(stem_stride=(1, 2))
    s22 = estimate_biocasenet_macs_and_params(stem_stride=(2, 2))

    assert std["stem_output_shape"] == [128, 151, 32]
    assert s22["stem_output_shape"] == [64, 151, 32]
    assert s22["stem_output_int8_bytes"] == std["stem_output_int8_bytes"] // 2
    assert s22["total_macs"] < std["total_macs"]
    assert s22["folded_params"] == std["folded_params"]


def test_biocasenet_keras_fp32_to_qat_export_and_range_survival() -> None:
    """Native Keras QAT BioCASENet folds BN, emits 0 float tensors, 0 SE/HARD_SWISH, and preserves I/O scales."""
    tf = pytest.importorskip("tensorflow")
    from biocase_v290.biocasenet_keras import (
        build_biocasenet_keras,
        copy_fp32_weights_to_qat_biocasenet,
        export_biocasenet_qat_to_int8_tflite,
    )

    tf.keras.utils.set_random_seed(42)
    shape = (64, 75, 3)
    fp32 = build_biocasenet_keras(input_shape=shape, stem_stride=(2, 2), width_mult=0.5, emb_dim=64, qat_mode=False)
    qat = build_biocasenet_keras(input_shape=shape, stem_stride=(2, 2), width_mult=0.5, emb_dim=64, qat_mode=True)

    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, *shape)).astype(np.float32)
    _ = fp32(x, training=False)
    _ = qat(x, training=True)

    copied = copy_fp32_weights_to_qat_biocasenet(fp32, qat)
    assert copied >= 20

    # Verify EMA activation observer updates and STE gradient flows in QAT mode
    x_t = tf.constant(x * 2.0, dtype=tf.float32)
    with tf.GradientTape() as tape:
        out = qat(x_t, training=True)
        loss = tf.reduce_mean(tf.square(out))
    grads = tape.gradient(loss, qat.trainable_variables)
    n_nonzero_grads = sum(1 for g in grads if g is not None and float(tf.reduce_max(tf.abs(g)).numpy()) > 0.0)
    assert n_nonzero_grads > 20

    rep = [rng.standard_normal((1, *shape)).astype(np.float32) for _ in range(4)]
    tfl_bytes, report = export_biocasenet_qat_to_int8_tflite(
        qat, input_shape=shape, stem_stride=(2, 2), width_mult=0.5, emb_dim=64,
        representative_samples=rep,
    )
    assert len(tfl_bytes) > 0
    assert report["contract_passed"] is True
    assert report["float_tensor_count"] == 0
    assert report["has_relu_0_to_1"] is False
    assert report["has_hard_swish"] is False
    assert report["has_mul"] is False
    assert report["int32_bias_count"] >= 20
    assert report["n_learned_fq_ranges"] >= 25
    assert report["io_scales_survived"] is True


def test_biocasenet_kaggle_runner_disables_kd_and_locked_test() -> None:
    """Runner script explicitly forbids KD, frozen teacher, locked_test, and hardware approval."""
    src = (REPO_ROOT / "scripts/run_v290_biocasenet_keras_qat_kaggle.py").read_text(encoding="utf8")
    assert '"kd_used": False' in src
    assert '"frozen_teacher_used": False' in src
    assert '"fold_excluded_teacher_started": False' in src
    assert '"locked_test_used": False' in src
    assert '"hardware_owner_approved": False' in src
    assert "tolerance_lsb=1" in src
    assert 'mode="mean"' in src
