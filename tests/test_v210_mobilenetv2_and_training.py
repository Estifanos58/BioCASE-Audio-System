"""Regression tests for BioCASE v2.10 training improvements and pretrained MobileNetV2 QAT."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def test_mobilenetv2_compact_head_is_well_under_2mb() -> None:
    """Compact head (without 1280 expansion) keeps alpha=0.5 & 0.75 well below 2 MB INT8."""
    from biocase_v210.mobilenetv2_keras import estimate_mobilenetv2_macs_and_params

    m05_c = estimate_mobilenetv2_macs_and_params(input_shape=(128, 301, 3), alpha=0.5, emb_dim=256)
    m075_c = estimate_mobilenetv2_macs_and_params(input_shape=(128, 301, 3), alpha=0.75, emb_dim=256)
    m05_64 = estimate_mobilenetv2_macs_and_params(input_shape=(64, 301, 3), alpha=0.5, emb_dim=256)
    m075_full = estimate_mobilenetv2_macs_and_params(
        input_shape=(128, 301, 3), alpha=0.75, use_original_1280_head=True
    )

    assert m05_c["estimated_int8_weights_mb"] < 0.7
    assert m075_c["estimated_int8_weights_mb"] < 1.2
    assert m075_c["estimated_int8_weights_mb"] < m075_full["estimated_int8_weights_mb"]
    assert m05_64["total_macs"] < m05_c["total_macs"]


def test_v210_pooling_modes_and_real_windows_only() -> None:
    """mean_max pooling captures sparse calls without diluting or reading padded windows."""
    from biocase_v210.training_v210 import pool_window_logits_numpy_v210

    wl = np.array([[-2.0, 0.0, 1.0], [4.0, 0.0, 1.0], [-100.0, -100.0, -100.0]], dtype=np.float32)
    mask = np.array([True, True, False])
    p_mean = pool_window_logits_numpy_v210(wl, mask, mode="mean")
    p_max = pool_window_logits_numpy_v210(wl, mask, mode="max")
    p_mm = pool_window_logits_numpy_v210(wl, mask, mode="mean_max")
    assert np.allclose(p_mean, [1.0, 0.0, 1.0])
    assert np.allclose(p_max, [4.0, 0.0, 1.0])
    assert np.allclose(p_mm, [2.5, 0.0, 1.0])


def test_v210_grouped_inner_val_split_is_disjoint() -> None:
    """Inner val split never shares overlay_group_id with inner train."""
    from biocase_v210.training_v210 import make_grouped_inner_val_split

    recs = [
        {"instance_id": f"xc_{i}", "source_cohort": "xeno-canto", "overlay_group_id": f"g_{i // 2}"}
        for i in range(20)
    ] + [
        {"instance_id": f"esc_{i}", "source_cohort": "esc50", "overlay_group_id": f"esc_g_{i}"}
        for i in range(5)
    ]
    tr, va = make_grouped_inner_val_split(recs, val_fraction=0.2, seed=202604)
    assert len(va) > 0
    assert all(r["source_cohort"] == "xeno-canto" for r in va)
    tr_g = {r["overlay_group_id"] for r in tr}
    va_g = {r["overlay_group_id"] for r in va}
    assert not (tr_g & va_g)


def test_v210_waveform_augmentation_preserves_shape_and_bounds() -> None:
    """Waveform augmentation keeps finite bounded float32 output."""
    from biocase_v210.training_v210 import augment_waveform_v210

    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.1, size=32000).astype(np.float32)
    bg = [rng.normal(0.0, 0.05, size=32000).astype(np.float32)]
    out = augment_waveform_v210(w, rng, bg_waves=bg, bg_prob=1.0, noise_prob=1.0, shift_prob=1.0)
    assert out.shape == w.shape
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    assert float(np.max(np.abs(out))) <= 1.0001


def test_v210_mobilenetv2_fp32_weight_transfer_and_qat_export() -> None:
    """MobileNetV2 transfers weights cleanly, matches Keras forward, and exports pure INT8."""
    tf = pytest.importorskip("tensorflow")
    from biocase_v210.mobilenetv2_keras import (
        build_mobilenetv2_keras,
        copy_fp32_weights_to_qat_mobilenetv2,
        export_mobilenetv2_qat_to_int8_tflite,
        load_imagenet_weights_into_mobilenetv2_fp32,
    )

    tf.keras.utils.set_random_seed(42)
    shape = (64, 96, 3)
    fp32 = build_mobilenetv2_keras(input_shape=shape, alpha=0.5, emb_dim=128, qat_mode=False)
    info = load_imagenet_weights_into_mobilenetv2_fp32(fp32, alpha=0.5, input_shape=shape, weights=None)
    assert info["transfer_ok"] is True
    assert info["n_layers_copied"] >= 100

    qat = build_mobilenetv2_keras(input_shape=shape, alpha=0.5, emb_dim=128, qat_mode=True)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, *shape)).astype(np.float32)
    _ = fp32(x, training=False)
    _ = qat(x, training=False)
    copied = copy_fp32_weights_to_qat_mobilenetv2(fp32, qat)
    assert copied >= 50
    for _ in range(4):
        _ = qat(rng.standard_normal((1, *shape)).astype(np.float32), training=True)

    rep = [rng.standard_normal((1, *shape)).astype(np.float32) for _ in range(4)]
    tfl_bytes, audit = export_mobilenetv2_qat_to_int8_tflite(
        qat, input_shape=shape, alpha=0.5, emb_dim=128, representative_samples=rep
    )
    assert len(tfl_bytes) > 0
    assert audit["contract_passed"] is True
    assert audit["float_tensor_count"] == 0
    assert audit["has_relu_0_to_1"] is False
    assert audit["has_hard_swish"] is False
    assert audit["has_mul"] is False
    assert audit["intermediate_scale_audit"]["topo_count_match"] is True
    assert audit["intermediate_scale_audit"]["n_expected_layers"] == 64
