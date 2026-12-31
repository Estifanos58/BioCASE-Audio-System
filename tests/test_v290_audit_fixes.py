"""Regression tests for BioCASE v2.9.0 audit fixes (A through J) and tiny QAT export proof."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def test_v290_authorization_is_draft_and_safe() -> None:
    auth_path = REPO_ROOT / "configs/training/v2_9_0/authorization.yaml"
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    assert auth["metadata"]["version"] == "2.9.0"
    assert auth["metadata"]["owner_approved"] is False
    assert auth["hardware_decision"]["owner_approved"] is False
    assert auth["hard_rules"]["locked_test_access_authorized"] is False
    assert auth["hard_rules"]["esc50_eval_folds_forbidden"] == [4, 5]
    assert (
        auth["hard_rules"]["grouping_overlay_v210_sha256"]
        == "add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8"
    )
    assert auth["training_policy"]["selection"]["best_epoch_selection_on_scored_fold"] is False
    assert auth["training_policy"]["pooling"]["real_windows_only"] is True
    assert auth["training_policy"]["pooling"]["padding_repeat_allowed"] is False


@pytest.mark.parametrize("n_win", [1, 2, 3, 6])
@pytest.mark.parametrize("mode", ["mean", "max", "log_mean_exp"])
def test_a_and_b_pooling_exact_match_real_windows_only(n_win: int, mode: str) -> None:
    """Claims A & B: deterministic pooling over 1, 2, 3, 6 real windows matches identically in Torch & NumPy."""
    torch = pytest.importorskip("torch")
    from biocase_training.v290 import pool_window_logits_numpy, pool_window_logits_torch

    rng = np.random.default_rng(100 + n_win)
    win_logits = rng.standard_normal((n_win, 3)).astype(np.float32)

    # Unpadded exact length
    np_real = pool_window_logits_numpy(win_logits, mode=mode)
    pt_real = pool_window_logits_torch(torch.from_numpy(win_logits).unsqueeze(0), mode=mode)[0].numpy()
    np.testing.assert_allclose(pt_real, np_real, atol=1e-5, rtol=1e-5)

    # Padded to 6 windows with extreme garbage values MUST produce identical output when masked
    pad_len = 6 - n_win
    if pad_len > 0:
        garbage = np.full((pad_len, 3), 999.0, dtype=np.float32)
        padded = np.concatenate([win_logits, garbage], axis=0)
        mask = np.array([True] * n_win + [False] * pad_len, dtype=bool)
        np_masked = pool_window_logits_numpy(padded, valid_mask=mask, mode=mode)
        pt_masked = pool_window_logits_torch(
            torch.from_numpy(padded).unsqueeze(0),
            valid_mask=torch.from_numpy(mask).unsqueeze(0),
            mode=mode,
        )[0].numpy()
        np.testing.assert_allclose(np_masked, np_real, atol=1e-6)
        np.testing.assert_allclose(pt_masked, np_real, atol=1e-5)


def test_a_per_window_student_has_nonzero_head_grads_for_single_window() -> None:
    """Claim A: v2.9.0 per-window 3-way sigmoid head receives nonzero gradient even for 1-window bags."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_training.v290 import build_v290_student

    enc = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    m = build_v290_student(enc, emb_dim=8, pooling_mode="mean", dropout=0.0)
    x = torch.randn(2, 1, 3, 16, 16)
    bag_logits, win_logits = m(x)
    assert bag_logits.shape == (2, 3)
    assert win_logits.shape == (2, 1, 3)
    bag_logits.pow(2).sum().backward()
    assert m.head.weight.grad is not None and float(m.head.weight.grad.abs().max().item()) > 0.0


def test_c_ema_tracks_parameters_without_scored_fold_selection() -> None:
    """Claim C: ModelEMA smoothly averages parameters without using validation metrics."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_training.v290 import ModelEMA

    lin = nn.Linear(4, 3)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    ema = ModelEMA(lin, decay=0.5)
    with torch.no_grad():
        lin.weight.fill_(3.0)
    ema.update(lin)
    assert ema.updates == 1
    ema.apply_to(lin)
    # 0.5 * 1.0 + 0.5 * 3.0 == 2.0
    np.testing.assert_allclose(lin.weight.detach().numpy(), np.full((3, 4), 2.0), atol=1e-6)


def test_d_genuine_qat_quantizes_weights_activations_biases_and_folds_bn() -> None:
    """Claim D: v2.9.0 QAT simulates weights, activations, and biases with BN folding & persistent range buffers."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_training.v290 import FakeQuantConv2dBN, FakeQuantLinear

    torch.manual_seed(0)
    conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
    bn = nn.BatchNorm2d(8)
    fq_conv = FakeQuantConv2dBN(conv, bn, quantize_bias=True)
    fq_lin = FakeQuantLinear(nn.Linear(8, 3), quantize_bias=True)

    x = torch.randn(4, 3, 12, 12)
    fq_conv.train()
    fq_lin.train()
    y = fq_conv(x)
    out = fq_lin(y.mean(dim=(-2, -1)))
    out.pow(2).sum().backward()

    # Persistent activation range buffers are initialized and saved in state_dict
    sd = fq_conv.state_dict()
    assert "act_fq.min_val" in sd and "act_fq.max_val" in sd
    assert "act_fq.scale" in sd and "act_fq.zero_point" in sd
    assert int(sd["act_fq.initialized"].item()) == 1
    assert float(sd["act_fq.scale"].item()) > 0.0
    assert conv.weight.grad is not None and float(conv.weight.grad.abs().max().item()) > 0.0

    # Folded params in eval match exact analytical Conv+BN folding
    fq_conv.eval()
    w_fold, b_fold = fq_conv.folded_params()
    inv_std = torch.rsqrt(bn.running_var + bn.eps)
    expected_w = conv.weight * (bn.weight * inv_std).reshape(-1, 1, 1, 1)
    expected_b = -bn.running_mean * bn.weight * inv_std + bn.bias
    torch.testing.assert_close(w_fold, expected_w)
    torch.testing.assert_close(b_fold, expected_b)


def test_e_mixup_per_species_label_and_kd_mask_rules() -> None:
    """Claim E: MixUp label truth table (pos if either known pos; neg iff both known neg; else unknown) + KD mask."""
    torch = pytest.importorskip("torch")
    from biocase_training.v290 import compute_kd_loss_v290, mixup_batch_v290

    x = torch.zeros(2, 3, 4, 4)
    # Row 0: Q=pos, W=neg, B=unknown
    # Row 1: Q=unknown, W=neg, B=unknown
    y = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    m = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    t_logits = torch.tensor([[4.0, -4.0, 2.0], [-4.0, -4.0, -2.0]])
    perm = torch.tensor([1, 0])

    _, y_mix, m_mix, p_t_mix = mixup_batch_v290(x, y, m, t_logits, perm, lam=0.5, kd_temp=2.0)
    # Q: pos+unknown -> known positive (y=1, m=1)
    # W: neg+neg     -> known negative (y=0, m=1)
    # B: unk+unk     -> unknown (m=0)
    np.testing.assert_allclose(y_mix[0].numpy(), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(m_mix[0].numpy(), [1.0, 1.0, 0.0])
    assert p_t_mix is not None
    # Probability-space MixUp at T=2.0
    exp_pa = torch.sigmoid(t_logits / 2.0)
    exp_pb = torch.sigmoid(t_logits[perm] / 2.0)
    torch.testing.assert_close(p_t_mix, 0.5 * exp_pa + 0.5 * exp_pb)

    # With allow_kd_on_unknown=True, KD supplies signal even where hard_mask==0
    # Use nonzero logits so BCE(logit, p) depends on p (at logit=0, BCE is constant log(2)).
    logits = torch.tensor([[1.5, -1.0, 2.0], [-0.5, 1.0, -2.0]])
    _, info_all = compute_kd_loss_v290(
        logits, y_mix, m_mix, teacher_probs=p_t_mix, kd_weight=0.5, kd_temp=2.0,
        allow_kd_on_unknown=True, teacher_leak_label="fold_excluded",
    )
    _, info_masked = compute_kd_loss_v290(
        logits, y_mix, m_mix, teacher_probs=p_t_mix, kd_weight=0.5, kd_temp=2.0,
        allow_kd_on_unknown=False, teacher_leak_label="fold_excluded",
    )
    assert info_all["loss_kd"] != info_masked["loss_kd"]

    # Refuses KD without explicit teacher_leak_label
    with pytest.raises(ValueError, match="teacher_leak_label"):
        compute_kd_loss_v290(
            logits, y_mix, m_mix, teacher_probs=p_t_mix, kd_weight=0.5, teacher_leak_label="none"
        )


def test_g_stratified_calibration_covers_multiple_window_positions_and_excludes_held_out() -> None:
    """Claim G: calibration spans species, multiple window positions, and ESC-50 train bg; excludes held-out fold."""
    from biocase_training.v290 import select_stratified_calibration_windows

    rng = np.random.default_rng(7)
    records = []
    specs = {}
    for i in range(12):
        iid = f"xc_{i}"
        fold = i % 5
        y = np.zeros(3, dtype=np.float32)
        y[i % 3] = 1.0
        records.append({
            "instance_id": iid,
            "source_cohort": "xeno-canto",
            "split_role": "train",
            "development_fold": fold,
            "y": y,
            "eval_mask": np.ones(3, dtype=np.float32),
            "is_esc_train": False,
            "is_esc_eval": False,
        })
        specs[iid] = rng.standard_normal((4, 3, 8, 8)).astype(np.float32)
    for j in range(4):
        iid = f"esc_{j}"
        records.append({
            "instance_id": iid,
            "source_cohort": "esc50",
            "split_role": "train",
            "development_fold": -1,
            "y": np.zeros(3, dtype=np.float32),
            "eval_mask": np.ones(3, dtype=np.float32),
            "is_esc_train": j < 2,
            "is_esc_eval": j >= 2,
        })
        specs[iid] = rng.standard_normal((4, 3, 8, 8)).astype(np.float32)

    samples, prov = select_stratified_calibration_windows(records, specs, held_out_fold=0, max_samples=16, seed=42)
    assert len(samples) > 0 and len(samples) == len(prov)
    assert all(not (p["source_cohort"] == "xeno-canto" and p["development_fold"] == 0) for p in prov)
    assert all(p["instance_id"] not in {"esc_2", "esc_3"} for p in prov)
    assert len({p["window_index"] for p in prov}) >= 2  # NOT window 0 only!
    assert any(p["stratum"] == "esc50_train_bg" for p in prov)


def test_i_seed_everything_makes_model_init_reproducible() -> None:
    """Claim I: seeding before model construction reproduces identical initial weights."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_training.v290 import seed_everything_v290

    seed_everything_v290(202604)
    m1 = nn.Linear(8, 3)
    seed_everything_v290(202604)
    m2 = nn.Linear(8, 3)
    torch.testing.assert_close(m1.weight, m2.weight)
    torch.testing.assert_close(m1.bias, m2.bias)


def test_j_true_elementwise_lsb_stats_and_failing_1lsb_gate() -> None:
    """Claim J: elementwise mean LSB != mean of per-window maxima; gate explicitly FAILS when max > 1."""
    from biocase_training.v290 import compute_lsb_parity_stats, evaluate_parity_gate

    # 10 elements per window; only 1 element differs by 40 LSB
    tfl = [np.zeros(10, dtype=np.int8), np.zeros(10, dtype=np.int8)]
    tflm = [
        np.array([40, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8),
        np.array([0, 20, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8),
    ]
    stats = compute_lsb_parity_stats(tfl, tflm, tolerance_lsb=1, first_diverging_op="CONV_2D")
    assert stats["max_abs_lsb"] == 40
    assert stats["elementwise_mean_abs_lsb"] == pytest.approx(3.0)
    assert stats["mean_of_window_max_lsb_legacy"] == pytest.approx(30.0)
    assert stats["gate_passed"] is False
    assert stats["status"] == "FAIL"
    assert stats["blocks_deployment_claims"] is True
    assert stats["first_diverging_op"] == "CONV_2D"

    with pytest.raises(AssertionError, match="PARITY GATE FAILED"):
        evaluate_parity_gate(stats, raise_on_fail=True)


def test_tiny_model_full_int8_tflite_export_proof() -> None:
    """Phase 2 toolchain proof: tiny Keras/TF model exports to strictly full-INT8 TFLite with zero float tensors."""
    tf = pytest.importorskip("tensorflow")

    inp = tf.keras.Input(shape=(16, 16, 1), dtype=tf.float32)
    x = tf.keras.layers.Conv2D(4, 3, padding="same", use_bias=False)(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.ReLU(max_value=6.0)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    out = tf.keras.layers.Dense(3)(x)
    model = tf.keras.Model(inp, out)

    rng = np.random.default_rng(123)
    rep_data = [rng.standard_normal((1, 16, 16, 1)).astype(np.float32) for _ in range(16)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter.representative_dataset = lambda: ([s] for s in rep_data)
    tflite_bytes = converter.convert()

    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    assert np.dtype(in_det["dtype"]) == np.int8
    assert np.dtype(out_det["dtype"]) == np.int8
    float_tensors = [
        td["name"]
        for td in interp.get_tensor_details()
        if np.dtype(td["dtype"]).name in {"float32", "float16", "bfloat16"}
    ]
    assert float_tensors == [], f"Unexpected float fallback tensors: {float_tensors}"
