"""Regression tests for BioCASE v2.8.0 authorization, KD-QAT loss, and compact student architectures."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTH_PATH = REPO_ROOT / "configs/training/v2_8_0_kd_qat_and_compact_students/authorization.yaml"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_v280_authorization_boundaries() -> None:
    from run_v280_kd_qat_and_compact_students_kaggle import verify_v280_authorization

    auth = verify_v280_authorization(AUTH_PATH)
    assert auth["metadata"]["version"] == "2.8.0"
    assert auth["metadata"]["approved_by"] == "Estifanos Kebede"
    assert auth["metadata"]["approval_date"] == "2026-12-29"
    assert auth["execution_environment"]["locked_test_access_authorized"] is False
    assert auth["provisional_hardware_reference"]["owner_approved"] is False
    assert auth["teacher_reference"]["modify_allowed"] is False
    assert auth["teacher_reference"]["apply_pos_weight_to_soft_kd"] is False
    assert auth["frozen_baseline_v2_4_0"]["modify_allowed"] is False
    assert auth["historical_int8_baselines"]["v2_5_0_mbv3_ptq"]["macro_f1_nested"] == 0.88455
    assert auth["historical_int8_baselines"]["v2_7_0_mbv3_relu6_ptq"]["macro_ap"] == 0.94899
    assert auth["selection_and_acceptance_criteria"]["competitive_beat_int8_f1_nested_min"] == 0.88455
    assert auth["selection_and_acceptance_criteria"]["formal_within_xc_macro_f1_nested_min"] == 0.90


def test_compact_candidates_cover_all_five_families() -> None:
    from run_v280_kd_qat_and_compact_students_kaggle import build_compact_candidates

    cands = build_compact_candidates()
    assert len(cands) == 7
    families = {c["family"] for c in cands}
    assert families == {
        "A_mobilenetv2",
        "B_mobilenetv3_small",
        "C_residual_dscnn",
        "D_bcresnet",
        "E_biocase_net",
    }


def test_prep_spec_shape_modes() -> None:
    from run_v280_kd_qat_and_compact_students_kaggle import _prep_spec_shape

    x = np.zeros((4, 3, 128, 301), dtype=np.float32)
    assert _prep_spec_shape(x, "3ch_128").shape == (4, 3, 128, 301)
    assert _prep_spec_shape(x, "3ch_64").shape == (4, 3, 64, 301)
    assert _prep_spec_shape(x, "1ch_64").shape == (4, 1, 64, 301)


def test_residual_dscnn_and_biocase_net_shapes_and_budgets() -> None:
    torch = pytest.importorskip("torch")
    from biocase_training.models.student.compact_audio import (
        build_biocase_net_student,
        build_residual_dscnn_student,
    )

    for builder, max_params in [
        (lambda: build_residual_dscnn_student(in_chans=3, base_width=96, emb_dim=256), 1_000_000),
        (lambda: build_biocase_net_student(in_chans=3, width_mult=1.0, emb_dim=320), 2_000_000),
    ]:
        m = builder().eval()
        n_params = sum(p.numel() for p in m.parameters())
        assert n_params < max_params, f"Too many params: {n_params}"
        with torch.no_grad():
            x_bag = torch.zeros(1, 6, 3, 128, 301)
            logits, attn = m(x_bag)
            assert logits.shape == (1, 3)
            assert attn.shape == (1, 6)
            emb = m.encoder(torch.zeros(1, 3, 128, 301))
            assert emb.shape == (1, m.emb_dim)
            h_logits = m.forward_mil_head(torch.zeros(1, 6, m.emb_dim))
            assert h_logits.shape == (1, 3)


def test_kd_qat_loss_does_not_apply_pos_weight_to_soft_targets() -> None:
    torch = pytest.importorskip("torch")
    from run_v280_kd_qat_and_compact_students_kaggle import compute_kd_qat_loss

    logits = torch.zeros(4, 3)
    yt = torch.zeros(4, 3)
    mt = torch.ones(4, 3)
    tlwt = torch.full((4, 3), -4.0)  # confident negative teacher
    # Pure KD (kd_weight=1.0) must be identical regardless of pos_weight!
    l_pw1 = compute_kd_qat_loss(logits, yt, mt, tlwt, torch.tensor([1.0, 1.0, 1.0]), kd_weight=1.0, kd_temp=2.0)
    l_pw8 = compute_kd_qat_loss(logits, yt, mt, tlwt, torch.tensor([8.0, 8.0, 8.0]), kd_weight=1.0, kd_temp=2.0)
    assert float((l_pw1 - l_pw8).abs().item()) < 1e-7


def test_train_kd_fold_has_no_uniform_input_noise() -> None:
    src = (REPO_ROOT / "scripts/run_v280_kd_qat_and_compact_students_kaggle.py").read_text(encoding="utf8")
    assert "uniform_(-0.02, 0.02)" not in src
    assert "best_ap" in src
    assert "ste_fake_quant_symmetric_int8" in src
