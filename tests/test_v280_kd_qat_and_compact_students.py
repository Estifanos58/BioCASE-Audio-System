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


def test_discover_frozen_checkpoints_handles_14_duplicate_filenames(tmp_path: Path) -> None:
    import hashlib
    from run_v250_phase9_mobilenetv3_int8_kaggle import discover_frozen_checkpoints

    fname = "model_s202604_f0_fp32.pt"
    target_bytes = b"teacher-exp05b-fold0"
    target_sha = hashlib.sha256(target_bytes).hexdigest()
    # Create 13 sibling student dirs with identically named checkpoints
    for i in range(13):
        d = tmp_path / f"V240-{i:02d}_other"
        d.mkdir()
        (d / fname).write_bytes(f"student-{i}".encode())
    # Create the real teacher dir
    t_dir = tmp_path / "EXP-05b_convnext_small_fp32_esc50_hn"
    t_dir.mkdir()
    t_file = t_dir / fname
    t_file.write_bytes(target_bytes)

    found = discover_frozen_checkpoints(tmp_path, "EXP-05b_convnext_small_fp32_esc50_hn", {fname: target_sha})
    assert found == {0: t_file}


def test_all_compact_candidates_instantiate_and_forward_including_bcresnet() -> None:
    torch = pytest.importorskip("torch")
    from run_v280_kd_qat_and_compact_students_kaggle import _build_student_model, _spec_dims, build_compact_candidates

    has_timm = True
    try:
        import timm  # noqa: F401
    except ModuleNotFoundError:
        has_timm = False

    tested = 0
    for cfg in build_compact_candidates():
        if cfg["arch"] == "timm" and not has_timm:
            continue
        m, _n_rep, _used_pt = _build_student_model(cfg, pretrained=False)
        m.eval()
        in_c, h_m, w_t = _spec_dims(cfg["spec_mode"])
        n_params_before = sum(p.numel() for p in m.parameters())
        assert n_params_before > 0
        with torch.no_grad():
            xb = torch.zeros(1, 2, in_c, h_m, w_t)
            logits, attn = m(xb)
            assert logits.shape == (1, 3), cfg["exp_id"]
            assert attn.shape == (1, 2), cfg["exp_id"]
            x1 = torch.zeros(1, in_c, h_m, w_t)
            if hasattr(m, "forward_encoder_single"):
                emb = m.forward_encoder_single(x1)
            else:
                emb = m.encoder(x1)
            emb = emb.reshape(1, -1)
            assert emb.shape == (1, m.emb_dim), cfg["exp_id"]
            h_logits = m.forward_mil_head(torch.zeros(1, 6, m.emb_dim))
            assert h_logits.shape == (1, 3), cfg["exp_id"]
        tested += 1
    assert tested >= 3  # res_dscnn, bcresnet, biocase_net always tested even without timm


def test_train_kd_fold_smoke_ste_qat_and_act_ema() -> None:
    torch = pytest.importorskip("torch")
    from run_v280_kd_qat_and_compact_students_kaggle import _build_student_model, _train_kd_fold

    cfg = {"exp_id": "smoke", "arch": "res_dscnn", "base_width": 16, "emb_dim": 32, "spec_mode": "3ch_64"}
    m, _, _ = _build_student_model(cfg, pretrained=False)
    rng = np.random.default_rng(0)
    recs = []
    specs = {}
    t_win = {}
    for i in range(4):
        iid = f"r{i}"
        recs.append({
            "instance_id": iid,
            "y": np.array([1.0 if i % 2 == 0 else 0.0, 1.0 if i % 3 == 0 else 0.0, 0.0], dtype=np.float32),
            "eval_mask": np.ones(3, dtype=np.float32),
        })
        specs[iid] = rng.standard_normal((2, 3, 128, 301)).astype(np.float32)
        t_win[iid] = rng.standard_normal((2, 3)).astype(np.float32)

    sd, vp, crv = _train_kd_fold(
        m, recs[:2], recs[2:], specs, t_win, "3ch_64", torch.device("cpu"),
        epochs=1, lr=1e-4, batch_size=2, seed=42, use_ste_qat=True, act_clip_ema=True,
    )
    assert isinstance(sd, dict) and vp.shape == (2, 3) and len(crv) == 1

