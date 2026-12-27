"""Regression tests for v2.3.0 Phase 6/7/8 authorization, provisional hardware target, and Kaggle runner."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

AUTH_PATH = REPO_ROOT / "configs/training/v2_3_0_student/training_authorization.yaml"
HW_PATH = REPO_ROOT / "configs/training/v2_3_0_student/hardware_target_provisional.yaml"
STUDENT_CFG = REPO_ROOT / "configs/training/student.yaml"


def test_v230_authorization_and_hardware_target_boundaries() -> None:
    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    hw = yaml.safe_load(HW_PATH.read_text(encoding="utf8"))
    stu = yaml.safe_load(STUDENT_CFG.read_text(encoding="utf8"))

    assert auth["metadata"]["owner_approved"] is True
    assert auth["training_authorized"] is True
    assert set(auth["authorized_phases"]) == {
        "phase_6_teacher_selection",
        "phase_7_nested_oof_generation",
        "phase_8_distillation",
    }
    assert auth["execution_environment"]["locked_test_access_authorized"] is False
    for forbidden in ("locked_test_evaluation", "quantization_or_pruning", "phase_9_export", "hardware_decision_approval"):
        assert forbidden in auth["unauthorized_activities"]

    assert hw["provisional"] is True
    assert hw["purchased"] is False
    assert hw["physically_validated"] is False
    assert hw["owner_approved"] is False
    assert stu["hardware_decision"]["owner_approved"] is False


def test_v230_16k_vs_32k_preprocessing_shapes_and_nyquist() -> None:
    from biocase_training.export.tflite_int8 import build_validated_feature_config, derive_single_window_shape

    hw = yaml.safe_load(HW_PATH.read_text(encoding="utf8"))
    bench = hw["model_input_benchmark"]
    common = {k: v for k, v in bench.items() if k != "candidates"}

    for key, exp_sr, exp_fmax, exp_hw in (
        ("sr_16000", 16000, 7500.0, (40, 72)),
        ("sr_32000", 32000, 14000.0, (40, 147)),
    ):
        pp = {**common, **bench["candidates"][key]}
        fcfg, _ = build_validated_feature_config(pp)
        assert fcfg.sample_rate_hz == exp_sr
        assert fcfg.f_max_hz == exp_fmax
        assert fcfg.f_max_hz <= fcfg.sample_rate_hz / 2.0
        assert fcfg.pre_emphasis == 0.97
        assert derive_single_window_shape(pp) == exp_hw


def test_v230_kaggle_runner_verifies_authorization_and_teacher_hashes() -> None:
    import run_v230_phase6_7_8_kaggle as r

    auth, hw = r.verify_authorization()
    assert auth["authorized_teacher"]["experiment_id"] == "EXP-05b_convnext_small_fp32_esc50_hn"
    assert len(auth["authorized_teacher"]["checkpoint_hashes"]) == 5
    assert hw["owner_approved"] is False
    assert r.TARGETS == ("red_billed_quelea", "village_weaver", "common_bulbul")


def test_v230_authorization_fails_closed_if_locked_test_enabled(tmp_path: Path) -> None:
    import run_v230_phase6_7_8_kaggle as r

    bad_auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    bad_auth["execution_environment"]["locked_test_access_authorized"] = True
    p = tmp_path / "bad_auth.yaml"
    p.write_text(yaml.safe_dump(bad_auth), encoding="utf8")
    with pytest.raises(ValueError, match="failed closed"):
        r.verify_authorization(auth_path=p, hw_path=HW_PATH)
