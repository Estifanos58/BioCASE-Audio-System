"""Unit tests for BioCASE v2.7.0 Phase 9.2 zero-epoch ReLU6 PTQ governance and helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTH_PATH = REPO_ROOT / "configs/training/v2_7_0_phase9_2_relu6_ptq/authorization.yaml"
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_v270_authorization_strict_zero_epoch_boundaries() -> None:
    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    assert auth["metadata"]["version"] == "2.7.0"
    assert auth["metadata"]["owner_approved"] is True
    assert auth["phase9_2_relu6_ptq_authorized"] is True
    assert auth["quantization_policy"]["gradient_updates_allowed"] is False
    assert auth["quantization_policy"]["qat_authorized"] is False
    assert auth["quantization_policy"]["allow_float_fallback"] is False
    assert auth["execution_environment"]["locked_test_access_authorized"] is False
    assert auth["provisional_hardware_reference"]["owner_approved"] is False
    assert "RELU_0_TO_1" in auth["acceptance_criteria"]["forbidden_tflm_ops"]
    assert auth["acceptance_criteria"]["within_xc_macro_ap_min"] == 0.90
    assert auth["acceptance_criteria"]["within_xc_macro_f1_nested_min"] == 0.90
    assert auth["acceptance_criteria"]["max_tflite_vs_tflm_int8_lsb_diff"] == 1


def test_verify_ops_against_tflm_allowlist() -> None:
    from run_v270_phase9_2_relu6_ptq_kaggle import verify_ops_against_tflm_allowlist

    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    allowed = set(auth["tflm_supported_ops_mobilenetv3"])
    forbidden = set(auth["acceptance_criteria"]["forbidden_tflm_ops"])

    # Valid MobileNetV3-ReLU6 encoder + MIL head op sets pass
    verify_ops_against_tflm_allowlist(
        {"file": "enc.tflite", "operators": ["ADD", "CONV_2D", "DEPTHWISE_CONV_2D", "HARD_SWISH", "MEAN", "MUL", "PAD", "RESHAPE"]},
        allowed, forbidden,
    )
    verify_ops_against_tflm_allowlist(
        {"file": "head.tflite", "operators": ["FULLY_CONNECTED", "MUL", "RESHAPE", "SOFTMAX", "SUM", "TANH"]},
        allowed, forbidden,
    )
    # Forbidden RELU_0_TO_1 fails closed
    with pytest.raises(ValueError, match="Forbidden TFLM op"):
        verify_ops_against_tflm_allowlist(
            {"file": "bad_enc.tflite", "operators": ["CONV_2D", "RELU_0_TO_1"]},
            allowed, forbidden,
        )
    # Unknown unsupported op fails closed
    with pytest.raises(ValueError, match="Unsupported TFLM op"):
        verify_ops_against_tflm_allowlist(
            {"file": "bad_op.tflite", "operators": ["CONV_2D", "GATHER"]},
            allowed, forbidden,
        )


def test_state_dict_digest_detects_any_weight_change() -> None:
    torch = pytest.importorskip("torch")
    from run_v270_phase9_2_relu6_ptq_kaggle import state_dict_digest

    sd1 = {"w": torch.ones(4, 4), "b": torch.zeros(4)}
    sd2 = {"w": torch.ones(4, 4), "b": torch.zeros(4)}
    sd3 = {"w": torch.ones(4, 4), "b": torch.tensor([0.0, 0.0, 0.0, 1e-7])}
    assert state_dict_digest(sd1) == state_dict_digest(sd2)
    assert state_dict_digest(sd1) != state_dict_digest(sd3)
