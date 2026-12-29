"""Unit tests for BioCASE v2.6.0 Phase 9.1 Hardsigmoid->ReLU6 decomposition, STE-QAT, and governance."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTH_PATH = REPO_ROOT / "configs/training/v2_6_0_phase9_qat/authorization.yaml"
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_v260_authorization_boundaries() -> None:
    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    assert auth["metadata"]["version"] == "2.6.0"
    assert auth["metadata"]["owner_approved"] is True
    assert auth["phase9_qat_and_export_authorized"] is True
    assert auth["execution_environment"]["locked_test_access_authorized"] is False
    assert auth["provisional_hardware_reference"]["owner_approved"] is False
    assert "RELU_0_TO_1" in auth["acceptance_criteria"]["forbidden_tflm_ops"]
    assert auth["acceptance_criteria"]["within_xc_macro_ap_min"] == 0.90
    assert auth["acceptance_criteria"]["within_xc_macro_f1_nested_min"] == 0.90


def test_tflm_hardsigmoid_matches_pytorch_hardsigmoid() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from run_v260_phase9_qat_and_tflm_kaggle import TFLMHardsigmoid, replace_hardsigmoid_with_relu6

    x = torch.linspace(-10.0, 10.0, 1001)
    orig = nn.Hardsigmoid()
    repl = TFLMHardsigmoid()
    max_diff = float((orig(x) - repl(x)).abs().max().item())
    assert max_diff < 1e-6

    # Nested replacement check
    net = nn.Sequential(nn.Linear(4, 4), nn.Sequential(nn.Hardsigmoid()))
    n_replaced = replace_hardsigmoid_with_relu6(net)
    assert n_replaced == 1
    assert isinstance(net[1][0], nn.Module)
    assert net[1][0].__class__.__name__ == "_TFLMHardsigmoid"
    assert float((orig(x) - net[1][0](x)).abs().max().item()) < 1e-6


def test_ste_fake_quant_forward_and_backward_gradient_flow() -> None:
    torch = pytest.importorskip("torch")
    from run_v260_phase9_qat_and_tflm_kaggle import ste_fake_quant_symmetric_int8

    w = torch.randn(8, 3, 3, 3, requires_grad=True)
    wq = ste_fake_quant_symmetric_int8(w, per_channel=True)
    assert wq.shape == w.shape
    assert torch.isfinite(wq).all()
    loss = (wq ** 2).sum()
    loss.backward()
    assert w.grad is not None and torch.isfinite(w.grad).all()
    assert float(w.grad.abs().sum().item()) > 0.0
