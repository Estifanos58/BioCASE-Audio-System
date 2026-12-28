"""Unit tests for BioCASE v2.4.0 authorization, BC-ResNet student, and masked metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTH_PATH = REPO_ROOT / "configs/training/v2_4_0_student/training_authorization.yaml"


def test_v240_authorization_preserves_boundaries() -> None:
    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    assert auth["metadata"]["version"] == "2.4.0"
    assert auth["metadata"]["owner_approved"] is True
    assert auth["training_authorized"] is True
    assert auth["execution_environment"]["locked_test_access_authorized"] is False
    assert auth["provisional_hardware_reference"]["owner_approved"] is False
    unauth = set(auth["unauthorized_activities"])
    assert {"locked_test_evaluation", "quantization_or_pruning", "phase_9_export", "v2_3_0_result_modification"} <= unauth
    assert auth["acceptance_criteria"]["within_xc_macro_ap_min"] == 0.90
    assert auth["acceptance_criteria"]["within_xc_macro_f1_nested_min"] == 0.90


def test_bcresnet_student_shapes_and_window_logits() -> None:
    torch = pytest.importorskip("torch")
    from biocase_training.models.student.bcresnet import build_bcresnet_student

    m = build_bcresnet_student(in_chans=3, num_targets=3, tau=2, pooling_mode="attention")
    x = torch.randn(2, 4, 3, 64, 151)
    vm = torch.tensor([[True, True, True, False], [True, True, False, False]])
    bag_logits, w = m(x, valid_mask=vm)
    win_logits = m.forward_window_logits(x, valid_mask=vm)
    assert bag_logits.shape == (2, 3)
    assert w.shape == (2, 4)
    assert win_logits.shape == (2, 4, 3)
    assert torch.isfinite(bag_logits).all()
    assert float(w[0, 3].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(win_logits[0, 3].abs().sum().item()) == pytest.approx(0.0, abs=1e-6)
    assert sum(p.numel() for p in m.parameters()) < 200_000


def test_bcresnet_student_accepts_4d_single_channel() -> None:
    torch = pytest.importorskip("torch")
    from biocase_training.models.student.bcresnet import build_bcresnet_student

    m = build_bcresnet_student(in_chans=1, num_targets=3, tau=1, pooling_mode="mean")
    x = torch.randn(1, 2, 40, 72)
    bag_logits, w = m(x)
    assert bag_logits.shape == (1, 3)
    assert w.shape == (1, 2)
    assert torch.isfinite(bag_logits).all()


def test_masked_nested_metrics_ignores_unmasked_rows() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_v240_student_experiments_kaggle import compute_masked_nested_metrics

    rng = np.random.default_rng(7)
    n = 120
    y = np.zeros((n, 3), dtype=np.float32)
    m = np.zeros((n, 3), dtype=np.float32)
    p = np.full((n, 3), 0.1, dtype=np.float32)
    folds = np.arange(n) % 5

    # Clean all-negative rows (m = [1, 1, 1], y = [0, 0, 0])
    m[:60, :] = 1.0
    # Species-specific positives where OTHER species are masked (m=0)
    for c in range(3):
        sl = slice(60 + c * 20, 60 + (c + 1) * 20)
        y[sl, c] = 1.0
        m[sl, c] = 1.0
        p[sl, c] = 0.9
        # Deliberately set HIGH probabilities on UNMASKED-OUT (m=0) other species:
        # proper masked evaluation MUST ignore them completely!
        for other in range(3):
            if other != c:
                p[sl, other] = 0.99

    out = compute_masked_nested_metrics(y, m, p, folds)
    assert out["within_xc_macro_ap"] == pytest.approx(1.0, abs=1e-5)
    assert out["within_xc_macro_f1_nested"] == pytest.approx(1.0, abs=1e-5)
    assert np.all(np.isfinite(rng.normal(size=1)))


def test_find_best_f1_thr_handles_high_probabilities() -> None:
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_v240_student_experiments_kaggle import _find_best_f1_thr

    yt = np.array([0] * 50 + [1] * 10, dtype=int)
    yp = np.array([0.85] * 45 + [0.96] * 5 + [0.97] * 10, dtype=float)
    thr = _find_best_f1_thr(yt, yp)
    assert 0.90 < thr <= 0.98

