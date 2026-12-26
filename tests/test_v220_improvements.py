"""Unit tests for v2.2.0 improvements: focal/pos_weight loss, ESC-50 disjoint split, nested OOF thresholds, FP32 guard."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biocase_training.losses.masked_bce import masked_bce_with_logits_torch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v220_experiments_kaggle as v220


def test_masked_bce_focal_and_pos_weight_preserve_unknown_mask():
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[0.0, 2.0, -2.0], [1.0, -1.0, 0.5]], requires_grad=True)
    targets = torch.tensor([[1.0, float("nan"), 0.0], [0.0, 1.0, 1.0]])
    masks = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    pw = torch.tensor([3.0, 1.0, 2.0])

    loss_plain = masked_bce_with_logits_torch(logits, targets, masks)
    loss_focal = masked_bce_with_logits_torch(logits, targets, masks, pos_weight=pw, focal_gamma=2.0)
    assert torch.isfinite(loss_plain) and torch.isfinite(loss_focal)
    assert loss_focal.item() > 0.0
    loss_focal.backward()
    assert torch.all(torch.isfinite(logits.grad))
    # Masked-out cell (0, 1) must have strictly zero gradient.
    assert logits.grad[0, 1].item() == 0.0


def test_esc50_split_is_group_disjoint_by_freesound_id():
    df = pd.DataFrame(
        [
            {"instance_id": "a", "esc50_fold": 1, "_esc_group": "fs_100"},
            {"instance_id": "b", "esc50_fold": 4, "_esc_group": "fs_100"},  # shares freesound_id with eval -> MUST go to eval!
            {"instance_id": "c", "esc50_fold": 2, "_esc_group": "fs_200"},
            {"instance_id": "d", "esc50_fold": 5, "_esc_group": "fs_300"},
        ]
    )
    tr, ev = v220.split_esc50_group_disjoint(df)
    assert tr == {"c"}
    assert ev == {"a", "b", "d"}
    assert tr.isdisjoint(ev)


def test_verify_fp32_rejects_half_precision():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    m_fp32 = nn.Linear(8, 3)
    info = v220.verify_fp32_model(m_fp32)
    assert info["precision"] == "FP32"
    assert info["total_parameters"] == 27

    m_fp16 = nn.Linear(8, 3).half()
    with pytest.raises(ValueError, match="Non-FP32"):
        v220.verify_fp32_model(m_fp16)


def test_compute_nested_oof_metrics_zero_leakage():
    rows = []
    for fld in range(5):
        for label in (0, 1):
            for tid in v220.TARGET_LIST:
                rows.append(
                    {
                        "instance_id": f"xc_{fld}_{label}",
                        "target_id": tid,
                        "split_group_id": f"g_{fld}_{label}",
                        "development_fold": fld,
                        "source_cohort": "xeno-canto",
                        "split_role": "train",
                        "rw_stream_key": None,
                        "decoded_duration_s": 3.0,
                        "y": label,
                        "prob": 0.85 if label else 0.15,
                    }
                )
    out = v220.compute_nested_oof_metrics(pd.DataFrame(rows))
    assert out["within_xc_macro_f1_nested"] == 1.0
    assert out["within_xc_macro_ap"] == 1.0
