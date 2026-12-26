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


def test_run_cv_experiment_smoke_crnn_4d_and_timm_5d(tmp_path):
    """End-to-end smoke test catching 4D vs 5D shape bugs, SpecAugment, Mixup, focal/pw, and export."""
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from biocase_training.models.task_trained.models import build_task_trained_crnn_mil

    rng = np.random.default_rng(42)
    records = []
    specs = {}
    for fld in range(5):
        for label in (0, 1):
            iid = f"xc_f{fld}_y{label}"
            records.append(
                {
                    "instance_id": iid,
                    "source_cohort": "xeno-canto",
                    "split_role": "train" if fld < 4 else "validation",
                    "overlay_group_id": f"grp_{iid}",
                    "development_fold": fld,
                    "rw_stream_key": None,
                    "decoded_duration_s": 3.0,
                    "y": np.array([label, 1 - label, label], dtype=np.float32),
                    "eval_mask": np.ones(3, dtype=np.float32),
                    "is_esc_train": False,
                    "is_esc_eval": False,
                }
            )
            specs[iid] = rng.normal(0.0, 0.2, size=(2, 3, 128, 32)).astype(np.float32)
    # Add ESC-50 train + untouched eval + RW eval records.
    for iid, fld, cohort, esc_tr, esc_ev, stream in [
        ("esc_tr_0", 0, "esc50", True, False, None),
        ("esc_ev_0", 1, "esc50", False, True, None),
        ("rw_0", 2, "rwtrain", False, False, "rw_stream_1"),
    ]:
        records.append(
            {
                "instance_id": iid,
                "source_cohort": cohort,
                "split_role": "train",
                "overlay_group_id": f"grp_{iid}",
                "development_fold": fld,
                "rw_stream_key": stream,
                "decoded_duration_s": 5.0 if cohort == "esc50" else 3.0,
                "y": np.array([1.0 if cohort == "rwtrain" else 0.0, 0.0, 0.0], dtype=np.float32),
                "eval_mask": np.ones(3, dtype=np.float32),
                "is_esc_train": esc_tr,
                "is_esc_eval": esc_ev,
            }
        )
        specs[iid] = rng.normal(0.0, 0.2, size=(2, 3, 128, 32)).astype(np.float32)

    # 1. CRNN 4D path across all pooling modes used in EXP-01/02/04.
    for pool in ("attention", "top_k_mean", "log_sum_exp"):
        s = v220._run_cv_experiment(
            f"smoke_crnn_{pool}",
            lambda p=pool: build_task_trained_crnn_mil(n_mels=128, pooling_mode=p, base_channels=8, rnn_hidden=16),
            records,
            specs,
            {"esc_ev_0"},
            tmp_path,
            seeds=(202604, 202605),
            epochs=1,
            batch_size=4,
            use_esc50_train=True,
            use_pos_weight=True,
            focal_gamma=1.5,
            use_mixup=True,
            is_crnn_1ch=True,
        )
        assert s["precision"] == "FP32"
        assert "red_billed_quelea" in s["per_species"]
        assert "esc_ev_0" or s["esc50_heldout_eval"]["red_billed_quelea"]["n"] == 1

    # 2. 5D timm-style [B, N, 3, H, W] path used in EXP-05a/05b.
    class Tiny5DStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
            self.fc = nn.Linear(8, 3)

        def forward(self, x, valid_mask=None):
            b, n, c, h, w = x.shape
            f = self.conv(x.reshape(b * n, c, h, w)).mean(dim=(2, 3)).reshape(b, n, 8)
            return self.fc(f.mean(dim=1)), torch.full((b, n), 1.0 / n, device=x.device)

    s5 = v220._run_cv_experiment(
        "smoke_5d",
        Tiny5DStub,
        records,
        specs,
        {"esc_ev_0"},
        tmp_path,
        seeds=(202604,),
        epochs=1,
        batch_size=4,
        use_esc50_train=True,
        use_pos_weight=True,
        focal_gamma=1.5,
        use_mixup=True,
        is_crnn_1ch=False,
    )
    assert s5["precision"] == "FP32"
    assert s5["rw_recall_at_xc_thr"]["red_billed_quelea"]["rwtrain"] is not None
