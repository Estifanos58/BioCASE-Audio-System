"""Unit tests for BioCASE v2.5.0 Phase 9 MobileNetV3-Large INT8 export & governance gates."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTH_PATH = REPO_ROOT / "configs/training/v2_5_0_phase9_export/export_authorization.yaml"
sys.path.insert(0, str(REPO_ROOT / "scripts"))


def test_v250_phase9_authorization_boundaries() -> None:
    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    assert auth["metadata"]["version"] == "2.5.0"
    assert auth["metadata"]["owner_approved"] is True
    assert auth["phase9_software_export_authorized"] is True
    assert auth["execution_environment"]["locked_test_access_authorized"] is False
    assert auth["provisional_hardware_reference"]["owner_approved"] is False
    assert auth["quantization_policy"]["allow_float_fallback"] is False
    assert auth["quantization_policy"]["input_dtype"] == "int8"
    assert auth["quantization_policy"]["output_dtype"] == "int8"
    assert len(auth["frozen_candidate"]["checkpoint_hashes"]) == 5


def test_calibration_selection_excludes_val_esc_eval_and_locked_test() -> None:
    from run_v250_phase9_mobilenetv3_int8_kaggle import select_calibration_records

    def _rec(iid: str, cohort: str, role: str, fold: int, y_idx: int | None = None, esc_tr: bool = False, esc_ev: bool = False):
        y = np.zeros(3, dtype=np.float32)
        if y_idx is not None:
            y[y_idx] = 1.0
        return {
            "instance_id": iid,
            "source_cohort": cohort,
            "split_role": role,
            "development_fold": fold,
            "y": y,
            "is_esc_train": esc_tr,
            "is_esc_eval": esc_ev,
        }

    records = [
        _rec("xc_tr_0", "xeno-canto", "train", 1, y_idx=0),
        _rec("xc_tr_1", "xeno-canto", "train", 2, y_idx=1),
        _rec("xc_tr_2", "xeno-canto", "train", 3, y_idx=2),
        _rec("xc_val_f0", "xeno-canto", "train", 0, y_idx=0),  # held-out fold!
        _rec("xc_role_val", "xeno-canto", "validation", 1, y_idx=0),
        _rec("esc_tr", "esc50", "train", 1, esc_tr=True),
        _rec("esc_ev", "esc50", "train", 4, esc_ev=True),
        _rec("locked", "xeno-canto", "locked_test", 1, y_idx=0),
    ]
    chosen, prov = select_calibration_records(records, held_out_fold=0, max_records=50)
    ids = {r["instance_id"] for r in chosen}
    assert {"xc_tr_0", "xc_tr_1", "xc_tr_2", "esc_tr"} <= ids
    assert "xc_val_f0" not in ids
    assert "xc_role_val" not in ids
    assert "esc_ev" not in ids
    assert "locked" not in ids
    assert len(prov) == len(chosen)


def test_exact_mil_pool_np_matches_pytorch_attention_mil() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from run_v250_phase9_mobilenetv3_int8_kaggle import _exact_mil_pool_np

    torch.manual_seed(0)
    d = 16
    attn = nn.Sequential(nn.Linear(d, 8), nn.Tanh(), nn.Linear(8, 1))
    head = nn.Linear(d, 3)
    emb = torch.randn(1, 5, d)
    with torch.no_grad():
        raw_a = attn(emb).squeeze(-1)
        w = torch.softmax(raw_a, dim=1)
        pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
        pt_logits = head(pooled)[0].numpy()

    hw = {
        "w0": attn[0].weight.detach().numpy(),
        "b0": attn[0].bias.detach().numpy(),
        "w2": attn[2].weight.detach().numpy(),
        "b2": attn[2].bias.detach().numpy(),
        "hw": head.weight.detach().numpy(),
        "hb": head.bias.detach().numpy(),
    }
    np_logits = _exact_mil_pool_np(emb[0].numpy(), hw)
    assert np.allclose(pt_logits, np_logits, atol=1e-5)
