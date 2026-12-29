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


def test_discover_frozen_checkpoints_scopes_to_experiment_dir(tmp_path: Path) -> None:
    import hashlib
    from run_v250_phase9_mobilenetv3_int8_kaggle import discover_frozen_checkpoints

    other = tmp_path / "V240-04_other"
    target = tmp_path / "V240-08_mobilenetv3_large_wkd"
    other.mkdir()
    target.mkdir()
    (other / "model_s202604_f0_fp32.pt").write_bytes(b"wrong-model")
    good_bytes = b"verified-v240-08-f0"
    (target / "model_s202604_f0_fp32.pt").write_bytes(good_bytes)
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    found = discover_frozen_checkpoints(
        tmp_path,
        "V240-08_mobilenetv3_large_wkd",
        {"model_s202604_f0_fp32.pt": good_sha},
    )
    assert found[0] == target / "model_s202604_f0_fp32.pt"


def test_audit_tflite_flatbuffer_rejects_float_and_passes_full_int8(tmp_path: Path) -> None:
    tf = pytest.importorskip("tensorflow")
    from run_v250_phase9_mobilenetv3_int8_kaggle import audit_tflite_flatbuffer, _run_tflite_int8

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(8, 8, 3)),
        tf.keras.layers.Conv2D(4, 3, padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(3),
    ])
    # 1. Float32 model must be rejected when require_full_int8=True.
    f32_p = tmp_path / "m_f32.tflite"
    f32_p.write_bytes(tf.lite.TFLiteConverter.from_keras_model(model).convert())
    with pytest.raises(ValueError, match="Float fallback tensors"):
        audit_tflite_flatbuffer(f32_p, require_full_int8=True)

    # 2. Full-INT8 model must pass and auto-align NCHW -> NHWC in _run_tflite_int8.
    rng = np.random.default_rng(1)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv.representative_dataset = lambda: ([rng.standard_normal((1, 8, 8, 3)).astype(np.float32)] for _ in range(10))
    i8_p = tmp_path / "m_i8.tflite"
    i8_p.write_bytes(conv.convert())
    audit = audit_tflite_flatbuffer(i8_p, require_full_int8=True)
    assert audit["float_tensor_count"] == 0
    assert audit["inputs"][0]["dtype"] == "int8"
    assert audit["outputs"][0]["dtype"] == "int8"

    interp = tf.lite.Interpreter(model_path=str(i8_p))
    interp.allocate_tensors()
    out_nchw = _run_tflite_int8(interp, rng.standard_normal((1, 3, 8, 8)).astype(np.float32))
    assert out_nchw.shape == (1, 3) and np.all(np.isfinite(out_nchw))

