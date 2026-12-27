"""Automated regression tests for the ESP32-S3 full-INT8 DS-CNN toolchain feasibility spike."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

CONFIG_PATH = REPO_ROOT / "configs/hardware/esp32s3_dscnn_spike_provisional.yaml"
REPORT_PATH = REPO_ROOT / "reports/hardware_spike/esp32s3_dscnn_int8/spike_report.json"
INT8_MODEL_PATH = REPO_ROOT / "reports/hardware_spike/esp32s3_dscnn_int8/dscnn_single_window_random_full_int8.tflite"
FW_MAIN_CC = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/main.cc"
FW_MODEL_H = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/model_data.h"
FW_MODEL_CC = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/model_data.cc"
STUDENT_CFG_PATH = REPO_ROOT / "configs/training/student.yaml"


def test_provisional_config_does_not_use_dataset_audio() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
    assert cfg["provisional"] is True
    assert cfg["dataset_audio_used"] is False
    assert cfg["calibration_source"] == "synthetic_uniform_0_1_only"
    assert cfg["weights_source"].startswith("random_init")


def test_student_hardware_gate_remains_unapproved() -> None:
    student_cfg = yaml.safe_load(STUDENT_CFG_PATH.read_text(encoding="utf8"))
    assert student_cfg["hardware_decision"]["owner_approved"] is False


def test_derived_single_window_shape_confirms_64_vs_72_mismatch() -> None:
    import run_esp32s3_dscnn_int8_spike as spike

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
    n_mels, n_frames = spike.derive_single_window_shape(cfg["preprocessing_provisional"])
    assert (n_mels, n_frames) == (40, 72)
    assert n_frames != 64


def test_spike_report_enforces_full_int8_and_parity() -> None:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}"
    report = json.loads(REPORT_PATH.read_text(encoding="utf8"))

    assert report["provisional"] is True
    assert report["dataset_audio_used"] is False
    assert report["derived_input_shape_nhwc"] == [1, 40, 72, 1]
    assert report["derived_input_shape_nchw"] == [1, 1, 40, 72]
    assert report["cli_hardcoded_frame_mismatch_confirmed"] is True

    int8_info = report["int8_tflite"]
    assert int8_info["input_dtype"] == "int8"
    assert int8_info["output_dtype"] == "int8"
    assert int8_info["tensor_dtypes"] == ["int32", "int8"]
    assert int8_info["op_names"] == [
        "CONV_2D",
        "DEPTHWISE_CONV_2D",
        "FULLY_CONNECTED",
        "MEAN",
        "PAD",
    ]
    assert "QUANTIZE" not in int8_info["op_names"]
    assert "DEQUANTIZE" not in int8_info["op_names"]
    assert int8_info["size_bytes"] < 1_048_576
    assert report["int8_within_provisional_flash_budget_model_only"] is True

    tol = report["parity"]["tolerances"]
    pt_fp = report["parity"]["pytorch_fp32_vs_tflite_fp32"]
    fp_i8 = report["parity"]["tflite_fp32_vs_tflite_int8"]
    assert pt_fp["max_abs_diff"] <= tol["pytorch_fp32_vs_tflite_fp32_max_abs_diff"]
    assert pt_fp["corr"] >= tol["pytorch_fp32_vs_tflite_fp32_min_corr"]
    assert fp_i8["max_abs_diff"] <= tol["tflite_fp32_vs_tflite_int8_max_abs_diff"]
    assert fp_i8["mean_abs_diff"] <= tol["tflite_fp32_vs_tflite_int8_mean_abs_diff"]
    assert fp_i8["corr"] >= tol["tflite_fp32_vs_tflite_int8_min_corr"]

    # Honest reporting of unmeasured/unverified items without board/toolchain.
    assert report["parity"]["host_tflite_vs_host_tflm"].startswith("UNVERIFIED")
    ob = report["on_board_measurements"]
    for key in (
        "tensor_arena_used_bytes",
        "latency_median_ms",
        "latency_worst_ms",
        "flash_used_bytes",
        "ram_used_bytes",
        "on_board_vs_host_parity",
    ):
        assert ob[key] == "UNMEASURED"


def test_live_flatbuffer_audit_passes_strict_int8() -> None:
    pytest.importorskip("tensorflow")
    import run_esp32s3_dscnn_int8_spike as spike

    assert INT8_MODEL_PATH.exists(), f"Missing {INT8_MODEL_PATH}"
    audit = spike.audit_tflite_model(INT8_MODEL_PATH, require_full_int8=True)
    assert audit["input_dtype"] == "int8"
    assert audit["output_dtype"] == "int8"
    assert audit["tensor_dtypes"] == ["int32", "int8"]


def test_firmware_registers_only_exact_audited_ops() -> None:
    text = FW_MAIN_CC.read_text(encoding="utf8")
    assert "AllOpsResolver" not in text
    assert "MicroMutableOpResolver<5>" in text
    for call in (
        "resolver.AddConv2D()",
        "resolver.AddDepthwiseConv2D()",
        "resolver.AddFullyConnected()",
        "resolver.AddMean()",
        "resolver.AddPad()",
    ):
        assert call in text
    assert FW_MODEL_H.exists()
    assert FW_MODEL_CC.exists()
    assert "g_dscnn_int8_model_data" in FW_MODEL_H.read_text(encoding="utf8")
    assert "g_dscnn_int8_model_data_len" in FW_MODEL_CC.read_text(encoding="utf8")
