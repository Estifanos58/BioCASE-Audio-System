"""ESP32-S3 Full-INT8 DS-CNN Toolchain Feasibility Spike (random weights, synthetic calibration ONLY).

Does NOT touch any dataset audio, trained model, ConvNeXt champion, or authorization/policy file.
Delegates conversion, strict operator auditing, parity verification, and C-array emission to
`biocase_training.export.tflite_int8` (shared with `export-student --mode esp32`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from biocase_training.export.tflite_int8 import (  # noqa: E402
    ALLOWED_TFLM_INT8_OPS,
    FORBIDDEN_OPS_SUBSTRINGS,
    audit_tflite_model,
    build_equivalent_keras_dscnn,
    build_validated_feature_config,
    derive_single_window_shape,
    emit_c_model_files,
    export_dscnn_full_int8_tflite,
    validate_preprocessing_frequency_bounds,
)
from biocase_training.models.student.models import build_dscnn_student  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs/hardware/esp32s3_dscnn_spike_provisional.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "reports/hardware_spike/esp32s3_dscnn_int8"
DEFAULT_FW_MAIN = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main"

__all__ = [
    "ALLOWED_TFLM_INT8_OPS",
    "FORBIDDEN_OPS_SUBSTRINGS",
    "audit_tflite_model",
    "build_equivalent_keras_dscnn",
    "build_validated_feature_config",
    "derive_single_window_shape",
    "emit_c_model_files",
    "run_spike",
    "validate_preprocessing_frequency_bounds",
]


def run_spike(
    config_path: Path = DEFAULT_CONFIG,
    out_dir: Path = DEFAULT_OUT_DIR,
    emit_fw: bool = True,
) -> dict[str, Any]:
    import torch

    cfg = yaml.safe_load(config_path.read_text(encoding="utf8"))
    assert cfg.get("provisional") is True
    assert cfg.get("dataset_audio_used") is False

    pp_cfg = cfg["preprocessing_provisional"]
    fcfg, _ = build_validated_feature_config(pp_cfg)
    n_mels, n_frames = derive_single_window_shape(pp_cfg)
    arch = cfg["student_architecture"]
    seed = 20261227
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Random DS-CNN student (NO training, NO distillation, NO dataset audio!).
    pt_model = build_dscnn_student(
        n_mels=n_mels,
        num_targets=int(arch["num_targets"]),
        width=int(arch["width"]),
        num_blocks=int(arch["num_blocks"]),
        pooling_mode=str(arch["pooling_mode"]),
        dropout=float(arch["dropout"]),
    ).eval()

    cal_nhwc = rng.uniform(0.0, 1.0, size=(128, n_mels, n_frames, 1)).astype(np.float32)
    eval_nhwc = rng.uniform(0.0, 1.0, size=(32, n_mels, n_frames, 1)).astype(np.float32)

    exported = export_dscnn_full_int8_tflite(
        pt_model,
        n_mels=n_mels,
        n_frames=n_frames,
        calibration_data_nhwc=cal_nhwc,
        eval_data_nhwc=eval_nhwc,
        output_dir=out_dir,
        num_targets=int(arch["num_targets"]),
        tolerances=cfg["parity_tolerances"],
        fp32_filename="dscnn_single_window_random_fp32.tflite",
        int8_filename="dscnn_single_window_random_full_int8.tflite",
        emit_c_dir=DEFAULT_FW_MAIN if emit_fw else None,
        c_header_comment="Random weights, synthetic calibration ONLY. Toolchain feasibility spike.",
    )

    flash_budget = int(cfg["target_hardware"]["flash_budget_bytes"])
    report = {
        "spike_id": cfg["spike_id"],
        "provisional": True,
        "dataset_audio_used": False,
        "weights_source": "random_init_seed_20261227",
        "accuracy_claim": "NONE (toolchain feasibility spike only)",
        "preprocessing_fingerprint": fcfg.fingerprint(),
        "preprocessing_validated": {
            "feature_type": fcfg.feature_type,
            "sample_rate_hz": fcfg.sample_rate_hz,
            "window_length_s": float(pp_cfg["window_length_s"]),
            "n_mels": fcfg.n_mels,
            "n_fft": fcfg.n_fft,
            "win_length": fcfg.win_length,
            "hop_length": fcfg.hop_length,
            "f_min_hz": fcfg.f_min_hz,
            "f_max_hz": fcfg.f_max_hz,
            "pre_emphasis": fcfg.pre_emphasis,
            "ei_noise_floor_db": fcfg.ei_noise_floor_db,
        },
        "derived_input_shape_nchw": [1, 1, n_mels, n_frames],
        "derived_input_shape_nhwc": [1, n_mels, n_frames, 1],
        "cli_hardcoded_frame_mismatch_confirmed": (n_frames != 64),
        "cli_hardcoded_frames": 64,
        "actual_extracted_frames": n_frames,
        "fp32_tflite": exported["fp32_tflite"],
        "int8_tflite": exported["int8_tflite"],
        "int8_within_provisional_flash_budget_model_only": exported["int8_tflite"]["size_bytes"] < flash_budget,
        "parity": {
            **exported["parity"],
            "host_tflite_vs_host_tflm": "UNVERIFIED (host tflite-micro binary not installed)",
        },
        "on_board_measurements": {
            "board": "no board available",
            "esp_idf_compile": "UNVERIFIED (idf.py / xtensa-esp32s3-elf-gcc not installed on host)",
            "tensor_arena_used_bytes": "UNMEASURED",
            "latency_median_ms": "UNMEASURED",
            "latency_worst_ms": "UNMEASURED",
            "flash_used_bytes": "UNMEASURED",
            "ram_used_bytes": "UNMEASURED",
            "on_board_vs_host_parity": "UNMEASURED",
        },
    }
    (out_dir / "spike_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--no-emit-fw", action="store_true")
    args = parser.parse_args()
    rep = run_spike(args.config, args.output_dir, emit_fw=not args.no_emit_fw)
    print(json.dumps(rep, indent=2))
