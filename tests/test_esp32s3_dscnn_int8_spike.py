"""Automated regression tests for the ESP32-S3 full-INT8 DS-CNN toolchain feasibility spike."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

CONFIG_PATH = REPO_ROOT / "configs/hardware/esp32s3_dscnn_spike_provisional.yaml"
REPORT_PATH = REPO_ROOT / "reports/hardware_spike/esp32s3_dscnn_int8/spike_report.json"
INT8_MODEL_PATH = REPO_ROOT / "reports/hardware_spike/esp32s3_dscnn_int8/dscnn_single_window_random_full_int8.tflite"
FW_CMAKE = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/CMakeLists.txt"
FW_MAIN_CC = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/main.cc"
FW_MODEL_H = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/model_data.h"
FW_MODEL_CC = REPO_ROOT / "firmware/esp32s3_dscnn_spike/main/model_data.cc"
STUDENT_CFG_PATH = REPO_ROOT / "configs/training/student.yaml"
CLI_PATH = REPO_ROOT / "src/biocase_training/cli.py"


def test_provisional_config_does_not_use_dataset_audio() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
    assert cfg["provisional"] is True
    assert cfg["dataset_audio_used"] is False
    assert cfg["calibration_source"] == "synthetic_uniform_0_1_only"
    assert cfg["weights_source"].startswith("random_init")
    pp = cfg["preprocessing_provisional"]
    assert pp["sample_rate_hz"] == 16000
    assert pp["f_max_hz"] == 7500.0
    assert pp["f_max_hz"] <= pp["sample_rate_hz"] / 2.0
    assert pp["pre_emphasis"] == 0.97
    assert pp["ei_noise_floor_db"] == -52.0


def test_student_hardware_gate_remains_unapproved() -> None:
    student_cfg = yaml.safe_load(STUDENT_CFG_PATH.read_text(encoding="utf8"))
    assert student_cfg["hardware_decision"]["owner_approved"] is False


def test_frequency_bounds_validation_rejects_above_nyquist() -> None:
    from biocase_training.export.tflite_int8 import build_validated_feature_config

    with pytest.raises(ValueError, match="exceeds Nyquist"):
        build_validated_feature_config({
            "feature_type": "ei_mfe",
            "sample_rate_hz": 16000,
            "window_length_s": 1.5,
            "n_mels": 40,
            "f_min_hz": 100.0,
            "f_max_hz": 14000.0,
        })

    fcfg, win_s = build_validated_feature_config({
        "feature_type": "ei_mfe",
        "sample_rate_hz": 16000,
        "window_length_s": 1.5,
        "n_mels": 40,
    })
    assert win_s == 1.5
    assert fcfg.f_max_hz == 7500.0
    assert fcfg.pre_emphasis == 0.97


def test_derived_single_window_shape_confirms_64_vs_72_mismatch() -> None:
    from biocase_training.export.tflite_int8 import derive_single_window_shape

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf8"))
    n_mels, n_frames = derive_single_window_shape(cfg["preprocessing_provisional"])
    assert (n_mels, n_frames) == (40, 72)
    assert n_frames != 64


def test_cli_export_student_no_longer_hardcodes_64_frames() -> None:
    text = CLI_PATH.read_text(encoding="utf8")
    assert 'torch.randn(1, 1, int(raw.get("n_mels", 40)), 64)' not in text
    assert "derive_single_window_shape" in text
    assert "--calibration-npy" in text


def test_export_esp32_tflite_int8_blocks_without_calibration_and_exports_with_it(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("tensorflow")
    from biocase_training.export.deployment import (
        HardwareDecisionSpec,
        HardwareGateBlockedError,
        export_esp32_tflite_int8,
    )
    from biocase_training.models.student.models import build_dscnn_student

    spec = HardwareDecisionSpec(
        board_variant="ESP32-S3-PROVISIONAL-TEST",
        flash_budget_kb=1024,
        tensor_arena_ram_kb=256,
        microphone_model="TEST_ONLY",
        inference_runtime="tflite_micro",
        max_window_latency_ms=500.0,
        owner_approved=True,
    )
    torch.manual_seed(0)
    stu = build_dscnn_student(n_mels=40, width=16, num_blocks=1).eval()
    sample_x = torch.rand(1, 1, 40, 72)

    with pytest.raises(HardwareGateBlockedError, match="calibration"):
        export_esp32_tflite_int8(stu, sample_x, spec, tmp_path / "blocked")

    rng = np.random.default_rng(0)
    cal = rng.uniform(0.0, 1.0, size=(16, 40, 72, 1)).astype(np.float32)
    rep = export_esp32_tflite_int8(
        stu,
        sample_x,
        spec,
        tmp_path / "exported",
        calibration_data=cal,
    )
    assert rep["export_target"] == "esp32_tflite_micro_full_int8"
    assert rep["on_device_measurement_required"] is True
    assert rep["parity"]["eval_source"] == "calibration_subset_in_distribution"
    assert rep["parity"]["eval_is_independent"] is False
    assert rep["parity"]["n_eval_samples"] == 16
    assert rep["c_model_files"] is not None
    assert (tmp_path / "exported" / "firmware" / "model_data.h").exists()
    assert (tmp_path / "exported" / "firmware" / "model_data.cc").exists()
    assert rep["int8_tflite"]["input_dtype"] == "int8"
    assert rep["int8_tflite"]["output_dtype"] == "int8"
    assert rep["int8_tflite"]["tensor_dtypes"] == ["int32", "int8"]
    assert (tmp_path / "exported" / "esp32_tflite_export_report.json").exists()


def test_calibration_provenance_v2_enforces_train_only_and_row_hashes(tmp_path: Path) -> None:
    import hashlib
    import pandas as pd
    from biocase_training.export.tflite_int8 import (
        CALIBRATION_MANIFEST_SCHEMA_VERSION,
        emit_c_model_files,
        verify_calibration_provenance,
    )

    rng = np.random.default_rng(7)
    arr = rng.uniform(0.0, 1.0, size=(2, 40, 72, 1)).astype(np.float32)
    cal_npy = tmp_path / "cal.npy"
    np.save(cal_npy, arr, allow_pickle=False)
    cal_sha = hashlib.sha256(cal_npy.read_bytes()).hexdigest()
    row_shas = [hashlib.sha256(arr[i].tobytes()).hexdigest() for i in range(2)]

    sa_df = pd.DataFrame([
        {"instance_id": "tr_0", "split_role": "train", "development_fold": 0, "formal_use_status": "permitted"},
        {"instance_id": "tr_1", "split_role": "train", "development_fold": 1, "formal_use_status": "permitted"},
        {"instance_id": "np_1", "split_role": "train", "development_fold": 1, "formal_use_status": "pending"},
        {"instance_id": "val_1", "split_role": "validation", "development_fold": 1, "formal_use_status": "permitted"},
        {"instance_id": "ho_2", "split_role": "validation", "development_fold": 2, "formal_use_status": "permitted"},
        {"instance_id": "lt_0", "split_role": "locked_test", "development_fold": None, "formal_use_status": "permitted"},
        {"instance_id": "ex_0", "split_role": "excluded", "development_fold": None, "formal_use_status": "permitted"},
    ])
    can_df = pd.DataFrame([
        {"instance_id": "tr_0", "target_sample_rate_hz": 16000, "file_sha256": "1" * 64, "status": "ok"},
        {"instance_id": "tr_1", "target_sample_rate_hz": 16000, "file_sha256": "2" * 64, "status": "ok"},
        {"instance_id": "np_1", "target_sample_rate_hz": 16000, "file_sha256": "7" * 64, "status": "ok"},
        {"instance_id": "val_1", "target_sample_rate_hz": 16000, "file_sha256": "3" * 64, "status": "ok"},
        {"instance_id": "ho_2", "target_sample_rate_hz": 16000, "file_sha256": "4" * 64, "status": "ok"},
        {"instance_id": "lt_0", "target_sample_rate_hz": 16000, "file_sha256": "5" * 64, "status": "ok"},
        {"instance_id": "ex_0", "target_sample_rate_hz": 16000, "file_sha256": "6" * 64, "status": "ok"},
    ])

    def _rows(ids: list[str], roles: list[str], folds: list[int | None], src_shas: list[str], fshas: list[str], indices: list[int] | None = None) -> list[dict]:
        idxs = list(range(len(ids))) if indices is None else indices
        return [
            {
                "row_index": idxs[i],
                "instance_id": ids[i],
                "split_role": roles[i],
                "development_fold": folds[i],
                "source_audio_sha256": src_shas[i],
                "window_start_s": 0.0,
                "window_end_s": 1.5,
                "row_feature_sha256": fshas[i],
            }
            for i in range(len(ids))
        ]

    def _write_manifest(name: str, overrides: dict, npy_path: Path = cal_npy) -> Path:
        base = {
            "schema_version": CALIBRATION_MANIFEST_SCHEMA_VERSION,
            "calibration_npy_sha256": hashlib.sha256(npy_path.read_bytes()).hexdigest(),
            "dataset_release_id": "run_test",
            "dataset_manifest_sha256": "a" * 64,
            "dataset_schema_version": "1.0",
            "preprocessing_fingerprint": "deadbeef12345678",
            "dtype": "float32",
            "shape": [2, 40, 72, 1],
            "n_rows": 2,
            "rows": _rows(["tr_0", "tr_1"], ["train", "train"], [0, 1], ["1" * 64, "2" * 64], row_shas),
        }
        base.update(overrides)
        p = tmp_path / name
        p.write_text(json.dumps(base), encoding="utf-8")
        return p

    verified_arr, ok_res = verify_calibration_provenance(
        cal_npy,
        _write_manifest("ok.json", {}),
        split_assignments_df=sa_df,
        canonical_audio_df=can_df,
        expected_dataset_release_id="run_test",
        expected_dataset_manifest_sha256="a" * 64,
        expected_dataset_schema_version="1.0",
        expected_preprocessing_fingerprint="deadbeef12345678",
        expected_sample_rate_hz=16000,
        expected_shape_hw=(40, 72),
        held_out_fold=2,
    )
    assert np.array_equal(verified_arr, arr)
    assert ok_res["verified"] is True
    assert ok_res["row_hashes_verified"] is True
    assert ok_res["formal_use_status_verified"] == "permitted"
    assert ok_res["source_audio_manifest_checked"] is True
    assert ok_res["source_audio_redecoded_at_export"] is False
    assert ok_res["locked_test_instances"] == 0
    assert ok_res["roles_verified"] == ["train"]
    assert ok_res["folds_verified"] == [0, 1]

    # Negative cases (including validation outside held-out fold, non-permitted formal_use_status,
    # forged role, reordered rows, dup feature row, bad audio sha)
    dup_arr = np.stack([arr[0], arr[0]], axis=0)
    dup_npy = tmp_path / "dup.npy"
    np.save(dup_npy, dup_arr, allow_pickle=False)
    dup_sha = hashlib.sha256(dup_arr[0].tobytes()).hexdigest()

    nan_arr = arr.copy()
    nan_arr[0, 0, 0, 0] = np.nan
    nan_npy = tmp_path / "nan.npy"
    np.save(nan_npy, nan_arr, allow_pickle=False)

    cases = [
        ("non_permitted", cal_npy, {"rows": _rows(["tr_0", "np_1"], ["train", "train"], [0, 1], ["1" * 64, "7" * 64], row_shas)}, "formal_use_status='pending'"),
        ("validation_outside_heldout", cal_npy, {"rows": _rows(["tr_0", "val_1"], ["train", "validation"], [0, 1], ["1" * 64, "3" * 64], row_shas)}, "disallowed split_role='validation'"),
        ("held_out_fold", cal_npy, {"rows": _rows(["tr_0", "ho_2"], ["train", "validation"], [0, 2], ["1" * 64, "4" * 64], row_shas)}, "disallowed split_role='validation'|held_out_fold=2"),
        ("locked_test", cal_npy, {"rows": _rows(["tr_0", "lt_0"], ["train", "locked_test"], [0, None], ["1" * 64, "5" * 64], row_shas)}, "forbidden split_role='locked_test'"),
        ("excluded", cal_npy, {"rows": _rows(["tr_0", "ex_0"], ["train", "excluded"], [0, None], ["1" * 64, "6" * 64], row_shas)}, "forbidden split_role='excluded'"),
        ("forged_role", cal_npy, {"rows": _rows(["tr_0", "tr_1"], ["train", "validation"], [0, 1], ["1" * 64, "2" * 64], row_shas)}, "role forgery/mismatch"),
        ("reordered_row_index", cal_npy, {"rows": _rows(["tr_0", "tr_1"], ["train", "train"], [0, 1], ["1" * 64, "2" * 64], row_shas, indices=[1, 0])}, "row ordering mismatch"),
        ("swapped_row_hash", cal_npy, {"rows": _rows(["tr_0", "tr_1"], ["train", "train"], [0, 1], ["1" * 64, "2" * 64], [row_shas[1], row_shas[0]])}, "feature hash mismatch"),
        ("unknown_id", cal_npy, {"rows": _rows(["tr_0", "ghost"], ["train", "train"], [0, 1], ["1" * 64, "2" * 64], row_shas)}, "not found"),
        ("dup_id", cal_npy, {"rows": _rows(["tr_0", "tr_0"], ["train", "train"], [0, 0], ["1" * 64, "1" * 64], row_shas)}, "duplicate instance_id"),
        ("bad_audio_sha", cal_npy, {"rows": _rows(["tr_0", "tr_1"], ["train", "train"], [0, 1], ["1" * 64, "f" * 64], row_shas)}, "source_audio_sha256 mismatch"),
        ("bad_npy_sha", cal_npy, {"calibration_npy_sha256": "0" * 64}, "SHA-256 mismatch"),
        ("bad_pp_fp", cal_npy, {"preprocessing_fingerprint": "0000000000000000"}, "preprocessing_fingerprint mismatch"),
        ("bad_schema", cal_npy, {"schema_version": "legacy_v1"}, "schema_version"),
        ("dup_feat_row", dup_npy, {"rows": _rows(["tr_0", "tr_1"], ["train", "train"], [0, 1], ["1" * 64, "2" * 64], [dup_sha, dup_sha])}, "duplicate feature row"),
        ("nan_values", nan_npy, {}, "NaN or Inf"),
    ]
    for case, npy_p, overrides, pattern in cases:
        with pytest.raises(ValueError, match=pattern):
            verify_calibration_provenance(
                npy_p,
                _write_manifest(f"{case}.json", overrides, npy_path=npy_p),
                split_assignments_df=sa_df,
                canonical_audio_df=can_df,
                expected_dataset_release_id="run_test",
                expected_dataset_manifest_sha256="a" * 64,
                expected_dataset_schema_version="1.0",
                expected_preprocessing_fingerprint="deadbeef12345678",
                expected_sample_rate_hz=16000,
                expected_shape_hw=(40, 72),
                held_out_fold=2,
            )

    # Wrong sample rate or non-"ok" canonical status must be rejected
    bad_sr_can = can_df.copy()
    bad_sr_can.loc[bad_sr_can["instance_id"] == "tr_1", "target_sample_rate_hz"] = 32000
    with pytest.raises(ValueError, match="source_audio_sha256 mismatch"):
        verify_calibration_provenance(
            cal_npy, _write_manifest("ok_sr.json", {}),
            split_assignments_df=sa_df, canonical_audio_df=bad_sr_can,
            expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
            expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
            expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
        )

    bad_status_can = can_df.copy()
    bad_status_can.loc[bad_status_can["instance_id"] == "tr_1", "status"] = "failed"
    with pytest.raises(ValueError, match="source_audio_sha256 mismatch"):
        verify_calibration_provenance(
            cal_npy, _write_manifest("ok_st.json", {}),
            split_assignments_df=sa_df, canonical_audio_df=bad_status_can,
            expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
            expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
            expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
        )

    # Overlay fold column + version/SHA-256 + duplicate instance_id enforcement
    ov_sa = sa_df.copy()
    ov_sa["overlay_development_fold"] = [0, 2, 1, 1, 2, None, None]  # tr_1 moved to held_out_fold=2!
    ov_ver = "2.1.0"
    ov_sha = "c" * 64
    with pytest.raises(ValueError, match="held_out_fold=2|fold mismatch"):
        verify_calibration_provenance(
            cal_npy,
            _write_manifest("ok_ov_leak.json", {
                "fold_col": "overlay_development_fold",
                "grouping_overlay_version": ov_ver,
                "overlay_manifest_sha256": ov_sha,
            }),
            split_assignments_df=ov_sa, canonical_audio_df=can_df,
            expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
            expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
            expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
            fold_col="overlay_development_fold",
            expected_grouping_overlay_version=ov_ver,
            expected_overlay_manifest_sha256=ov_sha,
        )

    ov_sa_ok = sa_df.copy()
    ov_sa_ok["overlay_development_fold"] = [0, 1, 1, 1, 2, None, None]
    _, ov_prov = verify_calibration_provenance(
        cal_npy,
        _write_manifest("ok_ov_valid.json", {
            "fold_col": "overlay_development_fold",
            "grouping_overlay_version": ov_ver,
            "overlay_manifest_sha256": ov_sha,
        }),
        split_assignments_df=ov_sa_ok, canonical_audio_df=can_df,
        expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
        expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
        expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
        fold_col="overlay_development_fold",
        expected_grouping_overlay_version=ov_ver,
        expected_overlay_manifest_sha256=ov_sha,
    )
    assert ov_prov["grouping_overlay_version"] == ov_ver
    assert ov_prov["overlay_manifest_sha256"] == ov_sha

    for name, overrides, exp_ver, exp_sha, pat in (
        ("ov_missing_ver", {"fold_col": "overlay_development_fold"}, ov_ver, ov_sha, "grouping_overlay_version"),
        ("ov_bad_ver", {"fold_col": "overlay_development_fold", "grouping_overlay_version": "9.9.9", "overlay_manifest_sha256": ov_sha}, ov_ver, ov_sha, "grouping_overlay_version"),
        ("ov_bad_sha", {"fold_col": "overlay_development_fold", "grouping_overlay_version": ov_ver, "overlay_manifest_sha256": "d" * 64}, ov_ver, ov_sha, "overlay_manifest_sha256"),
        ("ov_unexpected", {"fold_col": "development_fold", "grouping_overlay_version": ov_ver, "overlay_manifest_sha256": ov_sha}, None, None, "Unexpected grouping_overlay_version"),
    ):
        with pytest.raises(ValueError, match=pat):
            verify_calibration_provenance(
                cal_npy, _write_manifest(f"{name}.json", overrides),
                split_assignments_df=ov_sa_ok, canonical_audio_df=can_df,
                expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
                expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
                expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
                fold_col="overlay_development_fold" if exp_ver else "development_fold",
                expected_grouping_overlay_version=exp_ver,
                expected_overlay_manifest_sha256=exp_sha,
            )

    # Duplicate/conflicting instance_id in split_assignments_df must fail closed
    dup_sa = pd.concat([sa_df, sa_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate/conflicting instance_id"):
        verify_calibration_provenance(
            cal_npy, _write_manifest("ok_dup_sa.json", {}),
            split_assignments_df=dup_sa, canonical_audio_df=can_df,
            expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
            expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
            expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
        )

    # Null fold in split_assignments_df / overlay_development_fold must fail closed (cannot bypass held_out_fold)
    null_fold_sa = ov_sa_ok.copy()
    null_fold_sa.loc[null_fold_sa["instance_id"] == "tr_1", "overlay_development_fold"] = None
    with pytest.raises(ValueError, match="null 'overlay_development_fold'"):
        verify_calibration_provenance(
            cal_npy,
            _write_manifest("ok_null_ov_fold.json", {
                "fold_col": "overlay_development_fold",
                "grouping_overlay_version": ov_ver,
                "overlay_manifest_sha256": ov_sha,
                "rows": _rows(["tr_0", "tr_1"], ["train", "train"], [0, None], ["1" * 64, "2" * 64], row_shas),
            }),
            split_assignments_df=null_fold_sa, canonical_audio_df=can_df,
            expected_dataset_release_id="run_test", expected_dataset_manifest_sha256="a" * 64,
            expected_dataset_schema_version="1.0", expected_preprocessing_fingerprint="deadbeef12345678",
            expected_sample_rate_hz=16000, expected_shape_hw=(40, 72), held_out_fold=2,
            fold_col="overlay_development_fold",
            expected_grouping_overlay_version=ov_ver,
            expected_overlay_manifest_sha256=ov_sha,
        )

    dummy_tflite = tmp_path / "dummy.tflite"
    dummy_tflite.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="symbol_prefix"):
        emit_c_model_files(dummy_tflite, tmp_path / "c_bad", symbol_prefix="bad-name;int x")


def test_build_and_reverify_calibration_artifact_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import pandas as pd
    import soundfile as sf
    from types import SimpleNamespace
    import biocase_training.release.reader as reader_mod
    from biocase_training.export.tflite_int8 import (
        build_calibration_artifact_from_release,
        verify_calibration_provenance,
    )

    rel_root = tmp_path / "fake_release"
    audio_dir = rel_root / "audio"
    audio_dir.mkdir(parents=True)
    sr = 16000
    n_samples = int(1.5 * sr)
    t = np.linspace(0.0, 1.5, n_samples, endpoint=False, dtype=np.float32)

    def _make_wav(name: str, freq: float) -> tuple[str, str]:
        p = audio_dir / name
        wav = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        sf.write(str(p), wav, sr)
        return f"audio/{name}", hashlib.sha256(p.read_bytes()).hexdigest()

    rp_ok0, sha_ok0 = _make_wav("ok0.wav", 1200.0)
    rp_ok1, sha_ok1 = _make_wav("ok1.wav", 2400.0)
    rp_val, sha_val = _make_wav("val.wav", 1800.0)
    rp_np, sha_np = _make_wav("np.wav", 900.0)
    rp_lt, sha_lt = _make_wav("lt.wav", 3000.0)

    sa_df = pd.DataFrame([
        {"instance_id": "ok_0", "split_role": "train", "development_fold": 0, "overlay_development_fold": 0, "formal_use_status": "permitted"},
        {"instance_id": "ok_1", "split_role": "train", "development_fold": 1, "overlay_development_fold": 1, "formal_use_status": "permitted"},
        {"instance_id": "val_0", "split_role": "validation", "development_fold": 0, "overlay_development_fold": 0, "formal_use_status": "permitted"},
        {"instance_id": "np_0", "split_role": "train", "development_fold": 0, "overlay_development_fold": 0, "formal_use_status": "pending"},
        {"instance_id": "lt_0", "split_role": "locked_test", "development_fold": None, "overlay_development_fold": None, "formal_use_status": "permitted"},
    ])
    can_df = pd.DataFrame([
        {"instance_id": "ok_0", "target_sample_rate_hz": sr, "relative_path": rp_ok0, "duration_s": 1.5, "file_sha256": sha_ok0, "status": "ok"},
        {"instance_id": "ok_1", "target_sample_rate_hz": sr, "relative_path": rp_ok1, "duration_s": 1.5, "file_sha256": sha_ok1, "status": "ok"},
        {"instance_id": "val_0", "target_sample_rate_hz": sr, "relative_path": rp_val, "duration_s": 1.5, "file_sha256": sha_val, "status": "ok"},
        {"instance_id": "np_0", "target_sample_rate_hz": sr, "relative_path": rp_np, "duration_s": 1.5, "file_sha256": sha_np, "status": "ok"},
        {"instance_id": "lt_0", "target_sample_rate_hz": sr, "relative_path": rp_lt, "duration_s": 1.5, "file_sha256": sha_lt, "status": "ok"},
    ])

    class _FakeReader:
        def __init__(self, root: Path) -> None:
            self.root = root

        def preflight(self, verify_all_audio_checksums: bool = False):
            return SimpleNamespace(run_id="fake_run", manifest_sha256="b" * 64, schema_version="1.0")

        def read_table(self, rel_path: str, columns=None):
            df = sa_df if "split_assignments" in rel_path else can_df
            return df[list(columns)].copy() if columns else df.copy()

    monkeypatch.setattr(reader_mod, "DatasetV1Reader", _FakeReader)
    pp_cfg = {
        "feature_type": "ei_mfe",
        "sample_rate_hz": sr,
        "window_length_s": 1.5,
        "n_mels": 40,
        "f_min_hz": 100.0,
        "f_max_hz": 7500.0,
        "pre_emphasis": 0.97,
        "ei_noise_floor_db": -52.0,
    }

    # Must refuse to write inside release_root
    with pytest.raises((PermissionError, ValueError), match="inside|release"):
        build_calibration_artifact_from_release(rel_root, pp_cfg, rel_root / "cal_inside")

    # Incomplete overlay (missing eligible train+permitted row ok_1) must fail closed
    incomplete_ov = pd.DataFrame([{"instance_id": "ok_0", "overlay_development_fold": 0}])
    with pytest.raises(ValueError, match="missing fold assignment"):
        build_calibration_artifact_from_release(
            rel_root, pp_cfg, tmp_path / "cal_inc_ov",
            overlay_df=incomplete_ov,
            grouping_overlay_version="2.1.0",
            overlay_manifest_sha256="e" * 64,
            held_out_fold=1,
        )

    # Duplicate/conflicting overlay instance_id must fail closed
    dup_ov = pd.DataFrame([
        {"instance_id": "ok_0", "overlay_development_fold": 0},
        {"instance_id": "ok_0", "overlay_development_fold": 1},
        {"instance_id": "ok_1", "overlay_development_fold": 1},
    ])
    with pytest.raises(ValueError, match="duplicate/conflicting"):
        build_calibration_artifact_from_release(
            rel_root, pp_cfg, tmp_path / "cal_dup_ov",
            overlay_df=dup_ov,
            grouping_overlay_version="2.1.0",
            overlay_manifest_sha256="e" * 64,
            held_out_fold=1,
        )

    cal_out = tmp_path / "cal_outside"
    built = build_calibration_artifact_from_release(
        rel_root, pp_cfg, cal_out, max_samples=10, seed=42, held_out_fold=1,
    )
    assert built["n_rows"] == 1  # ONLY ok_0 (ok_1 is held_out_fold=1; val_0/np_0/lt_0 excluded!)
    assert built["fold_col"] == "overlay_development_fold"

    _, prov = verify_calibration_provenance(
        Path(built["calibration_npy"]),
        Path(built["calibration_manifest"]),
        split_assignments_df=sa_df,
        canonical_audio_df=can_df,
        expected_dataset_release_id="fake_run",
        expected_dataset_manifest_sha256="b" * 64,
        expected_dataset_schema_version="1.0",
        expected_preprocessing_fingerprint=built["preprocessing_fingerprint"],
        expected_sample_rate_hz=sr,
        expected_shape_hw=(40, 72),
        held_out_fold=1,
        fold_col="overlay_development_fold",
        reverify_from_release_root=rel_root,
        reverify_pp_cfg=pp_cfg,
    )
    assert prov["verified"] is True
    assert prov["source_audio_redecoded_at_export"] is True
    assert prov["formal_use_status_verified"] == "permitted"
    assert prov["locked_test_instances"] == 0


def test_cli_export_student_wires_calibration_manifest_and_c_dir() -> None:
    text = CLI_PATH.read_text(encoding="utf8")
    assert "--calibration-manifest" in text
    assert "--overlay-dir" in text
    assert "--emit-c-dir" in text
    assert "load_grouping_overlay" in text
    assert "expected_grouping_overlay_version" in text
    assert "expected_overlay_manifest_sha256" in text
    assert "verify_calibration_provenance" in text
    assert 'allowed_roles=frozenset({"train"})' in text
    # Phase 8 train-student must persist full ei_mfe preprocessing config including pre_emphasis=0.97
    assert 'stu_pre = float(stu_cfg_raw.get("pre_emphasis", 0.97 if stu_ftype == "ei_mfe" else 0.0))' in text
    assert '"pre_emphasis": fcfg.pre_emphasis' in text


def test_tflm_host_validator_artifacts_present_and_pinned() -> None:
    validator_cc = REPO_ROOT / "tools/tflm_host_validator/main.cc"
    build_sh = REPO_ROOT / "tools/tflm_host_validator/build_and_run.sh"
    verify_py = REPO_ROOT / "tools/tflm_host_validator/verify_parity.py"
    wf = REPO_ROOT / ".github/workflows/tflm_host_validation.yml"
    for p in (validator_cc, build_sh, verify_py, wf):
        assert p.exists(), f"Missing {p}"
    cc_txt = validator_cc.read_text(encoding="utf8")
    assert "AllOpsResolver" not in cc_txt
    assert "MicroMutableOpResolver<5>" in cc_txt
    assert "arena_used_bytes" in cc_txt
    sh_txt = build_sh.read_text(encoding="utf8")
    assert "0afb6241d6e1e08e2f09efc4db2ba9eda538794c" in sh_txt


def test_spike_report_enforces_full_int8_and_parity() -> None:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}"
    report = json.loads(REPORT_PATH.read_text(encoding="utf8"))

    assert report["provisional"] is True
    assert report["dataset_audio_used"] is False
    assert report["preprocessing_validated"]["f_max_hz"] == 7500.0
    assert report["preprocessing_validated"]["pre_emphasis"] == 0.97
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
    from biocase_training.export.tflite_int8 import audit_tflite_model

    assert INT8_MODEL_PATH.exists(), f"Missing {INT8_MODEL_PATH}"
    audit = audit_tflite_model(INT8_MODEL_PATH, require_full_int8=True)
    assert audit["input_dtype"] == "int8"
    assert audit["output_dtype"] == "int8"
    assert audit["tensor_dtypes"] == ["int32", "int8"]


def test_firmware_registers_only_exact_audited_ops_and_hardened_checks() -> None:
    cmake = FW_CMAKE.read_text(encoding="utf8")
    assert "REQUIRES esp_timer log" in cmake

    text = FW_MAIN_CC.read_text(encoding="utf8")
    assert "AllOpsResolver" not in text
    assert "MicroMutableOpResolver<5>" in text
    assert 'tensorflow/lite/core/c/common.h' in text
    assert "esp_heap_caps.h" in text
    assert "kExpectedFrames = 72" in text
    assert "kExpectedInputBytes" in text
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
