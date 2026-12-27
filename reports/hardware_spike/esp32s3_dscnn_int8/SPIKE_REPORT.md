# BioCASE ESP32-S3 Full-INT8 Feasibility Spike Report

> **Scope:** Toolchain feasibility spike ONLY. Uses randomly initialized DS-CNN weights (`seed=20261227`) and synthetic uniform `[0, 1]` calibration data. **Zero dataset audio used** (no dev audio, no locked-test audio). Makes **no accuracy claim**. Does **not** modify `configs/training/student.yaml`, `hardware_decision.owner_approved` (remains `false`), or any frozen v2.2.0 / ConvNeXt artifact.

## 1. Environment & Pinned Tool Versions

| Component | Version / Status |
|---|---|
| Python | `3.14.7` |
| PyTorch | `2.15.0+cpu` |
| TensorFlow | `2.22.0-rc1` |
| NumPy | `2.5.5` |
| SciPy | `1.18.1` |
| Librosa | `1.0.1` |
| FlatBuffers | `25.12.19` |
| ESP-IDF (`idf.py`), `xtensa-esp32s3-elf-gcc`, `cmake`, `ninja` | **Not installed** on host |
| Host `tflite-micro` binary | **Not installed** on host |
| Physical ESP32-S3 board | **No board available** |

## 2. Review & Hardening Changes Applied

1. **Preprocessing consistency (`f_max_hz=14000.0` → `7500.0`):**
   - At `sample_rate_hz=16000`, Nyquist is `8000 Hz`. The repository's canonical `ei_mfe` student config (`cli.py:2516, 2596, 2843`, `interfaces.py:221`) uses `f_max_hz = min(7500.0, sr / 2.0 - 200.0) = 7500.0 Hz`.
   - Updated `configs/hardware/esp32s3_dscnn_spike_provisional.yaml` to `f_max_hz: 7500.0`, and explicitly recorded `pre_emphasis: 0.97` and `ei_noise_floor_db: -52.0`.
   - Added `validate_preprocessing_frequency_bounds()` in `src/biocase_training/export/tflite_int8.py` to fail closed if `f_max_hz > sample_rate_hz / 2.0`.
2. **Hardcoded `64` vs derived `72` frames fixed in CLI:**
   - Replaced hardcoded `torch.randn(1, 1, int(raw.get("n_mels", 40)), 64)` in `src/biocase_training/cli.py` (`export-student`) with `derive_single_window_shape(pp_dict)` driven by frozen checkpoint `preprocessing_config` (or student YAML config).
3. **Reusable exporter integrated into `export-student --mode esp32`:**
   - Extracted direct BatchNorm-folded PyTorch → NHWC Keras/TF → `TFLITE_BUILTINS_INT8` exporter, strict flatbuffer auditor, and C-array emitter into `src/biocase_training/export/tflite_int8.py`.
   - Integrated into `export_esp32_tflite_int8()` in `src/biocase_training/export/deployment.py`, preserving the hardware decision gate and refusing to substitute synthetic calibration data for trained models (`--calibration-npy` required).
   - Refactored `scripts/run_esp32s3_dscnn_int8_spike.py` to reuse the shared module with zero duplication.
   - Added `RunManifest` registration for `--mode esp32` in `cli.py`.
4. **ESP-IDF firmware hardening:**
   - Added `REQUIRES esp_timer log` in `firmware/esp32s3_dscnn_spike/main/CMakeLists.txt` (required on ESP-IDF v5.x).
   - Added explicit `#include "tensorflow/lite/core/c/common.h"` and `esp_heap_caps.h`, null-pointer checks, exact `[1, 40, 72, 1]` shape / byte-size validation, and internal SRAM logging in `firmware/esp32s3_dscnn_spike/main/main.cc`.
5. **Reproducibility & audit hardening:**
   - Added nonzero INT8 quantization-scale checks in `audit_tflite_model()`.
   - Recorded `preprocessing_fingerprint` and validated preprocessing dict in `spike_report.json`.
   - Synchronized branch with latest `origin/main` (`a8f7e2d`, including PR #25 docs).

## 3. Input Shape Derivation (64 vs 72 Frame Mismatch)

Running `extract_features()` on 1.5 s (`24,000` samples) of synthetic silence at 16 kHz with validated `ei_mfe` parameters (`n_fft=1024`, `win_length=1024`, `hop_length=320`, `n_mels=40`, `f_min_hz=100.0`, `f_max_hz=7500.0`, `pre_emphasis=0.97`, `ei_noise_floor_db=-52.0`):

- **Actual extracted shape:** `(40, 72)` (`floor((24000 - 1024) / 320) + 1 = 72`)
- **Model input shapes:** NCHW `[1, 1, 40, 72]` / NHWC `[1, 40, 72, 1]`
- **Mismatch confirmed & fixed in `export-student`:** `src/biocase_training/cli.py` no longer hardcodes `64`.

## 4. Model Artifacts & Operator Audit

- **Artifact directory:** `reports/hardware_spike/esp32s3_dscnn_int8/`
- **FP32 TFLite:** `dscnn_single_window_random_fp32.tflite` (`79,532` B, `float32` I/O, `float32`/`int32` tensors).
- **Full-INT8 TFLite:** `dscnn_single_window_random_full_int8.tflite` (`36,576` B, `int8` I/O, `int32`/`int8` tensors ONLY, `3.49%` of provisional 1 MB model-only flash budget; SHA-256 recorded in `spike_report.json`).
- **Audited flatbuffer operators** (`BUILTIN_WITHOUT_DEFAULT_DELEGATES`): `CONV_2D` (4), `DEPTHWISE_CONV_2D` (3), `FULLY_CONNECTED` (1), `MEAN` (1), `PAD` (2). Zero float tensors, zero `QUANTIZE`/`DEQUANTIZE`, zero `FLEX`/`SELECT_TF`/`CUSTOM` ops.

## 5. Verification Status Table

| Claim | Status | Notes |
|---|---|---|
| Branch synced with latest `origin/main` (`a8f7e2d`) | **VERIFIED ON HOST** | Clean merge commit; zero v2.2.0 artifacts modified |
| Preprocessing `f_max_hz=7500.0` (<= 8 kHz Nyquist) & explicit `pre_emphasis=0.97` | **VERIFIED ON HOST** | Enforced by `build_validated_feature_config()` |
| Input shape `[1, 40, 72, 1]` NHWC / `[1, 1, 40, 72]` NCHW | **VERIFIED ON HOST** | Derived by executing `extract_features()` |
| Hardcoded `64` frame count removed from `cli.py` `export-student` | **VERIFIED ON HOST** | Covered by regression test |
| `export-student --mode esp32` integrated with real INT8 backend & calibration gate | **VERIFIED ON HOST** | Blocks without `--calibration-npy`; exports & audits with it |
| Full-INT8 TFLite (weights, activations, I/O all INT8; zero float fallback) | **VERIFIED ON HOST** | Audited with `BUILTIN_WITHOUT_DEFAULT_DELEGATES` |
| Model-only INT8 size (`36,576` B) < provisional 1 MB flash budget | **VERIFIED ON HOST** | Full firmware flash is `UNMEASURED` |
| PyTorch FP32 vs TFLite FP32 & FP32 vs INT8 parity within tolerances | **VERIFIED ON HOST** | Exact metrics recorded in `spike_report.json` |
| Host TFLite vs host TFLite Micro parity | **UNVERIFIED** | Host `tflite-micro` binary not installed |
| ESP-IDF test app compiles with `esp-tflite-micro` + `ESP-NN` | **UNVERIFIED** | `idf.py` / `xtensa-esp32s3-elf-gcc` not installed |
| Tensor arena used bytes (< 256 KB SRAM budget) | **UNVERIFIED** (`UNMEASURED`) | No board / no host TFLM runner |
| Inference latency median & worst (< 500 ms budget) | **UNVERIFIED** (`UNMEASURED`) | No board available |
| Total firmware flash & RAM usage | **UNVERIFIED** (`UNMEASURED`) | No board / no ESP-IDF toolchain |
| On-board vs host output parity | **UNVERIFIED** (`UNMEASURED`) | No board available |

## 6. Reproduction Commands

```powershell
# 1. Run full-INT8 conversion, operator audit, parity checks, and C array emission
python scripts/run_esp32s3_dscnn_int8_spike.py

# 2. Run spike regression tests
python -m pytest tests/test_esp32s3_dscnn_int8_spike.py -v

# 3. Run existing export/pipeline tests
python -m pytest tests/training/test_end_to_end_pipeline.py -k "deployment or export_student" -v

# 4. Compile & flash on a host with ESP-IDF >= 5.1 installed:
cd firmware/esp32s3_dscnn_spike
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash monitor
```

## 7. Deep Calibration-Lifecycle Audit & Resolutions

| Finding | Verdict | Severity | Action Taken |
|---|---|---|---|
| `allowed_roles` defaulted to `{"train", "validation"}` | **GENUINE** | High | Changed default in both `verify_calibration_provenance()` and `build_calibration_artifact_from_release()` strictly to `frozenset({"train"})`; `cli.py` explicitly passes `allowed_roles=frozenset({"train"})`. `locked_test` and `excluded` are always blocked. |
| Manifest bound file-level SHA-256 + `instance_ids` only (no row-to-recording alignment) | **GENUINE** | High | Upgraded to `biocase_calibration_manifest_v2` with per-row `{row_index, instance_id, split_role, development_fold, source_audio_sha256, window_start_s, window_end_s, row_feature_sha256}` and added `build_calibration_artifact_from_release()` reading verified canonical WAVs read-only. |
| TOCTOU & missing `.npy` array validation in `cli.py` | **GENUINE** | Medium | `verify_calibration_provenance()` now reads `.npy` bytes once into memory (`io.BytesIO`, `allow_pickle=False`), checks `dtype==float32`, NHWC shape, finiteness, duplicate feature rows, `row_index` int ordering, role/fold forgery against `policy/split_assignments.parquet`, and `source_audio_sha256` against `facts/canonical_audio_manifest.parquet`, returning the exact verified array. |
| Missing `preprocessing_config.fingerprint` silently skipped fingerprint check | **GENUINE** | Medium | `cli.py` now falls back to computing `fcfg.fingerprint()` from validated `pp_dict` so preprocessing-fingerprint verification is always enforced. |
| Calibration-subset parity vs independent evaluation ambiguity | **MIXED** | Medium | Random-weight spike synthetic inputs are intentional (zero dataset audio). In `export_esp32_tflite_int8()`, calibration-subset parity is now explicitly labeled `eval_is_independent: false` (`eval_note`: conversion smoke check only). |
| Unused `--calibration-npy`/`--calibration-manifest` ignored in `--mode host-proxy` | **GENUINE** | Low | `cli.py` now fails closed if calibration flags are passed with `--mode host-proxy`. |
| Re-decoding raw audio at export time | **CONFIRMED & FIXED** | Medium | Added `reverify_calibration_features_from_release()` and wired `reverify_from_release_root=release_root` into `cli.py` `export-student --mode esp32`. `source_audio_redecoded_at_export` is `true` only when canonical WAVs were actually re-decoded and every row feature hash reproduced identically. |
| Broken `DatasetV1Reader` import in `build_calibration_artifact_from_release()` | **CONFIRMED** | Critical | Fixed import from nonexistent `biocase_training.data.dataset_v1` to `biocase_training.release.reader.DatasetV1Reader` and added end-to-end builder + re-verification test with real PCM WAVs. |
| Missing `formal_use_status == "permitted"` enforcement | **CONFIRMED** | High | Enforced `formal_use_status == "permitted"` in both `build_calibration_artifact_from_release()` and `verify_calibration_provenance()` (fails closed if missing or non-permitted). |
| Grouping-overlay compatibility (`overlay_development_fold`) | **CONFIRMED** | High | Both builder and verifier now support `fold_col` (defaulting to `overlay_development_fold` when present in `split_assignments`, else `development_fold`) and optional `overlay_df`, recording and checking `fold_col`. |
| Optional `canonical_audio_df` & missing SR/status check | **CONFIRMED** | Medium | Made `canonical_audio_df` a required parameter in `verify_calibration_provenance()`, enforcing `target_sample_rate_hz == expected_sample_rate_hz` and `status == "ok"`. Updated `cli.py` to select all required columns. |
| Missing write-inside-release guard in builder | **CONFIRMED** | High | Added `assert_output_outside_release(output_dir, release_root)` directly inside `build_calibration_artifact_from_release()`. |
| Overlay provenance dropped in checkpoint loader & missing `--overlay-dir` in `export-student` | **CONFIRMED** | High | Preserved `fold_col`, `grouping_overlay_version`, and `overlay_manifest_sha256` in `_extract_checkpoint_state_and_provenance()`. Added `--overlay-dir` to `export-student`, failing closed on missing/unexpected/mismatched overlays and verifying via `load_grouping_overlay()`. |
| Duplicate/conflicting `instance_id` silently dropped in overlay merge & lookup | **CONFIRMED** | High | Removed `.drop_duplicates(subset=["instance_id"])` in `build_calibration_artifact_from_release()` and added uniqueness checks in both `sa_df`/`overlay_df` and `verify_calibration_provenance()`. |
| Incomplete overlay coverage & null-fold bypass of `held_out_fold` exclusion | **CONFIRMED** | High | Left-join onto `overlay_df` previously left missing rows as `None`, which bypassed `fold_val == held_out_fold`. Both `build_calibration_artifact_from_release()` and `cli.py` now fail closed on any missing `overlay_development_fold` for eligible dev rows, and both builder & verifier reject null folds whenever `held_out_fold` is set or `overlay_development_fold` is active (plus require `fold_col` in overlay manifests). |
| `export-student --mode esp32` firmware C model file emission | **GENUINE** | Medium | Added `--emit-c-dir` (default `<output-dir>/firmware/`), validated C `symbol_prefix`, and recorded SHA-256 hashes in both `esp32_tflite_export_report.json` and `RunManifest.output_artifact_hashes`. |

## 8. Remaining Blockers & Next Steps

1. **Missing ESP-IDF toolchain on host:** Compile `firmware/esp32s3_dscnn_spike` in ESP-IDF `>= 5.1` (or Docker `espressif/idf:release-v5.3`) to verify `esp-tflite-micro` + `ESP-NN` build & link.
2. **Missing host TFLite Micro binary:** Run the flatbuffer through host TFLM to verify host TFLite vs TFLM numerical parity.
3. **No physical ESP32-S3 board:** Measure `arena_used_bytes`, median/worst latency, flash/RAM usage, and on-board vs host parity before any hardware decision approval.
4. **Authorization gate:** Keep `hardware_decision.owner_approved: false` until board measurements pass and owner explicitly approves student training/quantization.
