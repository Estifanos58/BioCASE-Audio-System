# BioCASE ESP32-S3 Full-INT8 Feasibility Spike Report

> **Scope:** Toolchain feasibility spike ONLY. Uses randomly initialized DS-CNN weights (`seed=20261227`) and synthetic uniform `[0, 1]` calibration data. **Zero dataset audio used** (no dev audio, no locked-test audio). Makes **no accuracy claim**. Does **not** modify `configs/training/student.yaml`, `hardware_decision.owner_approved` (remains `false`), or any v2.2.0 / ConvNeXt artifact.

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

## 2. Converter Choice & Graph Export

- **Chosen converter:** Direct exact BatchNorm-folded PyTorch → NHWC Keras/TF → `tf.lite.TFLiteConverter` (`TFLITE_BUILTINS_INT8`, `inference_input_type=tf.int8`, `inference_output_type=tf.int8`).
- **Rationale:** `torch` and `tensorflow` are installed locally while `onnx`, `onnx2tf`, and `ai_edge_torch` are not. Direct NHWC folding avoids ONNX layout/transpose artifacts and yields a minimal pure-INT8 flatbuffer with zero `QUANTIZE`/`DEQUANTIZE` boundary ops.
- **Exported graph:** Fixed-shape, batch-1, single-window DS-CNN (`backbone` + `mil_head.classifier`, **no bag pooling**).

## 3. Input Shape Derivation (64 vs 72 Frame Mismatch)

Running `extract_features()` on 1.5 s (`24,000` samples) of synthetic silence at 16 kHz with `FeatureConfig` defaults (`feature_type="ei_mfe"`, `n_fft=1024`, `win_length=1024`, `hop_length=320`, `n_mels=40`, `f_min_hz=100.0`, `f_max_hz=14000.0`):

- **Actual extracted shape:** `(40, 72)` (`floor((24000 - 1024) / 320) + 1 = 72`)
- **Model input shapes:** NCHW `[1, 1, 40, 72]` / NHWC `[1, 40, 72, 1]`
- **Mismatch confirmed:** `src/biocase_training/cli.py:3099` hardcodes `64` frames instead of `72`.

## 4. Model Artifacts & Operator Audit

| Artifact | Size (bytes) | SHA-256 | I/O dtype | Tensor dtypes |
|---|---:|---|---|---|
| `dscnn_single_window_random_fp32.tflite` | `79,532` | `3413c83246af52765cd7b5912a2c3c38d292cfe1e8350ea27b2928bc23a9d57d` | `float32` / `float32` | `float32`, `int32` |
| `dscnn_single_window_random_full_int8.tflite` | **`36,576`** | `a268eb5d6a90fcb763624a3631b3caf38b706e6645a958721507b8306551d542` | **`int8` / `int8`** | **`int32`, `int8`** |

- **Provisional flash budget (model-only):** `36,576 / 1,048,576` bytes (**3.49%**) — within budget on host (total firmware flash including ESP-IDF/TFLM/ESP-NN is `UNMEASURED`).
- **Estimated compute (flatbuffer exporter):** `7.163 M` arithmetic ops (`3.582 M` MACs).
- **Quantization parameters (INT8):**
  - Input: `scale = 0.003921561408787966`, `zero_point = -128`
  - Output: `scale = 0.0004313020617701113`, `zero_point = -87`
- **Audited flatbuffer operators** (with default XNNPACK delegates disabled via `BUILTIN_WITHOUT_DEFAULT_DELEGATES`):
  - `CONV_2D`: 4
  - `DEPTHWISE_CONV_2D`: 3
  - `FULLY_CONNECTED`: 1
  - `MEAN`: 1
  - `PAD`: 2
  - Zero float tensors, zero `QUANTIZE`/`DEQUANTIZE`, zero `FLEX`/`SELECT_TF`/`CUSTOM` ops.

## 5. Numerical Parity Results (Host, 32 Synthetic Samples)

| Comparison | `max_abs_diff` | `mean_abs_diff` | `p95_abs_diff` | `corr` | Tolerance | Status |
|---|---:|---:|---:|---:|---|---|
| PyTorch FP32 vs TFLite FP32 | `0.0` | `0.0` | `0.0` | `1.0` | `max <= 1e-4`, `corr >= 0.99999` | PASS (host) |
| TFLite FP32 vs TFLite INT8 | `0.0002161` | `0.0001624` | `0.0002097` | `0.9999972` | `max <= 0.15`, `mean <= 0.05`, `corr >= 0.99` | PASS (host) |
| Host TFLite vs Host TFLite Micro | — | — | — | — | — | **UNVERIFIED** |

## 6. Verification Status Table

| Claim | Status | Notes |
|---|---|---|
| Input shape is `[1, 40, 72, 1]` (NHWC) / `[1, 1, 40, 72]` (NCHW) | **VERIFIED ON HOST** | Derived by executing `extract_features()` |
| `cli.py:3099` hardcoded `64` frames mismatches actual `72` | **VERIFIED ON HOST** | Confirmed against live feature extractor output |
| Batch-1 single-window graph exported without bag pooling | **VERIFIED ON HOST** | `forward_window_logits()` matched by Keras graph |
| Full-INT8 TFLite (INT8 weights, activations, I/O; zero float fallback) | **VERIFIED ON HOST** | Audited with `BUILTIN_WITHOUT_DEFAULT_DELEGATES` |
| Model-only INT8 size (`36,576` B) < provisional 1 MB flash budget | **VERIFIED ON HOST** | Host artifact size; full firmware flash unmeasured |
| PyTorch FP32 vs TFLite FP32 parity | **VERIFIED ON HOST** | `max_abs_diff=0.0`, `corr=1.0` |
| TFLite FP32 vs TFLite INT8 parity | **VERIFIED ON HOST** | `max_abs_diff=0.0002161`, `corr=0.9999972` |
| Host TFLite vs host TFLite Micro parity | **UNVERIFIED** | Host `tflite-micro` binary not installed |
| ESP-IDF test app compiles with `esp-tflite-micro` + `ESP-NN` | **UNVERIFIED** | `idf.py` / `xtensa-esp32s3-elf-gcc` not installed |
| Tensor arena used bytes (< 256 KB internal SRAM budget) | **UNVERIFIED** (`UNMEASURED`) | No board / no host TFLM runner |
| Inference latency median & worst (< 500 ms budget) | **UNVERIFIED** (`UNMEASURED`) | No board available |
| Firmware flash & SRAM usage | **UNVERIFIED** (`UNMEASURED`) | No board / no ESP-IDF toolchain |
| On-board vs host output parity | **UNVERIFIED** (`UNMEASURED`) | No board available |

## 7. Reproduction Commands

```powershell
# 1. Run full-INT8 conversion, operator audit, parity checks, and C array emission
python scripts/run_esp32s3_dscnn_int8_spike.py

# 2. Run automated spike tests
python -m pytest tests/test_esp32s3_dscnn_int8_spike.py -v

# 3. Compile & flash on an ESP32-S3 host with ESP-IDF >= 5.1 installed:
cd firmware/esp32s3_dscnn_spike
idf.py set-target esp32s3
idf.py build
idf.py -p <PORT> flash monitor
```

## 8. Blockers & Next Steps

1. **Blocker — Missing ESP-IDF toolchain on host:** Install ESP-IDF `>= 5.1` (e.g., via Espressif installer or Docker `espressif/idf:release-v5.3`) to compile `firmware/esp32s3_dscnn_spike` and verify `esp-tflite-micro` + `ESP-NN` linkage.
2. **Blocker — Missing host TFLite Micro binary:** Build TFLM host runner (or run on ESP32-S3) to verify host TFLite vs TFLM numerical parity.
3. **Blocker — No physical ESP32-S3 board:** Acquire target board (module/flash/PSRAM specified) to measure `arena_used_bytes`, median/worst latency, flash/RAM usage, and on-board vs host parity.
4. **Separate follow-up:** Fix `src/biocase_training/cli.py:3099` hardcoded `64` frame count once authorized (out of scope for this spike).
5. **Authorization gate:** Do **not** train, distill, or quantize any trained student model or set `hardware_decision.owner_approved: true` until the board measurements pass and owner explicitly approves.
