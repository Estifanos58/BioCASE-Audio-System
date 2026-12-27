# BioCASE Host TFLite Micro Validation Harness

Compiles and runs **pinned upstream `tensorflow/tflite-micro`** (commit `0afb6241d6e1e08e2f09efc4db2ba9eda538794c`) against exported BioCASE full-INT8 DS-CNN flatbuffers using the **exact same 5-operator `MicroMutableOpResolver<5>`** as `firmware/esp32s3_dscnn_spike/main/main.cc` (`CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `MEAN`, `PAD`).

## What It Verifies

- Model schema version (`TFLITE_SCHEMA_VERSION`) and flatbuffer validity
- Operator compatibility using only `MicroMutableOpResolver<5>` (zero `AllOpsResolver`)
- INT8 input/output dtypes, positive quantization scales, and expected `[1, 40, 72, 1]` shape
- Real `interpreter.arena_used_bytes()` against the provisional `262,144`-byte (256 KB) budget
- Deterministic host TFLite vs host TFLite Micro numerical parity (`verify_parity.py`)
- Fail-closed error handling (missing file, undersized arena, mismatched input byte count)

## Reproducible Build & Run (Linux / WSL / GitHub Actions)

```bash
chmod +x tools/tflm_host_validator/build_and_run.sh
./tools/tflm_host_validator/build_and_run.sh \
  reports/hardware_spike/esp32s3_dscnn_int8/dscnn_single_window_random_full_int8.tflite \
  262144
```

## Notes

- **Host measurements only:** `arena_used_bytes()` reflects upstream reference TFLM on `linux_x86_64`. On-board ESP32-S3 arena usage with `ESP-NN`, latency (median/worst), total firmware flash, and internal SRAM remain **`UNMEASURED`** until tested on physical hardware.
- **Zero dataset audio:** The spike flatbuffer uses random weights and synthetic test inputs only.
