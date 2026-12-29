# BioCASE v2.5.0 Phase 9 — `V240-08_mobilenetv3_large_wkd` Full-INT8 Export & Feasibility Report

**Status:** FULL-INT8 PTQ CONVERSION & LEAK-FREE OOF AUDIT COMPLETED ON KAGGLE (`v3`, commit `13269ca`)  
**Frozen Candidate:** `V240-08_mobilenetv3_large_wkd` (`4,369,972` params, 32 kHz mono, 3.0 s windows, 128-mel 3ch `[log_mel, Δ, Δ²]`)  
**Governance:** Zero locked-test access, zero retraining/altering of v2.4.0 FP32 baseline, zero float fallback in FlatBuffers, `hardware_decision.owner_approved: false` (board & mic remain provisional).

---

## 1. Reproducibility & Verified Artifacts

| Item | Value |
|---|---|
| Kaggle Kernel | https://www.kaggle.com/code/estifanoskebede/biocase-v2-5-0-phase-9-mobilenetv3-large-int8 |
| Source Commit | `13269cab8dacff4b312e217a15b304c325f54f4f` |
| Runtime | Tesla T4 / CPU export (`2,199.9s` / 36.7 min) |
| Local Archive (not committed) | `D:\Thesis\BioCASE-Kaggle-Results\v250_phase9_v3\biocase_v250_phase9_int8_results.tar.gz` |
| Archive Size & SHA-256 | `20,735,986` bytes (`d531e12acc5a3c08faabf39a725dad4fdf397a2e24eabed2be32cac495d02aac`, verified match) |
| Export Strategy | Exact two-subgraph gated attention MIL decomposition (no silent architecture replacement) |
| Calibration Policy | Per-fold strictly train-only (`XC fold != f` + `ESC-50 train folds 1–3`, `160` records/fold, zero val / ESC-50 eval / locked-test overlap) |

### Verified Input FP32 Checkpoint SHA-256s (v2.4.0)
- `model_s202604_f0_fp32.pt`: `0aebf410992f34e6cc6405892bdc1b966f97c8443227417706aec12aeec5a0b5`
- `model_s202604_f1_fp32.pt`: `f7d97fadf22a77bd535fa7e2a154b5f2ff93ab014a9399e7738e5e315742e65f`
- `model_s202604_f2_fp32.pt`: `812f5b71cdd2e12dc9a4ab791769b9208bd3222f2fede569264e690cb0056513`
- `model_s202604_f3_fp32.pt`: `18126b3418fcaebf4da4f42f2232544340e6af48f777fbfac27e31eb14b38c7d`
- `model_s202604_f4_fp32.pt`: `0614938fa527dc3fdf0d6e8b237839a9a4ea954d46196dc2e0b0875786797408`

---

## 2. Full-INT8 FlatBuffer Operator & Size Audit (Zero Float Fallback)

All 5 folds produced identical-size, strictly integer FlatBuffers (`fully_quantize: 0, inference_type: 6, input_inference_type: INT8, output_inference_type: INT8`):

| Subgraph (Fold 0 Reference) | Bytes (MB) | SHA-256 | Tensor Dtypes | Float Tensors | Input (INT8) | Output (INT8) | Operators |
|---|---:|---|---|---:|---|---|---|
| `encoder_f0_int8.tflite` | `4,743,104` (`4.52 MB`) | `b0cc6b1652e3a423587fc687fc699e475ce7c768346df12c4b49c8497fec6867` | `int8: 190`, `int32: 94` | **`0`** | `[1, 128, 301, 3]` (`s=0.055696, zp=-1`) | `[1, 1280]` (`s=0.029243, zp=-115`) | 9 ops: `ADD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `HARD_SWISH`, `MEAN`, `MUL`, `PAD`, `RELU_0_TO_1`, `RESHAPE` |
| `mil_head_f0_int8.tflite` | `174,584` (`0.17 MB`) | `bb837585d96f7f5a9c3d144f2098f5bc40f48713b5596912939f3d4056ac793d` | `int8: 13`, `int32: 9` | **`0`** | `[1, 6, 1280]` (`s=0.014907, zp=-103`) | `[1, 3]` (`s=0.013511, zp=112`) | 6 ops: `FULLY_CONNECTED`, `MUL`, `RESHAPE`, `SOFTMAX`, `SUM`, `TANH` |
| **Combined (1 fold)** | **`4,917,688` (`4.69 MB`)** | — | — | **`0`** | — | — | 13 unique ops |

**ESP32-S3-DevKitC-1 N8R8 flash budget note:** `4.69 MB` fits inside **8 MB flash** (`~3.3 MB` remaining for firmware/partitions/OTA trade-offs), though it exceeds the earlier **1 MB** DS-CNN spike budget. On-device tensor arena, PSRAM, and latency remain **UNMEASURED** (no physical board purchased yet).

---

## 3. Quantized Leak-Free Development OOF Metrics & Degradation vs v2.4.0 FP32

*(Reference FP32 baseline = verified v2.4.0 2-seed `V240-08_mobilenetv3_large_wkd` OOF `8223efde...`.)*

| Metric | v2.4.0 FP32 (2-seed) | **v2.5.0 Full-INT8 PTQ (1-seed)** | **Δ (INT8 − FP32)** | Pearson `r(FP32, INT8)` | Target ≥ 0.90 |
|---|---:|---:|---:|---:|---|
| **Within-XC Macro-AP** | `0.96563` | **`0.94499`** | `-0.02064` | — | **PASS (`+0.045`)** |
| **Within-XC Macro-F1 (nested)** | `0.91762` | **`0.88455`** | `-0.03307` | — | **BELOW (`-0.01545`)** |
| **Within-XC Macro ROC-AUC** | `0.99044` | **`0.98125`** | `-0.00919` | — | — |
| **Untouched ESC-50 FP/295 (FP/hr)** | **`(0, 0, 0)` (`0.00`)** | **`(0, 0, 0)` (`0.00`)** | `0.00` | — | **PERFECT** |

### Per-Species INT8 PTQ Breakdown

| Species | `n_eval` (`n_pos`) | FP32 AP → **INT8 AP** (`Δ`) | FP32 F1_n → **INT8 F1_n** (`Δ`) | INT8 P / R | INT8 AUC | INT8 Brier | XC Thr | RW Recall | ESC-50 FP/295 | `r(FP32, INT8)` |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| Red-billed Quelea | 589 (41) | `0.94376` → **`0.89533`** (`-0.04843`) | `0.89157` → **`0.83516`** (`-0.05641`) | `0.760 / 0.927` | `0.96684` | `0.03086` | `0.2650` | **`0.95817`** | `0` | `0.9460` |
| Village Weaver | 694 (146) | `0.96465` → **`0.95688`** (`-0.00777`) | `0.90909` → **`0.88294`** (`-0.02615`) | `0.863 / 0.904` | `0.98699` | `0.05408` | `0.3425` | **`0.93260`** | `0` | `0.9694` |
| Common Bulbul | 823 (275) | `0.98848` → **`0.98276`** (`-0.00572`) | `0.95221` → **`0.93554`** (`-0.01667`) | `0.948 / 0.924` | `0.98992` | `0.06802` | `0.4625` | `0.91935` | `0` | `0.9825` |

> **Audit transparency note (in-script `fp32_seed202604_loop` bug caught & fixed):**  
> The v3 log printed `[SUMMARY] FP32 AP=0.52184` because `torch.onnx.export(_EncWrap(model), ...)` temporarily placed `model` in `eval()` and then restored it to the wrapper's default `training=True` state, causing BatchNorm in the subsequent PyTorch loop to use single-recording batch stats. The exported ONNX/TFLite models were correctly exported in `eval()` mode — verified independently by comparing `phase9_int8_vs_fp32_oof.parquet` directly against the frozen v2.4.0 FP32 OOF parquet (`r = 0.9460 / 0.9694 / 0.9825`). Fixed by calling `mod.eval()` before and after `torch.onnx.export`.

---

## 4. TFLite Micro Operator Compatibility & Deployment Verdict

- **Operator Audit (CI-verified on pinned `tensorflow/tflite-micro` `0afb6241`, run `52489680885`):**
  - `mil_head_f0_int8.tflite` (6 ops, including `SUM`): **all 6 ops supported** by `MicroMutableOpResolver` (`AddSum()` compiled cleanly).
  - `encoder_f0_int8.tflite` (9 ops): **8/9 ops supported**, **`RELU_0_TO_1` NOT supported** (`error: 'class tflite::micro::MicroMutableOpResolver<20>' has no member named 'AddRelu0To1'`).
  - **Concrete remedies:** (1) lower `Hardsigmoid` as `RELU6(x + 3) / 6` (or `LOGISTIC`) during export so no `RELU_0_TO_1` op is emitted, or (2) export `V240-06_mobilenetv2_100_wkd` (`~2.4 MB` INT8 est., no `HARD_SWISH`/`RELU_0_TO_1` SE ops).
- **Deployment-Feasibility Verdict: CONDITIONALLY FEASIBLE — NOT YET APPROVED FOR FIELD DEPLOYMENT.**
  - **Passed:** Strict full-INT8 conversion (`0` float tensors), `4.69 MB` combined size (fits 8 MB flash), **Macro-AP = `0.94499` (≥ 0.90)**, **RW recall = `91.9–95.8%`**, and **0 / 295 ESC-50 false positives**.
  - **Gap:** Post-training quantization (PTQ) nested **Macro-F1 = `0.88455`** is **`-0.01545`** below the `0.90` acceptance gate, driven mainly by Red-billed Quelea (`-0.048` AP / `-0.056` F1 from only 41 positives + `HARD_SWISH`/`RELU_0_TO_1` activation quantization).
  - **Physical hardware:** Tensor arena (likely requiring **PSRAM** on N8R8 rather than 256 KB internal SRAM), real-time latency per 3.0 s window, and power draw remain **UNMEASURED** pending board purchase.

### Recommended Next Steps (Before Requesting Hardware Approval)
1. Run **Quantization-Aware Training (QAT)** (or larger/per-channel calibration sweep) on `V240-08` to recover the remaining `0.015` F1_nested and push INT8 **Macro-F1 ≥ 0.90**.
2. Also convert **`V240-06_mobilenetv2_100_wkd`** (`~2.4 MB` INT8, no `HARD_SWISH` / `RELU_0_TO_1` SE ops, FP32 `AP=0.96156`, `F1_nested=0.89043`) as a lower-flash, TFLM/ESP-NN-friendlier fallback.
3. Purchase and bench-profile the provisional `ESP32-S3-DevKitC-1 N8R8` + `PUI Audio DMM-4026-B-I2S-R` before setting `hardware_decision.owner_approved: true`.
