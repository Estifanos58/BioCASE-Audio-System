# BioCASE v2.7.0 Phase 9.2 — TFLite/TFLM Parity Fix, KD-QAT Audit & Zero-Epoch ReLU6 PTQ

**Branch:** `feat/v270-phase9-2-tflm-parity-and-relu6-ptq`  
**Base:** `origin/main` (after merged PR #39 at `1b3de07`)  
**Governance:** Zero locked-test access, zero modification of v2.2.0 teacher or frozen v2.4.0 FP32 checkpoints, `hardware_decision.owner_approved: false`.

---

## 1. Verified Baseline & Checksum Integrity

All five frozen `V240-08_mobilenetv3_large_wkd` FP32 checkpoints match `configs/training/v2_6_0_phase9_qat/authorization.yaml` and `configs/training/v2_7_0_phase9_2_relu6_ptq/authorization.yaml` exactly (SHA-256 verified locally):

| Fold | Checkpoint | SHA-256 | Match |
|---:|---|---|---|
| 0 | `model_s202604_f0_fp32.pt` | `0aebf410992f34e6cc6405892bdc1b966f97c8443227417706aec12aeec5a0b5` | ✅ |
| 1 | `model_s202604_f1_fp32.pt` | `f7d97fadf22a77bd535fa7e2a154b5f2ff93ab014a9399e7738e5e315742e65f` | ✅ |
| 2 | `model_s202604_f2_fp32.pt` | `812f5b71cdd2e12dc9a4ab791769b9208bd3222f2fede569264e690cb0056513` | ✅ |
| 3 | `model_s202604_f3_fp32.pt` | `18126b3418fcaebf4da4f42f2232544340e6af48f777fbfac27e31eb14b38c7d` | ✅ |
| 4 | `model_s202604_f4_fp32.pt` | `0614938fa527dc3fdf0d6e8b237839a9a4ea954d46196dc2e0b0875786797408` | ✅ |

Historical benchmark comparison (unchanged):
- **v2.4.0 `V240-08` FP32 (2-seed reference):** `Macro-AP = 0.96563`, strictly nested `Macro-F1 = 0.91762`, `ROC-AUC = 0.99044`, `ESC-50 = (0, 0, 0)`
- **v2.5.0 `V240-08` PTQ (original Hardsigmoid, has `RELU_0_TO_1`):** `Macro-AP = 0.94499`, `Macro-F1_nested = 0.88455`, `ROC-AUC = 0.98125`, `ESC-50 = (0, 0, 0)`
- **v2.6.0 `mbv3_large_relu6_qat` (8-ep STE-QAT, no KD):** `FP32_qat = (0.96095, 0.87492)` → `INT8 = (0.93209, 0.86927)`, `ESC-50 = (0, 0, 0)`
- **v2.6.0 `mbv2_100_qat_fallback` (8-ep STE-QAT, no KD):** `FP32_qat = (0.94368, 0.86548)` → `INT8 = (0.93766, 0.86075)`, `ESC-50 = (0, 0, 1)`

---

## 2. Root Cause & Fix: TFLite vs TFLite Micro 255-LSB Mismatch

### Confirmed Root Cause (Not a Quantization/Kernel Bug!)
Per-operator isolated checks against pinned `tensorflow/tflite-micro` (`0afb6241d6e1e08e2f09efc4db2ba9eda538794c`, CI runs `52527564739`, `52528080146`, `52528640628`) proved that **every single operator** in both subgraphs matches TFLite within `0–1` LSB when executed once (`benchmark_runs = 1`):
- `conv2d_s2`: `1` LSB | `hard_swish_only`: `0` LSB | `hard_swish_gap`: `0` LSB | `relu6_hardsigmoid`: `0` LSB
- `se_mul_relu6_gap`: `1` LSB | `conv_hswish_dw_gap`: `0` LSB | `conv_hswish_add_gap`: `1` LSB
- `dense_tanh_fc`: `0–1` LSB | `softmax_only`: `0` LSB | `mil_sum_only`: `0` LSB
- `mil_head_isolated`: **`0` LSB** (bit-exact when fed identical INT8 bytes)
- `exact_enc_gap_out` (`benchmark_runs = 1`): **`0` LSB** (`uniform_full_int8`), **`1` LSB** (`in_dist_gaussian`)

**The actual bug was in `tools/tflm_host_validator/main.cc` (and `firmware/esp32s3_dscnn_spike/main/main.cc`):**
`input->data.int8` was copied **once** before the `for (int r = 0; r < benchmark_runs; ++r)` loop. TFLite Micro's `GreedyMemoryPlanner` aliases the input tensor buffer with intermediate scratch memory, so **every iteration after `r = 0` overwrote the input tensor** — confirmed directly in CI (`"input_mutated_by_invoke": true` on DS-CNN, MobileNetV3 encoder, **and** MIL head!). On `synthetic_mbv3_encoder_int8.tflite` (`benchmark_runs = 3`), iterations 2–3 read corrupted scratch bytes, wrapping `+127` to `-128` (`255` LSB diff).

### Fixes Applied
1. **`tools/tflm_host_validator/main.cc`**: Saves `saved_input`, restores `input->data.int8` before every `Invoke()` iteration, emits `input_mutated_by_invoke`, and prints all `output->bytes` elements (fixing multi-dim output truncation).
2. **`firmware/esp32s3_dscnn_spike/main/main.cc`**: Calls `fill_input()` before every warmup and timed `Invoke()` iteration (uncompiled/unmeasured on physical board).
3. **`tools/tflm_host_validator/make_mbv3_synthetic_pair.py`**: Adds `tf.keras.utils.set_random_seed(20261229)` for deterministic builds.
4. **`tools/tflm_host_validator/verify_mbv3_tflm.py`**: Adds explicit `input_quant`/`output_quant` assertions for both subgraphs, isolated MIL head parity check, and a **strict `--max-lsb-diff 1` failure gate** (enabled in `.github/workflows/tflm_host_validation.yml`).
5. **`tests/test_tflm_parity_gate.py`**: Regression tests verifying `verify_mbv3_tflm.py` fails closed on the 255-LSB encoder mismatch and on quantization scale mismatches.

### Before vs After (Pinned TFLM CI Run `52529221772`, commit `dd72fb4`)

| Metric | Before (PR #39 `3949c01`) | After (`dd72fb4`, `--max-lsb-diff 1` gate) |
|---|---:|---:|
| `encoder_input_mutated_by_invoke` | (untracked) | `true` (safely restored each `Invoke()`) |
| `mil_head_input_mutated_by_invoke` | (untracked) | `true` (safely restored each `Invoke()`) |
| `encoder_max_abs_int8_lsb_diff` | **`255`** | **`0`** |
| `mil_head_isolated_max_abs_int8_lsb_diff` | (untested) | **`0`** |
| `mil_head_max_abs_int8_lsb_diff` (e2e) | **`41–69`** | **`0`** |
| `final_max_abs_dequant_diff` | **`0.477762–0.983687`** | **`0.0`** |
| `parity_passed` | (no assertion) | **`true`** |

---

## 3. Root-Cause Audit: Why v2.6.0 STE-QAT Degraded FP32 (`0.91762 → 0.87492` F1_n)

Comparing `scripts/run_v240_student_experiments_kaggle.py` (lines 714–724) with `scripts/run_v260_phase9_qat_and_tflm_kaggle.py` (lines 231–252) confirms **three** regressions in `_run_ste_qat_finetune`:
1. **Removed teacher KD (`loss_kd`)**: v2.4.0 used `0.5 * loss_sup + 0.5 * loss_kd` with aligned per-window `EXP-05b` logits (`T = 2.0`, unweighted soft BCE); v2.6.0 dropped `loss_kd` completely.
2. **Added arbitrary input noise**: v2.6.0 added `torch.empty_like(xt).uniform_(-0.02, 0.02)` not present in v2.4.0.
3. **Removed validation-AP checkpoint selection**: v2.6.0 unconditionally exported the final epoch (epoch 8).

*Governance:* Per `configs/training/v2_7_0_phase9_2_relu6_ptq/authorization.yaml`, KD-guided QAT is **NOT** executed in v2.7.0 without separate explicit owner authorization.

---

## 4. Zero-Epoch ReLU6 PTQ & Actual-Model TFLM Validation (In Progress)

- **Authorization:** `configs/training/v2_7_0_phase9_2_relu6_ptq/authorization.yaml` (`gradient_updates_allowed: false`, `qat_authorized: false`, `locked_test_access_authorized: false`, `owner_approved: false` for hardware).
- **Script:** `scripts/run_v270_phase9_2_relu6_ptq_kaggle.py` (verifies exact parameter SHA-256 before/after `Hardsigmoid → ReLU6(x+3)/6`, checks FP32 equivalence on deterministic inputs and real development windows, evaluates both variable-`N_w` NumPy MIL head and actual exported 6-window INT8 MIL head FlatBuffer, and executes fold-0 `[1, 128, 301, 3]` + `[1, 6, 1280]` through pinned `tflite-micro` `0afb6241` inside Kaggle).
- **Private Kaggle Kernel:** https://www.kaggle.com/code/estifanoskebede/biocase-v2-7-0-phase-9-2-relu6-ptq (v1, commit `dd72fb4`, status **`QUEUED`** at PR creation time — metrics will be appended strictly after verified completion).

---

## 5. Single-Model ESP32-S3-DevKitC-1 N8R8 Resource Assessment

| Evidence Layer | Status | Details |
|---|---|---|
| Synthetic-model CI (`[1,32,32,3]` + `[1,6,16]`) | **VERIFIED ON HOST** | `0` LSB diff, `0.0` dequant diff, `15,152` B encoder arena / `2,320` B head arena (CI run `52529221772`) |
| Actual MobileNetV3-Large (`[1,128,301,3]` + `[1,6,1280]`) | **PENDING KAGGLE v2.7.0** | Prior v2.6.0 FlatBuffers: `4,743,648` B encoder (8 TFLM ops) + `174,584` B MIL head (6 TFLM ops) = **`4,918,232` B (`4.69 MB`)**, `0` float tensors, `0` `RELU_0_TO_1` |
| Flash headroom on 8 MB N8R8 | **ESTIMATE ONLY** | `4.69 MB` model leaves `~3.31 MB` gross for bootloader, partition table, NVS, ESP-IDF + TFLM + audio frontend (tight without OTA; dual-OTA would NOT fit 8 MB) |
| Six-window embedding buffer | **EXACT** | `6 × 1280 × 1 B` = `7,680` B (INT8) |
| Physical ESP32-S3 arena, PSRAM, latency, power | **UNMEASURED** | No board purchased; `hardware_decision.owner_approved` remains `false` |

### Remaining Blockers / Next Steps
1. Collect and audit completed Kaggle v2.7.0 `phase9_2_relu6_ptq_report.json` (zero-epoch ReLU6 PTQ nested OOF metrics + actual fold-0 `[1, 128, 301, 3]` TFLM arena/parity).
2. If zero-epoch ReLU6 PTQ still falls short of `Macro-F1_nested >= 0.90`, request separate owner authorization for **KD-guided QAT** (preserving `EXP-05b` per-window soft logits, zero uniform input noise, validation-AP checkpoint selection).
3. Hardware purchase & on-device profiling on `ESP32-S3-DevKitC-1 N8R8` + `PUI Audio DMM-4026-B-I2S-R` before setting `hardware_decision.owner_approved: true`.
