# BioCASE v2.6.0 Phase 9.1 — TFLM Operator Fix, STE-QAT, MobileNetV2 Fallback & Single-Model Report

**Status:** COMPLETED ON KAGGLE GPU (commit `3b2ff4c`, PR #38)  
**Kaggle Kernel:** https://www.kaggle.com/code/estifanoskebede/biocase-v2-6-0-phase-9-1-qat-and-fallback  
**Output Archive (Kaggle / local, not committed):** `biocase_v260_phase9_qat_results.tar.gz` (`53,082,339` bytes, SHA-256 `2c56831fc95c003df27f357d2c08b783cb183d93790a53bcb05ce5c8c65b5910`)  
**Governance:** Zero locked-test access, zero modification of v2.2.0 teacher or v2.4.0 FP32 checkpoints, `hardware_decision.owner_approved: false`.

---

## 1. Operator Compatibility Fix — `RELU_0_TO_1` 100% ELIMINATED

Replacing `nn.Hardsigmoid` / `timm` `HardSigmoid` with `ReLU6(x + 3) / 6` (numerically verified `< 1e-6` diff in `tests/test_v260_phase9_qat.py`) completely eliminated the unsupported `RELU_0_TO_1` operator across **all 5 folds** and the **single final deployment model**:

| Model | Encoder Bytes | Encoder Ops (0 float tensors) | MIL Head Bytes | MIL Head Ops (0 float tensors) | `RELU_0_TO_1` | Total 1-Model Size |
|---|---:|---|---:|---|---|---:|
| v2.5.0 `V240-08` PTQ (prior) | `4,743,104` | 9 ops (incl. `RELU_0_TO_1`) | `174,584` | 6 ops (`FULLY_CONNECTED`, `MUL`, `RESHAPE`, `SOFTMAX`, `SUM`, `TANH`) | **YES (blocked)** | `4,917,688` B |
| **`mbv3_large_relu6_qat`** | `4,743,648` | **8 ops**: `ADD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `HARD_SWISH`, `MEAN`, `MUL`, `PAD`, `RESHAPE` | `174,584` | 6 ops (same) | **NO ✅** | **`4,918,232` B (`4.69 MB`)** |
| **`mbv2_100_qat_fallback`** | **`2,702,664`** | **6 ops**: `ADD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `MEAN`, `PAD`, `RESHAPE` | `174,584` | 6 ops (same) | **NO ✅** | **`2,877,248` B (`2.74 MB`)** |
| **`final_single_deploy_mbv3_large`** | `4,743,648` | **8 ops** (same as above) | `174,584` | 6 ops (same) | **NO ✅** | **`4,918,232` B (`4.69 MB`)** |

---

## 2. Full-INT8 Accuracy Comparison (Leak-Free Nested OOF)

| Candidate | Size (1 model) | FP32 AP / F1_n / AUC | **INT8 AP** | **INT8 F1_nested** | **INT8 AUC** | RW Recall (Q / W / B) | ESC-50 FP / 295 | Target (≥0.90 / ≥0.90) |
|---|---:|---|---:|---:|---:|---|---|---|
| v2.4.0 `V240-08` FP32 (ref.) | `17.7 MB` | `0.96563` / `0.91762` / `0.99044` | — | — | — | `0.925 / 0.888 / 0.924` | `(0, 0, 0)` | Ref. PASS |
| **v2.5.0 `V240-08` PTQ** | `4.69 MB` | — | **`0.94499`** | **`0.88455`** | `0.98125` | **`0.958 / 0.933 / 0.919`** | **`(0, 0, 0)`** | AP PASS, F1 `-0.015` |
| v2.6.0 `mbv3_large_relu6_qat` | `4.69 MB` | `0.96095` / `0.87492` / `0.98470` | **`0.93209`** | `0.86927` | `0.97299` | **`0.958`** / `0.920` / `0.921` | **`(0, 0, 0)`** | AP PASS, F1 `-0.031` |
| v2.6.0 `mbv2_100_qat_fallback` | **`2.74 MB`** | `0.94368` / `0.86548` / `0.98359` | **`0.93766`** | `0.86075` | **`0.98268`** | `0.861 / 0.934 / 0.905` | `(0, 0, 1)` | AP PASS, F1 `-0.039` |

### Per-Species INT8 Breakdown (v2.6.0)

- **`mbv3_large_relu6_qat`** (`thrs = Q:0.315, W:0.365, B:0.435`):
  - Red-billed Quelea: `AP=0.88097`, `F1_n=0.83951` (`P=0.850, R=0.829`), `Brier=0.0330`
  - Village Weaver: `AP=0.94571`, `F1_n=0.87500` (`P=0.887, R=0.863`), `Brier=0.0593`
  - Common Bulbul: `AP=0.96958`, `F1_n=0.89331` (`P=0.888, R=0.898`), `Brier=0.0751`
- **`mbv2_100_qat_fallback`** (`thrs = Q:0.535, W:0.503, B:0.530` — **only `-0.006` AP / `-0.005` F1 drop from FP32!**):
  - Red-billed Quelea: `AP=0.89277`, `F1_n=0.78049` (`P=0.780, R=0.780`), `Brier=0.0338`
  - Village Weaver: `AP=0.94336`, `F1_n=0.87413` (`P=0.893, R=0.856`), `Brier=0.0646`
  - Common Bulbul: `AP=0.97686`, `F1_n=0.92764` (`P=0.947, R=0.909`), `Brier=0.0768`

### Why 8-Epoch STE-QAT Without KD Slightly Underperformed 0-Epoch PTQ
Notice `mbv3_large_relu6_qat`'s own **FP32** score dropped from `0.91762` → `0.87492` F1_nested **before** quantization (`uniform(-0.02, 0.02)` input noise + supervised focal loss without teacher KD drifted away from `EXP-05b`'s calibrated soft targets). Meanwhile, **`V240-08` 0-epoch PTQ** already retains **`0.94499` AP / `0.88455` F1_nested**.

---

## 3. Single-Model Final Deployment Candidate (Dev Train Only — Not OOF Evidence)

- **Artifact directory (Kaggle archive):** `final_single_deploy_mbv3_large/`
- **FP32 checkpoint SHA-256:** `70454347ef1cbc1194eed485c53f345512cd954fb53a7314615e8536e482405b`
- **INT8 encoder SHA-256:** `0acb6db73cae3d7950eb7a6e82d0b3142fcbf267ae8b84541cf088318c8e624b` (`4,743,648` B, 8 TFLM ops, `0` floats)
- **INT8 MIL head SHA-256:** `021231c64d56793d10cee6cc01f5f57d5a7fe5c4fb703120c31f45477cb1c30b` (`174,584` B, 6 TFLM ops, `0` floats)
- **Total size:** `4,918,232` B (**`4.69 MB`**, fits inside `8 MB` ESP32-S3-DevKitC-1 N8R8 flash).

---

## 4. Honest Deployment-Feasibility Verdict

**Operator compatibility: SOLVED (`VERIFIED` — zero `RELU_0_TO_1`, zero float fallback, exact two-subgraph TFLM CI execution).**  
**INT8 accuracy gate (`Macro-AP ≥ 0.90` AND `Macro-F1_nested ≥ 0.90`): AP PASSED (`0.932–0.945`), F1 NOT YET MET (`0.869–0.885` vs `0.90` target).**  
**Physical ESP32-S3 N8R8 measurements (arena, latency, PSRAM, power): UNMEASURED (no board purchased yet).**

### Exact Next Technical Step to Clear INT8 `Macro-F1 ≥ 0.90`
Run **0-epoch `ReLU6(x+3)/6` PTQ** (preserving exact v2.4.0 weights with zero drift!) plus **KD-guided QAT** (preserving the teacher's `EXP-05b` soft targets without uniform input noise), which keeps FP32 `F1_nested ≥ 0.918` while eliminating `RELU_0_TO_1`.
