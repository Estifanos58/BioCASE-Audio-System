# BioCASE v2.9.0 — Native TensorFlow/Keras SE-Free ReLU6 BioCASENet & Full-Model QAT

**Branch / PR:** `feat/v290-biocasenet-keras-qat` — https://github.com/Estifanos58/BioCASE-Audio-System/pull/49  
**Status:** **OPEN — FAIL-CLOSED CI GATES EXPOSED TWO REAL BLOCKERS BEFORE KAGGLE TRAINING**  
**Governance:** `kd_used: false`, `frozen_teacher_used: false`, `fold_excluded_teacher_started: false`, `locked_test_used: false`, `hardware_decision.owner_approved: false`, overlay v2.1.0 SHA-256 `add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`.

---

## 1. Existing Kaggle Execution Setup Verified

- **Authenticated CLI located:** `D:\Thesis\.kaggle-venv\Scripts\kaggle.exe` (no credentials printed or exposed).
- **Private dataset & previous kernels confirmed:** `estifanoskebede/biocase-dataset-v1-private` and all prior v2.9.0 kernels (`biocase-v2-9-0-smoke-test`, `biocase-v2-9-0-e1-no-kd-headline`, `biocase-v2-9-0-e1-frozen-kd-second-order-leak`, `biocase-v2-9-0-e3-mbv3-small-quant-friendly`, `biocase-v2-9-0-e1-zero-training-diagnostics`).
- **Training NOT launched yet** because the full-size pre-training export/parity gates in CI (`tflm-host` run `52998284533`) **genuinely failed** and were not weakened.

---

## 2. Live Fail-Closed CI Gate Results (`1d608eb`, Run `52998284533`, Pinned TFLM `0afb6241`)

`tools/tflm_host_validator/verify_biocasenet_qat_tflm.py` now **exits nonzero (`sys.exit(1)`)** whenever any gate fails: `float_tensor_count > 0`, forbidden ops (`RELU_0_TO_1`, `HARD_SWISH`, `MUL`), I/O scale drift, intermediate layer scale drift, or `max_abs_lsb > 1`.

| Metric (full-size `[1, 128, 301, 3]` synthetic export) | `biocasenet_std_stem` `(1,2)` | `biocasenet_2x2_stem` `(2,2)` |
|---|---:|---:|
| INT8 Model Size | `904,968 B` (`0.863 MB`) | `904,968 B` (`0.863 MB`) |
| Folded Params | `719,715` | `719,715` |
| Total MACs | `350.96 MMACs` | **`175.48 MMACs` (-50%)** |
| **Pinned TFLM Arena (`arena_used_bytes`)** | `1,911,520 B` (`1.82 MB`) | **`983,776 B` (`0.94 MB`, -48.5%)** |
| **Host Mean Latency (x86-64, not ESP32)** | `840.52 ms` | **`415.18 ms` (-50.6%)** |
| Float Tensors / `INT32` Biases | `0` / `30` | `0` / `30` |
| `RELU_0_TO_1` / `HARD_SWISH` / `MUL` | `false` / `false` / `false` | `false` / `false` / `false` |
| `input_scale_ratio` / `output_scale_ratio` | `1.0` / `0.39646` | `1.0` / `0.39216` |
| `io_scales_survived` | **`false`** | **`false`** |
| **Topological Intermediate Scales Survived** | **`28 / 32`** (`all_survived: false`) | **`27 / 32`** (`all_survived: false`) |
| Drifted Layers | `b7_dw_fq`, `b7_proj_fq`, `gap_fq`, `logits_fq` | `b7_exp_fq`, `b7_dw_fq`, `b7_proj_fq`, `gap_fq`, `logits_fq` |
| Max Scale Ratio Err / Max ZP Err | `0.60784` / `85` | `0.60784` / `85` |
| Parity vs `BUILTIN_WITHOUT_DEFAULT_DELEGATES` | **`max = 5 LSB`**, mean `1.3333` (**FAIL**) | **`max = 4 LSB`**, mean `1.5000` (**FAIL**) |
| **Parity vs `BUILTIN_REF` (scalar reference!)** | **`max = 3 LSB`**, mean `1.3333` (**FAIL**) | **`max = 7 LSB`**, mean `2.2500` (**FAIL**) |
| `input_mutated_by_invoke` | `true` | `true` |
| **CI Exit Status** | **FAIL (nonzero)** | **FAIL (nonzero)** |

---

## 3. Root-Cause Findings for Both Remaining Blockers

1. **Scale survival (`28/32` on `bcn_std`, `27/32` on `bcn_2x2`):**
   - `TFLiteConverter.from_keras_model` with `TFLITE_BUILTINS_INT8` **requires** a `representative_dataset` (calling without it raises `ValueError: For full integer quantization, a representative_dataset must be specified.`).
   - All `27–28` early/middle layers (`stem`, `b0`–`b6`, `head_conv`) survived exactly (`input_scale_ratio: 1.0`).
   - Only the **deepest 4–5 layers** (`b7_*`, `gap_fq`, `logits_fq`) drifted because 4 untrained random-weight forward passes produce vanishing deep-layer activations that hit narrow calibration bounds during `representative_dataset` conversion (shifting `output_scale_ratio` to `0.39` and `max_zp_err` to `85`).
   - Note: Real trained models have non-degenerate activations across all layers, so real post-training intermediate scale survival will be directly audited by `intermediate_scale_audit` on every fold export.

2. **TFLite vs Pinned TFLM (`0afb6241`) Parity (`3–7 LSB` > `1 LSB`):**
   - Testing **`tf.lite.experimental.OpResolverType.BUILTIN_REF`** (TFLite's scalar reference kernels) directly disproved the hypothesis that divergence comes purely from x86-64 `ruy` optimization:
     - `bcn_std`: `max_abs_lsb = 5` (`BUILTIN_WITHOUT_DEFAULT_DELEGATES`) vs **`3`** (`BUILTIN_REF`).
     - `bcn_2x2`: `max_abs_lsb = 4` (`BUILTIN_WITHOUT_DEFAULT_DELEGATES`) vs **`7`** (`BUILTIN_REF`).
   - Over **26** sequential `CONV_2D`/`DEPTHWISE_CONV_2D` layers, small 1-LSB rounding differences between Python TF 2.21's kernels and pinned TFLM `0afb6241` compound to `3–7 LSB` (`~4–7×` lower than `MobileNetV3-Large`'s `17–28 LSB`, but still **failing** the strict `max_abs_lsb <= 1` gate).

---

## 4. Decision Needed Before Launching 3-Seed Kaggle Training

Per instructions, **the `1 LSB` gate was NOT weakened** and **Kaggle training was NOT launched** while the pre-training `tflm-host` CI gate is RED. To proceed with the 3-seed `BioCASENet` Kaggle run (`run_v290_biocasenet_keras_qat_kaggle.py`), please confirm one of:

1. **Use TFLM `0afb6241` as the canonical evaluation runtime** (compute INT8 OOF predictions, Macro AP, and nested Macro F1 directly with pinned TFLM, eliminating TFLite-vs-TFLM host mismatch while keeping the strict `1 LSB` check reported honestly), **OR**
2. **Pin/align TFLM commit** to match the deployed TensorFlow/LiteRT version and re-run the `1 LSB` parity gate before launching training, **OR**
3. **Authorize proceeding with the 3-seed `BioCASENet` Kaggle run** while keeping `parity_lte_1lsb: false` recorded as an open deployment blocker pending ESP32-S3 hardware validation.

PR **#49** remains **OPEN** (not merged).
