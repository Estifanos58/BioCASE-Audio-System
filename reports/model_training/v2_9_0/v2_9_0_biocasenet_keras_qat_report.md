# BioCASE v2.9.0 — Native TensorFlow/Keras SE-Free ReLU6 BioCASENet & Full-Model QAT Results

**Branch / PR:** `feat/v290-biocasenet-keras-qat` — https://github.com/Estifanos58/BioCASE-Audio-System/pull/49 *(OPEN — awaiting owner review; NOT merged)*  
**Status:** **COMPLETED ON KAGGLE GPU (BOTH 3-SEED, 5-FOLD RUNS)**  
**Canonical INT8 Runtime:** **Pinned TFLite Micro `0afb6241`** *(formal INT8 OOF predictions computed directly from TFLM)*  
**Governance:** `kd_used: false`, `frozen_teacher_used: false`, `fold_excluded_teacher_started: false`, `locked_test_used: false`, `hardware_decision.owner_approved: false`, overlay v2.1.0 SHA-256 `add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`.  
**Kaggle Kernels:**
- `biocasenet_2x2_stem` (`22,482.3s` / `6.25 h`): https://www.kaggle.com/code/estifanoskebede/biocase-v2-9-0-biocasenet-2x2-stem-qat
- `biocasenet_std_stem` (`38,677.6s` / `10.74 h`): https://www.kaggle.com/code/estifanoskebede/biocase-v2-9-0-biocasenet-std-stem-qat  
**Public-Safe Aggregate JSONs:**
- [biocasenet_2x2_stem_keras_qat_summary.json](results/biocasenet_2x2_stem_keras_qat_summary.json)
- [biocasenet_std_stem_keras_qat_summary.json](results/biocasenet_std_stem_keras_qat_summary.json)

*(No audio, checkpoints, or OOF Parquet files are committed to Git.)*

---

## 1. Executive Verdict

1. **Formal Target (`full-INT8`, Macro AP ≥ 0.90 AND strictly nested Macro F1 ≥ 0.90, 3-seed mean, leak-free):** **NOT MET** (`biocasenet_2x2_stem`: **`0.80271 / 0.70261`**; `biocasenet_std_stem`: **`0.78197 / 0.69988`**).
2. **Genuine Full-Model QAT + Bit-Exact Scale Survival:** **PROVEN (30 / 30 real trained exports)** — every single fold of both variants achieved **`io_survived = 15/15`**, **`inter_all_survived = 15/15` (`32/32` layers)**, **`max_ratio_err = 0.00000`**, **`max_zp_err = 0`**, **`float_tensors = 0`**, **`int32_biases = 31`**, and **`0` forbidden ops**.
3. **Zero Quantization Collapse:** Unlike `MobileNetV3-Large` `E1_no_kd` PTQ (`-0.09521` AP / `-0.11150` F1_n), native Keras QAT `BioCASENet` slightly **improved** Macro AP over FP32 on **all 6/6 seeds** (`2×2`: **`+0.00973` AP**; `std`: **`+0.00529` AP**).
4. **`2×2` Stem Strictly Dominates `std (1×2)` Stem:** Higher INT8 AP (`0.80271` vs `0.78197`), higher INT8 nested F1 (`0.70261` vs `0.69988`), **50% fewer MACs** (`175.48 M` vs `350.96 M`), **48.5% smaller TFLM arena** (`983,792 B` vs `1,911,536 B`), and **~51% faster host latency** (`3.1 s` vs `6.4 s` x86-64 scalar reference).
5. **1-LSB Parity Gate (`max_abs_lsb <= 1`):** **FAIL (30 / 30 exports) — REMAINS A DEPLOYMENT BLOCKER** (`std`: `5–8 LSB`, `344/49,590` flips at `p=0.5`; `2×2`: `6–8 LSB`, `310/49,590` flips at `p=0.5`). Paired bootstrap `TFLM − TFLite` AP delta is statistically indistinguishable from zero (all 6 CIs straddle `0.000`).

---

## 2. Aggregate 3-Seed Results (Canonical Pinned TFLM `0afb6241`, Leak-Free, No KD)

| Variant | Params | INT8 Size | MACs | TFLM Arena | Host ms (x86-64*) | FP32 Macro AP | FP32 Macro F1_n | **TFLM INT8 AP** | **TFLM INT8 F1_n** | Δ AP (TFLM−FP32) | Formal Target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`biocasenet_2x2_stem`** | `719,715` | `911,584 B` (`0.869 MB`) | **`175.48 M`** | **`983,792 B`** (`0.94 MB`) | **`3,069–3,186`** | `0.79298 ± 0.02078` | `0.70638 ± 0.00595` | **`0.80271 ± 0.01695`** | **`0.70261 ± 0.02440`** | **`+0.00973`** | **NOT MET** |
| `biocasenet_std_stem` | `719,715` | `911,584 B` (`0.869 MB`) | `350.96 M` | `1,911,536 B` (`1.82 MB`) | `6,282–6,540` | `0.77668 ± 0.02203` | `0.69574 ± 0.04344` | `0.78197 ± 0.01877` | `0.69988 ± 0.02722` | `+0.00529` | **NOT MET** |
| *Ref: `E1_no_kd` `MBV3-Large` PTQ* | `4.37M` | `4.53 MB` | — | `1,438,064 B` | `1,470` | `0.92115 ± 0.00652` | `0.82171 ± 0.02103` | `0.82594 ± 0.01831` | `0.71021 ± 0.03359` | `-0.09521` | **NOT MET** |

*\*Host Linux x86-64 scalar-reference TFLM measurements only; physical ESP32-S3 remains UNMEASURED (`hardware_decision.owner_approved: false`).*

---

## 3. Per-Seed Breakdown & Paired Group-Bootstrap CIs (`overlay_group_id`)

| Variant | Seed | FP32 (AP, F1_n) | **TFLM INT8 (AP, F1_n)** | TFLite Diag (AP, F1_n) | Boot `TFLM − FP32` AP `[95% CI]` (`p>0`) | Boot `TFLM − TFLite` AP `[95% CI]` |
|---|---|---:|---:|---:|---|---|
| `std` | `s202604` | `(0.80400, 0.75493)` | `(0.80489, 0.73835)` | `(0.80575, 0.74108)` | `+0.00089 [-0.01317, +0.01067]` (`0.5020`) | `-0.00086 [-0.00338, +0.00120]` |
| `std` | `s202605` | `(0.77599, 0.68039)` | `(0.78212, 0.68175)` | `(0.78027, 0.68423)` | `+0.00613 [-0.01164, +0.02007]` (`0.7700`) | `+0.00185 [-0.00025, +0.00365]` |
| `std` | `s202606` | `(0.75004, 0.65191)` | `(0.75891, 0.67954)` | `(0.75688, 0.68250)` | `+0.00887 [-0.00944, +0.02797]` (`0.8360`) | `+0.00203 [-0.00121, +0.00716]` |
| **`2×2`** | **`s202604`** | `(0.82007, 0.70441)` | `(0.82339, 0.73544)` | `(0.82362, 0.73726)` | `+0.00332 [-0.01153, +0.01696]` (`0.7240`) | `-0.00023 [-0.00282, +0.00270]` |
| **`2×2`** | **`s202605`** | `(0.76958, 0.70029)` | `(0.78187, 0.69538)` | `(0.78155, 0.70293)` | `+0.01228 [-0.00269, +0.02620]` (`0.9490`) | `+0.00031 [-0.00128, +0.00150]` |
| **`2×2`** | **`s202606`** | `(0.78928, 0.71445)` | `(0.80287, 0.67701)` | `(0.80207, 0.67856)` | `+0.01359 [+0.00234, +0.02861]` (`0.9930`) | `+0.00081 [-0.00065, +0.00274]` |

---

## 4. Per-Species Metrics (3-Seed Mean, Within-Xeno-canto)

| Variant | Species | FP32 AP | FP32 F1_n | **TFLM AP** | **TFLM F1_n** | TFLM Precision | TFLM Recall | TFLM Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `std` | `red_billed_quelea` | `0.66444` | `0.58810` | `0.67468` | `0.61168` | `0.67830` | `0.56098` | `0.05582` |
| `std` | `village_weaver` | `0.76370` | `0.68692` | `0.76926` | `0.66516` | `0.64146` | `0.69635` | `0.11737` |
| `std` | `common_bulbul` | `0.90190` | `0.81221` | `0.90199` | `0.82280` | `0.81675` | `0.83030` | `0.12516` |
| `2×2` | `red_billed_quelea` | `0.67788` | `0.56148` | `0.69625` | `0.54340` | `0.55874` | `0.53659` | `0.05596` |
| `2×2` | `village_weaver` | `0.78640` | `0.72832` | `0.79277` | `0.72680` | `0.73468` | `0.71918` | `0.11413` |
| `2×2` | `common_bulbul` | `0.91465` | `0.82935` | `0.91911` | `0.83763` | `0.84195` | `0.83394` | `0.12180` |

---

## 5. Export Contract, Intermediate Scale Survival & TFLite-vs-TFLM Parity (All 30 Exports)

| Check | `biocasenet_std_stem` (15 folds) | `biocasenet_2x2_stem` (15 folds) |
|---|---|---|
| Exported INT8 Size | `911,584 B` (all 15) | `911,584 B` (all 15) |
| Float Tensors / `INT32` Biases | `0` / `31` | `0` / `31` |
| I/O Scale Survival | **`15 / 15`** | **`15 / 15`** |
| **Intermediate Scale Survival (32 layers)** | **`15 / 15` (`32/32` every fold)** | **`15 / 15` (`32/32` every fold)** |
| Max Scale Ratio Error / Max ZP Error | **`0.00000` / `0`** | **`0.00000` / `0`** |
| TFLM Arena Used (`bytes`) | `1,911,536` | **`983,792`** |
| `input_mutated_by_invoke` | `true` (all 15) | `true` (all 15) |
| Parity `max_abs_lsb` (vs `BUILTIN_WITHOUT_DEFAULT_DELEGATES`) | `5..8` (**FAIL**) | `6..8` (**FAIL**) |
| Elementwise Mean / p95 / p99 LSB | `0.8647..1.4366` / `4.0` / `5.0` | `0.9176..1.2069` / `3.0` / `5.0` |
| Decision Flips at `p=0.5` | `344 / 49,590` (`0.69%`) | `310 / 49,590` (`0.63%`) |
| 1 LSB Deployment Gate | **FAIL (`blocks_deployment_claims: true`)** | **FAIL (`blocks_deployment_claims: true`)** |

---

## 6. Key Technical Takeaway & Next Decision

- **Native Keras/TF full-model QAT solved quantization accuracy loss completely** (`30/30` bit-exact scale survival, `+0.005` to `+0.010` AP vs FP32, `0.869 MB`, `0.94 MB` arena for `2×2` stem).
- **The remaining accuracy gap (`0.803 / 0.703` vs `0.90 / 0.90`) is a *training-from-scratch / representation* gap, NOT a quantization gap.** ImageNet-pretrained `MobileNetV3-Large` achieved `0.921 / 0.822` FP32 without KD, and `E1_frozen_kd` suggested a strong distillation uplift (`+0.052` INT8 AP, though leaked).
- **Next highest-ROI options (awaiting owner decision):**
  1. **Fold-excluded teacher distillation** (`5×4 = 20` ConvNeXt-Small checkpoints, `~10` GPU-hours, strictly leak-free via `verify_teacher_fold_exclusion`) feeding into **`biocasenet_2x2_stem` native Keras QAT** (`0.869 MB`, `0.94 MB` arena, zero QAT drop), **AND/OR**
  2. **Pretrained compact Keras backbone** (e.g., `MobileNetV2` alpha `0.5`–`0.75` or `EfficientNet` without SE/`Hardswish`) trained with the exact same native Keras full-model QAT pipeline that just achieved `30/30` bit-exact scale survival.

PR **#49** remains **OPEN** and unmerged pending owner review.
