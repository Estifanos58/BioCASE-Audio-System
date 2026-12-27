# BioCASE v2.3.0 — Phase 6, 7 & 8 DS-CNN Student Benchmark Report

**Status:** COMPLETED ON KAGGLE GPU (PR #28, branch `feat/v230-phase6-7-8-student-training`)  
**Scope:** Owner-authorized Phase 6 teacher selection, Phase 7 nested OOF teacher generation, and Phase 8 direct-versus-distilled DS-CNN student training benchmarking **16 kHz vs 32 kHz** canonical WAV input.  
**Hardware Target Status:** Provisional (`ESP32-S3-DevKitC-1 N8R8` + `PUI Audio DMM-4026-B-I2S-R`), NOT purchased, NOT physically validated, `hardware_decision.owner_approved: false`.  
**Quantization / Pruning / Phase 9 Export:** NOT started (unauthorized pending further student improvement and separate owner approval).

---

## 1. Execution & Reproducibility Summary

| Item | Value |
|---|---|
| Kaggle Kernel | https://www.kaggle.com/code/estifanoskebede/biocase-v2-3-0-phase-6-7-8-student-benchmark |
| Kernel Status | `KernelWorkerStatus.COMPLETE` (v2) |
| Source Commit | `d216ef6f2ba0383ced047074b6b1de0c9396274f` |
| Compute | Tesla T4 GPU (`1,702s` / 28.4 min) |
| Results Archive (local, not committed) | `D:\Thesis\BioCASE-Kaggle-Results\v230_student_v2\biocase_v230_student_results.tar.gz` |
| Archive Size | `1,840,162` bytes |
| Archive SHA-256 | `17404560043d8aa95b2c5ef87dc88aaa7ad271d5a5c421a41727a7bf97eb6cda` |
| Development Records | `4,363` (`esc_train=487`, `esc_eval=295`, **`locked_test=0`**) |
| Student Architecture | DS-CNN (`width=48`, `num_blocks=3`, **`19,539` params**, `96,353` B FP32 `.pt` checkpoint) |
| Training Matrix | 4 experiments × 5 grouped folds × 2 seeds (`202604`, `202605`) = **40 fits**, 30 epochs/fit |
| Authorization File | `configs/training/v2_3_0_student/training_authorization.yaml` |
| Hardware Target File | `configs/training/v2_3_0_student/hardware_target_provisional.yaml` |

Private audio, `.pt` checkpoints, and `.parquet` OOF tables are kept outside public GitHub. Only non-private metadata JSONs are committed in this directory:
- `phase6_teacher_freeze.json`
- `phase7_nested_oof_audit.json`
- `student_leaderboard.json`

---

## 2. Phase 6 & Phase 7 Teacher Provenance

### Phase 6 — Frozen Teacher Selection
- **Experiment ID:** `EXP-05b_convnext_small_fp32_esc50_hn` (frozen v2.2.0 champion)
- **Precision:** `FP32`
- **Selection basis:** `development_cv_only` (`locked_test_used: false`)
- **Dev CV metrics:** Macro-AP `0.96853`, Macro-F1 `0.91545`
- **Verified teacher checkpoint SHA-256s:**
  - `model_s202604_f0_fp32.pt`: `3b1546125ce21ead696f96b897436eadbb5d7a7fbf9d166f3090db237f3f5699`
  - `model_s202604_f1_fp32.pt`: `d46b469a62fea241a6ceabdae5329105b80a573eaafcf8b37f6ee3f8ecbec286`
  - `model_s202604_f2_fp32.pt`: `191140105a138ff36ccfc8c802e6240d6424c76bbd932e56571de0695475db43`
  - `model_s202604_f3_fp32.pt`: `02e135f09a539d6b50169cb545dc60c761febffc82906321b741b6775ca4144f`
  - `model_s202604_f4_fp32.pt`: `3596739f0150baf8795da18694ca80f36dec9a75325e6be1e18bbd580550a44e`

### Phase 7 — Nested OOF Teacher Targets
- **Total records:** `1,491` (`1,004` Xeno-canto OOF + `487` ESC-50 train hard negatives)
- **Locked-test records:** **`0`**
- **OOF parquet SHA-256 (local archive):** `1beffb7b344e5922daf6888c44f40c4e7338cd0fdafdce3f575800c41564d94e`

---

## 3. Phase 8 Student Leaderboard (2×2 Direct vs Distilled × 16 kHz vs 32 kHz)

| Experiment | SR | `f_max` | Input Shape | KD | Prep FP | XC Macro-AP | XC Macro-F1 | XC ROC-AUC | Runtime (s) |
|---|---:|---:|---|---|---|---|---:|---:|---:|
| **`EXP-S_16k_distilled`** | 16 kHz | 7.5 kHz | `[40, 72]` | yes (`w=0.5, T=2.0`) | `8d09c70974e8917f` | **0.42882** | **0.46744** | **0.79653** | 109.0 |
| `EXP-S_16k_direct` | 16 kHz | 7.5 kHz | `[40, 72]` | no | `8d09c70974e8917f` | 0.41891 | 0.45058 | 0.77604 | 97.3 |
| `EXP-S_32k_distilled` | 32 kHz | 14.0 kHz | `[40, 147]` | yes (`w=0.5, T=2.0`) | `3a3fc6736d060741` | 0.39427 | 0.44659 | 0.78827 | 207.5 |
| `EXP-S_32k_direct` | 32 kHz | 14.0 kHz | `[40, 147]` | no | `3a3fc6736d060741` | 0.34465 | 0.42245 | 0.75583 | 193.5 |

### Per-Species Breakdown (Within-XC OOF & Rwandan Cross-Source Recall)

| Experiment | Species | AP | ROC-AUC | F1 | Precision | Recall | XC OOF Thr | Brier | RW Recall @ XC Thr |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-S_16k_distilled` | Red-billed Quelea | 0.20664 | 0.78733 | 0.27545 | 0.18254 | 0.56098 | 0.520 | 0.10404 | **0.40114** |
| `EXP-S_16k_distilled` | Village Weaver | 0.34912 | 0.76652 | 0.44762 | 0.34307 | 0.64384 | 0.585 | 0.20518 | **0.80000** |
| `EXP-S_16k_distilled` | Common Bulbul | **0.73071** | **0.83575** | **0.67925** | **0.70588** | 0.65455 | 0.655 | 0.19071 | 0.46774 |
| `EXP-S_16k_direct` | Red-billed Quelea | 0.18279 | 0.74508 | 0.28571 | 0.34483 | 0.24390 | 0.855 | 0.13430 | 0.00760 |
| `EXP-S_16k_direct` | Village Weaver | 0.37937 | 0.76259 | 0.43646 | 0.36574 | 0.54110 | 0.710 | 0.23375 | 0.66519 |
| `EXP-S_16k_direct` | Common Bulbul | 0.69457 | 0.82046 | 0.62957 | 0.55932 | 0.72000 | 0.610 | 0.19941 | 0.46129 |
| `EXP-S_32k_distilled` | Red-billed Quelea | 0.12497 | 0.76828 | 0.25000 | 0.18987 | 0.36585 | 0.615 | 0.11172 | 0.03897 |
| `EXP-S_32k_distilled` | Village Weaver | **0.41625** | **0.78738** | **0.48725** | **0.41546** | 0.58904 | 0.620 | 0.18127 | 0.64088 |
| `EXP-S_32k_distilled` | Common Bulbul | 0.64159 | 0.80914 | 0.60252 | 0.53203 | 0.69455 | 0.555 | 0.18942 | **0.54032** |
| `EXP-S_32k_direct` | Red-billed Quelea | 0.11665 | 0.74885 | 0.23301 | 0.19355 | 0.29268 | 0.750 | 0.14950 | 0.02186 |
| `EXP-S_32k_direct` | Village Weaver | 0.36667 | 0.75337 | 0.45953 | 0.37131 | 0.60274 | 0.675 | 0.22898 | 0.67403 |
| `EXP-S_32k_direct` | Common Bulbul | 0.55064 | 0.76527 | 0.57480 | 0.44969 | 0.79636 | 0.560 | 0.23151 | 0.52742 |

### Held-Out ESC-50 Background Rejection (`n = 295` untouched recordings)

| Experiment | Quelea FP / FPR / FP/hr | Weaver FP / FPR / FP/hr | Bulbul FP / FPR / FP/hr |
|---|---|---|---|
| `EXP-S_16k_distilled` | `1` / `0.00339` / `2.44` | `5` / `0.01695` / `12.20` | `3` / `0.01017` / `7.32` |
| `EXP-S_16k_direct` | `0` / `0.00000` / `0.00` | `4` / `0.01356` / `9.76` | `6` / `0.02034` / `14.64` |
| `EXP-S_32k_distilled` | `1` / `0.00339` / `2.44` | `4` / `0.01356` / `9.76` | `5` / `0.01695` / `12.20` |
| `EXP-S_32k_direct` | `0` / `0.00000` / `0.00` | `7` / `0.02373` / `17.08` | `12` / `0.04068` / `29.29` |

---

## 4. Key Scientific Findings

1. **Knowledge distillation consistently outperformed direct supervision** at both sample rates:
   - At **16 kHz**: `+0.00991` Macro-AP (`0.41891` → `0.42882`), `+0.01686` Macro-F1 (`0.45058` → `0.46744`), `+0.02049` ROC-AUC, and a dramatic jump in Red-billed Quelea Rwandan cross-source recall (`0.76%` → `40.11%`).
   - At **32 kHz**: `+0.04962` Macro-AP (`0.34465` → `0.39427`), `+0.02414` Macro-F1 (`0.42245` → `0.44659`), `+0.03244` ROC-AUC.
2. **16 kHz outperformed 32 kHz** at the fixed `19,539`-parameter DS-CNN capacity:
   - Distilled: `+0.03455` Macro-AP, `+0.02085` Macro-F1, and ~`1.9×` faster training (`109.0s` vs `207.5s`).
   - Direct: `+0.07426` Macro-AP, `+0.02813` Macro-F1.
   - Exception: **Village Weaver** benefited from higher frequency coverage at 32 kHz (`0.41625` vs `0.34912` AP distilled), while Quelea and Bulbul were much stronger at 16 kHz.
3. **Strong background rejection on untouched ESC-50:** `EXP-S_16k_distilled` produced only `1–5` false positives out of `295` clips (`2.44–12.20` FP/hr), substantially fewer than the early un-hardened v2.1.0 CRNN baseline.
4. **Severe capacity gap vs the ConvNeXt-Small teacher:** The best student (`EXP-S_16k_distilled`, Macro-AP `0.42882`, Macro-F1 `0.46744`) remains far below `EXP-05b` (dev CV Macro-AP `0.96853`, Macro-F1 `0.91545`).

---

## 5. Best Student Checkpoint Series (Local Archive Only)

- **Series:** `EXP-S_16k_distilled` (`19,539` params, `96,353` B FP32 `.pt`, preprocessing fingerprint `8d09c70974e8917f`)
- **OOF SHA-256:** `f385fa09ba0f0b71355f1248b9e7c121ee5443b1f7b3449767dc745c0ba0e7c3`
- **Fold Checkpoint SHA-256s (seed `202604`):**
  - `model_s202604_f0.pt`: `67df556cf5c9fc55a8834b8991e6240a5816d8e89446681c3c94331d6ed6a004`
  - `model_s202604_f1.pt`: `4206e0dc130d7307fcdc27c90ddbf4a91921d2cbad135226244be67f49101fda`
  - `model_s202604_f2.pt`: `10283c15b37f5338a809c0729328ead520183bd8ae910fbf68c4c3d3511ad539`
  - `model_s202604_f3.pt`: `f6875ede38bb9304854df7a6dc4b7b057acae9a846c88e1c4687d3c8d1e3280c`
  - `model_s202604_f4.pt`: `7a3b3cf9854d793d3a71e7054d3697f8c4bdbf142230c2fd199edad4a4820c88`

---

## 6. Deployment Readiness & Next Steps

**Verdict: NOT ready for Phase 9 quantization or field deployment.**  
While the pipeline, teacher provenance, and 2×2 student benchmark are verified and reproducible, a `19,539`-parameter DS-CNN achieves only `0.42882` Macro-AP / `0.46744` Macro-F1 (and `0.27545` Quelea F1) on Xeno-canto development OOF.

**Recommended next steps before requesting Phase 9 quantization approval:**
1. Explore larger edge-feasible student capacities (e.g., wider DS-CNN `width=96/128`, `num_blocks=4–5`, or compact MobileNetV3/BC-ResNet/MicroNet variants that still fit within the ESP32-S3 1 MB flash / 256 KB SRAM arena budgets).
2. Improve distillation signal: higher KD weight/temperature sweeps, **per-window** teacher soft labels instead of recording-level mean targets, and focal/asymmetric BCE + stronger SpecAugment/MixUp.
3. Re-evaluate 16 kHz vs 32 kHz (or higher `n_mels` at 24/32 kHz) once student capacity is no longer the bottleneck, especially to capture Village Weaver's higher-frequency advantage.
4. Purchase and bench-validate the provisional `ESP32-S3-DevKitC-1 N8R8` + `PUI Audio DMM-4026-B-I2S-R` hardware before setting `owner_approved: true`.
