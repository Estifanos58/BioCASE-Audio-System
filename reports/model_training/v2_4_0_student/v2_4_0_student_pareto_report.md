# BioCASE v2.4.0 — Student Pareto Frontier & Acceptance Report

**Status:** COMPLETED ON KAGGLE GPU (PR #31, branch `feat/v240-student-capacity-and-kd`)  
**Acceptance Target:** Within-XC **Macro-AP ≥ 0.90** AND strictly nested **Macro-F1 ≥ 0.90** (zero locked-test access, untouched ESC-50 eval, per-species + fold/seed variability reported).  
**Headline Verdict:** **PASSED** — **`V240-08_mobilenetv3_large_wkd`** (`4,369,972` params, `< 9%` of the ~50M ConvNeXt-Small teacher) achieved **Macro-AP = `0.96563`**, **Macro-F1_nested = `0.91762`**, **Macro ROC-AUC = `0.99044`**, **RW Quelea recall = `92.49%`**, and **0 / 295 ESC-50 false positives** across all three species.

> **Governance boundary:** No locked-test access, no INT8 quantization, no pruning, no Phase 9 export, and no hardware approval (`owner_approved: false`). Historical v2.1.0, v2.2.0, and v2.3.0 artifacts remain untouched.

---

## 1. Reproducibility & Artifacts

| Item | Value |
|---|---|
| Kaggle Kernel | https://www.kaggle.com/code/estifanoskebede/biocase-v2-4-0-student-pareto-benchmark |
| v1 Source Commit (`V240-01..03`) | `6948336f70fca5a65403b5df3c919f9efd92d674` |
| v2 Source Commit (`V240-03b..08`) | `3c76bbc80c2ce1f757989a581c0d7f11ea9008cb` |
| v2 Runtime | Tesla T4 GPU (`11,686.8s` / 3h 14m 47s) |
| v2 Exported Archive (Kaggle output) | `/kaggle/working/biocase_v240_student_v2_results.tar.gz` (`260,760,383` bytes, SHA-256 `071dd24cda47083bf539269646f6a66f1ab745131bc43a5d8411f3b26ba227e9`) |
| Dataset & Split | `4,363` dev records (`esc_train=487`, `esc_eval=295`, **`locked_test=0`**); v2.1.0 grouping overlay; ESC-50 `esc50_freesound_id` group-disjoint |
| Teacher (frozen) | `EXP-05b_convnext_small_fp32_esc50_hn` (5 FP32 checkpoints; Phase 7b masked sanity: `AP=0.96182`, `AUC=0.98232`, `F1_nested=0.88784`) |
| Committed Metadata | `reports/model_training/v2_4_0_student/student_v240_leaderboard.json`, `v2_3_0_forensic_audit.md` |

---

## 2. Full Performance-vs-Model-Size Pareto Frontier (Masked, Strictly Nested F1)

| Experiment | Params | Est. INT8* | Macro-AP | **Macro-F1 (nested)** | Macro AUC | Seed AP (mean±std) | RW Rec (Q / W / B) | ESC-50 FP (Q, W, B / 295) | Status |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| **Teacher `EXP-05b` (2-seed dev)** | ~50M | — | `0.96853` | `0.91545` | `0.98506` | — | `0.971 / 0.990 / 0.977` | `(0, 0, 0)` | Reference |
| **`V240-08_mobilenetv3_large_wkd`** | **`4,369,972`** | `~4.4 MB` | **`0.96563`** | **`0.91762`** | **`0.99044`** | `0.9609 ± 0.0014` | `0.925 / 0.888 / 0.924` | **`(0, 0, 0)`** | **PASSES ≥0.90/≥0.90** |
| `V240-07_effnet_lite0_wkd` | `3,538,948` | `~3.5 MB` | `0.96192` | `0.87584` | `0.98715` | `0.9571 ± 0.0067` | **`0.952`** / `0.934` / **`0.968`** | `(0, 0, 1)` | AP ≥ 0.90 only |
| `V240-06_mobilenetv2_100_wkd` | `2,391,812` | `~2.4 MB` | `0.96156` | `0.89043` | `0.98885` | `0.9583 ± 0.0054` | `0.929 / 0.949 / 0.902` | **`(0, 0, 0)`** | Near pass (`-0.0096` F1) |
| `V240-05_mobilenetv3_small_wkd` | `1,652,260` | `~1.7 MB` | `0.96118` | `0.87541` | `0.98969` | `0.9551 ± 0.0036` | `0.896 / 0.945 / 0.927` | **`(0, 0, 0)`** | AP ≥ 0.90 only |
| `V240-04_mobilenetv3_small_direct` | `1,652,260` | `~1.7 MB` | `0.94791` | `0.89492` | `0.97490` | `0.9353 ± 0.0041` | `0.927 / 0.967 / 0.895` | **`(0, 0, 0)`** | KD ablation control |
| `V240-03_bcresnet_t4_3ch64_wkd` (v1) | `85,492` | `~85 KB` | `0.91590` | `0.82011`† | `0.96831` | `0.9045 ± 0.0038` | `0.879 / 0.986 / 0.931` | `(2, 6, 0)` | Tiny MCU-class |
| `V240-03c_bcresnet_t4_cal_kd` | `85,492` | `~85 KB` | `0.91388` | **`0.82282`** | `0.96732` | `0.8979 ± 0.0122` | `0.596 / 0.923 / 0.823` | `(0, 2, 0)` | Tiny MCU-class (cal.) |
| `V240-03b_bcresnet_t6_3ch64_wkd` | `168,428` | `~168 KB` | `0.90799` | `0.74821` | `0.96719` | `0.8900 ± 0.0102` | `0.755 / 0.925 / 0.866` | `(0, 1, 0)` | Tiny MCU-class |
| `V240-02_bcresnet_t2_3ch64_wkd` (v1) | `25,212` | `~25 KB` | `0.86073` | `0.75012`† | `0.95720` | `0.8310 ± 0.0066` | `0.796 / 0.961 / 0.808` | `(2, 5, 0)` | Ultra-tiny MCU |
| `V240-01_dscnn_w64_b4_1ch64_wkd` (v1) | `59,588` | `~60 KB` | `0.81549` | `0.75621`† | `0.93770` | — | `0.754 / — / —` | `(2, 9, 5)` | Fixed DS-CNN baseline |
| *v2.3.0 `EXP-S_16k_distilled` (masked)* | *`19,539`* | *`~20 KB`* | *`0.67809`* | *`0.62514`* | *`0.85535`* | — | *`0.401 / 0.800 / 0.468`* | *`(1, 5, 3)`* | *Historical baseline* |

\* Rough 1 B/param weight-only estimate; **no INT8 quantization has been performed**.  
† Recomputed offline with uncapped threshold grid `0.50–0.998` because v1 applied `pos_weight=8.0` to soft KD targets and capped thresholds at `0.90`.

---

## 3. Winning Candidate — `V240-08_mobilenetv3_large_wkd`

- **Architecture:** `mobilenetv3_large_100.ra_in1k` + gated attention MIL head (`4,369,972` params, `17,676,451` B FP32 checkpoint)
- **Input:** 32 kHz mono, 3.0 s windows, 128-mel 3-channel `[log_mel, Δ, Δ²]` (`fmin=100`, `fmax=14000`, `n_fft=1024`, `hop=320`)
- **Recipe:** SpecAugment + MixUp + random window sampling + focal BCE (`γ=1.5`, `pos_weight_cap=2.0`) + aligned per-window teacher KD (`w=0.5`, `T=2.0`, unweighted soft BCE), 25 epochs, AdamW (`lr=3e-4`), cosine decay
- **OOF SHA-256:** `8223efde0609f64c4fde353039f9f8f54e5c3d3b3dc7d0d8f2d1c2af030fd8c7`
- **Fold Checkpoint SHA-256s (seed `202604`, inside Kaggle archive):**
  - `model_s202604_f0_fp32.pt`: `0aebf410992f34e6cc6405892bdc1b966f97c8443227417706aec12aeec5a0b5`
  - `model_s202604_f1_fp32.pt`: `f7d97fadf22a77bd535fa7e2a154b5f2ff93ab014a9399e7738e5e315742e65f`
  - `model_s202604_f2_fp32.pt`: `812f5b71cdd2e12dc9a4ab791769b9208bd3222f2fede569264e690cb0056513`
  - `model_s202604_f3_fp32.pt`: `18126b3418fcaebf4da4f42f2232544340e6af48f777fbfac27e31eb14b38c7d`
  - `model_s202604_f4_fp32.pt`: `0614938fa527dc3fdf0d6e8b237839a9a4ea954d46196dc2e0b0875786797408`

### Per-Species Metrics (`V240-08_mobilenetv3_large_wkd`)

| Species | `n_eval` (`n_pos`) | AP (fold mean±std) | ROC-AUC | F1_nested (fold mean±std) | Precision | Recall | Brier | XC Thr | RW Recall | ESC-50 FP/295 (FP/hr) |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| Red-billed Quelea | 589 (41) | `0.94376` (`0.925 ± 0.087`) | `0.98932` | `0.89157` (`0.859 ± 0.075`) | `0.88095` | `0.90244` | `0.02626` | `0.3975` | `0.92490` | `0` (`0.00`) |
| Village Weaver | 694 (146) | `0.96465` (`0.976 ± 0.018`) | `0.98859` | `0.90909` (`0.931 ± 0.054`) | `0.92857` | `0.89041` | `0.05120` | `0.5000` | `0.88840` | `0` (`0.00`) |
| Common Bulbul | 823 (275) | `0.98848` (`0.993 ± 0.008`) | `0.99340` | `0.95221` (`0.960 ± 0.017`) | `0.96283` | `0.94182` | `0.06358` | `0.5500` | `0.92419` | `0` (`0.00`) |
| **MACRO** | — | **`0.96563`** | **`0.99044`** | **`0.91762`** | **`0.92412`** | **`0.91156`** | **`0.04701`** | — | **`0.91250`** | **`0` (`0.00`)** |

---

## 4. Key Scientific Findings & Bugs Fixed Across v2.3.0 → v2.4.0

1. **v2.3.0 unmasked evaluation bug (`+0.249` AP recovery):** Fixing `eval_mask` restored Phase 7 teacher sanity from `0.564` → `0.962` AP and `EXP-S_16k_distilled` from `0.429` → `0.678` AP.
2. **v2.4.0 v1 soft-KD `pos_weight` bug (calibration fix):** Removing `pos_weight` from soft-target KD lowered Quelea Brier on `BC-ResNet tau=4` from `0.58069` → `0.03249`, restored natural thresholds (`0.49 / 0.47 / 0.66`), and boosted nested F1 from `0.694` (capped) → `0.82282`.
3. **Aligned per-window KD ablation (`V240-04` vs `V240-05`, identical `MobileNetV3-Small`):** Adding aligned window-level teacher KD improved Macro-AP by **`+0.01327`** (`0.94791` → `0.96118`) and Macro ROC-AUC by **`+0.01479`** (`0.97490` → `0.98969`).
4. **Embedded deployment trade-off:**
   - **If PSRAM + 8 MB flash are budgeted (`ESP32-S3-DevKitC-1 N8R8`):** `V240-08_mobilenetv3_large_wkd` (`~4.4 MB` INT8 est.) clears **both ≥ 0.90 AP and ≥ 0.90 F1**, beating the 50M ConvNeXt teacher on nested Macro-F1 and ROC-AUC. `V240-06_mobilenetv2_100_wkd` (`~2.4 MB` INT8 est., classic TFLM ops, `AP=0.96156`, `F1_nested=0.89043`) is a compelling smaller alternative.
   - **If strict `< 1 MB` flash / `< 256 KB` internal SRAM is mandatory:** `V240-03c_bcresnet_t4_cal_kd` (`85,492` params, `~85 KB` INT8 est.) achieves `0.91388` AP / `0.82282` F1_nested — a massive `+0.236` AP / `+0.198` F1 jump over v2.3.0, though still below `0.90` F1 without further ultra-tiny distillation/pretraining research.

---

## 5. Next Steps & Remaining Gates

- Download and verify the full `biocase_v240_student_v2_results.tar.gz` archive locally if offline checkpoints are needed.
- Decide target deployment tier on the provisional `ESP32-S3-DevKitC-1 N8R8` hardware:
  - **Recommended:** Benchmark `V240-08_mobilenetv3_large_wkd` vs `V240-06_mobilenetv2_100_wkd` for memory/latency under TFLM/ESP-NN after hardware purchase and separate Phase 9 quantization approval.
- Keep `hardware_decision.owner_approved: false` and locked-test untouched until explicit owner approval for the final student evaluation/export gate.
