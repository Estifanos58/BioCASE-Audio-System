# BioCASE v2.3.0 Independent Forensic Audit (Baseline for v2.4.0)

**Date:** 2026-12-28  
**Audited artifacts (immutable, unmodified):**
- `D:\Thesis\BioCASE-Kaggle-Results\v230_student_v2\biocase_v230_student_results.tar.gz` (SHA-256 `17404560043d8aa95b2c5ef87dc88aaa7ad271d5a5c421a41727a7bf97eb6cda`)
- `scripts/run_v230_phase6_7_8_kaggle.py` (commit `d216ef6`)
- `phase7_nested_oof_teacher.parquet` (`1,491` rows: `1,004` XC OOF + `487` ESC-50 train, `0` locked-test)
- `EXP-S_16k_distilled/xc_oof_predictions.parquet` (`1,004` XC rows, `pos = [41, 146, 275]`, `548` clean all-negative rows)

---

## 1. Confirmed Root Cause #1 — Unmasked Evaluation & Early Stopping (CRITICAL BUG)

In `scripts/run_v230_phase6_7_8_kaggle.py`, `_run_student_cv()` computed `eval_mask` (`va_m`, `xc_m`) but **dropped it** at three places:
1. Early stopping / best-checkpoint selection (`average_precision_score(va_y[:, c], vp[:, c])`).
2. Final leaderboard scoring (`_eval_binary_metrics(xc_y, xc_oof_probs)` — `xc_m` was unused).
3. Saved `xc_oof_predictions.parquet` omitted `m_*` mask columns.

Because weak Xeno-canto recording labels only certify absence on the **548** clean all-negative recordings (not on the **415** other-species-positive recordings where `m_c = 0`), evaluating unmasked treated unknown background species as confirmed negatives.

### Proof: Re-Scoring Frozen Teacher & v2.3.0 Students with Exact v2.2.0 Masking (`pos + 548 clean neg`)

| Model | Reported v2.3.0 (Unmasked Bug) | True Masked AP | True Masked AUC | True Nested F1 |
|---|---|---:|---:|---:|
| **Teacher `EXP-05b` (Phase 7 nested OOF, 1 seed)** | `AP=0.56432`, `F1=0.55052` | **`0.96208`** | **`0.98183`** | **`0.89839`** |
| **`EXP-S_16k_distilled` (19,539 params)** | `AP=0.42882`, `F1=0.46744` | **`0.67809`** | **`0.85535`** | **`0.62514`** |
| `EXP-S_16k_direct` (19,539 params) | `AP=0.41891`, `F1=0.45058` | `0.64317` | `0.83490` | `0.57825` |
| `EXP-S_32k_distilled` (19,539 params) | `AP=0.39427`, `F1=0.44659` | `0.66973` | `0.85925` | `0.58483` |
| `EXP-S_32k_direct` (19,539 params) | `AP=0.34465`, `F1=0.42245` | `0.60926` | `0.82263` | `0.50964` |

*(For reference, 2-seed v2.2.0 `EXP-05b` achieved `AP=0.96853`, `F1_nested=0.91545` on the exact same `589 / 694 / 823` masked row counts.)*

### Per-Species Masked Breakdown (v2.3.0 Best Student vs Phase 7 Teacher)

| Species | `n_eval` (`n_pos`) | Teacher AP / AUC / F1_nested | `EXP-S_16k_distilled` AP / AUC / F1_nested | `EXP-S_32k_distilled` AP / AUC / F1_nested |
|---|---:|---|---|---|
| Red-billed Quelea | 589 (41) | `0.94972` / `0.98491` / `0.87500` | `0.53334` / `0.84867` / `0.51111` | `0.50827` / `0.85468` / `0.40541` |
| Village Weaver | 694 (146) | `0.96000` / `0.97845` / `0.88732` | `0.66320` / `0.83874` / `0.61688` | **`0.71115`** / **`0.85675`** / **`0.66426`** |
| Common Bulbul | 823 (275) | `0.97652` / `0.98214` / `0.93285` | **`0.83772`** / **`0.87863`** / **`0.74743`** | `0.78977` / `0.86634` / `0.68484` |

---

## 2. Confirmed Root Cause #2 — Real Modeling Gap (0.284 AP / 0.273 F1 Below Target)

Even after fixing the evaluation mask, `EXP-S_16k_distilled` (`0.67809` AP, `0.62514` F1_nested) remains far below the 0.90 target due to five compounding factors:

1. **Severe under-capacity:** `19,539` parameters (`width=48, num_blocks=3`) trained from random init with no pretraining.
2. **Zero data augmentation:** No SpecAugment, no MixUp, and fixed deterministic `linspace` windows per recording.
3. **Feature bottleneck:** 40-mel 1-channel `ei_mfe` over `1.5 s` (clipped at `-52 dB`) vs the teacher's 128-mel 3-channel `[log_mel, Δ, Δ²]` over `3.0 s` (`f_max=14 kHz`). Note that Village Weaver already beat 16 kHz at 32 kHz (`0.71115` vs `0.66320` AP distilled).
4. **Teacher-student temporal & objective mismatch:**
   - Recording-level averaged teacher logits only (no aligned per-window logits).
   - `pos_weight=12` applied to `loss_sup` but **not** `loss_kd`, pulling Quelea logits in opposite directions.
   - No focal loss (`gamma=0` vs teacher's `1.5`).
5. **In-sample threshold selection** in v2.3.0 (inflated `F1_ins` relative to `F1_nested`: e.g., Quelea `0.275` vs `0.202` unmasked).

---

## 3. v2.4.0 Experimental Plan (Running on Kaggle GPU)

Runner: `scripts/run_v240_student_experiments_kaggle.py` (commit `6948336`)  
Authorization: `configs/training/v2_4_0_student/training_authorization.yaml`

All experiments fix `eval_mask` everywhere, use strict nested fold-held-out F1 threshold calibration, add SpecAugment + MixUp + random window sampling + focal loss (`gamma=1.5`) + matched `pos_weight` KD on **aligned 3.0 s per-window teacher logits** (Phase 7b):

- **Tier 1 (MCU-tiny from scratch, pure PyTorch):**
  - `V240-01_dscnn_w64_b4_1ch64_wkd` (`59,588` params)
  - `V240-02_bcresnet_t2_3ch64_wkd` (`25,212` params)
  - `V240-03_bcresnet_t4_3ch64_wkd` (`85,492` params)
- **Tier 2 (Compact pretrained edge CNNs, 32 kHz 128-mel 3ch):**
  - `V240-04_mobilenetv3_small_direct` (KD ablation control)
  - `V240-05_mobilenetv3_small_wkd`
  - `V240-06_mobilenetv2_100_wkd`
  - `V240-07_effnet_lite0_wkd`
  - `V240-08_mobilenetv3_large_wkd`
