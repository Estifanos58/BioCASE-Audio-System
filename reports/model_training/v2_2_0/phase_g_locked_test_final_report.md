# BioCASE v2.2.0 — Phase G One-Shot Locked-Test Final Report

**Status:** **`COMPLETED` (one-shot irreversible evaluation, `KernelWorkerStatus.COMPLETE`, `198.94 s`).**  
**Model:** `EXP-05b_convnext_small_fp32_esc50_hn` — frozen 5-model unquantized **FP32** ensemble (`convnext_small.fb_in22k_ft_in1k` + gated attention-MIL, `49,555,556` params, `198,222,224` bytes FP32, ImageNet-22k/1k pretraining `documented_disjoint` from audio archives).  
**Kaggle Kernel:** https://www.kaggle.com/code/estifanoskebede/biocase-v2-2-0-phase-g-locked-test (commit `0213ebac685b98cc77fb2cf689ef1fffa27410de`).  
**Dataset Release:** `run_20261220T071549Z` (`bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`).  
**Frozen XC-only Thresholds:** `{"red_billed_quelea": 0.48, "village_weaver": 0.545, "common_bulbul": 0.58}`.  
**Retraining or Threshold Tuning Performed:** **`False`**.

---

## 1. Checksums & One-Shot Lock Verification
- `locked_test_final_report.json` SHA-256: `ef0435974e4791583c7b1d3baba1af1205eed1f13bd34c2ddaa9ec9c1d6af0da` (matches `ONE_SHOT_LOCKED_TEST_COMPLETE.json`)
- `locked_test_predictions.parquet` SHA-256: `3ef6c73c76399a21dd8e5515f8e8f1421feb37974069aeb54e7229f5fe373cf9` (matches `ONE_SHOT_LOCKED_TEST_COMPLETE.json` & report)
- **Evaluated:** `757` locked-test recordings (`1,199` target rows: `xeno-canto: 331`, `esc50: 414`, `rwtrain: 373`, `rwtest: 81`), `6` skipped missing audio, `0` dev/test overlap.
- **All 5/5 frozen FP32 checkpoints SHA-256 verified** prior to decoding any locked-test audio.

---

## 2. Primary Within-Xeno-canto Locked-Test Results

| Species | Thr | n (`+`/`-`) | CM (TN/FP/FN/TP) | Prec | Rec | F1 | AP | ROC-AUC | Brier |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `red_billed_quelea` | 0.480 | 90 (7/83) | 83 / 0 / 2 / 5 | 1.0000 | 0.7143 | **0.83333** | 0.94805 | 0.99312 | 0.02717 |
| `village_weaver` | 0.545 | 108 (25/83) | 83 / 0 / 2 / 23 | 1.0000 | 0.9200 | **0.95833** | 0.97700 | 0.98988 | 0.04223 |
| `common_bulbul` | 0.580 | 133 (50/83) | 82 / 1 / 1 / 49 | 0.9800 | 0.9800 | **0.98000** | 0.99276 | 0.99349 | 0.04648 |

- **Within-XC Macro-F1:** **`0.92389`** (95% cluster-bootstrap CI: **`[0.80362, 0.98831]`**) — compares vs **dev CV `0.91545`** (`+0.00844`) and **Phase 4 baseline `0.69057`** (`+0.23332`).
- **Within-XC Micro-F1:** **`0.98187`** | **Pos-Weighted F1:** **`0.96087`** | **Macro-AP:** **`0.97260`** (`[0.91573, 0.99868]`) | **Macro-ROC-AUC:** **`0.99216`**.

## 3. Overall Pooled Locked-Test Results (All Cohorts)
- **Macro-F1:** **`0.98310`** | **Micro-F1:** **`0.98499`** | **Macro-AP:** **`0.99868`** | **Macro-ROC-AUC:** **`0.99886`**
  - `red_billed_quelea`: F1 `0.97872` (`Prec=1.000`, `Rec=0.9583`, CM `221/0/8/184`)
  - `village_weaver`: F1 `0.98645` (`Prec=0.9891`, `Rec=0.9838`, CM `219/2/3/182`)
  - `common_bulbul`: F1 `0.98413` (`Prec=0.9936`, `Rec=0.9748`, CM `220/1/4/155`)

## 4. Cross-Source & Background Locked-Test Diagnostics
- **Rwandan locked test (`454` positive rows):**
  - `red_billed_quelea`: **`96.76%`** recall (`179/185`, `FN=6`)
  - `village_weaver`: **`99.38%`** recall (`159/160`, `FN=1`)
  - `common_bulbul`: **`97.25%`** recall (`106/109`, `FN=3`)
- **ESC-50 background locked test (`138` clips × `5.0 s` = `0.1917 h`):**
  - `red_billed_quelea`: **`0/138` FP (`0.00%`, `0.00 FP/hr`)**
  - `village_weaver`: **`2/138` FP (`1.45%`, `10.43 FP/hr`)**
  - `common_bulbul`: **`0/138` FP (`0.00%`, `0.00 FP/hr`)**

## 5. Honest Scientific Caveats
1. **Small XC Quelea locked-test support (`n=7` positives, `5/7` detected):** Drives the wide 95% Macro-F1 bootstrap CI `[0.80362, 0.98831]`.
2. **Missing canonical audio:** `6` locked-test recordings lacked canonical 32 kHz audio and were skipped without modification.
3. **Historical Dataset v1 note:** As documented in `development_cv_policy.yaml`, `v1_locked_test_contaminated: true` applies to the legacy Dataset v1 split metadata; no further model changes or re-evaluation may be performed on this locked test set.
4. **Unseen field audio:** ESC-50 background evaluation covers short 5 s clips (`0.19 h`); continuous real-world field monitoring validation remains recommended before production deployment.
