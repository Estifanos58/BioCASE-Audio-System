# BioCASE v2.1.0 Phase 4 — Independent Evaluation & Recovery Audit

**Status:** Independent post-recovery audit (no model retraining, no threshold tuning, no locked-test access).  
**Model:** Task-trained CRNN + mean-MIL (`baseline_mil_v1`, 3 seeds × 5 grouped folds × 30 epochs, 15/15 fits recovered).  
**Dataset Release:** `run_20261220T071549Z` (`bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`)  
**Grouping Overlay:** v2.1.0 (`add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`)  
**Generation Provenance:** Kaggle kernel `estifanoskebede/biocase-v2-1-0-phase-4-kaggle`, commit `1076583cba82450940e14ac78fd0bcc982469629`, `code_fingerprint=c7efa58f3f55c5a5`.  
**Finalization Provenance:** `fix/multiseed-oof-dropna-and-pretraining-checks` (PR #16, merged as `018e5fd7849f60771eb603831b3d3aa2f897b072`), `code_fingerprint=70f90ba4ce881935`.  
**Locked Test Accessed:** `False` (0 locked-test or excluded rows in OOF).

---

## 1. Artifact Integrity & Recovery Verification

| Artifact | Verification | Result |
|---|---|---|
| `biocase_v210_phase4_recovered_finalized.tar.gz` | SHA-256 & full gzip/tar member read | **PASS** — `18,052,271` bytes, `7ce5e422856def508326c5a9509338cad705b5cd993f267e2766ed326256ee19`, 43/43 members readable |
| Fold checkpoints (`best_model.pt` / `latest.json`) | Disk vs `latest.json` vs `cv_summary.json` | **PASS** — 15/15 exact SHA-256 match |
| Single-seed OOFs (`202604`, `202605`, `202606`) | Presence & SHA-256 | **PASS** — 3/3 present (`7,026` rows each) |
| Aggregated `oof_predictions.parquet` | SHA-256 vs `cv_summary.json` & `run_status.json` | **PASS** — `b3b45cf412dfe233028d1a10825fa48816781ff9ea0e74740a5c3e012601ccb6` (`7,026` rows) |
| Cohort counts | Parquet vs `cv_summary.json` | **PASS** — `xeno-canto: 2,106`, `esc50: 2,346`, `rwtrain: 2,055`, `rwtest: 519` |
| Shortcut suite (`within_xc_all_non_species_shortcuts`) | 10/10 components, 1,000 paired bootstraps, margin `0.02` | **PASS** — 10/10 passed |

---

## 2. Headline Within-Xeno-canto Performance (Approved Protocol)

**Primary Within-XC Macro-AP:** **`0.70364`** (95% cluster-bootstrap CI: **`[0.63194, 0.79037]`**)  
**Secondary Pooled Diagnostic Macro-AP (NOT headline):** `0.63418`

Per-species metrics independently recomputed from `recovered_finalized/oof_predictions.parquet` at the approved XC-only nested OOF `max_f1` thresholds:

| Target Species | XC Thr | n (pos / neg) | AP | ROC-AUC | Brier | ECE (10-bin) | Precision | Recall | F1 | Specificity | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `red_billed_quelea` | 0.19 | 589 (41 / 548) | **0.48398** | 0.87938 | 0.04814 | 0.02442 | 0.52174 | 0.58537 | 0.55172 | 0.95985 | 0.04015 |
| `village_weaver` | 0.29 | 694 (146 / 548) | **0.82495** | 0.92883 | 0.07861 | 0.06173 | 0.72671 | 0.80137 | 0.76221 | 0.91971 | 0.08029 |
| `common_bulbul` | 0.45 | 823 (275 / 548) | **0.80199** | 0.88936 | 0.13399 | 0.09484 | 0.72277 | 0.79636 | 0.75779 | 0.84672 | 0.15328 |

### Fold-Level Variability (Within-XC)

| Target Species | Fold 0 AP | Fold 1 AP | Fold 2 AP | Fold 3 AP | Fold 4 AP | Mean ± Std | Range |
|---|---:|---:|---:|---:|---:|---:|---:|
| `red_billed_quelea` | 0.8455 (n=5+) | 0.6726 (n=5+) | 0.4291 (n=4+) | 0.6077 (n=15+) | 0.4147 (n=12+) | 0.5939 ± 0.1606 | [0.4147, 0.8455] |
| `village_weaver` | 0.8459 (n=14+) | 0.9151 (n=15+) | 0.9002 (n=33+) | 0.8353 (n=35+) | 0.7891 (n=49+) | 0.8571 ± 0.0457 | [0.7891, 0.9151] |
| `common_bulbul` | 0.8110 (n=37+) | 0.7750 (n=37+) | 0.8882 (n=44+) | 0.7917 (n=43+) | 0.8193 (n=114+) | 0.8170 ± 0.0388 | [0.7750, 0.8882] |

> **Uncertainty note:** `red_billed_quelea` has only **41 Xeno-canto positive recordings (24 groups)** across all 5 development folds (4–15 positives per fold). Its fold AP standard deviation (`0.1606`) is ~3.5–4× higher than `village_weaver` (`0.0457`) and `common_bulbul` (`0.0388`).

---

## 3. Cross-Source Rwandan Generalization & Quelea Recall Diagnosis

Evaluated strictly at the frozen XC-only thresholds (no cross-source threshold tuning):

| Target Species | XC Thr | XC Pos Mean p (Rec) | RW All n (Groups) | RW All Mean p (Rec) | `rwtrain` Rec | `rwtest` Rec |
|---|---:|---:|---:|---:|---:|---:|
| `red_billed_quelea` | 0.19 | 0.2882 (0.58537) | 1,052 (10) | 0.2305 (**0.43346**) | 0.42162 | 0.48095 |
| `village_weaver` | 0.29 | 0.6024 (0.80137) | 905 (2) | 0.6887 (**0.88177**) | 0.87895 | 0.89326 |
| `common_bulbul` | 0.45 | 0.5618 (0.79636) | 617 (8) | 0.6189 (**0.78282**) | 0.77366 | 0.81679 |

### Why is Red-billed Quelea RW recall only 43.35%?
1. **Severe training positive scarcity:** Only 41 XC positive recordings (24 groups) exist, so the model produces compressed probability scores even on in-domain XC positives (`mean_p = 0.2882`, `median = 0.2254`, in-domain `Rec@0.19 = 58.54%`).
2. **Modest cross-source score shift:** RW Quelea positives shift downward relative to XC (`mean_p: 0.2882 → 0.2305`, `median: 0.2254 → 0.1446`, `Rec@0.19: 58.54% → 43.35%`). Diagnostic recall across a fixed grid (NOT used for threshold selection): `≥0.05: 75.19%`, `≥0.10: 59.51%`, `≥0.15: 48.76%`, `≥0.20: 41.63%`, `≥0.30: 29.37%`, `≥0.50: 15.68%`.
3. **Stream-level failure concentration:** All 5 lowest-scoring RW Quelea positives (`p = 0.0057–0.0066`) originate from a single stream (`rw_stream:red_billed_quelea:tail=82`). Similarly, all 5 lowest-scoring RW Weaver positives (`p = 0.0235–0.0300`) originate from `rw_stream:village_weaver:tail=56`.
4. **Conclusion:** Quelea's 43.35% recall reflects **both** limited training data / weak score calibration (already 58.54% in-domain) **and** a real cross-source downward score shift — not merely an arbitrary threshold mismatch. Note also that Rwandan positive-group counts are small (`village_weaver`: 2 groups total, 1 in `rwtest`), limiting external-generalization precision.

---

## 4. ESC-50 False-Positive Rate, FP/Hour Denominator Audit & Category Breakdown

### Denominator Audit
- `esc50` contains **782 clips × exactly 5.0 s** = **`3,910.00 s` (`1.086111 hours`)** total audio (`decoded_duration_s.sum()`).
- `cv_summary.json` correctly uses `decoded_duration_s` (`1.086111 h`), matching independent recomputation identically:
  - `red_billed_quelea`: `216 / 1.086111 =` **`198.8747` FP/hr** (FPR `27.62%`)
  - `village_weaver`: `299 / 1.086111 =` **`275.2941` FP/hr** (FPR `38.24%`)
  - `common_bulbul`: `412 / 1.086111 =` **`379.3350` FP/hr** (FPR `52.69%`)
- Using overlapping window duration (`n_windows * 1.5 = 5,865.00 s = 1.629167 h`) would artificially deflate FP/hr by 33% (`132.58`, `183.53`, `252.89`) and is **not** used.

### Category Concentration (782 dev clips, 46 ESC-50 categories)
Top false-positive categories are **overwhelmingly broadband, percussive, impulsive, and high-frequency mechanical/household sounds**, NOT just bird/bioacoustic classes:

| Target Species | Top FP Categories (FPR, mean p) | Top-10 Share of FPs | Bioacoustic 7-class FPR | Other 39-class FPR |
|---|---|---:|---:|---:|
| `red_billed_quelea` | `brushing_teeth` (94%, 0.74), `clapping` (89%, 0.47), `hand_saw` (89%, 0.46), `keyboard_typing` (88%, 0.54), `crackling_fire` (75%, 0.40) | 128/216 (59.3%) | 13/56 (23.21%) | 203/726 (27.96%) |
| `village_weaver` | `brushing_teeth` (100%, 0.91), `keyboard_typing` (94%, 0.82), `hand_saw` (89%, 0.70), `crackling_fire` (94%, 0.70), `clock_tick` (100%, 0.70) | 147/299 (49.2%) | 23/56 (41.07%) | 276/726 (38.02%) |
| `common_bulbul` | `door_wood_knock` (100%, 0.70), `footsteps` (100%, 0.83), `brushing_teeth` (100%, 0.83), `keyboard_typing` (100%, 0.88), `can_opening` (100%, 0.71) | 168/412 (40.8%) | 35/56 (62.50%) | 377/726 (51.93%) |

**Root cause:** Under `training_cohort_scope: xeno_canto_only`, all 548 clean training negatives are *other bird recordings* from Xeno-canto. The model has never been trained on non-bird impulsive/broadband noise, so it fires confidently (`p > 0.90`) on out-of-distribution mechanical/household transients.

---

## 5. Within-XC Shortcut Suite Comparison (Verified)

All 10/10 components passed (`1,000/1,000` valid paired cluster bootstraps, `overlay_group_id`, margin `0.02`):
- `within_xc_duration_only`: `+0.51411` (`[0.42856, 0.60178]`)
- `within_xc_bandwidth_only`: `+0.45907` (`[0.37676, 0.54748]`)
- `within_xc_signal_chain`: `+0.43294` (`[0.34903, 0.52313]`)
- `within_xc_recordist_only`: `+0.41251` (`[0.33439, 0.49623]`)
- `within_xc_call_density_activity`: `+0.39770` (`[0.30965, 0.49039]`)
- `within_xc_codec_sr_ch_bitrate`: `+0.38915` (`[0.29605, 0.47971]`)
- `within_xc_metadata_plus_duration`: `+0.37979` (`[0.28314, 0.48449]`)
- `within_xc_low_activity_ltas`: `+0.30069` (`[0.21304, 0.38440]`)
- `within_xc_country_location`: `+0.23888` (`[0.14613, 0.33339]`)
- `within_xc_all_non_species_shortcuts`: `+0.15969` (`[0.02822, 0.29371]`)

---

## 6. Notable Recording-Level Error Examples

- **Cross-target XC false positives:** `inst_8218756ccdbf4547138f` (fold 3, 3.0s) triggers high scores for both `red_billed_quelea` (`0.7790`) and `village_weaver` (`0.9456`); `inst_ffc959ee2ab0581d19f5` (fold 0, 12.7s) triggers both `village_weaver` (`0.8412`) and `common_bulbul` (`0.8385`).
- **Extreme XC false negatives:** `inst_604b89f9d6528e452c04` (`red_billed_quelea`, 65.0s, `p=0.0242`), `inst_8cb1292be52c93d96f82` (`red_billed_quelea`, 124.3s, `p=0.0366`), `inst_e3fe77583d5819cbad31` (`village_weaver`, 154.0s, `p=0.1037`), `inst_31cc0af5c7ad84516ff6` (`common_bulbul`, 9.5s, `p=0.0592`).
- **Extreme ESC-50 false positives:** `inst_70ba97f2ef976b00863e` (`0.9826` Quelea, `0.9966` Weaver), `inst_b8e3da75f6b95541874e` (`0.9626` Quelea, `0.9973` Weaver, `0.9695` Bulbul), `inst_69e1aa0be3ff08d0ee1e` (`0.9888` Bulbul).

---

## 7. Scientific Recommendation

1. **Suitable for continued research and prototyping:** **YES.** The Phase 4 CRNN + mean-MIL baseline clearly outperforms all 10 non-species shortcut baselines within Xeno-canto (even the full shortcut union by `+0.15969` Macro-AP, CI `[+0.02822, +0.29371]`) and achieves solid discrimination for `village_weaver` (AP `0.825`) and `common_bulbul` (AP `0.802`).
2. **Ready for an additional validation / iteration stage (with explicit improvements):** **YES**, specifically to address (a) ESC-50 / out-of-distribution non-bird noise rejection (hard negatives / non-bird background training exposure policy decision), (b) `red_billed_quelea` positive-data scarcity (`n=41` XC positives), and (c) calibration & stream-level error analysis.
3. **Suitable for field deployment without further improvement:** **NO.** `198.9–379.3` false positives per hour on non-bird ESC-50 environmental audio (`27.6%–52.7%` FPR) and `43.35%` Rwandan recall for `red_billed_quelea` are far outside acceptable field-monitoring operating regimes.
