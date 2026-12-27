# BioCASE v2.2.0 — Thesis-Ready Experimental Results & Provenance Package

**Champion Model:** `EXP-05b_convnext_small_fp32_esc50_hn` (unquantized **FP32**, 5-model ensemble)  
**Primary Objective:** Three-species avian acoustic detection (`red_billed_quelea`, `village_weaver`, `common_bulbul`), **Macro-F1 > 0.90** (vs. external ~0.89 benchmark from another method/project).  
**Status:** Development CV & one-shot Phase G locked-test evaluation **complete**. Model is **frozen**; no retraining, threshold tuning, quantization, or distillation has been performed.

---

## 1. Architecture, Features & Training Configuration

| Component | Specification |
|---|---|
| Backbone | `convnext_small.fb_in22k_ft_in1k` (`timm`, ImageNet-22k/1k visual pretraining only — **`documented_disjoint`**, zero audio archive overlap) |
| MIL Head | Gated attention-MIL (`Linear(768, 128) → Tanh → Linear(128, 1)` + softmax over windows) + `Dropout(0.3)` + `Linear(768, 3)` |
| Precision | Strictly unquantized **FP32** (`torch.float32`, verified across all 348 tensors per checkpoint, zero NaN/Inf) |
| Parameters | `49,555,556` per fold model (`198,222,224` bytes FP32); `247,777,780` for 5-fold ensemble (`991.11 MB` FP32) |
| Input Audio | `32,000 Hz` mono, `3.0 s` windows (up to `6` uniformly spaced windows per recording during evaluation) |
| Features | 3-channel 128-mel spectrogram: `[normalized log-mel, delta, delta-delta]`, `n_fft=1024`, `hop_length=320`, `fmin=100 Hz`, `fmax=14,000 Hz` |
| Loss & Regularization | Masked BCE with per-fold capped `pos_weight` + `focal_gamma=1.5`, SpecAugment, Mixup (`p=0.4`, `Beta(0.4, 0.4)`), gradient clip `2.0`, AdamW (`lr=1.5e-4`, `wd=1e-4`), CosineAnnealingLR (`15` epochs) |
| Seeds & Folds | Development CV: 5 grouped folds (`overlay_development_fold`, overlay v2.1.0), 2 seeds (`202604`, `202605`); exported champion ensemble: 5 fold checkpoints (`seed=202604`, folds `0..4`) |
| Frozen Thresholds | Derived strictly from Xeno-canto OOF (`xeno-canto_oof_only`, midpoint of optimal-F1 plateau): `red_billed_quelea=0.48`, `village_weaver=0.545`, `common_bulbul=0.58` |

---

## 2. Dataset, Cohorts & Leakage Controls

- **Dataset Release:** `run_20261220T071549Z` (manifest SHA-256: `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`).
- **Grouping Overlay:** v2.1.0 (`add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`) — recordist & session grouping within Xeno-canto development folds.
- **Development Training Cohorts (v2.2.0 Option B):**
  - `xeno-canto`: `1,004` recordings (`2,106` target rows: `462` pos, `1,644` clean neg) across 5 grouped folds.
  - `esc50` hard negatives: `487` clips (`esc50_fold` ∈ `{1, 2, 3}`), grouped atomically by `esc50_freesound_id` with **0 overlap** against untouched ESC-50 eval folds `{4, 5}` (`295` clips).
- **Zero-Shot Cross-Source Evaluation Cohorts (NEVER trained on):**
  - `rwtrain` / `rwtest` (`2,058` / `519` dev rows; `373` / `81` locked-test rows) — all Rwandan evaluation audio is strictly excluded from training.
- **Shortcut Validation (v2.1.0 Phase 4 Baseline):** Verified to beat all 10/10 non-species XC shortcut baselines (union delta `+0.15969`, 95% CI `[+0.02822, +0.29371]`).

---

## 3. Complete Controlled Experiment Progression (Development CV, Nested OOF Thresholds)

| Experiment | Macro-F1 (nested) | Micro-F1 | Macro-AP | ROC-AUC | Quelea F1 | Weaver F1 | Bulbul F1 | Quelea RW Rec | ESC-50 FP/hr (Q / W / B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *v2.1.0 Phase 4 Baseline (CRNN mean)* | *`0.69057`* | *`0.88034`* | *`0.70364`* | *`0.89919`* | *`0.5517`* | *`0.7622`* | *`0.7578`* | *`0.4335`* | *`198.9 / 275.3 / 379.3` (782 clips)* |
| `EXP-01_crnn_log_sum_exp_xc` | `0.68639` | `0.87417` | `0.75229` | `0.90994` | `0.5952` | `0.7491` | `0.7148` | `0.6426` | `175.7 / 200.1 / 439.3` |
| `EXP-01_crnn_top_k_mean_xc` | `0.69647` | `0.87607` | `0.75906` | `0.90643` | `0.6329` | `0.7649` | `0.6916` | `0.3992` | `97.6 / 163.5 / 319.7` |
| `EXP-01_crnn_attention_xc` | `0.70866` | `0.88177` | `0.76298` | `0.91292` | `0.6667` | `0.7174` | `0.7419` | `0.6863` | `183.1 / 241.6 / 532.1` |
| `EXP-02_crnn_attention_focal_pw_xc` | `0.68480` | `0.87369` | `0.74968` | `0.91569` | `0.5747` | `0.7143` | `0.7654` | `0.7414` | `197.7 / 253.8 / 517.4` |
| `EXP-04_crnn_attention_esc50_hn` | `0.56182` | `0.80009` | `0.61244` | `0.82730` | `0.4944` | `0.5409` | `0.6502` | `0.2300` | `12.2 / 29.3 / 43.9` |
| `EXP-05a_effnet_b2_fp32_esc50_hn` | `0.88275` | `0.94967` | `0.94616` | `0.97532` | `0.9114` | `0.8370` | `0.8998` | `0.8669` | `0.0 / 0.0 / 0.0` |
| **`EXP-05b_convnext_small_fp32_esc50_hn`** | **`0.91545`** | **`0.96534`** | **`0.96853`** | **`0.98506`** | **`0.9136`** | **`0.9046`** | **`0.9282`** | **`0.9715`** | **`0.0 / 0.0 / 0.0`** |

---

## 4. Clearly Separated Evaluation Metrics (Champion `EXP-05b`)

> **Never conflate these five evaluation regimes.** Each answers a distinct scientific question.

| Evaluation Regime | Scope & Role | Macro-F1 | Micro-F1 | Macro-AP | Macro-ROC-AUC | Key Per-Species Summary |
|---|---|---:|---:|---:|---:|---|
| **(A) Development CV (Primary Selection)** | Within-XC 5-fold grouped CV, nested OOF thresholds | **`0.91545`** | `0.96534` | `0.96853` | `0.98506` | Q: `0.9136`, W: `0.9046`, B: `0.9282` |
| **(B) Within-XC Locked Test (Headline Final)** | One-shot XC `locked_test` (`n=331` rows, `82+/83-`) | **`0.92389`** | `0.98187` | `0.97260` | `0.99216` | Q: `0.8333` (7+), W: `0.9583` (25+), B: `0.9800` (50+); 95% Macro-F1 CI `[0.80362, 0.98831]` |
| **(C) Pooled Locked Test (Secondary Diagnostic)** | All `locked_test` cohorts pooled (`n=1,199` rows) | `0.98310` | `0.98499` | `0.99868` | `0.99886` | Q: `0.9787`, W: `0.9865`, B: `0.9841` *(inflated by cross-cohort separation; NOT headline)* |
| **(D) Rwandan Cross-Source Recall (Zero-Shot)** | `locked_test` RW positives (`n=454` rows, never trained on) | *N/A (pos-only)* | *N/A* | *N/A* | *N/A* | Q: **`96.76%`** (179/185), W: **`99.38%`** (159/160), B: **`97.25%`** (106/109) |
| **(E) ESC-50 Background Rejection** | Dev untouched folds 4–5 (`295` clips, `0.41 h`) / Locked test (`138` clips, `0.19 h`) | *N/A (neg-only)* | *N/A* | *N/A* | *N/A* | Dev: `0/295` (`0.00 FP/hr` all 3); Locked test: Q `0/138` (`0.0`), W `2/138` (`10.43 FP/hr`), B `0/138` (`0.0`) |

---

## 5. Audit & Reconciliation of `v1_locked_test_contaminated: true`

- **Exact Origin:** `docs/V2_OWNER_SIGN_OFF_DECISIONS.md` (lines 12, 23) and `configs/training/v2_1_0_xc_primary/development_cv_policy.yaml` (line 19).
- **Exact Meaning:** It is a **group/stream-level** disclosure — **NOT** an `instance_id` overlap flag. Specifically:
  1. In Dataset v1's original split assignment, **all 21 multi-clip Rwandan streams** have *distinct* 3 s clips (`instance_id`s) appearing across `train`, `validation`, and `locked_test`.
  2. Dataset v1 also had `88/231` Xeno-canto recordists appearing across legacy splits.
- **Reconciliation with Verified Zero Dev/Locked-Test `instance_id` Overlap:**
  - Phase G strictly verified `dev_instance_ids & locked_test_instance_ids == ∅` (**0 exact audio clips shared**).
  - For **Rwandan audio**, `EXP-05b` **never trained on ANY Rwandan clip** (`rwandan_eval_cohort_training` was prohibited throughout v2.2.0), so the cross-split Rwandan stream contamination cannot leak training audio into `EXP-05b` — the `96.8%–99.4%` recall reflects genuine zero-shot transfer from Xeno-canto. (However, adjacent clips within the same Rwandan streams are correlated, so effective independent stream count is small.)
  - For **Xeno-canto**, grouping overlay v2.1.0 eliminated recordist/session leaks *within the 5 development folds* (`Macro-F1 = 0.91545`), while leaving the immutable Dataset v1 `locked_test` partition intact. Mild legacy XC recordist correlation between dev and `locked_test` cannot be ruled out without mutating Dataset v1.
  - **Bottom line:** No unbiased *leave-node-out* field claim can be made from Dataset v1 `locked_test` alone; both the dev CV (`0.91545`) and locked-test (`0.92389`, CI `[0.80362, 0.98831]`) results must be reported together with this exact caveat.

---

## 6. Explicit Unresolved Scientific & Provenance Concerns

1. **Small XC Quelea locked-test support (`n=7` positives, `5/7` detected):** Drives the wide 95% Macro-F1 bootstrap CI `[0.80362, 0.98831]`.
2. **Missing canonical audio:** `6` locked-test recordings lacked canonical 32 kHz audio files and were skipped without modification.
3. **Legacy Dataset v1 split metadata:** `v1_locked_test_contaminated: true` remains documented (no post-hoc re-splitting of `locked_test` is permitted).
4. **Short-clip ESC-50 background scope:** Evaluation covers `5.0 s` clips (`0.41 h` dev untouched, `0.19 h` locked test) sharing the 50 ESC-50 sound categories with training folds 1–3. Continuous unseen field ambient recordings are required before production deployment.
5. **External benchmark non-comparability:** The external `~0.89` benchmark came from a different method/project that was intentionally not inspected; it is cited only as an external reference target.
6. **Hardware deployment gap:** ConvNeXt-Small FP32 is far too large for direct microcontroller deployment (see `mcu_deployment_feasibility_assessment.md`).

---

## 7. Frozen Champion Archive & Provenance
- Local archive: `D:\Thesis\BioCASE-Kaggle-Results\biocase_v220_champion_frozen_archive.tar.gz` (accompanied by `biocase_v220_champion_manifest_sha256.json` covering all 5 checkpoints, OOF outputs, locked-test report/predictions/lock, and configs).
- Locked-test completion marker: `ONE_SHOT_LOCKED_TEST_COMPLETE.json` (`report_sha256 = ef0435974e4791583c7b1d3baba1af1205eed1f13bd34c2ddaa9ec9c1d6af0da`, `predictions_sha256 = 3ef6c73c76399a21dd8e5515f8e8f1421feb37974069aeb54e7229f5fe373cf9`).
- **Conclusion:** BioCASE v2.2.0 (`EXP-05b`) substantially outperforms the v2.1.0 Phase 4 baseline (`0.69057 → 0.91545` dev CV / `0.92389` XC locked test Macro-F1) and meets the `> 0.90` FP32 research target on both development CV and the one-shot XC locked test, while maintaining `96.8%–99.4%` zero-shot Rwandan recall and `0–10.4 FP/hr` on ESC-50 background audio.
