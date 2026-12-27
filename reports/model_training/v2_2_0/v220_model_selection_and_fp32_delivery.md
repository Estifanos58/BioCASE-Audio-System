# BioCASE v2.2.0 — Model Selection, Final FP32 Delivery & Locked-Test Approval Packet

**Status:** Development CV complete (`EXP-01` through `EXP-05`), winning FP32 model selected and packaged. **Locked test set NOT accessed (`locked_test_access: false`).**  
**Owner Authorization:** Option B (`EXP-01` through `EXP-05`), `configs/training/v2_2_0_improvements/`.  
**Kaggle Run:** https://www.kaggle.com/code/estifanoskebede/biocase-v2-2-0-experiments-kaggle (commit `25bca09b5bb41201ff58f1ac671da43b1222e334`, Tesla T4, total wall time `~11,008 s`).  
**Dataset Release:** `run_20261220T071549Z` (`bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`), Grouping Overlay v2.1.0 (`add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`).

---

## 1. Controlled Experiment Leaderboard (Nested OOF Thresholds, FP32)

All experiments used the exact same v2.1.0 5-fold group-stratified Xeno-canto splits (`overlay_development_fold`). For ESC-50 hard-negative experiments, ESC-50 was partitioned atomically by `esc50_freesound_id` into **487 train hard negatives (folds 1–3)** and **295 untouched held-out eval clips (folds 4–5)** with **0 overlap**.

| Experiment | Macro-F1 (nested) | Micro-F1 | Macro-AP | ROC-AUC | Quelea F1 | Weaver F1 | Bulbul F1 | Quelea RW Rec | ESC-50 FP/hr (Q / W / B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`EXP-05b_convnext_small_fp32_esc50_hn`** 🏆 | **`0.91545`** | **`0.96534`** | **`0.96853`** | **`0.98506`** | **`0.9136`** | **`0.9046`** | **`0.9282`** | **`0.9715`** | **`0.0 / 0.0 / 0.0`** |
| `EXP-05a_effnet_b2_fp32_esc50_hn` | `0.88275` | `0.94967` | `0.94616` | `0.97532` | `0.9114` | `0.8370` | `0.8998` | `0.8669` | `0.0 / 0.0 / 0.0` |
| `EXP-01_crnn_attention_xc` | `0.70866` | `0.88177` | `0.76298` | `0.91292` | `0.6667` | `0.7174` | `0.7419` | `0.6863` | `183.1 / 241.6 / 532.1` |
| `EXP-01_crnn_top_k_mean_xc` | `0.69647` | `0.87607` | `0.75906` | `0.90643` | `0.6329` | `0.7649` | `0.6916` | `0.3992` | `97.6 / 163.5 / 319.7` |
| `EXP-01_crnn_log_sum_exp_xc` | `0.68639` | `0.87417` | `0.75229` | `0.90994` | `0.5952` | `0.7491` | `0.7148` | `0.6426` | `175.7 / 200.1 / 439.3` |
| `EXP-02_crnn_attention_focal_pw_xc` | `0.68480` | `0.87369` | `0.74968` | `0.91569` | `0.5747` | `0.7143` | `0.7654` | `0.7414` | `197.7 / 253.8 / 517.4` |
| `EXP-04_crnn_attention_esc50_hn` | `0.56182` | `0.80009` | `0.61244` | `0.82730` | `0.4944` | `0.5409` | `0.6502` | `0.2300` | `12.2 / 29.3 / 43.9` |
| *v2.1.0 Phase 4 Baseline (CRNN mean, immutable)* | *`0.69057`* | *`0.88034`* | *`0.70364`* | *`0.89919`* | *`0.5517`* | *`0.7622`* | *`0.7578`* | *`0.4335`* | *`198.9 / 275.3 / 379.3` (782 clips)* |

### Key Scientific Takeaways
1. **Why the small 3-layer CRNN plateaued (`0.68–0.71`):** Under-capacity from scratch on only 41 Quelea positives. Adding ESC-50 hard negatives (`EXP-04`) reduced FP/hr dramatically (`532 → 44`) but collapsed recall (`Macro-F1: 0.709 → 0.562`).
2. **Why `EXP-05b_convnext_small_fp32_esc50_hn` broke past `0.90` Macro-F1 cleanly:** ImageNet-22k/1k visual pretraining (`convnext_small.fb_in22k_ft_in1k`) is **`documented_disjoint`** (zero Xeno-canto or ESC-50 audio pretraining overlap) and provides rich multi-scale time-frequency pattern extraction when paired with 3-channel 128-mel `[log_mel, delta, delta-delta]` spectrograms, attention-MIL pooling, focal/pos-weight loss, Mixup, SpecAugment, and leakage-safe ESC-50 hard negatives.

---

## 2. Selected Winning Model (`EXP-05b_convnext_small_fp32_esc50_hn`)

- **Architecture:** `convnext_small.fb_in22k_ft_in1k` + gated attention-MIL head (`src/biocase_training/export/convnext_fp32_inference.py`)
- **Precision:** Unquantized **FP32** (`torch.float32`, zero quantization/pruning)
- **Frozen XC-only thresholds:** `{"red_billed_quelea": 0.48, "village_weaver": 0.545, "common_bulbul": 0.58}`
- **OOF SHA-256:** `af8bb459ea96e24c2e27986fae3b157e379a39ddba21a4daaab5b114e45c5757` (`5,568` rows, `locked_test: 0`)

| Target Species | F1 (nested) | Precision | Recall | AP | ROC-AUC | Brier | CM (TN/FP/FN/TP) | Fold F1 (mean±std) | RW Recall (`tr`/`te`) | ESC-50 Eval (folds 4–5) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `red_billed_quelea` | **0.91358** | 0.92500 | 0.90244 | 0.95894 | 0.98825 | 0.02272 | 545 / 3 / 4 / 37 | 0.9127 ± 0.0492 | **0.9715 / 0.9714** | 0/295 (0.00%, 0.0 FP/hr) |
| `village_weaver` | **0.90459** | 0.93431 | 0.87671 | 0.96601 | 0.98035 | 0.05046 | 539 / 9 / 18 / 128 | 0.9073 ± 0.0194 | **0.9890 / 0.9944** | 0/295 (0.00%, 0.0 FP/hr) |
| `common_bulbul` | **0.92818** | 0.94030 | 0.91636 | 0.98066 | 0.98658 | 0.06290 | 532 / 16 / 23 / 252 | 0.9318 ± 0.0245 | **0.9755 / 0.9847** | 0/295 (0.00%, 0.0 FP/hr) |

> **Honest ESC-50 statistical caveat:** Untouched ESC-50 folds 4–5 comprise **295 clips (`0.4097` hours)**. Observing `0/295` FPs is a massive reduction over Phase 4 (`199–379 FP/hr`), but the upper 95% Clopper-Pearson confidence bound on FPR for `0/295` is `~1.2%` (`~9 FP/hr`), and folds 4–5 share the same 50 ESC-50 sound categories (different `esc50_freesound_id` recordings) as folds 1–3. Unbiased real-world field false-positive rate still requires continuous unseen ambient audio.

### Verified FP32 Checkpoints (`D:\Thesis\BioCASE-Kaggle-Results\v220_run_v3\biocase_v220_runs\EXP-05b_convnext_small_fp32_esc50_hn\`)
| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `model_s202604_f0_fp32.pt` | `198,368,035` | `3b1546125ce21ead696f96b897436eadbb5d7a7fbf9d166f3090db237f3f5699` |
| `model_s202604_f1_fp32.pt` | `198,368,035` | `d46b469a62fea241a6ceabdae5329105b80a573eaafcf8b37f6ee3f8ecbec286` |
| `model_s202604_f2_fp32.pt` | `198,368,035` | `191140105a138ff36ccfc8c802e6240d6424c76bbd932e56571de0695475db43` |
| `model_s202604_f3_fp32.pt` | `198,368,035` | `02e135f09a539d6b50169cb545dc60c761febffc82906321b741b6775ca4144f` |
| `model_s202604_f4_fp32.pt` | `198,368,035` | `3596739f0150baf8795da18694ca80f36dec9a75325e6be1e18bbd580550a44e` |

---

## 3. Separate Owner Authorization Gate for Phase G (One-Shot Locked-Test Evaluation)
The winning FP32 model, preprocessing, architecture, and thresholds above are now **frozen**.  
Per repository governance, the **locked test set has NOT been accessed**.

To execute the single, irreversible, one-shot locked-test evaluation on Kaggle and verify whether `Macro-F1 > 0.90` holds on the independent locked test set, explicit owner sign-off is required authorizing:
- One-shot evaluation of the frozen `EXP-05b_convnext_small_fp32_esc50_hn` 5-fold FP32 ensemble on `split_role == "locked_test"`.
- Zero further model selection, hyperparameter tuning, or threshold adjustment after viewing locked-test metrics.
