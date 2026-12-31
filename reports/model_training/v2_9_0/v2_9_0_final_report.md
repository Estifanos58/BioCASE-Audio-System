# BioCASE v2.9.0 — Audit, Fixes, and Leak-Free Development Experiments Report

**Branch / PR:** `feat/v290-audit-and-training` — https://github.com/Estifanos58/BioCASE-Audio-System/pull/47  
**Baseline `main` commit:** `e01375e2fdae79bf975f990d1d0692c08c604b30`  
**Overlay v2.1.0 SHA-256 (verified):** `add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`  
**Authorization:** `configs/training/v2_9_0/authorization.yaml` (approved by Estifanos Kebede, `2026-12-31`; `allow_kd_on_unknown_hard_labels: false`; `locked_test_access_authorized: false`; `hardware_decision.owner_approved: false`)  
**GPU-hours used:** `~3.13 / 25.0` GPU-hours (`21.87` GPU-hours remaining)

---

## 1. Executive Verdict

- **Formal Target (`full-INT8`, within-XC Macro AP ≥ 0.90, nested Macro F1 ≥ 0.90, mean over ≥ 3 seeds, leak-free):** **NOT MET**.
- **Trustworthy Baseline Established:** Eliminating scored-fold best-epoch selection (C), second-order teacher leakage (H), untrained softmax attention (A), repeat-to-6 padding (B), and single-seed reporting exposed why historical v2.8.0 scores (`0.965 / 0.911` FP32, `0.958 / 0.894` INT8) were optimistic:
  - **`E1_no_kd` (leak-free 3-seed HEADLINE):** `FP32 = (0.92115 ± 0.00652, 0.82171 ± 0.02103)` → `INT8 = (0.82594 ± 0.01831, 0.71021 ± 0.03359)`.
  - **`E1_frozen_kd` (`teacher-second-order-leak`, diagnostic only):** `FP32 = (0.94894 ± 0.00978, 0.87001 ± 0.01004)` → `INT8 = (0.86939 ± 0.04611, 0.75391 ± 0.06424)`.
  - **`E3_mbv3s_relu6_all` (leak-free 3-seed, `1.74 MB`, zero `HARD_SWISH`):** `FP32 = (0.88852 ± 0.00993, 0.77944 ± 0.01456)` → `INT8 = (0.51540 ± 0.04772, 0.39513 ± 0.01618)`.
- **Key Quantization Observation (hypothesis, NOT proven):** Removing all 19 `Hardswish` layers from MobileNetV3-Small (`ReLU6-all`) eliminated the `HARD_SWISH` op (`7` ops, `1.74 MB`, `0` float tensors), yet zero-epoch PTQ **still collapsed** (`-0.373` AP / `-0.384` F1_n). Squeeze-and-Excite (`MUL`) activation shift is a leading **unproven hypothesis**; other causes (e.g., depthwise/channel range mismatch or activation clipping) have not yet been isolated by ablation.
- **Deployment Parity Gate (`max_abs_lsb <= 1`):** **FAIL — BLOCKS DEPLOYMENT CLAIMS** on both historical v2.8.0 exports (all 6 `parity_lte_1lsb: false`, max LSB `3–42`) and real v2.9.0 `E1` exports:
  - `e1_no_kd` `s202604/f0`: **`FAIL`** (`max=28`, elem mean `4.7302`, p95 `15.0`, p99 `27.25`, legacy win-max mean `6.5476`, `1/126` flips, `arena=1,438,064 B`, `input_mutated=true`).
  - `e1_frozen_kd` `s202604/f0`: **`FAIL`** (`max=17`, elem mean `3.4365`, p95 `10.0`, p99 `16.0`, legacy win-max mean `5.2143`, `3/126` flips, `arena=1,438,064 B`, `input_mutated=true`).

---

## 2. Phase 1 Audit Summary (Claims A–J)

| ID | Verdict | Summary & Evidence | Severity | Fix Status (PR #47) |
|---|---|---|---|---|
| **A** | **Bug** | 1-window training bags give softmax attention **zero gradient** (`[0,0,0,0]`) in v2.2/v2.4/v2.8; eval uses untrained attention. | Critical | Fixed in `src/biocase_v290/core.py` (`build_v290_student` per-window 3-way sigmoid + deterministic pooling). |
| **B** | **Bug** | INT8 repeat-pads to 6 windows; FP32 uses real `N_w`. Reproduced `max\|emb_real - emb_pad\| = 0.6614`. | Critical | Fixed (`pool_window_logits_numpy` / `_torch`, masked real windows only; tested 1, 2, 3, 6). |
| **C** | **Bug** | Best epoch selected on the same held-out fold that is then scored (`v2.4`, `v2.8`). Report falsely calls it "inner-val". | Critical | Fixed (`ModelEMA` with fixed predeclared epoch count; zero scored-fold selection). |
| **D** | **Bug** | "KD-QAT" fake-quantizes weights only; `act_clip_ema` clamps input only and discards `clip_val`. | High | Primitive classes implemented in `src/biocase_v290/core.py` (`FakeQuantAct`, `FakeQuantConv2dBN`, `FakeQuantLinear`), **NOT yet integrated into the full-model training loop**. |
| **E** | **Bug** | Hard-label mask zeroes KD on unknown species; MixUp `mt * mt[perm]` erases supervision when known positives differ. | High | Fixed (`mixup_batch_v290` per-species truth table + prob-space teacher mixing; `compute_kd_loss_v290`). |
| **F** | **Limitation** | Max 6 evenly spaced windows cached; 1 random window gets recording label. | Medium | Documented for E2 ablation. |
| **G** | **Bug** | INT8 calibration uses window index `0` only (`v2.5–v2.8`). | Medium | Fixed (`select_stratified_calibration_windows` across species, window positions, & ESC-50 train bg). |
| **H** | **Bug** | Frozen teachers for training folds were trained with the student's held-out fold labels (second-order leakage). | Critical | Fixed (`teacher_leak_label` enforcement; `E1_no_kd` headline, `E1_frozen_kd` labelled). |
| **I** | **Bug** | Stage C/E in v2.8 build student before `torch.manual_seed`. | Medium | Fixed (`seed_everything_v290` before model init). |
| **J** | **Bug** | `parity_lte_1lsb: false` on all 6 real v2.8 exports, omitted from report; "mean LSB" averages per-window maxima. | High | Fixed (`compute_lsb_parity_stats` true elementwise stats + `evaluate_parity_gate`). |

Additional findings: stale claims in `v2_8_0_report.md`, preprocessing/firmware contract mismatch (documented in `docs/v290_firmware_feature_contract.md`), mock-only parity/QAT tests, logit-space MixUp, single-seed v2.8 runs, threshold grid inconsistency, TFLM `input_mutated_by_invoke: true`, and bare `pass` blocks in pipeline stages 2/5b.

---

## 3. Phase 2 CI Verification

- **Relocation fix (`ad813db`):** Moved v2.9.0 module to `src/biocase_v290/` so `src/biocase_training/**/*.py` fingerprint (`49c1900f564dfa1e`) remained byte-for-byte unchanged.
- **GitHub Actions CI on PR #47 final report commit (`3255c23`):**
  - `Repository tests` (push `52971477318` `4m31s`, pull_request `52971483284` `4m53s`): **PASS**.
  - `TFLite Micro host validation` (push `52971477438` `2m59s`, pull_request `52971483180` `2m15s`): **PASS**.
- **Smoke Test v5 (`estifanoskebede/biocase-v2-9-0-smoke-test`):** **COMPLETE** (`160.5s` post-caching, single-subgraph `4,745,944` B full-INT8, `0` float tensors, `0` `RELU_0_TO_1`). Root cause of v1–v3 `SIGFPE`: importing `tensorflow` before PyTorch CUDA RNG calls on `torch 2.11.0+cu130` / TF `2.21.0`; fixed in `4c88055`.

---

## 4. Phase 3 Verified Experiment Results

All runs use: overlay v2.1.0, 5 grouped folds, seeds `[202604, 202605, 202606]`, per-window 3-way sigmoid + `"mean"` pooling over real windows only, fixed 25 epochs + `ModelEMA`, per-species MixUp, stratified 240-window calibration (training folds only), strictly nested thresholds, `locked_test_used: false`, `hardware_owner_approved: false`.

| Experiment | Model / Mode | INT8 Size | Ops | Leak-Free? | FP32 Macro AP | FP32 Macro F1_n | INT8 Macro AP | INT8 Macro F1_n | Runtime (h) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| **`E1_no_kd` (HEADLINE)** | `MBV3-Large` (`ReLU6-HS`) | `4.53 MB` | 8 | **Yes** | **`0.92115 ± 0.00652`** | **`0.82171 ± 0.02103`** | **`0.82594 ± 0.01831`** | **`0.71021 ± 0.03359`** | `0.93` |
| `E1_frozen_kd` (diag) | `MBV3-Large` (`ReLU6-HS`) | `4.53 MB` | 8 | No (`teacher-second-order-leak`) | `0.94894 ± 0.00978` | `0.87001 ± 0.01004` | `0.86939 ± 0.04611` | `0.75391 ± 0.06424` | `0.94` |
| `E3_mbv3s_relu6_all` | `MBV3-Small` (`ReLU6-all`) | **`1.74 MB`** | 7 | **Yes** | `0.88852 ± 0.00993` | `0.77944 ± 0.01456` | `0.51540 ± 0.04772` | `0.39513 ± 0.01618` | `0.53` |

### Per-Species Breakdown (3-Seed Mean, Within-Xeno-canto)

| Experiment | Species | FP32 AP | INT8 AP | Δ AP (PTQ) | INT8 F1_n |
|---|---|---:|---:|---:|---:|
| `E1_no_kd` | `red_billed_quelea` | `0.86706` | `0.66526` | `-0.20180` | `0.55459` |
| `E1_no_kd` | `village_weaver` | `0.92092` | `0.85335` | `-0.06757` | `0.71823` |
| `E1_no_kd` | `common_bulbul` | `0.97548` | `0.95922` | `-0.01627` | `0.85781` |
| `E1_frozen_kd` | `red_billed_quelea` | `0.91212` | `0.74694` | `-0.16518` | `0.62125` |
| `E1_frozen_kd` | `village_weaver` | `0.94698` | `0.89047` | `-0.05651` | `0.75895` |
| `E1_frozen_kd` | `common_bulbul` | `0.98772` | `0.97076` | `-0.01696` | `0.88153` |
| `E3_mbv3s_relu6_all` | `red_billed_quelea` | `0.81984` | `0.32461` | `-0.49523` | `0.23400` |
| `E3_mbv3s_relu6_all` | `village_weaver` | `0.89503` | `0.42250` | `-0.47253` | `0.33975` |
| `E3_mbv3s_relu6_all` | `common_bulbul` | `0.95069` | `0.79910` | `-0.15159` | `0.61166` |

### Zero-Training Diagnostics (`v290_e1_diagnostics_report.json`, 6,267.4s, no training)
- **ESC-50 eval FP (`/295`, untouched folds 4–5) & Rwandan recall (diagnostic only):**
  - `E1_no_kd`: ESC-50 FP `(0,0,3)`, `(0,0,2)`, `(0,0,0)`; RW recall Q `0.803–0.915`, W `0.803–0.839`, B `0.857–0.934`.
  - `E1_frozen_kd`: ESC-50 FP `(0,0,0)` on all 3 seeds; RW recall Q `0.906–0.947`, W `0.862–0.909`, B `0.873–0.913`.
- **Paired cluster bootstrap (`overlay_group_id`, `n_groups=288`, `1000` resamples):**
  - `E1_frozen_kd − E1_no_kd` (3-seed mean): FP32 AP **`+0.01975 [+0.00598, +0.03236]`** (`p>0=0.9950`); INT8 AP **`+0.05163 [+0.01318, +0.09201]`** (`p>0=0.9980`).
  - `INT8 − FP32` is significantly negative on **every** seed (`p>0 = 0.0000–0.0080`).
- **FP32-to-INT8 gap analysis (`e1_no_kd` `s202604/f0`, `746` real val windows):**
  - Stratified 240-window calibration: logit MAE **`0.47754`**, max `3.27982`, corr `(0.941, 0.936, 0.953)`.
  - First-window-only calibration: logit MAE **`0.53838`** (`+12.7%` worse), max `3.55622`, corr `(0.937, 0.932, 0.946)`.
  - Top 10 highest-error intermediate tensors: **all 10 are residual `ADD` tensors** (`mae = 3.82–4.89`, `max_abs = 31.86–55.10`, `scale = 0.375–0.602`).
- **Descriptive pooling comparison (3-seed mean, `descriptive_only_do_not_pick_on_scored_folds`):**
  - `E1_no_kd`: `mean` `(0.92115/0.82171 FP32, 0.82594/0.71021 INT8)` vs `log_mean_exp` `(0.91435/0.80242, 0.82322/0.70955)` vs `max` `(0.89334/0.77346, 0.80287/0.70608)`.
  - `E1_frozen_kd`: `mean` `(0.94894/0.87001, 0.86939/0.75391)` vs `log_mean_exp` `(0.94822/0.85403, 0.86964/0.75073)` vs `max` `(0.93427/0.84876, 0.84823/0.74895)`.
- **Tiny weight+activation+INT32-bias BN-folded QAT export proof:** `tflite_bytes=2488`, `float_tensor_count=0`, `int8` I/O, `max_abs_diff_fq_vs_tflite_int8=0.02571`, `mean_abs_diff=0.00864`.

### Not Run / Blocked & Why
- `e3_mbv3s_minimal` (`tf_mobilenetv3_small_minimal_100.in1k`): failed in `onnx2tf` (`Conv2dSame` layout mismatch `[3,64,151,17]` vs `[3,3,16,1]`).
- `E0` (v2.8 checkpoint re-scoring), `E2` (cumulative training-signal ablations), fold-excluded teachers (~10 GPU-hours), and genuine weight+activation BN-folded QAT fine-tuning: not run (awaiting owner approval; see `docs/v290_qat_integration_proposal.md`).
- Physical ESP32-S3 profiling: unmeasured (`hardware_decision.owner_approved: false`).

---

## 5. Recommended Next Steps (`21.87` GPU-hours left)
1. **Test SE-free / `ReLU6`-only `BioCASENet` (`0.88 MB`, 6 ops, zero `HARD_SWISH`, zero `MUL`)** under the exact leak-free v2.9.0 3-seed protocol (it showed only `-0.0013` F1 PTQ drop and `3–4` LSB parity in v2.8.0).
2. **Apply genuine weight+activation BN-folded QAT (`src/biocase_v290/core.py`)** to eliminate the Quelea PTQ collapse on `E1_no_kd` / `BioCASENet`.
3. **Train fold-excluded teachers (~10 GPU-hours)** if aiming to reclaim the `+0.028` AP / `+0.048` F1_n KD gain in a strictly leak-free headline model.
