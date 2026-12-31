# BioCASE v2.9.0 — Native TensorFlow/Keras SE-Free ReLU6 BioCASENet & Full-Model QAT

**Branch:** `feat/v290-biocasenet-keras-qat` (off `main` at `9e7a4ce`)  
**Status:** **IMPLEMENTATION & CI-VERIFIED — KAGGLE 3-SEED TRAINING PENDING CREDENTIALS**  
**Governance:** `kd_used: false`, `frozen_teacher_used: false`, `fold_excluded_teacher_started: false`, `locked_test_used: false`, `hardware_decision.owner_approved: false`, overlay v2.1.0 SHA-256 `add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`.

---

## 1. Honest Execution Status

- **Kaggle training NOT yet executed:** This local Windows environment does not have the `kaggle` CLI or Kaggle credentials (`~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, or `KAGGLE_API_TOKEN`) configured. No training results, Macro AP, or Macro F1 scores are fabricated or extrapolated.
- **No historical leakage reused:** Neither the leaked frozen teacher (`teacher-second-order-leak`) nor fold-excluded teacher training is invoked.
- **Acceptance targets unchanged:** Formal full-INT8 target remains `Macro AP >= 0.90` and strictly nested `Macro F1 >= 0.90` (mean over 3 independent seeds, no scored-fold checkpoint selection), plus `max_abs_lsb <= 1` parity against pinned TFLite Micro (`0afb6241`).

---

## 2. What Was Implemented & Verified

1. **Native TensorFlow/Keras SE-free, ReLU6-only `BioCASENet` + Genuine Full-Model QAT (`src/biocase_v290/biocasenet_keras.py`):**
   - Mirrors `src/biocase_training/models/student/compact_audio.py` in NHWC Keras 3/2-compatible layers.
   - Supports both stem variants with identical blocks, depths, widths, and folded parameter count:
     - `biocasenet_std_stem` (`stride=(1, 2)`)
     - `biocasenet_2x2_stem` (`stride=(2, 2)`)
   - Genuine weight + activation + analytical BN-folded QAT using native `tf.quantization.fake_quant_with_min_max_vars` and `tf.quantization.fake_quant_with_min_max_vars_per_channel` (including transpose handling for `DepthwiseConv2D` `[kH, kW, C_in, 1]` kernels and Keras 3 `dw.kernel` compatibility).
   - `export_biocasenet_qat_to_int8_tflite(...)` embeds learned `(min_val, max_val)` constants directly into the exported graph before `TFLITE_BUILTINS_INT8` conversion and programmatically verifies that learned I/O quantization `(scale, zero_point)` parameters survive into the final FlatBuffer (`io_scales_survived: true`).
   - Verified locally in `tests/test_v290_biocasenet_keras_qat.py` (`3/3` passed: zero float tensors, zero `RELU_0_TO_1`, zero `HARD_SWISH`, zero `MUL`, `INT32` biases, `io_scales_survived: true`).

2. **Analytical Complexity Comparison (`128 × 301 × 3` NHWC input, `width_mult=1.0`, `emb_dim=320`):**

| Variant | Stem Stride | Stem Output Shape | Stem Output INT8 (B) | Peak Pair Act INT8 (B) | Total MACs | Folded Params |
|---|---|---|---:|---:|---:|---:|
| `biocasenet_std_stem` | `(1, 2)` | `[128, 151, 32]` | `618,496` | `1,855,488` | **`350.96 MMACs`** | `719,715` |
| **`biocasenet_2x2_stem`** | **`(2, 2)`** | **`[64, 151, 32]`** | **`309,248` (-50%)** | **`927,744` (-50%)** | **`175.48 MMACs` (-50%)** | `719,715` |

3. **Resumable Leak-Free Kaggle Experiment Runner (`scripts/run_v290_biocasenet_keras_qat_kaggle.py`):**
   - Runs both `biocasenet_std_stem` and `biocasenet_2x2_stem` across seeds `[202604, 202605, 202606]` and 5 grouped outer folds.
   - Fresh leak-free FP32 baseline (`epochs=40`, fixed-epoch EMA, per-window 3-way sigmoid, deterministic `"mean"` pooling over real windows only, per-species MixUp, zero KD).
   - Transfers trained FP32 weights into genuine native Keras QAT, runs stratified training-only observer calibration warmup, fine-tunes (`qat_epochs=10`, fixed-epoch EMA), exports full-INT8 FlatBuffers, verifies learned scale survival, and validates **every** exported model against pinned TFLite Micro (`0afb6241`) with `tolerance_lsb=1`.

4. **CI Pinned-TFLM Full-Size Verification (`tools/tflm_host_validator/verify_biocasenet_qat_tflm.py`):**
   - Wired into `.github/workflows/tflm_host_validation.yml` to export and validate both full-size `[1, 128, 301, 3]` variants (`std 1×2` and `2×2` stem) in pinned TFLM `0afb6241` on every PR.

---

## 3. Exact Kaggle Command Once Credentials Are Available

```bash
python scripts/run_v290_biocasenet_keras_qat_kaggle.py \
  --input-root /kaggle/input \
  --output-dir /kaggle/working/biocase_v290_bcn_qat \
  --variants biocasenet_std_stem,biocasenet_2x2_stem \
  --seeds 202604,202605,202606 \
  --fp32-epochs 40 \
  --qat-epochs 10 \
  --batch-size 20 \
  --lr 9e-4 \
  --qat-lr 1e-4 \
  --max-cal-samples 240
```

Outputs a public-safe `biocasenet_keras_qat_summary.json` (keeping OOF Parquets and checkpoints out of Git).
