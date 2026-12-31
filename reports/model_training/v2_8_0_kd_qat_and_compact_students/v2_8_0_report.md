# BioCASE v2.8.0 — Actual-Model TFLM Parity Audit, KD-Guided QAT & Compact Student Architecture Search

**Status:** COMPLETED ON KAGGLE TESLA T4 GPU (commit `3c9940c`, kernel v4)  
**Kaggle Kernel:** https://www.kaggle.com/code/estifanoskebede/biocase-v2-8-0-kd-qat-and-compact-students  
**Archive (local/Kaggle, not committed):** `biocase_v280_results.tar.gz` (`209,987,487` B, SHA-256 `6a14e02b78b23ca112a63a3ab15f971aaa826e51493c0c601665d2b2b431a9e4`)  
**Runtime:** `22,533.1s` (6h 16m compute; `23,288s` total notebook)  
**Governance:** `locked_test_used: false`, `hardware_owner_approved: false`, frozen v2.2.0 `EXP-05b` teacher & v2.4.0 `V240-08` FP32 checkpoints untouched.  
**Authorization:** `configs/training/v2_8_0_kd_qat_and_compact_students/authorization.yaml` (Estifanos Kebede, `2026-12-29`).

---

## 1. Executive Summary

- **New all-time best full-INT8 model (TFLM-compatible, 0 `RELU_0_TO_1`, 0 float tensors):** **`V280-MBV3L-KDQAT-w8`**
  - **`Macro-AP = 0.95761`** (`+0.00862` vs v2.7.0 `0.94899`, `+0.01262` vs v2.5.0 `0.94499`)
  - **`Macro-F1_nested = 0.89402`** (`+0.02372` vs v2.7.0 `0.87030`, **`+0.00947` vs historical best v2.5.0 `0.88455`**, only **`-0.00598`** from `0.90`!)
  - **Quelea F1_nested jumped to `0.88095`** (`+0.0455` over v2.7.0 `0.83544`)
  - **`ESC-50 FP / 295 = (0, 0, 0)`** (`0.00` FP/hr)
- **Best sub-1 MB compact model (custom architecture):** **`V280-E1_biocase_net_v1_wkd`** (`BioCASENet`, trained from scratch)
  - **`746,340` params, `926,304` B (`0.88 MB`, 5.3× smaller than MobileNetV3-Large)**, **only 6 TFLM-native ops** (no `HARD_SWISH`, no `MUL`, no `RELU_0_TO_1`)
  - PTQ: `FP32 = (0.91962, 0.83991)` → `INT8 = (0.91579, 0.83862)` (`-0.00129` F1 drop!)
  - With 8-ep KD-guided QAT (`Stage D`): **`INT8 = (0.91812 AP, 0.85054 F1_n)`**, Quelea F1 `0.79487`, Bulbul `0.91009`, ESC-50 `(0, 1, 0)`
  - With `3ch_64` feature ablation (`Stage E`, `0.88 MB`): **`INT8 = (0.92711 AP, 0.84571 F1_n)`**, Quelea F1 **`0.80000`**, Bulbul **`0.91532`**, **`ESC-50 = (0, 0, 0)`**
- **Highest-potential `< 2 MB` candidate for v2.9.0:** **`V280-B1_mobilenetv3_small_relu6_wkd`** (`1.88 MB` INT8, `1,652,260` params) hit **`FP32 AP = 0.96957` (higher than `V240-08` `0.96563`!)** and **`FP32 F1_n = 0.89598`**, but 0-epoch PTQ collapsed (`0.379 / 0.278`, `ESC-50 = 136/147/236`) due to uncalibrated `HARD_SWISH`/SE activation shift. Running `V280-MBV3L-KDQAT-w8`'s winning KD-QAT recipe on `MBV3-Small` is the #1 next experiment.

---

## 2. Actual-Model TFLite vs Pinned TFLite Micro (`0afb6241`) Parity Audit

*(All runs executed on real exported `f0` FlatBuffers, `host_linux_x86_64_tflite_micro_0afb6241`, **not** synthetic CI models. Physical ESP32-S3 remains `UNMEASURED`.)*

| Model (`f0` real export) | Input Shape | Enc Arena (B) | Head Arena (B) | Enc Host ms | Head Host ms | Enc Max / Mean LSB | Head Iso / E2E LSB | Max Prob Diff | Flips | Error Checks |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---|
| `stage_a` `V240-08` ReLU6 PTQ | `[1,128,301,3]` | `1,437,952` | `18,528` | `1,526.9` | `0.84` | `41` / `22.31` | `1` / `7` | `0.0472` | **`1 / 24`** | PASS |
| **`V280-MBV3L-KDQAT-w8`** | `[1,128,301,3]` | `1,437,952` | `18,528` | `1,528.0` | `0.93` | `39` / `24.43` | `1` / `6` | `0.0360` | **`0 / 18`** | PASS |
| `V280-MBV3L-KDQAT-w12-act` | `[1,128,301,3]` | `1,437,952` | `18,528` | `1,512.5` | `0.88` | `42` / `22.43` | `0` / `7` | `0.0573` | **`0 / 18`** | PASS |
| **`V280-E1` `BioCASENet` PTQ** | `[1,128,301,3]` | `2,566,544` | **`6,496`** | `3,056.6` | **`0.16`** | **`3` / `2.09`** | **`0` / `1`** | **`0.0095`** | **`0 / 18`** | PASS |
| **`V280-E1` `BioCASENet` KD-QAT** | `[1,128,301,3]` | `2,566,544` | **`6,496`** | `3,025.1` | **`0.15`** | **`4` / `2.43`** | `1` / `1` | **`0.0078`** | **`0 / 18`** | PASS |
| `V280-A2` `MobileNetV2-0.50` | `[1,128,301,3]` | **`1,038,640`** | `18,528` | **`681.1`** | `0.84` | `14` / `8.26` | `1` / `4` | `0.0185` | **`0 / 18`** | PASS |

**Key parity findings:**
1. **`input_mutated_by_invoke: true`** occurred on **every single real encoder and MIL head** — proving our `main.cc` input-restoration fix is mandatory for both host validation and real ESP32-S3 firmware.
2. **Isolated MIL head parity is `0–1` LSB on every real model** (bit-exact or ±1 LSB).
3. **Encoder LSB accumulation tracks architecture depth and `HARD_SWISH`/`MUL` ops:** `BioCASENet` (6 ops, no `HARD_SWISH`/SE) achieves **`3–4` LSB max / `2.1` mean** (`0/18` flips, `0.0078` max prob diff), `MobileNetV2-0.50` (6 ops) gets `14` LSB, and `MobileNetV3-Large` (8 ops, deep SE/`HARD_SWISH` stack) gets `39–42` LSB (`1/24` flips on PTQ, `0/18` on both KD-QAT models).
4. **PSRAM is mandatory for all tested models:** Every encoder arena (`1.04–2.57 MB`) exceeds `256 KB` internal SRAM, and fits comfortably inside the `8 MB` PSRAM on `ESP32-S3-DevKitC-1 N8R8`.

---

## 3. Complete Pareto Leaderboard (Leak-Free Nested OOF, Full-INT8, Zero Float Fallback)

| Candidate | Family / Mode | Params | Pretrained | INT8 Bytes (MB) | Enc Ops | FP32 AP / F1_n | **INT8 AP** | **INT8 F1_n** | Q / W / B F1_n | RW Recall (Q/W/B) | ESC-50 FP/295 |
|---|---|---:|---|---:|---:|---|---:|---:|---|---|---|
| v2.5.0 `MBV3L` PTQ *(has `RELU_0_TO_1`)* | Baseline | `4.37M` | Yes | `4,917,688` (`4.69`) | 9* | — | `0.94499` | `0.88455` | `0.835/0.883/0.936` | `0.958/0.933/0.919` | `(0, 0, 0)` |
| v2.6.0 `MBV3L` STE-QAT *(no KD)* | Baseline | `4.37M` | Yes | `4,918,232` (`4.69`) | 8 | `0.96095 / 0.87492` | `0.93209` | `0.86927` | `0.840/0.875/0.893` | `0.958/0.920/0.921` | `(0, 0, 0)` |
| v2.6.0 `MBV2-1.0` STE-QAT *(no KD)* | Baseline | `~2.3M` | Yes | `2,877,248` (`2.74`) | 6 | `0.94368 / 0.86548` | `0.93766` | `0.86075` | `0.780/0.874/0.928` | `0.861/0.934/0.905` | `(0, 0, 1)` |
| v2.7.0 / Stage A `MBV3L` ReLU6 PTQ | Baseline | `4.37M` | Yes | `4,918,232` (`4.69`) | 8 | `0.96230 / 0.90021` | `0.94899` | `0.87030` | `0.835/0.855/0.920` | `0.952/0.906/0.935` | `(0, 0, 0)` |
| **`V280-MBV3L-KDQAT-w8`** | **Stage B** | `4.37M` | Yes | `4,918,232` (`4.69`) | 8 | `0.96485 / 0.91069` | **`0.95761`** | **`0.89402`** | **`0.881`/0.879/0.922** | `0.933/0.904/0.865` | **`(0, 0, 0)`** |
| `V280-MBV3L-KDQAT-w12-act` | Stage B | `4.37M` | Yes | `4,918,232` (`4.69`) | 8 | `0.96521 / 0.91150` | `0.92995` | `0.82793` | `0.682/0.878/0.924` | `0.912/0.898/0.900` | `(0, 0, 0)` |
| `V280-A1` `MBV2-0.35` | A / `3ch_128` | `564,068` | No† | `789,088` (`0.75`) | 6 | `0.64852 / 0.55383` | `0.64699` | `0.54252` | `0.436/0.540/0.652` | `0.176/0.739/0.671` | `(1, 4, 6)` |
| `V280-A2` `MBV2-0.50` | A / `3ch_128` | `855,620` | Yes | `1,138,672` (`1.09`) | 6 | `0.83097 / 0.77222` | `0.82395` | `0.74968` | `0.667/0.752/0.830` | `0.620/0.622/0.802` | `(0, 0, 1)` |
| `V280-A3` `MBV2-0.75` | A / `3ch_128` | `1,523,364` | No† | `1,911,664` (`1.82`) | 6 | `0.68990 / 0.55793` | `0.67693` | `0.55340` | `0.343/0.590/0.728` | `0.268/0.750/0.695` | `(0, 1, 1)` |
| **`V280-B1` `MBV3-Small` ReLU6** | **B / `3ch_128`** | `1,652,260` | Yes | **`1,968,256` (`1.88`)** | 8 | **`0.96957 / 0.89598`** | `0.37883`‡ | `0.27806`‡ | `0.105/0.325/0.404` | `1.000/0.999/1.000` | `(136,147,236)` |
| `V280-C1` `ResidualDSCNN-w96` | C / `3ch_128` | `193,812` | No | `263,312` (`0.25`) | 6 | `0.84703 / 0.74048` | `0.84210` | `0.71756` | `0.543/0.759/0.851` | `0.363/0.786/0.794` | `(0, 3, 2)` |
| `V280-D1` `BC-ResNet-4` | D / `3ch_64` | `85,492` | No | **`189,256` (`0.18`)** | 9 | `0.88107 / 0.73742` | `0.72116` | `0.49859` | `0.286/0.435/0.775` | `0.295/0.907/0.811` | `(1, 2, 0)` |
| **`V280-E1` `BioCASENet-v1`** | **E / `3ch_128`** | `746,340` | No | **`926,304` (`0.88`)** | **6** | `0.91962 / 0.83991` | `0.91579` | `0.83862` | `0.769/0.851/0.895` | `0.630/0.918/0.768` | `(0, 1, 0)` |
| **`V280-E1` `BioCASENet` KD-QAT** | **Stage D / `3ch_128`** | `746,340` | No | **`926,304` (`0.88`)** | **6** | — | `0.91812` | **`0.85054`** | **`0.795`/0.847/`0.910`** | — | `(0, 1, 0)` |
| **`V280-E` `BioCASENet` `3ch_64`** | **Stage E / `3ch_64`** | `746,340` | No | **`926,304` (`0.88`)** | **6** | `0.92737 / 0.84234` | **`0.92711`** | `0.84571` | **`0.800`/0.822/`0.915`** | — | **`(0, 0, 0)`** |
| `V280-E` `BioCASENet` `1ch_64` | Stage E / `1ch_64` | `~745K` | No | `925,728` (`0.88`) | 6 | `0.92530 / 0.83081` | `0.92534` | `0.81989` | `0.730/0.820/0.910` | — | `(0, 0, 0)` |

*† `timm` had no pretrained weights for `mobilenetv2_035` or `mobilenetv2_075`, explaining why both fell well below pretrained `mobilenetv2_050`.*  
*‡ `V280-B1` `MBV3-Small` 0-epoch PTQ suffered severe logit bias shift (`RW = 1.000`, `ESC-50 = 136/147/236`) despite **`0.96957` FP32 AP** — prime KD-QAT target for v2.9.0!*

---

## 4. Acceptance Criteria & Verdict

| Criterion | Required | Best v2.8.0 Result | Verdict |
|---|---|---|---|
| Beat historical INT8 `Macro-F1_nested` | `> 0.88455` | **`0.89402`** (`V280-MBV3L-KDQAT-w8`, `4.69 MB`) | **PASS (`+0.00947`)** |
| Formal `Macro-AP` | `>= 0.90` | **`0.95761`** (`MBV3L-KDQAT-w8`), **`0.92711`** (`BioCASENet 3ch_64`) | **PASS** |
| Formal `Macro-F1_nested` | `>= 0.90` | `0.89402` (`MBV3L-KDQAT-w8`, `-0.00598` short) | **NEAR-MISS (NOT MET)** |
| Smaller (`< 4.69 MB`) AND `> 0.88455` INT8 F1_n | Both | `BioCASENet-KDQAT`: `0.88 MB`, `0.85054` F1_n | **NOT YET MET** |
| Zero `RELU_0_TO_1` & zero float fallback | Yes | All 11 v2.8.0 models verified `0` float, `0` `RELU_0_TO_1` | **PASS** |
| Physical ESP32-S3 measurements | Board required | **UNMEASURED** (`owner_approved: false`) | **PENDING HARDWARE** |

### Exact Next High-ROI Steps (v2.9.0)
1. **Run 8-epoch KD-guided QAT** (exact `V280-MBV3L-KDQAT-w8` recipe: no input noise, no EMA clipping, aligned `EXP-05b` per-window KD, inner-val AP selection) on **`V280-B1_mobilenetv3_small_relu6_wkd`** (`1.88 MB`, **`0.96957` FP32 AP**) — strongest path to `< 2 MB` AND `≥ 0.90` INT8 Macro-F1!
2. **Try gentle LR / 2-seed KD-QAT on `V280-MBV3L-KDQAT-w8`** (`0.89402` → `≥ 0.90` requires just `+0.006` F1_n) and **8-ep KD-QAT on `BioCASENet (3ch_64)`** (`0.88 MB`, `0.92711` AP, `0.800` Quelea F1, `ESC-50 = (0,0,0)`).
3. **Physical board profiling** once `ESP32-S3-DevKitC-1 N8R8` + `PUI Audio DMM-4026-B-I2S-R` are purchased.
