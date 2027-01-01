# BioCASE v2.10 — Data/Training Audit, MobileNetV2 QAT Implementation & Kaggle Execution Status

**Branch / PRs:**
- **PR #49** (`feat/v290-biocasenet-keras-qat` → `main`): https://github.com/Estifanos58/BioCASE-Audio-System/pull/49
- **PR #50** (`feat/v210-training-and-mobilenetv2` → `feat/v290-biocasenet-keras-qat` → `main`): https://github.com/Estifanos58/BioCASE-Audio-System/pull/50

**Governance:**
- `kd_used: false`, `frozen_teacher_used: false`, `bird_audio_pretrained_used: false` (ImageNet weights only)
- `locked_test_used: false`, `esc50_eval_folds_forbidden: [4, 5]`
- `hardware_decision.owner_approved: false`
- `parity_gate_tolerance_lsb: 1` (strictly preserved; BioCASENet 30/30 exports fail with `5–8 LSB` and remain a **deployment blocker**)
- Overlay v2.1.0 SHA-256: `add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8`

---

## 1. Data-Pipeline & Training Weaknesses Identified

1. **Quelea scarcity & extreme class imbalance (`pos_weight_cap=2.0`):**
   - Screen-complete Xeno-canto dev `red_billed_quelea` has only **`41` positives** vs **`548` negatives** (`raw neg/pos = 13.4:1`, even higher once ESC-50 train negatives are included) across `~20–24` recordist groups (`3–6` groups per fold under overlay v2.1.0).
   - `pos_weight_cap=2.0` severely underweights Quelea positives, directly contributing to the species gap in v2.9.0 BioCASENet 2×2 (`red_billed_quelea` TFLM AP/F1 = `0.69625 / 0.54340` vs `common_bulbul` `0.91911 / 0.83763`).
2. **Severe window under-sampling (`max_windows=6`, 1 random window/recording/epoch):**
   - Median XC recording duration is `31.86 s` (max `644.4 s`). Caching only `6 × 3 s = 18 s` uniformly and drawing a single random window per epoch leaves long recordings severely under-covered and frequently misses sparse vocalizations.
3. **Weak recording-level labels applied naively to single windows:**
   - Assigning a positive recording label to a single randomly drawn 3 s window injects false-positive supervision when that window is silent or background-only. Correct **multi-window MIL supervision** evaluates `K` real windows jointly and pools logits against the masked recording target.
4. **No waveform-level augmentation:**
   - v2.9.0 used spectrogram-only SpecAugment + MixUp. It lacked waveform-level background mixing (ESC-50 train folds `[1, 2, 3]` only), random gain, Gaussian noise, and circular temporal shift needed to combat background/noise-floor shortcuts.
5. **No pretrained representation in BioCASENet:**
   - Training 720K parameters from scratch on ~950 XC dev recordings per fold leaves a large representation gap (`0.803 / 0.703` INT8 vs `0.921 / 0.822` FP32 no-KD for ImageNet-pretrained `MobileNetV3-Large`).
6. **Why metadata-only reaches Macro AP `0.60896` within Xeno-canto:**
   - Per [DATASET_CONFOUNDING_AUDIT.md](../../../DATASET_CONFOUNDING_AUDIT.md), zero foreground vocalization audio achieves `0.60896` Macro AP (`common_bulbul = 0.86090`, `red_billed_quelea = 0.34571`, `village_weaver = 0.62027`) under recordist-disjoint overlay folds due to:
     - **Country/locality skew:** `common_bulbul` alone reaches **`0.83293`** AP (e.g., Morocco has 44 bulbul / 0 others; Portugal has 85 others / 0 targets; Ethiopia has 33 total and only 1 quelea).
     - **Low-activity background LTAS:** `red_billed_quelea` reaches **`0.409`** AP (5.9× prevalence `0.06961`).
     - **Codec/SR/channel skew:** `red_billed_quelea` XC dev positives are `97.6%` MP3 (`40/41`) and `85.4%` stereo (`35/41`).
     - **Metadata missingness:** `28.3%` of `bulbul` vs `17.8%` of `others` vs `2.4%` of `quelea` lack a recordist tag.
   - Audio models strictly never receive metadata; waveform background mixing + gain/noise augmentation directly reduces reliance on background LTAS/noise-floor shortcuts.

---

## 2. Implemented v2.10 Code & Architecture

| File | Purpose |
|---|---|
| `src/biocase_v290/biocasenet_keras.py` | Refactored existing working QAT layers into `get_keras_qat_layers()` (zero behavior change; reused by MobileNetV2 so there is **no competing QAT implementation**). |
| `src/biocase_v210/mobilenetv2_keras.py` | Native TensorFlow/Keras ImageNet-pretrained MobileNetV2 (`alpha=0.5`, `0.75`) with exact `correct_pad` / `VALID` stride-2 padding, optional removal of the heavy `1280`-channel final expansion conv (`emb_dim=256`), full-model QAT, and 64/64 topological intermediate scale survival audit. |
| `src/biocase_v210/training_v210.py` | Genuine `n_mels` (64 or 128) mel filterbanks (never averaging 128 bins), activity-aware multi-window slicing, `mean`/`max`/`mean_max`/`log_mean_exp` real-window pooling, ESC-50 train-only waveform augmentation, recordist-group-disjoint inner validation split, and Quelea-separate group-bootstrap CIs. |
| `scripts/run_v210_kaggle.py` | Staged resumable Kaggle GPU runner for Stage A (BioCASENet 2×2 ablations `A0..A6`), Stage B (all 4 pretrained MobileNetV2 configs + `mean` vs `mean_max`), and Stage C (3-seed native Keras QAT + canonical pinned TFLM `0afb6241` + parity audit). |
| `tests/test_v210_mobilenetv2_and_training.py` | Regression tests covering compact-head size bounds, real-window pooling, disjoint inner validation, bounded waveform augmentation, weight transfer, and full-INT8 MobileNetV2 QAT export. |

### Analytical Complexity of Pretrained MobileNetV2 Candidates (All < 2 MB & Fewer MACs Than BioCASENet 2×2)

| Model | Head | Params | Est. INT8 Weights | MMACs | vs BioCASENet 2×2 (`175.48 M`) |
|---|---|---:|---:|---:|---:|
| MobileNetV2 α=0.5, 128-mel | Compact (`emb=256`) | `514,315` | **`0.491 MB`** | **`68.74 M`** | **−60.8%** |
| MobileNetV2 α=0.5, 128-mel | Full `1280` | `682,251` | `0.651 MB` | `75.29 M` | −57.1% |
| MobileNetV2 α=0.5, 64-mel (genuine) | Compact (`emb=256`) | `514,315` | **`0.491 MB`** | **`34.37 M`** | **−80.4%** |
| MobileNetV2 α=0.75, 128-mel | Compact (`emb=256`) | `1,096,091` | **`1.045 MB`** | **`153.11 M`** | **−12.7%** |
| MobileNetV2 α=0.75, 128-mel | Full `1280` | `1,345,947` | `1.284 MB` | `162.94 M` | −7.1% |
| MobileNetV2 α=0.75, 64-mel (genuine) | Compact (`emb=256`) | `1,096,091` | **`1.045 MB`** | **`76.56 M`** | **−56.4%** |

*(Exact FlatBuffer `.tflite` sizes and pinned TFLM arena bytes will be measured in Stage C once Kaggle GPU quota resets.)*

---

## 3. Kaggle Execution Status — Genuine Resource Blocker

- **Authenticated CLI:** `D:\Thesis\.kaggle-venv\Scripts\kaggle.exe` (Kaggle CLI `2.2.6`, user `estifanoskebede`).
- **Blocker hit on 2027-01-01:** Pushing the Stage A & B GPU kernels returned:
  ```
  Kernel push error: Maximum weekly GPU quota of 30.00 hours reached.
  400 Client Error: Bad Request for url: https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel
  ```
- **Local hardware:** No local NVIDIA GPU (`nvidia-smi` not available; CPU-only TensorFlow host).
- **Exact commands to run as soon as Kaggle's weekly GPU quota resets:**
  1. Stage A (BioCASENet 2×2 ablations, ~15–20 min T4 GPU):
     `python scripts/run_v210_kaggle.py --stage A --input-root /kaggle/input --output-dir /kaggle/working/biocase_v210_a --seeds 202604 --batch-size 20 --lr 9e-4`
  2. Stage B (4 pretrained MobileNetV2 configs + `mean`/`mean_max`, ~20–30 min T4 GPU):
     `python scripts/run_v210_kaggle.py --stage B --input-root /kaggle/input --output-dir /kaggle/working/biocase_v210_b --seeds 202604 --fp32-epochs 35 --batch-size 20 --lr 5e-4 --emb-dim 256 --max-windows 12 --windows-per-rec 2 --use-waveform-aug --pos-weight-cap 4.0 --quelea-oversample 2 --pooling-mode mean_max`
  3. Stage C (top 1–2 winners, 3 seeds, native Keras QAT + canonical pinned TFLM `0afb6241`):
     `python scripts/run_v210_kaggle.py --stage C --candidates <WINNER_1>,<WINNER_2> --seeds 202604,202605,202606 --fp32-epochs 35 --qat-epochs 10 --pooling-mode <BEST_POOL> --emb-dim 256 --max-windows 12 --windows-per-rec 2 --use-waveform-aug --pos-weight-cap <BEST_PW> --quelea-oversample <BEST_OS> --tflm-workers 4`

---

## 4. Deployment Gate & Parity Status

- **Strict 1-LSB parity gate (`max_abs_lsb <= 1`):** **NOT weakened, NOT bypassed.**
- **BioCASENet v2.9.0 (30/30 real exports):** **FAIL** (`5–8 LSB` vs `BUILTIN_WITHOUT_DEFAULT_DELEGATES`; `blocks_deployment_claims: true`).
- **PR #49 `tflm-host` CI failure:** Caused strictly by the honest fail-closed 1-LSB parity assertion (`max_abs_lsb=3` on `BUILTIN_WITHOUT_DEFAULT_DELEGATES`, `6` on `BUILTIN_REF`). All unit & repository tests (`tests` workflow) pass.
- **Physical ESP32-S3:** UNMEASURED (`hardware_decision.owner_approved: false`).
