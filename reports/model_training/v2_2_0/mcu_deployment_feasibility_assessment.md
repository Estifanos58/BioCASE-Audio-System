# Hardware-Agnostic Microcontroller (MCU) Deployment Feasibility Assessment

**Model Assessed:** BioCASE v2.2.0 Champion `EXP-05b_convnext_small_fp32_esc50_hn` (`convnext_small.fb_in22k_ft_in1k` + gated attention-MIL, FP32).  
**Status:** Assessment **only** — no distillation, pruning, or quantization has been started.

---

## 1. Computational & Memory Footprint (Exact / First-Principles)

| Metric | Single Fold Model | 5-Fold Ensemble | Typical MCU Budget (Cortex-M / ESP32-class) |
|---|---:|---:|---:|
| Parameters | `49,555,556` | `247,777,780` | `50k – 500k` |
| FP32 Weight Storage | **`198.22 MB`** | **`991.11 MB`** | `0.5 – 4 MB` Flash |
| Theoretical INT8 Weight Floor (unpruned) | `~49.56 MB` | `~247.78 MB` | `0.5 – 4 MB` Flash |
| Peak Activation RAM (`[1, 3, 128, 301]`, FP32, Stage 1 ConvNeXt 96ch @ 32×75) | `~8–16 MB` | `~8–16 MB` (sequential) | `0.128 – 0.512 MB` SRAM |
| Approximate Compute per 3.0 s Window | **`~2–4 GFLOPs` (~1–2 GMACs)** | **`~10–20 GFLOPs`** | `1 – 50 MMACs` |
| Input Preprocessing (`32 kHz`, 1024-pt STFT, 128 mels, Δ, Δ²) | `~10–20 ms` CPU + `~0.5 MB` buffers | shared | feasible (16 kHz / 40–64 mels preferred) |

*(Activation & FLOP figures scale linearly with input tensor `[3, 128, 301]` relative to ImageNet `[3, 224, 224]` ConvNeXt-Small `~8.7 GMACs`, i.e., `~0.77×` pixel ratio → `~6.7 GMACs` max theoretical before layer-specific overhead, conservatively ~2–7 GMACs per 3 s window.)*

## 2. Feasibility Verdict

- **Direct deployment on a microcontroller (even after INT8 quantization):** **NOT FEASIBLE.** An unpruned `49.6M`-parameter ConvNeXt-Small exceeds typical MCU Flash by **`~50–100×` (even in INT8)** and SRAM by **`~20–100×`**.
- **Edge-Linux / SBC / Cloud / Desktop CPU or GPU deployment (e.g., Raspberry Pi / Jetson / laptop):** **FEASIBLE** directly in FP32 (single model `198 MB`, ensemble `991 MB`).

## 3. Recommended Post-Approval Path for MCU Deployment (Not Yet Started)

If microcontroller deployment is later approved as a separate phase:
1. **Treat the frozen `EXP-05b` 5-fold FP32 ensemble as an offline teacher** on strictly development-only audio (`locked_test` remains permanently off-limits).
2. **Knowledge distillation into a compact student** (`50k–300k` params, e.g., DS-CNN / Tiny-MobileNetV2 / Micro-BC-ResNet) using `16 kHz`, `40–64` mel bands, `1–2 s` windows, **and** explicit soft-target alignment.
3. **Structured pruning + Quantization-Aware Training (QAT) to INT8** targeting `< 1 MB` Flash, `< 256 KB` SRAM, and `< 20 MMACs` per window.
4. **Re-benchmark the student against `EXP-05b` FP32** on development CV, zero-shot Rwandan recall, and untouched ESC-50/continuous ambient background FP/hr before any field claim.
