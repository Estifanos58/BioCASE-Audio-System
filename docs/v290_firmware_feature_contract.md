# BioCASE v2.9.0 Firmware Audio Feature Contract

This document defines the exact feature extraction contract required for an offline ESP32-S3 C++ audio front end to match BioCASE v2.9.0 trained models. (A full C++ audio front end implementation is out of scope for v2.9.0.)

> **Note:** The historical `firmware/esp32s3_dscnn_spike/main/main.cc` spike used a provisional `16 kHz / 40 mel / 72 frames / 1 ch` synthetic shape. It does **not** match the v2.2–v2.9 trained models.

## 1. Waveform Input
- **Sample rate:** `32,000 Hz` mono, `float32` (normalized `[-1.0, 1.0]`).
- **Window length:** `3.0 s` (`96,000` samples).
- **Short clips (`< 96,000` samples):** Repeat-pad (`np.tile`) and slice to `96,000` samples.

## 2. STFT & Mel Filterbank (3ch_128 default)
- **FFT size (`n_fft`):** `1024`
- **Window length:** `1024` (Hann window, symmetric/librosa default, centered with reflect padding)
- **Hop length:** `320` (`10 ms` stride) -> **`301` time frames** for `96,000` samples
- **Mel bands (`n_mels`):** `128` (`f_min = 100.0 Hz`, `f_max = 14,000.0 Hz`, Slaney-style `librosa` default)
- **Power spectrogram:** `|STFT|^2` -> Mel projection -> `10 * log10(max(mel + 1e-10, 1e-10) / max(mel + 1e-10))` (`librosa.power_to_db(mel + 1e-10, ref=np.max)`)
- **Per-window standardization:** `ch0 = (log_m - mean(log_m)) / (std(log_m) + 1e-6)`
- **Channels (`3`):**
  - `ch0`: standardized log-Mel spectrogram `[128, 301]`
  - `ch1`: first-order temporal delta (`librosa.feature.delta(ch0, order=1, width=9)`)
  - `ch2`: second-order temporal delta (`librosa.feature.delta(ch0, order=2, width=9)`)

## 3. Model Tensor Layout & Quantization
- **Encoder input (TFLite/TFLM NHWC):** `[1, 128, 301, 3]`, `INT8` (`q = clip(round(x / scale) + zero_point, -128, 127)`).
- **Encoder output:** `[1, 3]` per-window logits (`red_billed_quelea`, `village_weaver`, `common_bulbul`), `INT8`, dequantized via `(q - zp) * scale`.
- **Bag pooling:** Deterministic rule over **real unpadded windows only** (default: `"mean"` of per-window logits). **Do not** repeat-pad windows to a fixed count.
- **TFLM memory safety:** `GreedyMemoryPlanner` may alias the input buffer with scratch memory (`input_mutated_by_invoke: true` observed on all real exports). Always restore/re-populate the input tensor before every `Invoke()`.
- **Deployment gate:** A model must pass `max_abs_lsb <= 1` on real exported FlatBuffers (TFLite vs pinned TFLM) before any deployment claim is allowed. Physical ESP32-S3 latency, arena, and accuracy remain `UNMEASURED` until `hardware_decision.owner_approved: true` and on-device tests run.
