# Proposal: Wiring Weight + Activation + INT32-Bias QAT into BioCASE v2.9.0 Full Models

**Status:** PROPOSED — awaiting owner approval (no full-model QAT training started).

## Current State
- `src/biocase_v290/core.py` implements `FakeQuantAct`, `FakeQuantConv2dBN` (with analytical Conv+BN folding, per-channel symmetric INT8 weight fake-quant, optional INT32 bias fake-quant, and persistent EMA activation range buffers), and `FakeQuantLinear`.
- These modules are unit-tested (`tests/test_v290_audit_fixes.py`) and verified on a tiny model (`tiny_qat_export_proof`), **but are NOT yet wired into the full-model MobileNetV3 / BioCASENet training loop**.

## Proposed Integration Steps (Option A — Pure PyTorch -> ONNX -> TFLite)
1. **Graph rewrite helper (`prepare_full_model_qat_v290`):**
   - Walk `model.named_modules()` and fuse adjacent `(nn.Conv2d, nn.BatchNorm2d)` pairs into `FakeQuantConv2dBN(conv, bn, quantize_bias=True)`.
   - Replace `model.head` (`nn.Linear`) with `FakeQuantLinear(head, quantize_bias=True)`.
   - Attach `FakeQuantAct` after elementwise residual `ADD`, `MUL` (SE gate), and `ReLU6` outputs so every tensor boundary simulated matches a quantized TFLite tensor boundary.
2. **Range calibration warmup (1 epoch, `lr=0` / eval-style observer):**
   - Run 1 pass over training folds only (no held-out fold data) to initialize all `min_val`, `max_val`, `scale`, and `zero_point` buffers before enabling STE gradients.
3. **Fixed-epoch QAT fine-tuning (`epochs = 8`, `lr = 5e-5`, `ModelEMA`):**
   - Train with the exact same `mixup_batch_v290`, `compute_kd_loss_v290` (no-KD for headline, or fold-excluded teacher if approved), and per-window 3-way sigmoid + deterministic `"mean"` pooling over real windows only.
   - Zero scored-fold best-epoch selection.
4. **Export using folded weights + recorded QAT activation ranges:**
   - Replace each `FakeQuantConv2dBN` back with an ordinary `nn.Conv2d(..., bias=True)` initialized from `folded_params()`, and strip fake-quant wrappers before `torch.onnx.export`.
   - Convert via `onnx2tf` -> `TFLITE_BUILTINS_INT8` using the stratified 240-window training-only representative dataset (and verify whether injecting saved QAT activation ranges improves parity vs post-hoc PTQ calibration).
5. **Mandatory gates after export:**
   - Zero float fallback tensors, zero `RELU_0_TO_1`.
   - True elementwise LSB parity audit against pinned TFLM (`0afb6241`) with the 1 LSB gate (explicitly reporting `PASS`/`FAIL` and blocking deployment claims on failure).
   - Compare INT8 Macro AP/F1 against `E1_no_kd` using paired cluster bootstrap over `overlay_group_id`.

## Risk & Fallback
- Standard `tf.lite.TFLiteConverter.from_saved_model` ignores PyTorch fake-quant nodes during `onnx2tf` conversion unless ranges are transferred directly or trained natively in Keras/TF (`tfmot` / Quantization-Aware Training).
- **Fallback (Option B):** If Option A does not preserve QAT activation ranges tightly enough across MobileNetV3, port the winning architecture (e.g., SE-free `BioCASENet`, `0.88 MB`, 6 ops) to native Keras/TF with `TFLITE_BUILTINS_INT8` QAT directly before running full 3-seed training.
