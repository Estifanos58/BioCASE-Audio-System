# BioCASE v2.9.0 — Full-Model Weight + Activation + INT32-Bias QAT Integration

**Status:** IMPLEMENTED & COMPONENT-VERIFIED (no full-model QAT training started; awaiting owner approval for next training phase).

## What Is Implemented (on `research/v2-9-0-quantization-resolution`)

1. **Cached QAT primitives in `src/biocase_v290/core.py`:**
   - `FakeQuantAct`: per-tensor affine INT8 activation fake-quantizer with persistent EMA `min_val`, `max_val`, `scale`, `zero_point`, and `initialized` buffers.
   - `FakeQuantConv2dBN`: analytical Conv+BN folding using detached running stats (updated cleanly via `self.bn(y_fp)` during training), per-channel symmetric INT8 weight fake-quantization, optional INT32 bias fake-quantization (`w_scale * input_scale`), and persistent output activation range buffers.
   - `FakeQuantLinear`: per-channel symmetric INT8 weights, optional INT32 bias fake-quantization, and output activation fake-quantization.
   - `FakeQuantAdd` and `FakeQuantMul`: quantization-aware residual `ADD` and SE channel-gating `MUL` observers.
   - Fixed class caching (`_QAT_CLASSES_CACHE`) so `isinstance(m, ...)` works reliably across calls.

2. **Full-model graph rewrite & export helpers in `src/biocase_v290/qat.py`:**
   - `prepare_full_model_qat_v290(model)`: fuses adjacent `(nn.Conv2d, nn.BatchNorm2d)` pairs into `FakeQuantConv2dBN`, wraps standalone `Conv2d` (e.g., SE `conv_reduce`/`conv_expand`) and `Linear` heads, attaches `FakeQuantAdd` to residual `_InvResBlock` outputs, and wraps `SqueezeExcite`/`SEBlock` outputs with `FakeQuantMul`.
   - `calibrate_qat_ranges_v290(qat_model, batches)`: 1-pass observer warmup (`torch.no_grad()`) populating all activation ranges prior to STE fine-tuning.
   - `extract_qat_quant_manifest_v290(qat_model)`: emits a JSON-serializable manifest of trained activation `(min_val, max_val, scale, zero_point)` and per-channel weight scale summaries.
   - `export_folded_float_model_v290(qat_model)`: analytically folds all Conv+BN pairs back into plain `nn.Conv2d(..., bias=True)` layers and strips fake-quant wrappers for export.
   - `audit_tflite_int8_contract_v290(tflite_source)`: verifies INT8 inputs/outputs, INT8 weights & activations, INT32 biases, per-channel weight scales, zero float tensors, and absence of `RELU_0_TO_1`.

3. **Real-model component proof (`scripts/prove_v290_real_block_qat_export.py`):**
   - Verified on full `BioCASENet` (`746,340` params from `src/biocase_training/models/student/compact_audio.py`) and a MobileNetV3-style inverted-residual block with `SEBlock`.
   - Verified Keras/TF `TFLITE_BUILTINS_INT8` export contract on both real block patterns (`0` float tensors, `INT8` I/O, `INT32` biases, per-channel `INT8` weights, `0` `RELU_0_TO_1`).

4. **Leakage-free fold-excluded teacher helpers (`src/biocase_v290/distillation.py`):**
   - `verify_teacher_fold_exclusion(...)`: fails closed on any group overlap between teacher training set and student held-out fold, any `locked_test` or ESC-50 eval `[4, 5]` flag, or overlay SHA-256 mismatch.
   - `align_window_teacher_targets(...)`: enforces exact `(instance_id, window_index)` alignment.
   - `estimate_fold_excluded_teacher_budget(...)`: computes exact GPU-hour and storage estimates before authorizing teacher training.

## Critical Conversion Boundary Finding (`PyTorch → ONNX → onnx2tf → TFLite INT8`)

Standard `torch.onnx.export` + `onnx2tf` + `tf.lite.TFLiteConverter.from_saved_model` **does NOT preserve** PyTorch fake-quant activation `(scale, zero_point)` buffers into the final TFLite FlatBuffer: `TFLiteConverter` recalculates all activation ranges from `representative_dataset`.

- **Therefore, exact QAT activation-range survival is NOT guaranteed via the standard PyTorch→ONNX→`onnx2tf` route.**
- **Recommended path for the next training phase (Option B):** Implement and train the winning compact architecture (`BioCASENet`, `0.88 MB`, 6 ops, SE-free, ReLU6-only) with native **Keras/TF INT8 QAT** (or explicit direct FlatBuffer range transfer) so trained activation ranges survive directly into the deployed FlatBuffer without silent recalculation.

## What Remains Unproven

- Full-model QAT training has **NOT** been run on the real BioCASE dataset (zero new full-model training was executed in this task).
- Real-model v2.9.0 `E1` FlatBuffers still fail the `max_abs_lsb <= 1` TFLite vs TFLM parity gate (`17–28 LSB`), blocking deployment claims until a compatible model passes parity on actual exports.
- Physical ESP32-S3 hardware profiling remains unmeasured (`hardware_decision.owner_approved: false`).
