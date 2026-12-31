"""BioCASE v2.9.0 Native Keras/TF SE-free ReLU6-only BioCASENet + Full-Model QAT (Kaggle).

Compares:
  - biocasenet_std_stem  (stride=(1, 2) stem, exact architecture mirror of compact_audio.py)
  - biocasenet_2x2_stem  (stride=(2, 2) stem, lower activation memory / TFLM arena RAM)

Strict governance & protocol invariants:
  - Fresh leak-free 3-seed baseline (seeds=[202604, 202605, 202606], 5 grouped folds).
  - ZERO KD: neither fold-excluded teacher training nor the leaked frozen teacher is used.
  - Per-window 3-way sigmoid + deterministic "mean" pooling over REAL windows only.
  - Fixed predeclared epoch count + EMA weights (zero best-epoch selection on scored folds).
  - Native TensorFlow/Keras weight+activation+BN-folded QAT (`fake_quant_with_min_max_vars`).
  - Verifies learned quantization parameters survive the complete TFLite INT8 export.
  - Validates EVERY final exported model against pinned TFLite Micro (0afb6241) with strict
    max_abs_lsb <= 1 gate, zero float tensors, and compatible operators.
  - Zero locked_test access; ESC-50 eval folds [4, 5] strictly excluded from training/cal/selection.
  - Overlay v2.1.0 SHA-256 verified against add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8.
  - hardware_decision.owner_approved remains false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from biocase_v290 import (
    compute_lsb_parity_stats,
    compute_v290_masked_nested_metrics,
    evaluate_parity_gate,
    paired_group_bootstrap,
    pool_window_logits_numpy,
    select_stratified_calibration_windows,
)
from biocase_v290.biocasenet_keras import (
    build_biocasenet_keras,
    copy_fp32_weights_to_qat_biocasenet,
    estimate_biocasenet_macs_and_params,
    export_biocasenet_qat_to_int8_tflite,
)
from biocase_v290.core import EXPECTED_OVERLAY_V210_SHA256, TARGETS_V290

AUTH_PATH = REPO_ROOT / "configs/training/v2_9_0/authorization.yaml"
TFLM_BUILD_DIR = Path("/tmp/biocase_tflm_build_v290_bcn")
VARIANTS: dict[str, tuple[int, int]] = {
    "biocasenet_std_stem": (1, 2),
    "biocasenet_2x2_stem": (2, 2),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if auth.get("hard_rules", {}).get("locked_test_access_authorized") is not False:
        raise PermissionError("locked_test access must remain false.")
    if auth.get("hardware_decision", {}).get("owner_approved") is not False:
        raise ValueError("hardware_decision.owner_approved must remain false.")
    overlay_sha = auth.get("hard_rules", {}).get("grouping_overlay_v210_sha256")
    if overlay_sha != EXPECTED_OVERLAY_V210_SHA256:
        raise ValueError(f"Unexpected overlay v2.1.0 SHA-256: {overlay_sha}")
    if auth.get("metadata", {}).get("owner_approved") is not True:
        raise PermissionError("v2.9.0 training authorization owner_approved must be true.")
    return auth


def _nchw_to_nhwc(x_nchw: np.ndarray) -> np.ndarray:
    return np.transpose(x_nchw, (0, 2, 3, 1)).astype(np.float32)


def _mixup_numpy_v290(
    x: np.ndarray,
    y: np.ndarray,
    m: np.ndarray,
    rng: np.random.Generator,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-species MixUp matching core.py: pos if either known pos; neg iff both known neg; else unknown."""
    perm = rng.permutation(x.shape[0])
    x_mix = (lam * x + (1.0 - lam) * x[perm]).astype(np.float32)
    m_a = m > 0.0
    m_b = m[perm] > 0.0
    pos_a = m_a & (y >= 0.5)
    pos_b = m_b & (y[perm] >= 0.5)
    neg_a = m_a & (y < 0.5)
    neg_b = m_b & (y[perm] < 0.5)
    is_pos = pos_a | pos_b
    is_neg = neg_a & neg_b
    m_mix = (is_pos | is_neg).astype(np.float32)
    y_mix = is_pos.astype(np.float32)
    return x_mix, y_mix, m_mix


def _masked_focal_bce_tf(tf: Any, logits: Any, y_true: Any, mask: Any, pos_weight: Any, gamma: float = 1.5) -> Any:
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    probs = tf.sigmoid(logits)
    pt = y_true * probs + (1.0 - y_true) * (1.0 - probs)
    focal = tf.pow(tf.clip_by_value(1.0 - pt, 0.0, 1.0), gamma)
    w = y_true * pos_weight + (1.0 - y_true)
    el = bce * focal * w * mask
    return tf.reduce_sum(el) / tf.maximum(tf.reduce_sum(mask), 1.0)


def _spec_augment_np(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    _, h, w, _ = out.shape
    for i in range(out.shape[0]):
        if rng.random() < 0.5:
            fh = int(rng.integers(1, max(2, h // 8)))
            f0 = int(rng.integers(0, max(1, h - fh)))
            out[i, f0 : f0 + fh, :, :] = 0.0
        if rng.random() < 0.5:
            tw = int(rng.integers(1, max(2, w // 8)))
            t0 = int(rng.integers(0, max(1, w - tw)))
            out[i, :, t0 : t0 + tw, :] = 0.0
    return out


class _KerasEMA:
    def __init__(self, model: Any, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow = [w.numpy().copy() for w in model.weights]

    def update(self, model: Any) -> None:
        d = self.decay
        for i, w in enumerate(model.weights):
            arr = w.numpy()
            if np.issubdtype(arr.dtype, np.floating):
                self.shadow[i] = d * self.shadow[i] + (1.0 - d) * arr
            else:
                self.shadow[i] = arr.copy()

    def apply_to(self, model: Any) -> None:
        for w, s in zip(model.weights, self.shadow):
            w.assign(s)


def _train_keras_fixed_epoch_ema(
    model: Any,
    tr_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    ema_decay: float = 0.995,
    mixup_prob: float = 0.4,
    pos_weight_cap: float = 2.0,
    focal_gamma: float = 1.5,
) -> float:
    import tensorflow as tf

    rng = np.random.default_rng(int(seed))
    tf.keras.utils.set_random_seed(int(seed))
    ys_tr = np.stack([r["y"] for r in tr_recs], axis=0)
    ms_tr = np.stack([r["eval_mask"] for r in tr_recs], axis=0)
    pw_vals = [
        min(
            pos_weight_cap,
            max(
                1.0,
                float(((1.0 - ys_tr[:, c]) * ms_tr[:, c]).sum())
                / max(1.0, float((ys_tr[:, c] * ms_tr[:, c]).sum())),
            ),
        )
        for c in range(len(TARGETS_V290))
    ]
    pw_t = tf.constant(pw_vals, dtype=tf.float32)

    total_steps = max(1, epochs * max(1, (len(tr_recs) + batch_size - 1) // batch_size))
    sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=float(lr), decay_steps=total_steps, alpha=0.05
    )
    opt = tf.keras.optimizers.AdamW(learning_rate=sched, weight_decay=1e-4)

    # Build weights before initializing EMA
    _ = model(tf.zeros((1, 128, 301, 3), dtype=tf.float32), training=False)
    ema = _KerasEMA(model, decay=ema_decay)

    @tf.function
    def _train_step(xb: tf.Tensor, yb: tf.Tensor, mb: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            logits = model(xb, training=True)
            loss = _masked_focal_bce_tf(tf, logits, yb, mb, pw_t, gamma=focal_gamma)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 2.0)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    t0 = time.perf_counter()
    for _ep in range(int(epochs)):
        order = rng.permutation(len(tr_recs))
        for start in range(0, len(order), batch_size):
            bi = order[start : start + batch_size]
            xs, yb, mb = [], [], []
            for idx in bi:
                rec = tr_recs[int(idx)]
                arr = specs[rec["instance_id"]]
                wi = int(rng.integers(0, arr.shape[0]))
                xs.append(arr[wi : wi + 1])
                yb.append(rec["y"])
                mb.append(rec["eval_mask"])
            x_np = _nchw_to_nhwc(np.concatenate(xs, axis=0))
            x_np = _spec_augment_np(x_np, rng)
            y_np = np.stack(yb, axis=0).astype(np.float32)
            m_np = np.stack(mb, axis=0).astype(np.float32)
            if x_np.shape[0] >= 2 and rng.random() < mixup_prob:
                lam = float(rng.beta(0.4, 0.4))
                x_np, y_np, m_np = _mixup_numpy_v290(x_np, y_np, m_np, rng, lam)
            _ = _train_step(
                tf.constant(x_np, dtype=tf.float32),
                tf.constant(y_np, dtype=tf.float32),
                tf.constant(m_np, dtype=tf.float32),
            )
            ema.update(model)

    ema.apply_to(model)
    return time.perf_counter() - t0


def _ensure_tflm_validator(probe_model: Path, arena_bytes: int = 8 * 1024 * 1024) -> Path | None:
    validator = TFLM_BUILD_DIR / "tflm_host_validator"
    if validator.is_file():
        return validator
    if any(shutil.which(t) is None for t in ("git", "make", "g++")):
        return None
    env = dict(**os.environ, TFLM_BUILD_DIR=str(TFLM_BUILD_DIR))
    subprocess.run(
        ["bash", str(REPO_ROOT / "tools/tflm_host_validator/build_and_run.sh"), str(probe_model), str(arena_bytes)],
        capture_output=True, text=True, check=False, env=env,
    )
    return validator if validator.is_file() else None


def _run_tflm_parity(
    validator: Path | None,
    tfl_path: Path,
    val_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    thresholds: dict[str, float],
    *,
    arena_bytes: int = 8 * 1024 * 1024,
    max_bags: int = 8,
) -> dict[str, Any]:
    import tensorflow as tf

    if validator is None:
        return {"status": "skipped_no_tflm_binary", "gate_passed": False, "blocks_deployment_claims": True}

    it = tf.lite.Interpreter(
        model_path=str(tfl_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    in_d, out_d = it.get_input_details()[0], it.get_output_details()[0]
    in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
    out_s, out_zp = float(out_d["quantization"][0]), int(out_d["quantization"][1])

    tfl_q_all, tflm_q_all = [], []
    logit_diffs, prob_diffs = [], []
    flips = total_dec = arena_used = 0
    host_ms = 0.0
    input_mutated = False

    with tempfile.TemporaryDirectory() as td:
        for bi, rec in enumerate(val_recs[:max_bags]):
            arr = specs[rec["instance_id"]]
            for wi in range(arr.shape[0]):
                x_nhwc = _nchw_to_nhwc(arr[wi : wi + 1])
                x_q = np.clip(np.round(x_nhwc / in_s) + in_zp, -128, 127).astype(np.int8)
                it.set_tensor(in_d["index"], x_q)
                it.invoke()
                yq_tfl = it.get_tensor(out_d["index"])[0].astype(np.int32)
                yf_tfl = (yq_tfl - out_zp) * out_s

                bin_p = Path(td) / f"w_{bi}_{wi}.bin"
                bin_p.write_bytes(x_q.tobytes())
                proc = subprocess.run(
                    [
                        str(validator), "--mode", "mobilenetv3", "--model", str(tfl_path),
                        "--input-bin", str(bin_p), "--arena-bytes", str(arena_bytes),
                        "--benchmark-runs", str(2 if bi == 0 and wi == 0 else 1),
                    ],
                    capture_output=True, text=True, check=False,
                )
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
                res = json.loads(lines[-1]) if lines else {"status": "no_json"}
                if proc.returncode != 0 or res.get("status") != "ok":
                    return {"status": "tflm_failed", "rc": proc.returncode, "res": res, "gate_passed": False, "blocks_deployment_claims": True}
                yq_tflm = np.asarray(res["outputs_int8"], dtype=np.int32)
                yf_tflm = (yq_tflm - out_zp) * out_s
                tfl_q_all.append(yq_tfl)
                tflm_q_all.append(yq_tflm)
                logit_diffs.append(float(np.max(np.abs(yf_tfl - yf_tflm))))
                p1 = 1.0 / (1.0 + np.exp(-np.clip(yf_tfl, -30, 30)))
                p2 = 1.0 / (1.0 + np.exp(-np.clip(yf_tflm, -30, 30)))
                prob_diffs.append(float(np.max(np.abs(p1 - p2))))
                for ci, name in enumerate(TARGETS_V290):
                    total_dec += 1
                    if (p1[ci] >= float(thresholds[name])) != (p2[ci] >= float(thresholds[name])):
                        flips += 1
                arena_used = int(res["arena_used_bytes"])
                input_mutated = input_mutated or bool(res.get("input_mutated_by_invoke", False))
                if bi == 0 and wi == 0:
                    host_ms = float(res["host_mean_latency_ms"])

    stats = compute_lsb_parity_stats(tfl_q_all, tflm_q_all, tolerance_lsb=1)
    gate = evaluate_parity_gate(stats, raise_on_fail=False)
    gate.update({
        "model_file": tfl_path.name,
        "runtime": "host_linux_x86_64_tflite_micro_0afb6241",
        "physical_esp32_measured": False,
        "arena_used_bytes": arena_used,
        "arena_exceeds_256kb_sram": arena_used > 262144,
        "host_mean_latency_ms": round(host_ms, 2),
        "input_mutated_by_invoke": input_mutated,
        "max_abs_logit_diff": round(max(logit_diffs), 6) if logit_diffs else None,
        "max_abs_prob_diff": round(max(prob_diffs), 6) if prob_diffs else None,
        "threshold_decision_flips": flips,
        "total_species_decisions_checked": total_dec,
    })
    return gate


def _run_tflite_window_logits(interp: Any, arr_nchw: np.ndarray) -> np.ndarray:
    in_d = interp.get_input_details()[0]
    out_d = interp.get_output_details()[0]
    in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
    out_s, out_zp = float(out_d["quantization"][0]), int(out_d["quantization"][1])
    out_rows = []
    for wi in range(arr_nchw.shape[0]):
        x_nhwc = _nchw_to_nhwc(arr_nchw[wi : wi + 1])
        x_q = np.clip(np.round(x_nhwc / in_s) + in_zp, -128, 127).astype(np.int8)
        interp.set_tensor(in_d["index"], x_q)
        interp.invoke()
        yq = interp.get_tensor(out_d["index"])[0].astype(np.int32)
        out_rows.append((yq - out_zp) * out_s)
    return np.stack(out_rows, axis=0).astype(np.float32)


def main() -> None:
    import tensorflow as tf
    from run_v240_student_experiments_kaggle import build_dev_records, cache_specs_32k, discover_release

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v290_bcn_qat"))
    parser.add_argument("--variants", type=str, default="biocasenet_std_stem,biocasenet_2x2_stem")
    parser.add_argument("--seeds", type=str, default="202604,202605,202606")
    parser.add_argument("--fp32-epochs", type=int, default=40)
    parser.add_argument("--qat-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=9e-4)
    parser.add_argument("--qat-lr", type=float, default=1e-4)
    parser.add_argument("--max-cal-samples", type=int, default=240)
    args = parser.parse_args()

    auth = verify_authorization()
    manifest_sha = str(auth["hard_rules"]["dataset_manifest_sha256"])
    variant_names = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t_global = time.perf_counter()
    rel_root = discover_release(args.input_root, manifest_sha)
    records, _, _ = build_dev_records(rel_root, manifest_sha)
    specs = cache_specs_32k(rel_root, records, n_mels=128, win_s=3.0, max_windows=6)

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    xc_g = np.array([str(r["overlay_group_id"]) for r in xc_recs])
    esc_ev = [r for r in records if r["is_esc_eval"]]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]

    results: dict[str, Any] = {
        "phase": "v2_9_0_biocasenet_native_keras_qat",
        "kd_used": False,
        "frozen_teacher_used": False,
        "fold_excluded_teacher_started": False,
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "overlay_v210_sha256": EXPECTED_OVERLAY_V210_SHA256,
        "seeds": seeds,
        "fp32_epochs": args.fp32_epochs,
        "qat_epochs": args.qat_epochs,
        "pooling_mode": "mean",
        "real_windows_only": True,
        "variants": {},
    }

    validator: Path | None = None
    for vname in variant_names:
        stem_stride = VARIANTS[vname]
        mac_info = estimate_biocasenet_macs_and_params(stem_stride=stem_stride)
        v_dir = args.output_dir / vname
        v_dir.mkdir(parents=True, exist_ok=True)
        v_out: dict[str, Any] = {"stem_stride": list(stem_stride), "complexity": mac_info, "seeds": {}}

        for seed in seeds:
            s_dir = v_dir / f"s{seed}"
            s_dir.mkdir(parents=True, exist_ok=True)
            fp32_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
            int8_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
            fold_exports: dict[str, Any] = {}
            fold_parity: dict[str, Any] = {}

            for fold in range(5):
                tr_recs = [
                    r for r in records
                    if str(r.get("split_role")) not in {"locked_test", "excluded", "unknown", "validation"}
                    and ((r["source_cohort"] == "xeno-canto" and int(r["development_fold"]) != fold) or bool(r.get("is_esc_train")))
                ]
                va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
                va_recs = [xc_recs[i] for i in va_idx]

                # 1. Fresh leak-free FP32 baseline
                fp32_model = build_biocasenet_keras(stem_stride=stem_stride, qat_mode=False, name_prefix=vname)
                t_fp = _train_keras_fixed_epoch_ema(
                    fp32_model, tr_recs, specs,
                    epochs=args.fp32_epochs, lr=args.lr, batch_size=args.batch_size, seed=seed + fold * 10,
                )
                for i in va_idx:
                    arr = _nchw_to_nhwc(specs[xc_recs[i]["instance_id"]])
                    wl = fp32_model(arr, training=False).numpy()
                    pooled = pool_window_logits_numpy(wl, mode="mean")
                    fp32_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(pooled, -30, 30)))

                # 2. Genuine full-model native Keras/TF weight+activation+BN-folded QAT
                qat_model = build_biocasenet_keras(stem_stride=stem_stride, qat_mode=True, name_prefix=vname)
                _ = qat_model(tf.zeros((1, 128, 301, 3), dtype=tf.float32), training=False)
                copy_fp32_weights_to_qat_biocasenet(fp32_model, qat_model)

                # Stratified training-only calibration warmup (populates EMA activation ranges)
                cal_samples_nchw, _ = select_stratified_calibration_windows(
                    records, specs, held_out_fold=fold, max_samples=args.max_cal_samples, seed=seed
                )
                cal_samples_nhwc = [_nchw_to_nhwc(s) for s in cal_samples_nchw]
                for s in cal_samples_nhwc:
                    _ = qat_model(s, training=True)

                t_qat = _train_keras_fixed_epoch_ema(
                    qat_model, tr_recs, specs,
                    epochs=args.qat_epochs, lr=args.qat_lr, batch_size=args.batch_size, seed=seed + fold * 10 + 1000,
                )

                tfl_bytes, export_audit = export_biocasenet_qat_to_int8_tflite(
                    qat_model, stem_stride=stem_stride, name_prefix=vname,
                    representative_samples=cal_samples_nhwc,
                )
                tfl_path = s_dir / f"model_f{fold}_int8.tflite"
                tfl_path.write_bytes(tfl_bytes)
                export_audit["train_seconds_fp32"] = round(t_fp, 1)
                export_audit["train_seconds_qat"] = round(t_qat, 1)
                fold_exports[f"f{fold}"] = export_audit

                it = tf.lite.Interpreter(
                    model_path=str(tfl_path),
                    experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
                )
                it.allocate_tensors()
                for i in va_idx:
                    wl_q = _run_tflite_window_logits(it, specs[xc_recs[i]["instance_id"]])
                    pooled_q = pool_window_logits_numpy(wl_q, mode="mean")
                    int8_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(pooled_q, -30, 30)))

                # Validate every exported model against pinned TFLite Micro (0afb6241)
                if validator is None:
                    validator = _ensure_tflm_validator(tfl_path)
                fold_parity[f"f{fold}"] = _run_tflm_parity(
                    validator, tfl_path, va_recs, specs,
                    thresholds={t: 0.5 for t in TARGETS_V290}, max_bags=8,
                )

                tf.keras.backend.clear_session()

            fp_m = compute_v290_masked_nested_metrics(xc_y, xc_m, fp32_oof, xc_f)
            i8_m = compute_v290_masked_nested_metrics(xc_y, xc_m, int8_oof, xc_f)
            boot = paired_group_bootstrap(xc_y, xc_m, fp32_oof, int8_oof, xc_g, n_resamples=1000, seed=seed)

            oof_df = pd.DataFrame({
                "instance_id": [r["instance_id"] for r in xc_recs],
                "overlay_group_id": xc_g,
                "development_fold": xc_f,
                **{f"y_{t}": xc_y[:, ci] for ci, t in enumerate(TARGETS_V290)},
                **{f"m_{t}": xc_m[:, ci] for ci, t in enumerate(TARGETS_V290)},
                **{f"p_fp32_{t}": fp32_oof[:, ci] for ci, t in enumerate(TARGETS_V290)},
                **{f"p_int8_{t}": int8_oof[:, ci] for ci, t in enumerate(TARGETS_V290)},
            })
            oof_p = s_dir / f"{vname}_s{seed}_oof.parquet"
            oof_df.to_parquet(oof_p, index=False)

            v_out["seeds"][f"s{seed}"] = {
                "oof_sha256": _sha256_file(oof_p),
                "fp32_metrics": fp_m,
                "int8_metrics": i8_m,
                "bootstrap_int8_minus_fp32_macro_ap": boot,
                "fold_exports": fold_exports,
                "fold_tflm_parity": fold_parity,
                "all_folds_parity_passed": all(fp.get("gate_passed", False) for fp in fold_parity.values()),
            }

        # Aggregate 3-seed means & spreads
        fp_aps = [v_out["seeds"][f"s{s}"]["fp32_metrics"]["within_xc_macro_ap"] for s in seeds]
        fp_f1s = [v_out["seeds"][f"s{s}"]["fp32_metrics"]["within_xc_macro_f1_nested"] for s in seeds]
        i8_aps = [v_out["seeds"][f"s{s}"]["int8_metrics"]["within_xc_macro_ap"] for s in seeds]
        i8_f1s = [v_out["seeds"][f"s{s}"]["int8_metrics"]["within_xc_macro_f1_nested"] for s in seeds]
        v_out["aggregate_3seed"] = {
            "fp32_macro_ap_mean": round(float(np.mean(fp_aps)), 5),
            "fp32_macro_ap_std": round(float(np.std(fp_aps)), 5),
            "fp32_macro_f1_nested_mean": round(float(np.mean(fp_f1s)), 5),
            "fp32_macro_f1_nested_std": round(float(np.std(fp_f1s)), 5),
            "int8_macro_ap_mean": round(float(np.mean(i8_aps)), 5),
            "int8_macro_ap_std": round(float(np.std(i8_aps)), 5),
            "int8_macro_f1_nested_mean": round(float(np.mean(i8_f1s)), 5),
            "int8_macro_f1_nested_std": round(float(np.std(i8_f1s)), 5),
            "formal_target_met": (float(np.mean(i8_aps)) >= 0.90 and float(np.mean(i8_f1s)) >= 0.90),
            "all_exports_parity_passed": all(v_out["seeds"][f"s{s}"]["all_folds_parity_passed"] for s in seeds),
        }
        results["variants"][vname] = v_out

    results["elapsed_seconds"] = round(time.perf_counter() - t_global, 1)
    out_json = args.output_dir / "biocasenet_keras_qat_summary.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(f"[DONE] Saved {out_json} in {results['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
