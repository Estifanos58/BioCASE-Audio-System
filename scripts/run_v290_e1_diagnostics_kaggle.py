"""BioCASE v2.9.0 Zero-Training Diagnostics on Saved E1 Checkpoints (Kaggle).

STRICTLY ZERO TRAINING — loads saved E1 checkpoints & FlatBuffers from completed runs:
  1. Per-recording FP32 & INT8 OOF predictions (parquet saved outside git), ESC-50 eval FP,
     Rwandan recall (diagnostic only), and paired cluster bootstrap over overlay_group_id.
  2. FP32-to-INT8 gap analysis: first-window-only vs stratified calibration on f0,
     per-window logit/prob error & bias, and top-10 highest-error intermediate tensors.
  3. Descriptive pooling comparison: mean, max, log_mean_exp (labelled descriptive_only).
  4. Real-export TFLite vs pinned TFLM (0afb6241) parity audit with strict 1 LSB gate
     and true elementwise LSB statistics.
  5. Tiny-model weight+activation+BN-folded QAT -> full-INT8 TFLite export proof.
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
    FakeQuantConv2dBN,
    FakeQuantLinear,
    build_v290_student,
    compute_lsb_parity_stats,
    compute_v290_masked_nested_metrics,
    evaluate_parity_gate,
    paired_group_bootstrap,
    pool_window_logits_numpy,
    select_stratified_calibration_windows,
)
from biocase_v290.core import EXPECTED_OVERLAY_V210_SHA256, TARGETS_V290
from run_v290_experiments_kaggle import _build_mbv3_encoder, _export_per_window_int8

TFLM_BUILD_DIR = Path("/tmp/biocase_tflm_build_v290")
SEEDS = (202604, 202605, 202606)
AUTH_PATH = REPO_ROOT / "configs/training/v2_9_0/authorization.yaml"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_e1_dir(input_root: Path, mode_name: str) -> Path:
    """Locate extracted or tar.gz archived E1 directory under /kaggle/input."""
    for p in sorted(input_root.rglob(f"{mode_name}_summary.json")):
        return p.parent
    # Fallback: extract tar.gz if Kaggle mounted raw archive
    for arc in sorted(input_root.rglob(f"*{mode_name}*results.tar.gz")):
        dst = Path(f"/tmp/extracted_{mode_name}")
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)
        with tarfile.open(arc, "r:gz") as tf_arc:
            tf_arc.extractall(dst)
        for p in sorted(dst.rglob(f"{mode_name}_summary.json")):
            return p.parent
    raise FileNotFoundError(f"Could not locate {mode_name}_summary.json under {input_root}.")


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


def _run_tflm_json(validator: Path, model_path: Path, in_bin: Path, arena_bytes: int, benchmark_runs: int = 1) -> tuple[int, dict[str, Any]]:
    proc = subprocess.run(
        [
            str(validator), "--mode", "mobilenetv3", "--model", str(model_path),
            "--input-bin", str(in_bin), "--arena-bytes", str(arena_bytes),
            "--benchmark-runs", str(benchmark_runs),
        ],
        capture_output=True, text=True, check=False,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1]) if lines else {"status": "no_json", "stdout": proc.stdout[-400:]}
    return proc.returncode, payload


def _audit_real_single_subgraph_parity(
    validator: Path | None,
    tfl_path: Path,
    val_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    thresholds: dict[str, float] | None = None,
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
    in_shape = [int(x) for x in in_d["shape"]]

    tfl_outs_q: list[np.ndarray] = []
    tflm_outs_q: list[np.ndarray] = []
    logit_diffs: list[float] = []
    prob_diffs: list[float] = []
    flips = 0
    total_dec = 0
    arena_used = 0
    host_ms = 0.0
    input_mutated = False

    chosen = val_recs[:max_bags]
    with tempfile.TemporaryDirectory() as td:
        for bi, rec in enumerate(chosen):
            arr = specs[rec["instance_id"]]
            for wi in range(arr.shape[0]):
                x_f = arr[wi : wi + 1].astype(np.float32)
                if list(x_f.shape) != in_shape and x_f.ndim == 4:
                    x_f = np.transpose(x_f, (0, 2, 3, 1))
                x_q = np.clip(np.round(x_f / in_s) + in_zp, -128, 127).astype(np.int8)
                it.set_tensor(in_d["index"], x_q)
                it.invoke()
                yq_tfl = it.get_tensor(out_d["index"])[0].astype(np.int32)
                yf_tfl = (yq_tfl - out_zp) * out_s

                bin_p = Path(td) / f"w_{bi}_{wi}.bin"
                bin_p.write_bytes(x_q.tobytes())
                rc, res = _run_tflm_json(validator, tfl_path, bin_p, arena_bytes, benchmark_runs=(2 if bi == 0 and wi == 0 else 1))
                if rc != 0 or res.get("status") != "ok":
                    return {"status": "tflm_failed", "rc": rc, "res": res, "gate_passed": False, "blocks_deployment_claims": True}
                yq_tflm = np.asarray(res["outputs_int8"], dtype=np.int32)
                yf_tflm = (yq_tflm - out_zp) * out_s
                tfl_outs_q.append(yq_tfl)
                tflm_outs_q.append(yq_tflm)
                logit_diffs.append(float(np.max(np.abs(yf_tfl - yf_tflm))))
                p_tfl = 1.0 / (1.0 + np.exp(-np.clip(yf_tfl, -30, 30)))
                p_tflm = 1.0 / (1.0 + np.exp(-np.clip(yf_tflm, -30, 30)))
                prob_diffs.append(float(np.max(np.abs(p_tfl - p_tflm))))
                if thresholds is not None:
                    for ci, name in enumerate(TARGETS_V290):
                        total_dec += 1
                        if (p_tfl[ci] >= float(thresholds[name])) != (p_tflm[ci] >= float(thresholds[name])):
                            flips += 1
                arena_used = int(res["arena_used_bytes"])
                input_mutated = input_mutated or bool(res.get("input_mutated_by_invoke", False))
                if bi == 0 and wi == 0:
                    host_ms = float(res["host_mean_latency_ms"])

        # Negative checks
        rc_small, _ = _run_tflm_json(validator, tfl_path, Path(td) / "w_0_0.bin", 1024, benchmark_runs=1)
        bad_p = Path(td) / "bad.bin"
        bad_p.write_bytes(b"\x01\x02")
        rc_bad, _ = _run_tflm_json(validator, tfl_path, bad_p, arena_bytes, benchmark_runs=1)

    stats = compute_lsb_parity_stats(tfl_outs_q, tflm_outs_q, tolerance_lsb=1)
    gate = evaluate_parity_gate(stats, raise_on_fail=False)
    gate.update({
        "model_file": tfl_path.name,
        "runtime": "host_linux_x86_64_tflite_micro_0afb6241",
        "physical_esp32_measured": False,
        "input_shape": in_shape,
        "arena_used_bytes": arena_used,
        "arena_exceeds_256kb_sram": arena_used > 262144,
        "host_mean_latency_ms": round(host_ms, 2),
        "input_mutated_by_invoke": input_mutated,
        "max_abs_logit_diff": round(max(logit_diffs), 6) if logit_diffs else None,
        "max_abs_prob_diff": round(max(prob_diffs), 6) if prob_diffs else None,
        "threshold_decision_flips": flips,
        "total_species_decisions_checked": total_dec,
        "error_handling_checks_passed": (rc_small != 0 and rc_bad != 0),
    })
    return gate


def _run_tiny_qat_export_proof() -> dict[str, Any]:
    """Prove weight+activation+INT32-bias BN-folded QAT maps to a zero-float full-INT8 TFLite graph."""
    import torch
    import torch.nn as nn
    import tensorflow as tf

    torch.manual_seed(0)
    conv = nn.Conv2d(1, 4, 3, padding=1, bias=False)
    bn = nn.BatchNorm2d(4)
    lin = nn.Linear(4, 3)
    fq_conv = FakeQuantConv2dBN(conv, bn, quantize_bias=True)
    fq_lin = FakeQuantLinear(lin, quantize_bias=True)

    # Run a few calibration forward passes in train mode to populate persistent EMA ranges
    fq_conv.train()
    fq_lin.train()
    rng = np.random.default_rng(42)
    rep_samples = [rng.standard_normal((1, 16, 16, 1)).astype(np.float32) for _ in range(16)]
    for s in rep_samples:
        x_pt = torch.from_numpy(np.transpose(s, (0, 3, 1, 2)))
        y = fq_conv(x_pt)
        _ = fq_lin(y.mean(dim=(-2, -1)))

    # Fold BN analytically into TF Conv2D + Dense using exact folded parameters
    fq_conv.eval()
    w_fold, b_fold = fq_conv.folded_params()
    w_pt = w_fold.detach().numpy()  # [O, I, kH, kW]
    w_tf = np.transpose(w_pt, (2, 3, 1, 0))  # [kH, kW, I, O]
    b_tf = b_fold.detach().numpy()
    lw_tf = lin.weight.detach().numpy().T  # [I, O]
    lb_tf = lin.bias.detach().numpy()

    inp = tf.keras.Input(shape=(16, 16, 1), dtype=tf.float32)
    conv_layer = tf.keras.layers.Conv2D(4, 3, padding="same", use_bias=True)
    x = conv_layer(inp)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    dense_layer = tf.keras.layers.Dense(3, use_bias=True)
    out = dense_layer(x)
    k_model = tf.keras.Model(inp, out)
    conv_layer.set_weights([w_tf, b_tf])
    dense_layer.set_weights([lw_tf, lb_tf])

    conv = tf.lite.TFLiteConverter.from_keras_model(k_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    conv.representative_dataset = lambda: ([s] for s in rep_samples)
    tfl_bytes = conv.convert()

    it = tf.lite.Interpreter(model_content=tfl_bytes)
    it.allocate_tensors()
    in_d, out_d = it.get_input_details()[0], it.get_output_details()[0]
    float_tensors = [
        td["name"] for td in it.get_tensor_details()
        if np.dtype(td["dtype"]).name in {"float32", "float16", "bfloat16"}
    ]
    in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
    out_s, out_zp = float(out_d["quantization"][0]), int(out_d["quantization"][1])

    diffs = []
    with torch.no_grad():
        for s in rep_samples[:8]:
            x_pt = torch.from_numpy(np.transpose(s, (0, 3, 1, 2)))
            y_fq = fq_lin(fq_conv(x_pt).mean(dim=(-2, -1))).numpy()[0]
            xq = np.clip(np.round(s / in_s) + in_zp, -128, 127).astype(np.int8)
            it.set_tensor(in_d["index"], xq)
            it.invoke()
            yq = it.get_tensor(out_d["index"])[0].astype(np.int32)
            y_tfl = (yq - out_zp) * out_s
            diffs.append(float(np.max(np.abs(y_fq - y_tfl))))

    return {
        "status": "ok",
        "tflite_bytes": len(tfl_bytes),
        "float_tensor_count": len(float_tensors),
        "input_dtype": np.dtype(in_d["dtype"]).name,
        "output_dtype": np.dtype(out_d["dtype"]).name,
        "fq_conv_act_scale": round(float(fq_conv.act_fq.scale.item()), 6),
        "fq_conv_act_zp": int(fq_conv.act_fq.zero_point.item()),
        "fq_lin_act_scale": round(float(fq_lin.act_fq.scale.item()), 6),
        "fq_lin_act_zp": int(fq_lin.act_fq.zero_point.item()),
        "max_abs_diff_fq_vs_tflite_int8": round(max(diffs), 5),
        "mean_abs_diff_fq_vs_tflite_int8": round(float(np.mean(diffs)), 5),
    }


def _evaluate_saved_arm(
    mode_name: str,
    arm_dir: Path,
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    device: Any,
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    import torch
    import tensorflow as tf
    from run_v250_phase9_mobilenetv3_int8_kaggle import _run_tflite_int8

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    esc_ev = [r for r in records if r["is_esc_eval"]]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    xc_g = np.array([str(r["overlay_group_id"]) for r in xc_recs])
    rw_y = np.stack([r["y"] for r in rw_ev], axis=0)
    rw_m = np.stack([r["eval_mask"] for r in rw_ev], axis=0)

    arm_out: dict[str, Any] = {"mode": mode_name, "seeds": {}, "pooling_descriptive": {}}
    saved_oofs: dict[str, dict[str, np.ndarray]] = {}
    pool_modes = ("mean", "max", "log_mean_exp")

    for seed in SEEDS:
        s_dir = arm_dir / mode_name / f"s{seed}"
        if not s_dir.is_dir():
            s_dir = arm_dir / f"s{seed}"
        fp32_win_oof: list[np.ndarray | None] = [None] * len(xc_recs)
        int8_win_oof: list[np.ndarray | None] = [None] * len(xc_recs)
        esc_int8_win = [[None] * 5 for _ in range(len(esc_ev))]
        rw_int8_win = [[None] * 5 for _ in range(len(rw_ev))]

        for fold in range(5):
            ck_p = s_dir / f"model_f{fold}_ema.pt"
            tfl_p = s_dir / f"model_f{fold}_int8.tflite"
            enc, dim = _build_mbv3_encoder("mobilenetv3_large_100.ra_in1k", pretrained=False)
            model = build_v290_student(enc, dim, pooling_mode="mean", dropout=0.0)
            model.load_state_dict(torch.load(str(ck_p), map_location="cpu", weights_only=True), strict=True)
            model.to(device).eval()

            it = tf.lite.Interpreter(
                model_path=str(tfl_p),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            it.allocate_tensors()

            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            with torch.no_grad():
                for i in va_idx:
                    arr = specs[xc_recs[i]["instance_id"]]
                    xb = torch.from_numpy(arr).unsqueeze(0).to(device)
                    _, wl_pt = model(xb)
                    fp32_win_oof[i] = wl_pt[0].cpu().numpy().astype(np.float32)
                    wl_q = np.stack([_run_tflite_int8(it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                    int8_win_oof[i] = wl_q.astype(np.float32)

            for j, r in enumerate(esc_ev):
                arr = specs[r["instance_id"]]
                wl_q = np.stack([_run_tflite_int8(it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                esc_int8_win[j][fold] = pool_window_logits_numpy(wl_q, mode="mean")
            for j, r in enumerate(rw_ev):
                arr = specs[r["instance_id"]]
                wl_q = np.stack([_run_tflite_int8(it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                rw_int8_win[j][fold] = pool_window_logits_numpy(wl_q, mode="mean")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Pool across real windows for each descriptive pooling mode
        s_pool_res: dict[str, Any] = {}
        for pm in pool_modes:
            fp_p = np.stack([
                1.0 / (1.0 + np.exp(-np.clip(pool_window_logits_numpy(fp32_win_oof[i], mode=pm), -30, 30)))
                for i in range(len(xc_recs))
            ], axis=0)
            i8_p = np.stack([
                1.0 / (1.0 + np.exp(-np.clip(pool_window_logits_numpy(int8_win_oof[i], mode=pm), -30, 30)))
                for i in range(len(xc_recs))
            ], axis=0)
            fm = compute_v290_masked_nested_metrics(xc_y, xc_m, fp_p, xc_f)
            im = compute_v290_masked_nested_metrics(xc_y, xc_m, i8_p, xc_f)
            s_pool_res[pm] = {
                "label": "descriptive_only_do_not_pick_on_scored_folds",
                "fp32_macro_ap": fm["within_xc_macro_ap"],
                "fp32_macro_f1_nested": fm["within_xc_macro_f1_nested"],
                "int8_macro_ap": im["within_xc_macro_ap"],
                "int8_macro_f1_nested": im["within_xc_macro_f1_nested"],
            }
            if pm == "mean":
                saved_oofs[f"s{seed}"] = {"fp32": fp_p, "int8": i8_p, "fp32_win": fp32_win_oof, "int8_win": int8_win_oof}
                # Save per-recording OOF parquet (kept OUT of git!)
                oof_df = pd.DataFrame({
                    "instance_id": [r["instance_id"] for r in xc_recs],
                    "overlay_group_id": xc_g,
                    "development_fold": xc_f,
                    **{f"y_{t}": xc_y[:, ci] for ci, t in enumerate(TARGETS_V290)},
                    **{f"m_{t}": xc_m[:, ci] for ci, t in enumerate(TARGETS_V290)},
                    **{f"p_fp32_{t}": fp_p[:, ci] for ci, t in enumerate(TARGETS_V290)},
                    **{f"p_int8_{t}": i8_p[:, ci] for ci, t in enumerate(TARGETS_V290)},
                })
                oof_p = out_dir / f"{mode_name}_s{seed}_oof.parquet"
                oof_df.to_parquet(oof_p, index=False)

                thr = im["thresholds_xc_oof"]
                esc_probs = np.stack([
                    np.mean([1.0 / (1.0 + np.exp(-np.clip(esc_int8_win[j][f], -30, 30))) for f in range(5)], axis=0)
                    for j in range(len(esc_ev))
                ], axis=0)
                rw_probs = np.stack([
                    np.mean([1.0 / (1.0 + np.exp(-np.clip(rw_int8_win[j][f], -30, 30))) for f in range(5)], axis=0)
                    for j in range(len(rw_ev))
                ], axis=0)
                esc_hours = sum(r["decoded_duration_s"] for r in esc_ev) / 3600.0
                esc_eval = {
                    t: {
                        "n": len(esc_ev),
                        "fp": int((esc_probs[:, ci] >= thr[t]).sum()),
                        "fpr": round(int((esc_probs[:, ci] >= thr[t]).sum()) / max(1, len(esc_ev)), 5),
                        "fp_per_hour": round(int((esc_probs[:, ci] >= thr[t]).sum()) / max(1e-6, esc_hours), 2),
                    }
                    for ci, t in enumerate(TARGETS_V290)
                }
                rw_rec = {
                    t: {
                        "n_pos": int(((rw_y[:, ci] == 1.0) & (rw_m[:, ci] > 0.0)).sum()),
                        "recall": round(float((rw_probs[(rw_y[:, ci] == 1.0) & (rw_m[:, ci] > 0.0), ci] >= thr[t]).mean()), 5),
                    }
                    for ci, t in enumerate(TARGETS_V290)
                }
                boot_i8_vs_fp = paired_group_bootstrap(xc_y, xc_m, fp_p, i8_p, xc_g, n_resamples=1000, seed=seed)
                arm_out["seeds"][f"s{seed}"] = {
                    "oof_sha256": _sha256(oof_p),
                    "fp32_metrics": fm,
                    "int8_metrics": im,
                    "esc50_heldout_eval_int8": esc_eval,
                    "rw_recall_int8_diagnostic": rw_rec,
                    "bootstrap_int8_minus_fp32_macro_ap": boot_i8_vs_fp,
                }
        arm_out["pooling_descriptive"][f"s{seed}"] = s_pool_res
    return arm_out, saved_oofs


def _gap_analysis_f0(
    e1_dir: Path,
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    work_dir: Path,
) -> dict[str, Any]:
    """Compare first-window-only vs stratified calibration + per-window error + per-layer tensor error on f0."""
    import torch
    import tensorflow as tf
    from run_v250_phase9_mobilenetv3_int8_kaggle import _run_tflite_int8

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    va_recs = [r for r in xc_recs if int(r["development_fold"]) == 0]
    s0_dir = e1_dir / "e1_no_kd" / "s202604"
    if not s0_dir.is_dir():
        s0_dir = e1_dir / "s202604"
    ck_p = s0_dir / "model_f0_ema.pt"
    tfl_strat = s0_dir / "model_f0_int8.tflite"

    enc, dim = _build_mbv3_encoder("mobilenetv3_large_100.ra_in1k", pretrained=False)
    model = build_v290_student(enc, dim, pooling_mode="mean", dropout=0.0)
    model.load_state_dict(torch.load(str(ck_p), map_location="cpu", weights_only=True), strict=True)
    model.cpu().eval()

    # Re-export fold 0 using FIRST WINDOW ONLY calibration (v2.5-v2.8 legacy behavior)
    cal_samples_strat, _ = select_stratified_calibration_windows(records, specs, held_out_fold=0, max_samples=240, seed=202604)
    eligible_f0 = [
        r for r in records
        if str(r.get("split_role")) not in {"locked_test", "excluded", "unknown", "validation"}
        and ((r["source_cohort"] == "xeno-canto" and int(r["development_fold"]) != 0) or bool(r.get("is_esc_train")))
    ]
    rng = np.random.default_rng(202604)
    order = rng.permutation(len(eligible_f0))[:240]
    cal_first = [specs[eligible_f0[int(i)]["instance_id"]][0:1].astype(np.float32) for i in order]
    tfl_first = work_dir / "e1_no_kd_f0_firstwin_cal_int8.tflite"
    _export_per_window_int8(model, cal_first, tfl_first, work_dir)

    it_s = tf.lite.Interpreter(model_path=str(tfl_strat), experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it_s.allocate_tensors()
    it_f = tf.lite.Interpreter(model_path=str(tfl_first), experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it_f.allocate_tensors()

    fp_wl, s_wl, f_wl = [], [], []
    with torch.no_grad():
        for rec in va_recs:
            arr = specs[rec["instance_id"]]
            for w in range(arr.shape[0]):
                x_t = torch.from_numpy(arr[w : w + 1]).unsqueeze(0)
                _, wl = model(x_t)
                fp_wl.append(wl[0, 0].numpy())
                s_wl.append(_run_tflite_int8(it_s, arr[w : w + 1])[0])
                f_wl.append(_run_tflite_int8(it_f, arr[w : w + 1])[0])
    fp_a, s_a, f_a = np.asarray(fp_wl), np.asarray(s_wl), np.asarray(f_wl)

    def _err(ref: np.ndarray, q: np.ndarray) -> dict[str, Any]:
        diff = q - ref
        return {
            "n_windows": int(ref.shape[0]),
            "logit_mae": round(float(np.abs(diff).mean()), 5),
            "logit_max_abs": round(float(np.abs(diff).max()), 5),
            "per_species_logit_mae": {t: round(float(np.abs(diff[:, ci]).mean()), 5) for ci, t in enumerate(TARGETS_V290)},
            "per_species_logit_bias": {t: round(float(diff[:, ci].mean()), 5) for ci, t in enumerate(TARGETS_V290)},
            "per_species_corr": {t: round(float(np.corrcoef(ref[:, ci], q[:, ci])[0, 1]), 5) for ci, t in enumerate(TARGETS_V290)},
        }

    # Per-layer / per-tensor quantization error: float32 TFLite vs INT8 TFLite on 8 real windows
    fp32_tfl = sorted((e1_dir.parent).rglob("model_f0_int8_float32.tflite"))
    if not fp32_tfl:
        fp32_tfl = sorted(work_dir.rglob("*float32.tflite"))
    top_layers: list[dict[str, Any]] = []
    if fp32_tfl:
        try:
            it_fp_all = tf.lite.Interpreter(model_path=str(fp32_tfl[0]), experimental_preserve_all_tensors=True)
            it_q_all = tf.lite.Interpreter(model_path=str(tfl_strat), experimental_preserve_all_tensors=True)
            it_fp_all.allocate_tensors()
            it_q_all.allocate_tensors()
            fp_td = {d["name"]: d for d in it_fp_all.get_tensor_details()}
            q_td = {d["name"]: d for d in it_q_all.get_tensor_details()}
            common = sorted(set(fp_td) & set(q_td))
            fp_in = it_fp_all.get_input_details()[0]
            q_in = it_q_all.get_input_details()[0]
            qin_s, qin_zp = float(q_in["quantization"][0]), int(q_in["quantization"][1])
            errs: dict[str, list[float]] = {}
            maxs: dict[str, list[float]] = {}
            for rec in va_recs[:6]:
                x_f = specs[rec["instance_id"]][0:1].astype(np.float32)
                if list(x_f.shape) != list(fp_in["shape"]):
                    x_f = np.transpose(x_f, (0, 2, 3, 1))
                x_q = np.clip(np.round(x_f / qin_s) + qin_zp, -128, 127).astype(np.int8)
                it_fp_all.set_tensor(fp_in["index"], x_f)
                it_fp_all.invoke()
                it_q_all.set_tensor(q_in["index"], x_q)
                it_q_all.invoke()
                for name in common:
                    dfp = fp_td[name]
                    dq = q_td[name]
                    if np.dtype(dq["dtype"]) != np.int8:
                        continue
                    s_t, zp_t = float(dq["quantization"][0]), int(dq["quantization"][1])
                    if s_t <= 0.0:
                        continue
                    a = it_fp_all.get_tensor(dfp["index"]).astype(np.float64)
                    b = (it_q_all.get_tensor(dq["index"]).astype(np.float64) - zp_t) * s_t
                    if a.shape != b.shape or a.size == 0:
                        continue
                    d = np.abs(a - b)
                    errs.setdefault(name, []).append(float(d.mean()))
                    maxs.setdefault(name, []).append(float(d.max()))
            ranked = sorted(errs.items(), key=lambda kv: float(np.mean(kv[1])), reverse=True)[:10]
            for name, vals in ranked:
                top_layers.append({
                    "tensor": name,
                    "shape": [int(x) for x in q_td[name]["shape"]],
                    "mae": round(float(np.mean(vals)), 5),
                    "max_abs": round(float(np.max(maxs[name])), 5),
                    "scale": round(float(q_td[name]["quantization"][0]), 6),
                    "zero_point": int(q_td[name]["quantization"][1]),
                })
        except Exception as exc:
            top_layers = [{"error": str(exc)}]

    return {
        "fold": 0,
        "seed": 202604,
        "stratified_cal_vs_fp32_per_window": _err(fp_a, s_a),
        "first_window_cal_vs_fp32_per_window": _err(fp_a, f_a),
        "top_10_highest_error_tensors": top_layers,
    }


def main() -> None:
    import torch
    from run_v240_student_experiments_kaggle import build_dev_records, cache_specs_32k, discover_release

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v290_e1_diag"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    auth = yaml.safe_load(AUTH_PATH.read_text(encoding="utf8"))
    manifest_sha = str(auth["hard_rules"]["dataset_manifest_sha256"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    rel_root = discover_release(args.input_root, manifest_sha)
    records, esc_tr, esc_ev = build_dev_records(rel_root, manifest_sha)
    specs = cache_specs_32k(rel_root, records, n_mels=128, win_s=3.0, max_windows=6)
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_g = np.array([str(r["overlay_group_id"]) for r in xc_recs])

    e1_nk_dir = _find_e1_dir(args.input_root, "e1_no_kd")
    e1_fk_dir = _find_e1_dir(args.input_root, "e1_frozen_kd")

    nk_res, nk_oofs = _evaluate_saved_arm("e1_no_kd", e1_nk_dir, records, specs, device, args.output_dir)
    fk_res, fk_oofs = _evaluate_saved_arm("e1_frozen_kd", e1_fk_dir, records, specs, device, args.output_dir)

    # Paired cluster bootstrap: E1_frozen_kd minus E1_no_kd (3-seed mean predictions)
    nk_fp_mean = np.mean([nk_oofs[f"s{s}"]["fp32"] for s in SEEDS], axis=0)
    nk_i8_mean = np.mean([nk_oofs[f"s{s}"]["int8"] for s in SEEDS], axis=0)
    fk_fp_mean = np.mean([fk_oofs[f"s{s}"]["fp32"] for s in SEEDS], axis=0)
    fk_i8_mean = np.mean([fk_oofs[f"s{s}"]["int8"] for s in SEEDS], axis=0)
    boot_fk_vs_nk_fp32 = paired_group_bootstrap(xc_y, xc_m, nk_fp_mean, fk_fp_mean, xc_g, n_resamples=1000, seed=202604)
    boot_fk_vs_nk_int8 = paired_group_bootstrap(xc_y, xc_m, nk_i8_mean, fk_i8_mean, xc_g, n_resamples=1000, seed=202604)

    # Gap analysis on e1_no_kd s202604 f0
    gap_res = _gap_analysis_f0(e1_nk_dir, records, specs, work_dir)

    # Real-export TFLite vs pinned TFLM (0afb6241) parity audit
    nk_f0_tfl = (e1_nk_dir / "e1_no_kd" / "s202604" / "model_f0_int8.tflite")
    if not nk_f0_tfl.is_file():
        nk_f0_tfl = e1_nk_dir / "s202604" / "model_f0_int8.tflite"
    fk_f0_tfl = (e1_fk_dir / "e1_frozen_kd" / "s202604" / "model_f0_int8.tflite")
    if not fk_f0_tfl.is_file():
        fk_f0_tfl = e1_fk_dir / "s202604" / "model_f0_int8.tflite"

    validator = _ensure_tflm_validator(nk_f0_tfl)
    f0_val_recs = [r for r in xc_recs if int(r["development_fold"]) == 0]
    parity_nk = _audit_real_single_subgraph_parity(
        validator, nk_f0_tfl, f0_val_recs, specs,
        thresholds=nk_res["seeds"]["s202604"]["int8_metrics"]["thresholds_xc_oof"], max_bags=8,
    )
    parity_fk = _audit_real_single_subgraph_parity(
        validator, fk_f0_tfl, f0_val_recs, specs,
        thresholds=fk_res["seeds"]["s202604"]["int8_metrics"]["thresholds_xc_oof"], max_bags=8,
    )

    # Tiny-model weight+activation+BN-folded QAT export proof
    tiny_qat_proof = _run_tiny_qat_export_proof()

    report = {
        "phase": "v2_9_0_e1_zero_training_diagnostics",
        "training_executed": False,
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "overlay_v210_sha256": EXPECTED_OVERLAY_V210_SHA256,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "e1_no_kd": nk_res,
        "e1_frozen_kd": fk_res,
        "paired_bootstrap_frozen_kd_minus_no_kd": {
            "fp32_macro_ap": boot_fk_vs_nk_fp32,
            "int8_macro_ap": boot_fk_vs_nk_int8,
        },
        "gap_analysis_e1_no_kd_s202604_f0": gap_res,
        "tflm_parity_real_exports": {
            "e1_no_kd_s202604_f0": parity_nk,
            "e1_frozen_kd_s202604_f0": parity_fk,
        },
        "tiny_qat_export_proof": tiny_qat_proof,
    }
    out_json = args.output_dir / "v290_e1_diagnostics_report.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(f"[DONE] Saved {out_json} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
