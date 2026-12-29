"""BioCASE v2.7.0: Phase 9.2 Zero-Epoch ReLU6 PTQ & Actual-Model TFLite Micro Host Validation.

Strictly enforces:
- Owner authorization in configs/training/v2_7_0_phase9_2_relu6_ptq/authorization.yaml.
- ZERO gradient updates, ZERO retraining, ZERO QAT (exact frozen v2.4.0 weights preserved!).
- Replaces Hardsigmoid -> ReLU6(x + 3) / 6 (zero RELU_0_TO_1 op).
- Verifies FP32 numerical equivalence (original Hardsigmoid vs ReLU6) on deterministic inputs
  AND real held-out development windows before quantization.
- Full-INT8 PTQ using strictly train-only calibration records (XC fold != f + ESC-50 train folds 1-3).
- Audits every FlatBuffer against the pinned TFLM mobilenetv3 op resolver (zero float fallback).
- Evaluates BOTH variable-N_w NumPy MIL head AND actual exported 6-window INT8 MIL head FlatBuffer.
- Optionally builds & executes the pinned tflite-micro (0afb6241) host validator directly against
  the real exported fold-0 [1,128,301,3] encoder + [1,6,1280] MIL head (keeping private models
  off public GitHub while capturing public-safe host evidence).
- Keeps hardware_decision.owner_approved: false and locked_test_access_authorized: false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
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

from biocase_training.labels.policy import DEFAULT_TARGETS
from run_v250_phase9_mobilenetv3_int8_kaggle import (
    MAX_WINDOWS,
    N_MELS,
    T_FRAMES,
    WINDOW_LENGTH_S,
    _convert_onnx_to_full_int8_tflite,
    _exact_mil_pool_np,
    _run_tflite_int8,
    audit_tflite_flatbuffer,
    build_v240_mobilenetv3_model,
    discover_frozen_checkpoints,
    select_calibration_records,
    sha256_file,
)
from run_v260_phase9_qat_and_tflm_kaggle import replace_hardsigmoid_with_relu6

AUTH_PATH = REPO_ROOT / "configs/training/v2_7_0_phase9_2_relu6_ptq/authorization.yaml"
TARGETS = tuple(DEFAULT_TARGETS)


def verify_v270_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("phase9_2_relu6_ptq_authorized") is True
        and auth.get("quantization_policy", {}).get("gradient_updates_allowed") is False
        and auth.get("quantization_policy", {}).get("qat_authorized") is False
        and auth.get("quantization_policy", {}).get("allow_float_fallback") is False
        and auth.get("execution_environment", {}).get("locked_test_access_authorized") is False
        and auth.get("provisional_hardware_reference", {}).get("owner_approved") is False
    ):
        raise ValueError("v2.7.0 zero-epoch ReLU6 PTQ authorization check failed closed.")
    return auth


def state_dict_digest(state_dict: dict[str, Any]) -> str:
    """Order-independent SHA-256 over all floating/numeric parameter tensors (proves zero weight drift)."""
    h = hashlib.sha256()
    for k in sorted(state_dict.keys()):
        v = state_dict[k]
        arr = v.detach().cpu().contiguous().numpy() if hasattr(v, "detach") else np.asarray(v)
        h.update(k.encode("utf8"))
        h.update(str(arr.dtype).encode("utf8"))
        h.update(str(tuple(arr.shape)).encode("utf8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def verify_ops_against_tflm_allowlist(
    audit: dict[str, Any],
    allowed_ops: set[str],
    forbidden_ops: set[str],
) -> None:
    ops = set(audit.get("operators", []))
    bad = ops & forbidden_ops
    if bad:
        raise ValueError(f"Forbidden TFLM op(s) in {audit.get('file')}: {sorted(bad)}")
    unsupported = ops - allowed_ops
    if unsupported:
        raise ValueError(f"Unsupported TFLM op(s) in {audit.get('file')}: {sorted(unsupported)}")


def _pad_bag_to_max_windows(embs: np.ndarray, max_windows: int = MAX_WINDOWS) -> np.ndarray:
    if embs.shape[0] < max_windows:
        pad = np.repeat(embs[-1:], max_windows - embs.shape[0], axis=0)
        embs = np.concatenate([embs, pad], axis=0)
    return embs[:max_windows].astype(np.float32)


def _export_and_audit_pair(
    model: Any,
    cal_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    out_dir: Path,
    work_dir: Path,
    prefix: str,
    allowed_ops: set[str],
    forbidden_ops: set[str],
) -> tuple[Path, Path, dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    import torch

    def _export_onnx(mod: Any, dummy: Any, out_p: Path, in_name: str, out_name: str) -> None:
        mod.eval()
        try:
            torch.onnx.export(
                mod, dummy, str(out_p),
                input_names=[in_name], output_names=[out_name], opset_version=17, dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                mod, dummy, str(out_p),
                input_names=[in_name], output_names=[out_name], opset_version=17,
            )
        mod.eval()

    class _EncWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
            return self.m.encoder(x_nchw)

    class _HeadWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, emb: torch.Tensor) -> torch.Tensor:
            return self.m.forward_mil_head(emb)

    model.eval()
    rep_enc = [specs[r["instance_id"]][0:1].astype(np.float32) for r in cal_recs]
    enc_onnx = work_dir / f"{prefix}_enc.onnx"
    enc_tfl = out_dir / f"{prefix}_encoder_int8.tflite"
    _export_onnx(_EncWrap(model).eval(), torch.zeros(1, 3, N_MELS, T_FRAMES), enc_onnx, "spec_nchw", "emb")
    enc_backend, enc_sig_shape = _convert_onnx_to_full_int8_tflite(enc_onnx, work_dir, enc_tfl, rep_enc)
    enc_audit = audit_tflite_flatbuffer(enc_tfl, require_full_int8=True)
    enc_audit["onnx2tf_backend"] = enc_backend
    enc_audit["saved_model_input_shape"] = enc_sig_shape
    verify_ops_against_tflm_allowlist(enc_audit, allowed_ops, forbidden_ops)

    rep_emb = []
    with torch.no_grad():
        for r in cal_recs[: min(120, len(cal_recs))]:
            arr = specs[r["instance_id"]]
            e = model.forward_windows(torch.from_numpy(arr).unsqueeze(0))[0].numpy()
            rep_emb.append(_pad_bag_to_max_windows(e, MAX_WINDOWS)[None, ...])
    head_onnx = work_dir / f"{prefix}_head.onnx"
    head_tfl = out_dir / f"{prefix}_mil_head_int8.tflite"
    _export_onnx(_HeadWrap(model).eval(), torch.zeros(1, MAX_WINDOWS, model.emb_dim), head_onnx, "win_emb", "logits")
    head_backend, head_sig_shape = _convert_onnx_to_full_int8_tflite(
        head_onnx, work_dir, head_tfl, rep_emb, keep_input_names=("win_emb",)
    )
    head_audit = audit_tflite_flatbuffer(head_tfl, require_full_int8=True)
    head_audit["onnx2tf_backend"] = head_backend
    head_audit["saved_model_input_shape"] = head_sig_shape
    verify_ops_against_tflm_allowlist(head_audit, allowed_ops, forbidden_ops)

    hw = {
        "w0": model.attn[0].weight.detach().numpy(),
        "b0": model.attn[0].bias.detach().numpy(),
        "w2": model.attn[2].weight.detach().numpy(),
        "b2": model.attn[2].bias.detach().numpy(),
        "hw": model.head.weight.detach().numpy(),
        "hb": model.head.bias.detach().numpy(),
    }
    return enc_tfl, head_tfl, enc_audit, head_audit, hw


def _try_run_actual_tflm_validation(
    encoder_path: Path,
    head_path: Path,
    *,
    encoder_arena_bytes: int = 8 * 1024 * 1024,
    head_arena_bytes: int = 256 * 1024,
    max_lsb_diff: int = 1,
) -> dict[str, Any]:
    """Attempt real pinned tflite-micro (0afb6241) execution on exported fold-0 MobileNetV3-Large."""
    missing = [tool for tool in ("git", "make", "g++") if shutil.which(tool) is None]
    if missing:
        return {"status": "skipped_missing_build_tools", "missing": missing, "physical_esp32_measured": False}
    build_script = REPO_ROOT / "tools/tflm_host_validator/build_and_run.sh"
    verify_script = REPO_ROOT / "tools/tflm_host_validator/verify_mbv3_tflm.py"
    build_dir = Path("/tmp/biocase_tflm_build_v270")
    env = dict(**__import__("os").environ, TFLM_BUILD_DIR=str(build_dir))
    proc_b = subprocess.run(
        ["bash", str(build_script), str(encoder_path), str(encoder_arena_bytes)],
        capture_output=True, text=True, check=False, env=env,
    )
    validator = build_dir / "tflm_host_validator"
    if not validator.is_file():
        return {
            "status": "build_failed",
            "rc": proc_b.returncode,
            "stderr_tail": proc_b.stderr[-1000:],
            "physical_esp32_measured": False,
        }
    proc_v = subprocess.run(
        [
            sys.executable, str(verify_script),
            "--validator", str(validator),
            "--encoder", str(encoder_path),
            "--mil-head", str(head_path),
            "--encoder-arena-bytes", str(encoder_arena_bytes),
            "--head-arena-bytes", str(head_arena_bytes),
            "--max-lsb-diff", str(max_lsb_diff),
            "--no-fail-on-parity",
        ],
        capture_output=True, text=True, check=False,
    )
    if proc_v.stdout and "{" in proc_v.stdout:
        try:
            # verify_mbv3_tflm.py may print single-line JSON diagnostics before the final indented summary object.
            decoder = json.JSONDecoder()
            idx = 0
            last_obj: dict[str, Any] | None = None
            text = proc_v.stdout
            while idx < len(text):
                pos = text.find("{", idx)
                if pos == -1:
                    break
                obj, end = decoder.raw_decode(text, pos)
                if isinstance(obj, dict):
                    last_obj = obj
                idx = end
            if last_obj is not None:
                last_obj["verify_rc"] = proc_v.returncode
                return last_obj
        except json.JSONDecodeError:
            pass
    return {
        "status": "verify_failed",
        "rc": proc_v.returncode,
        "stdout_tail": proc_v.stdout[-1000:],
        "stderr_tail": proc_v.stderr[-1000:],
        "physical_esp32_measured": False,
    }


def main() -> None:
    import tensorflow as tf
    import torch
    from run_v240_student_experiments_kaggle import (
        build_dev_records,
        cache_specs_32k,
        compute_masked_nested_metrics,
        discover_release,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v270_phase9_2_ptq"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v270_phase9_2_ptq_results.tar.gz"))
    parser.add_argument("--max-cal-records", type=int, default=220)
    parser.add_argument("--skip-tflm-build", action="store_true")
    args = parser.parse_args()

    auth = verify_v270_authorization()
    allowed_ops = set(auth["tflm_supported_ops_mobilenetv3"])
    forbidden_ops = set(auth["acceptance_criteria"]["forbidden_tflm_ops"])
    max_lsb_diff = int(auth["acceptance_criteria"]["max_tflite_vs_tflm_int8_lsb_diff"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_onnx_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    rel_root = discover_release(args.input_root, auth["dataset_manifest_sha256"])
    cand = auth["frozen_candidate"]
    ckpts = discover_frozen_checkpoints(args.input_root, cand["experiment_id"], cand["checkpoint_hashes"])

    records, esc_tr, esc_ev = build_dev_records(rel_root, auth["dataset_manifest_sha256"])
    print(f"Loaded {len(records)} dev records (esc_train={len(esc_tr)}, esc_eval={len(esc_ev)}, locked_test=0).", flush=True)
    specs = cache_specs_32k(rel_root, records, n_mels=N_MELS, win_s=WINDOW_LENGTH_S, max_windows=MAX_WINDOWS)

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]
    esc_ev_recs = [r for r in records if r["is_esc_eval"]]

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    rw_y = np.stack([r["y"] for r in rw_ev], axis=0)
    rw_m = np.stack([r["eval_mask"] for r in rw_ev], axis=0)

    fp32_orig_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    fp32_relu6_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    int8_np_mil_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    int8_fb_mil_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    rw_int8_acc = np.zeros((len(rw_ev), len(TARGETS)), dtype=np.float64)
    esc_int8_acc = np.zeros((len(esc_ev_recs), len(TARGETS)), dtype=np.float64)
    fold_audits: dict[str, Any] = {}
    tflm_f0_result: dict[str, Any] = {"status": "not_run"}

    status = "completed"
    t0 = time.perf_counter()
    try:
        for fold in range(5):
            print(f"=== [v2.7.0 zero-epoch ReLU6 PTQ] fold {fold} (cal<={args.max_cal_records}) ===", flush=True)
            sd = torch.load(str(ckpts[fold]), map_location="cpu", weights_only=True)
            orig_model = build_v240_mobilenetv3_model(sd)
            digest_before = state_dict_digest(orig_model.state_dict())

            relu6_model = build_v240_mobilenetv3_model(sd)
            n_rep = replace_hardsigmoid_with_relu6(relu6_model)
            digest_after = state_dict_digest(relu6_model.state_dict())
            if digest_before != digest_after:
                raise AssertionError(f"Weight digest changed on fold {fold} after Hardsigmoid->ReLU6 replacement!")

            # Deterministic FP32 equivalence check
            det_x = torch.linspace(-2.0, 2.0, 3 * N_MELS * T_FRAMES, dtype=torch.float32).reshape(1, 1, 3, N_MELS, T_FRAMES)
            with torch.no_grad():
                det_orig = orig_model(det_x)[0].numpy()
                det_r6 = relu6_model(det_x)[0].numpy()
            det_max_logit_diff = float(np.max(np.abs(det_orig - det_r6)))
            if det_max_logit_diff >= 1e-4:
                raise AssertionError(f"Deterministic FP32 Hardsigmoid vs ReLU6 diff too large: {det_max_logit_diff}")

            cal_recs, cal_prov = select_calibration_records(records, held_out_fold=fold, max_records=args.max_cal_records)
            enc_tfl, head_tfl, enc_audit, head_audit, hw = _export_and_audit_pair(
                relu6_model, cal_recs, specs, args.output_dir, work_dir, f"f{fold}", allowed_ops, forbidden_ops
            )

            enc_it = tf.lite.Interpreter(
                model_path=str(enc_tfl),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            enc_it.allocate_tensors()
            head_it = tf.lite.Interpreter(
                model_path=str(head_tfl),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            head_it.allocate_tensors()

            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            real_max_fp32_logit_diff = 0.0
            max_head_vs_np_logit_diff = 0.0
            orig_model.eval()
            relu6_model.eval()
            for i in va_idx:
                arr = specs[xc_recs[i]["instance_id"]]
                xt = torch.from_numpy(arr).unsqueeze(0)
                with torch.no_grad():
                    pt_orig = orig_model(xt)[0][0].numpy()
                    pt_r6 = relu6_model(xt)[0][0].numpy()
                real_max_fp32_logit_diff = max(real_max_fp32_logit_diff, float(np.max(np.abs(pt_orig - pt_r6))))
                embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                q_np_l = _exact_mil_pool_np(embs_q, hw)
                q_fb_l = _run_tflite_int8(head_it, _pad_bag_to_max_windows(embs_q, MAX_WINDOWS)[None, ...])[0]
                if arr.shape[0] == MAX_WINDOWS:
                    max_head_vs_np_logit_diff = max(max_head_vs_np_logit_diff, float(np.max(np.abs(q_np_l - q_fb_l))))
                fp32_orig_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(pt_orig, -30, 30)))
                fp32_relu6_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(pt_r6, -30, 30)))
                int8_np_mil_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(q_np_l, -30, 30)))
                int8_fb_mil_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(q_fb_l, -30, 30)))

            for j, r in enumerate(rw_ev):
                arr = specs[r["instance_id"]]
                embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                q_fb_l = _run_tflite_int8(head_it, _pad_bag_to_max_windows(embs_q, MAX_WINDOWS)[None, ...])[0]
                rw_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(q_fb_l, -30, 30)))) / 5.0
            for j, r in enumerate(esc_ev_recs):
                arr = specs[r["instance_id"]]
                embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                q_fb_l = _run_tflite_int8(head_it, _pad_bag_to_max_windows(embs_q, MAX_WINDOWS)[None, ...])[0]
                esc_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(q_fb_l, -30, 30)))) / 5.0

            fold_audits[f"f{fold}"] = {
                "fp32_checkpoint_sha256": sha256_file(ckpts[fold]),
                "state_dict_digest_before_after_match": True,
                "state_dict_digest": digest_after,
                "hardsigmoid_replaced_count": n_rep,
                "deterministic_fp32_max_abs_logit_diff": round(det_max_logit_diff, 8),
                "real_dev_windows_fp32_max_abs_logit_diff": round(real_max_fp32_logit_diff, 8),
                "mil_head_int8_vs_np_max_abs_logit_diff_6w": round(max_head_vs_np_logit_diff, 5),
                "calibration_records": len(cal_prov),
                "calibration_cohorts": {
                    c: sum(1 for p in cal_prov if p["source_cohort"] == c)
                    for c in sorted({p["source_cohort"] for p in cal_prov})
                },
                "calibration_folds": sorted({int(p["development_fold"]) for p in cal_prov if p["source_cohort"] == "xeno-canto"}),
                "encoder_audit": enc_audit,
                "mil_head_audit": head_audit,
            }
            print(
                f"  [DONE] f{fold}: enc={enc_audit['bytes']:,}B ops={enc_audit['operators']} "
                f"head={head_audit['bytes']:,}B fp32_diff={real_max_fp32_logit_diff:.2e} "
                f"head_diff_6w={max_head_vs_np_logit_diff:.4f}",
                flush=True,
            )

            if fold == 0 and not args.skip_tflm_build:
                tflm_f0_result = _try_run_actual_tflm_validation(
                    enc_tfl, head_tfl, max_lsb_diff=max_lsb_diff
                )
                print(f"  [TFLM ACTUAL F0] {json.dumps(tflm_f0_result)}", flush=True)
    except Exception:
        status = "failed_with_recovery_export"
        raise
    finally:
        elapsed = round(time.perf_counter() - t0, 1)
        report: dict[str, Any] = {
            "phase": "phase_9_2_zero_epoch_relu6_ptq",
            "status": status,
            "model_id": cand["experiment_id"],
            "gradient_updates_performed": 0,
            "locked_test_used": False,
            "hardware_owner_approved": False,
            "elapsed_seconds": elapsed,
            "actual_model_tflm_f0_validation": tflm_f0_result,
            "fold_audits": fold_audits,
        }
        if status == "completed":
            fp32_orig_m = compute_masked_nested_metrics(xc_y, xc_m, fp32_orig_oof, xc_f)
            fp32_r6_m = compute_masked_nested_metrics(xc_y, xc_m, fp32_relu6_oof, xc_f)
            int8_np_m = compute_masked_nested_metrics(xc_y, xc_m, int8_np_mil_oof, xc_f)
            int8_fb_m = compute_masked_nested_metrics(xc_y, xc_m, int8_fb_mil_oof, xc_f)
            thr = int8_fb_m["thresholds_xc_oof"]
            esc_hours = sum(r["decoded_duration_s"] for r in esc_ev_recs) / 3600.0
            esc_eval = {
                name: {
                    "n": len(esc_ev_recs),
                    "fp": int((esc_int8_acc[:, ci] >= thr[name]).sum()),
                    "fpr": round(int((esc_int8_acc[:, ci] >= thr[name]).sum()) / max(1, len(esc_ev_recs)), 5),
                    "fp_per_hour": round(int((esc_int8_acc[:, ci] >= thr[name]).sum()) / max(1e-6, esc_hours), 2),
                }
                for ci, name in enumerate(TARGETS)
            }
            rw_rec = {
                name: {"all": round(float((rw_int8_acc[(rw_y[:, ci] == 1.0) & (rw_m[:, ci] > 0.0), ci] >= thr[name]).mean()), 5)}
                for ci, name in enumerate(TARGETS)
            }
            oof_df = pd.DataFrame({
                "instance_id": [r["instance_id"] for r in xc_recs],
                "development_fold": xc_f,
                **{f"y_{t}": xc_y[:, i] for i, t in enumerate(TARGETS)},
                **{f"m_{t}": xc_m[:, i] for i, t in enumerate(TARGETS)},
                **{f"p_fp32_orig_{t}": fp32_orig_oof[:, i] for i, t in enumerate(TARGETS)},
                **{f"p_fp32_relu6_{t}": fp32_relu6_oof[:, i] for i, t in enumerate(TARGETS)},
                **{f"p_int8_np_mil_{t}": int8_np_mil_oof[:, i] for i, t in enumerate(TARGETS)},
                **{f"p_int8_fb_mil_{t}": int8_fb_mil_oof[:, i] for i, t in enumerate(TARGETS)},
            })
            oof_p = args.output_dir / "phase9_2_oof_predictions.parquet"
            oof_df.to_parquet(oof_p, index=False)
            report.update({
                "fp32_orig_metrics": fp32_orig_m,
                "fp32_relu6_metrics": fp32_r6_m,
                "int8_np_mil_metrics": int8_np_m,
                "int8_full_two_subgraph_metrics": int8_fb_m,
                "rw_recall_int8": rw_rec,
                "esc50_heldout_eval_int8": esc_eval,
                "oof_sha256": sha256_file(oof_p),
                "f0_total_int8_bytes": fold_audits["f0"]["encoder_audit"]["bytes"] + fold_audits["f0"]["mil_head_audit"]["bytes"],
                "acceptance_gate_check": {
                    "ap_pass": int8_fb_m["within_xc_macro_ap"] >= 0.90,
                    "f1_nested_pass": int8_fb_m["within_xc_macro_f1_nested"] >= 0.90,
                    "both_pass": (int8_fb_m["within_xc_macro_ap"] >= 0.90 and int8_fb_m["within_xc_macro_f1_nested"] >= 0.90),
                },
            })
            print(
                f"[SUMMARY v2.7.0] FP32_orig AP={fp32_orig_m['within_xc_macro_ap']:.5f} F1_n={fp32_orig_m['within_xc_macro_f1_nested']:.5f} | "
                f"FP32_relu6 AP={fp32_r6_m['within_xc_macro_ap']:.5f} F1_n={fp32_r6_m['within_xc_macro_f1_nested']:.5f} | "
                f"INT8_2sub AP={int8_fb_m['within_xc_macro_ap']:.5f} F1_n={int8_fb_m['within_xc_macro_f1_nested']:.5f} "
                f"ESC50=({esc_eval['red_billed_quelea']['fp']},{esc_eval['village_weaver']['fp']},{esc_eval['common_bulbul']['fp']})",
                flush=True,
            )

        (args.output_dir / "phase9_2_relu6_ptq_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        with tarfile.open(args.export_archive, "w:gz") as tf_arc:
            for p in sorted(args.output_dir.iterdir()):
                if p.name == "_onnx_tmp":
                    continue
                tf_arc.add(p, arcname=f"biocase_v270_phase9_2_ptq/{p.name}")
        print(
            f"Exported v2.7.0 archive ({status}): {args.export_archive} "
            f"({args.export_archive.stat().st_size:,} bytes, sha256={sha256_file(args.export_archive)})",
            flush=True,
        )


if __name__ == "__main__":
    main()
