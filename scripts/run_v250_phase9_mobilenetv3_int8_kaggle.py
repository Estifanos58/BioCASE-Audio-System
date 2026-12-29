"""BioCASE v2.5.0: Phase 9 Software-Side Full-INT8 Quantization & Export Validation for V240-08_mobilenetv3_large_wkd.

Strictly enforces:
- Owner authorization in configs/training/v2_5_0_phase9_export/export_authorization.yaml.
- Zero locked_test / excluded access (VerifiedDevelopmentReader).
- Exact SHA-256 verification of all 5 frozen V240-08 FP32 checkpoints (never retrained or altered).
- Train-only calibration per fold (XC fold != f + ESC-50 train folds 1-3; zero overlap with val/esc_eval/locked_test).
- Exact two-subgraph gated attention MIL decomposition:
    Subgraph A: encoder_f{f}_int8.tflite   [1, 128, 301, 3] (int8) -> emb [1, D] (int8)
    Subgraph B: mil_head_f{f}_int8.tflite  [1, N_w, D]      (int8) -> logits [1, 3] (int8)
- Full-INT8 TFLITE_BUILTINS_INT8 conversion with INT8 I/O and zero float fallback (audited directly on FlatBuffer).
- Leak-free INT8 OOF degradation audit vs frozen v2.4.0 FP32 baseline (AP=0.96563, F1_nested=0.91762).
- Keeps hardware_decision.owner_approved: false untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

AUTH_PATH = REPO_ROOT / "configs/training/v2_5_0_phase9_export/export_authorization.yaml"
TARGETS = tuple(DEFAULT_TARGETS)
BACKBONE_NAME = "mobilenetv3_large_100.ra_in1k"
SAMPLE_RATE_HZ = 32000
WINDOW_LENGTH_S = 3.0
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 320
F_MIN_HZ = 100.0
F_MAX_HZ = 14000.0
MAX_WINDOWS = 6
T_FRAMES = 301


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_phase9_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("phase9_software_export_authorized") is True
        and auth.get("execution_environment", {}).get("locked_test_access_authorized") is False
        and auth.get("provisional_hardware_reference", {}).get("owner_approved") is False
        and auth.get("quantization_policy", {}).get("allow_float_fallback") is False
    ):
        raise ValueError("v2.5.0 Phase 9 authorization check failed closed.")
    return auth


def select_calibration_records(
    records: list[dict[str, Any]],
    held_out_fold: int,
    *,
    max_records: int = 160,
    seed: int = 20261228,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select strictly training-eligible calibration records for `held_out_fold` (fail-closed)."""
    eligible = []
    for r in records:
        role = str(r.get("split_role", ""))
        cohort = str(r.get("source_cohort", ""))
        fold = int(r.get("development_fold", -1))
        if role in {"locked_test", "excluded", "unknown", "validation"}:
            continue
        if cohort == "xeno-canto" and fold != held_out_fold:
            eligible.append(r)
        elif cohort == "esc50" and bool(r.get("is_esc_train")):
            eligible.append(r)
    if not eligible:
        raise ValueError(f"Zero eligible calibration records found for held_out_fold={held_out_fold}.")

    rng = np.random.default_rng(seed + held_out_fold)
    # Stratified sample ensuring every target species positive + clean negatives + ESC-50 train.
    chosen_ids: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for ci in range(len(TARGETS)):
        pos_c = [r for r in eligible if float(r["y"][ci]) == 1.0 and r["instance_id"] not in chosen_ids]
        rng.shuffle(pos_c)
        for r in pos_c[:25]:
            chosen.append(r)
            chosen_ids.add(r["instance_id"])
    rest = [r for r in eligible if r["instance_id"] not in chosen_ids]
    rng.shuffle(rest)
    for r in rest[: max(0, max_records - len(chosen))]:
        chosen.append(r)
        chosen_ids.add(r["instance_id"])

    # Hard fail-closed contamination assertion.
    for r in chosen:
        if str(r.get("split_role")) in {"locked_test", "excluded", "validation"}:
            raise PermissionError(f"Forbidden calibration role detected: {r['instance_id']} ({r['split_role']})")
        if str(r.get("source_cohort")) == "xeno-canto" and int(r["development_fold"]) == held_out_fold:
            raise PermissionError(f"Held-out fold leakage into calibration: {r['instance_id']} fold={held_out_fold}")
        if str(r.get("source_cohort")) == "esc50" and bool(r.get("is_esc_eval")):
            raise PermissionError(f"ESC-50 eval leakage into calibration: {r['instance_id']}")

    prov = [
        {
            "instance_id": r["instance_id"],
            "source_cohort": r["source_cohort"],
            "split_role": r["split_role"],
            "development_fold": int(r["development_fold"]),
            "is_esc_train": bool(r.get("is_esc_train", False)),
        }
        for r in chosen
    ]
    return chosen, prov


def audit_tflite_flatbuffer(model_path: Path, *, require_full_int8: bool = True) -> dict[str, Any]:
    """Audit TFLite FlatBuffer operators, tensor dtypes, I/O shapes, and quantization parameters."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_det = interp.get_input_details()
    out_det = interp.get_output_details()
    ops = sorted({str(op.get("op_name", "")) for op in interp._get_ops_details()})
    tensor_dtypes: dict[str, int] = {}
    float_tensors = []
    for td in interp.get_tensor_details():
        dt = np.dtype(td["dtype"]).name
        tensor_dtypes[dt] = tensor_dtypes.get(dt, 0) + 1
        if dt in {"float32", "float16", "bfloat16"}:
            float_tensors.append(td["name"])

    if require_full_int8:
        if float_tensors:
            raise ValueError(f"Float fallback tensors found in {model_path.name}: {float_tensors[:5]}")
        for d in in_det + out_det:
            if np.dtype(d["dtype"]) != np.int8:
                raise ValueError(f"Non-INT8 I/O tensor {d['name']}: {d['dtype']}")
            scale = float(d["quantization"][0])
            if scale <= 0.0:
                raise ValueError(f"Non-positive quantization scale for {d['name']}: {scale}")

    return {
        "file": model_path.name,
        "bytes": int(model_path.stat().st_size),
        "sha256": sha256_file(model_path),
        "operators": ops,
        "num_operators": len(ops),
        "tensor_dtype_counts": tensor_dtypes,
        "float_tensor_count": len(float_tensors),
        "inputs": [
            {
                "name": d["name"],
                "shape": [int(x) for x in d["shape"]],
                "dtype": np.dtype(d["dtype"]).name,
                "scale": float(d["quantization"][0]),
                "zero_point": int(d["quantization"][1]),
            }
            for d in in_det
        ],
        "outputs": [
            {
                "name": d["name"],
                "shape": [int(x) for x in d["shape"]],
                "dtype": np.dtype(d["dtype"]).name,
                "scale": float(d["quantization"][0]),
                "zero_point": int(d["quantization"][1]),
            }
            for d in out_det
        ],
    }


def build_v240_mobilenetv3_model(state_dict: dict[str, Any]) -> Any:
    """Reconstruct exact V240-08 MobileNetV3-Large + gated attention MIL model in strict FP32."""
    import timm
    import torch
    import torch.nn as nn

    class _EdgeTimmAttnMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = timm.create_model(
                BACKBONE_NAME, pretrained=False, in_chans=3, num_classes=0, global_pool="avg"
            )
            with torch.no_grad():
                probe = self.encoder(torch.zeros(1, 3, N_MELS, T_FRAMES))
                dim = int(probe.reshape(1, -1).shape[-1])
            self.emb_dim = dim
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.drop = nn.Dropout(0.0)
            self.head = nn.Linear(dim, len(TARGETS))

        def forward_encoder(self, x_nhwc: torch.Tensor) -> torch.Tensor:
            # Export-friendly NHWC [1, 128, 301, 3] -> NCHW -> emb [1, D]
            return self.encoder(x_nhwc.permute(0, 3, 1, 2).contiguous())

        def forward_mil_head(self, emb: torch.Tensor) -> torch.Tensor:
            # Exact gated attention MIL over [B, N_w, D] -> logits [B, 3]
            raw_a = self.attn(emb).squeeze(-1)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(pooled)

        def forward_windows(self, x: torch.Tensor) -> torch.Tensor:
            b, n, c, h, w = x.shape
            return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

        def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(pooled), w

    m = _EdgeTimmAttnMIL().float()
    m.load_state_dict(state_dict, strict=True)
    m.eval()
    return m


def _find_saved_model_dir(root_dir: Path) -> Path | None:
    for marker in ("saved_model.pb", "saved_model.pbtxt"):
        if (root_dir / marker).is_file():
            return root_dir
        hits = sorted(p.parent for p in root_dir.rglob(marker) if p.is_file())
        if hits:
            return hits[0]
    return None


def _convert_onnx_to_full_int8_tflite(
    onnx_path: Path,
    work_dir: Path,
    out_tflite: Path,
    rep_samples: list[np.ndarray],
    *,
    keep_input_names: tuple[str, ...] = (),
) -> tuple[str, list[int]]:
    """Convert ONNX -> TF SavedModel (onnx2tf) -> strict full-INT8 TFLite (zero float fallback).

    Handles both onnx2tf v1.x (default SavedModel) and v2.x (default flatbuffer_direct).
    Returns (backend_used, tflite_input_shape).
    """
    import shutil
    import tensorflow as tf

    saved_dir = work_dir / f"{onnx_path.stem}_tf"
    if saved_dir.exists():
        shutil.rmtree(saved_dir)
    saved_dir.mkdir(parents=True, exist_ok=True)

    base_cmd = [
        sys.executable, "-m", "onnx2tf",
        "-i", str(onnx_path),
        "-o", str(saved_dir),
        "-osd",
        "--non_verbose",
    ]
    if keep_input_names:
        base_cmd.extend(["-kt", *keep_input_names])

    # Try flatbuffer_direct with explicit SavedModel emission first (onnx2tf v2.x),
    # then fall back to legacy tf_converter backend if no SavedModel was written.
    attempts = [
        ("flatbuffer_direct_saved_model", base_cmd + ["--flatbuffer_direct_output_saved_model"]),
        ("tf_converter", base_cmd + ["--tflite_backend", "tf_converter"]),
    ]
    sm_dir: Path | None = None
    backend_used = ""
    last_err = ""
    for label, cmd in attempts:
        if saved_dir.exists():
            shutil.rmtree(saved_dir)
        saved_dir.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        found = _find_saved_model_dir(saved_dir)
        if proc.returncode == 0 and found is not None:
            sm_dir = found
            backend_used = label
            break
        last_err = f"[{label}] rc={proc.returncode} stderr={proc.stderr[-600:]}"

    if sm_dir is None:
        files = sorted(str(p.relative_to(saved_dir)) for p in saved_dir.rglob("*") if p.is_file())
        raise FileNotFoundError(
            f"onnx2tf did not produce saved_model.pb under {saved_dir}. "
            f"Files={files[:20]}. Last error: {last_err}"
        )

    converter = tf.lite.TFLiteConverter.from_saved_model(str(sm_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    # Peek expected SavedModel/TFLite input shape via concrete function signature so rep_gen matches layout.
    loaded = tf.saved_model.load(str(sm_dir))
    sig = loaded.signatures.get("serving_default") or next(iter(loaded.signatures.values()))
    sig_in = next(iter(sig.structured_input_signature[1].values()))
    expected_shape = [int(d) if d is not None else 1 for d in sig_in.shape]

    def _align_sample(arr: np.ndarray) -> np.ndarray:
        a = arr.astype(np.float32)
        if list(a.shape) == expected_shape:
            return a
        if a.ndim == 4 and len(expected_shape) == 4:
            # Auto-align NCHW [1,C,H,W] <-> NHWC [1,H,W,C] strictly when shapes match.
            nchw_to_nhwc = np.transpose(a, (0, 2, 3, 1))
            if list(nchw_to_nhwc.shape) == expected_shape:
                return nchw_to_nhwc
            nhwc_to_nchw = np.transpose(a, (0, 3, 1, 2))
            if list(nhwc_to_nchw.shape) == expected_shape:
                return nhwc_to_nchw
        raise ValueError(f"Calibration sample shape {list(a.shape)} does not match SavedModel input {expected_shape}.")

    def rep_gen():
        for arr in rep_samples:
            yield [_align_sample(arr)]

    converter.representative_dataset = rep_gen
    tflite_bytes = converter.convert()
    out_tflite.write_bytes(tflite_bytes)
    return backend_used, expected_shape


def _run_tflite_int8(interp: Any, x_f32: np.ndarray) -> np.ndarray:
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    target_shape = [int(d) for d in in_det["shape"]]
    arr = x_f32.astype(np.float32)
    if list(arr.shape) != target_shape:
        if arr.ndim == 4 and len(target_shape) == 4:
            t1 = np.transpose(arr, (0, 2, 3, 1))
            t2 = np.transpose(arr, (0, 3, 1, 2))
            if list(t1.shape) == target_shape:
                arr = t1
            elif list(t2.shape) == target_shape:
                arr = t2
            else:
                raise ValueError(f"Input shape {list(arr.shape)} cannot be aligned to TFLite input {target_shape}.")
        else:
            raise ValueError(f"Input shape {list(arr.shape)} does not match TFLite input {target_shape}.")
    in_s, in_zp = float(in_det["quantization"][0]), int(in_det["quantization"][1])
    out_s, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])
    x_q = np.clip(np.round(arr / in_s) + in_zp, -128, 127).astype(np.int8)
    interp.set_tensor(in_det["index"], x_q)
    interp.invoke()
    y_q = interp.get_tensor(out_det["index"]).astype(np.int32)
    return ((y_q - out_zp) * out_s).astype(np.float32)


def discover_frozen_checkpoints(
    input_root: Path,
    exp_dir_name: str,
    expected_hashes: dict[str, str],
) -> dict[int, Path]:
    """Discover all 5 frozen fold checkpoints scoped to `exp_dir_name` with exact SHA-256 verification."""
    ckpts: dict[int, Path] = {}
    for fname, exp_sha in sorted(expected_hashes.items()):
        matches = sorted(p for p in input_root.rglob(fname) if p.is_file() and p.parent.name == exp_dir_name)
        if not matches:
            matches = sorted(p for p in input_root.rglob(fname) if p.is_file() and sha256_file(p) == exp_sha)
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected 1 copy of {exp_dir_name}/{fname} under {input_root}, found {len(matches)}."
            )
        act = sha256_file(matches[0])
        if act != exp_sha:
            raise ValueError(f"SHA mismatch for {fname}: expected={exp_sha}, actual={act}")
        fold = int(fname.split("_f")[1].split("_")[0])
        ckpts[fold] = matches[0]
    return ckpts


def _exact_mil_pool_np(embs_nw_d: np.ndarray, head_weights: dict[str, np.ndarray]) -> np.ndarray:
    """Exact NumPy gated attention MIL matching PyTorch `forward_mil_head` for variable N_w."""
    h = np.tanh(embs_nw_d @ head_weights["w0"].T + head_weights["b0"])
    raw_a = (h @ head_weights["w2"].T + head_weights["b2"]).squeeze(-1)
    raw_a = raw_a - np.max(raw_a)
    w = np.exp(raw_a) / np.sum(np.exp(raw_a))
    pooled = (embs_nw_d * w[:, None]).sum(axis=0)
    return (pooled @ head_weights["hw"].T + head_weights["hb"]).astype(np.float32)


def main() -> None:
    import tensorflow as tf
    import torch
    from run_v240_student_experiments_kaggle import (
        build_dev_records,
        cache_specs_32k,
        compute_masked_nested_metrics,
        discover_release,
        discover_teacher_checkpoints,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v250_phase9"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v250_phase9_int8_results.tar.gz"))
    parser.add_argument("--max-cal-records", type=int, default=160)
    parser.add_argument("--export-fold", type=int, default=0, help="Primary fold saved for TFLM host CI check.")
    args = parser.parse_args()

    auth = verify_phase9_authorization()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_onnx_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    def _export_onnx(mod: Any, dummy: Any, out_p: Path, in_name: str, out_name: str) -> None:
        # Always export wrapper in eval() mode so PyTorch does not restore BatchNorm to training=True!
        mod.eval()
        # PyTorch 2.9+ defaults to dynamo=True; prefer classic TorchScript ONNX for onnx2tf stability.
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

    rel_root = discover_release(args.input_root, auth["dataset_manifest_sha256"])
    ckpt_hashes = auth["frozen_candidate"]["checkpoint_hashes"]
    exp_dir_name = str(auth["frozen_candidate"]["experiment_id"])
    ckpts = discover_frozen_checkpoints(args.input_root, exp_dir_name, ckpt_hashes)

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

    fp32_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    int8_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    rw_int8_acc = np.zeros((len(rw_ev), len(TARGETS)), dtype=np.float64)
    esc_int8_acc = np.zeros((len(esc_ev_recs), len(TARGETS)), dtype=np.float64)
    fold_audits: dict[str, Any] = {}

    class _EncWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
            # Canonical NCHW ONNX input [1, 3, 128, 301] so onnx2tf converts cleanly to NHWC [1, 128, 301, 3].
            return self.m.encoder(x_nchw)

    class _MilHeadWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, emb: torch.Tensor) -> torch.Tensor:
            return self.m.forward_mil_head(emb)

    status = "completed"
    try:
      for fold in range(5):
        print(f"=== Phase 9 INT8 export & audit: fold {fold} ===", flush=True)
        sd = torch.load(str(ckpts[fold]), map_location="cpu", weights_only=True)
        model = build_v240_mobilenetv3_model(sd)
        cal_recs, cal_prov = select_calibration_records(records, held_out_fold=fold, max_records=args.max_cal_records)

        # Representative windows for encoder (canonical NCHW [1, 3, 128, 301]; auto-aligned inside converter).
        rep_enc = [specs[r["instance_id"]][0:1].astype(np.float32) for r in cal_recs]
        enc_onnx = work_dir / f"encoder_f{fold}.onnx"
        enc_tflite = args.output_dir / f"encoder_f{fold}_int8.tflite"
        dummy_nchw = torch.zeros(1, 3, N_MELS, T_FRAMES, dtype=torch.float32)
        _export_onnx(_EncWrap(model), dummy_nchw, enc_onnx, "spec_nchw", "emb")
        enc_backend, enc_sig_shape = _convert_onnx_to_full_int8_tflite(enc_onnx, work_dir, enc_tflite, rep_enc)
        enc_audit = audit_tflite_flatbuffer(enc_tflite, require_full_int8=True)
        enc_audit["onnx2tf_backend"] = enc_backend
        enc_audit["saved_model_input_shape"] = enc_sig_shape

        # Representative embeddings for gated attention MIL head (batch=1, N_w=6)
        rep_emb = []
        with torch.no_grad():
            for r in cal_recs[:80]:
                arr = specs[r["instance_id"]]  # [N_w, 3, 128, 301]
                emb_np = model.forward_windows(torch.from_numpy(arr).unsqueeze(0))[0].numpy()
                if emb_np.shape[0] < MAX_WINDOWS:
                    pad = np.repeat(emb_np[-1:], MAX_WINDOWS - emb_np.shape[0], axis=0)
                    emb_np = np.concatenate([emb_np, pad], axis=0)
                rep_emb.append(emb_np[:MAX_WINDOWS][None, ...].astype(np.float32))
        head_onnx = work_dir / f"mil_head_f{fold}.onnx"
        head_tflite = args.output_dir / f"mil_head_f{fold}_int8.tflite"
        dummy_emb = torch.zeros(1, MAX_WINDOWS, model.emb_dim, dtype=torch.float32)
        _export_onnx(_MilHeadWrap(model), dummy_emb, head_onnx, "win_emb", "logits")
        head_backend, head_sig_shape = _convert_onnx_to_full_int8_tflite(
            head_onnx, work_dir, head_tflite, rep_emb, keep_input_names=("win_emb",)
        )
        head_audit = audit_tflite_flatbuffer(head_tflite, require_full_int8=True)
        head_audit["onnx2tf_backend"] = head_backend
        head_audit["saved_model_input_shape"] = head_sig_shape

        # Save exact head weights for variable-N_w streaming equivalence check.
        hw = {
            "w0": model.attn[0].weight.detach().numpy(),
            "b0": model.attn[0].bias.detach().numpy(),
            "w2": model.attn[2].weight.detach().numpy(),
            "b2": model.attn[2].bias.detach().numpy(),
            "hw": model.head.weight.detach().numpy(),
            "hb": model.head.bias.detach().numpy(),
        }

        enc_interp = tf.lite.Interpreter(
            model_path=str(enc_tflite),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        enc_interp.allocate_tensors()

        head_interp = tf.lite.Interpreter(
            model_path=str(head_tflite),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        head_interp.allocate_tensors()

        # Leak-free fold f validation (FP32 PyTorch vs INT8 TFLite encoder + exact gated attention MIL)
        va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
        max_abs_logit_diff = 0.0
        max_head_int8_diff = 0.0
        for i in va_idx:
            arr = specs[xc_recs[i]["instance_id"]]  # [N_w, 3, 128, 301]
            with torch.no_grad():
                pt_logits = model(torch.from_numpy(arr).unsqueeze(0))[0][0].numpy()
            embs_q = np.stack([
                _run_tflite_int8(enc_interp, arr[w : w + 1])[0]
                for w in range(arr.shape[0])
            ], axis=0)
            q_logits = _exact_mil_pool_np(embs_q, hw)
            if arr.shape[0] == MAX_WINDOWS:
                head_q = _run_tflite_int8(head_interp, embs_q[None, ...])[0]
                max_head_int8_diff = max(max_head_int8_diff, float(np.max(np.abs(q_logits - head_q))))
            max_abs_logit_diff = max(max_abs_logit_diff, float(np.max(np.abs(pt_logits - q_logits))))
            fp32_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(pt_logits, -30, 30)))
            int8_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(q_logits, -30, 30)))

        # Cross-source RW & untouched ESC-50 (averaged across 5 fold INT8 models)
        for j, r in enumerate(rw_ev):
            arr = specs[r["instance_id"]]
            embs_q = np.stack([_run_tflite_int8(enc_interp, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            rw_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(_exact_mil_pool_np(embs_q, hw), -30, 30)))) / 5.0
        for j, r in enumerate(esc_ev_recs):
            arr = specs[r["instance_id"]]
            embs_q = np.stack([_run_tflite_int8(enc_interp, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            esc_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(_exact_mil_pool_np(embs_q, hw), -30, 30)))) / 5.0

        fold_audits[f"f{fold}"] = {
            "calibration_records": len(cal_prov),
            "calibration_provenance": cal_prov,
            "encoder_audit": enc_audit,
            "mil_head_audit": head_audit,
            "max_abs_fp32_vs_int8_logit_diff": round(max_abs_logit_diff, 5),
            "max_abs_mil_head_int8_vs_np_diff": round(max_head_int8_diff, 5),
        }
        print(
            f"  [DONE] fold {fold}: enc={enc_audit['bytes']:,} B ({enc_audit['num_operators']} ops, {enc_backend}), "
            f"head={head_audit['bytes']:,} B ({head_backend}), max|d_logit|={max_abs_logit_diff:.4f}, "
            f"max|d_head|={max_head_int8_diff:.4f}",
            flush=True,
        )
    except Exception:
        status = "failed_with_recovery_export"
        raise
    finally:
        if fold_audits:
            (args.output_dir / "phase9_partial_fold_audits.json").write_text(
                json.dumps({"status": status, "fold_audits": fold_audits}, indent=2) + "\n", encoding="utf8"
            )
            if status != "completed":
                with tarfile.open(args.export_archive, "w:gz") as tf_arc:
                    for p in sorted(args.output_dir.iterdir()):
                        if p.name == "_onnx_tmp":
                            continue
                        tf_arc.add(p, arcname=f"biocase_v250_phase9/{p.name}")
                print(f"Exported partial recovery archive ({status}): {args.export_archive}", flush=True)

    fp32_m = compute_masked_nested_metrics(xc_y, xc_m, fp32_oof, xc_f)
    int8_m = compute_masked_nested_metrics(xc_y, xc_m, int8_oof, xc_f)
    thr = int8_m["thresholds_xc_oof"]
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

    report = {
        "phase": "phase_9_software_int8_export_audit",
        "model_id": "V240-08_mobilenetv3_large_wkd",
        "fold_strategy": "fold_f_calibrated_on_train_only_evaluated_on_held_out_fold_f",
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "fp32_seed202604_metrics": fp32_m,
        "int8_metrics": int8_m,
        "degradation_int8_minus_fp32": {
            "macro_ap": round(int8_m["within_xc_macro_ap"] - fp32_m["within_xc_macro_ap"], 5),
            "macro_f1_nested": round(int8_m["within_xc_macro_f1_nested"] - fp32_m["within_xc_macro_f1_nested"], 5),
            "macro_roc_auc": round(int8_m["within_xc_macro_roc_auc"] - fp32_m["within_xc_macro_roc_auc"], 5),
        },
        "rw_recall_at_int8_xc_thr": rw_rec,
        "esc50_heldout_eval_int8": esc_eval,
        "fold_audits": fold_audits,
    }
    (args.output_dir / "phase9_int8_audit_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

    # Save INT8 OOF parquet (kept outside public GitHub)
    oof_df = pd.DataFrame({
        "instance_id": [r["instance_id"] for r in xc_recs],
        "development_fold": xc_f,
        **{f"y_{t}": xc_y[:, i] for i, t in enumerate(TARGETS)},
        **{f"m_{t}": xc_m[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_fp32_{t}": fp32_oof[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_int8_{t}": int8_oof[:, i] for i, t in enumerate(TARGETS)},
    })
    oof_df.to_parquet(args.output_dir / "phase9_int8_vs_fp32_oof.parquet", index=False)

    with tarfile.open(args.export_archive, "w:gz") as tf_arc:
        for p in sorted(args.output_dir.iterdir()):
            if p.name == "_onnx_tmp":
                continue
            tf_arc.add(p, arcname=f"biocase_v250_phase9/{p.name}")
    print(f"Exported Phase 9 archive: {args.export_archive} ({args.export_archive.stat().st_size:,} bytes, sha256={sha256_file(args.export_archive)})", flush=True)
    print(f"[SUMMARY] FP32 AP={fp32_m['within_xc_macro_ap']:.5f} F1={fp32_m['within_xc_macro_f1_nested']:.5f} | "
          f"INT8 AP={int8_m['within_xc_macro_ap']:.5f} F1={int8_m['within_xc_macro_f1_nested']:.5f} | "
          f"ESC50_FP=({esc_eval['red_billed_quelea']['fp']},{esc_eval['village_weaver']['fp']},{esc_eval['common_bulbul']['fp']})", flush=True)


if __name__ == "__main__":
    main()
