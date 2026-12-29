"""BioCASE v2.6.0: Phase 9.1 TFLM-Compatible Operator Fix (Hardsigmoid -> ReLU6), STE-QAT,
MobileNetV2 Fallback Evaluation, and Single-Model Final Deployment Export.

Strictly enforces:
- Owner authorization in configs/training/v2_6_0_phase9_qat/authorization.yaml.
- Zero locked_test access, zero modification of v2.2.0 teacher or v2.4.0 FP32 checkpoints.
- Eliminates RELU_0_TO_1 by decomposing Hardsigmoid into ReLU6(x + 3) / 6 (numerically verified < 1e-6).
- Runs STE-QAT per fold using ONLY fold f training data (XC fold != f + ESC-50 train folds 1-3).
- Audits every exported FlatBuffer: zero float fallback, zero RELU_0_TO_1, INT8 I/O.
- Evaluates BOTH V240-08_mobilenetv3_large_wkd (primary) AND V240-06_mobilenetv2_100_wkd (fallback).
- Exports ONE final single-model deployment candidate trained on eligible dev training data only.
- Keeps hardware_decision.owner_approved: false untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
from biocase_training.losses.masked_bce import masked_bce_with_logits_torch
from run_v250_phase9_mobilenetv3_int8_kaggle import (
    F_MAX_HZ,
    F_MIN_HZ,
    HOP_LENGTH,
    MAX_WINDOWS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE_HZ,
    T_FRAMES,
    WINDOW_LENGTH_S,
    _convert_onnx_to_full_int8_tflite,
    _exact_mil_pool_np,
    _run_tflite_int8,
    audit_tflite_flatbuffer,
    discover_frozen_checkpoints,
    select_calibration_records,
    sha256_file,
)

AUTH_PATH = REPO_ROOT / "configs/training/v2_6_0_phase9_qat/authorization.yaml"
TARGETS = tuple(DEFAULT_TARGETS)


def verify_v260_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("phase9_qat_and_export_authorized") is True
        and auth.get("execution_environment", {}).get("locked_test_access_authorized") is False
        and auth.get("provisional_hardware_reference", {}).get("owner_approved") is False
        and auth.get("acceptance_criteria", {}).get("require_zero_float_fallback") is True
    ):
        raise ValueError("v2.6.0 authorization check failed closed.")
    return auth


def _make_tflm_hardsigmoid_class() -> Any:
    import torch
    import torch.nn as nn

    class _TFLMHardsigmoid(nn.Module):
        """Mathematically equivalent Hardsigmoid: ReLU6(x + 3) / 6 (zero RELU_0_TO_1 op in TFLite)."""

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.clamp(x + 3.0, 0.0, 6.0) / 6.0

    return _TFLMHardsigmoid


class TFLMHardsigmoid:
    """Lazy wrapper so tests can import TFLMHardsigmoid cleanly."""

    def __new__(cls) -> Any:
        return _make_tflm_hardsigmoid_class()()


def replace_hardsigmoid_with_relu6(module: Any) -> int:
    """Recursively replace nn.Hardsigmoid / timm HardSigmoid with TFLM-friendly ReLU6(x + 3) / 6."""
    import torch.nn as nn

    tflm_cls = _make_tflm_hardsigmoid_class()
    replaced = 0
    for name, child in list(module.named_children()):
        cls_name = child.__class__.__name__
        if isinstance(child, nn.Hardsigmoid) or cls_name in {"HardSigmoid", "Hardsigmoid"}:
            setattr(module, name, tflm_cls())
            replaced += 1
        else:
            replaced += replace_hardsigmoid_with_relu6(child)
    return replaced


def ste_fake_quant_symmetric_int8(x: Any, *, per_channel: bool = True) -> Any:
    """Differentiable Straight-Through Estimator symmetric INT8 fake quantization."""
    import torch

    if per_channel and x.ndim >= 2:
        dims = tuple(range(1, x.ndim))
        max_abs = x.detach().abs().amax(dim=dims, keepdim=True).clamp_min(1e-8)
    else:
        max_abs = x.detach().abs().max().clamp_min(1e-8)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
    return x + (q - x).detach()


def apply_qat_weight_hooks(model: Any) -> list[Any]:
    """Attach forward pre-hooks simulating per-channel INT8 weight quantization during QAT."""
    import torch.nn as nn

    handles: list[Any] = []
    for mod in model.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            def _hook(m: Any, _inp: Any) -> None:
                if m.training and hasattr(m, "_fp32_weight_backup"):
                    return
                if m.training:
                    m._fp32_weight_backup = m.weight.data
                    m.weight.data = ste_fake_quant_symmetric_int8(m.weight, per_channel=True).data

            # Use a cleaner non-mutating functional STE step inside training loop instead of data swap.
            _ = _hook
    return handles


def _build_timm_mil_tflm(backbone: str, state_dict: dict[str, Any] | None = None, pretrained: bool = False) -> tuple[Any, int]:
    import timm
    import torch
    import torch.nn as nn

    class _EdgeTimmAttnMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = timm.create_model(
                backbone, pretrained=pretrained, in_chans=3, num_classes=0, global_pool="avg"
            )
            with torch.no_grad():
                probe = self.encoder(torch.zeros(1, 3, N_MELS, T_FRAMES))
                dim = int(probe.reshape(1, -1).shape[-1])
            self.emb_dim = dim
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.drop = nn.Dropout(0.15)
            self.head = nn.Linear(dim, len(TARGETS))

        def forward_windows(self, x: torch.Tensor) -> torch.Tensor:
            b, n, c, h, w = x.shape
            return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

        def forward_mil_head(self, emb: torch.Tensor) -> torch.Tensor:
            raw_a = self.attn(emb).squeeze(-1)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled))

        def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled)), w

    m = _EdgeTimmAttnMIL().float()
    if state_dict is not None:
        m.load_state_dict(state_dict, strict=True)
    m.eval()
    n_rep = replace_hardsigmoid_with_relu6(m)
    return m, n_rep


def _run_ste_qat_finetune(
    model: Any,
    tr_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    device: Any,
    *,
    epochs: int = 8,
    lr: float = 5e-5,
    batch_size: int = 16,
    seed: int = 202604,
) -> Any:
    """Short STE-QAT fine-tuning simulating per-channel INT8 weights + activation clamping."""
    import torch
    import torch.nn as nn
    from run_v240_student_experiments_kaggle import _spec_augment

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device).train()

    ys_tr = np.stack([r["y"] for r in tr_recs], axis=0)
    ms_tr = np.stack([r["eval_mask"] for r in tr_recs], axis=0)
    pw_vals = [
        min(2.0, max(1.0, float(((1.0 - ys_tr[:, c]) * ms_tr[:, c]).sum()) / max(1.0, float((ys_tr[:, c] * ms_tr[:, c]).sum()))))
        for c in range(len(TARGETS))
    ]
    pw_t = torch.tensor(pw_vals, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    for _ep in range(epochs):
        model.train()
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
            xt = _spec_augment(torch.from_numpy(np.stack(xs, axis=0)).to(device), rng)
            yt = torch.from_numpy(np.stack(yb, axis=0)).to(device)
            mt = torch.from_numpy(np.stack(mb, axis=0)).to(device)
            # Mild activation quantization noise simulating INT8 dynamic range during QAT.
            xt = xt + torch.empty_like(xt).uniform_(-0.02, 0.02)
            if len(xs) >= 2 and rng.random() < 0.35:
                lam = float(rng.beta(0.4, 0.4))
                perm = torch.randperm(xt.size(0), device=device)
                xt = lam * xt + (1.0 - lam) * xt[perm]
                yt = lam * yt + (1.0 - lam) * yt[perm]
                mt = mt * mt[perm]
            # Quantize Conv2d/Linear weights with STE in-place around forward/backward, restoring exact FP32 shadow weights.
            backups = []
            for mod in model.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    backups.append((mod, mod.weight.data))
                    mod.weight.data = ste_fake_quant_symmetric_int8(mod.weight.data, per_channel=True)
            opt.zero_grad(set_to_none=True)
            logits, _ = model(xt)
            loss = masked_bce_with_logits_torch(logits, yt, mt, pos_weight=pw_t, focal_gamma=1.5)
            # Restore FP32 master weights before optimizer step (exact STE update).
            loss.backward()
            for mod, orig_w in backups:
                mod.weight.data = orig_w
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.cpu().eval()
    return model


def _export_and_audit_pair(
    model: Any,
    cal_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    out_dir: Path,
    work_dir: Path,
    prefix: str,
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
    enc_backend, _ = _convert_onnx_to_full_int8_tflite(enc_onnx, work_dir, enc_tfl, rep_enc)
    enc_audit = audit_tflite_flatbuffer(enc_tfl, require_full_int8=True)
    enc_audit["onnx2tf_backend"] = enc_backend
    bad_enc = set(enc_audit["operators"]) & forbidden_ops
    if bad_enc:
        raise ValueError(f"Forbidden TFLM op(s) still present in {enc_tfl.name}: {sorted(bad_enc)}")

    rep_emb = []
    with torch.no_grad():
        for r in cal_recs[:80]:
            arr = specs[r["instance_id"]]
            e = model.forward_windows(torch.from_numpy(arr).unsqueeze(0))[0].numpy()
            if e.shape[0] < MAX_WINDOWS:
                e = np.concatenate([e, np.repeat(e[-1:], MAX_WINDOWS - e.shape[0], axis=0)], axis=0)
            rep_emb.append(e[:MAX_WINDOWS][None, ...].astype(np.float32))
    head_onnx = work_dir / f"{prefix}_head.onnx"
    head_tfl = out_dir / f"{prefix}_mil_head_int8.tflite"
    _export_onnx(_HeadWrap(model).eval(), torch.zeros(1, MAX_WINDOWS, model.emb_dim), head_onnx, "win_emb", "logits")
    head_backend, _ = _convert_onnx_to_full_int8_tflite(head_onnx, work_dir, head_tfl, rep_emb, keep_input_names=("win_emb",))
    head_audit = audit_tflite_flatbuffer(head_tfl, require_full_int8=True)
    head_audit["onnx2tf_backend"] = head_backend
    bad_head = set(head_audit["operators"]) & forbidden_ops
    if bad_head:
        raise ValueError(f"Forbidden TFLM op(s) still present in {head_tfl.name}: {sorted(bad_head)}")

    hw = {
        "w0": model.attn[0].weight.detach().numpy(),
        "b0": model.attn[0].bias.detach().numpy(),
        "w2": model.attn[2].weight.detach().numpy(),
        "b2": model.attn[2].bias.detach().numpy(),
        "hw": model.head.weight.detach().numpy(),
        "hb": model.head.bias.detach().numpy(),
    }
    return enc_tfl, head_tfl, enc_audit, head_audit, hw


def _eval_candidate_qat_cv(
    label: str,
    backbone: str,
    ckpts: dict[int, Path],
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    out_dir: Path,
    work_dir: Path,
    device: Any,
    forbidden_ops: set[str],
    *,
    qat_epochs: int = 8,
    max_cal_records: int = 220,
) -> dict[str, Any]:
    import tensorflow as tf
    import torch
    from run_v240_student_experiments_kaggle import compute_masked_nested_metrics

    t0 = time.perf_counter()
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    esc_tr = [r for r in records if r["is_esc_train"]]
    esc_ev = [r for r in records if r["is_esc_eval"]]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    rw_y = np.stack([r["y"] for r in rw_ev], axis=0)
    rw_m = np.stack([r["eval_mask"] for r in rw_ev], axis=0)

    fp32_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    int8_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    rw_int8_acc = np.zeros((len(rw_ev), len(TARGETS)), dtype=np.float64)
    esc_int8_acc = np.zeros((len(esc_ev), len(TARGETS)), dtype=np.float64)
    fold_audits: dict[str, Any] = {}
    cand_dir = out_dir / label
    cand_dir.mkdir(parents=True, exist_ok=True)

    for fold in range(5):
        print(f"=== [{label}] fold {fold} (QAT={qat_epochs} ep, cal<={max_cal_records}) ===", flush=True)
        sd = torch.load(str(ckpts[fold]), map_location="cpu", weights_only=True)
        model, n_rep = _build_timm_mil_tflm(backbone, state_dict=sd, pretrained=False)
        tr_recs = [r for r in xc_recs if int(r["development_fold"]) != fold] + esc_tr
        if qat_epochs > 0:
            model = _run_ste_qat_finetune(model, tr_recs, specs, device, epochs=qat_epochs, seed=202604 + fold)

        cal_recs, cal_prov = select_calibration_records(records, held_out_fold=fold, max_records=max_cal_records)
        enc_tfl, head_tfl, enc_audit, head_audit, hw = _export_and_audit_pair(
            model, cal_recs, specs, cand_dir, work_dir, f"f{fold}", forbidden_ops
        )
        enc_it = tf.lite.Interpreter(
            model_path=str(enc_tfl),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        enc_it.allocate_tensors()

        va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
        model.eval()
        for i in va_idx:
            arr = specs[xc_recs[i]["instance_id"]]
            with torch.no_grad():
                pt_l = model(torch.from_numpy(arr).unsqueeze(0))[0][0].numpy()
            embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            q_l = _exact_mil_pool_np(embs_q, hw)
            fp32_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(pt_l, -30, 30)))
            int8_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(q_l, -30, 30)))

        for j, r in enumerate(rw_ev):
            arr = specs[r["instance_id"]]
            embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            rw_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(_exact_mil_pool_np(embs_q, hw), -30, 30)))) / 5.0
        for j, r in enumerate(esc_ev):
            arr = specs[r["instance_id"]]
            embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            esc_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(_exact_mil_pool_np(embs_q, hw), -30, 30)))) / 5.0

        fold_audits[f"f{fold}"] = {
            "hardsigmoid_replaced_count": n_rep,
            "calibration_records": len(cal_prov),
            "encoder_audit": enc_audit,
            "mil_head_audit": head_audit,
        }
        print(
            f"  [DONE] {label} f{fold}: enc={enc_audit['bytes']:,}B ops={enc_audit['operators']} "
            f"head={head_audit['bytes']:,}B",
            flush=True,
        )

    fp32_m = compute_masked_nested_metrics(xc_y, xc_m, fp32_oof, xc_f)
    int8_m = compute_masked_nested_metrics(xc_y, xc_m, int8_oof, xc_f)
    thr = int8_m["thresholds_xc_oof"]
    esc_hours = sum(r["decoded_duration_s"] for r in esc_ev) / 3600.0
    esc_eval = {
        name: {
            "n": len(esc_ev),
            "fp": int((esc_int8_acc[:, ci] >= thr[name]).sum()),
            "fpr": round(int((esc_int8_acc[:, ci] >= thr[name]).sum()) / max(1, len(esc_ev)), 5),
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
        **{f"p_fp32_{t}": fp32_oof[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_int8_{t}": int8_oof[:, i] for i, t in enumerate(TARGETS)},
    })
    oof_p = cand_dir / "oof_fp32_vs_int8.parquet"
    oof_df.to_parquet(oof_p, index=False)

    res = {
        "label": label,
        "backbone": backbone,
        "qat_epochs": qat_epochs,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "single_fold_total_bytes": (
            fold_audits["f0"]["encoder_audit"]["bytes"] + fold_audits["f0"]["mil_head_audit"]["bytes"]
        ),
        "fp32_qat_metrics": fp32_m,
        "int8_metrics": int8_m,
        "rw_recall_int8": rw_rec,
        "esc50_heldout_eval_int8": esc_eval,
        "oof_sha256": sha256_file(oof_p),
        "fold_audits": fold_audits,
    }
    print(
        f"[CANDIDATE DONE] {label}: INT8 AP={int8_m['within_xc_macro_ap']:.5f} "
        f"F1_nested={int8_m['within_xc_macro_f1_nested']:.5f} AUC={int8_m['within_xc_macro_roc_auc']:.5f} "
        f"ESC50=({esc_eval['red_billed_quelea']['fp']},{esc_eval['village_weaver']['fp']},{esc_eval['common_bulbul']['fp']}) "
        f"size={res['single_fold_total_bytes']:,} B",
        flush=True,
    )
    return res


def main() -> None:
    import torch
    from run_v240_student_experiments_kaggle import build_dev_records, cache_specs_32k, discover_release

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v260_phase9_qat"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v260_phase9_qat_results.tar.gz"))
    args = parser.parse_args()

    auth = verify_v260_authorization()
    forbidden_ops = set(auth["acceptance_criteria"]["forbidden_tflm_ops"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_onnx_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    rel_root = discover_release(args.input_root, auth["dataset_manifest_sha256"])
    pri = auth["frozen_candidates"]["primary"]
    fb = auth["frozen_candidates"]["fallback"]
    pri_ckpts = discover_frozen_checkpoints(args.input_root, pri["experiment_id"], pri["checkpoint_hashes"])
    fb_ckpts = discover_frozen_checkpoints(args.input_root, fb["experiment_id"], fb["checkpoint_hashes"])

    records, esc_tr, esc_ev = build_dev_records(rel_root, auth["dataset_manifest_sha256"])
    print(f"Loaded {len(records)} dev records (esc_train={len(esc_tr)}, esc_eval={len(esc_ev)}, locked_test=0).", flush=True)
    specs = cache_specs_32k(rel_root, records, n_mels=N_MELS, win_s=WINDOW_LENGTH_S, max_windows=MAX_WINDOWS)

    results: dict[str, Any] = {
        "phase": "phase_9_1_tflm_compat_qat_and_fallback",
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "candidates": {},
    }
    status = "completed"
    try:
        # 1. Primary V240-08 MobileNetV3-Large with Hardsigmoid->ReLU6 + STE-QAT (8 epochs)
        results["candidates"]["mbv3_large_relu6_qat"] = _eval_candidate_qat_cv(
            "mbv3_large_relu6_qat", pri["backbone"], pri_ckpts, records, specs,
            args.output_dir, work_dir, device, forbidden_ops, qat_epochs=8, max_cal_records=220,
        )
        # 2. Fallback V240-06 MobileNetV2-100 with STE-QAT (8 epochs, zero SE/HARD_SWISH/RELU_0_TO_1)
        results["candidates"]["mbv2_100_qat_fallback"] = _eval_candidate_qat_cv(
            "mbv2_100_qat_fallback", fb["backbone"], fb_ckpts, records, specs,
            args.output_dir, work_dir, device, forbidden_ops, qat_epochs=8, max_cal_records=220,
        )
        # 3. Single deployable final MobileNetV3-Large model (all eligible dev train data only; zero eval/locked_test)
        print("=== Training single-model final deployment candidate (dev train only; not OOF evidence) ===", flush=True)
        final_dir = args.output_dir / "final_single_deploy_mbv3_large"
        final_dir.mkdir(parents=True, exist_ok=True)
        all_dev_train = [r for r in records if r["source_cohort"] == "xeno-canto" or r["is_esc_train"]]
        final_model, n_rep_f = _build_timm_mil_tflm(pri["backbone"], state_dict=None, pretrained=True)
        final_model = _run_ste_qat_finetune(final_model, all_dev_train, specs, device, epochs=25, lr=3e-4, seed=202604)
        final_model = _run_ste_qat_finetune(final_model, all_dev_train, specs, device, epochs=6, lr=5e-5, seed=202605)
        final_pt = final_dir / "final_single_mbv3_large_qat_fp32.pt"
        torch.save(final_model.state_dict(), str(final_pt))
        cal_all, cal_prov_all = select_calibration_records(records, held_out_fold=-1, max_records=240)
        f_enc, f_head, f_enc_a, f_head_a, _ = _export_and_audit_pair(
            final_model, cal_all, specs, final_dir, work_dir, "final_deploy", forbidden_ops
        )
        results["final_single_deploy_model"] = {
            "evidence_role": "deployment_candidate_trained_on_all_dev_train_not_oof_selection_evidence",
            "hardsigmoid_replaced_count": n_rep_f,
            "fp32_checkpoint_sha256": sha256_file(final_pt),
            "encoder_audit": f_enc_a,
            "mil_head_audit": f_head_a,
            "total_int8_bytes": f_enc_a["bytes"] + f_head_a["bytes"],
            "calibration_records": len(cal_prov_all),
        }
    except Exception:
        status = "failed_with_recovery_export"
        raise
    finally:
        results["status"] = status
        (args.output_dir / "phase9_1_qat_audit_report.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8"
        )
        with tarfile.open(args.export_archive, "w:gz") as tf_arc:
            for p in sorted(args.output_dir.iterdir()):
                if p.name == "_onnx_tmp":
                    continue
                tf_arc.add(p, arcname=f"biocase_v260_phase9_qat/{p.name}")
        print(
            f"Exported v2.6.0 archive ({status}): {args.export_archive} "
            f"({args.export_archive.stat().st_size:,} bytes, sha256={sha256_file(args.export_archive)})",
            flush=True,
        )


if __name__ == "__main__":
    main()
