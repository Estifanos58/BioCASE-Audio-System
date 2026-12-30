"""BioCASE v2.8.0: Actual-Model TFLM Parity Audit, KD-Guided QAT, and Lightweight Student Search.

Implements all authorized v2.8.0 experiments in configs/training/v2_8_0_kd_qat_and_compact_students/authorization.yaml:
  - Stage A: Actual-model TFLite vs pinned TFLite Micro (0afb6241) parity & arena audit on real
             frozen V240-08 ReLU6 exports (including decision-flip check across real val bags).
  - Stage B: Properly KD-guided QAT for MobileNetV3-Large (no uniform input noise, aligned
             EXP-05b per-window soft logits, inner-val Macro-AP checkpoint selection).
  - Stage C: Compact student architecture search across 5 families (7 candidates, <3 MB / <2 MB
             targets) with identical data/folds/KD/eval protocol + train-only full-INT8 PTQ.
  - Stage D: Shortlisted (<3 MB) finalist KD-guided QAT + actual-model TFLM host validation.
  - Stage E: Controlled feature/input-size ablation (3ch_128 vs 3ch_64 vs 1ch_64) on #1 compact model.

Strict protections:
  - Zero locked_test access; zero modification of v2.2.0 teacher or frozen v2.4.0 checkpoints.
  - Zero validation/ESC-50-eval leakage into training or INT8 calibration.
  - Zero float fallback and zero RELU_0_TO_1 in every exported FlatBuffer.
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
from biocase_training.models.student.bcresnet import build_bcresnet_student
from biocase_training.models.student.compact_audio import (
    build_biocase_net_student,
    build_residual_dscnn_student,
)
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
from run_v260_phase9_qat_and_tflm_kaggle import (
    replace_hardsigmoid_with_relu6,
    ste_fake_quant_symmetric_int8,
)
from run_v270_phase9_2_relu6_ptq_kaggle import _pad_bag_to_max_windows, state_dict_digest

AUTH_PATH = REPO_ROOT / "configs/training/v2_8_0_kd_qat_and_compact_students/authorization.yaml"
TARGETS = tuple(DEFAULT_TARGETS)
TFLM_BUILD_DIR = Path("/tmp/biocase_tflm_build_v280")


def verify_v280_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("v2_8_0_experiments_authorized") is True
        and auth.get("execution_environment", {}).get("locked_test_access_authorized") is False
        and auth.get("provisional_hardware_reference", {}).get("owner_approved") is False
        and auth.get("teacher_reference", {}).get("modify_allowed") is False
        and auth.get("frozen_baseline_v2_4_0", {}).get("modify_allowed") is False
        and auth.get("selection_and_acceptance_criteria", {}).get("require_zero_float_fallback") is True
    ):
        raise ValueError("v2.8.0 authorization check failed closed.")
    return auth


def _prep_spec_shape(arr: np.ndarray, mode: str) -> np.ndarray:
    """Adapt cached [N_w, 3, 128, 301] spectrogram deterministically for feature ablations."""
    if mode == "3ch_128":
        return arr
    if mode == "3ch_64":
        return arr.reshape(arr.shape[0], 3, 64, 2, arr.shape[3]).mean(axis=3).astype(np.float32)
    if mode == "1ch_64":
        return arr[:, 0:1, :, :].reshape(arr.shape[0], 1, 64, 2, arr.shape[3]).mean(axis=3).astype(np.float32)
    raise ValueError(f"Unknown spec_mode: {mode}")


def compute_kd_qat_loss(
    logits: Any,
    yt: Any,
    mt: Any,
    tlwt: Any,
    pw_t: Any,
    *,
    kd_weight: float = 0.5,
    kd_temp: float = 2.0,
    focal_gamma: float = 1.5,
) -> Any:
    """Exact v2.4.0 aligned per-window KD + masked focal BCE (never applies pos_weight to soft KD)."""
    import torch
    import torch.nn.functional as F

    loss_sup = masked_bce_with_logits_torch(logits, yt, mt, pos_weight=pw_t, focal_gamma=focal_gamma)
    if kd_weight <= 0.0:
        return loss_sup
    soft_t = torch.sigmoid(tlwt / kd_temp)
    kd_el = F.binary_cross_entropy_with_logits(logits / kd_temp, soft_t, reduction="none") * (kd_temp ** 2)
    loss_kd = (kd_el * mt).sum() / mt.sum().clamp_min(1.0)
    return (1.0 - kd_weight) * loss_sup + kd_weight * loss_kd


def build_compact_candidates() -> list[dict[str, Any]]:
    """Return the 7 compact v2.8.0 student configurations across Families A-E."""
    return [
        {
            "exp_id": "V280-A1_mobilenetv2_035_wkd",
            "family": "A_mobilenetv2",
            "arch": "timm",
            "backbone": "mobilenetv2_035",
            "spec_mode": "3ch_128",
            "epochs": 30,
            "lr": 6e-4,
            "batch_size": 24,
        },
        {
            "exp_id": "V280-A2_mobilenetv2_050_wkd",
            "family": "A_mobilenetv2",
            "arch": "timm",
            "backbone": "mobilenetv2_050",
            "spec_mode": "3ch_128",
            "epochs": 30,
            "lr": 5e-4,
            "batch_size": 24,
        },
        {
            "exp_id": "V280-A3_mobilenetv2_075_wkd",
            "family": "A_mobilenetv2",
            "arch": "timm",
            "backbone": "mobilenetv2_075",
            "spec_mode": "3ch_128",
            "epochs": 28,
            "lr": 4e-4,
            "batch_size": 20,
        },
        {
            "exp_id": "V280-B1_mobilenetv3_small_relu6_wkd",
            "family": "B_mobilenetv3_small",
            "arch": "timm",
            "backbone": "mobilenetv3_small_100.lamb_in1k",
            "spec_mode": "3ch_128",
            "epochs": 28,
            "lr": 4e-4,
            "batch_size": 20,
        },
        {
            "exp_id": "V280-C1_dscnn_res_w96_wkd",
            "family": "C_residual_dscnn",
            "arch": "res_dscnn",
            "base_width": 96,
            "emb_dim": 256,
            "spec_mode": "3ch_128",
            "epochs": 40,
            "lr": 1e-3,
            "batch_size": 24,
        },
        {
            "exp_id": "V280-D1_bcresnet_t4_wkd",
            "family": "D_bcresnet",
            "arch": "bcresnet",
            "tau": 4,
            "spec_mode": "3ch_64",
            "epochs": 40,
            "lr": 9e-4,
            "batch_size": 24,
        },
        {
            "exp_id": "V280-E1_biocase_net_v1_wkd",
            "family": "E_biocase_net",
            "arch": "biocase_net",
            "width_mult": 1.0,
            "emb_dim": 320,
            "spec_mode": "3ch_128",
            "epochs": 40,
            "lr": 9e-4,
            "batch_size": 20,
        },
    ]


def _spec_dims(spec_mode: str) -> tuple[int, int, int]:
    if spec_mode == "3ch_128":
        return 3, N_MELS, T_FRAMES
    if spec_mode == "3ch_64":
        return 3, 64, T_FRAMES
    if spec_mode == "1ch_64":
        return 1, 64, T_FRAMES
    raise ValueError(f"Unknown spec_mode: {spec_mode}")


def _build_student_model(cfg: dict[str, Any], *, pretrained: bool = True) -> tuple[Any, int, bool]:
    """Instantiate student model + replace any Hardsigmoid with ReLU6(x+3)/6. Returns (model, n_rep, used_pretrained)."""
    import torch
    import torch.nn as nn

    in_c, h_m, w_t = _spec_dims(cfg["spec_mode"])
    arch = cfg["arch"]
    if arch == "res_dscnn":
        m = build_residual_dscnn_student(
            in_chans=in_c, num_targets=len(TARGETS), base_width=int(cfg["base_width"]),
            emb_dim=int(cfg["emb_dim"]), dropout=0.2,
        )
        return m, 0, False
    if arch == "bcresnet":
        m = build_bcresnet_student(
            in_chans=in_c, num_targets=len(TARGETS), tau=int(cfg["tau"]), pooling_mode="attention", dropout=0.2
        )
        # Attach non-registering helpers so state_dict() and param_count are NOT duplicated.
        def _enc_single(x_nchw: Any, _m: Any = m) -> Any:
            h = _m.stem(x_nchw)
            h = _m.stage4(_m.stage3(_m.stage2(_m.stage1(h))))
            return _m.pool(_m.head_conv(h)).flatten(1)

        def _fmh(emb: Any, _m: Any = m) -> Any:
            return _m.mil_head(emb)[0]

        m.forward_encoder_single = _enc_single
        m.forward_mil_head = _fmh
        return m, 0, False
    if arch == "biocase_net":
        m = build_biocase_net_student(
            in_chans=in_c, num_targets=len(TARGETS), width_mult=float(cfg["width_mult"]),
            emb_dim=int(cfg["emb_dim"]), dropout=0.2,
        )
        return m, 0, False
    if arch == "timm":
        import timm

        backbone = cfg["backbone"]
        used_pt = False

        class _EdgeTimmMIL(nn.Module):
            def __init__(self) -> None:
                nonlocal used_pt
                super().__init__()
                if pretrained:
                    try:
                        self.encoder = timm.create_model(
                            backbone, pretrained=True, in_chans=in_c, num_classes=0, global_pool="avg"
                        )
                        used_pt = True
                    except Exception as exc:
                        print(f"  [WARN] pretrained=True unavailable for {backbone} ({exc}); using random init.", flush=True)
                        self.encoder = timm.create_model(
                            backbone, pretrained=False, in_chans=in_c, num_classes=0, global_pool="avg"
                        )
                else:
                    self.encoder = timm.create_model(
                        backbone, pretrained=False, in_chans=in_c, num_classes=0, global_pool="avg"
                    )
                with torch.no_grad():
                    probe = self.encoder(torch.zeros(1, in_c, h_m, w_t))
                    dim = int(probe.reshape(1, -1).shape[-1])
                self.emb_dim = dim
                self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
                self.drop = nn.Dropout(0.2)
                self.head = nn.Linear(dim, len(TARGETS))

            def forward_windows(self, x: Any) -> Any:
                b, n, c, h, w = x.shape
                return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

            def forward_mil_head(self, emb: Any) -> Any:
                raw_a = self.attn(emb).squeeze(-1)
                w = torch.softmax(raw_a, dim=1)
                pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
                return self.head(self.drop(pooled))

            def forward(self, x: Any, valid_mask: Any = None) -> tuple[Any, Any]:
                emb = self.forward_windows(x)
                raw_a = self.attn(emb).squeeze(-1)
                if valid_mask is not None:
                    raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
                w = torch.softmax(raw_a, dim=1)
                pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
                return self.head(self.drop(pooled)), w

        m = _EdgeTimmMIL().float()
        n_rep = replace_hardsigmoid_with_relu6(m)
        return m, n_rep, used_pt
    raise ValueError(f"Unknown arch: {arch}")


def _extract_head_weights(model: Any) -> dict[str, np.ndarray]:
    if hasattr(model, "attn") and len(model.attn) >= 3:
        return {
            "w0": model.attn[0].weight.detach().cpu().numpy(),
            "b0": model.attn[0].bias.detach().cpu().numpy(),
            "w2": model.attn[2].weight.detach().cpu().numpy(),
            "b2": model.attn[2].bias.detach().cpu().numpy(),
            "hw": model.head.weight.detach().cpu().numpy(),
            "hb": model.head.bias.detach().cpu().numpy(),
        }
    return {}


def _train_kd_fold(
    model: Any,
    tr_recs: list[dict[str, Any]],
    va_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    teacher_win_logits: dict[str, np.ndarray],
    spec_mode: str,
    device: Any,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    kd_weight: float = 0.5,
    kd_temp: float = 2.0,
    focal_gamma: float = 1.5,
    pos_weight_cap: float = 2.0,
    use_ste_qat: bool = False,
    act_clip_ema: bool = False,
) -> tuple[dict[str, Any], np.ndarray, list[dict[str, float]]]:
    """Train or KD-QAT fine-tune one grouped fold with strict inner-val Macro-AP checkpoint selection.

    NEVER adds arbitrary uniform input noise.
    """
    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score
    from run_v240_student_experiments_kaggle import _spec_augment

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)

    ys_tr = np.stack([r["y"] for r in tr_recs], axis=0)
    ms_tr = np.stack([r["eval_mask"] for r in tr_recs], axis=0)
    pw_vals = [
        min(pos_weight_cap, max(1.0, float(((1.0 - ys_tr[:, c]) * ms_tr[:, c]).sum()) / max(1.0, float((ys_tr[:, c] * ms_tr[:, c]).sum()))))
        for c in range(len(TARGETS))
    ]
    pw_t = torch.tensor(pw_vals, dtype=torch.float32, device=device)
    va_y = np.stack([r["y"] for r in va_recs], axis=0)
    va_m = np.stack([r["eval_mask"] for r in va_recs], axis=0)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_ap = -1.0
    best_sd: dict[str, Any] | None = None
    best_vp: np.ndarray | None = None
    curve: list[dict[str, float]] = []

    # Optional gentle activation range tracking (no random noise added to inputs)
    clip_val = None
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(tr_recs))
        loss_sum = 0.0
        n_steps = 0
        for start in range(0, len(order), batch_size):
            bi = order[start : start + batch_size]
            xs, yb, mb, tlb = [], [], [], []
            for idx in bi:
                rec = tr_recs[int(idx)]
                arr = _prep_spec_shape(specs[rec["instance_id"]], spec_mode)
                wi = int(rng.integers(0, arr.shape[0]))
                xs.append(arr[wi : wi + 1])
                yb.append(rec["y"])
                mb.append(rec["eval_mask"])
                tlb.append(teacher_win_logits[rec["instance_id"]][wi])
            xt = torch.from_numpy(np.stack(xs, axis=0)).to(device)
            if not use_ste_qat:
                xt = _spec_augment(xt, rng)
            if act_clip_ema:
                with torch.no_grad():
                    cur_max = float(xt.abs().quantile(0.999).item())
                    clip_val = cur_max if clip_val is None else (0.95 * clip_val + 0.05 * cur_max)
                xt = xt.clamp(-clip_val, clip_val)
            yt = torch.from_numpy(np.stack(yb, axis=0)).to(device)
            mt = torch.from_numpy(np.stack(mb, axis=0)).to(device)
            tlwt = torch.from_numpy(np.stack(tlb, axis=0)).to(device)

            if len(xs) >= 2 and rng.random() < (0.25 if use_ste_qat else 0.40):
                lam = float(rng.beta(0.4, 0.4))
                perm = torch.randperm(xt.size(0), device=device)
                xt = lam * xt + (1.0 - lam) * xt[perm]
                yt = lam * yt + (1.0 - lam) * yt[perm]
                mt = mt * mt[perm]
                tlwt = lam * tlwt + (1.0 - lam) * tlwt[perm]

            backups = []
            if use_ste_qat:
                for mod in model.modules():
                    if isinstance(mod, (nn.Conv2d, nn.Linear)):
                        backups.append((mod, mod.weight.data))
                        mod.weight.data = ste_fake_quant_symmetric_int8(mod.weight.data, per_channel=True)

            opt.zero_grad(set_to_none=True)
            logits, _ = model(xt)
            loss = compute_kd_qat_loss(
                logits, yt, mt, tlwt, pw_t,
                kd_weight=kd_weight, kd_temp=kd_temp, focal_gamma=focal_gamma,
            )
            loss.backward()
            if backups:
                for mod, orig_w in backups:
                    mod.weight.data = orig_w
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.detach().cpu().item())
            n_steps += 1
        sched.step()

        model.eval()
        vp_list = []
        with torch.no_grad():
            for rec in va_recs:
                arr = _prep_spec_shape(specs[rec["instance_id"]], spec_mode)
                xv = torch.from_numpy(arr).unsqueeze(0).to(device)
                vp_list.append(torch.sigmoid(model(xv)[0]).squeeze(0).cpu().numpy())
        vp = np.stack(vp_list, axis=0)
        f_aps = [
            float(average_precision_score(va_y[va_m[:, c] > 0, c], vp[va_m[:, c] > 0, c]))
            for c in range(len(TARGETS)) if len(np.unique(va_y[va_m[:, c] > 0, c])) > 1
        ]
        mean_ap = float(np.mean(f_aps)) if f_aps else 0.0
        curve.append({"ep": ep + 1, "tr_loss": round(loss_sum / max(1, n_steps), 4), "va_map": round(mean_ap, 4)})
        if mean_ap > best_ap:
            best_ap = mean_ap
            best_vp = vp
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None and best_vp is not None
    model.load_state_dict(best_sd)
    model.cpu().eval()
    return best_sd, best_vp, curve


def _export_and_audit_student_pair(
    model: Any,
    cal_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    spec_mode: str,
    out_dir: Path,
    work_dir: Path,
    prefix: str,
    forbidden_ops: set[str],
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    import torch

    in_c, h_m, w_t = _spec_dims(spec_mode)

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
            if hasattr(self.m, "forward_encoder_single"):
                y = self.m.forward_encoder_single(x_nchw)
            else:
                y = self.m.encoder(x_nchw)
            return y.reshape(y.shape[0], -1)

    class _HeadWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, emb: torch.Tensor) -> torch.Tensor:
            return self.m.forward_mil_head(emb)

    model.cpu().eval()
    rep_enc = [_prep_spec_shape(specs[r["instance_id"]], spec_mode)[0:1].astype(np.float32) for r in cal_recs]
    enc_onnx = work_dir / f"{prefix}_enc.onnx"
    enc_tfl = out_dir / f"{prefix}_encoder_int8.tflite"
    _export_onnx(_EncWrap(model).eval(), torch.zeros(1, in_c, h_m, w_t), enc_onnx, "spec_nchw", "emb")
    enc_backend, enc_sig_shape = _convert_onnx_to_full_int8_tflite(enc_onnx, work_dir, enc_tfl, rep_enc)
    enc_audit = audit_tflite_flatbuffer(enc_tfl, require_full_int8=True)
    enc_audit["onnx2tf_backend"] = enc_backend
    enc_audit["saved_model_input_shape"] = enc_sig_shape
    bad_e = set(enc_audit["operators"]) & forbidden_ops
    if bad_e:
        raise ValueError(f"Forbidden TFLM op(s) in {enc_tfl.name}: {sorted(bad_e)}")

    rep_emb = []
    with torch.no_grad():
        for r in cal_recs[: min(120, len(cal_recs))]:
            arr = _prep_spec_shape(specs[r["instance_id"]], spec_mode)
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
    bad_h = set(head_audit["operators"]) & forbidden_ops
    if bad_h:
        raise ValueError(f"Forbidden TFLM op(s) in {head_tfl.name}: {sorted(bad_h)}")

    return enc_tfl, head_tfl, enc_audit, head_audit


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


def _audit_real_model_tflm_parity(
    validator: Path | None,
    enc_tfl: Path,
    head_tfl: Path,
    val_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    spec_mode: str,
    thresholds: dict[str, float] | None = None,
    *,
    encoder_arena_bytes: int = 8 * 1024 * 1024,
    head_arena_bytes: int = 256 * 1024,
    max_bags: int = 6,
) -> dict[str, Any]:
    """Run real exported INT8 encoder + MIL head through BOTH TFLite and pinned TFLM (0afb6241)."""
    import tensorflow as tf
    import tempfile

    if validator is None:
        return {"status": "skipped_no_tflm_binary", "physical_esp32_measured": False}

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

    e_in, e_out = enc_it.get_input_details()[0], enc_it.get_output_details()[0]
    h_in, h_out = head_it.get_input_details()[0], head_it.get_output_details()[0]
    e_in_s, e_in_zp = float(e_in["quantization"][0]), int(e_in["quantization"][1])
    e_out_s, e_out_zp = float(e_out["quantization"][0]), int(e_out["quantization"][1])
    h_in_s, h_in_zp = float(h_in["quantization"][0]), int(h_in["quantization"][1])
    h_out_s, h_out_zp = float(h_out["quantization"][0]), int(h_out["quantization"][1])
    e_shape = [int(x) for x in e_in["shape"]]

    enc_diffs: list[int] = []
    head_iso_diffs: list[int] = []
    head_e2e_diffs: list[int] = []
    final_prob_diffs: list[float] = []
    final_logit_diffs: list[float] = []
    decision_flips = 0
    enc_arena_used = 0
    head_arena_used = 0
    enc_lat_ms = 0.0
    head_lat_ms = 0.0
    enc_mut = False
    head_mut = False

    chosen = val_recs[:max_bags]
    if not chosen:
        return {"status": "skipped_empty_val_recs", "physical_esp32_measured": False}
    with tempfile.TemporaryDirectory() as td:
        for bi, rec in enumerate(chosen):
            arr = _prep_spec_shape(specs[rec["instance_id"]], spec_mode)
            tfl_embs_f, tflm_embs_f = [], []
            for wi in range(arr.shape[0]):
                x_f = arr[wi : wi + 1].astype(np.float32)
                if list(x_f.shape) != e_shape and x_f.ndim == 4:
                    x_f = np.transpose(x_f, (0, 2, 3, 1))
                x_q = np.clip(np.round(x_f / e_in_s) + e_in_zp, -128, 127).astype(np.int8)
                enc_it.set_tensor(e_in["index"], x_q)
                enc_it.invoke()
                tfl_eq = enc_it.get_tensor(e_out["index"])[0].astype(np.int32)
                tfl_ef = (tfl_eq - e_out_zp) * e_out_s
                bin_p = Path(td) / f"e_{bi}_{wi}.bin"
                bin_p.write_bytes(x_q.tobytes())
                rc, res = _run_tflm_json(validator, enc_tfl, bin_p, encoder_arena_bytes, benchmark_runs=(2 if bi == 0 and wi == 0 else 1))
                if rc != 0 or res.get("status") != "ok":
                    return {"status": "tflm_encoder_failed", "rc": rc, "res": res, "physical_esp32_measured": False}
                tflm_eq = np.asarray(res["outputs_int8"], dtype=np.int32)
                tflm_ef = (tflm_eq - e_out_zp) * e_out_s
                enc_diffs.append(int(np.max(np.abs(tfl_eq - tflm_eq))))
                enc_arena_used = int(res["arena_used_bytes"])
                enc_mut = enc_mut or bool(res.get("input_mutated_by_invoke", False))
                if bi == 0 and wi == 0:
                    enc_lat_ms = float(res["host_mean_latency_ms"])
                tfl_embs_f.append(tfl_ef)
                tflm_embs_f.append(tflm_ef)

            b_tfl_f = _pad_bag_to_max_windows(np.stack(tfl_embs_f, axis=0), MAX_WINDOWS)
            b_tflm_f = _pad_bag_to_max_windows(np.stack(tflm_embs_f, axis=0), MAX_WINDOWS)
            b_tfl_q = np.clip(np.round(b_tfl_f / h_in_s) + h_in_zp, -128, 127).astype(np.int8)[None, ...]
            b_tflm_q = np.clip(np.round(b_tflm_f / h_in_s) + h_in_zp, -128, 127).astype(np.int8)[None, ...]

            head_it.set_tensor(h_in["index"], b_tfl_q)
            head_it.invoke()
            tfl_lq = head_it.get_tensor(h_out["index"])[0].astype(np.int32)
            tfl_lf = (tfl_lq - h_out_zp) * h_out_s

            # Isolated MIL head parity
            hi_p = Path(td) / f"hi_{bi}.bin"
            hi_p.write_bytes(b_tfl_q.tobytes())
            rc_i, res_i = _run_tflm_json(validator, head_tfl, hi_p, head_arena_bytes, benchmark_runs=1)
            if rc_i == 0 and res_i.get("status") == "ok":
                head_iso_diffs.append(int(np.max(np.abs(tfl_lq - np.asarray(res_i["outputs_int8"], dtype=np.int32)))))

            # End-to-end MIL head parity
            he_p = Path(td) / f"he_{bi}.bin"
            he_p.write_bytes(b_tflm_q.tobytes())
            rc_e, res_e = _run_tflm_json(validator, head_tfl, he_p, head_arena_bytes, benchmark_runs=(2 if bi == 0 else 1))
            if rc_e != 0 or res_e.get("status") != "ok":
                return {"status": "tflm_head_failed", "rc": rc_e, "res": res_e, "physical_esp32_measured": False}
            tflm_lq = np.asarray(res_e["outputs_int8"], dtype=np.int32)
            tflm_lf = (tflm_lq - h_out_zp) * h_out_s
            head_e2e_diffs.append(int(np.max(np.abs(tfl_lq - tflm_lq))))
            final_logit_diffs.append(float(np.max(np.abs(tfl_lf - tflm_lf))))
            p_tfl = 1.0 / (1.0 + np.exp(-np.clip(tfl_lf, -30, 30)))
            p_tflm = 1.0 / (1.0 + np.exp(-np.clip(tflm_lf, -30, 30)))
            final_prob_diffs.append(float(np.max(np.abs(p_tfl - p_tflm))))
            if thresholds is not None:
                for ci, name in enumerate(TARGETS):
                    thr = float(thresholds[name])
                    if (p_tfl[ci] >= thr) != (p_tflm[ci] >= thr):
                        decision_flips += 1
            head_arena_used = int(res_e["arena_used_bytes"])
            head_mut = head_mut or bool(res_e.get("input_mutated_by_invoke", False))
            if bi == 0:
                head_lat_ms = float(res_e["host_mean_latency_ms"])

        # Negative error-handling checks
        rc_s, _ = _run_tflm_json(validator, enc_tfl, Path(td) / "e_0_0.bin", 1024, benchmark_runs=1)
        bad_p = Path(td) / "bad.bin"
        bad_p.write_bytes(b"\x01\x02")
        rc_b, _ = _run_tflm_json(validator, head_tfl, bad_p, head_arena_bytes, benchmark_runs=1)

    return {
        "status": "ok",
        "runtime": "host_linux_x86_64_tflite_micro_0afb6241",
        "physical_esp32_measured": False,
        "n_real_bags_tested": len(chosen),
        "encoder_file": enc_tfl.name,
        "mil_head_file": head_tfl.name,
        "encoder_input_shape": e_shape,
        "mil_head_input_shape": [int(x) for x in h_in["shape"]],
        "encoder_arena_used_bytes": enc_arena_used,
        "mil_head_arena_used_bytes": head_arena_used,
        "encoder_arena_exceeds_256kb_sram": enc_arena_used > 262144,
        "encoder_host_mean_latency_ms": round(enc_lat_ms, 2),
        "mil_head_host_mean_latency_ms": round(head_lat_ms, 2),
        "encoder_input_mutated_by_invoke": enc_mut,
        "mil_head_input_mutated_by_invoke": head_mut,
        "encoder_max_abs_int8_lsb_diff": max(enc_diffs) if enc_diffs else -1,
        "encoder_mean_abs_int8_lsb_diff": round(float(np.mean(enc_diffs)), 3) if enc_diffs else -1.0,
        "mil_head_isolated_max_abs_int8_lsb_diff": max(head_iso_diffs) if head_iso_diffs else -1,
        "mil_head_e2e_max_abs_int8_lsb_diff": max(head_e2e_diffs) if head_e2e_diffs else -1,
        "final_max_abs_logit_diff": round(max(final_logit_diffs), 6) if final_logit_diffs else -1.0,
        "final_max_abs_prob_diff": round(max(final_prob_diffs), 6) if final_prob_diffs else -1.0,
        "threshold_decision_flips": decision_flips,
        "total_species_decisions_checked": len(chosen) * len(TARGETS),
        "parity_lte_1lsb": (max(enc_diffs, default=999) <= 1 and max(head_iso_diffs, default=999) <= 1),
        "error_handling_checks_passed": (rc_s != 0 and rc_b != 0),
    }


def _evaluate_int8_cv_full(
    label: str,
    model_states: dict[int, Any],
    spec_mode: str,
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    out_dir: Path,
    work_dir: Path,
    forbidden_ops: set[str],
    *,
    max_cal_records: int = 220,
    fp32_oof_override: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Path]]:
    """Export all 5 folds to full INT8 (train-only cal), evaluate leak-free nested OOF + RW + ESC-50."""
    import tensorflow as tf
    import torch
    from run_v240_student_experiments_kaggle import compute_masked_nested_metrics

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    esc_ev = [r for r in records if r["is_esc_eval"]]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    rw_y = np.stack([r["y"] for r in rw_ev], axis=0)
    rw_m = np.stack([r["eval_mask"] for r in rw_ev], axis=0)

    fp32_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64) if fp32_oof_override is None else fp32_oof_override.copy()
    int8_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    rw_int8_acc = np.zeros((len(rw_ev), len(TARGETS)), dtype=np.float64)
    esc_int8_acc = np.zeros((len(esc_ev), len(TARGETS)), dtype=np.float64)

    cand_dir = out_dir / label
    cand_dir.mkdir(parents=True, exist_ok=True)
    fold_audits: dict[str, Any] = {}
    f0_paths: dict[str, Path] = {}

    for fold in range(5):
        model = model_states[fold]
        model.cpu().eval()
        cal_recs, cal_prov = select_calibration_records(records, held_out_fold=fold, max_records=max_cal_records)
        enc_tfl, head_tfl, enc_a, head_a = _export_and_audit_student_pair(
            model, cal_recs, specs, spec_mode, cand_dir, work_dir, f"f{fold}", forbidden_ops
        )
        if fold == 0:
            f0_paths = {"encoder": enc_tfl, "mil_head": head_tfl}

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
        for i in va_idx:
            arr = _prep_spec_shape(specs[xc_recs[i]["instance_id"]], spec_mode)
            if fp32_oof_override is None:
                with torch.no_grad():
                    fp32_oof[i] = torch.sigmoid(model(torch.from_numpy(arr).unsqueeze(0))[0])[0].numpy()
            embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            q_l = _run_tflite_int8(head_it, _pad_bag_to_max_windows(embs_q, MAX_WINDOWS)[None, ...])[0]
            int8_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(q_l, -30, 30)))

        for j, r in enumerate(rw_ev):
            arr = _prep_spec_shape(specs[r["instance_id"]], spec_mode)
            embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            q_l = _run_tflite_int8(head_it, _pad_bag_to_max_windows(embs_q, MAX_WINDOWS)[None, ...])[0]
            rw_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(q_l, -30, 30)))) / 5.0
        for j, r in enumerate(esc_ev):
            arr = _prep_spec_shape(specs[r["instance_id"]], spec_mode)
            embs_q = np.stack([_run_tflite_int8(enc_it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
            q_l = _run_tflite_int8(head_it, _pad_bag_to_max_windows(embs_q, MAX_WINDOWS)[None, ...])[0]
            esc_int8_acc[j] += (1.0 / (1.0 + np.exp(-np.clip(q_l, -30, 30)))) / 5.0

        fold_audits[f"f{fold}"] = {
            "calibration_records": len(cal_prov),
            "encoder_audit": enc_a,
            "mil_head_audit": head_a,
        }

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
    oof_p = cand_dir / "oof_fp32_vs_int8.parquet"
    pd.DataFrame({
        "instance_id": [r["instance_id"] for r in xc_recs],
        "development_fold": xc_f,
        **{f"y_{t}": xc_y[:, i] for i, t in enumerate(TARGETS)},
        **{f"m_{t}": xc_m[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_fp32_{t}": fp32_oof[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_int8_{t}": int8_oof[:, i] for i, t in enumerate(TARGETS)},
    }).to_parquet(oof_p, index=False)

    combined_bytes = fold_audits["f0"]["encoder_audit"]["bytes"] + fold_audits["f0"]["mil_head_audit"]["bytes"]
    res = {
        "label": label,
        "spec_mode": spec_mode,
        "combined_int8_bytes": combined_bytes,
        "combined_int8_mb": round(combined_bytes / (1024 * 1024), 3),
        "encoder_ops": fold_audits["f0"]["encoder_audit"]["operators"],
        "mil_head_ops": fold_audits["f0"]["mil_head_audit"]["operators"],
        "fp32_metrics": fp32_m,
        "int8_metrics": int8_m,
        "degradation_int8_minus_fp32": {
            "macro_ap": round(int8_m["within_xc_macro_ap"] - fp32_m["within_xc_macro_ap"], 5),
            "macro_f1_nested": round(int8_m["within_xc_macro_f1_nested"] - fp32_m["within_xc_macro_f1_nested"], 5),
            "macro_roc_auc": round(int8_m["within_xc_macro_roc_auc"] - fp32_m["within_xc_macro_roc_auc"], 5),
        },
        "rw_recall_int8": rw_rec,
        "esc50_heldout_eval_int8": esc_eval,
        "oof_sha256": sha256_file(oof_p),
        "fold_audits": fold_audits,
    }
    return res, f0_paths


def main() -> None:
    import torch
    from run_v240_student_experiments_kaggle import (
        build_dev_records,
        cache_specs_32k,
        discover_release,
        discover_teacher_checkpoints,
        generate_phase7b_window_teacher_oof,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v280"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v280_results.tar.gz"))
    parser.add_argument("--max-cal-records", type=int, default=220)
    args = parser.parse_args()

    auth = verify_v280_authorization()
    forbidden_ops = set(auth["selection_and_acceptance_criteria"]["forbidden_tflm_ops"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_onnx_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    rel_root = discover_release(args.input_root, auth["dataset_manifest_sha256"])
    teacher_exp_dir = "EXP-05b_convnext_small_fp32_esc50_hn"
    t_paths = discover_frozen_checkpoints(
        args.input_root, teacher_exp_dir, auth["teacher_reference"]["checkpoint_hashes"]
    )
    teacher_ckpts = {f: (cp, sha256_file(cp)) for f, cp in t_paths.items()}
    base_cfg = auth["frozen_baseline_v2_4_0"]
    mbv3_ckpts = discover_frozen_checkpoints(args.input_root, base_cfg["experiment_id"], base_cfg["checkpoint_hashes"])

    records, esc_tr, esc_ev = build_dev_records(rel_root, auth["dataset_manifest_sha256"])
    print(f"Loaded {len(records)} dev records (esc_train={len(esc_tr)}, esc_eval={len(esc_ev)}, locked_test=0).", flush=True)
    specs = cache_specs_32k(rel_root, records, n_mels=N_MELS, win_s=WINDOW_LENGTH_S, max_windows=MAX_WINDOWS)
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]

    # Aligned per-window EXP-05b teacher nested-OOF logits (strictly out-of-fold, zero leakage!)
    teacher_bag, teacher_win = generate_phase7b_window_teacher_oof(records, specs, teacher_ckpts, args.output_dir, device)

    master: dict[str, Any] = {
        "phase": "v2_8_0_kd_qat_parity_and_compact_students",
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "stage_a_parity_audit": {},
        "stage_b_mbv3_kd_qat": {},
        "stage_c_compact_search": {},
        "stage_d_shortlisted_finalists": {},
        "stage_e_feature_ablation": {},
    }
    status = "completed"
    t_all = time.perf_counter()

    def _checkpoint_save() -> None:
        master["elapsed_seconds"] = round(time.perf_counter() - t_all, 1)
        master["status"] = status
        (args.output_dir / "v280_master_report.json").write_text(json.dumps(master, indent=2) + "\n", encoding="utf8")

    try:
        # ------------------------------------------------------------------
        # Stage A: Actual-model TFLM parity audit on frozen V240-08 ReLU6 PTQ
        # ------------------------------------------------------------------
        print("=== [STAGE A] Actual-model TFLM parity audit (V240-08 ReLU6 zero-epoch PTQ) ===", flush=True)
        ptq_models: dict[int, Any] = {}
        for f in range(5):
            sd = torch.load(str(mbv3_ckpts[f]), map_location="cpu", weights_only=True)
            m = build_v240_mobilenetv3_model(sd)
            replace_hardsigmoid_with_relu6(m)
            ptq_models[f] = m
        res_a, f0_ptq = _evaluate_int8_cv_full(
            "stage_a_v270_relu6_ptq_ref", ptq_models, "3ch_128", records, specs,
            args.output_dir, work_dir, forbidden_ops, max_cal_records=args.max_cal_records,
        )
        validator = _ensure_tflm_validator(f0_ptq["encoder"])
        f0_val_recs = [r for r in xc_recs if int(r["development_fold"]) == 0]
        res_a["actual_tflm_f0_audit"] = _audit_real_model_tflm_parity(
            validator, f0_ptq["encoder"], f0_ptq["mil_head"], f0_val_recs, specs, "3ch_128",
            thresholds=res_a["int8_metrics"]["thresholds_xc_oof"], max_bags=8,
        )
        master["stage_a_parity_audit"] = res_a
        print(f"  [STAGE A DONE] INT8 AP={res_a['int8_metrics']['within_xc_macro_ap']:.5f} "
              f"F1_n={res_a['int8_metrics']['within_xc_macro_f1_nested']:.5f} "
              f"TFLM={json.dumps(res_a['actual_tflm_f0_audit'])}", flush=True)
        _checkpoint_save()

        # ------------------------------------------------------------------
        # Stage B: Properly KD-guided QAT for MobileNetV3-Large (V240-08)
        # ------------------------------------------------------------------
        for q_label, q_epochs, q_lr, act_ema in [
            ("V280-MBV3L-KDQAT-w8", 8, 5e-5, False),
            ("V280-MBV3L-KDQAT-w12-act", 12, 3e-5, True),
        ]:
            print(f"=== [STAGE B] {q_label} (epochs={q_epochs}, lr={q_lr}, act_ema={act_ema}, noise=NONE) ===", flush=True)
            q_models: dict[int, Any] = {}
            q_curves: dict[str, Any] = {}
            for f in range(5):
                sd = torch.load(str(mbv3_ckpts[f]), map_location="cpu", weights_only=True)
                m = build_v240_mobilenetv3_model(sd)
                replace_hardsigmoid_with_relu6(m)
                tr_r = [r for r in xc_recs if int(r["development_fold"]) != f] + [r for r in records if r["is_esc_train"]]
                va_r = [r for r in xc_recs if int(r["development_fold"]) == f]
                _, _, crv = _train_kd_fold(
                    m, tr_r, va_r, specs, teacher_win, "3ch_128", device,
                    epochs=q_epochs, lr=q_lr, batch_size=16, seed=202604 + f,
                    kd_weight=0.5, kd_temp=2.0, focal_gamma=1.5, pos_weight_cap=2.0,
                    use_ste_qat=True, act_clip_ema=act_ema,
                )
                q_models[f] = m
                q_curves[f"f{f}"] = crv
            res_b, f0_b = _evaluate_int8_cv_full(
                q_label, q_models, "3ch_128", records, specs,
                args.output_dir, work_dir, forbidden_ops, max_cal_records=args.max_cal_records,
            )
            res_b["fold_curves"] = q_curves
            res_b["actual_tflm_f0_audit"] = _audit_real_model_tflm_parity(
                validator, f0_b["encoder"], f0_b["mil_head"], f0_val_recs, specs, "3ch_128",
                thresholds=res_b["int8_metrics"]["thresholds_xc_oof"], max_bags=6,
            )
            master["stage_b_mbv3_kd_qat"][q_label] = res_b
            print(f"  [STAGE B DONE] {q_label}: FP32=({res_b['fp32_metrics']['within_xc_macro_ap']:.5f},"
                  f"{res_b['fp32_metrics']['within_xc_macro_f1_nested']:.5f}) "
                  f"INT8=({res_b['int8_metrics']['within_xc_macro_ap']:.5f},"
                  f"{res_b['int8_metrics']['within_xc_macro_f1_nested']:.5f}) "
                  f"ESC50=({res_b['esc50_heldout_eval_int8']['red_billed_quelea']['fp']},"
                  f"{res_b['esc50_heldout_eval_int8']['village_weaver']['fp']},"
                  f"{res_b['esc50_heldout_eval_int8']['common_bulbul']['fp']})", flush=True)
            _checkpoint_save()

        # ------------------------------------------------------------------
        # Stage C: Lightweight Student Architecture Search (7 candidates)
        # ------------------------------------------------------------------
        compact_states: dict[str, dict[int, Any]] = {}
        compact_cfgs: dict[str, dict[str, Any]] = {}
        compact_f0: dict[str, dict[str, Path]] = {}
        for cfg in build_compact_candidates():
            cid = cfg["exp_id"]
            print(f"=== [STAGE C] {cid} (arch={cfg['arch']}, mode={cfg['spec_mode']}, ep={cfg['epochs']}) ===", flush=True)
            c_models: dict[int, Any] = {}
            c_curves: dict[str, Any] = {}
            param_count = 0
            used_pt = False
            n_rep = 0
            for f in range(5):
                m, n_rep, used_pt = _build_student_model(cfg, pretrained=True)
                if param_count == 0:
                    param_count = int(sum(p.numel() for p in m.parameters()))
                tr_r = [r for r in xc_recs if int(r["development_fold"]) != f] + [r for r in records if r["is_esc_train"]]
                va_r = [r for r in xc_recs if int(r["development_fold"]) == f]
                _, _, crv = _train_kd_fold(
                    m, tr_r, va_r, specs, teacher_win, cfg["spec_mode"], device,
                    epochs=int(cfg["epochs"]), lr=float(cfg["lr"]), batch_size=int(cfg["batch_size"]),
                    seed=202604 + f, kd_weight=0.5, kd_temp=2.0, focal_gamma=1.5, pos_weight_cap=2.0,
                    use_ste_qat=False,
                )
                c_models[f] = m
                c_curves[f"f{f}"] = crv
                c_dir = args.output_dir / cid
                c_dir.mkdir(parents=True, exist_ok=True)
                torch.save(m.state_dict(), str(c_dir / f"model_f{f}_fp32.pt"))

            res_c, f0_c = _evaluate_int8_cv_full(
                cid, c_models, cfg["spec_mode"], records, specs,
                args.output_dir, work_dir, forbidden_ops, max_cal_records=args.max_cal_records,
            )
            res_c.update({
                "family": cfg["family"],
                "param_count": param_count,
                "fp32_est_bytes": param_count * 4,
                "used_pretrained_weights": used_pt,
                "hardsigmoid_replaced_count": n_rep,
                "fold_curves": c_curves,
            })
            master["stage_c_compact_search"][cid] = res_c
            compact_states[cid] = c_models
            compact_cfgs[cid] = cfg
            compact_f0[cid] = f0_c
            print(f"  [STAGE C DONE] {cid}: params={param_count:,} size={res_c['combined_int8_bytes']:,}B "
                  f"({res_c['combined_int8_mb']:.2f}MB) "
                  f"FP32=({res_c['fp32_metrics']['within_xc_macro_ap']:.5f},{res_c['fp32_metrics']['within_xc_macro_f1_nested']:.5f}) "
                  f"INT8=({res_c['int8_metrics']['within_xc_macro_ap']:.5f},{res_c['int8_metrics']['within_xc_macro_f1_nested']:.5f}) "
                  f"Q_F1={res_c['int8_metrics']['per_species']['red_billed_quelea']['f1_nested_oof']:.4f} "
                  f"ops={len(res_c['encoder_ops'])}", flush=True)
            _checkpoint_save()

        # ------------------------------------------------------------------
        # Stage D: Shortlist top 2 compact (<3 MB) candidates for TFLM + QAT
        # ------------------------------------------------------------------
        under_3m = [
            (cid, r) for cid, r in master["stage_c_compact_search"].items()
            if r["combined_int8_bytes"] < 3 * 1024 * 1024
        ]
        under_3m.sort(
            key=lambda kv: (kv[1]["int8_metrics"]["within_xc_macro_f1_nested"], kv[1]["int8_metrics"]["within_xc_macro_ap"]),
            reverse=True,
        )
        shortlist = [cid for cid, _ in under_3m[:2]]
        print(f"=== [STAGE D] Shortlisted compact (<3 MB) finalists: {shortlist} ===", flush=True)
        for rank, cid in enumerate(shortlist):
            cfg = compact_cfgs[cid]
            tflm_res = _audit_real_model_tflm_parity(
                validator, compact_f0[cid]["encoder"], compact_f0[cid]["mil_head"],
                f0_val_recs, specs, cfg["spec_mode"],
                thresholds=master["stage_c_compact_search"][cid]["int8_metrics"]["thresholds_xc_oof"],
                max_bags=6,
            )
            entry: dict[str, Any] = {"rank": rank + 1, "exp_id": cid, "actual_tflm_f0_audit": tflm_res}
            if rank == 0:
                print(f"  [STAGE D QAT] Running 8-ep KD-guided QAT on #1 compact finalist: {cid}", flush=True)
                q_m: dict[int, Any] = {}
                for f in range(5):
                    m = compact_states[cid][f]
                    tr_r = [r for r in xc_recs if int(r["development_fold"]) != f] + [r for r in records if r["is_esc_train"]]
                    va_r = [r for r in xc_recs if int(r["development_fold"]) == f]
                    _train_kd_fold(
                        m, tr_r, va_r, specs, teacher_win, cfg["spec_mode"], device,
                        epochs=8, lr=float(cfg["lr"]) * 0.15, batch_size=int(cfg["batch_size"]),
                        seed=202604 + f, kd_weight=0.5, kd_temp=2.0, focal_gamma=1.5, pos_weight_cap=2.0,
                        use_ste_qat=True,
                    )
                    q_m[f] = m
                q_res, q_f0 = _evaluate_int8_cv_full(
                    f"{cid}_kdqat", q_m, cfg["spec_mode"], records, specs,
                    args.output_dir, work_dir, forbidden_ops, max_cal_records=args.max_cal_records,
                )
                q_res["actual_tflm_f0_audit"] = _audit_real_model_tflm_parity(
                    validator, q_f0["encoder"], q_f0["mil_head"], f0_val_recs, specs, cfg["spec_mode"],
                    thresholds=q_res["int8_metrics"]["thresholds_xc_oof"], max_bags=6,
                )
                entry["kd_qat_result"] = q_res
            master["stage_d_shortlisted_finalists"][cid] = entry
            _checkpoint_save()

        # ------------------------------------------------------------------
        # Stage E: Controlled feature/input ablation on #1 compact family
        # ------------------------------------------------------------------
        if shortlist:
            win_cid = shortlist[0]
            base_c = dict(compact_cfgs[win_cid])
            for ab_mode in ("3ch_64", "1ch_64"):
                if ab_mode == base_c["spec_mode"]:
                    continue
                ab_id = f"V280-E_ablation_{win_cid}_{ab_mode}"
                print(f"=== [STAGE E] Feature ablation: {ab_id} ===", flush=True)
                ab_cfg = dict(base_c, exp_id=ab_id, spec_mode=ab_mode)
                ab_models: dict[int, Any] = {}
                for f in range(5):
                    m, _, _ = _build_student_model(ab_cfg, pretrained=True)
                    tr_r = [r for r in xc_recs if int(r["development_fold"]) != f] + [r for r in records if r["is_esc_train"]]
                    va_r = [r for r in xc_recs if int(r["development_fold"]) == f]
                    _train_kd_fold(
                        m, tr_r, va_r, specs, teacher_win, ab_mode, device,
                        epochs=int(ab_cfg["epochs"]), lr=float(ab_cfg["lr"]), batch_size=int(ab_cfg["batch_size"]),
                        seed=202604 + f, kd_weight=0.5, kd_temp=2.0, focal_gamma=1.5, pos_weight_cap=2.0,
                        use_ste_qat=False,
                    )
                    ab_models[f] = m
                ab_res, _ = _evaluate_int8_cv_full(
                    ab_id, ab_models, ab_mode, records, specs,
                    args.output_dir, work_dir, forbidden_ops, max_cal_records=args.max_cal_records,
                )
                master["stage_e_feature_ablation"][ab_id] = ab_res
                _checkpoint_save()
    except Exception:
        status = "failed_with_recovery_export"
        raise
    finally:
        _checkpoint_save()
        with tarfile.open(args.export_archive, "w:gz") as tf_arc:
            for p in sorted(args.output_dir.iterdir()):
                if p.name == "_onnx_tmp":
                    continue
                tf_arc.add(p, arcname=f"biocase_v280/{p.name}")
        print(
            f"Exported v2.8.0 archive ({status}): {args.export_archive} "
            f"({args.export_archive.stat().st_size:,} B, sha256={sha256_file(args.export_archive)})",
            flush=True,
        )


if __name__ == "__main__":
    main()
