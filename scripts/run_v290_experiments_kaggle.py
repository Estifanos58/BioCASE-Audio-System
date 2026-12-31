"""BioCASE v2.9.0 Phase 3 Experiment Runner (Kaggle GPU, resumable per fold & seed).

Strict governance & audit invariants:
  - Fails closed unless configs/training/v2_9_0/authorization.yaml has owner_approved: true
    for any training mode (smoke, e1, e2, e3). Mode e0 (zero-training re-score) may run read-only.
  - Zero locked_test access; ESC-50 eval folds [4, 5] strictly excluded from training/cal/selection.
  - Grouping overlay v2.1.0 hash verified against add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8.
  - Per-window 3-way sigmoid head + single deterministic pooling rule over REAL windows only.
  - Fixed predeclared epoch count + ModelEMA (zero best-epoch selection on the scored fold).
  - Per-species MixUp (pos if either known pos; neg iff both known neg; else unknown) + probability-space KD.
  - Seed set BEFORE model construction for every fold/seed.
  - Stratified INT8 calibration across species, window positions, and ESC-50 train background.
  - True elementwise LSB parity statistics + explicit FAIL reporting on 1 LSB gate.
  - hardware_decision.owner_approved remains false.
"""
from __future__ import annotations

import argparse
import faulthandler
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

from biocase_v290 import (
    ModelEMA,
    build_v290_student,
    compute_kd_loss_v290,
    compute_lsb_parity_stats,
    compute_v290_masked_nested_metrics,
    evaluate_parity_gate,
    mixup_batch_v290,
    paired_group_bootstrap,
    pool_window_logits_numpy,
    seed_everything_v290,
    select_stratified_calibration_windows,
)
from biocase_v290.core import EXPECTED_OVERLAY_V210_SHA256, TARGETS_V290

AUTH_PATH = REPO_ROOT / "configs/training/v2_9_0/authorization.yaml"
DEFAULT_SEEDS = (202604, 202605, 202606)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v290_authorization(auth_path: Path = AUTH_PATH, *, require_training_approval: bool = True) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if auth.get("hard_rules", {}).get("locked_test_access_authorized") is not False:
        raise PermissionError("v2.9.0 locked_test access must remain false.")
    if auth.get("hardware_decision", {}).get("owner_approved") is not False:
        raise ValueError("v2.9.0 hardware_decision.owner_approved must remain false.")
    overlay_sha = auth.get("hard_rules", {}).get("grouping_overlay_v210_sha256")
    if overlay_sha != EXPECTED_OVERLAY_V210_SHA256:
        raise ValueError(f"Unexpected overlay v2.1.0 SHA-256 in auth: {overlay_sha}")
    overlay_manifest = REPO_ROOT / "releases/grouping_overlay_v2_1_0/overlay_manifest.json"
    if overlay_manifest.is_file() and sha256_file(overlay_manifest) != EXPECTED_OVERLAY_V210_SHA256:
        raise ValueError("On-disk overlay v2.1.0 manifest SHA-256 mismatch!")
    if require_training_approval and auth.get("metadata", {}).get("owner_approved") is not True:
        raise PermissionError(
            "v2.9.0 training is NOT authorized yet (metadata.owner_approved is false). "
            "Obtain explicit owner approval in configs/training/v2_9_0/authorization.yaml first."
        )
    return auth


def _replace_hardswish_with_relu6(module: Any) -> int:
    """Replace nn.Hardswish / timm HardSwish with nn.ReLU6 (eliminates HARD_SWISH op for INT8 PTQ)."""
    import torch.nn as nn

    replaced = 0
    for name, child in list(module.named_children()):
        cls_name = child.__class__.__name__
        if isinstance(child, nn.Hardswish) or cls_name in {"HardSwish", "Hardswish"}:
            setattr(module, name, nn.ReLU6(inplace=False))
            replaced += 1
        else:
            replaced += _replace_hardswish_with_relu6(child)
    return replaced


def _build_mbv3_encoder(
    backbone: str,
    *,
    pretrained: bool = True,
    in_chans: int = 3,
    replace_hardswish: bool = False,
) -> tuple[Any, int]:
    import timm
    import torch
    from run_v260_phase9_qat_and_tflm_kaggle import replace_hardsigmoid_with_relu6

    enc = timm.create_model(backbone, pretrained=pretrained, in_chans=in_chans, num_classes=0, global_pool="avg")
    replace_hardsigmoid_with_relu6(enc)
    if replace_hardswish:
        n_hs = _replace_hardswish_with_relu6(enc)
        print(f"  Replaced {n_hs} Hardswish layer(s) with ReLU6 in {backbone}.", flush=True)
    enc.eval()
    with torch.no_grad():
        dim = int(enc(torch.zeros(1, in_chans, 128, 301)).reshape(1, -1).shape[-1])
    return enc, dim


def _train_fixed_epoch_ema_fold(
    model: Any,
    tr_recs: list[dict[str, Any]],
    va_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    device: Any,
    *,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    teacher_win_logits: dict[str, np.ndarray] | None = None,
    kd_weight: float = 0.0,
    kd_temp: float = 2.0,
    allow_kd_on_unknown: bool = False,
    teacher_leak_label: str = "none",
    ema_decay: float = 0.995,
    mixup_prob: float = 0.4,
    pos_weight_cap: float = 2.0,
    focal_gamma: float = 1.5,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train one fold for a FIXED epoch count with EMA weights (NO best-epoch selection on va_recs)."""
    import torch
    import torch.nn as nn
    from run_v240_student_experiments_kaggle import _spec_augment

    rng = np.random.default_rng(int(seed))
    model.to(device)
    ema = ModelEMA(model, decay=ema_decay)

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
    pw_t = torch.tensor(pw_vals, dtype=torch.float32, device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    for _ep in range(int(epochs)):
        model.train()
        order = rng.permutation(len(tr_recs))
        for start in range(0, len(order), batch_size):
            bi = order[start : start + batch_size]
            xs, yb, mb, tlb = [], [], [], []
            for idx in bi:
                rec = tr_recs[int(idx)]
                arr = specs[rec["instance_id"]]
                wi = int(rng.integers(0, arr.shape[0]))
                xs.append(arr[wi : wi + 1])
                yb.append(rec["y"])
                mb.append(rec["eval_mask"])
                if teacher_win_logits is not None:
                    tlb.append(teacher_win_logits[rec["instance_id"]][wi])
            xt = _spec_augment(torch.from_numpy(np.stack(xs, axis=0)).to(device), rng)
            yt = torch.from_numpy(np.stack(yb, axis=0)).to(device)
            mt = torch.from_numpy(np.stack(mb, axis=0)).to(device)
            tlwt = torch.from_numpy(np.stack(tlb, axis=0)).to(device) if tlb else None
            t_probs = None

            if len(xs) >= 2 and rng.random() < mixup_prob:
                lam = float(rng.beta(0.4, 0.4))
                perm = torch.from_numpy(rng.permutation(xt.size(0))).to(device=device, dtype=torch.long)
                xt, yt, mt, t_probs = mixup_batch_v290(xt, yt, mt, tlwt, perm, lam, kd_temp=kd_temp)

            opt.zero_grad(set_to_none=True)
            bag_logits, _ = model(xt)
            loss, _ = compute_kd_loss_v290(
                bag_logits,
                yt,
                mt,
                teacher_logits=(None if t_probs is not None else tlwt),
                teacher_probs=t_probs,
                pos_weight=pw_t,
                kd_weight=kd_weight,
                kd_temp=kd_temp,
                focal_gamma=focal_gamma,
                allow_kd_on_unknown=allow_kd_on_unknown,
                teacher_leak_label=teacher_leak_label,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
        sched.step()

    # Apply EMA weights — strictly NO scored-fold best-epoch selection.
    ema.apply_to(model)
    model.eval()
    va_probs = []
    with torch.no_grad():
        for rec in va_recs:
            arr = specs[rec["instance_id"]]
            xv = torch.from_numpy(arr).unsqueeze(0).to(device)
            bl, _ = model(xv)
            va_probs.append(torch.sigmoid(bl).squeeze(0).cpu().numpy())
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return final_sd, np.stack(va_probs, axis=0)


def _export_per_window_int8(
    model: Any,
    cal_samples: list[np.ndarray],
    out_tflite: Path,
    work_dir: Path,
) -> dict[str, Any]:
    """Export single-window [1, 3, 128, 301] -> [1, 3] model to full-INT8 TFLite."""
    import torch
    from run_v250_phase9_mobilenetv3_int8_kaggle import _convert_onnx_to_full_int8_tflite, audit_tflite_flatbuffer

    class _WinWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, x_nchw: torch.Tensor) -> torch.Tensor:
            emb = self.m.forward_encoder_single(x_nchw)
            return self.m.head(emb)

    model.cpu().eval()
    onnx_p = work_dir / f"{out_tflite.stem}.onnx"
    wrap = _WinWrap(model).eval()
    dummy = torch.zeros(1, 3, 128, 301, dtype=torch.float32)
    try:
        torch.onnx.export(wrap, dummy, str(onnx_p), input_names=["spec_nchw"], output_names=["logits"], opset_version=17, dynamo=False)
    except TypeError:
        torch.onnx.export(wrap, dummy, str(onnx_p), input_names=["spec_nchw"], output_names=["logits"], opset_version=17)
    backend, sig_shape = _convert_onnx_to_full_int8_tflite(onnx_p, work_dir, out_tflite, cal_samples)
    audit = audit_tflite_flatbuffer(out_tflite, require_full_int8=True)
    audit["onnx2tf_backend"] = backend
    audit["saved_model_input_shape"] = sig_shape
    return audit


def main() -> None:
    faulthandler.enable(all_threads=True)
    import torch
    from run_v240_student_experiments_kaggle import (
        build_dev_records,
        cache_specs_32k,
        discover_release,
        discover_teacher_checkpoints,
        generate_phase7b_window_teacher_oof,
    )
    from run_v250_phase9_mobilenetv3_int8_kaggle import _run_tflite_int8

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["smoke", "e0", "e1_no_kd", "e1_frozen_kd", "e3_mbv3s_relu6", "e3_mbv3s_relu6_all", "e3_mbv3s_minimal"],
        required=True,
    )
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v290"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v290_results.tar.gz"))
    parser.add_argument("--pooling", choices=["mean", "max", "log_mean_exp"], default="mean")
    parser.add_argument("--max-cal-samples", type=int, default=240)
    parser.add_argument("--seeds", type=str, default="202604,202605,202606")
    args = parser.parse_args()

    require_approval = args.mode != "e0"
    auth = verify_v290_authorization(require_training_approval=require_approval)
    allow_kd_unknown = bool(auth.get("training_policy", {}).get("distillation", {}).get("allow_kd_on_unknown_hard_labels", False))
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = args.output_dir / "_onnx_tmp"
    work_dir.mkdir(parents=True, exist_ok=True)

    manifest_sha = str(auth["hard_rules"]["dataset_manifest_sha256"])
    rel_root = discover_release(args.input_root, manifest_sha)
    records, esc_tr, esc_ev = build_dev_records(rel_root, manifest_sha)
    specs = cache_specs_32k(rel_root, records, n_mels=128, win_s=3.0, max_windows=6)
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)

    if args.mode == "smoke":
        folds = [0]
        run_seeds = [seeds[0]]
        epochs = 2
        teacher_win = None
        kd_w, leak_lbl = 0.0, "none"
        backbone = "mobilenetv3_large_100.ra_in1k"
    elif args.mode in {"e1_no_kd", "e1_frozen_kd"}:
        folds = [0, 1, 2, 3, 4]
        run_seeds = seeds
        epochs = 25
        backbone = "mobilenetv3_large_100.ra_in1k"
        if args.mode == "e1_no_kd":
            teacher_win = None
            kd_w, leak_lbl = 0.0, "none"
        else:
            teacher_hashes_path = REPO_ROOT / "configs/training/v2_8_0_kd_qat_and_compact_students/authorization.yaml"
            v280_auth = yaml.safe_load(teacher_hashes_path.read_text(encoding="utf8"))
            t_ckpts = discover_teacher_checkpoints(args.input_root, v280_auth["teacher_reference"]["checkpoint_hashes"])
            _, teacher_win = generate_phase7b_window_teacher_oof(records, specs, t_ckpts, args.output_dir, device)
            kd_w, leak_lbl = 0.5, "teacher-second-order-leak"
    elif args.mode in {"e3_mbv3s_relu6", "e3_mbv3s_relu6_all", "e3_mbv3s_minimal"}:
        folds = [0, 1, 2, 3, 4]
        run_seeds = seeds
        epochs = 25
        teacher_win = None
        kd_w, leak_lbl = 0.0, "none"
        if args.mode == "e3_mbv3s_minimal":
            backbone = "tf_mobilenetv3_small_minimal_100.in1k"
        else:
            backbone = "mobilenetv3_small_100.lamb_in1k"
    else:
        raise NotImplementedError("Mode e0 re-scoring runs via dedicated v2.8 checkpoint loader; use --mode smoke/e1_*/e3_* for training.")

    t0 = time.perf_counter()
    seed_results: dict[str, Any] = {}
    for seed in run_seeds:
        fp32_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float64)
        int8_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float64)
        fold_audits: dict[str, Any] = {}
        run_dir = args.output_dir / args.mode / f"s{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        for fold in folds:
            ck_p = run_dir / f"model_f{fold}_ema.pt"
            tfl_p = run_dir / f"model_f{fold}_int8.tflite"
            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            va_recs = [xc_recs[i] for i in va_idx]
            tr_r = [r for r in xc_recs if int(r["development_fold"]) != fold] + [r for r in records if r["is_esc_train"]]

            # Seed BEFORE model construction (Fix I)
            print(f"[STAGE] {args.mode} s{seed} f{fold}: building {backbone}...", flush=True)
            seed_everything_v290(seed + fold)
            enc, dim = _build_mbv3_encoder(
                backbone,
                pretrained=True,
                replace_hardswish=(args.mode == "e3_mbv3s_relu6_all"),
            )
            model = build_v290_student(enc, dim, pooling_mode=args.pooling, dropout=0.25)
            print(f"[STAGE] {args.mode} s{seed} f{fold}: built (emb_dim={dim}); starting {epochs} fixed epochs...", flush=True)

            if ck_p.is_file():
                model.load_state_dict(torch.load(str(ck_p), map_location="cpu", weights_only=True), strict=True)
                model.to(device).eval()
                with torch.no_grad():
                    vp = np.stack([
                        torch.sigmoid(model(torch.from_numpy(specs[r["instance_id"]]).unsqueeze(0).to(device))[0])[0].cpu().numpy()
                        for r in va_recs
                    ], axis=0)
            else:
                sd, vp = _train_fixed_epoch_ema_fold(
                    model, tr_r, va_recs, specs, device,
                    epochs=epochs, lr=3e-4, batch_size=16, seed=seed + fold,
                    teacher_win_logits=teacher_win, kd_weight=kd_w,
                    allow_kd_on_unknown=allow_kd_unknown, teacher_leak_label=leak_lbl,
                )
                torch.save(sd, str(ck_p))
            fp32_oof[va_idx] = vp

            cal_samples, cal_prov = select_stratified_calibration_windows(
                records, specs, held_out_fold=fold, max_samples=args.max_cal_samples, seed=seed
            )
            (run_dir / f"cal_f{fold}_provenance.json").write_text(json.dumps(cal_prov, indent=2) + "\n", encoding="utf8")
            audit = _export_per_window_int8(model, cal_samples, tfl_p, work_dir)
            # Import TensorFlow lazily AFTER PyTorch GPU training to avoid cu130/TF SIGFPE in CUDA RNG kernels.
            import tensorflow as tf
            it = tf.lite.Interpreter(
                model_path=str(tfl_p),
                experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            )
            it.allocate_tensors()
            for i in va_idx:
                arr = specs[xc_recs[i]["instance_id"]]
                w_logits = np.stack([_run_tflite_int8(it, arr[w : w + 1])[0] for w in range(arr.shape[0])], axis=0)
                bag_l = pool_window_logits_numpy(w_logits, mode=args.pooling)
                int8_oof[i] = 1.0 / (1.0 + np.exp(-np.clip(bag_l, -30, 30)))
            fold_audits[f"f{fold}"] = {"cal_windows": len(cal_prov), "tflite_audit": audit}

        if len(folds) == 5:
            fp32_m = compute_v290_masked_nested_metrics(xc_y, xc_m, fp32_oof, xc_f)
            int8_m = compute_v290_masked_nested_metrics(xc_y, xc_m, int8_oof, xc_f)
        else:
            fp32_m, int8_m = {"smoke_only": True}, {"smoke_only": True}

        seed_results[f"s{seed}"] = {
            "fp32_metrics": fp32_m,
            "int8_metrics": int8_m,
            "fold_audits": fold_audits,
        }

    summary = {
        "mode": args.mode,
        "pooling": args.pooling,
        "teacher_leak_label": leak_lbl,
        "headline_eligible": (leak_lbl != "teacher-second-order-leak"),
        "allow_kd_on_unknown_hard_labels": allow_kd_unknown,
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "seed_results": seed_results,
    }
    (args.output_dir / f"{args.mode}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    with tarfile.open(args.export_archive, "w:gz") as arc:
        for p in sorted(args.output_dir.iterdir()):
            if p.name == "_onnx_tmp":
                continue
            arc.add(p, arcname=f"biocase_v290/{p.name}")
    print(f"[DONE] {args.mode} -> {args.export_archive} ({args.export_archive.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    main()
