"""BioCASE v2.3.0: Owner-authorized Phase 6/7/8 DS-CNN student training & 16 kHz vs 32 kHz benchmark (Kaggle GPU).

Strictly enforces:
- Owner authorization in configs/training/v2_3_0_student/training_authorization.yaml.
- Provisional hardware target in configs/training/v2_3_0_student/hardware_target_provisional.yaml (owner_approved: false).
- Exact Dataset v1 release manifest SHA-256 + grouping overlay v2.1.0 SHA-256.
- Exact SHA-256 + strict torch.float32 check on all 5 frozen EXP-05b ConvNeXt-Small teacher checkpoints.
- Zero locked_test / excluded access (VerifiedDevelopmentReader).
- Zero quantization, zero pruning, zero Phase 9 export, zero modification of v2.2.0 champion artifacts.
- Leak-safe Phase 7 nested-OOF teacher soft targets: fold f scored ONLY by EXP-05b model_s202604_f{f}.pt.
- Fair 2x2 Phase 8 benchmark (16 kHz vs 32 kHz canonical WAVs x direct vs nested-OOF distilled), 5 folds x 2 seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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

from biocase_training.audio.features import FeatureConfig, extract_features
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.export.convnext_fp32_inference import build_convnext_attn_mil_fp32
from biocase_training.export.tflite_int8 import build_validated_feature_config
from biocase_training.labels.policy import DEFAULT_TARGETS, load_development_cv_policy
from biocase_training.models.student.models import build_dscnn_student
from run_v220_experiments_kaggle import split_esc50_group_disjoint
from v210_development_integrity import VerifiedDevelopmentReader

AUTH_PATH = REPO_ROOT / "configs/training/v2_3_0_student/training_authorization.yaml"
HW_PATH = REPO_ROOT / "configs/training/v2_3_0_student/hardware_target_provisional.yaml"
TARGETS = tuple(DEFAULT_TARGETS)
TARGET_TO_IDX = {t: i for i, t in enumerate(TARGETS)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_authorization(
    auth_path: Path = AUTH_PATH,
    hw_path: Path = HW_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    hw = yaml.safe_load(hw_path.read_text(encoding="utf8"))
    phases = set(auth.get("authorized_phases") or [])
    required_phases = {"phase_6_teacher_selection", "phase_7_nested_oof_generation", "phase_8_distillation"}
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("training_authorized") is True
        and required_phases.issubset(phases)
        and auth.get("execution_environment", {}).get("locked_test_access_authorized") is False
    ):
        raise ValueError("v2.3.0 Phase 6/7/8 authorization check failed closed.")
    if hw.get("owner_approved") is not False or hw.get("provisional") is not True:
        raise ValueError("hardware_target_provisional.yaml must remain provisional and owner_approved: false.")
    return auth, hw


def discover_release(input_root: Path, expected_manifest_sha: str) -> Path:
    for mp in sorted(input_root.rglob("release/release_manifest.json")):
        if sha256_file(mp) == expected_manifest_sha:
            return mp.parents[1]
    raise FileNotFoundError(f"Dataset v1 release ({expected_manifest_sha}) not found under {input_root}.")


import re


def discover_teacher_checkpoints(input_root: Path, expected_hashes: dict[str, str]) -> dict[int, tuple[Path, str]]:
    found: dict[int, tuple[Path, str]] = {}
    for fname, exp_sha in sorted(expected_hashes.items()):
        matches = sorted(p for p in input_root.rglob(fname) if p.is_file())
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 copy of {fname} under {input_root}, found {len(matches)}.")
        act_sha = sha256_file(matches[0])
        if act_sha != exp_sha:
            raise ValueError(f"Teacher checkpoint SHA-256 mismatch for {fname}: expected={exp_sha}, actual={act_sha}")
        m = re.search(r"_f(\d+)_fp32\.pt$", fname)
        if not m:
            raise ValueError(f"Could not parse fold index from teacher checkpoint filename: {fname!r}")
        fold = int(m.group(1))
        found[fold] = (matches[0], act_sha)
    if sorted(found.keys()) != [0, 1, 2, 3, 4]:
        raise ValueError(f"Expected teacher folds [0,1,2,3,4], got {sorted(found.keys())}.")
    return found


def build_dev_records(release_root: Path, expected_manifest_sha: str) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    reader = VerifiedDevelopmentReader(release_root)
    policy_dir = REPO_ROOT / "configs/training/v2_1_0_xc_primary"
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml")
    overlay_dir = REPO_ROOT / cvp.grouping_overlay_path

    manifest_df = build_recording_target_manifest(
        reader, overlay_dir=overlay_dir, expected_parent_manifest_sha256=expected_manifest_sha
    )
    if set(manifest_df["split_role"].astype(str)) & {"locked_test", "excluded"}:
        raise PermissionError("Forbidden locked_test/excluded rows encountered in development manifest.")

    esc_mask = manifest_df["source_cohort"].astype(str) == "esc50"
    esc_dev_ids = set(manifest_df.loc[esc_mask, "instance_id"].astype(str).unique())
    sm = reader.read_table("facts/source_metadata.parquet")
    sm_esc = sm[sm["instance_id"].astype(str).isin(esc_dev_ids)][
        ["instance_id", "esc50_fold", "esc50_freesound_id"]
    ].drop_duplicates("instance_id")
    sm_esc["_esc_group"] = sm_esc.apply(
        lambda r: f"fs_{r['esc50_freesound_id']}" if pd.notna(r["esc50_freesound_id"]) else f"inst_{r['instance_id']}",
        axis=1,
    )
    esc_train_ids, esc_eval_ids = split_esc50_group_disjoint(sm_esc)
    assert not (esc_train_ids & esc_eval_ids), "ESC-50 train/eval overlap!"

    records: list[dict[str, Any]] = []
    for iid, grp in manifest_df.groupby("instance_id", sort=True):
        first = grp.iloc[0]
        cohort = str(first["source_cohort"])
        if cohort not in {"xeno-canto", "esc50", "rwtrain", "rwtest"}:
            continue
        p16 = str(first.get("canonical_16k_path") or "").strip()
        p32 = str(first.get("canonical_32k_path") or "").strip()
        if not p16 or not p32:
            continue
        y = np.zeros(len(TARGETS), dtype=np.float32)
        m = np.zeros(len(TARGETS), dtype=np.float32)
        for row in grp.itertuples(index=False):
            tid = str(row.target_id)
            if tid not in TARGET_TO_IDX:
                continue
            ci = TARGET_TO_IDX[tid]
            if str(row.target_state) == "1" and int(row.release_loss_mask) == 1:
                y[ci] = 1.0
                m[ci] = 1.0
            elif (
                str(row.bag_state) == "0"
                and bool(row.clean_negative_eligible)
                and bool(row.contamination_screen_complete)
                and str(row.negative_stratum) in {"environment_clean", "other_bird_clean"}
            ):
                y[ci] = 0.0
                m[ci] = 1.0
        if float(m.sum()) <= 0.0:
            continue
        records.append({
            "instance_id": str(iid),
            "source_cohort": cohort,
            "split_role": str(first["split_role"]),
            "overlay_group_id": str(first["overlay_group_id"]),
            "development_fold": int(first["overlay_development_fold"]),
            "canonical_16k_path": p16,
            "canonical_32k_path": p32,
            "decoded_duration_s": float(first["decoded_duration_s"]) if pd.notna(first["decoded_duration_s"]) else 0.0,
            "y": y,
            "eval_mask": m,
            "is_esc_train": str(iid) in esc_train_ids,
            "is_esc_eval": str(iid) in esc_eval_ids,
        })
    return records, esc_train_ids, esc_eval_ids


def _extract_teacher_mel_3ch(wave: np.ndarray, sr: int = 32000, n_mels: int = 128, win_s: float = 3.0) -> np.ndarray:
    import librosa

    target_len = int(round(sr * win_s))
    if len(wave) < target_len:
        reps = int(math.ceil(target_len / max(1, len(wave))))
        wave = np.tile(wave, reps)[:target_len]
    mel = librosa.feature.melspectrogram(
        y=wave.astype(np.float32), sr=sr, n_fft=1024, hop_length=320, n_mels=n_mels, fmin=100.0, fmax=14000.0
    )
    log_m = librosa.power_to_db(mel + 1e-10, ref=np.max).astype(np.float32)
    log_m = (log_m - log_m.mean()) / (log_m.std() + 1e-6)
    d1 = librosa.feature.delta(log_m, order=1).astype(np.float32)
    d2 = librosa.feature.delta(log_m, order=2).astype(np.float32)
    return np.stack([log_m, d1, d2], axis=0)


def _window_slices(n_samples: int, win_samples: int, max_windows: int) -> list[tuple[int, int]]:
    if n_samples <= win_samples:
        return [(0, n_samples)]
    if max_windows == 1:
        s = (n_samples - win_samples) // 2
        return [(s, s + win_samples)]
    starts = np.linspace(0, n_samples - win_samples, num=max_windows, dtype=int)
    return [(int(s), int(s) + win_samples) for s in starts]


def run_phase7_nested_teacher_oof(
    release_root: Path,
    records: list[dict[str, Any]],
    teacher_ckpts: dict[int, tuple[Path, str]],
    out_dir: Path,
    device: Any,
    max_windows: int = 6,
) -> tuple[dict[str, np.ndarray], Path]:
    """Generate leak-safe recording-level out-of-fold teacher logits for XC & ESC-50 train records."""
    import soundfile as sf
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    # Load all 5 verified FP32 ConvNeXt-Small teachers strictly once.
    models: dict[int, Any] = {}
    for f, (cp, _) in sorted(teacher_ckpts.items()):
        m = build_convnext_attn_mil_fp32(pretrained=False)
        sd = torch.load(str(cp), map_location="cpu", weights_only=True)
        for v in sd.values():
            if torch.is_floating_point(v) and v.dtype != torch.float32:
                raise ValueError(f"Non-FP32 tensor in teacher fold {f}: {v.dtype}")
        m.load_state_dict(sd, strict=True)
        m.to(device).eval()
        models[f] = m

    win_samples = 3 * 32000
    target_recs = [r for r in records if r["source_cohort"] == "xeno-canto" or r["is_esc_train"]]
    teacher_logits: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for rec in target_recs:
            wav, sr = sf.read(str(release_root / rec["canonical_32k_path"]), dtype="float32", always_2d=False)
            if sr != 32000:
                raise ValueError(f"Expected 32 kHz canonical WAV for {rec['instance_id']}, got {sr}.")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            slices = _window_slices(len(wav), win_samples, max_windows)
            batch = np.stack([_extract_teacher_mel_3ch(wav[s:e]) for s, e in slices], axis=0)
            # _TimmAttnMIL expects 5D [B, N_win, 3, 128, T] and returns (bag_logits, attn_weights).
            xb = torch.from_numpy(batch).unsqueeze(0).to(device)
            if rec["source_cohort"] == "xeno-canto":
                f = int(rec["development_fold"])
                rec_logits_t, _ = models[f](xb)
                rec_logits = rec_logits_t[0].cpu().numpy().astype(np.float32)
                teacher_fold = f"f{f}"
            else:
                # ESC-50 train hard negatives (never in XC evaluation): mean of 5 teachers.
                rec_logits = np.mean([models[f](xb)[0][0].cpu().numpy() for f in range(5)], axis=0).astype(np.float32)
                teacher_fold = "ens5_esc50_train_only"
            teacher_logits[rec["instance_id"]] = rec_logits
            probs = 1.0 / (1.0 + np.exp(-np.clip(rec_logits, -30, 30)))
            rows.append({
                "instance_id": rec["instance_id"],
                "source_cohort": rec["source_cohort"],
                "development_fold": int(rec["development_fold"]),
                "teacher_fold_used": teacher_fold,
                "n_windows": len(slices),
                **{f"logit_{t}": float(rec_logits[i]) for i, t in enumerate(TARGETS)},
                **{f"prob_{t}": float(probs[i]) for i, t in enumerate(TARGETS)},
            })

    oof_df = pd.DataFrame(rows)
    pq_path = out_dir / "phase7_nested_oof_teacher.parquet"
    oof_df.to_parquet(pq_path, index=False)
    audit = {
        "n_records": len(rows),
        "n_xc_oof": int((oof_df["source_cohort"] == "xeno-canto").sum()),
        "n_esc50_train": int((oof_df["source_cohort"] == "esc50").sum()),
        "locked_test_records": 0,
        "oof_parquet_sha256": sha256_file(pq_path),
    }
    (out_dir / "phase7_nested_oof_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf8")
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[DONE] Phase 7 nested OOF teacher: {audit}", flush=True)
    return teacher_logits, pq_path


def _cache_student_features(
    release_root: Path,
    records: list[dict[str, Any]],
    fcfg: FeatureConfig,
    win_s: float = 1.5,
    max_windows: int = 4,
) -> dict[str, np.ndarray]:
    import soundfile as sf

    sr = fcfg.sample_rate_hz
    path_key = "canonical_16k_path" if sr == 16000 else "canonical_32k_path"
    win_samples = int(round(sr * win_s))
    cache: dict[str, np.ndarray] = {}
    for rec in records:
        wav, actual_sr = sf.read(str(release_root / rec[path_key]), dtype="float32", always_2d=False)
        if actual_sr != sr:
            raise ValueError(f"Expected {sr} Hz for {rec['instance_id']}, got {actual_sr}.")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) < win_samples:
            reps = int(math.ceil(win_samples / max(1, len(wav))))
            wav = np.tile(wav, reps)[:win_samples]
        slices = _window_slices(len(wav), win_samples, max_windows)
        wins = np.stack([extract_features(wav[s:e], fcfg).astype(np.float32) for s, e in slices], axis=0)
        cache[rec["instance_id"]] = wins  # [N_w, n_mels, n_frames]
    return cache


def _eval_binary_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

    xc_thr: dict[str, float] = {}
    per_sp: dict[str, Any] = {}
    aps, f1s, aucs = [], [], []
    for ci, name in enumerate(TARGETS):
        yt, yp = y_true[:, ci], probs[:, ci]
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
        best_t, best_f1 = 0.5, 0.0
        for thr in np.linspace(0.05, 0.95, 181):
            f1 = float(f1_score(yt, (yp >= thr).astype(int), zero_division=0))
            if f1 > best_f1:
                best_f1, best_t = f1, float(thr)
        preds = (yp >= best_t).astype(int)
        per_sp[name] = {
            "ap": round(ap, 5),
            "roc_auc": round(auc, 5),
            "f1": round(best_f1, 5),
            "precision": round(float(precision_score(yt, preds, zero_division=0)), 5),
            "recall": round(float(recall_score(yt, preds, zero_division=0)), 5),
            "threshold_xc_oof": round(best_t, 4),
            "brier": round(float(np.mean((yt - yp) ** 2)), 5),
        }
        xc_thr[name] = best_t
        aps.append(ap)
        f1s.append(best_f1)
        aucs.append(auc)
    return {
        "within_xc_macro_ap": round(float(np.mean(aps)), 5),
        "within_xc_macro_f1": round(float(np.mean(f1s)), 5),
        "within_xc_macro_roc_auc": round(float(np.mean(aucs)), 5),
        "thresholds_xc_oof": xc_thr,
        "per_species": per_sp,
    }


def _run_student_cv(
    exp_id: str,
    records: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    teacher_logits: dict[str, np.ndarray] | None,
    fcfg: FeatureConfig,
    out_dir: Path,
    device: Any,
    *,
    use_kd: bool,
    kd_weight: float = 0.5,
    kd_temp: float = 2.0,
    seeds: tuple[int, ...] = (202604, 202605),
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    exp_dir = out_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    n_mels = fcfg.n_mels
    max_w = max(arr.shape[0] for arr in feats.values())
    n_frames = next(iter(feats.values())).shape[2]

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    esc_tr = [r for r in records if r["is_esc_train"]]
    esc_ev = [r for r in records if r["is_esc_eval"]]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]

    def _pack(rs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.zeros((len(rs), max_w, n_mels, n_frames), dtype=np.float32)
        vm = np.zeros((len(rs), max_w), dtype=bool)
        y = np.stack([r["y"] for r in rs], axis=0)
        m = np.stack([r["eval_mask"] for r in rs], axis=0)
        tl = np.zeros((len(rs), len(TARGETS)), dtype=np.float32)
        for i, r in enumerate(rs):
            arr = feats[r["instance_id"]]
            x[i, : arr.shape[0]] = arr
            vm[i, : arr.shape[0]] = True
            if teacher_logits is not None and r["instance_id"] in teacher_logits:
                tl[i] = teacher_logits[r["instance_id"]]
        return x, vm, y, m, tl

    xc_oof_probs = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)
    rw_probs_acc = np.zeros((len(rw_ev), len(TARGETS)), dtype=np.float64)
    esc_probs_acc = np.zeros((len(esc_ev), len(TARGETS)), dtype=np.float64)
    ckpt_hashes: dict[str, str] = {}
    param_count = 0
    best_model_bytes = 0

    rw_x, rw_vm, rw_y, rw_m, _ = _pack(rw_ev)
    esc_x, esc_vm, _, _, _ = _pack(esc_ev)
    rw_xt, rw_vmt = torch.from_numpy(rw_x), torch.from_numpy(rw_vm)
    esc_xt, esc_vmt = torch.from_numpy(esc_x), torch.from_numpy(esc_vm)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        seed_oof = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)

        for fold in range(5):
            tr_recs = [r for r in xc_recs if int(r["development_fold"]) != fold] + esc_tr
            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            va_recs = [xc_recs[i] for i in va_idx]

            tr_x, tr_vm, tr_y, tr_m, tr_tl = _pack(tr_recs)
            va_x, va_vm, va_y, va_m, _ = _pack(va_recs)

            pos = (tr_y * tr_m).sum(axis=0)
            neg = ((1.0 - tr_y) * tr_m).sum(axis=0)
            pos_w = torch.tensor(np.clip(neg / np.maximum(pos, 1.0), 1.0, 12.0), dtype=torch.float32, device=device)

            model = build_dscnn_student(
                n_mels=n_mels, num_targets=len(TARGETS), width=48, num_blocks=3, pooling_mode="mean", dropout=0.15
            ).to(device)
            if param_count == 0:
                param_count = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            best_ap = -1.0
            best_sd = None
            best_va_probs = None
            va_xt = torch.from_numpy(va_x).to(device)
            va_vmt = torch.from_numpy(va_vm).to(device)

            for _ep in range(epochs):
                model.train()
                perm = rng.permutation(len(tr_recs))
                for start in range(0, len(perm), batch_size):
                    bi = perm[start : start + batch_size]
                    xb = torch.from_numpy(tr_x[bi]).to(device)
                    vmb = torch.from_numpy(tr_vm[bi]).to(device)
                    yb = torch.from_numpy(tr_y[bi]).to(device)
                    mb = torch.from_numpy(tr_m[bi]).to(device)
                    logits, _ = model(xb, valid_mask=vmb)
                    bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pos_w, reduction="none")
                    loss_sup = (bce * mb).sum() / mb.sum().clamp_min(1.0)
                    if use_kd and teacher_logits is not None:
                        tlb = torch.from_numpy(tr_tl[bi]).to(device)
                        soft_t = torch.sigmoid(tlb / kd_temp)
                        kd_bce = F.binary_cross_entropy_with_logits(logits / kd_temp, soft_t, reduction="none") * (kd_temp ** 2)
                        loss_kd = (kd_bce * mb).sum() / mb.sum().clamp_min(1.0)
                        loss = (1.0 - kd_weight) * loss_sup + kd_weight * loss_kd
                    else:
                        loss = loss_sup
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.no_grad():
                    vp = torch.sigmoid(model(va_xt, valid_mask=va_vmt)[0]).cpu().numpy()
                from sklearn.metrics import average_precision_score
                f_aps = [
                    float(average_precision_score(va_y[:, c], vp[:, c]))
                    for c in range(len(TARGETS)) if len(np.unique(va_y[:, c])) > 1
                ]
                mean_ap = float(np.mean(f_aps)) if f_aps else 0.0
                if mean_ap > best_ap:
                    best_ap = mean_ap
                    best_va_probs = vp
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            assert best_sd is not None and best_va_probs is not None
            seed_oof[va_idx] = best_va_probs
            model.load_state_dict(best_sd)
            model.eval()
            with torch.no_grad():
                rw_p = np.concatenate([
                    torch.sigmoid(model(rw_xt[s : s + 64].to(device), valid_mask=rw_vmt[s : s + 64].to(device))[0]).cpu().numpy()
                    for s in range(0, len(rw_ev), 64)
                ], axis=0)
                esc_p = np.concatenate([
                    torch.sigmoid(model(esc_xt[s : s + 64].to(device), valid_mask=esc_vmt[s : s + 64].to(device))[0]).cpu().numpy()
                    for s in range(0, len(esc_ev), 64)
                ], axis=0)
            rw_probs_acc += rw_p / (len(seeds) * 5)
            esc_probs_acc += esc_p / (len(seeds) * 5)

            if seed == seeds[0]:
                ck_p = exp_dir / f"model_s{seed}_f{fold}.pt"
                torch.save({"model_state_dict": best_sd, "metadata": {
                    "experiment_id": exp_id,
                    "sample_rate_hz": fcfg.sample_rate_hz,
                    "n_mels": n_mels,
                    "n_frames": n_frames,
                    "preprocessing_fingerprint": fcfg.fingerprint(),
                    "held_out_fold": fold,
                    "seed": seed,
                    "use_kd": use_kd,
                }}, str(ck_p))
                ckpt_hashes[ck_p.name] = sha256_file(ck_p)
                best_model_bytes = max(best_model_bytes, ck_p.stat().st_size)

        xc_oof_probs += seed_oof / len(seeds)

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    metrics = _eval_binary_metrics(xc_y, xc_oof_probs)
    thr = metrics["thresholds_xc_oof"]

    # Rwandan cross-source recall at XC-only thresholds
    rw_rec: dict[str, dict[str, float]] = {}
    for ci, name in enumerate(TARGETS):
        mask = (rw_y[:, ci] == 1.0) & (rw_m[:, ci] > 0.0)
        rw_rec[name] = {
            "all": round(float((rw_probs_acc[mask, ci] >= thr[name]).mean()), 5) if mask.any() else 0.0,
        }

    # Held-out ESC-50 FPR & FP/hr (folds 4 & 5, untouched during training)
    esc_hours = sum(r["decoded_duration_s"] for r in esc_ev) / 3600.0
    esc_eval: dict[str, Any] = {}
    for ci, name in enumerate(TARGETS):
        fp = int((esc_probs_acc[:, ci] >= thr[name]).sum())
        esc_eval[name] = {
            "n": len(esc_ev),
            "fp": fp,
            "fpr": round(fp / max(1, len(esc_ev)), 5),
            "fp_per_hour": round(fp / max(1e-6, esc_hours), 2),
        }

    oof_df = pd.DataFrame({
        "instance_id": [r["instance_id"] for r in xc_recs],
        "development_fold": [int(r["development_fold"]) for r in xc_recs],
        **{f"y_{t}": xc_y[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_{t}": xc_oof_probs[:, i] for i, t in enumerate(TARGETS)},
    })
    oof_p = exp_dir / "xc_oof_predictions.parquet"
    oof_df.to_parquet(oof_p, index=False)

    summary = {
        "experiment_id": exp_id,
        "sample_rate_hz": fcfg.sample_rate_hz,
        "f_max_hz": fcfg.f_max_hz,
        "input_shape_hw": [n_mels, n_frames],
        "preprocessing_fingerprint": fcfg.fingerprint(),
        "use_kd": use_kd,
        "kd_weight": kd_weight if use_kd else 0.0,
        "kd_temperature": kd_temp if use_kd else 0.0,
        "seeds": list(seeds),
        "epochs": epochs,
        "param_count": param_count,
        "fp32_checkpoint_bytes": best_model_bytes,
        "checkpoint_hashes": ckpt_hashes,
        "oof_sha256": sha256_file(oof_p),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        **metrics,
        "rw_recall_at_xc_thr": rw_rec,
        "esc50_heldout_eval": esc_eval,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(
        f"[DONE] {exp_id}: Macro-AP={summary['within_xc_macro_ap']:.5f} "
        f"Macro-F1={summary['within_xc_macro_f1']:.5f} "
        f"Q_RW={rw_rec['red_billed_quelea']['all']:.4f} "
        f"ESC50_FP=({esc_eval['red_billed_quelea']['fp']},{esc_eval['village_weaver']['fp']},{esc_eval['common_bulbul']['fp']}) "
        f"elapsed={summary['elapsed_seconds']}s",
        flush=True,
    )
    return summary


def main() -> None:
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v230_student"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v230_student_results.tar.gz"))
    args = parser.parse_args()

    auth, hw = verify_authorization()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {device}", flush=True)

    rel_root = discover_release(args.input_root, auth["dataset_manifest_sha256"])
    teacher_ckpts = discover_teacher_checkpoints(args.input_root, auth["authorized_teacher"]["checkpoint_hashes"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 6: Write verified teacher freeze (development CV only)
    freeze = {
        "phase": "phase_6_teacher_selection",
        "teacher_experiment_id": auth["authorized_teacher"]["experiment_id"],
        "precision": "FP32",
        "selection_basis": "development_cv_only",
        "within_xc_macro_ap_dev": auth["authorized_teacher"]["within_xc_macro_ap_dev"],
        "within_xc_macro_f1_dev": auth["authorized_teacher"]["within_xc_macro_f1_dev"],
        "checkpoint_hashes": {cp.name: sha for _, (cp, sha) in sorted(teacher_ckpts.items())},
        "locked_test_used": False,
    }
    (args.output_dir / "phase6_teacher_freeze.json").write_text(json.dumps(freeze, indent=2) + "\n", encoding="utf8")

    records, esc_tr, esc_ev = build_dev_records(rel_root, auth["dataset_manifest_sha256"])
    print(f"Loaded {len(records)} dev records (esc_train={len(esc_tr)}, esc_eval={len(esc_ev)}, locked_test=0).", flush=True)

    # Phase 7: Leak-safe nested OOF teacher logits
    teacher_logits, _ = run_phase7_nested_teacher_oof(rel_root, records, teacher_ckpts, args.output_dir, device)

    # Phase 8: 2x2 benchmark (16 kHz vs 32 kHz x direct vs distilled)
    cand = hw["model_input_benchmark"]["candidates"]
    pp_common = {k: v for k, v in hw["model_input_benchmark"].items() if k != "candidates"}
    dist = hw["distillation"]
    seeds = tuple(int(s) for s in dist["seeds"])
    epochs = int(dist["epochs"])

    summaries: list[dict[str, Any]] = []
    for sr_key, sr_label in (("sr_16000", "16k"), ("sr_32000", "32k")):
        pp = {**pp_common, **cand[sr_key]}
        fcfg, win_s = build_validated_feature_config(pp)
        print(f"Extracting {sr_label} ei_mfe features (f_max={fcfg.f_max_hz} Hz, fp={fcfg.fingerprint()})...", flush=True)
        feats = _cache_student_features(rel_root, records, fcfg, win_s=win_s, max_windows=4)
        for use_kd, tag in ((False, "direct"), (True, "distilled")):
            exp_id = f"EXP-S_{sr_label}_{tag}"
            s = _run_student_cv(
                exp_id, records, feats, teacher_logits if use_kd else None, fcfg, args.output_dir, device,
                use_kd=use_kd, kd_weight=float(dist["kd_weight"]), kd_temp=float(dist["kd_temperature"]),
                seeds=seeds, epochs=epochs, lr=float(dist["learning_rate"]), weight_decay=float(dist["weight_decay"]),
                batch_size=int(dist["batch_size"]),
            )
            summaries.append(s)

    leaderboard = sorted(summaries, key=lambda s: s["within_xc_macro_ap"], reverse=True)
    lb_path = args.output_dir / "student_leaderboard.json"
    lb_path.write_text(json.dumps(leaderboard, indent=2) + "\n", encoding="utf8")

    # Export compact archive (no audio, no .git, no feature cache).
    with tarfile.open(args.export_archive, "w:gz") as tf:
        tf.add(args.output_dir, arcname="biocase_v230_student")
    arch_sha = sha256_file(args.export_archive)
    print(f"Exported archive: {args.export_archive} ({args.export_archive.stat().st_size:,} bytes, sha256={arch_sha})", flush=True)
    print("=== v2.3.0 STUDENT LEADERBOARD ===")
    for s in leaderboard:
        print(f"{s['experiment_id']:24s} AP={s['within_xc_macro_ap']:.5f} F1={s['within_xc_macro_f1']:.5f} params={s['param_count']:,}")


if __name__ == "__main__":
    main()
