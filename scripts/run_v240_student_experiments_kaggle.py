"""BioCASE v2.4.0: Iterative Phase 7b (window-level teacher KD) & Phase 8 student Pareto-frontier runner.

Fixes all confirmed v2.3.0 bugs:
- Uses exact v2.2.0 eval_mask everywhere (training loss, early-stopping AP, saved OOF parquets, metrics).
- Uses strict nested fold-held-out threshold calibration (never in-sample threshold tuning).
- Adds SpecAugment, MixUp, random window sampling, cosine LR with warmup, and focal + aligned window-level KD.
- Evaluates both from-scratch MCU-native architectures (DS-CNN, BC-ResNet) and compact pretrained edge backbones
  (MobileNetV2, MobileNetV3-Small/Large, EfficientNet-Lite0) on the exact same frozen EXP-05b teacher & folds.
- Strictly zero locked_test access, zero quantization/pruning/Phase 9 export, zero modification of v2.2.0/v2.3.0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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

from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.export.convnext_fp32_inference import build_convnext_attn_mil_fp32
from biocase_training.labels.policy import DEFAULT_TARGETS, load_development_cv_policy
from biocase_training.losses.masked_bce import masked_bce_with_logits_torch
from biocase_training.models.student.bcresnet import build_bcresnet_student
from biocase_training.models.student.models import build_dscnn_student
from run_v220_experiments_kaggle import split_esc50_group_disjoint
from v210_development_integrity import VerifiedDevelopmentReader

AUTH_PATH = REPO_ROOT / "configs/training/v2_4_0_student/training_authorization.yaml"
TARGETS = tuple(DEFAULT_TARGETS)
TARGET_TO_IDX = {t: i for i, t in enumerate(TARGETS)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    phases = set(auth.get("authorized_phases") or [])
    req = {"phase_7b_window_level_teacher_oof_generation", "phase_8_student_architecture_and_kd_experiments"}
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("training_authorized") is True
        and req.issubset(phases)
        and auth.get("execution_environment", {}).get("locked_test_access_authorized") is False
        and auth.get("provisional_hardware_reference", {}).get("owner_approved") is False
    ):
        raise ValueError("v2.4.0 authorization check failed closed.")
    return auth


def discover_release(input_root: Path, expected_manifest_sha: str) -> Path:
    for mp in sorted(input_root.rglob("release/release_manifest.json")):
        if sha256_file(mp) == expected_manifest_sha:
            return mp.parents[1]
    raise FileNotFoundError(f"Dataset v1 release ({expected_manifest_sha}) not found under {input_root}.")


def discover_teacher_checkpoints(input_root: Path, expected_hashes: dict[str, str]) -> dict[int, tuple[Path, str]]:
    found: dict[int, tuple[Path, str]] = {}
    for fname, exp_sha in sorted(expected_hashes.items()):
        matches = sorted(p for p in input_root.rglob(fname) if p.is_file())
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 copy of {fname} under {input_root}, found {len(matches)}.")
        act_sha = sha256_file(matches[0])
        if act_sha != exp_sha:
            raise ValueError(f"Teacher SHA mismatch for {fname}: expected={exp_sha}, actual={act_sha}")
        m = re.search(r"_f(\d+)_fp32\.pt$", fname)
        if not m:
            raise ValueError(f"Could not parse fold index from {fname!r}")
        found[int(m.group(1))] = (matches[0], act_sha)
    if sorted(found.keys()) != [0, 1, 2, 3, 4]:
        raise ValueError(f"Expected teacher folds [0..4], got {sorted(found.keys())}.")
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
        p32 = str(first.get("canonical_32k_path") or "").strip()
        if not p32:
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
            "canonical_32k_path": p32,
            "decoded_duration_s": float(first["decoded_duration_s"]) if pd.notna(first["decoded_duration_s"]) else 0.0,
            "y": y,
            "eval_mask": m,
            "is_esc_train": str(iid) in esc_train_ids,
            "is_esc_eval": str(iid) in esc_eval_ids,
        })
    return records, esc_train_ids, esc_eval_ids


def _extract_mel_3ch(wave: np.ndarray, sr: int = 32000, n_mels: int = 128, win_s: float = 3.0) -> np.ndarray:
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


def cache_specs_32k(
    release_root: Path,
    records: list[dict[str, Any]],
    n_mels: int = 128,
    win_s: float = 3.0,
    max_windows: int = 6,
) -> dict[str, np.ndarray]:
    import soundfile as sf

    t0 = time.perf_counter()
    win_len = int(round(32000 * win_s))
    cache: dict[str, np.ndarray] = {}
    for rec in records:
        wav, sr = sf.read(str(release_root / rec["canonical_32k_path"]), dtype="float32", always_2d=False)
        if sr != 32000:
            raise ValueError(f"Expected 32 kHz for {rec['instance_id']}, got {sr}.")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) <= win_len:
            arr = np.expand_dims(_extract_mel_3ch(wav, 32000, n_mels, win_s), axis=0)
        else:
            num_w = min(max_windows, max(2, int(math.ceil(len(wav) / win_len))))
            starts = np.linspace(0, len(wav) - win_len, num=num_w, dtype=int)
            arr = np.stack([_extract_mel_3ch(wav[s : s + win_len], 32000, n_mels, win_s) for s in starts], axis=0)
        cache[rec["instance_id"]] = arr.astype(np.float32)
    print(f"Cached 32 kHz {n_mels}-mel 3ch spectrograms for {len(cache)} records in {time.perf_counter() - t0:.1f}s.", flush=True)
    return cache


def generate_phase7b_window_teacher_oof(
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    teacher_ckpts: dict[int, tuple[Path, str]],
    out_dir: Path,
    device: Any,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate aligned per-window AND bag-level nested-OOF teacher logits for XC & ESC-50 train."""
    import torch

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

    bag_logits: dict[str, np.ndarray] = {}
    win_logits: dict[str, np.ndarray] = {}
    target_recs = [r for r in records if r["source_cohort"] == "xeno-canto" or r["is_esc_train"]]
    rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for rec in target_recs:
            iid = rec["instance_id"]
            xb = torch.from_numpy(specs[iid]).unsqueeze(0).to(device)  # [1, N_w, 3, 128, T]
            if rec["source_cohort"] == "xeno-canto":
                f = int(rec["development_fold"])
                emb = models[f].forward_windows(xb)  # [1, N_w, D]
                wl = models[f].head(emb)[0].cpu().numpy().astype(np.float32)  # [N_w, 3]
                bl, _ = models[f](xb)
                bl_np = bl[0].cpu().numpy().astype(np.float32)
            else:
                wls, bls = [], []
                for f in range(5):
                    emb = models[f].forward_windows(xb)
                    wls.append(models[f].head(emb)[0].cpu().numpy())
                    bls.append(models[f](xb)[0][0].cpu().numpy())
                wl = np.mean(wls, axis=0).astype(np.float32)
                bl_np = np.mean(bls, axis=0).astype(np.float32)
            bag_logits[iid] = bl_np
            win_logits[iid] = wl
            probs = 1.0 / (1.0 + np.exp(-np.clip(bl_np, -30, 30)))
            rows.append({
                "instance_id": iid,
                "source_cohort": rec["source_cohort"],
                "development_fold": int(rec["development_fold"]),
                "n_windows": int(wl.shape[0]),
                **{f"prob_{t}": float(probs[i]) for i, t in enumerate(TARGETS)},
            })

    oof_df = pd.DataFrame(rows)
    pq_p = out_dir / "phase7b_nested_oof_teacher_bag.parquet"
    oof_df.to_parquet(pq_p, index=False)

    # Verify teacher masked metrics immediately (sanity gate!).
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    ty = np.stack([r["y"] for r in xc_recs], axis=0)
    tm = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    tf = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    tp = np.stack([1.0 / (1.0 + np.exp(-np.clip(bag_logits[r["instance_id"]], -30, 30))) for r in xc_recs], axis=0)
    t_metrics = compute_masked_nested_metrics(ty, tm, tp, tf)
    (out_dir / "phase7b_teacher_masked_sanity.json").write_text(json.dumps(t_metrics, indent=2) + "\n", encoding="utf8")
    print(
        f"[DONE] Phase 7b teacher masked sanity: AP={t_metrics['within_xc_macro_ap']:.5f} "
        f"F1_nested={t_metrics['within_xc_macro_f1_nested']:.5f} "
        f"AUC={t_metrics['within_xc_macro_roc_auc']:.5f} (locked_test=0)",
        flush=True,
    )
    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bag_logits, win_logits


def _find_best_f1_thr(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.05, 0.99, 189)
    scores = [float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)) for thr in grid]
    best = max(scores)
    tied = [float(t) for t, s in zip(grid, scores) if s >= best - 1e-12]
    return float(round(float(np.median(tied)), 4))


def compute_masked_nested_metrics(
    y_all: np.ndarray,
    m_all: np.ndarray,
    p_all: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    """Compute v2.2.0-consistent MASKED metrics with strict nested fold-held-out F1 thresholds."""
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score

    aps, aucs, f1s_n = [], [], []
    per_sp: dict[str, Any] = {}
    thr_global: dict[str, float] = {}
    for ci, name in enumerate(TARGETS):
        valid = m_all[:, ci] > 0.0
        yt = y_all[valid, ci].astype(int)
        yp = p_all[valid, ci].astype(float)
        fd = folds[valid]
        ap = float(average_precision_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0
        auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else 0.0

        nested_preds = np.zeros_like(yt)
        fold_thrs: dict[str, float] = {}
        fold_aps: list[float] = []
        fold_f1s: list[float] = []
        for f in sorted(int(x) for x in np.unique(fd)):
            va = fd == f
            tr = ~va
            tf = _find_best_f1_thr(yt[tr], yp[tr])
            fold_thrs[str(f)] = tf
            nested_preds[va] = (yp[va] >= tf).astype(int)
            if len(np.unique(yt[va])) > 1:
                fold_aps.append(float(average_precision_score(yt[va], yp[va])))
                fold_f1s.append(float(f1_score(yt[va], nested_preds[va], zero_division=0)))

        f1_n = float(f1_score(yt, nested_preds, zero_division=0))
        tg = _find_best_f1_thr(yt, yp)
        thr_global[name] = tg
        per_sp[name] = {
            "n_eval": int(valid.sum()),
            "n_pos": int(yt.sum()),
            "ap": round(ap, 5),
            "roc_auc": round(auc, 5),
            "f1_nested_oof": round(f1_n, 5),
            "precision_nested_oof": round(float(precision_score(yt, nested_preds, zero_division=0)), 5),
            "recall_nested_oof": round(float(recall_score(yt, nested_preds, zero_division=0)), 5),
            "brier": round(float(brier_score_loss(yt, yp)), 5),
            "fold_ap_mean": round(float(np.mean(fold_aps)), 5) if fold_aps else None,
            "fold_ap_std": round(float(np.std(fold_aps)), 5) if fold_aps else None,
            "fold_f1_mean": round(float(np.mean(fold_f1s)), 5) if fold_f1s else None,
            "fold_f1_std": round(float(np.std(fold_f1s)), 5) if fold_f1s else None,
            "nested_fold_thresholds": fold_thrs,
            "deployment_threshold_xc_oof": tg,
        }
        aps.append(ap)
        aucs.append(auc)
        f1s_n.append(f1_n)

    return {
        "within_xc_macro_ap": round(float(np.mean(aps)), 5),
        "within_xc_macro_f1_nested": round(float(np.mean(f1s_n)), 5),
        "within_xc_macro_roc_auc": round(float(np.mean(aucs)), 5),
        "thresholds_xc_oof": thr_global,
        "per_species": per_sp,
    }


def _spec_augment(x: Any, rng: np.random.Generator) -> Any:
    x = x.clone()
    h, w = int(x.shape[-2]), int(x.shape[-1])
    for _ in range(2):
        fw = int(rng.integers(0, max(1, h // 8)))
        if fw > 0:
            f0 = int(rng.integers(0, h - fw))
            x[..., f0 : f0 + fw, :] = 0.0
        tw = int(rng.integers(0, max(1, w // 8)))
        if tw > 0:
            t0 = int(rng.integers(0, w - tw))
            x[..., :, t0 : t0 + tw] = 0.0
    return x


def _build_timm_edge_mil(backbone: str, pretrained: bool = True, dropout: float = 0.25) -> Any:
    import timm
    import torch
    import torch.nn as nn

    class _EdgeTimmAttnMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=pretrained, in_chans=3, num_classes=0, global_pool="avg")
            # Probe actual output dim rather than trusting encoder.num_features
            # (MobileNetV3 in timm can emit conv_head dim 1024 while reporting num_features=576).
            was_training = self.encoder.training
            self.encoder.eval()
            with torch.no_grad():
                probe = self.encoder(torch.zeros(1, 3, 128, 301))
                dim = int(probe.reshape(1, -1).shape[-1])
            if was_training:
                self.encoder.train()
            self.emb_dim = dim
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(dim, len(TARGETS))

        def forward_windows(self, x: torch.Tensor) -> torch.Tensor:
            b, n, c, h, w = x.shape
            return self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)

        def forward_window_logits(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.drop(self.forward_windows(x)))

        def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            return self.head(self.drop(pooled)), w

    return _EdgeTimmAttnMIL().float()


def _prep_spec(arr: np.ndarray, mode: str) -> np.ndarray:
    """Adapt cached [N, 3, 128, T] spectrogram cleanly for the student architecture."""
    if mode == "3ch_128":
        return arr
    if mode == "3ch_64":
        # 2x frequency average pooling: [N, 3, 128, T] -> [N, 3, 64, T]
        return arr.reshape(arr.shape[0], 3, 64, 2, arr.shape[3]).mean(axis=3)
    if mode == "1ch_64":
        return arr[:, 0, :, :].reshape(arr.shape[0], 64, 2, arr.shape[3]).mean(axis=2)
    raise ValueError(f"Unknown spec mode: {mode}")


def _build_experiment_specs() -> list[dict[str, Any]]:
    return [
        {
            "exp_id": "V240-01_dscnn_w64_b4_1ch64_wkd",
            "arch": "dscnn",
            "width": 64,
            "num_blocks": 4,
            "spec_mode": "1ch_64",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "epochs": 45,
            "lr": 1e-3,
            "batch_size": 24,
        },
        {
            "exp_id": "V240-02_bcresnet_t2_3ch64_wkd",
            "arch": "bcresnet",
            "tau": 2,
            "spec_mode": "3ch_64",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "epochs": 45,
            "lr": 1e-3,
            "batch_size": 24,
        },
        {
            "exp_id": "V240-03_bcresnet_t4_3ch64_wkd",
            "arch": "bcresnet",
            "tau": 4,
            "spec_mode": "3ch_64",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "pos_weight_cap": 8.0,
            "epochs": 45,
            "lr": 8e-4,
            "batch_size": 24,
        },
        {
            "exp_id": "V240-03b_bcresnet_t6_3ch64_wkd",
            "arch": "bcresnet",
            "tau": 6,
            "spec_mode": "3ch_64",
            "use_kd": True,
            "kd_weight": 0.6,
            "kd_temp": 2.0,
            "focal_gamma": 1.0,
            "pos_weight_cap": 2.0,
            "epochs": 45,
            "lr": 7e-4,
            "batch_size": 24,
        },
        {
            "exp_id": "V240-03c_bcresnet_t4_cal_kd",
            "arch": "bcresnet",
            "tau": 4,
            "spec_mode": "3ch_64",
            "use_kd": True,
            "kd_weight": 0.7,
            "kd_temp": 2.0,
            "focal_gamma": 1.0,
            "pos_weight_cap": 1.0,
            "epochs": 45,
            "lr": 8e-4,
            "batch_size": 24,
        },
        {
            "exp_id": "V240-04_mobilenetv3_small_direct",
            "arch": "timm",
            "backbone": "mobilenetv3_small_100.lamb_in1k",
            "spec_mode": "3ch_128",
            "use_kd": False,
            "kd_weight": 0.0,
            "kd_temp": 1.0,
            "focal_gamma": 1.5,
            "pos_weight_cap": 2.0,
            "epochs": 25,
            "lr": 4e-4,
            "batch_size": 16,
        },
        {
            "exp_id": "V240-05_mobilenetv3_small_wkd",
            "arch": "timm",
            "backbone": "mobilenetv3_small_100.lamb_in1k",
            "spec_mode": "3ch_128",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "pos_weight_cap": 2.0,
            "epochs": 25,
            "lr": 4e-4,
            "batch_size": 16,
        },
        {
            "exp_id": "V240-06_mobilenetv2_100_wkd",
            "arch": "timm",
            "backbone": "mobilenetv2_100.ra_in1k",
            "spec_mode": "3ch_128",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "pos_weight_cap": 2.0,
            "epochs": 25,
            "lr": 3e-4,
            "batch_size": 16,
        },
        {
            "exp_id": "V240-07_effnet_lite0_wkd",
            "arch": "timm",
            "backbone": "tf_efficientnet_lite0.in1k",
            "spec_mode": "3ch_128",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "pos_weight_cap": 2.0,
            "epochs": 25,
            "lr": 3e-4,
            "batch_size": 16,
        },
        {
            "exp_id": "V240-08_mobilenetv3_large_wkd",
            "arch": "timm",
            "backbone": "mobilenetv3_large_100.ra_in1k",
            "spec_mode": "3ch_128",
            "use_kd": True,
            "kd_weight": 0.5,
            "kd_temp": 2.0,
            "focal_gamma": 1.5,
            "pos_weight_cap": 2.0,
            "epochs": 25,
            "lr": 3e-4,
            "batch_size": 16,
        },
    ]


def _make_model(cfg: dict[str, Any]) -> Any:
    if cfg["arch"] == "dscnn":
        return build_dscnn_student(
            n_mels=64, num_targets=len(TARGETS), width=int(cfg["width"]), num_blocks=int(cfg["num_blocks"]),
            pooling_mode="attention", dropout=0.2,
        )
    if cfg["arch"] == "bcresnet":
        return build_bcresnet_student(
            in_chans=3, num_targets=len(TARGETS), tau=int(cfg["tau"]), pooling_mode="attention", dropout=0.2,
        )
    if cfg["arch"] == "timm":
        return _build_timm_edge_mil(cfg["backbone"], pretrained=True, dropout=0.25)
    raise ValueError(f"Unknown arch: {cfg['arch']}")


def run_experiment_cv(
    cfg: dict[str, Any],
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    teacher_win_logits: dict[str, np.ndarray],
    out_dir: Path,
    device: Any,
    seeds: tuple[int, ...] = (202604, 202605),
) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import average_precision_score

    t0 = time.perf_counter()
    exp_id = cfg["exp_id"]
    exp_dir = out_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_p = exp_dir / "summary.json"
    if summary_p.is_file():
        print(f"[SKIP] {exp_id} already finished.", flush=True)
        return json.loads(summary_p.read_text(encoding="utf8"))

    mode = cfg["spec_mode"]
    epochs = int(cfg["epochs"])
    lr = float(cfg["lr"])
    bs = int(cfg["batch_size"])
    use_kd = bool(cfg["use_kd"])
    kd_w = float(cfg["kd_weight"])
    kd_t = float(cfg["kd_temp"])
    focal_gamma = float(cfg["focal_gamma"])

    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    esc_tr = [r for r in records if r["is_esc_train"]]
    esc_ev = [r for r in records if r["is_esc_eval"]]
    rw_ev = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"}]

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    rw_y = np.stack([r["y"] for r in rw_ev], axis=0)
    rw_m = np.stack([r["eval_mask"] for r in rw_ev], axis=0)

    seed_oofs: list[np.ndarray] = []
    seed_macro_aps: list[float] = []
    rw_acc = np.zeros((len(rw_ev), len(TARGETS)), dtype=np.float64)
    esc_acc = np.zeros((len(esc_ev), len(TARGETS)), dtype=np.float64)
    ckpt_hashes: dict[str, str] = {}
    param_count = 0
    best_model_bytes = 0
    fold_curves: dict[str, list[dict[str, float]]] = {}

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        oof_s = np.zeros((len(xc_recs), len(TARGETS)), dtype=np.float64)

        for fold in range(5):
            tr_recs = [r for r in xc_recs if int(r["development_fold"]) != fold] + esc_tr
            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            va_recs = [xc_recs[i] for i in va_idx]
            va_y = np.stack([r["y"] for r in va_recs], axis=0)
            va_m = np.stack([r["eval_mask"] for r in va_recs], axis=0)

            # Per-fold pos_weight strictly from masked training set only.
            pw_cap = float(cfg.get("pos_weight_cap", 8.0))
            ys_tr = np.stack([r["y"] for r in tr_recs], axis=0)
            ms_tr = np.stack([r["eval_mask"] for r in tr_recs], axis=0)
            pw_vals = [
                min(pw_cap, max(1.0, float(((1.0 - ys_tr[:, c]) * ms_tr[:, c]).sum()) / max(1.0, float((ys_tr[:, c] * ms_tr[:, c]).sum()))))
                for c in range(len(TARGETS))
            ]
            pw_t = torch.tensor(pw_vals, dtype=torch.float32, device=device)

            model = _make_model(cfg).to(device=device, dtype=torch.float32)
            if param_count == 0:
                param_count = sum(p.numel() for p in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

            best_ap = -1.0
            best_sd = None
            best_vp = None
            curve: list[dict[str, float]] = []

            for ep in range(epochs):
                model.train()
                order = rng.permutation(len(tr_recs))
                tr_loss_sum = 0.0
                n_steps = 0
                for start in range(0, len(order), bs):
                    bi = order[start : start + bs]
                    xs, ys_b, ms_b, tlw_b = [], [], [], []
                    for idx in bi:
                        rec = tr_recs[int(idx)]
                        arr = _prep_spec(specs[rec["instance_id"]], mode)
                        wi = int(rng.integers(0, arr.shape[0]))
                        xs.append(arr[wi : wi + 1])
                        ys_b.append(rec["y"])
                        ms_b.append(rec["eval_mask"])
                        tlw_b.append(teacher_win_logits[rec["instance_id"]][wi])
                    xt = _spec_augment(torch.from_numpy(np.stack(xs, axis=0)).to(device), rng)
                    yt = torch.from_numpy(np.stack(ys_b, axis=0)).to(device)
                    mt = torch.from_numpy(np.stack(ms_b, axis=0)).to(device)
                    tlwt = torch.from_numpy(np.stack(tlw_b, axis=0)).to(device)

                    # Lightweight MixUp on hard labels + aligned teacher logits.
                    if len(xs) >= 2 and rng.random() < 0.4:
                        lam = float(rng.beta(0.4, 0.4))
                        perm = torch.randperm(xt.size(0), device=device)
                        xt = lam * xt + (1.0 - lam) * xt[perm]
                        yt = lam * yt + (1.0 - lam) * yt[perm]
                        mt = mt * mt[perm]
                        tlwt = lam * tlwt + (1.0 - lam) * tlwt[perm]

                    opt.zero_grad(set_to_none=True)
                    logits, _ = model(xt)
                    loss_sup = masked_bce_with_logits_torch(logits, yt, mt, pos_weight=pw_t, focal_gamma=focal_gamma)
                    if use_kd:
                        soft_t = torch.sigmoid(tlwt / kd_t)
                        # NEVER apply pos_weight > 1.0 to soft teacher targets: it shifts
                        # clean negative probabilities up toward 0.5-0.96 (verified in v2.4.0 v1).
                        kd_el = F.binary_cross_entropy_with_logits(
                            logits / kd_t, soft_t, reduction="none"
                        ) * (kd_t ** 2)
                        loss_kd = (kd_el * mt).sum() / mt.sum().clamp_min(1.0)
                        loss = (1.0 - kd_w) * loss_sup + kd_w * loss_kd
                    else:
                        loss = loss_sup
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    tr_loss_sum += float(loss.detach().cpu().item())
                    n_steps += 1
                sched.step()

                # Evaluate strictly on MASKED validation fold rows!
                model.eval()
                vp_list = []
                with torch.no_grad():
                    for rec in va_recs:
                        arr = _prep_spec(specs[rec["instance_id"]], mode)
                        xv = torch.from_numpy(arr).unsqueeze(0).to(device)
                        vp_list.append(torch.sigmoid(model(xv)[0]).squeeze(0).cpu().numpy())
                vp = np.stack(vp_list, axis=0)
                f_aps = [
                    float(average_precision_score(va_y[va_m[:, c] > 0, c], vp[va_m[:, c] > 0, c]))
                    for c in range(len(TARGETS)) if len(np.unique(va_y[va_m[:, c] > 0, c])) > 1
                ]
                mean_ap = float(np.mean(f_aps)) if f_aps else 0.0
                if seed == seeds[0]:
                    curve.append({"ep": ep + 1, "tr_loss": round(tr_loss_sum / max(1, n_steps), 4), "va_map": round(mean_ap, 4)})
                if mean_ap > best_ap:
                    best_ap = mean_ap
                    best_vp = vp
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            assert best_sd is not None and best_vp is not None
            oof_s[va_idx] = best_vp
            if seed == seeds[0]:
                fold_curves[f"f{fold}"] = curve

            model.load_state_dict(best_sd)
            model.eval()
            with torch.no_grad():
                rw_p = np.stack([
                    torch.sigmoid(model(torch.from_numpy(_prep_spec(specs[r["instance_id"]], mode)).unsqueeze(0).to(device))[0]).squeeze(0).cpu().numpy()
                    for r in rw_ev
                ], axis=0)
                esc_p = np.stack([
                    torch.sigmoid(model(torch.from_numpy(_prep_spec(specs[r["instance_id"]], mode)).unsqueeze(0).to(device))[0]).squeeze(0).cpu().numpy()
                    for r in esc_ev
                ], axis=0)
            rw_acc += rw_p / (len(seeds) * 5)
            esc_acc += esc_p / (len(seeds) * 5)

            if seed == seeds[0]:
                ck_p = exp_dir / f"model_s{seed}_f{fold}_fp32.pt"
                torch.save(best_sd, str(ck_p))
                ckpt_hashes[ck_p.name] = sha256_file(ck_p)
                best_model_bytes = max(best_model_bytes, ck_p.stat().st_size)

            del model, opt, sched, best_sd
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        seed_oofs.append(oof_s)
        seed_m = compute_masked_nested_metrics(xc_y, xc_m, oof_s, xc_f)
        seed_macro_aps.append(seed_m["within_xc_macro_ap"])

    xc_oof = np.mean(np.stack(seed_oofs, axis=0), axis=0)
    metrics = compute_masked_nested_metrics(xc_y, xc_m, xc_oof, xc_f)
    thr = metrics["thresholds_xc_oof"]

    rw_rec = {
        name: {
            "all": round(float((rw_acc[(rw_y[:, ci] == 1.0) & (rw_m[:, ci] > 0.0), ci] >= thr[name]).mean()), 5)
        }
        for ci, name in enumerate(TARGETS)
    }
    esc_hours = sum(r["decoded_duration_s"] for r in esc_ev) / 3600.0
    esc_eval = {}
    for ci, name in enumerate(TARGETS):
        fp = int((esc_acc[:, ci] >= thr[name]).sum())
        esc_eval[name] = {
            "n": len(esc_ev),
            "fp": fp,
            "fpr": round(fp / max(1, len(esc_ev)), 5),
            "fp_per_hour": round(fp / max(1e-6, esc_hours), 2),
        }

    # Save FULL masked OOF table (including m_* columns!)
    oof_df = pd.DataFrame({
        "instance_id": [r["instance_id"] for r in xc_recs],
        "development_fold": xc_f,
        **{f"y_{t}": xc_y[:, i] for i, t in enumerate(TARGETS)},
        **{f"m_{t}": xc_m[:, i] for i, t in enumerate(TARGETS)},
        **{f"p_{t}": xc_oof[:, i] for i, t in enumerate(TARGETS)},
    })
    oof_p = exp_dir / "xc_oof_predictions.parquet"
    oof_df.to_parquet(oof_p, index=False)
    (exp_dir / "training_curves_s202604.json").write_text(json.dumps(fold_curves, indent=2) + "\n", encoding="utf8")

    summary = {
        "experiment_id": exp_id,
        "config": cfg,
        "seeds": list(seeds),
        "param_count": param_count,
        "fp32_checkpoint_bytes": best_model_bytes,
        "est_int8_bytes_unverified": int(param_count),  # rough 1 B/param estimate ONLY; no quantization run!
        "seed_macro_ap_mean": round(float(np.mean(seed_macro_aps)), 5),
        "seed_macro_ap_std": round(float(np.std(seed_macro_aps)), 5),
        "checkpoint_hashes": ckpt_hashes,
        "oof_sha256": sha256_file(oof_p),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        **metrics,
        "rw_recall_at_xc_thr": rw_rec,
        "esc50_heldout_eval": esc_eval,
    }
    summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(
        f"[DONE] {exp_id}: params={param_count:,} AP={summary['within_xc_macro_ap']:.5f} "
        f"F1_nested={summary['within_xc_macro_f1_nested']:.5f} AUC={summary['within_xc_macro_roc_auc']:.5f} "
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
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v240_student"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v240_student_results.tar.gz"))
    parser.add_argument("--experiments", type=str, default="all")
    args = parser.parse_args()

    auth = verify_authorization()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {device}", flush=True)

    rel_root = discover_release(args.input_root, auth["dataset_manifest_sha256"])
    teacher_ckpts = discover_teacher_checkpoints(args.input_root, auth["authorized_teacher"]["checkpoint_hashes"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records, esc_tr, esc_ev = build_dev_records(rel_root, auth["dataset_manifest_sha256"])
    print(f"Loaded {len(records)} dev records (esc_train={len(esc_tr)}, esc_eval={len(esc_ev)}, locked_test=0).", flush=True)

    specs = cache_specs_32k(rel_root, records, n_mels=128, win_s=3.0, max_windows=6)
    _, teacher_win_logits = generate_phase7b_window_teacher_oof(records, specs, teacher_ckpts, args.output_dir, device)

    all_cfgs = _build_experiment_specs()
    if args.experiments != "all":
        wanted = {s.strip() for s in args.experiments.split(",") if s.strip()}
        all_cfgs = [c for c in all_cfgs if c["exp_id"] in wanted]

    summaries = []
    status = "completed"
    try:
        for cfg in all_cfgs:
            summaries.append(run_experiment_cv(cfg, records, specs, teacher_win_logits, args.output_dir, device))
    except Exception:
        status = "failed_with_recovery_export"
        raise
    finally:
        if summaries:
            leaderboard = sorted(summaries, key=lambda s: s["within_xc_macro_ap"], reverse=True)
            (args.output_dir / "student_v240_leaderboard.json").write_text(
                json.dumps(leaderboard, indent=2) + "\n", encoding="utf8"
            )
            with tarfile.open(args.export_archive, "w:gz") as tf:
                tf.add(args.output_dir, arcname="biocase_v240_student")
            print(
                f"Exported archive ({status}): {args.export_archive} "
                f"({args.export_archive.stat().st_size:,} bytes, sha256={sha256_file(args.export_archive)})",
                flush=True,
            )
            print("=== v2.4.0 STUDENT PARETO LEADERBOARD (MASKED, NESTED F1) ===")
            for s in leaderboard:
                print(
                    f"{s['experiment_id']:36s} params={s['param_count']:>9,} "
                    f"AP={s['within_xc_macro_ap']:.5f} F1_nested={s['within_xc_macro_f1_nested']:.5f}"
                )


if __name__ == "__main__":
    main()
