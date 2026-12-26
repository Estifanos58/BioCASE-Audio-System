"""BioCASE v2.2.0 Controlled Experiments (EXP-01 through EXP-05) & Final FP32 Model Runner for Kaggle GPU.

Strictly enforces:
- Owner-approved v2.2.0 Option B policy (configs/training/v2_2_0_improvements/).
- Zero locked_test / excluded access via VerifiedDevelopmentReader.
- Exact v2.1.0 grouping overlay v2.1.0 (overlay_development_fold) for Xeno-canto 5-fold CV.
- Strict esc50_freesound_id group-disjoint split for ESC-50 hard negatives (folds 1-3 train, folds 4-5 untouched eval).
- Nested OOF threshold selection (fold f threshold chosen strictly on folds != f).
- Unquantized FP32 weights only (verified before saving).
- Compact recovery export (no .git, no audio, no raw feature cache).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from biocase_training.labels.policy import DEFAULT_TARGETS, load_development_cv_policy, load_training_label_policy
from biocase_training.losses.masked_bce import masked_bce_with_logits_torch
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil

MANIFEST_SHA = "bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f"
OVERLAY_SHA = "add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8"
RELEASE_ID = "run_20261220T071549Z"
ESC50_TRAIN_FOLDS = frozenset({1, 2, 3})
ESC50_EVAL_FOLDS = frozenset({4, 5})
SEEDS_DEFAULT = (202604, 202605, 202606)
TARGET_LIST = list(DEFAULT_TARGETS)
TARGET_TO_IDX = {t: i for i, t in enumerate(TARGET_LIST)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_fp32_model(model: Any) -> dict[str, Any]:
    """Assert every floating-point parameter and buffer is strictly FP32 (unquantized)."""
    import torch

    bad = []
    n_params = 0
    for name, p in model.named_parameters():
        n_params += p.numel()
        if p.is_floating_point() and p.dtype != torch.float32:
            bad.append((name, str(p.dtype)))
    for name, b in model.named_buffers():
        if b.is_floating_point() and b.dtype != torch.float32:
            bad.append((name, str(b.dtype)))
    if bad:
        raise ValueError(f"Non-FP32 tensors detected (quantization prohibited): {bad[:5]}")
    return {"precision": "FP32", "total_parameters": int(n_params), "fp32_bytes": int(n_params * 4)}


def split_esc50_group_disjoint(
    esc_df: pd.DataFrame,
    train_folds: frozenset[int] = ESC50_TRAIN_FOLDS,
    eval_folds: frozenset[int] = ESC50_EVAL_FOLDS,
) -> tuple[set[str], set[str]]:
    """Assign ESC-50 instances atomically by esc50_freesound_id to train vs untouched eval.

    If a freesound_id spans both train and eval folds, all takes of that freesound_id are routed
    to the held-out eval set so zero recording-source leakage enters training.
    """
    if esc_df.empty:
        return set(), set()
    train_ids: set[str] = set()
    eval_ids: set[str] = set()
    for _, grp in esc_df.groupby("_esc_group", sort=True):
        folds = set(int(x) for x in grp["esc50_fold"].dropna().astype(int).tolist())
        iids = set(grp["instance_id"].astype(str).tolist())
        if folds & eval_folds:
            eval_ids |= iids
        elif folds & train_folds:
            train_ids |= iids
        else:
            eval_ids |= iids
    overlap = train_ids & eval_ids
    if overlap:
        raise ValueError(f"ESC-50 train/eval overlap detected: {len(overlap)} instance(s).")
    return train_ids, eval_ids


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    grid = np.linspace(0.05, 0.90, 86)
    scores = [float(f1_score(y_true, (y_prob >= thr).astype(int), zero_division=0)) for thr in grid]
    best_f1 = max(scores)
    tied = [float(thr) for thr, s in zip(grid, scores) if s >= best_f1 - 1e-12]
    # Use the midpoint of the optimal-F1 plateau for better out-of-fold stability.
    return float(round(float(np.median(tied)), 4))


def compute_nested_oof_metrics(
    oof_df: pd.DataFrame,
    *,
    esc50_eval_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute leak-free nested OOF Macro-F1 (fold f threshold chosen on folds != f) + AP + RW + ESC-50."""
    from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

    xc = oof_df[oof_df["source_cohort"].astype(str) == "xeno-canto"].copy()
    if xc.empty:
        raise ValueError("OOF has zero xeno-canto rows.")

    per_species: dict[str, Any] = {}
    nested_f1s, aps, aucs = [], [], []
    all_y, all_pred = [], []
    full_thresholds: dict[str, float] = {}
    for tid in TARGET_LIST:
        t = xc[xc["target_id"] == tid].copy()
        y_all = t["y"].to_numpy(dtype=int)
        p_all = t["prob"].to_numpy(dtype=float)
        folds = sorted(int(f) for f in t["development_fold"].unique())
        nested_preds = np.zeros(len(t), dtype=int)
        fold_thrs: dict[str, float] = {}
        fold_aps: list[float] = []
        fold_f1s: list[float] = []
        for f in folds:
            val_m = (t["development_fold"].to_numpy(dtype=int) == f)
            tr_m = ~val_m
            thr_f = find_best_f1_threshold(y_all[tr_m], p_all[tr_m])
            fold_thrs[str(f)] = thr_f
            nested_preds[val_m] = (p_all[val_m] >= thr_f).astype(int)
            if len(set(y_all[val_m].tolist())) == 2:
                fold_aps.append(float(average_precision_score(y_all[val_m], p_all[val_m])))
                fold_f1s.append(float(f1_score(y_all[val_m], nested_preds[val_m], zero_division=0)))
        tp = int(((nested_preds == 1) & (y_all == 1)).sum())
        fp = int(((nested_preds == 1) & (y_all == 0)).sum())
        tn = int(((nested_preds == 0) & (y_all == 0)).sum())
        fn = int(((nested_preds == 0) & (y_all == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = float(f1_score(y_all, nested_preds, zero_division=0))
        ap = float(average_precision_score(y_all, p_all))
        auc = float(roc_auc_score(y_all, p_all))
        brier = float(brier_score_loss(y_all, p_all))
        thr_global = find_best_f1_threshold(y_all, p_all)
        full_thresholds[tid] = thr_global
        nested_f1s.append(f1)
        aps.append(ap)
        aucs.append(auc)
        all_y.extend(y_all.tolist())
        all_pred.extend(nested_preds.tolist())
        per_species[tid] = {
            "f1_nested_oof": round(f1, 5),
            "precision_nested_oof": round(prec, 5),
            "recall_nested_oof": round(rec, 5),
            "ap": round(ap, 5),
            "roc_auc": round(auc, 5),
            "brier": round(brier, 5),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "nested_fold_thresholds": fold_thrs,
            "deployment_threshold_xc_oof": thr_global,
            "fold_ap_mean": round(float(np.mean(fold_aps)), 5) if fold_aps else None,
            "fold_ap_std": round(float(np.std(fold_aps)), 5) if fold_aps else None,
            "fold_f1_mean": round(float(np.mean(fold_f1s)), 5) if fold_f1s else None,
            "fold_f1_std": round(float(np.std(fold_f1s)), 5) if fold_f1s else None,
        }

    # Cross-source diagnostics at frozen XC thresholds (never tuned on RW or ESC-50!).
    rw_recall: dict[str, Any] = {}
    esc_diag: dict[str, Any] = {}
    for tid in TARGET_LIST:
        thr = full_thresholds[tid]
        rw_all = oof_df[(oof_df["source_cohort"].isin(["rwtrain", "rwtest"])) & (oof_df["target_id"] == tid)]
        rw_tr = oof_df[(oof_df["source_cohort"] == "rwtrain") & (oof_df["target_id"] == tid)]
        rw_te = oof_df[(oof_df["source_cohort"] == "rwtest") & (oof_df["target_id"] == tid)]
        rw_recall[tid] = {
            "all": round(float((rw_all["prob"] >= thr).mean()), 5) if not rw_all.empty else None,
            "rwtrain": round(float((rw_tr["prob"] >= thr).mean()), 5) if not rw_tr.empty else None,
            "rwtest": round(float((rw_te["prob"] >= thr).mean()), 5) if not rw_te.empty else None,
        }
        esc = oof_df[(oof_df["source_cohort"] == "esc50") & (oof_df["target_id"] == tid)]
        if esc50_eval_ids is not None:
            esc = esc[esc["instance_id"].astype(str).isin(esc50_eval_ids)]
        if not esc.empty:
            fp_cnt = int((esc["prob"] >= thr).sum())
            dur_hr = float(esc["decoded_duration_s"].sum() / 3600.0)
            esc_diag[tid] = {
                "n": int(len(esc)),
                "fp": fp_cnt,
                "fpr": round(fp_cnt / len(esc), 5),
                "fp_per_hour": round(fp_cnt / dur_hr, 4) if dur_hr > 0 else None,
                "decoded_hours": round(dur_hr, 6),
            }

    return {
        "within_xc_macro_f1_nested": round(float(np.mean(nested_f1s)), 5),
        "within_xc_micro_f1_nested": round(float(f1_score(all_y, all_pred, average="micro")), 5),
        "within_xc_macro_ap": round(float(np.mean(aps)), 5),
        "within_xc_macro_roc_auc": round(float(np.mean(aucs)), 5),
        "thresholds_xc_oof": full_thresholds,
        "per_species": per_species,
        "rw_recall_at_xc_thr": rw_recall,
        "esc50_heldout_eval": esc_diag,
    }


def _discover_release(input_root: Path) -> Path:
    for mp in sorted(input_root.rglob("release/release_manifest.json")):
        if sha256_file(mp) == MANIFEST_SHA:
            return mp.parents[1]
    raise FileNotFoundError(f"Could not find Dataset v1 release ({MANIFEST_SHA}) under {input_root}.")


def _build_metadata_records(release_root: Path) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Build strictly development-only recording list + group-disjoint ESC-50 train/eval ID sets."""
    from v210_development_integrity import VerifiedDevelopmentReader

    reader = VerifiedDevelopmentReader(release_root)
    policy_dir = REPO_ROOT / "configs/training/v2_1_0_xc_primary"
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml")
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml")
    overlay_dir = REPO_ROOT / cvp.grouping_overlay_path

    from biocase_training.data.manifests import build_recording_target_manifest

    manifest_df = build_recording_target_manifest(
        reader,
        overlay_dir=overlay_dir,
        expected_parent_manifest_sha256=MANIFEST_SHA,
    )
    assert not set(manifest_df["split_role"].astype(str)).intersection({"locked_test", "excluded"})

    # ESC-50 group-disjoint split metadata (only dev ESC-50 instance_ids!).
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
    print(
        f"ESC-50 group-disjoint split: train_hard_neg={len(esc_train_ids)}, untouched_eval={len(esc_eval_ids)}, overlap=0",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for iid, grp in manifest_df.groupby("instance_id", sort=True):
        first = grp.iloc[0]
        cohort = str(first["source_cohort"])
        rel_p = str(first.get("canonical_32k_path") or "")
        if not rel_p:
            continue
        y = np.zeros(len(TARGET_LIST), dtype=np.float32)
        m = np.zeros(len(TARGET_LIST), dtype=np.float32)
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
        # Only retain XC, RW eval, and ESC-50 (with explicit role split).
        if cohort not in {"xeno-canto", "esc50", "rwtrain", "rwtest"}:
            continue
        records.append(
            {
                "instance_id": str(iid),
                "source_cohort": cohort,
                "split_role": str(first["split_role"]),
                "overlay_group_id": str(first["overlay_group_id"]),
                "development_fold": int(first["overlay_development_fold"]),
                "rw_stream_key": (
                    str(first["rw_stream_key"])
                    if "rw_stream_key" in first.index and pd.notna(first["rw_stream_key"])
                    else None
                ),
                "canonical_32k_path": rel_p,
                "decoded_duration_s": float(first["decoded_duration_s"]) if pd.notna(first["decoded_duration_s"]) else 0.0,
                "y": y,
                "eval_mask": m,
                "is_esc_train": str(iid) in esc_train_ids,
                "is_esc_eval": str(iid) in esc_eval_ids,
            }
        )
    return records, esc_train_ids, esc_eval_ids


def _extract_mel_3ch(wave: np.ndarray, sr: int, n_mels: int, win_s: float = 3.0) -> np.ndarray:
    """Extract normalized 3-channel [log_mel, delta, delta2] of fixed window length."""
    import librosa

    target_len = int(round(sr * win_s))
    if len(wave) < target_len:
        # Repeat-pad short clips strictly for fixed-size spectrogram input (zero audio leakage).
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


def _load_or_build_spec_windows(
    release_root: Path,
    records: list[dict[str, Any]],
    cache_dir: Path,
    *,
    n_mels: int = 128,
    win_s: float = 3.0,
    max_eval_windows: int = 6,
) -> dict[str, np.ndarray]:
    """Cache compact FP32 3-channel spectrogram windows [N_win, 3, n_mels, T] per recording."""
    import soundfile as sf

    cache_dir.mkdir(parents=True, exist_ok=True)
    specs: dict[str, np.ndarray] = {}
    for rec in records:
        iid = rec["instance_id"]
        out_p = cache_dir / f"{iid}_m{n_mels}_w{int(win_s*10)}.npy"
        if out_p.is_file():
            specs[iid] = np.load(out_p, mmap_mode="r")
            continue
        wav_p = release_root / rec["canonical_32k_path"]
        wave, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        win_len = int(round(sr * win_s))
        if len(wave) <= win_len:
            arr = np.expand_dims(_extract_mel_3ch(wave, sr, n_mels, win_s), axis=0)
        else:
            starts = np.linspace(0, len(wave) - win_len, num=min(max_eval_windows, max(2, int(math.ceil(len(wave) / win_len)))), dtype=int)
            arr = np.stack([_extract_mel_3ch(wave[s : s + win_len], sr, n_mels, win_s) for s in starts], axis=0)
        np.save(out_p, arr.astype(np.float32))
        specs[iid] = np.load(out_p, mmap_mode="r")
    return specs


def _build_timm_mil_model(backbone: str, num_targets: int = 3, dropout: float = 0.25) -> Any:
    import timm
    import torch
    import torch.nn as nn

    class _TimmAttnMIL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = timm.create_model(backbone, pretrained=True, in_chans=3, num_classes=0, global_pool="avg")
            dim = int(self.encoder.num_features)
            self.attn = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(dim, num_targets)

        def forward_windows(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, N, 3, H, W] -> win_logits [B, N, C], attn_scores [B, N, 1]
            b, n, c, h, w = x.shape
            emb = self.encoder(x.reshape(b * n, c, h, w)).reshape(b, n, -1)
            return emb

        def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
            emb = self.forward_windows(x)
            raw_a = self.attn(emb).squeeze(-1)  # [B, N]
            if valid_mask is not None:
                raw_a = raw_a.masked_fill(~valid_mask.bool(), -1e9)
            w = torch.softmax(raw_a, dim=1)
            pooled = (emb * w.unsqueeze(-1)).sum(dim=1)
            logits = self.head(self.drop(pooled))
            return logits, w

    return _TimmAttnMIL()


def _spec_augment(x: Any, rng: np.random.Generator) -> Any:
    """Apply lightweight SpecAugment (freq + time masking) strictly during training (4D or 5D)."""
    x = x.clone()
    h, w = int(x.shape[-2]), int(x.shape[-1])
    f_w = int(rng.integers(0, max(1, h // 8)))
    if f_w > 0:
        f0 = int(rng.integers(0, h - f_w))
        x[..., f0 : f0 + f_w, :] = 0.0
    t_w = int(rng.integers(0, max(1, w // 8)))
    if t_w > 0:
        t0 = int(rng.integers(0, w - t_w))
        x[..., :, t0 : t0 + t_w] = 0.0
    return x


def _run_cv_experiment(
    exp_id: str,
    model_fn: Any,
    records: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    esc50_eval_ids: set[str],
    out_dir: Path,
    *,
    seeds: tuple[int, ...] = SEEDS_DEFAULT,
    epochs: int = 20,
    lr: float = 3e-4,
    batch_size: int = 16,
    use_esc50_train: bool = False,
    use_pos_weight: bool = False,
    focal_gamma: float = 0.0,
    use_mixup: bool = False,
    is_crnn_1ch: bool = False,
) -> dict[str, Any]:
    import torch

    exp_dir = out_dir / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    summary_p = exp_dir / "summary.json"
    if summary_p.is_file():
        print(f"[SKIP] {exp_id} already completed.", flush=True)
        return json.loads(summary_p.read_text(encoding="utf8"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    esc_tr_recs = [r for r in records if r["source_cohort"] == "esc50" and r["is_esc_train"]]
    eval_only_recs = [r for r in records if r["source_cohort"] in {"rwtrain", "rwtest"} or (r["source_cohort"] == "esc50" and r["is_esc_eval"])]

    seed_oof_dfs: list[pd.DataFrame] = []
    ckpt_hashes: dict[str, str] = {}
    for seed in seeds:
        seed_everything(seed)
        rng = np.random.default_rng(seed)
        oof_rows: list[dict[str, Any]] = []
        for fold in range(5):
            tr_recs = [r for r in xc_recs if r["development_fold"] != fold]
            if use_esc50_train:
                tr_recs = tr_recs + esc_tr_recs
            va_recs = [r for r in xc_recs if r["development_fold"] == fold] + [
                r for r in eval_only_recs if r["development_fold"] == fold
            ]
            # Per-fold pos_weight strictly from fold training set only (zero leakage!).
            pw_tensor = None
            if use_pos_weight:
                ys = np.stack([r["y"] for r in tr_recs], axis=0)
                ms = np.stack([r["eval_mask"] for r in tr_recs], axis=0)
                pw_vals = []
                for c in range(len(TARGET_LIST)):
                    mc = ms[:, c] > 0
                    pos = float((ys[mc, c] == 1).sum())
                    neg = float((ys[mc, c] == 0).sum())
                    pw_vals.append(min(8.0, max(1.0, neg / max(1.0, pos))))
                pw_tensor = torch.tensor(pw_vals, dtype=torch.float32, device=device)

            model = model_fn().to(device=device, dtype=torch.float32)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

            for ep in range(epochs):
                model.train()
                order = rng.permutation(len(tr_recs))
                for start in range(0, len(order), batch_size):
                    idx_batch = order[start : start + batch_size]
                    xs, ys_b, ms_b = [], [], []
                    for bi in idx_batch:
                        rec = tr_recs[int(bi)]
                        arr = specs[rec["instance_id"]]
                        # Randomly pick 1-2 windows during training for fast unbiased stochastic coverage.
                        wi = int(rng.integers(0, arr.shape[0]))
                        win = np.array(arr[wi : wi + 1], dtype=np.float32, copy=True)
                        if is_crnn_1ch:
                            # CRNN expects 4D [B, N, F, T] (drop channel dim 1).
                            win = win[:, 0, :, :]
                        xs.append(win)
                        ys_b.append(rec["y"])
                        ms_b.append(rec["eval_mask"])
                    x_t = torch.from_numpy(np.stack(xs, axis=0)).to(device)
                    y_t = torch.from_numpy(np.stack(ys_b, axis=0)).to(device)
                    m_t = torch.from_numpy(np.stack(ms_b, axis=0)).to(device)
                    x_t = _spec_augment(x_t, rng)
                    if use_mixup and len(xs) >= 2 and rng.random() < 0.4:
                        lam = float(rng.beta(0.4, 0.4))
                        perm = torch.randperm(x_t.size(0), device=device)
                        x_t = lam * x_t + (1.0 - lam) * x_t[perm]
                        y_t = lam * y_t + (1.0 - lam) * y_t[perm]
                        m_t = m_t * m_t[perm]
                    opt.zero_grad(set_to_none=True)
                    logits, _ = model(x_t)
                    loss = masked_bce_with_logits_torch(logits, y_t, m_t, pos_weight=pw_tensor, focal_gamma=focal_gamma)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                for rec in va_recs:
                    arr = np.array(specs[rec["instance_id"]], dtype=np.float32, copy=True)
                    if is_crnn_1ch:
                        # CRNN expects 4D [1, N, F, T] (drop channel dim 1).
                        arr = arr[:, 0, :, :]
                    x_t = torch.from_numpy(arr).unsqueeze(0).to(device)
                    logits, _ = model(x_t)
                    probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
                    for c, tid in enumerate(TARGET_LIST):
                        if float(rec["eval_mask"][c]) <= 0.0:
                            continue
                        oof_rows.append(
                            {
                                "instance_id": rec["instance_id"],
                                "target_id": tid,
                                "split_group_id": rec["overlay_group_id"],
                                "development_fold": fold,
                                "source_cohort": rec["source_cohort"],
                                "split_role": rec["split_role"],
                                "rw_stream_key": rec["rw_stream_key"],
                                "decoded_duration_s": rec["decoded_duration_s"],
                                "y": int(rec["y"][c]),
                                "prob": float(probs[c]),
                            }
                        )
            # Save only compact FP32 state dict for the first seed/fold reference (avoid bloating output).
            if seed == seeds[0]:
                fp32_info = verify_fp32_model(model)
                ck_p = exp_dir / f"model_s{seed}_f{fold}_fp32.pt"
                torch.save(model.state_dict(), ck_p)
                ckpt_hashes[f"s{seed}_f{fold}"] = sha256_file(ck_p)
            del model, opt, sched
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        sdf = pd.DataFrame(oof_rows).sort_values(["instance_id", "target_id"]).reset_index(drop=True)
        seed_oof_dfs.append(sdf)

    # Strict multi-seed key alignment + probability averaging preserving nullable rw_stream_key rows.
    ref_keys = list(zip(seed_oof_dfs[0]["instance_id"].astype(str), seed_oof_dfs[0]["target_id"].astype(str)))
    for si, sdf in enumerate(seed_oof_dfs[1:], start=1):
        cur_keys = list(zip(sdf["instance_id"].astype(str), sdf["target_id"].astype(str)))
        if cur_keys != ref_keys:
            raise ValueError(f"{exp_id}: seed index {si} OOF keys misaligned with seed index 0.")
    agg = seed_oof_dfs[0].copy()
    agg["prob"] = np.mean(np.stack([d["prob"].to_numpy(dtype=np.float64) for d in seed_oof_dfs], axis=0), axis=0)
    agg_p = exp_dir / "oof_predictions.parquet"
    agg.to_parquet(agg_p, index=False)
    metrics = compute_nested_oof_metrics(agg, esc50_eval_ids=esc50_eval_ids)
    summary = {
        "experiment_id": exp_id,
        "precision": "FP32",
        "seeds": list(seeds),
        "epochs": epochs,
        "lr": lr,
        "use_esc50_train": use_esc50_train,
        "use_pos_weight": use_pos_weight,
        "focal_gamma": focal_gamma,
        "use_mixup": use_mixup,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "oof_predictions_sha256": sha256_file(agg_p),
        "checkpoint_hashes": ckpt_hashes,
        **metrics,
    }
    summary_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(
        f"[DONE] {exp_id}: Macro-F1={summary['within_xc_macro_f1_nested']:.5f} "
        f"Macro-AP={summary['within_xc_macro_ap']:.5f} "
        f"Q_F1={summary['per_species']['red_billed_quelea']['f1_nested_oof']:.4f} "
        f"Q_RW={summary['rw_recall_at_xc_thr']['red_billed_quelea']['all']} "
        f"elapsed={summary['elapsed_seconds']}s",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v220_runs"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/kaggle/working/v220_feat_cache"))
    parser.add_argument("--export-archive", type=Path, default=Path("/kaggle/working/biocase_v220_results.tar.gz"))
    args = parser.parse_args()

    release_root = _discover_release(args.input_root)
    print(f"Discovered verified Dataset v1 release: {release_root}", flush=True)
    records, esc_train_ids, esc_eval_ids = _build_metadata_records(release_root)
    print(f"Loaded {len(records)} development records (locked_test=0).", flush=True)

    specs_128 = _load_or_build_spec_windows(release_root, records, args.cache_dir / "mel128", n_mels=128, win_s=3.0)
    print(f"Cached 128-mel 3ch spectrograms for {len(specs_128)} recordings.", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # EXP-01: MIL pooling ablations (attention, top_k_mean, log_sum_exp) on XC only.
    for pool in ("attention", "top_k_mean", "log_sum_exp"):
        results.append(
            _run_cv_experiment(
                f"EXP-01_crnn_{pool}_xc",
                lambda p=pool: build_task_trained_crnn_mil(n_mels=128, pooling_mode=p, base_channels=32, rnn_hidden=128),
                records, specs_128, esc_eval_ids, args.output_dir,
                seeds=SEEDS_DEFAULT, epochs=25, lr=1e-3, is_crnn_1ch=True,
            )
        )

    best_pool = max(results, key=lambda r: r["within_xc_macro_f1_nested"])["experiment_id"].replace("EXP-01_crnn_", "").replace("_xc", "")

    # EXP-02: Imbalance-aware loss (pos_weight + focal gamma=2.0).
    results.append(
        _run_cv_experiment(
            f"EXP-02_crnn_{best_pool}_focal_pw_xc",
            lambda p=best_pool: build_task_trained_crnn_mil(n_mels=128, pooling_mode=p, base_channels=32, rnn_hidden=128),
            records, specs_128, esc_eval_ids, args.output_dir,
            seeds=SEEDS_DEFAULT, epochs=25, lr=1e-3, use_pos_weight=True, focal_gamma=2.0, is_crnn_1ch=True,
        )
    )

    # EXP-04: Leakage-safe ESC-50 hard negatives (folds 1-3 train, folds 4-5 untouched eval).
    results.append(
        _run_cv_experiment(
            f"EXP-04_crnn_{best_pool}_esc50_hn",
            lambda p=best_pool: build_task_trained_crnn_mil(n_mels=128, pooling_mode=p, base_channels=32, rnn_hidden=128),
            records, specs_128, esc_eval_ids, args.output_dir,
            seeds=SEEDS_DEFAULT, epochs=25, lr=1e-3, use_esc50_train=True, use_pos_weight=True, focal_gamma=2.0, use_mixup=True, is_crnn_1ch=True,
        )
    )

    # EXP-05: Pretrained FP32 encoders (ImageNet-pretrained EfficientNet-B2 & ConvNeXt-Small — documented_disjoint from audio!).
    results.append(
        _run_cv_experiment(
            "EXP-05a_effnet_b2_fp32_esc50_hn",
            lambda: _build_timm_mil_model("tf_efficientnet_b2.ns_jft_in1k", num_targets=3, dropout=0.3),
            records, specs_128, esc_eval_ids, args.output_dir,
            seeds=SEEDS_DEFAULT, epochs=18, lr=3e-4, batch_size=16,
            use_esc50_train=True, use_pos_weight=True, focal_gamma=1.5, use_mixup=True,
        )
    )
    results.append(
        _run_cv_experiment(
            "EXP-05b_convnext_small_fp32_esc50_hn",
            lambda: _build_timm_mil_model("convnext_small.fb_in22k_ft_in1k", num_targets=3, dropout=0.3),
            records, specs_128, esc_eval_ids, args.output_dir,
            seeds=(202604, 202605), epochs=15, lr=1.5e-4, batch_size=12,
            use_esc50_train=True, use_pos_weight=True, focal_gamma=1.5, use_mixup=True,
        )
    )

    # Write leaderboard & export compact archive (no .git, no cache, no audio!).
    ranked = sorted(results, key=lambda r: (r["within_xc_macro_f1_nested"], r["within_xc_macro_ap"]), reverse=True)
    leaderboard = {
        "policy_version": "2.2.0",
        "owner_authorization": "Option B (EXP-01 through EXP-05)",
        "dataset_release_id": RELEASE_ID,
        "dataset_manifest_sha256": MANIFEST_SHA,
        "overlay_manifest_sha256": OVERLAY_SHA,
        "locked_test_access": False,
        "esc50_train_count": len(esc_train_ids),
        "esc50_untouched_eval_count": len(esc_eval_ids),
        "baseline_v210_phase4": {"within_xc_macro_f1": 0.69057, "within_xc_macro_ap": 0.70364},
        "best_experiment_id": ranked[0]["experiment_id"],
        "best_macro_f1_nested": ranked[0]["within_xc_macro_f1_nested"],
        "best_macro_ap": ranked[0]["within_xc_macro_ap"],
        "results": ranked,
    }
    (args.output_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2) + "\n", encoding="utf8")

    with tarfile.open(args.export_archive, "w:gz") as tf:
        tf.add(args.output_dir, arcname="biocase_v220_runs")
    print(
        f"Exported compact v2.2.0 archive: {args.export_archive} "
        f"({args.export_archive.stat().st_size:,} bytes, sha256={sha256_file(args.export_archive)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
