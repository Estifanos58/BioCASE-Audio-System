"""Phase G: Authorized one-time locked-test evaluation of frozen EXP-05b ConvNeXt-Small FP32 5-model ensemble.

Enforces:
- Explicit owner authorization in configs/training/v2_2_0_improvements/locked_test_authorization.yaml.
- Exact Dataset v1 release manifest SHA-256 verification.
- Exact SHA-256 + strict torch.float32 verification on ALL 5 frozen FP32 checkpoints BEFORE decoding any test audio.
- Zero overlap assertion between locked_test instance_ids and any train/validation instance_ids.
- Frozen XC-only thresholds (0.48, 0.545, 0.58) — never modified or tuned on locked test.
- One-shot output lock marker (refuses to re-run into a completed output directory).
- Complete immutable final report (JSON + Markdown + Parquet).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from biocase_training.export.convnext_fp32_inference import (
    BioCASEConvNeXtFP32Detector,
    FROZEN_XC_THRESHOLDS,
    SAMPLE_RATE_HZ,
    TARGETS,
)
from biocase_training.release.reader import DatasetV1Reader

AUTH_PATH = REPO_ROOT / "configs/training/v2_2_0_improvements/locked_test_authorization.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if not (
        auth.get("metadata", {}).get("owner_approved") is True
        and auth.get("locked_test_evaluation_authorized") is True
        and auth.get("one_shot_only") is True
        and auth.get("no_retraining_or_threshold_tuning_permitted") is True
        and auth.get("precision") == "FP32"
    ):
        raise ValueError("Phase G locked-test authorization check failed closed.")
    return auth


def discover_release(input_root: Path, expected_manifest_sha: str) -> Path:
    for mp in sorted(input_root.rglob("release/release_manifest.json")):
        if sha256_file(mp) == expected_manifest_sha:
            return mp.parents[1]
    raise FileNotFoundError(f"Dataset v1 release ({expected_manifest_sha}) not found under {input_root}.")


def discover_checkpoints(input_root: Path, expected_hashes: dict[str, str]) -> list[Path]:
    found: list[Path] = []
    for name, exp_sha in sorted(expected_hashes.items()):
        matches = sorted(p for p in input_root.rglob(name) if p.is_file())
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected exactly 1 copy of {name} under {input_root}, found {len(matches)}.")
        actual_sha = sha256_file(matches[0])
        if actual_sha != exp_sha:
            raise ValueError(f"Checkpoint SHA-256 mismatch for {name}: expected={exp_sha}, actual={actual_sha}")
        found.append(matches[0])
    return found


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if m.any():
            ece += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())
    return float(ece)


def evaluate_cohort_metrics(df: pd.DataFrame, thresholds: dict[str, float], label: str) -> dict[str, Any]:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        roc_auc_score,
    )

    out: dict[str, Any] = {"cohort_label": label, "rows": int(len(df)), "per_species": {}}
    f1s, aps, aucs, weights = [], [], [], []
    all_y, all_pred = [], []
    for tid in TARGETS:
        t = df[df["target_id"] == tid]
        if t.empty:
            continue
        y = t["y"].to_numpy(dtype=int)
        p = t["prob"].to_numpy(dtype=float)
        thr = float(thresholds[tid])
        pred = (p >= thr).astype(int)
        dur_hr = float(t["decoded_duration_s"].sum() / 3600.0)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        prec = tp / (tp + fp) if (tp + fp) else None
        rec = tp / (tp + fn) if (tp + fn) else None
        spec = tn / (tn + fp) if (tn + fp) else None
        fpr = fp / (fp + tn) if (fp + tn) else None
        fp_hr = (fp / dur_hr) if dur_hr > 0 else None
        both_classes = (n_pos > 0 and n_neg > 0)
        f1 = float(f1_score(y, pred, zero_division=0)) if both_classes else None
        bacc = float(balanced_accuracy_score(y, pred)) if both_classes else None
        ap = float(average_precision_score(y, p)) if both_classes else None
        auc = float(roc_auc_score(y, p)) if both_classes else None
        brier = float(brier_score_loss(y, p))
        ece = compute_ece(y, p)
        if f1 is not None:
            f1s.append(f1)
            aps.append(ap)
            aucs.append(auc)
            weights.append(n_pos)
            all_y.extend(y.tolist())
            all_pred.extend(pred.tolist())
        out["per_species"][tid] = {
            "threshold": thr,
            "n": int(len(t)),
            "n_groups": int(t["split_group_id"].nunique()),
            "pos": n_pos,
            "neg": n_neg,
            "decoded_hours": round(dur_hr, 6),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "precision": round(prec, 5) if prec is not None else None,
            "recall": round(rec, 5) if rec is not None else None,
            "specificity": round(spec, 5) if spec is not None else None,
            "fpr": round(fpr, 5) if fpr is not None else None,
            "fp_per_hour": round(fp_hr, 4) if fp_hr is not None else None,
            "f1": round(f1, 5) if f1 is not None else None,
            "balanced_accuracy": round(bacc, 5) if bacc is not None else None,
            "average_precision": round(ap, 5) if ap is not None else None,
            "roc_auc": round(auc, 5) if auc is not None else None,
            "brier": round(brier, 5),
            "ece_10": round(ece, 5),
        }
    if f1s:
        out["macro_f1"] = round(float(np.mean(f1s)), 5)
        out["micro_f1_binary_rows"] = round(float(f1_score(all_y, all_pred, average="micro")), 5)
        out["pos_weighted_f1"] = round(float(np.average(f1s, weights=weights)), 5)
        out["macro_ap"] = round(float(np.mean(aps)), 5)
        out["macro_roc_auc"] = round(float(np.mean(aucs)), 5)
    return out


def cluster_bootstrap_f1_ap(
    df: pd.DataFrame,
    thresholds: dict[str, float],
    replicates: int = 1000,
    seed: int = 202604,
) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, f1_score

    rng = np.random.default_rng(seed)
    groups = sorted(df["split_group_id"].astype(str).unique().tolist())
    if len(groups) < 2:
        return {"status": "insufficient_groups", "n_groups": len(groups)}
    by_g = {g: sub for g, sub in df.groupby("split_group_id", sort=False)}
    macro_f1_reps, macro_ap_reps = [], []
    for _ in range(replicates):
        chosen = rng.choice(groups, size=len(groups), replace=True)
        samp = pd.concat([by_g[g] for g in chosen], ignore_index=True)
        f1s, aps = [], []
        ok = True
        for tid in TARGETS:
            t = samp[samp["target_id"] == tid]
            y = t["y"].to_numpy(dtype=int)
            p = t["prob"].to_numpy(dtype=float)
            if len(set(y.tolist())) < 2:
                ok = False
                break
            f1s.append(float(f1_score(y, (p >= thresholds[tid]).astype(int), zero_division=0)))
            aps.append(float(average_precision_score(y, p)))
        if ok:
            macro_f1_reps.append(float(np.mean(f1s)))
            macro_ap_reps.append(float(np.mean(aps)))
    if not macro_f1_reps:
        return {"status": "insufficient_valid_replicates", "replicates_valid": 0}
    return {
        "status": "ok",
        "cluster_key": "split_group_id",
        "confidence_level": 0.95,
        "replicates_requested": replicates,
        "replicates_valid": len(macro_f1_reps),
        "macro_f1_ci_low": round(float(np.quantile(macro_f1_reps, 0.025)), 5),
        "macro_f1_ci_high": round(float(np.quantile(macro_f1_reps, 0.975)), 5),
        "macro_ap_ci_low": round(float(np.quantile(macro_ap_reps, 0.025)), 5),
        "macro_ap_ci_high": round(float(np.quantile(macro_ap_reps, 0.975)), 5),
    }


def main() -> None:
    import soundfile as sf
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v220_phase_g_locked_test"))
    args = parser.parse_args()

    # Fail closed if this one-shot evaluation already ran into this output directory.
    lock_marker = args.output_dir / "ONE_SHOT_LOCKED_TEST_COMPLETE.json"
    if lock_marker.is_file():
        raise RuntimeError(f"One-shot locked-test evaluation already completed at {lock_marker}. Refusing to re-run.")

    auth = load_and_verify_authorization()
    expected_manifest = str(auth["dataset_manifest_sha256"])
    expected_ckpts = dict(auth["approved_checkpoints_sha256"])
    thresholds = {k: float(v) for k, v in auth["frozen_thresholds_xc_oof_only"].items()}
    assert thresholds == FROZEN_XC_THRESHOLDS, "Frozen thresholds mismatch!"

    release_root = discover_release(args.input_root, expected_manifest)
    ckpt_paths = discover_checkpoints(args.input_root, expected_ckpts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Verified 5/5 frozen FP32 checkpoints. Initializing ensemble on {device}...", flush=True)

    detector = BioCASEConvNeXtFP32Detector(
        ckpt_paths,
        expected_sha256=expected_ckpts,
        thresholds=thresholds,
        device=device,
    )
    print(f"Ensemble ready: {len(detector.models)} models, fp32_info={detector.fp32_info}", flush=True)

    # Read Dataset v1 locked_test partition strictly AFTER checkpoint verification.
    reader = DatasetV1Reader(release_root)
    from biocase_training.data.manifests import build_recording_target_manifest

    full_df = build_recording_target_manifest(
        reader,
        allowed_roles={"train", "validation", "locked_test"},
    )
    dev_ids = set(full_df.loc[full_df["split_role"].isin(["train", "validation"]), "instance_id"].astype(str))
    lt_df = full_df[full_df["split_role"].astype(str) == "locked_test"].copy()
    lt_ids = set(lt_df["instance_id"].astype(str))
    overlap = dev_ids & lt_ids
    if overlap:
        raise ValueError(f"FATAL: locked_test overlaps development set by {len(overlap)} instance(s).")
    if lt_df.empty:
        raise ValueError("Dataset v1 locked_test partition is empty.")

    print(f"Evaluating strictly on {len(lt_ids)} locked_test recordings (overlap with dev=0)...", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    skipped_missing_audio = 0
    for iid, grp in lt_df.groupby("instance_id", sort=True):
        first = grp.iloc[0]
        rel_p = str(first.get("canonical_32k_path") or "")
        wav_p = release_root / rel_p
        if not rel_p or not wav_p.is_file():
            skipped_missing_audio += 1
            continue
        wave, sr = sf.read(str(wav_p), dtype="float32", always_2d=False)
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        res = detector.predict_waveform(wave, sr=int(sr), max_windows=6)
        dur_s = float(first["decoded_duration_s"]) if pd.notna(first["decoded_duration_s"]) else float(len(wave) / sr)
        cohort = str(first["source_cohort"])
        gid = str(first["split_group_id"])
        for row in grp.itertuples(index=False):
            tid = str(row.target_id)
            if tid not in TARGETS:
                continue
            y_val = None
            if str(row.target_state) == "1" and int(row.release_loss_mask) == 1:
                y_val = 1
            elif (
                str(row.bag_state) == "0"
                and bool(row.clean_negative_eligible)
                and bool(row.contamination_screen_complete)
                and str(row.negative_stratum) in {"environment_clean", "other_bird_clean"}
            ):
                y_val = 0
            if y_val is None:
                continue
            prob = float(res["probabilities"][tid])
            rows.append(
                {
                    "instance_id": str(iid),
                    "split_group_id": gid,
                    "source_cohort": cohort,
                    "split_role": "locked_test",
                    "target_id": tid,
                    "y": int(y_val),
                    "prob": prob,
                    "pred": int(prob >= thresholds[tid]),
                    "threshold": float(thresholds[tid]),
                    "decoded_duration_s": dur_s,
                    "n_windows": int(res["n_windows"]),
                }
            )
    elapsed = round(time.monotonic() - t0, 2)
    pred_df = pd.DataFrame(rows).sort_values(["instance_id", "target_id"]).reset_index(drop=True)
    pred_path = args.output_dir / "locked_test_predictions.parquet"
    pred_df.to_parquet(pred_path, index=False)

    overall = evaluate_cohort_metrics(pred_df, thresholds, "locked_test_all_cohorts")
    xc_df = pred_df[pred_df["source_cohort"] == "xeno-canto"]
    esc_df = pred_df[pred_df["source_cohort"] == "esc50"]
    rw_df = pred_df[pred_df["source_cohort"].isin(["rwtrain", "rwtest"])]
    report = {
        "phase": "phase_g_one_shot_locked_test",
        "experiment_id": str(auth["frozen_experiment_id"]),
        "backbone": str(auth["backbone"]),
        "precision": "FP32",
        "n_ensemble_models": len(detector.models),
        "fp32_info": detector.fp32_info,
        "dataset_release_id": str(auth["dataset_release_id"]),
        "dataset_manifest_sha256": expected_manifest,
        "frozen_thresholds_xc_oof_only": thresholds,
        "checkpoints_sha256": expected_ckpts,
        "locked_test_recordings_evaluated": int(pred_df["instance_id"].nunique()),
        "locked_test_target_rows_evaluated": int(len(pred_df)),
        "skipped_missing_audio": int(skipped_missing_audio),
        "cohort_row_counts": pred_df["source_cohort"].astype(str).value_counts().sort_index().to_dict(),
        "elapsed_seconds": elapsed,
        "predictions_sha256": sha256_file(pred_path),
        "overall": overall,
        "within_xc": evaluate_cohort_metrics(xc_df, thresholds, "locked_test_xeno_canto") if not xc_df.empty else None,
        "within_xc_bootstrap_ci": cluster_bootstrap_f1_ap(xc_df, thresholds) if not xc_df.empty else None,
        "esc50_background": evaluate_cohort_metrics(esc_df, thresholds, "locked_test_esc50") if not esc_df.empty else None,
        "rwandan_cross_source": evaluate_cohort_metrics(rw_df, thresholds, "locked_test_rwandan") if not rw_df.empty else None,
        "phase_4_baseline_reference": {"within_xc_macro_f1": 0.69057, "within_xc_macro_ap": 0.70364},
        "retraining_or_threshold_tuning_performed": False,
    }
    report_path = args.output_dir / "locked_test_final_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")

    # Write immutable one-shot completion marker.
    lock_marker.write_text(
        json.dumps(
            {
                "status": "completed_one_shot_locked_test",
                "report_sha256": sha256_file(report_path),
                "predictions_sha256": report["predictions_sha256"],
                "elapsed_seconds": elapsed,
            },
            indent=2,
        )
        + "\n",
        encoding="utf8",
    )
    print(f"=== PHASE G ONE-SHOT LOCKED-TEST COMPLETE ({elapsed}s) ===", flush=True)
    if report["within_xc"]:
        print(
            f"Within-XC Macro-F1={report['within_xc'].get('macro_f1')} | "
            f"Macro-AP={report['within_xc'].get('macro_ap')} | "
            f"CI={report['within_xc_bootstrap_ci']}",
            flush=True,
        )
    print(f"Overall   Macro-F1={overall.get('macro_f1')} | Macro-AP={overall.get('macro_ap')}", flush=True)
    print(f"Saved report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
