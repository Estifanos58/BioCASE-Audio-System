"""Pre-lock provenance checks and fixed-threshold XC reporting for v2."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from biocase_training.evaluation.confounding_eval import select_xc_oof_thresholds
from biocase_training.evaluation.metrics import compute_binary_target_metrics, LockedTestGuardError
from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.registry.run_registry import sha256_file


def verify_v2_checkpoint(metadata: dict, approved_hashes: dict, thresholds: dict,
                         threshold_oof: Path | None, *, overlay_sha: str, overlay_version: str,
                         threshold_summary: Path | None = None, checkpoint_sha: str | None = None) -> None:
    """Bind the complete active policy set and XC-only threshold evidence to the checkpoint."""
    if metadata.get("policy_versions_and_hashes") != approved_hashes:
        raise LockedTestGuardError("Checkpoint complete policy_versions_and_hashes differ from approved v2 policies.")
    if (metadata.get("overlay_manifest_sha256"), metadata.get("grouping_overlay_version")) != (overlay_sha, overlay_version):
        raise LockedTestGuardError("Checkpoint grouping overlay differs from the approved v2 overlay.")
    if threshold_oof is None or not threshold_oof.is_file():
        raise LockedTestGuardError("A checkpoint-bound development OOF artifact is required.")
    if threshold_summary is None or not threshold_summary.is_file():
        raise LockedTestGuardError("The development CV summary is required.")
    summary = json.loads(threshold_summary.read_text(encoding="utf8"))
    if (summary.get("policy_versions_and_hashes") != approved_hashes
            or summary.get("overlay_manifest_sha256") != overlay_sha
            or summary.get("grouping_overlay_version") != overlay_version
            or summary.get("threshold_source") != "xeno-canto_oof_only"
            or summary.get("oof_predictions_sha256") != sha256_file(threshold_oof)):
        raise LockedTestGuardError("Development CV summary provenance mismatch.")
    fold_key = f"fold_{metadata.get('held_out_fold')}"
    binding = summary.get("fold_oof_bindings", {}).get(fold_key, {})
    if not checkpoint_sha or summary.get("checkpoint_hashes", {}).get(fold_key) != checkpoint_sha or binding.get("checkpoint_sha256") != checkpoint_sha:
        raise LockedTestGuardError("Checkpoint is not bound to the development OOF fold.")
    df = pd.read_parquet(threshold_oof)
    required = {"instance_id", "target_id", "source_cohort", "split_role", "y", "prob",
                "split_group_id", "development_fold", "overlay_group_id", "overlay_development_fold"}
    if not required.issubset(df) or df.empty or not df["split_role"].isin(["train", "validation"]).all():
        raise LockedTestGuardError("Threshold OOF must contain development rows and overlay provenance only.")
    if df.duplicated(["instance_id", "target_id"]).any() or df[list(required)].isna().any().any():
        raise LockedTestGuardError("Threshold OOF contains duplicate or missing values.")
    if not df["overlay_development_fold"].isin(range(5)).all():
        raise LockedTestGuardError("Threshold OOF contains invalid folds.")
    if df.groupby("overlay_group_id")["overlay_development_fold"].nunique().gt(1).any():
        raise LockedTestGuardError("Threshold OOF groups cross folds.")
    xc = df[df["source_cohort"].eq("xeno-canto")]
    if set(xc["target_id"]) != set(DEFAULT_TARGETS) or any(
        set(g["y"]) != {0, 1} for _, g in xc.groupby("target_id")
    ):
        raise LockedTestGuardError("Threshold OOF lacks both XC classes for every target.")
    selected = select_xc_oof_thresholds(df, fold_col="overlay_development_fold", cluster_col="overlay_group_id")
    if (not df["split_group_id"].eq(df["overlay_group_id"]).all()
            or not df["development_fold"].eq(df["overlay_development_fold"]).all()):
        raise LockedTestGuardError("Threshold OOF active group/fold aliases disagree.")
    from biocase_training.training.teacher_pipeline import _verify_single_seed_fold_oof_bindings
    errors = _verify_single_seed_fold_oof_bindings(
        df, summary.get("fold_oof_bindings"), summary.get("checkpoint_hashes") or {}, list(range(5)),
        context="thresholds")
    if errors:
        raise LockedTestGuardError(f"Development OOF fold bindings invalid: {errors}")
    if selected["deployment_thresholds"] != thresholds or summary.get("deployment_thresholds_oof") != thresholds:
        raise LockedTestGuardError("Permit and checkpoint thresholds must match XC-only OOF selection.")


def within_xc_primary(df: pd.DataFrame, thresholds: dict, minimum_groups: int,
                      group_col: str = "split_group_id") -> dict:
    """Report every target; never average a subset of targets into the headline."""
    if minimum_groups < 1 or not {"source_cohort", "target_id", "y", "prob", group_col}.issubset(df):
        raise ValueError("Within-XC evaluation requires group provenance and a positive support floor.")
    xc = df[df["source_cohort"].eq("xeno-canto")]
    per_target = {}
    for target in DEFAULT_TARGETS:
        sub = xc[xc["target_id"].eq(target)]
        counts = {str(y): int(sub.loc[sub["y"].eq(y), group_col].nunique()) for y in (0, 1)}
        if min(counts.values()) < minimum_groups:
            per_target[target] = {"status": "not_estimable", "groups_by_class": counts, "average_precision": None}
            continue
        metrics = compute_binary_target_metrics(sub["y"].to_numpy(), sub["prob"].to_numpy(),
                                                threshold=float(thresholds[target]), n_groups=sub[group_col].nunique())
        per_target[target] = {**metrics, "groups_by_class": counts}
    valid = all(m["status"] == "ok" for m in per_target.values())
    return {"metric": "within_xc_macro_average_precision", "status": "ok" if valid else "not_estimable",
            "within_xc_macro_average_precision": float(np.mean([m["average_precision"] for m in per_target.values()])) if valid else None,
            "per_target": per_target, "threshold_source": "xeno-canto_oof_only"}
