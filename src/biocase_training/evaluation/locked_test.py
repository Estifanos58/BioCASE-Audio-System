"""Phase 10: One-shot, pre-registered, report-only locked-test evaluation engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.evaluation.metrics import (
    FinalLockedTestPermit,
    LockedTestGuardError,
    cluster_bootstrap_macro_ap,
    compute_cohort_metrics,
    evaluate_full_and_candidate_clean,
)
from biocase_training.registry.run_registry import atomic_write_json, atomic_write_text, sha256_file, utc_now_iso


def run_one_shot_locked_test_evaluation(
    permit: FinalLockedTestPermit,
    predictions_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    cross_split_candidates_df: pd.DataFrame,
    output_dir: Path,
    bootstrap_replicates: int = 1000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Execute the single pre-registered report-only locked-test evaluation (Master Plan Section 9.9).

    - Refuses execution unless FinalLockedTestPermit passes validation.
    - Enforces one-shot lockfile (`locked_test_executed.json`) so accidental repeated peeks fail closed.
    - Computes BOTH full-set AND candidate-overlap-excluded sensitivity metrics using both
      `possible_overlap_cross_split == True` AND `facts/cross_split_candidates.parquet` endpoints.
    """
    permit.validate()
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / "locked_test_executed.json"
    if lock_path.exists():
        raise LockedTestGuardError(
            f"One-shot locked-test evaluation ALREADY executed (lockfile exists: {lock_path}). "
            "Revised models require a new independent test set for confirmatory claims."
        )

    # Filter strictly to permitted locked_test positives and Stage 9 clean negatives
    lt_mf = manifest_df[
        (manifest_df["split_role"] == "locked_test") & (manifest_df["formal_use_status"] == "permitted")
    ].copy()
    is_pos = lt_mf["target_state"] == "1"
    is_cneg = (lt_mf["bag_state"] == "0") & lt_mf["clean_negative_eligible"]
    sup = lt_mf[is_pos | is_cneg].copy()
    sup["y"] = np.where(sup["target_state"] == "1", 1, 0)

    joined = sup.merge(
        predictions_df[["instance_id", "target_id", "prob"]],
        on=["instance_id", "target_id"],
        how="inner",
        validate="one_to_one",
    )
    if joined.empty:
        raise RuntimeError("No matched permitted locked_test rows between manifest and predictions.")

    # Candidate-overlap-excluded IDs = Stage 6 flag UNION cross_split_candidates endpoints in locked_test
    cand_excl_ids = set(joined.loc[joined["possible_overlap_cross_split"].astype(bool), "instance_id"].astype(str))
    lt_all_ids = set(joined["instance_id"].astype(str))
    if cross_split_candidates_df is not None and not cross_split_candidates_df.empty:
        for r in cross_split_candidates_df.itertuples(index=False):
            a, b = str(r.left_instance_id), str(r.right_instance_id)
            if a in lt_all_ids:
                cand_excl_ids.add(a)
            if b in lt_all_ids:
                cand_excl_ids.add(b)

    sens = evaluate_full_and_candidate_clean(
        joined,
        prob_col="prob",
        candidate_excluded_ids=cand_excl_ids,
        thresholds=permit.thresholds_by_target,
    )
    ci = cluster_bootstrap_macro_ap(joined, prob_col="prob", replicates=bootstrap_replicates, seed=seed)
    cohort_res = compute_cohort_metrics(joined, prob_col="prob")

    out_pred_p = output_dir / "locked_test_predictions.parquet"
    joined[["instance_id", "split_group_id", "source_cohort", "target_id", "y", "prob", "possible_overlap_cross_split", "decoded_duration_s"]].to_parquet(
        out_pred_p, index=False
    )

    payload = {
        "executed_at_utc": utc_now_iso(),
        "permit": {
            "code_fingerprint": permit.code_fingerprint,
            "model_checkpoint_sha256": permit.model_checkpoint_sha256,
            "preprocessing_fingerprint": permit.preprocessing_fingerprint,
            "label_policy_sha256": permit.label_policy_sha256,
            "selection_policy_sha256": permit.selection_policy_sha256,
            "thresholds_by_target": permit.thresholds_by_target,
            "preregistered_at_utc": permit.preregistered_at_utc,
        },
        "predictions_sha256": sha256_file(out_pred_p),
        "full_and_candidate_overlap_sensitivity": sens,
        "cluster_bootstrap": ci,
        "cohort_metrics": cohort_res,
        "claim_boundaries": [
            "Recording-level weak-label performance on the eligible Dataset v1 locked-test subset only.",
            "NOT verified window-level bird-call detection accuracy (0 human-localized window truths).",
            "NOT species-exclusive three-way discrimination (0 clean cross-target negatives).",
            "NOT field false-alarm performance (limited locked-test clean-negative hours).",
            "NOT independent-source generalization (held-out-source evaluation infeasible in Dataset v1).",
        ],
    }
    atomic_write_json(output_dir / "locked_test_evaluation.json", payload)
    atomic_write_json(lock_path, {"executed_at_utc": payload["executed_at_utc"], "model_checkpoint_sha256": permit.model_checkpoint_sha256})

    md = [
        "# BioCASE Phase 10 — Final Locked-Test Evaluation (One-Shot Report-Only)",
        "",
        f"- **Executed At UTC:** `{payload['executed_at_utc']}`",
        f"- **Model Checkpoint SHA-256:** `{permit.model_checkpoint_sha256}`",
        f"- **Full-Set Macro-AP:** `{sens['full_set']['macro_average_precision']}` (95% cluster-bootstrap CI: `[{ci.get('macro_ap', {}).get('ci_low')}, {ci.get('macro_ap', {}).get('ci_high')}]`)",
        f"- **Candidate-Overlap-Excluded Macro-AP:** `{sens['candidate_overlap_excluded_sensitivity']['macro_average_precision']}` (excluded instances=`{sens['excluded_instance_count']}`)",
        "",
        "## Claim Boundaries",
        "",
        *[f"- {b}" for b in payload["claim_boundaries"]],
        "",
    ]
    atomic_write_text(output_dir / "locked_test_model_card.md", "\n".join(md))
    return payload
