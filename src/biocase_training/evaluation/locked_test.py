"""Phase 10: One-shot, pre-registered, report-only locked-test evaluation with release-level lock."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from biocase_training.evaluation.metrics import (
    FinalLockedTestPermit,
    LockedTestGuardError,
    cluster_bootstrap_macro_ap,
    compute_cohort_metrics,
    evaluate_full_and_candidate_clean,
)
from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.registry.run_registry import (
    atomic_write_json,
    atomic_write_text,
    get_training_code_fingerprint,
    sha256_file,
    sha256_json,
    utc_now_iso,
)


def _default_release_lock_path(dataset_manifest_sha256: str) -> Path:
    """Canonical non-overridable release-level one-shot lock path OUTSIDE the immutable Dataset v1 release."""
    base = Path.home() / ".biocase_locks"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"locked_test_executed_{dataset_manifest_sha256[:24]}.json"


def _atomic_create_lockfile(path: Path, payload: dict[str, Any]) -> None:
    """Atomically reserve a one-shot lockfile using O_CREAT | O_EXCL so concurrent runs cannot race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise LockedTestGuardError(
            f"One-shot locked-test lock already exists at {path}. Re-execution is strictly forbidden."
        ) from exc
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        # Lock file was already exclusively created; do not unlink it on write error (fail closed).
        raise


def compute_preprocessing_fingerprint_from_config(preprocessing_config_path: Path) -> str:
    """Compute canonical SHA-256 preprocessing fingerprint directly from an actual YAML/JSON config artifact."""
    p = Path(preprocessing_config_path)
    if not p.exists() or not p.is_file():
        raise LockedTestGuardError(f"Preprocessing config file missing: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        parsed = json.loads(text)
    elif p.suffix.lower() in {".yaml", ".yml"}:
        parsed = yaml.safe_load(text)
    else:
        raise LockedTestGuardError(
            f"Unsupported preprocessing config format '{p.suffix}' for {p}; expected .yaml, .yml, or .json."
        )
    if not isinstance(parsed, dict) or not parsed:
        raise LockedTestGuardError(f"Preprocessing config '{p}' must be a non-empty mapping.")
    return sha256_json(parsed)


def verify_permit_against_artifacts(
    permit: FinalLockedTestPermit,
    checkpoint_path: Path,
    label_policy_path: Path,
    selection_policy_path: Path,
    preprocessing_config_path: Path,
    check_live_code_fingerprint: bool = True,
) -> str:
    """Verify every hash and exact 3-target threshold inside FinalLockedTestPermit against actual artifacts.

    Returns the freshly computed preprocessing fingerprint from `preprocessing_config_path`.
    """
    permit.validate()

    # Exact three target thresholds strictly inside (0, 1)
    expected_targets = set(DEFAULT_TARGETS)
    actual_targets = set(permit.thresholds_by_target.keys())
    if actual_targets != expected_targets:
        raise LockedTestGuardError(
            f"Permit thresholds_by_target must contain EXACTLY {sorted(expected_targets)}; got {sorted(actual_targets)}."
        )
    for tid, th in permit.thresholds_by_target.items():
        fv = float(th)
        if not (0.0 < fv < 1.0):
            raise LockedTestGuardError(f"Permit threshold for '{tid}' must lie strictly in (0, 1); got {fv}.")

    # Verify live code fingerprint
    if check_live_code_fingerprint:
        live_fp = get_training_code_fingerprint()
        if permit.code_fingerprint != live_fp:
            raise LockedTestGuardError(
                f"Permit code_fingerprint mismatch: permit={permit.code_fingerprint}, live={live_fp}."
            )

    # Verify checkpoint & policy artifact SHA-256 hashes
    for label, p, exp in (
        ("model_checkpoint", checkpoint_path, permit.model_checkpoint_sha256),
        ("label_policy", label_policy_path, permit.label_policy_sha256),
        ("selection_policy", selection_policy_path, permit.selection_policy_sha256),
    ):
        if not Path(p).exists():
            raise LockedTestGuardError(f"Permit verification failed: {label} file missing at {p}.")
        actual = sha256_file(Path(p))
        if actual != str(exp):
            raise LockedTestGuardError(
                f"Permit {label} SHA-256 mismatch: permit={exp}, actual={actual} ({p})."
            )

    # Compute preprocessing fingerprint from the actual config artifact (never trust raw CLI strings!)
    computed_pp_fp = compute_preprocessing_fingerprint_from_config(preprocessing_config_path)
    if str(permit.preprocessing_fingerprint) != computed_pp_fp:
        raise LockedTestGuardError(
            f"Permit preprocessing_fingerprint mismatch: permit={permit.preprocessing_fingerprint}, "
            f"computed_from_config={computed_pp_fp} ({preprocessing_config_path})."
        )
    return computed_pp_fp


def run_one_shot_locked_test_evaluation(
    permit: FinalLockedTestPermit,
    predictions_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    cross_split_candidates_df: pd.DataFrame,
    output_dir: Path,
    dataset_manifest_sha256: str,
    checkpoint_path: Path,
    label_policy_path: Path,
    selection_policy_path: Path,
    preprocessing_config_path: Path,
    bootstrap_replicates: int = 1000,
    seed: int = 202604,
    check_live_code_fingerprint: bool = True,
) -> dict[str, Any]:
    """Execute the single pre-registered report-only locked-test evaluation (Master Plan Section 9.9).

    - Verifies every hash in FinalLockedTestPermit against the actual code, checkpoint, preprocessing config,
      and policies.
    - Requires EXACTLY the three target thresholds strictly in (0, 1).
    - Atomically acquires a non-overridable RELEASE-LEVEL one-shot lock keyed by `dataset_manifest_sha256`
      using `O_CREAT | O_EXCL` outside Dataset v1 so neither changing `output_dir` nor concurrent calls can bypass it.
    """
    computed_pp_fp = verify_permit_against_artifacts(
        permit=permit,
        checkpoint_path=checkpoint_path,
        label_policy_path=label_policy_path,
        selection_policy_path=selection_policy_path,
        preprocessing_config_path=preprocessing_config_path,
        check_live_code_fingerprint=check_live_code_fingerprint,
    )

    if not str(dataset_manifest_sha256).strip():
        raise LockedTestGuardError("dataset_manifest_sha256 is required for release-level one-shot lock.")
    release_lock_path = _default_release_lock_path(dataset_manifest_sha256)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_lock_path = output_dir / "locked_test_executed.json"

    started_at = utc_now_iso()
    reserve_record = {
        "status": "in_progress",
        "executed_at_utc": started_at,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "model_checkpoint_sha256": permit.model_checkpoint_sha256,
        "preprocessing_fingerprint": computed_pp_fp,
        "output_dir": str(output_dir.resolve()),
    }
    # Atomically claim the canonical release lock BEFORE reading/evaluating locked_test rows
    _atomic_create_lockfile(release_lock_path, reserve_record)
    try:
        _atomic_create_lockfile(local_lock_path, reserve_record)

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
        joined[
            [
                "instance_id",
                "split_group_id",
                "source_cohort",
                "target_id",
                "y",
                "prob",
                "possible_overlap_cross_split",
                "decoded_duration_s",
            ]
        ].to_parquet(out_pred_p, index=False)

        payload = {
            "executed_at_utc": started_at,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "release_lock_path": str(release_lock_path),
            "permit": {
                "code_fingerprint": permit.code_fingerprint,
                "model_checkpoint_sha256": permit.model_checkpoint_sha256,
                "preprocessing_fingerprint": computed_pp_fp,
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
        final_lock_record = {
            "status": "completed",
            "executed_at_utc": started_at,
            "completed_at_utc": utc_now_iso(),
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "model_checkpoint_sha256": permit.model_checkpoint_sha256,
            "preprocessing_fingerprint": computed_pp_fp,
            "predictions_sha256": payload["predictions_sha256"],
            "output_dir": str(output_dir.resolve()),
        }
        atomic_write_json(release_lock_path, final_lock_record)
        atomic_write_json(local_lock_path, final_lock_record)
    except BaseException as exc:
        # Fail-closed: keep the release lock occupied so locked_test cannot be retried/cherry-picked.
        atomic_write_json(
            release_lock_path,
            {
                **reserve_record,
                "status": "failed_after_access",
                "error": str(exc),
            },
        )
        raise

    md = [
        "# BioCASE Phase 10 — Final Locked-Test Evaluation (One-Shot Report-Only)",
        "",
        f"- **Executed At UTC:** `{payload['executed_at_utc']}`",
        f"- **Release Lock:** `{release_lock_path}`",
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
