"""Phase 10: One-shot, pre-registered, report-only locked-test evaluation with release-level lock."""

from __future__ import annotations

import getpass
import json
import os
import socket
from pathlib import Path
from typing import Any, Callable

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


LOCK_SCOPE = "local_host_user_home_only"
LOCK_LIMITATION_NOTE = (
    "Single-host, same-OS-user lock under ~/.biocase_locks only. It does NOT provide cross-machine, "
    "multi-user, or ephemeral-container (e.g., fresh Kaggle kernel) one-shot guarantees. "
    "Cross-machine enforcement requires external shared persistent immutable storage or registry backing."
)


def _fsync_dir_best_effort(dir_path: Path) -> None:
    """Fsync directory metadata where supported (POSIX) for crash durability."""
    try:
        fd = os.open(str(dir_path), getattr(os, "O_RDONLY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _default_release_lock_path(dataset_manifest_sha256: str) -> Path:
    """Canonical non-overridable LOCAL release-level one-shot lock path OUTSIDE Dataset v1.

    Scope limitation: guarantees one-shot enforcement only on the current host and OS user home directory;
    NOT a cross-machine lock unless backed by shared persistent storage.
    """
    base = Path.home() / ".biocase_locks"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"locked_test_executed_{dataset_manifest_sha256[:24]}.json"


def _atomic_create_lockfile(path: Path, payload: dict[str, Any]) -> None:
    """Atomically reserve a one-shot lockfile using O_CREAT | O_EXCL so concurrent local runs cannot race."""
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
    _fsync_dir_best_effort(path.parent)


def _validate_prediction_schema_and_values(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Validate prediction structure, duplicates, numeric types, and [0, 1] range WITHOUT reading locked-test labels."""
    required = {"instance_id", "target_id", "prob"}
    missing_cols = sorted(required - set(predictions_df.columns))
    if missing_cols:
        raise ValueError(f"Locked-test predictions missing required columns: {missing_cols}")

    preds = predictions_df[["instance_id", "target_id", "prob"]].copy()
    preds["instance_id"] = preds["instance_id"].astype(str)
    preds["target_id"] = preds["target_id"].astype(str)

    # Reject non-numeric, NaN, infinite, or out-of-range probabilities across ALL supplied rows
    prob_num = pd.to_numeric(preds["prob"], errors="coerce")
    bad_nan_inf = prob_num.isna() | ~np.isfinite(prob_num.to_numpy(dtype=np.float64))
    if bool(bad_nan_inf.any()):
        raise ValueError(
            f"Locked-test predictions contain {int(bad_nan_inf.sum())} non-numeric/NaN/infinite prob value(s)."
        )
    prob_vals = prob_num.to_numpy(dtype=np.float64)
    out_of_range = (prob_vals < 0.0) | (prob_vals > 1.0)
    if bool(out_of_range.any()):
        raise ValueError(
            f"Locked-test predictions contain {int(out_of_range.sum())} probability value(s) outside [0.0, 1.0]."
        )
    preds["prob"] = prob_vals

    # Reject duplicate (instance_id, target_id) keys
    dup_mask = preds.duplicated(subset=["instance_id", "target_id"], keep=False)
    if bool(dup_mask.any()):
        sample_dups = (
            preds.loc[dup_mask, ["instance_id", "target_id"]]
            .drop_duplicates()
            .head(5)
            .to_records(index=False)
            .tolist()
        )
        raise ValueError(
            f"Locked-test predictions contain {int(dup_mask.sum())} duplicate (instance_id, target_id) row(s): {sample_dups}"
        )
    return preds


def _join_and_validate_locked_test_coverage(
    validated_preds: pd.DataFrame,
    sup_df: pd.DataFrame,
    all_locked_test_instance_ids: set[str],
) -> tuple[pd.DataFrame, int]:
    """Post-lock check: reject foreign IDs and require exact 1:1 coverage of every eligible locked-test pair."""
    if sup_df.empty:
        raise RuntimeError("No eligible permitted locked_test rows exist in the manifest.")

    # Reject any prediction rows belonging outside locked_test
    foreign_ids = set(validated_preds["instance_id"]) - all_locked_test_instance_ids
    if foreign_ids:
        raise LockedTestGuardError(
            f"Locked-test predictions contain {len(foreign_ids)} non-locked-test instance_id(s): "
            f"{sorted(foreign_ids)[:5]}"
        )

    # Strict exact coverage: every eligible (instance_id, target_id) MUST have exactly one prediction
    sup = sup_df.copy()
    sup["instance_id"] = sup["instance_id"].astype(str)
    sup["target_id"] = sup["target_id"].astype(str)
    expected_keys = set(zip(sup["instance_id"], sup["target_id"]))
    actual_keys = set(zip(validated_preds["instance_id"], validated_preds["target_id"]))
    missing_keys = sorted(expected_keys - actual_keys)
    if missing_keys:
        raise ValueError(
            f"Locked-test predictions missing {len(missing_keys)} eligible (instance_id, target_id) pair(s): "
            f"{missing_keys[:5]}"
        )
    ignored_non_eligible = len(actual_keys - expected_keys)

    joined = sup.merge(validated_preds, on=["instance_id", "target_id"], how="left", validate="one_to_one")
    if joined["prob"].isna().any():
        raise ValueError("Unexpected missing probability after strict locked-test coverage join.")
    return joined, int(ignored_non_eligible)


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
    manifest_df: pd.DataFrame | None,
    cross_split_candidates_df: pd.DataFrame | None,
    output_dir: Path,
    dataset_manifest_sha256: str,
    checkpoint_path: Path,
    label_policy_path: Path,
    selection_policy_path: Path,
    preprocessing_config_path: Path,
    bootstrap_replicates: int = 1000,
    seed: int = 202604,
    check_live_code_fingerprint: bool = True,
    manifest_loader: Callable[[], pd.DataFrame] | None = None,
    cross_split_candidates_loader: Callable[[], pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Execute the single pre-registered report-only locked-test evaluation (Master Plan Section 9.9).

    Strict sequencing:
    1. Validate permit, artifacts, and prediction schema/duplicates/numeric ranges WITHOUT reading locked-test labels.
    2. Atomically acquire the non-overridable local release-level lock (`O_CREAT | O_EXCL`).
    3. ONLY AFTER lock acquisition, read locked-test labels/eligibility, reject foreign IDs, and enforce exact coverage.
    4. Run evaluation and persist outputs; ANY failure after step 2 leaves the lock occupied permanently.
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

    # Step 1: Validate prediction structure & values WITHOUT touching manifest_df or locked-test labels/eligibility
    if local_lock_path.exists():
        raise LockedTestGuardError(
            f"One-shot locked-test local lock already exists at {local_lock_path}. Re-execution is strictly forbidden."
        )
    if manifest_df is None and manifest_loader is None:
        raise ValueError("Supply either manifest_df or manifest_loader.")
    validated_preds = _validate_prediction_schema_and_values(predictions_df)

    # Step 2: Atomically acquire the canonical local release-level lock BEFORE any locked-test label access
    started_at = utc_now_iso()
    reserve_record = {
        "status": "in_progress",
        "executed_at_utc": started_at,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "model_checkpoint_sha256": permit.model_checkpoint_sha256,
        "preprocessing_fingerprint": computed_pp_fp,
        "output_dir": str(output_dir.resolve()),
        "lock_scope": LOCK_SCOPE,
        "cross_machine_guaranteed": False,
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "pid": os.getpid(),
        "limitation": LOCK_LIMITATION_NOTE,
    }
    _atomic_create_lockfile(release_lock_path, reserve_record)
    local_lock_created = False
    try:
        _atomic_create_lockfile(local_lock_path, reserve_record)
        local_lock_created = True

        # Step 3: ONLY NOW read locked-test labels/eligibility, reject foreign IDs, and enforce exact 1:1 coverage
        mf = manifest_loader() if manifest_loader is not None else manifest_df
        assert mf is not None
        cs_df = (
            cross_split_candidates_loader()
            if cross_split_candidates_loader is not None
            else cross_split_candidates_df
        )
        all_lt_ids = set(mf.loc[mf["split_role"] == "locked_test", "instance_id"].astype(str))
        lt_mf = mf[
            (mf["split_role"] == "locked_test") & (mf["formal_use_status"] == "permitted")
        ].copy()
        is_pos = lt_mf["target_state"] == "1"
        is_cneg = (lt_mf["bag_state"] == "0") & lt_mf["clean_negative_eligible"]
        sup = lt_mf[is_pos | is_cneg].copy()
        sup["y"] = np.where(sup["target_state"] == "1", 1, 0)
        joined, ignored_non_eligible_rows = _join_and_validate_locked_test_coverage(
            validated_preds, sup, all_lt_ids
        )

        # Step 4: Run evaluation and persist results
        cand_excl_ids = set(joined.loc[joined["possible_overlap_cross_split"].astype(bool), "instance_id"].astype(str))
        lt_all_ids = set(joined["instance_id"].astype(str))
        if cs_df is not None and not cs_df.empty:
            for r in cs_df.itertuples(index=False):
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
            "lock_persistence": {
                "lock_scope": LOCK_SCOPE,
                "cross_machine_guaranteed": False,
                "limitation": LOCK_LIMITATION_NOTE,
            },
            "coverage": {
                "eligible_pairs_evaluated": int(len(joined)),
                "ignored_non_eligible_locked_test_rows": int(ignored_non_eligible_rows),
            },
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
            **reserve_record,
            "status": "completed",
            "completed_at_utc": utc_now_iso(),
            "predictions_sha256": payload["predictions_sha256"],
        }
        atomic_write_json(release_lock_path, final_lock_record)
        atomic_write_json(local_lock_path, final_lock_record)
        _fsync_dir_best_effort(release_lock_path.parent)
        _fsync_dir_best_effort(local_lock_path.parent)
    except BaseException as exc:
        # Fail-closed: leave both lockfiles permanently occupied so locked_test cannot be retried/cherry-picked.
        failed_record = {
            **reserve_record,
            "status": "failed_after_access",
            "failed_at_utc": utc_now_iso(),
            "error": str(exc),
        }
        atomic_write_json(release_lock_path, failed_record)
        _fsync_dir_best_effort(release_lock_path.parent)
        if local_lock_created:
            atomic_write_json(local_lock_path, failed_record)
            _fsync_dir_best_effort(local_lock_path.parent)
        raise

    md = [
        "# BioCASE Phase 10 — Final Locked-Test Evaluation (One-Shot Report-Only)",
        "",
        f"- **Executed At UTC:** `{payload['executed_at_utc']}`",
        f"- **Release Lock:** `{release_lock_path}` (`scope={LOCK_SCOPE}`, `cross_machine_guaranteed=False`)",
        f"- **Eligible Pairs Evaluated:** `{payload['coverage']['eligible_pairs_evaluated']}` (ignored non-eligible locked-test rows: `{payload['coverage']['ignored_non_eligible_locked_test_rows']}`)",
        f"- **Model Checkpoint SHA-256:** `{permit.model_checkpoint_sha256}`",
        f"- **Full-Set Macro-AP:** `{sens['full_set']['macro_average_precision']}` (95% cluster-bootstrap CI: `[{ci.get('macro_ap', {}).get('ci_low')}, {ci.get('macro_ap', {}).get('ci_high')}]`)",
        f"- **Candidate-Overlap-Excluded Macro-AP:** `{sens['candidate_overlap_excluded_sensitivity']['macro_average_precision']}` (excluded instances=`{sens['excluded_instance_count']}`)",
        "",
        "## Lock Persistence Limitation",
        "",
        f"- {LOCK_LIMITATION_NOTE}",
        "",
        "## Claim Boundaries",
        "",
        *[f"- {b}" for b in payload["claim_boundaries"]],
        "",
    ]
    atomic_write_text(output_dir / "locked_test_model_card.md", "\n".join(md))
    return payload
