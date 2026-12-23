"""Evaluate one fixed label-blind allocation. Never writes the approved overlay."""
import argparse
import json
from pathlib import Path

from biocase_training.data.fold_reallocation import propose_folds
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.labels.policy import DEFAULT_TARGETS, derive_training_masks, load_development_cv_policy, load_training_label_policy
from biocase_training.registry.run_registry import atomic_write_json, get_git_commit, get_training_code_fingerprint, is_git_dirty, sha256_file
from biocase_training.release.development_reader import DevelopmentAuditReader
from biocase_training.shortcuts.baselines import check_xc_fold_support, xc_fold_support
from biocase_training.training.trainer import resolve_effective_overlay_dir, verify_all_training_gates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, default=Path("configs/training/v2_xc_primary"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reader = DevelopmentAuditReader(args.release_root)
    info = reader.preflight()
    if args.output_dir.resolve().is_relative_to(reader.release_root):
        raise ValueError("Output must be outside the dataset release.")
    cv, _ = load_development_cv_policy(args.policy_dir / "development_cv_policy.yaml", require_approved=True)
    if not cv.uses_grouping_overlay():
        raise ValueError("An approved grouping overlay is required.")
    hashes = verify_all_training_gates(args.policy_dir, info.run_id, info.schema_version,
                                       phase="phase_4_task_trained", require_pretrained_checkpoint=False)
    overlay = resolve_effective_overlay_dir(None, cv, command_name="fold sensitivity")
    manifest = build_recording_target_manifest(reader, overlay_dir=overlay,
                                               expected_parent_manifest_sha256=info.manifest_sha256)
    # Only recording identity, existing group/fold and source enter the allocation.
    proposed = propose_folds(manifest[["instance_id", "overlay_group_id", "source_cohort", "overlay_development_fold"]])
    lp, _ = load_training_label_policy(args.policy_dir / "training_label_policy.yaml", require_approved=True)
    masked = derive_training_masks(manifest, lp, role_filter="eval_only")
    eligible = masked[masked["training_loss_mask"] > 0].copy()
    actual = xc_fold_support(eligible, "overlay_group_id", "overlay_development_fold", DEFAULT_TARGETS)
    candidate = eligible.merge(proposed[["overlay_group_id", "proposed_development_fold"]],
                               on="overlay_group_id", validate="many_to_one")
    proposed_support = xc_fold_support(candidate, "overlay_group_id", "proposed_development_fold", DEFAULT_TARGETS)
    floor_p, floor_n = cv.minimum_within_xc_positive_groups_per_target_fold, cv.minimum_within_xc_negative_groups_per_target_fold
    failures = check_xc_fold_support(proposed_support, floor_p, floor_n, DEFAULT_TARGETS)
    actual_failures = check_xc_fold_support(actual, floor_p, floor_n, DEFAULT_TARGETS)
    global_cells = []
    for fold in range(5):
        for target in DEFAULT_TARGETS:
            part = candidate[(candidate["proposed_development_fold"] == fold) & (candidate["target_id"] == target)]
            pos, neg = part[part["training_y"] == 1], part[part["training_y"] == 0]
            cell = {"target_id": target, "fold": fold, "positive_groups": int(pos["overlay_group_id"].nunique()),
                    "negative_groups": int(neg["overlay_group_id"].nunique()),
                    "positive_hours": float(pos.drop_duplicates("instance_id")["decoded_duration_s"].sum() / 3600),
                    "negative_hours": float(neg.drop_duplicates("instance_id")["hard_group_rep_duration_s"].sum() / 3600)}
            global_cells.append(cell)
            if (cell["positive_groups"] < cv.minimum_positive_groups_per_target_fold
                    or cell["negative_groups"] < cv.minimum_negative_groups_per_target_fold
                    or cell["positive_hours"] < cv.minimum_positive_hours_per_target_fold
                    or cell["negative_hours"] < cv.minimum_negative_hours_per_target_fold):
                failures.append(f"Global support below floor: {target} fold {fold}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignment = args.output_dir / "proposed_development_group_folds.parquet"
    proposed.to_parquet(assignment, index=False)
    report = {
        "status": "proposal_requires_owner_approval" if not failures else "proposal_fails_support",
        "method": "Single deterministic greedy allocation balancing recording counts by source cohort; seed 202604. No target labels used for allocation.",
        "approved_overlay_unchanged": True, "owner_approved": False,
        "source_git_commit": get_git_commit(), "source_git_dirty": is_git_dirty(),
        "code_fingerprint": get_training_code_fingerprint(), "dataset_release_id": info.run_id,
        "dataset_manifest_sha256": info.manifest_sha256, "dataset_schema_version": info.schema_version,
        "policy_versions_and_hashes": hashes, "approved_overlay_sha256": cv.overlay_manifest_sha256,
        "proposed_group_map_sha256": sha256_file(assignment),
        "groups_moved": int((proposed["overlay_development_fold"] != proposed["proposed_development_fold"]).sum()),
        "groups_total": len(proposed), "group_splits": 0, "locked_test_roles_changed": False,
        "fold_transition_counts": proposed.groupby(["overlay_development_fold", "proposed_development_fold"]).size().rename("groups").reset_index().to_dict("records"),
        "approved_xc_support": actual, "approved_xc_failures": actual_failures,
        "proposed_xc_support": proposed_support, "proposed_global_support": global_cells,
        "proposed_failures": failures,
        "decision": "Review methodology and approve a new versioned overlay only after full independent leakage and gate review." if not failures
                    else "This fixed allocation fails approved floors. Collect independent XC recording groups; do not tune seeds or lower floors.",
    }
    atomic_write_json(args.output_dir / "fold_reallocation_impact.json", report)
    print(json.dumps({"status": report["status"], "approved_failures": actual_failures, "proposed_failures": failures}, indent=2))


if __name__ == "__main__":
    main()
