"""Materialize and rebind the fixed v2.1.0 proposal without fitting any model."""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import validate_stratified_overlay_proposal as previous
from generate_stratified_candidates import phase15_global_support
from biocase_training.data.candidate_materialization import materialize_fixed_overlay
from biocase_training.data.candidate_validation import verify_candidate_rows
from biocase_training.data.grouping_overlay import load_grouping_overlay
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.evaluation.group_sensitivity import group_balanced_sensitivity
from biocase_training.labels.policy import DEFAULT_TARGETS, derive_training_masks, load_training_label_policy, load_development_cv_policy
from biocase_training.registry.run_registry import get_git_commit, get_training_code_fingerprint, is_git_dirty, sha256_file
from biocase_training.release.development_reader import DevelopmentAuditReader
from biocase_training.shortcuts.baselines import build_phase_1_5_data_adequacy_report, check_xc_fold_support, xc_fold_support
from biocase_training.shortcuts.suite import SPECS, load_suite, validate_policy_features, write_suite
from biocase_training.labels.policy import load_shortcut_policy
from biocase_training.training.mil_runner import build_baseline_oof_audit
from biocase_training.training.trainer import verify_all_training_gates

OLD = Path("proposals/biocase_v2_1_0")
OUT = Path("proposals/biocase_v2_1_0_complete")
OLD_SHA = "88d3f8ab2322ed3204cb27cd67de449ae32dfcf7eda0e676c22fe545d9344381"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    args = parser.parse_args()
    if OUT.exists() or OUT.resolve().is_relative_to(args.release_root.resolve()) or is_git_dirty() is not False:
        raise ValueError("Generate into a new proposal directory from clean committed source.")
    source, fp = get_git_commit(), get_training_code_fingerprint()
    previous.require_hash(previous.PARENT / "overlay_manifest.json", previous.PARENT_SHA)
    previous.require_hash(OLD / "grouping_overlay/overlay_manifest.json", OLD_SHA)
    previous.require_hash(previous.FIXED / "group_folds.csv", previous.ASSIGN_SHA)
    previous.require_hash(previous.FIXED / "candidate_manifest.json", previous.FIXED_SHA)
    _, parent_info = load_grouping_overlay(previous.PARENT, expected_parent_manifest_sha256=previous.DATA_SHA,
                                           require_parent_match=True, development_only=True)
    reader = DevelopmentAuditReader(args.release_root)
    info = reader.preflight()
    if (info.run_id, info.manifest_sha256, info.schema_version) != (previous.RELEASE, previous.DATA_SHA, "1.4"):
        raise ValueError("Dataset lineage mismatch.")
    active = verify_all_training_gates(previous.ACTIVE, info.run_id, info.schema_version,
                                      phase="phase_4_task_trained", require_pretrained_checkpoint=False)
    mapping = pd.read_csv(previous.FIXED / "group_folds.csv")
    # This parquet is grouping metadata only. Non-identity columns are copied opaquely.
    parent = pq.read_table(previous.PARENT / "overlay_group_assignments.parquet")
    complete, integrity = materialize_fixed_overlay(parent, mapping)
    OUT.mkdir(parents=True)
    overlay = OUT / "grouping_overlay"
    overlay.mkdir()
    pq.write_table(complete, overlay / "overlay_group_assignments.parquet")
    for name in ("rw_token_verification.json", "rw_cohort_adequacy.json"):
        shutil.copyfile(previous.PARENT / name, overlay / name)
    shutil.copyfile(previous.FIXED / "group_folds.csv", overlay / "group_folds.csv")
    shutil.copyfile(previous.FIXED / "candidate_manifest.json", overlay / "allocation_manifest.json")
    integrity["assignment_parquet_sha256"] = sha256_file(overlay / "overlay_group_assignments.parquet")
    integrity["parent_overlay_manifest_sha256"] = previous.PARENT_SHA
    integrity["parent_assignment_sha256"] = parent_info["artifacts_sha256"]["overlay_group_assignments.parquet"]
    integrity["fixed_assignment_sha256"] = previous.ASSIGN_SHA
    previous.write_json(overlay / "materialization_audit.json", integrity)
    # Verify the persisted parquet, including opaque metadata and schema.
    persisted = pq.read_table(overlay / "overlay_group_assignments.parquet")
    if not persisted.equals(complete, check_metadata=True):
        raise ValueError("Serialized overlay differs from materialized metadata.")
    projection, _ = load_grouping_overlay(OLD / "grouping_overlay", expected_parent_manifest_sha256=previous.DATA_SHA,
                                          development_only=True, allow_unapproved_candidate=True)
    dev = persisted.filter(pc.is_in(persisted["split_role"],
        value_set=pa.array(["train", "validation"], type=persisted["split_role"].type))).to_pandas()
    if not dev.reset_index(drop=True).equals(projection[dev.columns].reset_index(drop=True)):
        raise ValueError("Final development projection differs from the reviewed fixed candidate.")
    old_manifest = json.loads((OLD / "grouping_overlay/overlay_manifest.json").read_text(encoding="utf8"))
    old_manifest.update(source_git_commit=source, code_fingerprint=fp, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        assignment_scope="complete parent metadata with fixed development fold replacement",
        supersedes_projection_manifest_sha256=OLD_SHA,
        artifacts_sha256={p.name: sha256_file(p) for p in sorted(overlay.iterdir())})
    previous.write_json(overlay / "overlay_manifest.json", old_manifest)
    overlay_sha = sha256_file(overlay / "overlay_manifest.json")
    verified, _ = load_grouping_overlay(overlay, expected_parent_manifest_sha256=previous.DATA_SHA,
        require_parent_match=True, allow_unapproved_candidate=True, full_candidate_metadata=True)
    if len(verified) != len(parent):
        raise ValueError("Incomplete independently loaded overlay.")
    previous.OUTPUT = OUT
    hashes = previous.make_policies(OUT / "policies", overlay_sha)
    core_hashes = {k: v for k, v in hashes.items() if k != "cross_target_experiment_policy"}
    lp, _ = load_training_label_policy(OUT / "policies/training_label_policy.yaml", require_approved=False)
    cv, _ = load_development_cv_policy(OUT / "policies/development_cv_policy.yaml", require_approved=False)
    shortcut, _ = load_shortcut_policy(OUT / "policies/shortcut_policy.yaml", require_approved=False)
    validate_policy_features(shortcut)
    candidate = build_recording_target_manifest(reader, overlay_dir=overlay,
        expected_parent_manifest_sha256=previous.DATA_SHA, allow_unapproved_candidate=True)
    eligible = derive_training_masks(candidate, lp, role_filter="eval_only")
    eligible = eligible[eligible.training_loss_mask.gt(0)].copy()
    xc = eligible[eligible.source_cohort.eq("xeno-canto")].copy()
    support = xc_fold_support(eligible, "overlay_group_id", "overlay_development_fold", DEFAULT_TARGETS)
    failures = check_xc_fold_support(support, cv.minimum_within_xc_positive_groups_per_target_fold,
                                     cv.minimum_within_xc_negative_groups_per_target_fold, DEFAULT_TARGETS)
    global_support, global_failures = phase15_global_support(candidate, "overlay_development_fold", 5, lp, cv)
    failures.extend(global_failures)
    for r in support:
        if r["pos_hours"] < cv.minimum_positive_hours_per_target_fold or r["clean_neg_hours"] < cv.minimum_negative_hours_per_target_fold:
            failures.append(f"XC duration floor: {r['target_id']} {r['development_fold']} {r['partition']}")
    sc = OUT / "shortcut_baselines"
    sc.mkdir()
    provenance = {"dataset_release_id": previous.RELEASE, "dataset_manifest_sha256": previous.DATA_SHA,
        "dataset_schema_version": "1.4", "policy_versions_and_hashes": core_hashes,
        "grouping_overlay_version": "2.1.0", "overlay_manifest_sha256": overlay_sha}
    old_sc = OLD / "shortcut_baselines"
    old_inventory = json.loads((OLD / "package_inventory.json").read_text(encoding="utf8"))
    for name, digest in old_inventory["artifacts_sha256"].items():
        previous.require_hash(OLD / name, digest)
    old_prov = json.loads((old_sc / "within_xc_shortcut_suite.json").read_text(encoding="utf8"))
    if old_prov["status"] != "complete" or set(old_prov["components"]) != set(SPECS):
        raise ValueError("Historical shortcut suite is incomplete.")
    sensitivities = {}
    for name in SPECS:
        old_oof = old_sc / f"{name}_oof.parquet"
        frame = pd.read_parquet(old_oof)
        verify_candidate_rows(frame, xc)
        shutil.copyfile(old_oof, sc / old_oof.name)
        old_audit = json.loads((old_sc / f"{name}_oof_audit.json").read_text(encoding="utf8"))
        entry = old_prov["components"][name]
        if (entry["oof_sha256"] != sha256_file(old_oof)
            or entry["audit_sha256"] != sha256_file(old_sc / f"{name}_oof_audit.json")
            or old_audit["code_fingerprint"] != old_inventory["code_fingerprint"]):
            raise ValueError(f"Historical shortcut provenance mismatch: {name}")
        audit = build_baseline_oof_audit(frame, name, old_audit["baseline_config"], previous.RELEASE,
            previous.DATA_SHA, "1.4", core_hashes, oof_predictions_sha256=sha256_file(sc / old_oof.name),
            grouping_overlay_version="2.1.0", overlay_manifest_sha256=overlay_sha,
            group_key="overlay_group_id", fold_col="overlay_development_fold")
        previous.write_json(sc / f"{name}_oof_audit.json", audit)
        sensitivities[name] = group_balanced_sensitivity(frame)
    suite = write_suite(sc, provenance, generated=set(SPECS))
    load_suite(suite, provenance)
    shutil.copyfile(old_sc / "shortcut_baselines_summary.json", sc / "shortcut_baselines_summary.json")
    previous.write_json(OUT / "group_balanced_sensitivity.json", {
        "status": "diagnostic_only", "overlay_manifest_sha256": overlay_sha,
        "shortcut_suite_sha256": sha256_file(suite), "code_fingerprint": fp,
        "composite_shortcut_gate": "not_evaluated_without_model_oof", "components": sensitivities})
    payload, _ = build_phase_1_5_data_adequacy_report(reader, candidate,
        approved_label_policy=False, all_required_policies_approved=False, phase_4_policies_approved=False,
        min_pos_groups_per_fold=cv.minimum_positive_groups_per_target_fold,
        min_neg_groups_per_fold=cv.minimum_negative_groups_per_target_fold,
        min_pos_hours_per_fold=cv.minimum_positive_hours_per_target_fold,
        min_neg_hours_per_fold=cv.minimum_negative_hours_per_target_fold,
        dataset_manifest_sha256=previous.DATA_SHA, policy_hashes=core_hashes, group_col="overlay_group_id",
        fold_col="overlay_development_fold", grouping_overlay_version="2.1.0", overlay_manifest_sha256=overlay_sha,
        xc_support=support, xc_min_pos=cv.minimum_within_xc_positive_groups_per_target_fold,
        xc_min_neg=cv.minimum_within_xc_negative_groups_per_target_fold, xc_targets=DEFAULT_TARGETS,
        shortcut_suite_verified=True)
    for k in ("gate_status", "phase_4_ready", "phase_5_pretrained_ready", "approved_label_policy",
              "all_required_policies_approved", "phase_4_policies_approved"):
        payload.pop(k, None)
    payload.update(status="UNAPPROVED_CANDIDATE", training_authorization="NOT_AUTHORIZED",
        owner_approval="PENDING", candidate_support_passes=not failures and not payload["support_failures"],
        candidate_support_failures=failures, all_cohort_validation_and_complement_support=global_support,
        source_git_commit=source, training_code_fingerprint=fp, dataset_release_id=previous.RELEASE,
        dataset_schema_version="1.4", shortcut_suite_manifest_sha256=sha256_file(suite),
        composite_shortcut_gate="not_evaluated_without_model_oof")
    previous.write_json(OUT / "phase_1_5_candidate_audit.json", payload)
    shutil.copyfile(OLD / "composition.json", OUT / "composition.json")
    previous.write_json(OUT / "policy_inventory.json", {"status": "UNAPPROVED", "active": False,
        "candidate_hashes": hashes, "active_training_policy_hashes": active, "overlay_manifest_sha256": overlay_sha})
    previous.write_json(OUT / "package_inventory.json", {"status": "UNAPPROVED", "active": False,
        "source_git_commit": source, "code_fingerprint": fp, "dataset_release_id": previous.RELEASE,
        "dataset_manifest_sha256": previous.DATA_SHA, "overlay_manifest_sha256": overlay_sha,
        "assignment_sha256": previous.ASSIGN_SHA, "policy_hashes": hashes,
        "artifacts_sha256": {p.relative_to(OUT).as_posix(): sha256_file(p) for p in sorted(OUT.rglob("*")) if p.is_file()}})
    print("Materialized candidate; support failures:", failures, "overlay:", overlay_sha)


if __name__ == "__main__":
    main()
