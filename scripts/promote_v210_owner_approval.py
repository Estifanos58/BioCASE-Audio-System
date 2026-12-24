"""Promote the explicitly approved v2.1.0 package without authorizing execution."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import pandas as pd
import yaml

import validate_stratified_overlay_proposal as base
from generate_stratified_candidates import phase15_global_support
from biocase_training.data.candidate_validation import verify_candidate_rows
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.evaluation.group_sensitivity import group_balanced_sensitivity
from biocase_training.labels.policy import (
    DEFAULT_TARGETS, derive_training_masks, load_cross_target_policy, load_development_cv_policy,
    build_policy_decision_report, load_exposure_policy, load_selection_policy, load_shortcut_policy, load_training_label_policy,
)
from biocase_training.registry.run_registry import get_git_commit, get_training_code_fingerprint, is_git_dirty, sha256_file
from biocase_training.release.development_reader import DevelopmentAuditReader
from biocase_training.shortcuts.baselines import check_xc_fold_support, xc_fold_support
from biocase_training.shortcuts.suite import SPECS, load_suite, validate_policy_features, write_suite
from biocase_training.registry.historical_evidence import historical_provenance, rebind_historical_audit
from biocase_training.training.trainer import resolve_effective_overlay_dir, verify_all_training_gates
from biocase_training.labels.policy import PolicyBlockedError

OLD = Path("proposals/biocase_v2_1_0_complete")
OLD_INVENTORY = "0ebc17b75a4f45a6d81909f26a1c2cc8f789dc3e16086c804c0a4c93d52c6bd8"
OLD_OVERLAY = "a90133a138d4ddfd2b06cfbbdb358570b0ee916409446a087eb422b95166dd22"
CONFIG = Path("configs/training/v2_1_0_xc_primary")
OVERLAY = Path("releases/grouping_overlay_v2_1_0")
REPORT = Path("reports/model_training/v2_1_0")
OWNER, DATE = "Estifanos Kebede", "2026-12-23"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def revision_fingerprint(revision):
    subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"], check=True)
    archive = subprocess.check_output(["git", "archive", revision, "src/biocase_training"])
    h = hashlib.sha256()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        files = sorted((m for m in tar.getmembers() if m.isfile() and m.name.endswith(".py")), key=lambda m: m.name)
        for member in files:
            h.update(member.name.removeprefix("src/biocase_training/").encode())
            h.update(b"\0")
            h.update(tar.extractfile(member).read().replace(b"\r\n", b"\n"))
            h.update(b"\0")
    return h.hexdigest()[:16]


def write_yaml(path, obj):
    path.write_bytes(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True).encode("utf8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    args = parser.parse_args()
    if is_git_dirty() is not False or any(p.exists() for p in (CONFIG, OVERLAY, REPORT)):
        raise ValueError("Promotion requires a clean source revision and new destination paths.")
    source, fp = get_git_commit(), get_training_code_fingerprint()
    base.require_hash(OLD / "package_inventory.json", OLD_INVENTORY)
    base.require_hash(OLD / "grouping_overlay/overlay_manifest.json", OLD_OVERLAY)
    base.require_hash(OLD / "grouping_overlay/group_folds.csv", base.ASSIGN_SHA)
    inv = read(OLD / "package_inventory.json")
    if revision_fingerprint(inv["source_git_commit"]) != inv["code_fingerprint"]:
        raise ValueError("Historical source fingerprint mismatch.")
    for name, digest in inv["artifacts_sha256"].items():
        base.require_hash(OLD / name, digest)
    base.require_hash(base.PARENT / "overlay_manifest.json", base.PARENT_SHA)
    base.require_hash(base.FIXED / "group_folds.csv", base.ASSIGN_SHA)
    for name, digest in read(OLD / "policy_inventory.json")["active_training_policy_hashes"].items():
        base.require_hash(base.ACTIVE / f"{name}.yaml", digest)
    reader = DevelopmentAuditReader(args.release_root)
    info = reader.preflight()
    if (info.run_id, info.manifest_sha256, info.schema_version) != (base.RELEASE, base.DATA_SHA, "1.4"):
        raise ValueError("Dataset lineage mismatch.")

    OVERLAY.mkdir(parents=True)
    for path in (OLD / "grouping_overlay").iterdir():
        if path.name != "overlay_manifest.json":
            shutil.copyfile(path, OVERLAY / path.name)
    manifest = read(OLD / "grouping_overlay/overlay_manifest.json")
    manifest.update(status="APPROVED", active=True, owner_approved=True, approved_by=OWNER, approval_date=DATE,
        approved_package="BioCASE v2.1.0", approved_candidate_manifest_sha256=OLD_OVERLAY,
        approved_candidate_inventory_sha256=OLD_INVENTORY, promotion_source_git_commit=source,
        promotion_code_fingerprint=fp)
    base.write_json(OVERLAY / "overlay_manifest.json", manifest)
    overlay_sha = sha256_file(OVERLAY / "overlay_manifest.json")
    CONFIG.mkdir(parents=True)
    hashes = {}
    for name in base.POLICIES:
        policy = yaml.safe_load((OLD / "policies" / f"{name}.yaml").read_text(encoding="utf8"))
        if name != "cross_target_experiment_policy":
            policy["metadata"].update(owner_approved=True, approved_by=OWNER, approval_date=DATE,
                rationale="Owner-approved BioCASE v2.1.0 fixed five-fold group-stratified development protocol.")
        if name == "development_cv_policy":
            policy.update(grouping_overlay_path=OVERLAY.as_posix(), overlay_manifest_sha256=overlay_sha)
        path = CONFIG / f"{name}.yaml"
        write_yaml(path, policy)
        hashes[name] = sha256_file(path)
    core = {k: v for k, v in hashes.items() if k != "cross_target_experiment_policy"}
    write_yaml(CONFIG / "training_authorization.yaml", {
        "metadata": {"owner_approved": False, "approved_by": None, "approval_date": None},
        "training_authorized": False, "authorized_phases": [],
        "overlay_manifest_sha256": overlay_sha, "policy_versions_and_hashes": core,
        "reason": "Configuration promotion only. Separate explicit owner training authorization required."})
    lp, _ = load_training_label_policy(CONFIG / "training_label_policy.yaml")
    cv, _ = load_development_cv_policy(CONFIG / "development_cv_policy.yaml")
    selection, _ = load_selection_policy(CONFIG / "selection_policy.yaml")
    shortcut, _ = load_shortcut_policy(CONFIG / "shortcut_policy.yaml")
    load_exposure_policy(CONFIG / "exposure_policy.yaml", require_approved_checkpoints=False)
    cross, _ = load_cross_target_policy(CONFIG / "cross_target_experiment_policy.yaml")
    if cross.enabled or cross.metadata.owner_approved:
        raise ValueError("Cross-target experiment must remain disabled and unapproved.")
    validate_policy_features(shortcut)
    resolve_effective_overlay_dir(None, cv, selection_policy=selection)
    try:
        verify_all_training_gates(CONFIG, base.RELEASE, "1.4", phase="phase_4_task_trained",
                                  require_pretrained_checkpoint=False)
    except PolicyBlockedError as exc:
        if "separate owner authorization" not in str(exc):
            raise
    else:
        raise ValueError("Training unexpectedly authorized.")
    records = build_recording_target_manifest(reader, overlay_dir=OVERLAY,
                                               expected_parent_manifest_sha256=base.DATA_SHA)
    eligible = derive_training_masks(records, lp, role_filter="eval_only")
    xc = eligible[eligible.training_loss_mask.gt(0) & eligible.source_cohort.eq("xeno-canto")].copy()
    old_audit = read(OLD / "phase_1_5_candidate_audit.json")
    support = xc_fold_support(xc, "overlay_group_id", "overlay_development_fold", DEFAULT_TARGETS)
    if support != old_audit["within_xc_fold_support"] or check_xc_fold_support(support, 4, 20, DEFAULT_TARGETS):
        raise ValueError("Candidate support changed or failed.")
    global_support, failures = phase15_global_support(records, "overlay_development_fold", 5, lp, cv)
    if failures or global_support != old_audit["all_cohort_validation_and_complement_support"]:
        raise ValueError("All-cohort support changed or failed.")
    sc = REPORT / "shortcut_baselines"
    sc.mkdir(parents=True)
    provenance = {"dataset_release_id": base.RELEASE, "dataset_manifest_sha256": base.DATA_SHA,
        "dataset_schema_version": "1.4", "policy_versions_and_hashes": core,
        "grouping_overlay_version": "2.1.0", "overlay_manifest_sha256": overlay_sha,
        "generation_provenance": historical_provenance()}
    old_sc = OLD / "shortcut_baselines"
    suite = read(old_sc / "within_xc_shortcut_suite.json")
    if (suite["code_fingerprint"] != inv["code_fingerprint"] or suite["status"] != "complete"
            or set(suite["components"]) != set(SPECS) or suite["overlay_manifest_sha256"] != OLD_OVERLAY):
        raise ValueError("Historical suite provenance mismatch.")
    old_sensitivity = read(OLD / "group_balanced_sensitivity.json")
    for name in SPECS:
        entry = suite["components"][name]
        old_oof, old_audit_path = old_sc / entry["oof"], old_sc / entry["audit"]
        base.require_hash(old_oof, entry["oof_sha256"])
        base.require_hash(old_audit_path, entry["audit_sha256"])
        audit = read(old_audit_path)
        if (audit["code_fingerprint"] != inv["code_fingerprint"] or audit["overlay_manifest_sha256"] != OLD_OVERLAY
                or audit["oof_predictions_sha256"] != entry["oof_sha256"]):
            raise ValueError(f"Historical OOF audit mismatch: {name}")
        frame = pd.read_parquet(old_oof)
        verify_candidate_rows(frame, xc)
        if group_balanced_sensitivity(frame) != old_sensitivity["components"][name]:
            raise ValueError(f"Sensitivity reproduction failed: {name}")
        shutil.copyfile(old_oof, sc / old_oof.name)
        rebound = rebind_historical_audit(name, policy_hashes=core, overlay_sha=overlay_sha, overlay_version="2.1.0")
        base.write_json(sc / old_audit_path.name, rebound)
    suite_path = write_suite(sc, provenance, generated=set(SPECS))
    load_suite(suite_path, provenance)
    shutil.copyfile(old_sc / "shortcut_baselines_summary.json", sc / "shortcut_baselines_summary.json")
    old_sensitivity.update(overlay_manifest_sha256=overlay_sha, shortcut_suite_sha256=sha256_file(suite_path),
                           code_fingerprint=inv["code_fingerprint"], validation_code_fingerprint=fp,
                           generation_provenance=historical_provenance(), policy_versions_and_hashes=core)
    base.write_json(REPORT / "group_balanced_sensitivity.json", old_sensitivity)
    shutil.copyfile(OLD / "composition.json", REPORT / "composition.json")
    for key in ("status", "owner_approval", "training_authorization", "candidate_support_passes",
                "candidate_support_failures"):
        old_audit.pop(key, None)
    policy_summary, _ = build_policy_decision_report(CONFIG, base.RELEASE, "1.4")
    unresolved = sum(len(v["unresolved"]) for v in policy_summary["policies"].values()) + len(policy_summary["cross_policy_issues"])
    old_audit.update(gate_status="blocked_training_not_authorized", phase_4_ready=False,
        phase_5_pretrained_ready=False, training_authorized=False, approved_label_policy=True,
        phase_4_policies_approved=policy_summary["phase_4_policies_approved"], phase_4_policy_unresolved_count=0,
        all_required_policies_approved=policy_summary["all_required_approved"], policy_unresolved_count=unresolved,
        policy_hashes=core, overlay_manifest_sha256=overlay_sha,
        generation_provenance=historical_provenance(), validation_code_fingerprint=fp,
        validation_source_git_commit=source, validation_source_git_dirty=False,
        shortcut_suite_manifest_sha256=sha256_file(suite_path),
        release_integrity_scope="manifest and development projection only",
        composite_shortcut_gate="not_evaluated_without_model_oof")
    (REPORT / "data_adequacy").mkdir()
    base.write_json(REPORT / "data_adequacy/phase_1_5_data_adequacy.json", old_audit)
    (REPORT / "data_adequacy/phase_1_5_data_adequacy.md").write_bytes(
        b"# Phase 1.5 v2.1.0\n\nSupport checks pass. Training remains blocked pending separate owner authorization.\n"
        b"Composite shortcut gate: not_evaluated_without_model_oof.\n")
    base.write_json(REPORT / "policy_inventory.json", {"status": "APPROVED_CONFIGURATION",
        "training_authorized": False, "policy_hashes": hashes, "overlay_manifest_sha256": overlay_sha,
        "approved_candidate_manifest_sha256": OLD_OVERLAY, "approved_candidate_inventory_sha256": OLD_INVENTORY})
    paths = [p for root in (CONFIG, OVERLAY, REPORT) for p in root.rglob("*") if p.is_file()]
    base.write_json(REPORT / "package_inventory.json", {"status": "APPROVED_CONFIGURATION",
        "training_authorized": False, "source_git_commit": source, "code_fingerprint": fp,
        "dataset_release_id": base.RELEASE, "dataset_manifest_sha256": base.DATA_SHA,
        "approved_candidate_manifest_sha256": OLD_OVERLAY, "approved_candidate_inventory_sha256": OLD_INVENTORY,
        "overlay_manifest_sha256": overlay_sha, "assignment_sha256": base.ASSIGN_SHA, "policy_hashes": hashes,
        "artifacts_sha256": {p.as_posix(): sha256_file(p) for p in sorted(paths)}})
    print("Configuration promoted; training blocked. Overlay SHA-256:", overlay_sha)


if __name__ == "__main__":
    main()
