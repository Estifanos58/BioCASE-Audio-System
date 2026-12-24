"""Refresh promoted evidence metadata without fitting or rewriting OOF predictions.

Run on a clean checkout after committing the correction source. The approved
policies, overlay and historical candidate evidence are never written.
"""
from pathlib import Path
import json

import validate_stratified_overlay_proposal as base
from promote_v210_owner_approval import (
    OLD, OLD_INVENTORY, CONFIG, OVERLAY, REPORT, revision_fingerprint,
)
from biocase_training.registry.historical_evidence import (
    historical_provenance, historical_phase_audit, rebind_historical_audit,
)
from biocase_training.registry.run_registry import (
    get_git_commit, get_training_code_fingerprint, is_git_dirty, sha256_file,
)
from biocase_training.shortcuts.suite import SPECS, load_suite, write_suite


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    if is_git_dirty() is not False:
        raise ValueError("Evidence refresh requires a clean committed source revision.")
    source, fp = get_git_commit(), get_training_code_fingerprint()
    base.require_hash(OLD / "package_inventory.json", OLD_INVENTORY)
    historical = read(OLD / "package_inventory.json")
    if revision_fingerprint(historical["source_git_commit"]) != historical["code_fingerprint"]:
        raise ValueError("Historical source fingerprint mismatch.")
    for name, digest in historical["artifacts_sha256"].items():
        base.require_hash(OLD / name, digest)
    inventory = read(REPORT / "package_inventory.json")
    for name, digest in inventory["artifacts_sha256"].items():
        base.require_hash(Path(name), digest)
    if inventory["approved_candidate_inventory_sha256"] != OLD_INVENTORY:
        raise ValueError("Approved candidate inventory mismatch.")
    overlay_sha = sha256_file(OVERLAY / "overlay_manifest.json")
    if overlay_sha != inventory["overlay_manifest_sha256"]:
        raise ValueError("Approved overlay mismatch.")
    for name, digest in inventory["policy_hashes"].items():
        base.require_hash(CONFIG / f"{name}.yaml", digest)
    core = {k: v for k, v in inventory["policy_hashes"].items() if k != "cross_target_experiment_policy"}
    sc = REPORT / "shortcut_baselines"
    old_suite = read(OLD / "shortcut_baselines/within_xc_shortcut_suite.json")
    for name in SPECS:
        entry = old_suite["components"][name]
        base.require_hash(sc / entry["oof"], entry["oof_sha256"])
        base.require_hash(OLD / "shortcut_baselines" / entry["oof"], entry["oof_sha256"])
    provenance = {
        "dataset_release_id": inventory["dataset_release_id"],
        "dataset_manifest_sha256": inventory["dataset_manifest_sha256"],
        "dataset_schema_version": "1.4", "policy_versions_and_hashes": core,
        "grouping_overlay_version": "2.1.0", "overlay_manifest_sha256": overlay_sha,
        "generation_provenance": historical_provenance(),
    }
    for name in SPECS:
        audit = rebind_historical_audit(name, policy_hashes=core, overlay_sha=overlay_sha, overlay_version="2.1.0")
        base.write_json(sc / f"{name}_oof_audit.json", audit)
    suite = write_suite(sc, provenance, generated=set(SPECS))
    load_suite(suite, {k: v for k, v in provenance.items() if k != "generation_provenance"})
    sensitivity = read(REPORT / "group_balanced_sensitivity.json")
    if sensitivity["components"] != read(OLD / "group_balanced_sensitivity.json")["components"]:
        raise ValueError("Historical sensitivity values changed.")
    sensitivity.update(code_fingerprint=historical["code_fingerprint"], validation_code_fingerprint=fp,
        generation_provenance=historical_provenance(), shortcut_suite_sha256=sha256_file(suite),
        policy_versions_and_hashes=core)
    base.write_json(REPORT / "group_balanced_sensitivity.json", sensitivity)
    phase_path = REPORT / "data_adequacy/phase_1_5_data_adequacy.json"
    phase = read(phase_path)
    original = historical_phase_audit()
    for key in ("within_xc_fold_support", "all_cohort_validation_and_complement_support", "support_failures"):
        if phase.get(key) != original.get(key):
            raise ValueError(f"Historical Phase 1.5 support changed: {key}")
    phase.pop("source_git_dirty", None)
    phase.update(training_code_fingerprint=original["training_code_fingerprint"],
        source_git_commit=original["source_git_commit"],
        generation_provenance=historical_provenance(), validation_code_fingerprint=fp,
        validation_source_git_commit=source, validation_source_git_dirty=False,
        shortcut_suite_manifest_sha256=sha256_file(suite))
    if phase["gate_status"] != "blocked_training_not_authorized" or phase["training_authorized"] is not False:
        raise ValueError("Training authorization changed.")
    base.write_json(phase_path, phase)
    inventory.update(source_git_commit=source, code_fingerprint=fp, generation_provenance=historical_provenance())
    inventory["artifacts_sha256"] = {name: sha256_file(Path(name)) for name in inventory["artifacts_sha256"]}
    base.write_json(REPORT / "package_inventory.json", inventory)
    print(f"Historical evidence retained: {historical['code_fingerprint']}; validation: {fp}; revision: {source}")


if __name__ == "__main__":
    main()
