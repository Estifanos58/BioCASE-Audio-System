"""Content checks for the unapproved proposal. No dataset access."""
import json
from pathlib import Path

import yaml

from biocase_training.registry.run_registry import sha256_file
from biocase_training.shortcuts.suite import load_suite
from biocase_training.training.trainer import verify_all_training_gates
from biocase_training.labels.policy import PolicyBlockedError
import pytest

ROOT = Path("proposals/biocase_v2_1_0")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_proposal_inventory_and_parent_lineage():
    inventory = read(ROOT / "package_inventory.json")
    for name, digest in inventory["artifacts_sha256"].items():
        assert sha256_file(ROOT / name) == digest, name
    overlay = read(ROOT / "grouping_overlay/overlay_manifest.json")
    assert overlay["active"] is False and overlay["owner_approved"] is False
    assert sha256_file(Path(overlay["parent_overlay_path"]) / "overlay_manifest.json") == overlay["parent_overlay_manifest_sha256"]
    for name, digest in overlay["artifacts_sha256"].items():
        assert sha256_file(ROOT / "grouping_overlay" / name) == digest
    assert sha256_file(ROOT / "grouping_overlay/group_folds.csv") == overlay["assignment_sha256"]
    for name, digest in inventory["policy_hashes"].items():
        path = ROOT / "policies" / (name + ".yaml")
        assert sha256_file(path) == digest
        assert yaml.safe_load(path.read_text(encoding="utf8"))["metadata"]["owner_approved"] is False
    with pytest.raises(PolicyBlockedError):
        verify_all_training_gates(ROOT / "policies", phase="phase_4_task_trained")


def test_active_policies_unchanged_and_candidate_changes_are_bindings_only():
    inv = read(ROOT / "policy_inventory.json")
    for name, digest in inv["active_training_policy_hashes"].items():
        parent_path = Path("configs/training/v2_xc_primary") / (name + ".yaml")
        assert sha256_file(parent_path) == digest
        parent = yaml.safe_load(parent_path.read_text(encoding="utf8"))
        candidate = yaml.safe_load((ROOT / "policies" / (name + ".yaml")).read_text(encoding="utf8"))
        parent.pop("metadata")
        candidate.pop("metadata")
        allowed = {"development_cv_policy": {"grouping_overlay_path", "grouping_overlay_version", "overlay_manifest_sha256"},
                   "selection_policy": {"grouping_overlay_version"}}.get(name, set())
        assert {k: v for k, v in parent.items() if k not in allowed} == {
            k: v for k, v in candidate.items() if k not in allowed}


def test_proposal_support_and_shortcut_evidence():
    audit = read(ROOT / "phase_1_5_candidate_audit.json")
    assert audit["training_authorization"] == "NOT_AUTHORIZED"
    rows = audit["within_xc_fold_support"]
    assert len(rows) == 30
    assert len({(r["target_id"], r["development_fold"], r["partition"]) for r in rows}) == 30
    assert all(r["pos_groups"] >= 4 and r["clean_neg_groups"] >= 20
               and r["pos_hours"] >= 0.01 and r["clean_neg_hours"] >= 0.10 for r in rows)
    assert not audit["candidate_support_failures"]
    path = ROOT / "shortcut_baselines/within_xc_shortcut_suite.json"
    suite = read(path)
    # This preserved projection predates the current code fingerprint.
    assert suite["status"] == "complete" and len(suite["components"]) == 10
    for component in suite["components"].values():
        assert sha256_file(path.parent / component["oof"]) == component["oof_sha256"]
        assert sha256_file(path.parent / component["audit"]) == component["audit_sha256"]
