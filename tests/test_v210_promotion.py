import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from biocase_training.labels.policy import PolicyBlockedError, load_development_cv_policy, load_cross_target_policy
from biocase_training.registry.run_registry import sha256_file, get_training_code_fingerprint
from biocase_training.shortcuts.suite import load_suite
from biocase_training.training.trainer import (
    resolve_effective_overlay_dir, training_authorization_granted, verify_all_training_gates,
)

CONFIG = Path("configs/training/v2_1_0_xc_primary")
OVERLAY = Path("releases/grouping_overlay_v2_1_0")
REPORT = Path("reports/model_training/v2_1_0")
OLD = Path("proposals/biocase_v2_1_0_complete")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_promoted_lineage_and_hashes():
    inv = read(REPORT / "package_inventory.json")
    assert inv["approved_candidate_inventory_sha256"] == sha256_file(OLD / "package_inventory.json")
    manifest = read(OVERLAY / "overlay_manifest.json")
    assert manifest["active"] is True and manifest["owner_approved"] is True
    assert manifest["approved_by"] == "Estifanos Kebede" and manifest["approval_date"] == "2026-12-23"
    assert manifest["approved_candidate_manifest_sha256"] == "a90133a138d4ddfd2b06cfbbdb358570b0ee916409446a087eb422b95166dd22"
    assert sha256_file(OVERLAY / "group_folds.csv") == inv["assignment_sha256"]
    for name, digest in inv["artifacts_sha256"].items():
        assert sha256_file(Path(name)) == digest, name
    for name, digest in inv["policy_hashes"].items():
        assert sha256_file(CONFIG / f"{name}.yaml") == digest
    cv, _ = load_development_cv_policy(CONFIG / "development_cv_policy.yaml")
    assert resolve_effective_overlay_dir(None, cv) == OVERLAY
    cross, _ = load_cross_target_policy(CONFIG / "cross_target_experiment_policy.yaml")
    assert not cross.enabled and not cross.metadata.owner_approved
    for name, digest in read(OLD / "policy_inventory.json")["active_training_policy_hashes"].items():
        assert sha256_file(Path("configs/training/v2_xc_primary") / f"{name}.yaml") == digest


def test_promoted_evidence_and_training_block():
    inv = read(REPORT / "package_inventory.json")
    pol_inv = read(REPORT / "policy_inventory.json")
    core = {k: v for k, v in inv["policy_hashes"].items() if k != "cross_target_experiment_policy"}
    historical_core = dict(core)
    assert inv["historical_exposure_policy_sha256"] == pol_inv["historical_exposure_policy_sha256"]
    historical_core["exposure_policy"] = inv["historical_exposure_policy_sha256"]
    audit = read(REPORT / "data_adequacy/phase_1_5_data_adequacy.json")
    assert audit["gate_status"] == "blocked_training_not_authorized"
    assert audit["phase_4_ready"] is False and audit["training_authorized"] is False
    assert audit["policy_hashes"] == historical_core
    assert audit["training_code_fingerprint"] == "014561aa7ce06988"
    assert audit["validation_code_fingerprint"] == get_training_code_fingerprint()
    assert audit["overlay_manifest_sha256"] == sha256_file(OVERLAY / "overlay_manifest.json")
    assert len(audit["within_xc_fold_support"]) == 30 and not audit["support_failures"]
    suite = REPORT / "shortcut_baselines/within_xc_shortcut_suite.json"
    assert sha256_file(suite) == audit["shortcut_suite_manifest_sha256"]
    assert len(load_suite(suite, {"dataset_release_id": inv["dataset_release_id"],
        "dataset_manifest_sha256": inv["dataset_manifest_sha256"], "dataset_schema_version": "1.4",
        "policy_versions_and_hashes": historical_core, "grouping_overlay_version": "2.1.0",
        "overlay_manifest_sha256": inv["overlay_manifest_sha256"]})) == 10
    assert verify_all_training_gates(CONFIG, phase="phase_4_task_trained") == core
    for phase in ("phase_5_pretrained_benchmark", "phase_6_teacher_selection",
                  "phase_7_oof_generation", "phase_8_distillation", "phase_10_locked_test"):
        with pytest.raises(PolicyBlockedError):
            verify_all_training_gates(CONFIG, phase=phase)


def test_missing_or_unbound_training_authorization_fails_closed(tmp_path):
    cv = SimpleNamespace(grouping_overlay_version="2.1.0", overlay_manifest_sha256="abc")
    assert not training_authorization_granted(tmp_path, cv, {"policy": "hash"})
    (tmp_path / "training_authorization.yaml").write_text(yaml.safe_dump({
        "training_authorized": True, "metadata": {"owner_approved": True, "approved_by": "test", "approval_date": "test"},
        "authorized_phases": ["phase_4_task_trained"], "overlay_manifest_sha256": "abc",
        "policy_versions_and_hashes": {"policy": "different"}}))
    assert not training_authorization_granted(tmp_path, cv, {"policy": "hash"})
