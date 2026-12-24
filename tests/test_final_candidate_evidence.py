import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml

from biocase_training.data.candidate_materialization import materialize_fixed_overlay
from biocase_training.data.grouping_overlay import load_grouping_overlay
from biocase_training.labels.policy import PolicyBlockedError
from biocase_training.registry.run_registry import sha256_file
from biocase_training.shortcuts.suite import load_suite
from biocase_training.training.trainer import verify_all_training_gates

ROOT = Path("proposals/biocase_v2_1_0_complete")
OVERLAY = ROOT / "grouping_overlay"
PARENT = Path("releases/grouping_overlay_v2_0_0")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_complete_overlay_matches_fixed_parent_transform():
    manifest = read(OVERLAY / "overlay_manifest.json")
    assert manifest["active"] is False and manifest["owner_approved"] is False
    assert sha256_file(PARENT / "overlay_manifest.json") == manifest["parent_overlay_manifest_sha256"]
    assert sha256_file(OVERLAY / "group_folds.csv") == "b5fe9115d022c62f8c78adef38fe8a88abf47fdee71eabd16c0294867cdaf15e"
    parent = pq.read_table(PARENT / "overlay_group_assignments.parquet")
    expected, audit = materialize_fixed_overlay(parent, pd.read_csv(OVERLAY / "group_folds.csv"))
    actual = pq.read_table(OVERLAY / "overlay_group_assignments.parquet")
    assert expected.equals(actual, check_metadata=True)
    assert audit["nondevelopment_metadata_differences"] == 0
    assert audit["development_cross_fold_groups"] == 0
    with pytest.raises(PermissionError):
        load_grouping_overlay(OVERLAY)
    loaded, _ = load_grouping_overlay(OVERLAY, allow_unapproved_candidate=True, full_candidate_metadata=True)
    assert len(loaded) == len(parent)


def test_final_evidence_and_policy_bindings(monkeypatch):
    inv = read(ROOT / "package_inventory.json")
    for name, digest in inv["artifacts_sha256"].items():
        assert sha256_file(ROOT / name) == digest, name
    overlay_sha = sha256_file(OVERLAY / "overlay_manifest.json")
    assert overlay_sha == inv["overlay_manifest_sha256"]
    for name, digest in inv["policy_hashes"].items():
        path = ROOT / "policies" / f"{name}.yaml"
        assert sha256_file(path) == digest
        assert yaml.safe_load(path.read_text())["metadata"]["owner_approved"] is False
    cv = yaml.safe_load((ROOT / "policies/development_cv_policy.yaml").read_text())
    assert cv["overlay_manifest_sha256"] == overlay_sha
    assert Path(cv["grouping_overlay_path"]) == OVERLAY
    for phase in ("phase_4_task_trained", "phase_5_pretrained_benchmark", "phase_6_teacher_selection",
                  "phase_7_oof_generation", "phase_8_distillation", "phase_10_locked_test"):
        with pytest.raises(PolicyBlockedError):
            verify_all_training_gates(ROOT / "policies", phase=phase)
    audit = read(ROOT / "phase_1_5_candidate_audit.json")
    assert audit["overlay_manifest_sha256"] == overlay_sha and audit["candidate_support_passes"]
    assert len(audit["within_xc_fold_support"]) == 30
    assert len(audit["all_cohort_validation_and_complement_support"]) == 30
    assert "phase_4_ready" not in audit and not audit["support_failures"]
    suite_path = ROOT / "shortcut_baselines/within_xc_shortcut_suite.json"
    suite = read(suite_path)
    # Verify the historical suite against its recorded source fingerprint.
    import biocase_training.shortcuts.suite as suite_module
    monkeypatch.setattr(suite_module, "get_training_code_fingerprint", lambda: inv["code_fingerprint"])
    keys = ("dataset_release_id", "dataset_manifest_sha256", "dataset_schema_version",
            "policy_versions_and_hashes", "grouping_overlay_version", "overlay_manifest_sha256")
    assert len(load_suite(suite_path, {k: suite[k] for k in keys})) == 10
