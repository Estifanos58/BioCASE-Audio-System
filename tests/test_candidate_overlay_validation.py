import hashlib
import json

import pandas as pd
import pytest

from biocase_training.data.candidate_validation import validate_fixed_assignment, verify_candidate_rows
from biocase_training.data.grouping_overlay import load_grouping_overlay
from biocase_training.labels.policy import PolicyBlockedError
from biocase_training.training.trainer import verify_all_training_gates


def test_fixed_assignment_rejects_missing_duplicate_and_changed_parent():
    groups = pd.DataFrame({"overlay_group_id": list("abcde"), "overlay_development_fold": range(5)})
    mapping = groups.assign(candidate_fold=range(5))
    validate_fixed_assignment(groups, mapping)
    for bad in (mapping.iloc[:-1], pd.concat([mapping, mapping.iloc[:1]]),
                mapping.assign(overlay_development_fold=0), mapping.assign(candidate_fold=0)):
        with pytest.raises(ValueError):
            validate_fixed_assignment(groups, bad)
    with pytest.raises(ValueError):
        validate_fixed_assignment(groups, mapping, n_folds=4)


def test_candidate_oof_requires_exact_recording_group_role_and_label():
    eligible = pd.DataFrame({"instance_id": ["a", "b"], "target_id": ["t", "t"],
        "overlay_group_id": ["g", "h"], "overlay_development_fold": [0, 1],
        "split_role": ["train", "validation"], "training_y": [1, 0]})
    oof = eligible.rename(columns={"training_y": "y"})
    verify_candidate_rows(oof, eligible)
    for bad in (oof.iloc[:1], oof.assign(y=0), oof.assign(overlay_development_fold=0),
                pd.concat([oof, oof.iloc[:1]])):
        with pytest.raises(ValueError):
            verify_candidate_rows(bad, eligible)


def test_overlay_requires_explicit_development_audit_and_checks_hash(tmp_path):
    assignments = tmp_path / "overlay_group_assignments.parquet"
    pd.DataFrame({"instance_id": ["i"], "overlay_group_id": ["g"],
        "overlay_development_fold": [0], "split_role": ["train"]}).to_parquet(assignments)
    manifest = {"status": "UNAPPROVED", "active": False, "owner_approved": False,
        "parent_dataset_manifest_sha256": "parent",
        "artifacts_sha256": {assignments.name: hashlib.sha256(assignments.read_bytes()).hexdigest()}}
    (tmp_path / "overlay_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(PermissionError):
        load_grouping_overlay(tmp_path, development_only=True)
    with pytest.raises(PermissionError):
        load_grouping_overlay(tmp_path, allow_unapproved_candidate=True)
    frame, _ = load_grouping_overlay(tmp_path, development_only=True, allow_unapproved_candidate=True,
                                    expected_parent_manifest_sha256="parent")
    assert len(frame) == 1
    assignments.write_bytes(b"corrupt")
    with pytest.raises(AssertionError):
        load_grouping_overlay(tmp_path, development_only=True, allow_unapproved_candidate=True)


def test_candidate_policies_cannot_authorize_training(tmp_path):
    from pathlib import Path
    import yaml
    active = Path("configs/training/v2_xc_primary")
    for path in active.glob("*.yaml"):
        data = yaml.safe_load(path.read_text(encoding="utf8"))
        data["metadata"].update(owner_approved=False, approved_by=None, approval_date=None)
        (tmp_path / path.name).write_text(yaml.safe_dump(data), encoding="utf8")
    with pytest.raises(PolicyBlockedError):
        verify_all_training_gates(tmp_path, phase="phase_4_task_trained")
