"""Tests for Phase 2 fail-closed policies, training masks, and Phase 9/Track D/locked-test gates."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from biocase_training.evaluation.metrics import FinalLockedTestPermit, LockedTestGuardError
from biocase_training.export.deployment import HardwareDecisionSpec, HardwareGateBlockedError
from biocase_training.labels.policy import (
    NegativeLabelRule,
    PolicyBlockedError,
    PolicyMetadata,
    PositiveLabelRule,
    TrainingLabelPolicy,
    build_policy_decision_report,
    derive_training_masks,
    load_cross_target_policy,
    load_training_label_policy,
)
from biocase_training.models.optional_transformer.adapter import OptionalTransformerGate
from biocase_training.models.interfaces import ModelContractError
from biocase_training.training.trainer import verify_all_training_gates


def test_recorded_approval_and_external_holds_fail_closed(tmp_path: Path) -> None:
    pol_dir = Path("configs/training")
    with pytest.raises(PolicyBlockedError):
        verify_all_training_gates(pol_dir)  # Phase 5 checkpoints remain unapproved.
    verify_all_training_gates(pol_dir, phase="phase_4_task_trained")
    load_training_label_policy(pol_dir / "training_label_policy.yaml", require_approved=True)
    import yaml
    raw = yaml.safe_load((pol_dir / "training_label_policy.yaml").read_text(encoding="utf-8"))
    raw["metadata"]["owner_approved"] = False
    unapproved = tmp_path / "unapproved.yaml"
    unapproved.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(PolicyBlockedError):
        load_training_label_policy(unapproved, require_approved=True)
    ct, _ = load_cross_target_policy(pol_dir / "cross_target_experiment_policy.yaml")
    assert ct.enabled is False
    summary, _ = build_policy_decision_report(pol_dir)
    assert summary["phase_4_policies_approved"] is True
    assert summary["all_required_approved"] is False


def test_derive_training_masks_preserves_unknown_and_blocks_bad_rows() -> None:
    pol = TrainingLabelPolicy(
        metadata=PolicyMetadata(version="1.0", owner_approved=True, approved_by="owner", approval_date="2026-12-20", source_release_id="r1"),
        allowed_development_roles=["train", "validation"],
        positives=PositiveLabelRule(allowed_label_origins=["folder_and_source_metadata"], allowed_label_strengths=["weak"]),
        negatives=NegativeLabelRule(
            allowed_negative_strata=["environment_clean", "other_bird_clean"],
            authorize_downstream_training_mask_override=True,
        ),
        per_target_loss_weights={"red_billed_quelea": 1.0, "village_weaver": 1.0, "common_bulbul": 1.0},
        balancing_strategy="none",
        incomplete_screen_policy="exclude",
        cross_split_overlap_policy="disclose",
        pretrained_exposure_policy="not_applicable_task_trained",
        unknown_provenance_policy="retain_disclose",
    )
    df = pd.DataFrame(
        [
            # Eligible positive (train, fold 1)
            ("i1", "red_billed_quelea", "1", "1", 1, "folder_and_source_metadata", "weak", "train", 1, "permitted", True, True, "target_positive", False, "xeno-canto", "xeno-canto"),
            # Other target for i1 MUST stay unknown (never negative!)
            ("i1", "village_weaver", "unknown", "unknown", 0, "unresolved", "unresolved", "train", 1, "permitted", True, False, "unknown_not_negative", False, "xeno-canto", "xeno-canto"),
            # Stage 9 clean negative (release loss_mask=0 overridden ONLY in training_loss_mask!)
            ("i2", "red_billed_quelea", "0", "0", 0, "source_metadata", "weak", "train", 1, "permitted", True, True, "environment_clean", False, "github_karolpiczak_esc50", "ESC-50"),
            # Stage 5a weak_negative_eligible BUT quarantined by Stage 9 -> MUST stay masked 0!
            ("i3", "red_billed_quelea", "0", "0", 0, "source_metadata", "weak", "train", 1, "permitted", True, False, "quarantined_contaminated", False, "github_karolpiczak_esc50", "ESC-50"),
            # Screen incomplete -> MUST stay masked 0!
            ("i4", "red_billed_quelea", "0", "0", 0, "source_metadata", "weak", "train", 1, "permitted", False, False, "screen_incomplete", False, "github_karolpiczak_esc50", "ESC-50"),
            # locked_test -> MUST stay masked 0!
            ("i5", "red_billed_quelea", "1", "1", 1, "folder_and_source_metadata", "weak", "locked_test", -1, "permitted", True, False, "target_positive", False, "xeno-canto", "xeno-canto"),
            # Held-out fold 0 -> MUST stay masked 0 during train_split for fold 0!
            ("i6", "red_billed_quelea", "1", "1", 1, "folder_and_source_metadata", "weak", "train", 0, "permitted", True, False, "target_positive", False, "xeno-canto", "xeno-canto"),
            # Non-permitted -> MUST stay masked 0!
            ("i7", "red_billed_quelea", "1", "1", 1, "folder_and_source_metadata", "weak", "train", 1, "pending", True, False, "target_positive", False, "xeno-canto", "xeno-canto"),
        ],
        columns=[
            "instance_id",
            "target_id",
            "target_state",
            "bag_state",
            "release_loss_mask",
            "label_origin",
            "label_strength",
            "split_role",
            "development_fold",
            "formal_use_status",
            "contamination_screen_complete",
            "clean_negative_eligible",
            "negative_stratum",
            "provenance_conflict_flag",
            "source_site",
            "source_dataset",
        ],
    )
    out = derive_training_masks(df, pol, held_out_fold=0, role_filter="train_split")
    assert out["release_loss_mask"].tolist() == [1, 0, 0, 0, 0, 1, 1, 1]  # release mask untouched!
    assert out["training_loss_mask"].tolist() == [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert out.loc[0, "training_y"] == 1.0
    assert out.loc[2, "training_y"] == 0.0
    assert pd.isna(out.loc[1, "training_y"])


def test_label_policy_rejects_non_permitted_and_unimplemented_switches() -> None:
    def _base(**kw: object) -> TrainingLabelPolicy:
        defaults: dict[str, object] = {
            "metadata": PolicyMetadata(
                version="1.0",
                owner_approved=True,
                approved_by="owner",
                approval_date="2026-12-20",
                source_release_id="r1",
                rationale="unit test",
            ),
            "allowed_development_roles": ["train", "validation"],
            "positives": PositiveLabelRule(allowed_label_origins=["folder_and_source_metadata"], allowed_label_strengths=["weak"]),
            "negatives": NegativeLabelRule(
                allowed_negative_strata=["environment_clean"],
                authorize_downstream_training_mask_override=True,
            ),
            "per_target_loss_weights": {"red_billed_quelea": 1.0, "village_weaver": 1.0, "common_bulbul": 1.0},
            "balancing_strategy": "none",
            "incomplete_screen_policy": "exclude",
            "cross_split_overlap_policy": "disclose",
            "pretrained_exposure_policy": "not_applicable_task_trained",
            "unknown_provenance_policy": "retain_disclose",
        }
        defaults.update(kw)
        return TrainingLabelPolicy(**defaults)  # type: ignore[arg-type]

    assert _base().unresolved_decisions() == []

    dummy_df = pd.DataFrame(
        [("i1", "red_billed_quelea", "1", "1", 1, "folder_and_source_metadata", "weak", "train", 1, "permitted", True, True, "target_positive", False)],
        columns=[
            "instance_id", "target_id", "target_state", "bag_state", "release_loss_mask",
            "label_origin", "label_strength", "split_role", "development_fold", "formal_use_status",
            "contamination_screen_complete", "clean_negative_eligible", "negative_stratum", "provenance_conflict_flag",
        ],
    )

    # Non-permitted formal_use_status rejected in policy AND derive_training_masks
    for bad_fu in (["pending"], ["permitted", "pending"], ["permitted", "excluded"], []):
        p = _base(allowed_formal_use_statuses=bad_fu)
        assert any("allowed_formal_use_statuses" in x for x in p.unresolved_decisions())
        with pytest.raises(PolicyBlockedError, match="permitted"):
            derive_training_masks(dummy_df, p)

    # Enabled unimplemented switches rejected explicitly (never silently ignored!)
    for flag in ("allow_silver_window_loss", "allow_human_localized_window_loss", "allow_cross_target_negatives"):
        p = _base(**{flag: True})
        assert any(flag in x for x in p.unresolved_decisions())
        with pytest.raises(PolicyBlockedError, match=flag):
            derive_training_masks(dummy_df, p)


def test_hardware_optional_transformer_and_locked_test_gates() -> None:
    with pytest.raises(HardwareGateBlockedError):
        HardwareDecisionSpec().validate()
    with pytest.raises(ModelContractError):
        OptionalTransformerGate().check()
    with pytest.raises(LockedTestGuardError):
        FinalLockedTestPermit(
            code_fingerprint="a",
            model_checkpoint_sha256="b",
            preprocessing_fingerprint="c",
            label_policy_sha256="d",
            selection_policy_sha256="e",
            thresholds_by_target={},
            preregistered_at_utc="2026-12-20T00:00:00Z",
            owner_confirmed_one_shot=False,
        ).validate()


def test_cli_train_mil_blocks_cleanly_without_traceback(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from biocase_training.cli import main

    import shutil
    import yaml
    policy_dir = tmp_path / "policies"
    shutil.copytree("configs/training", policy_dir)
    policy_path = policy_dir / "training_label_policy.yaml"
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    policy["metadata"]["owner_approved"] = False
    policy_path.write_text(yaml.safe_dump(policy), encoding="utf-8")
    runner = CliRunner()
    res = runner.invoke(
        main,
        ["train-mil", "--release-root", "nonexistent_rel", "--policy-dir", str(policy_dir)],
    )
    assert res.exit_code != 0
    assert "blocked by fail-closed policy gate" in res.output
    assert "Traceback" not in res.output
