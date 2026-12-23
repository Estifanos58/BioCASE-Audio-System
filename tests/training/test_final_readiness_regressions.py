"""Regression tests for final training readiness, provenance/exposure separation, phase gates, and shared locking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from biocase_training.evaluation.locked_test import (
    _resolve_shared_lock_spec,
    run_one_shot_locked_test_evaluation,
)
from biocase_training.evaluation.metrics import FinalLockedTestPermit, LockedTestGuardError
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    NegativeLabelRule,
    PolicyBlockedError,
    PolicyMetadata,
    PositiveLabelRule,
    TrainingLabelPolicy,
    build_policy_decision_report,
    derive_training_masks,
    is_unknown_recording_provenance,
    load_exposure_policy,
)
from biocase_training.registry.run_registry import get_training_code_fingerprint, sha256_file, sha256_json
from biocase_training.training.trainer import verify_all_training_gates, verify_phase_1_5_readiness


def _meta(release_id: str = "run_20261220T071549Z", schema: str = "1.4") -> dict[str, object]:
    return {
        "version": "1.0.0",
        "owner_approved": True,
        "approved_by": "test_owner",
        "approval_date": "2026-12-22",
        "source_release_id": release_id,
        "dataset_schema_version": schema,
        "rationale": "regression test",
    }


def _write_approved_policy_dir(
    pdir: Path,
    *,
    release_id: str = "run_20261220T071549Z",
    schema: str = "1.4",
    approved_checkpoints: list[str] | None = None,
    pretrained_exposure_policy: str = "not_applicable_task_trained",
) -> dict[str, str]:
    pdir.mkdir(parents=True, exist_ok=True)
    meta = _meta(release_id=release_id, schema=schema)
    (pdir / "training_label_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "allowed_formal_use_statuses": ["permitted"],
                "allowed_development_roles": ["train", "validation"],
                "positives": {
                    "allowed_label_origins": ["folder_and_source_corroborated", "folder_category", "source_metadata"],
                    "allowed_label_strengths": ["weak"],
                    "required_release_loss_mask": 1,
                },
                "negatives": {
                    "allowed_negative_strata": ["environment_clean", "other_bird_clean"],
                    "require_clean_negative_eligible": True,
                    "require_contamination_screen_complete": True,
                    "authorize_downstream_training_mask_override": True,
                },
                "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
                "balancing_strategy": "none",
                "incomplete_screen_policy": "exclude",
                "cross_split_overlap_policy": "flag_and_sensitivity",
                "pretrained_exposure_policy": pretrained_exposure_policy,
                "unknown_provenance_policy": "retain_disclose",
            }
        ),
        encoding="utf-8",
    )
    (pdir / "development_cv_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "protocol": "option_a_five_fold_combined_train_validation",
                "validation_role_is_untouched_holdout": False,
                "minimum_positive_groups_per_target_fold": 1,
                "minimum_negative_groups_per_target_fold": 1,
                "minimum_positive_hours_per_target_fold": 0.001,
                "minimum_negative_hours_per_target_fold": 0.001,
            }
        ),
        encoding="utf-8",
    )
    (pdir / "selection_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "development_protocol": "option_a_five_fold_combined_train_validation",
                "shortcut_gate": {"practical_delta_macro_ap": 0.02, "require_paired_ci_lower_bound_above_margin": True},
                "minimum_support": {
                    "per_target_per_fold_positive_groups": 1,
                    "per_target_per_fold_negative_groups": 1,
                    "per_target_per_cohort_both_classes": 1,
                },
                "finalist_seeds": 3,
                "threshold_method": "max_f1",
                "calibration_method": "none",
                "tie_breaking_rules": ["smaller_model", "lexicographic_experiment_id"],
            }
        ),
        encoding="utf-8",
    )
    (pdir / "shortcut_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "practical_delta_macro_ap": 0.02,
                "require_within_cohort_check": True,
                "disqualifying_outcomes": [
                    "shortcut_gate_failed",
                    "within_cohort_shortcut_failed",
                    "insufficient_cohort_support",
                ],
            }
        ),
        encoding="utf-8",
    )
    (pdir / "exposure_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "allow_kaggle_private_audio_upload": False,
                "approved_pretrained_checkpoints": list(approved_checkpoints or []),
            }
        ),
        encoding="utf-8",
    )
    return {
        "training_label_policy": sha256_file(pdir / "training_label_policy.yaml"),
        "development_cv_policy": sha256_file(pdir / "development_cv_policy.yaml"),
        "selection_policy": sha256_file(pdir / "selection_policy.yaml"),
        "shortcut_policy": sha256_file(pdir / "shortcut_policy.yaml"),
        "exposure_policy": sha256_file(pdir / "exposure_policy.yaml"),
    }


def _realistic_dataset_v1_rows() -> pd.DataFrame:
    rows = [
        # rwtrain positive: label_origin is NOT "unknown", yet source_site/source_dataset ARE "unknown",
        # AND possible_overlap_cross_split=True (campaign overlap, NOT pretrained exposure!).
        (
            "rw_1", "red_billed_quelea", "1", "1", 1, "folder_category", "weak",
            "train", 0, "permitted", True, False, "target_positive", False, True,
            "unknown", "unknown", "rwtrain", "rwtrain",
        ),
        # xeno-canto positive: KNOWN provenance, possible_overlap_cross_split=False,
        # but Perch v2 has documented_overlap on xeno-canto!
        (
            "xc_pos", "red_billed_quelea", "1", "1", 1, "folder_and_source_corroborated", "weak",
            "train", 0, "permitted", True, False, "target_positive", False, False,
            "xeno-canto", "xeno-canto", "xc", "xeno-canto",
        ),
        # xeno-canto clean negative: KNOWN provenance, screen complete
        (
            "xc_neg", "red_billed_quelea", "0", "0", 0, "source_metadata", "weak",
            "train", 0, "permitted", True, True, "other_bird_clean", False, False,
            "xeno-canto", "xeno-canto", "xc", "xeno-canto",
        ),
        # ESC-50 clean negative: KNOWN provenance, screen incomplete -> MUST be excluded
        (
            "esc_inc", "red_billed_quelea", "0", "0", 0, "source_metadata", "weak",
            "train", 0, "permitted", False, False, "screen_incomplete", False, False,
            "github_karolpiczak_esc50", "ESC-50", "esc50", "esc50",
        ),
        # xeno-canto unknown target -> MUST stay NaN / masked 0 (never converted to 0!)
        (
            "xc_unk", "village_weaver", "unknown", "unknown", 0, "unresolved", "unresolved",
            "train", 0, "permitted", True, False, "unknown_not_negative", False, False,
            "xeno-canto", "xeno-canto", "xc", "xeno-canto",
        ),
        # locked_test row -> MUST be blocked outside eval_locked_test
        (
            "lt_1", "red_billed_quelea", "1", "1", 1, "folder_and_source_corroborated", "weak",
            "locked_test", -1, "permitted", True, False, "target_positive", False, False,
            "xeno-canto", "xeno-canto", "xc", "xeno-canto",
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "instance_id", "target_id", "target_state", "bag_state", "release_loss_mask",
            "label_origin", "label_strength", "split_role", "development_fold", "formal_use_status",
            "contamination_screen_complete", "clean_negative_eligible", "negative_stratum",
            "provenance_conflict_flag", "possible_overlap_cross_split",
            "source_site", "source_dataset", "raw_source_tag", "source_cohort",
        ],
    )


def _base_policy(**overrides: object) -> TrainingLabelPolicy:
    kw: dict[str, object] = {
        "metadata": PolicyMetadata(
            version="1.0.0",
            owner_approved=True,
            approved_by="owner",
            approval_date="2026-12-22",
            source_release_id="run_20261220T071549Z",
            rationale="test",
        ),
        "allowed_development_roles": ["train", "validation"],
        "positives": PositiveLabelRule(
            allowed_label_origins=["folder_and_source_corroborated", "folder_category", "source_metadata"],
            allowed_label_strengths=["weak"],
        ),
        "negatives": NegativeLabelRule(
            allowed_negative_strata=["environment_clean", "other_bird_clean"],
            authorize_downstream_training_mask_override=True,
        ),
        "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
        "balancing_strategy": "none",
        "incomplete_screen_policy": "exclude",
        "cross_split_overlap_policy": "flag_and_sensitivity",
        "pretrained_exposure_policy": "not_applicable_task_trained",
        "unknown_provenance_policy": "retain_disclose",
    }
    kw.update(overrides)
    return TrainingLabelPolicy(**kw)  # type: ignore[arg-type]


def test_provenance_uses_source_fields_not_label_origin() -> None:
    df = _realistic_dataset_v1_rows()
    assert is_unknown_recording_provenance("unknown", "unknown") is True
    assert is_unknown_recording_provenance("xeno-canto", "xeno-canto") is False
    assert is_unknown_recording_provenance("github_karolpiczak_esc50", "ESC-50") is False
    assert is_unknown_recording_provenance("xeno-canto", "xeno-canto", provenance_method="unresolved") is True

    # Under unknown_provenance_policy='exclude', rw_1 MUST be excluded despite label_origin='folder_category'!
    pol = _base_policy(unknown_provenance_policy="exclude", cross_split_overlap_policy="flag_and_sensitivity")
    out = derive_training_masks(df, pol, held_out_fold=None, role_filter="eval_only").set_index("instance_id")
    assert out.loc["rw_1", "is_unknown_provenance"] == True  # noqa: E712
    assert out.loc["rw_1", "training_loss_mask"] == 0.0
    assert out.loc["rw_1", "training_mask_reason"] == "excluded_unknown_provenance"
    assert out.loc["xc_pos", "is_unknown_provenance"] == False  # noqa: E712
    assert out.loc["xc_pos", "training_loss_mask"] == 1.0
    assert out.loc["xc_neg", "training_loss_mask"] == 1.0
    assert out.loc["esc_inc", "training_mask_reason"] == "screen_incomplete"
    assert pd.isna(out.loc["xc_unk", "training_y"]) and out.loc["xc_unk", "training_loss_mask"] == 0.0
    assert out.loc["lt_1", "training_mask_reason"] == "blocked_role_locked_test"

    # Missing source_site / source_dataset MUST fail closed under 'exclude' (never fall back to label_origin!)
    df_no_prov = df.drop(columns=["source_site", "source_dataset"])
    with pytest.raises(PolicyBlockedError, match="source_site"):
        derive_training_masks(df_no_prov, pol, held_out_fold=None, role_filter="eval_only")


def test_pretrained_exposure_and_cross_split_overlap_are_independent() -> None:
    df = _realistic_dataset_v1_rows()
    perch_exposure = {
        "esc50": "possible_overlap",
        "xeno-canto": "documented_overlap",
        "rwtrain": "unknown",
        "rwtest": "unknown",
        "other_untagged": "unknown",
    }

    # Case 1: Exclude ONLY documented pretrained overlap -> drops xeno-canto, KEEPS rw_1 (even though possible_overlap_cross_split=True)!
    pol_exp = _base_policy(
        cross_split_overlap_policy="flag_and_sensitivity",
        pretrained_exposure_policy="exclude_documented_overlap",
        unknown_provenance_policy="retain_disclose",
    )
    out_exp = derive_training_masks(
        df, pol_exp, held_out_fold=None, role_filter="eval_only", model_cohort_exposure=perch_exposure
    ).set_index("instance_id")
    assert out_exp.loc["rw_1", "cross_split_overlap_flagged"] == True  # noqa: E712
    assert out_exp.loc["rw_1", "pretrained_exposure_status"] == "unknown"
    assert out_exp.loc["rw_1", "training_loss_mask"] == 1.0  # retained!
    assert out_exp.loc["xc_pos", "pretrained_exposure_status"] == "documented_overlap"
    assert out_exp.loc["xc_pos", "training_loss_mask"] == 0.0
    assert out_exp.loc["xc_pos", "training_mask_reason"] == "excluded_pretrained_documented_overlap"
    assert out_exp.loc["xc_neg", "training_loss_mask"] == 0.0

    # Refuses to run exclude_documented_overlap without explicit model exposure matrix (never uses possible_overlap_cross_split!)
    with pytest.raises(PolicyBlockedError, match="model_cohort_exposure"):
        derive_training_masks(df, pol_exp, held_out_fold=None, role_filter="eval_only", model_cohort_exposure=None)

    # Case 2: Exclude ONLY cross-split overlap -> drops rw_1, KEEPS xeno-canto (even though Perch documented_overlap)!
    pol_cs = _base_policy(
        cross_split_overlap_policy="exclude",
        pretrained_exposure_policy="disclose",
        unknown_provenance_policy="retain_disclose",
    )
    out_cs = derive_training_masks(
        df, pol_cs, held_out_fold=None, role_filter="eval_only", model_cohort_exposure=perch_exposure
    ).set_index("instance_id")
    assert out_cs.loc["rw_1", "training_loss_mask"] == 0.0
    assert out_cs.loc["rw_1", "training_mask_reason"] == "excluded_possible_overlap_cross_split"
    assert out_cs.loc["xc_pos", "training_loss_mask"] == 1.0
    assert out_cs.loc["xc_pos", "pretrained_exposure_status"] == "documented_overlap"
    assert out_cs.loc["xc_neg", "training_loss_mask"] == 1.0

    # Legacy conflated key is rejected with migration guidance
    with pytest.raises(Exception, match="possible_overlap_exposure_policy"):
        TrainingLabelPolicy.model_validate({"possible_overlap_exposure_policy": "flag_and_sensitivity"})


def test_negative_mask_override_preserves_release_mask() -> None:
    df = _realistic_dataset_v1_rows()
    pol_off = _base_policy(
        negatives=NegativeLabelRule(
            allowed_negative_strata=["environment_clean", "other_bird_clean"],
            authorize_downstream_training_mask_override=False,
        )
    )
    out_off = derive_training_masks(df, pol_off, held_out_fold=None, role_filter="eval_only").set_index("instance_id")
    assert out_off.loc["xc_neg", "release_loss_mask"] == 0
    assert out_off.loc["xc_neg", "training_loss_mask"] == 0.0
    assert out_off.loc["xc_neg", "training_mask_reason"] == "negative_override_not_authorized"

    pol_on = _base_policy()
    out_on = derive_training_masks(df, pol_on, held_out_fold=None, role_filter="eval_only").set_index("instance_id")
    assert out_on.loc["xc_neg", "release_loss_mask"] == 0  # release mask NEVER altered!
    assert out_on.loc["xc_neg", "training_loss_mask"] == 1.0
    assert out_on.loc["xc_neg", "training_y"] == 0.0


def test_phase_specific_training_gates_and_phase_1_5_readiness(tmp_path: Path) -> None:
    pdir = tmp_path / "pols"
    hashes = _write_approved_policy_dir(
        pdir,
        approved_checkpoints=[],
        pretrained_exposure_policy="not_applicable_task_trained",
    )

    # Phase 4 task-trained CRNN+MIL MUST pass without unrelated pretrained checkpoint SHA-256
    p4_hashes = verify_all_training_gates(
        pdir,
        expected_release_id="run_20261220T071549Z",
        expected_schema_version="1.4",
        phase="phase_4_task_trained",
    )
    assert p4_hashes == hashes

    # Phase 5 pretrained benchmark MUST fail closed without checkpoint SHA-256 or exposure-aware policy
    with pytest.raises(PolicyBlockedError, match="approved_pretrained_checkpoints"):
        verify_all_training_gates(
            pdir,
            expected_release_id="run_20261220T071549Z",
            expected_schema_version="1.4",
            phase="phase_5_pretrained_benchmark",
        )
    with pytest.raises(PolicyBlockedError, match="approved_pretrained_checkpoints"):
        load_exposure_policy(pdir / "exposure_policy.yaml", require_approved=True, require_approved_checkpoints=True)

    # With checkpoint pinned BUT pretrained_exposure_policy still 'not_applicable_task_trained' -> STILL fails Phase 5!
    pdir2 = tmp_path / "pols_p5_bad_exp"
    _write_approved_policy_dir(
        pdir2,
        approved_checkpoints=["a" * 64],
        pretrained_exposure_policy="not_applicable_task_trained",
    )
    with pytest.raises(PolicyBlockedError, match="not_applicable_task_trained"):
        verify_all_training_gates(
            pdir2,
            expected_release_id="run_20261220T071549Z",
            expected_schema_version="1.4",
            phase="phase_5_pretrained_benchmark",
        )

    # With BOTH checkpoint pinned AND exposure policy='disclose' -> Phase 5 passes!
    pdir3 = tmp_path / "pols_p5_ok"
    _write_approved_policy_dir(
        pdir3,
        approved_checkpoints=["a" * 64],
        pretrained_exposure_policy="disclose",
    )
    assert verify_all_training_gates(
        pdir3,
        expected_release_id="run_20261220T071549Z",
        expected_schema_version="1.4",
        phase="phase_5_pretrained_benchmark",
    )

    # Audit report clearly marks Phase 4 approved vs Phase 5 blocked on pdir
    rep, _ = build_policy_decision_report(pdir, expected_release_id="run_20261220T071549Z", expected_schema_version="1.4")
    assert rep["phase_4_policies_approved"] is True
    assert rep["phase_5_policies_approved"] is False
    assert rep["all_required_approved"] is False

    # Phase 1.5 freshness check rejects stale policy hash AND separates Phase 4 vs Phase 5 readiness
    p15 = tmp_path / "phase_1_5.json"
    p15.write_text(
        json.dumps(
            {
                "gate_status": "ready_for_supervised_phase_4",
                "all_required_policies_approved": False,
                "phase_4_policies_approved": True,
                "policy_unresolved_count": 1,
                "phase_4_policy_unresolved_count": 0,
                "all_target_folds_have_both_classes": True,
                "support_failures": [],
                "dataset_manifest_sha256": "m" * 64,
                "policy_hashes": hashes,
                "per_target_fold_support": [
                    {
                        "target_id": t,
                        "development_fold": 0,
                        "pos_groups": 150,
                        "clean_neg_groups": 180,
                        "pos_hours": 0.20,
                        "clean_neg_hours": 1.00,
                    }
                    for t in DEFAULT_TARGETS
                ],
            }
        ),
        encoding="utf-8",
    )
    from biocase_training.labels.policy import load_development_cv_policy

    cvp, _ = load_development_cv_policy(pdir / "development_cv_policy.yaml", require_approved=True)
    with pytest.raises(PolicyBlockedError, match="fingerprint"):
        verify_phase_1_5_readiness(p15, "m" * 64, hashes, cvp, phase="phase_4_task_trained")
    with pytest.raises(PolicyBlockedError, match="Phase 5"):
        verify_phase_1_5_readiness(p15, "m" * 64, hashes, cvp, phase="phase_5_pretrained_benchmark")
    with pytest.raises(PolicyBlockedError, match="stale"):
        verify_phase_1_5_readiness(p15, "x" * 64, hashes, cvp, phase="phase_4_task_trained")
    bad_hashes = {**hashes, "training_label_policy": "0" * 64}
    with pytest.raises(PolicyBlockedError, match="stale"):
        verify_phase_1_5_readiness(p15, "m" * 64, bad_hashes, cvp, phase="phase_4_task_trained")


def test_shared_persistent_lock_enforces_cross_session_uniqueness_and_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from biocase_training.evaluation import locked_test as lt_mod

    # Invalid / missing shared lock URI fails closed
    with pytest.raises(LockedTestGuardError, match="does not exist"):
        _resolve_shared_lock_spec(str(tmp_path / "missing_lock_dir"), "d" * 64)
    with pytest.raises(LockedTestGuardError, match="Unsupported shared lock URI scheme"):
        _resolve_shared_lock_spec("ftp://example.com/locks", "d" * 64)
    with pytest.raises(LockedTestGuardError, match="missing bucket"):
        _resolve_shared_lock_spec("gs:///prefix", "d" * 64)

    # Prepare minimal approved policy dir + checkpoint + permit
    pdir = tmp_path / "pols"
    hashes = _write_approved_policy_dir(pdir)
    pp_cfg = {
        "feature_type": "ei_mfe",
        "sample_rate_hz": 16000,
        "n_mels": 40,
        "window_length_s": 1.5,
        "fixed_window_count": 2,
    }
    pp_p = tmp_path / "preprocessing_config.json"
    pp_p.write_text(json.dumps(pp_cfg), encoding="utf-8")
    pp_fp = sha256_json(pp_cfg)
    model_cfg = {
        "architecture": "dscnn_student",
        "width": 16,
        "num_blocks": 1,
        "pooling_mode": "mean",
        "dropout": 0.1,
    }
    ckpt_p = tmp_path / "student.pt"
    torch.save(
        {
            "model_state_dict": {"w": torch.tensor([1.0])},
            "metadata": {
                "dataset_release_id": "run_20261220T071549Z",
                "dataset_manifest_sha256": "d" * 64,
                "dataset_schema_version": "1.4",
                "model_architecture": "dscnn_student",
                "model_family": "dscnn_student",
                "model_config": model_cfg,
                "preprocessing_config": pp_cfg,
            },
        },
        str(ckpt_p),
    )
    permit = FinalLockedTestPermit(
        code_fingerprint=get_training_code_fingerprint(),
        model_checkpoint_sha256=sha256_file(ckpt_p),
        preprocessing_fingerprint=pp_fp,
        label_policy_sha256=hashes["training_label_policy"],
        selection_policy_sha256=hashes["selection_policy"],
        thresholds_by_target={t: 0.5 for t in DEFAULT_TARGETS},
        preregistered_at_utc="2026-12-22T00:00:00Z",
        owner_confirmed_one_shot=True,
        dataset_release_id="run_20261220T071549Z",
        dataset_manifest_sha256="d" * 64,
        dataset_schema_version="1.4",
        model_architecture="dscnn_student",
        model_config_sha256=sha256_json(model_cfg),
    )

    lt_rows = []
    for iid, is_pos in (("lt_p", True), ("lt_n", False)):
        for t in DEFAULT_TARGETS:
            lt_rows.append(
                (
                    iid, f"sg_{iid}", "xeno-canto", "xeno-canto", "xeno-canto", "locked_test", -1, "permitted",
                    t, "1" if is_pos else "0", "1" if is_pos else "0", 1 if is_pos else 0,
                    "folder_and_source_corroborated" if is_pos else "source_metadata", "weak",
                    False, True, not is_pos, "target_positive" if is_pos else "other_bird_clean",
                    "", 5.0, False,
                )
            )
    lt_df = pd.DataFrame(
        lt_rows,
        columns=[
            "instance_id", "split_group_id", "source_cohort", "source_site", "source_dataset",
            "split_role", "development_fold", "formal_use_status", "target_id",
            "target_state", "bag_state", "release_loss_mask", "label_origin", "label_strength",
            "provenance_conflict_flag", "contamination_screen_complete", "clean_negative_eligible",
            "negative_stratum", "concordance_state", "decoded_duration_s", "possible_overlap_cross_split",
        ],
    )
    preds_df = pd.DataFrame(
        [
            {"instance_id": iid, "target_id": t, "prob": 0.9 if iid == "lt_p" else 0.1}
            for iid in ("lt_p", "lt_n")
            for t in DEFAULT_TARGETS
        ]
    )
    shared_dir = tmp_path / "shared_locks"
    shared_dir.mkdir()
    local_dir_1 = tmp_path / "host_1_locks"
    local_dir_2 = tmp_path / "host_2_locks"

    # Simulate ephemeral Kaggle session without shared lock -> MUST fail closed BEFORE reading labels!
    monkeypatch.setattr(lt_mod, "_is_kaggle_runtime", lambda: True)
    monkeypatch.setattr(lt_mod, "_default_release_lock_path", lambda sha: local_dir_1 / f"lt_{sha[:24]}.json")
    loader_called = False

    def _loader() -> pd.DataFrame:
        nonlocal loader_called
        loader_called = True
        return lt_df

    with pytest.raises(LockedTestGuardError, match="Shared persistent lock is required"):
        run_one_shot_locked_test_evaluation(
            permit=permit,
            predictions_df=preds_df,
            manifest_df=None,
            cross_split_candidates_df=None,
            output_dir=tmp_path / "out_kaggle_no_lock",
            dataset_manifest_sha256="d" * 64,
            checkpoint_path=ckpt_p,
            label_policy_path=pdir / "training_label_policy.yaml",
            selection_policy_path=pdir / "selection_policy.yaml",
            preprocessing_config_path=pp_p,
            manifest_loader=_loader,
            dataset_release_id="run_20261220T071549Z",
            dataset_schema_version="1.4",
            policy_dir=pdir,
            checkpoint_inference_fn=lambda: preds_df,
        )
    assert loader_called is False

    # First session acquires shared lock and completes
    res = run_one_shot_locked_test_evaluation(
        permit=permit,
        predictions_df=None,
        manifest_df=None,
        cross_split_candidates_df=None,
        output_dir=tmp_path / "out_1",
        dataset_manifest_sha256="d" * 64,
        checkpoint_path=ckpt_p,
        label_policy_path=pdir / "training_label_policy.yaml",
        selection_policy_path=pdir / "selection_policy.yaml",
        preprocessing_config_path=pp_p,
        manifest_loader=_loader,
        dataset_release_id="run_20261220T071549Z",
        dataset_schema_version="1.4",
        policy_dir=pdir,
        checkpoint_inference_fn=lambda: preds_df,
        shared_lock_uri=shared_dir.as_uri(),
        bootstrap_replicates=20,
    )
    assert loader_called is True
    assert res["lock_persistence"]["lock_scope"] == "shared_file"

    # Second session on a completely different host-local lock dir MUST STILL be blocked by the shared lock!
    monkeypatch.setattr(lt_mod, "_default_release_lock_path", lambda sha: local_dir_2 / f"lt_{sha[:24]}.json")
    loader_called_2 = False

    def _loader_2() -> pd.DataFrame:
        nonlocal loader_called_2
        loader_called_2 = True
        return lt_df

    with pytest.raises(LockedTestGuardError, match="already exists"):
        run_one_shot_locked_test_evaluation(
            permit=permit,
            predictions_df=None,
            manifest_df=None,
            cross_split_candidates_df=None,
            output_dir=tmp_path / "out_2",
            dataset_manifest_sha256="d" * 64,
            checkpoint_path=ckpt_p,
            label_policy_path=pdir / "training_label_policy.yaml",
            selection_policy_path=pdir / "selection_policy.yaml",
            preprocessing_config_path=pp_p,
            manifest_loader=_loader_2,
            dataset_release_id="run_20261220T071549Z",
            dataset_schema_version="1.4",
            policy_dir=pdir,
            checkpoint_inference_fn=lambda: preds_df,
            shared_lock_uri=shared_dir.as_uri(),
            bootstrap_replicates=20,
        )
    assert loader_called_2 is False
    assert np.isfinite(res["full_and_candidate_overlap_sensitivity"]["full_set"]["macro_average_precision"])


def test_repo_configs_preserve_recorded_approvals_and_external_holds() -> None:
    pol_dir = Path("configs/training")
    for name in (
        "training_label_policy.yaml",
        "cross_target_experiment_policy.yaml",
        "development_cv_policy.yaml",
        "selection_policy.yaml",
        "shortcut_policy.yaml",
        "exposure_policy.yaml",
    ):
        raw = yaml.safe_load((pol_dir / name).read_text(encoding="utf-8"))
        if name == "cross_target_experiment_policy.yaml":
            assert raw["metadata"]["owner_approved"] is False
        else:
            assert raw["metadata"]["owner_approved"] is True
            assert raw["metadata"]["approved_by"] == "Estifanos Kebede"
            assert raw["metadata"]["approval_date"] == "2026-12-22"
    exp = yaml.safe_load((pol_dir / "exposure_policy.yaml").read_text(encoding="utf-8"))
    assert exp["allow_kaggle_private_audio_upload"] is False
    assert exp["approved_pretrained_checkpoints"] == []
    lp = yaml.safe_load((pol_dir / "training_label_policy.yaml").read_text(encoding="utf-8"))
    assert lp["allow_cross_target_negatives"] is False
    assert lp["allow_silver_window_loss"] is False
    assert lp["allow_human_localized_window_loss"] is False
    assert "possible_overlap_exposure_policy" not in lp
    assert lp["cross_split_overlap_policy"] == "flag_and_sensitivity"
    assert lp["pretrained_exposure_policy"] == "not_applicable_task_trained"
    assert lp["unknown_provenance_policy"] == "retain_disclose"
    summary, _ = build_policy_decision_report(
        pol_dir,
        expected_release_id="run_20261220T071549Z",
        expected_schema_version="1.4",
    )
    assert summary["all_required_approved"] is False
    assert summary["phase_4_policies_approved"] is True
    assert summary["phase_5_policies_approved"] is False
    assert summary["cross_policy_issues"] == []
