"""End-to-end regression tests for BioCASE v2 grouping overlay, XC-primary policies, thresholds, and Phase 4->6->7->8."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biocase_training.audio.features import FeatureConfig
from biocase_training.distillation.oof_align import (
    OOFLeakageError,
    audit_nested_oof_teacher_predictions,
    derive_expected_nested_fold_sets,
)
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    PolicyBlockedError,
    TrainingLabelPolicy,
    build_policy_decision_report,
    derive_training_masks,
)
from biocase_training.models.interfaces import build_feature_config_from_preprocessing
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.registry.run_registry import sha256_file
from biocase_training.training.mil_runner import (
    BagTensorSample,
    MILTrainConfig,
    build_baseline_oof_audit,
    run_mil_cross_validation,
    validate_baseline_oof_against_eval,
)
from biocase_training.training.teacher_pipeline import (
    attach_aligned_teacher_targets_to_student_bags,
    compare_direct_vs_distilled_student,
    generate_nested_teacher_oof_for_distillation,
    select_research_teacher,
    verify_nested_teacher_oof_artifact,
    verify_teacher_freeze_artifact,
)
from biocase_training.training.trainer import (
    resolve_effective_overlay_dir,
    verify_phase_1_5_readiness,
)


def _make_v2_overlay_samples(n_folds: int = 3) -> tuple[list[BagTensorSample], pd.DataFrame, pd.DataFrame]:
    """Synthetic samples where v1 split_group_id/development_fold intentionally differ from overlay v2."""
    rng = np.random.default_rng(202604)
    samples: list[BagTensorSample] = []
    sa_rows: list[dict] = []
    win_rows: list[dict] = []
    idx = 0
    for f in range(n_folds):
        for cohort, y_pattern in (
            ("xeno-canto", [1, 0, 1, 0]),
            ("rwtrain", [1]),
            ("esc50", [0]),
        ):
            for k, y_flag in enumerate(y_pattern):
                iid = f"{cohort}_f{f}_{k}"
                v1_gid = f"v1_{cohort}_f{f}_{k}"  # singleton v1 group; coarsened by overlay_group_id
                ov_gid = f"og2_{cohort}_f{f}_{k}"  # strictly disjoint across overlay folds
                y = np.full(len(DEFAULT_TARGETS), float(y_flag), dtype=np.float32)
                m = np.ones(len(DEFAULT_TARGETS), dtype=np.float32)
                w = np.ones(len(DEFAULT_TARGETS), dtype=np.float32)
                feats = rng.normal(loc=0.6 if y_flag == 1 else -0.6, scale=0.2, size=(2, 16, 12)).astype(np.float32)
                w_ids = (f"{iid}_w0", f"{iid}_w1")
                w_starts = (0.0, 1.5)
                w_ends = (1.5, 3.0)
                samples.append(
                    BagTensorSample(
                        instance_id=iid,
                        split_group_id=v1_gid,
                        hard_group_id=f"hg_{iid}",
                        session_cluster_id=f"sc_{iid}",
                        split_role="train",
                        development_fold=(idx % n_folds),  # intentionally scrambled vs overlay_development_fold!
                        source_cohort=cohort,
                        features=feats,
                        y=y,
                        mask=m,
                        weights=w,
                        decoded_duration_s=3.0,
                        window_ids=w_ids,
                        window_starts_s=w_starts,
                        window_ends_s=w_ends,
                        overlay_group_id=ov_gid,
                        overlay_development_fold=f,
                        rw_stream_key=f"rw_stream:quelea:tail={10 + f}" if cohort == "rwtrain" else None,
                    )
                )
                sa_rows.append(
                    {
                        "instance_id": iid,
                        "split_group_id": v1_gid,
                        "hard_group_id": f"hg_{iid}",
                        "session_cluster_id": f"sc_{iid}",
                        "split_role": "train",
                        "development_fold": (idx % n_folds),
                        "overlay_group_id": ov_gid,
                        "overlay_development_fold": f,
                        "formal_use_status": "permitted",
                    }
                )
                for wid, s0, s1 in zip(w_ids, w_starts, w_ends):
                    win_rows.append(
                        {"window_id": wid, "instance_id": iid, "development_fold": f, "start_s": s0, "end_s": s1}
                    )
                idx += 1
    return samples, pd.DataFrame(sa_rows), pd.DataFrame(win_rows)


def test_build_feature_config_preserves_common_bandwidth_hz() -> None:
    fcfg = FeatureConfig(
        feature_type="log_mel",
        sample_rate_hz=32000,
        n_mels=64,
        common_bandwidth_hz=7500.0,
    )
    pp = {
        "feature_type": fcfg.feature_type,
        "sample_rate_hz": fcfg.sample_rate_hz,
        "n_fft": fcfg.n_fft,
        "win_length": fcfg.win_length,
        "hop_length": fcfg.hop_length,
        "n_mels": fcfg.n_mels,
        "f_min_hz": fcfg.f_min_hz,
        "f_max_hz": fcfg.f_max_hz,
        "eps": fcfg.eps,
        "common_bandwidth_hz": fcfg.common_bandwidth_hz,
        "pre_emphasis": fcfg.pre_emphasis,
        "ei_noise_floor_db": fcfg.ei_noise_floor_db,
        "window_length_s": 1.5,
        "fixed_window_count": 2,
        "fingerprint": fcfg.fingerprint(),
    }
    rebuilt, wl, fwc = build_feature_config_from_preprocessing(pp)
    assert rebuilt.common_bandwidth_hz == 7500.0
    assert rebuilt.fingerprint() == fcfg.fingerprint()
    assert wl == 1.5
    assert fwc == 2


def test_training_cohort_scope_enforced_in_derive_training_masks() -> None:
    rows = []
    for cohort, site, ds in (
        ("xeno-canto", "xeno-canto", "xc"),
        ("rwtrain", "unknown", "unknown"),
        ("esc50", "esc50", "esc50"),
    ):
        rows.append(
            {
                "instance_id": f"{cohort}_1",
                "target_id": "red_billed_quelea",
                "split_role": "train",
                "formal_use_status": "permitted",
                "development_fold": 0,
                "overlay_development_fold": 0,
                "source_cohort": cohort,
                "source_site": site,
                "source_dataset": ds,
                "target_state": "1" if cohort != "esc50" else "0",
                "bag_state": "1" if cohort != "esc50" else "0",
                "release_loss_mask": 1 if cohort != "esc50" else 0,
                "label_origin": "folder_category",
                "label_strength": "weak",
                "contamination_screen_complete": True,
                "clean_negative_eligible": cohort == "esc50",
                "negative_stratum": "environment_clean" if cohort == "esc50" else "not_applicable",
            }
        )
    df = pd.DataFrame(rows)
    lp = TrainingLabelPolicy.model_validate(
        {
            "metadata": {
                "version": "2.0.0",
                "owner_approved": True,
                "approved_by": "test",
                "approval_date": "2026-12-23",
                "rationale": "test",
                "source_release_id": "run_test",
                "dataset_schema_version": "1.4",
            },
            "allowed_development_roles": ["train", "validation"],
            "positives": {"allowed_label_origins": ["folder_category"], "allowed_label_strengths": ["weak"]},
            "negatives": {
                "allowed_negative_strata": ["environment_clean"],
                "authorize_downstream_training_mask_override": True,
            },
            "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
            "balancing_strategy": "none",
            "incomplete_screen_policy": "exclude",
            "cross_split_overlap_policy": "flag_and_sensitivity",
            "pretrained_exposure_policy": "not_applicable_task_trained",
            "unknown_provenance_policy": "retain_disclose",
            "training_cohort_scope": "xeno_canto_only",
        }
    )
    # Training mode masks non-XC cohorts out
    tr_masked = derive_training_masks(df, lp, role_filter="train_split", fold_col="overlay_development_fold")
    assert tr_masked.loc[tr_masked["source_cohort"] == "xeno-canto", "training_loss_mask"].iloc[0] == 1.0
    assert tr_masked.loc[tr_masked["source_cohort"] == "rwtrain", "training_loss_mask"].iloc[0] == 0.0
    assert tr_masked.loc[tr_masked["source_cohort"] == "rwtrain", "training_mask_reason"].iloc[0] == "excluded_by_training_cohort_scope_non_xc"
    assert tr_masked.loc[tr_masked["source_cohort"] == "esc50", "training_loss_mask"].iloc[0] == 0.0

    # Cross-source eval_only mode retains RW & ESC-50 for diagnostics
    ev_masked = derive_training_masks(df, lp, role_filter="eval_only", fold_col="overlay_development_fold")
    assert (ev_masked["training_loss_mask"] == 1.0).all()


def test_cross_policy_v2_and_readiness_overlay_binding_fail_closed(tmp_path: Path) -> None:
    import yaml

    # Missing overlay dir must fail closed when policy uses overlay v2
    class _OvCV:
        group_key = "overlay_group_id"
        fold_col = "overlay_development_fold"
        grouping_overlay_path = None
        grouping_overlay_version = "2.0.0"
        overlay_manifest_sha256 = "a" * 64
        metadata = type("M", (), {"owner_approved": True})()
        minimum_positive_groups_per_target_fold = 1
        minimum_negative_groups_per_target_fold = 1
        minimum_positive_hours_per_target_fold = 0.01
        minimum_negative_hours_per_target_fold = 0.01

        def uses_grouping_overlay(self) -> bool:
            return True

    with pytest.raises(PolicyBlockedError, match="silently fall back"):
        resolve_effective_overlay_dir(None, _OvCV(), command_name="train-mil")

    # Phase 1.5 readiness rejects missing/mismatched overlay_manifest_sha256
    p15 = tmp_path / "phase_1_5.json"
    p15.write_text(
        json.dumps(
            {
                "gate_status": "ready_for_supervised_phase_4",
                "phase_4_policies_approved": True,
                "phase_4_policy_unresolved_count": 0,
                "all_target_folds_have_both_classes": True,
                "support_failures": [],
                "dataset_manifest_sha256": "b" * 64,
                "policy_hashes": {"training_label_policy": "c" * 64},
                "grouping_overlay_version": "2.0.0",
                "overlay_manifest_sha256": "d" * 64,
                "group_col": "overlay_group_id",
                "fold_col": "overlay_development_fold",
                "per_target_fold_support": [
                    {"target_id": "red_billed_quelea", "development_fold": 0, "pos_groups": 2, "clean_neg_groups": 2, "pos_hours": 0.1, "clean_neg_hours": 0.1}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PolicyBlockedError, match="overlay_manifest_sha256 mismatch"):
        verify_phase_1_5_readiness(p15, "b" * 64, {"training_label_policy": "c" * 64}, _OvCV())

    # Cross-policy check blocks overlay v2 CV paired with legacy pooled selection_policy
    pdir = tmp_path / "policies"
    pdir.mkdir()
    meta = {
        "version": "2.0.0",
        "owner_approved": True,
        "approved_by": "test",
        "approval_date": "2026-12-23",
        "rationale": "test",
        "source_release_id": "run_test",
        "dataset_schema_version": "1.4",
    }
    (pdir / "development_cv_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "protocol": "option_a_five_fold_combined_train_validation",
                "use_frozen_stage6_folds": False,
                "group_key": "overlay_group_id",
                "fold_col": "overlay_development_fold",
                "grouping_overlay_version": "2.0.0",
                "overlay_manifest_sha256": "a" * 64,
                "v1_locked_test_contaminated": True,
                "validation_role_is_untouched_holdout": False,
                "minimum_positive_groups_per_target_fold": 1,
                "minimum_negative_groups_per_target_fold": 1,
                "minimum_positive_hours_per_target_fold": 0.01,
                "minimum_negative_hours_per_target_fold": 0.01,
            }
        ),
        encoding="utf-8",
    )
    (pdir / "selection_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "development_protocol": "option_a_five_fold_combined_train_validation",
                "primary_metric": "macro_average_precision",
                "bootstrap": {"cluster_key": "overlay_group_id", "confidence_level": 0.95, "replicates": 100, "seed": 202604},
                "shortcut_gate": {"baseline": "metadata_plus_duration", "practical_delta_macro_ap": 0.02, "require_paired_ci_lower_bound_above_margin": True},
                "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1},
                "finalist_seeds": 1,
                "threshold_method": "max_f1",
                "calibration_method": "none",
                "tie_breaking_rules": ["smaller_model"],
                "locked_test_one_final_report_only_event": True,
            }
        ),
        encoding="utf-8",
    )
    summary, _ = build_policy_decision_report(pdir)
    issues = " | ".join(summary["cross_policy_issues"])
    assert "within_xc_macro_average_precision" in issues
    assert "xeno-canto_oof_only" in issues
    assert "pooled_is_headline_metric" in issues
    assert "XC-only" in issues


def test_end_to_end_phase_4_6_7_8_overlay_v2_and_xc_thresholds(tmp_path: Path) -> None:
    samples, sa_df, win_df = _make_v2_overlay_samples(n_folds=3)
    rel_id = "run_20261220T071549Z"
    rel_sha = "1" * 64
    rel_schema = "1.4"
    ov_ver = "2.0.0"
    ov_sha = "2" * 64
    pol_hashes = {"selection_policy": "3" * 64, "development_cv_policy": "4" * 64}
    pp_cfg = {
        "feature_type": "log_mel",
        "sample_rate_hz": 16000,
        "n_mels": 16,
        "window_length_s": 1.5,
        "fixed_window_count": 2,
    }
    teacher_model_cfg = {
        "architecture": "crnn_mil",
        "base_channels": 4,
        "rnn_hidden": 4,
        "dropout": 0.0,
        "top_k": 1,
        "lse_temperature": 1.0,
        "pooling_mode": "mean",
    }

    # Build a valid XC-only shortcut baseline OOF + audit bound to overlay v2.0.0
    xc_rows = []
    for b in samples:
        if b.source_cohort != "xeno-canto":
            continue
        for c, tid in enumerate(DEFAULT_TARGETS):
            xc_rows.append(
                {
                    "instance_id": b.instance_id,
                    "target_id": tid,
                    "split_group_id": b.overlay_group_id,
                    "overlay_group_id": b.overlay_group_id,
                    "development_fold": b.overlay_development_fold,
                    "overlay_development_fold": b.overlay_development_fold,
                    "split_role": b.split_role,
                    "source_cohort": b.source_cohort,
                    "y": int(b.y[c]),
                    "prob": 0.5,
                }
            )
    xc_base_df = pd.DataFrame(xc_rows)
    xc_base_audit = build_baseline_oof_audit(
        xc_base_df,
        baseline_id="within_xc_metadata_plus_duration",
        baseline_config={"features": ["decoded_duration_s"]},
        dataset_release_id=rel_id,
        dataset_manifest_sha256=rel_sha,
        dataset_schema_version=rel_schema,
        policy_versions_and_hashes=pol_hashes,
        grouping_overlay_version=ov_ver,
        overlay_manifest_sha256=ov_sha,
        group_key="overlay_group_id",
        fold_col="overlay_development_fold",
    )

    # Phase 4: CRNN+MIL CV on overlay v2.0.0 with XC-only baseline & XC-only canonical thresholds
    teacher_cfg = MILTrainConfig(
        experiment_id="crnn_v2_e2e",
        model_family="crnn_mil",
        pooling_mode="mean",
        epochs=1,
        batch_size_bags=4,
        seed=202604,
        bootstrap_replicates=30,
        dataset_release_id=rel_id,
        dataset_manifest_sha256=rel_sha,
        dataset_schema_version=rel_schema,
        split_fold_protocol="option_a_five_fold_combined_train_validation",
        policy_versions_and_hashes=pol_hashes,
        preprocessing_config=pp_cfg,
        model_config=teacher_model_cfg,
        grouping_overlay_version=ov_ver,
        overlay_manifest_sha256=ov_sha,
        group_key="overlay_group_id",
        fold_col="overlay_development_fold",
        primary_metric="within_xc_macro_average_precision",
        threshold_source="xeno-canto_oof_only",
    )
    t_factory = lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=4, pooling_mode="mean", dropout=0.0, top_k=1)  # noqa: E731
    p4_dir = tmp_path / "phase4"
    p4_res = run_mil_cross_validation(
        samples,
        t_factory,
        teacher_cfg,
        p4_dir,
        baseline_oof_df=xc_base_df,
        baseline_audit=xc_base_audit,
        practical_delta_macro_ap=0.0,
    )
    assert p4_res["threshold_source"] == "xeno-canto_oof_only"
    assert p4_res["pooled_is_headline_metric"] is False
    assert p4_res["deployment_thresholds_oof"] == p4_res["primary_within_xc_headline"]["xc_thresholds"]
    assert p4_res["shortcut_comparison"]["status"] == "not_applicable_xc_only_baseline"
    assert p4_res["overlay_manifest_sha256"] == ov_sha
    assert p4_res["grouping_overlay_version"] == ov_ver

    # Mismatched overlay SHA in baseline audit MUST fail closed
    bad_audit = dict(xc_base_audit, overlay_manifest_sha256="9" * 64)
    with pytest.raises(ValueError, match="overlay_manifest_sha256 mismatch"):
        validate_baseline_oof_against_eval(
            pd.read_parquet(p4_res["oof_predictions_path"]),
            xc_base_df,
            baseline_audit=bad_audit,
            expected_dataset_manifest_sha256=rel_sha,
            expected_dataset_release_id=rel_id,
            expected_dataset_schema_version=rel_schema,
            expected_policy_hashes=pol_hashes,
            expected_overlay_manifest_sha256=ov_sha,
            expected_grouping_overlay_version=ov_ver,
        )

    # Phase 6: Teacher selection rejects mismatched overlay_manifest_sha256
    from biocase_training.labels.policy import SelectionPolicy

    sel_pol = SelectionPolicy.model_validate(
        {
            "metadata": {
                "version": "2.0.0",
                "owner_approved": True,
                "approved_by": "test",
                "approval_date": "2026-12-23",
                "rationale": "test",
                "source_release_id": rel_id,
                "dataset_schema_version": rel_schema,
            },
            "development_protocol": "option_a_five_fold_combined_train_validation",
            "primary_metric": "within_xc_macro_average_precision",
            "threshold_source": "xeno-canto_oof_only",
            "pooled_is_headline_metric": False,
            "grouping_overlay_version": ov_ver,
            "bootstrap": {"cluster_key": "overlay_group_id", "confidence_level": 0.95, "replicates": 100, "seed": 202604},
            "shortcut_gate": {"baseline": "within_xc_metadata_plus_duration", "practical_delta_macro_ap": 0.0, "require_paired_ci_lower_bound_above_margin": True},
            "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1},
            "finalist_seeds": 1,
            "threshold_method": "max_f1",
            "calibration_method": "none",
            "tie_breaking_rules": ["smaller_model"],
            "locked_test_one_final_report_only_event": True,
        }
    )
    cand_artifacts = {
        fk: {"path": str(p4_dir / rel_p), "sha256": p4_res["checkpoint_hashes"][fk]}
        for fk, rel_p in p4_res["checkpoint_paths"].items()
    }
    cand = {
        **p4_res,
        "architecture": "crnn_mil",
        "model_config": teacher_model_cfg,
        "preprocessing_config": pp_cfg,
        "checkpoint_artifacts": cand_artifacts,
        "training_hyperparameters": {
            "epochs": teacher_cfg.epochs,
            "batch_size_bags": teacher_cfg.batch_size_bags,
            "learning_rate": teacher_cfg.learning_rate,
            "weight_decay": teacher_cfg.weight_decay,
            "seed": teacher_cfg.seed,
        },
        "within_cohort_shortcut_comparison": {
            "status": "ok",
            "passed": True,
            "paired_comparison": {"status": "ok", "delta_ci_low": 0.15, "delta_macro_ap_mean": 0.25},
        },
    }
    bad_sel = select_research_teacher(
        [cand],
        sel_pol,
        tmp_path / "phase6_bad",
        dataset_release_id=rel_id,
        dataset_manifest_sha256=rel_sha,
        dataset_schema_version=rel_schema,
        selection_policy_sha256=pol_hashes["selection_policy"],
        expected_grouping_overlay_version=ov_ver,
        expected_overlay_manifest_sha256="8" * 64,
    )
    assert bad_sel["status"] == "no_qualified_teacher"
    assert "overlay_manifest_sha256_mismatch" in bad_sel["candidates"][0]["disqualification_reasons"]

    p6_blocked = select_research_teacher(
        [cand],
        sel_pol,
        tmp_path / "phase6_single_class_blocked",
        dataset_release_id=rel_id,
        dataset_manifest_sha256=rel_sha,
        dataset_schema_version=rel_schema,
        selection_policy_sha256=pol_hashes["selection_policy"],
        expected_grouping_overlay_version=ov_ver,
        expected_overlay_manifest_sha256=ov_sha,
    )
    assert p6_blocked["status"] == "no_qualified_teacher"
    assert any(r.startswith("insufficient_cohort_support:") for r in p6_blocked["candidates"][0]["disqualification_reasons"])

    # For end-to-end Phase 6->7->8 plumbing test, evaluate candidate with dual-class XC cohort support
    cand_xc_qualified = {
        **cand,
        "support_summary": {
            "per_target_per_fold": p4_res["support_summary"]["per_target_per_fold"],
            "per_target_per_cohort": [
                r for r in p4_res["support_summary"]["per_target_per_cohort"] if r["source_cohort"] == "xeno-canto"
            ],
        },
    }
    p6_dir = tmp_path / "phase6"
    p6_res = select_research_teacher(
        [cand_xc_qualified],
        sel_pol,
        p6_dir,
        dataset_release_id=rel_id,
        dataset_manifest_sha256=rel_sha,
        dataset_schema_version=rel_schema,
        selection_policy_sha256=pol_hashes["selection_policy"],
        expected_grouping_overlay_version=ov_ver,
        expected_overlay_manifest_sha256=ov_sha,
    )
    assert p6_res["status"] == "teacher_selected", p6_res["candidates"][0]["disqualification_reasons"]
    freeze_path = p6_dir / "teacher_freeze.json"
    verify_teacher_freeze_artifact(
        freeze_path,
        expected_release_id=rel_id,
        expected_manifest_sha256=rel_sha,
        expected_schema_version=rel_schema,
        expected_selection_policy_sha256=pol_hashes["selection_policy"],
        expected_policy_hashes=pol_hashes,
        expected_grouping_overlay_version=ov_ver,
        expected_overlay_manifest_sha256=ov_sha,
    )
    with pytest.raises(OOFLeakageError, match="overlay_manifest_sha256 mismatch"):
        verify_teacher_freeze_artifact(
            freeze_path,
            expected_release_id=rel_id,
            expected_manifest_sha256=rel_sha,
            expected_schema_version=rel_schema,
            expected_selection_policy_sha256=pol_hashes["selection_policy"],
            expected_policy_hashes=pol_hashes,
            expected_grouping_overlay_version=ov_ver,
            expected_overlay_manifest_sha256="7" * 64,
        )

    # Phase 7: Strictly nested OOF generation & verification under overlay v2.0.0
    p7_dir = tmp_path / "phase7"
    p7_res = generate_nested_teacher_oof_for_distillation(
        samples=samples,
        model_factory=t_factory,
        base_cfg=teacher_cfg,
        teacher_freeze_path=freeze_path,
        split_assignments_df=sa_df,
        output_dir=p7_dir,
        batch_size=4,
    )
    assert p7_res["group_key"] == "overlay_group_id"
    assert p7_res["fold_col"] == "overlay_development_fold"
    assert p7_res["overlay_manifest_sha256"] == ov_sha

    nested_df, nested_audit = verify_nested_teacher_oof_artifact(
        nested_oof_path=Path(p7_res["nested_oof_teacher_path"]),
        audit_report_path=p7_dir / "nested_oof_teacher_audit.json",
        split_assignments_df=sa_df,
        expected_dataset_manifest_sha256=rel_sha,
        expected_dataset_release_id=rel_id,
        expected_dataset_schema_version=rel_schema,
        expected_window_df=win_df,
        expected_policy_hashes=pol_hashes,
        expected_teacher_freeze_sha256=sha256_file(freeze_path),
        group_key="overlay_group_id",
        fold_col="overlay_development_fold",
        expected_grouping_overlay_version=ov_ver,
        expected_overlay_manifest_sha256=ov_sha,
    )
    assert nested_audit["status"] == "passed"
    # Verify window-level OOF artifacts carry BOTH overlay v2 AND original Dataset v1 provenance
    p4_win_df = pd.read_parquet(p4_dir / "oof_window_predictions.parquet")
    for req_c in ("overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"):
        assert req_c in p4_win_df.columns, f"Phase 4 window OOF missing {req_c}"
        assert req_c in nested_df.columns, f"Phase 7 nested window OOF missing {req_c}"

    # Missing provenance column under v2 MUST fail closed
    missing_col_df = nested_df.drop(columns=["v1_split_group_id"])
    expected_nested = derive_expected_nested_fold_sets(
        sa_df, group_key="overlay_group_id", fold_col="overlay_development_fold"
    )
    with pytest.raises(OOFLeakageError, match="missing required provenance column 'v1_split_group_id'"):
        audit_nested_oof_teacher_predictions(
            missing_col_df,
            sa_df,
            outer_fold=0,
            teacher_fit_groups_by_inner_fold=expected_nested["fit_groups_by_oi"][0],
            group_key="overlay_group_id",
            fold_col="overlay_development_fold",
        )

    # Mismatched overlay_group_id or v1_development_fold MUST fail closed
    bad_ov_df = nested_df.copy()
    bad_ov_df.loc[bad_ov_df["outer_fold"] == 0, "overlay_group_id"] = "tampered_og2"
    with pytest.raises(OOFLeakageError, match="provenance mismatch.*overlay_group_id"):
        audit_nested_oof_teacher_predictions(
            bad_ov_df,
            sa_df,
            outer_fold=0,
            teacher_fit_groups_by_inner_fold=expected_nested["fit_groups_by_oi"][0],
            group_key="overlay_group_id",
            fold_col="overlay_development_fold",
        )

    bad_v1_df = nested_df.copy()
    bad_v1_df.loc[bad_v1_df["outer_fold"] == 0, "v1_development_fold"] = 99
    with pytest.raises(OOFLeakageError, match="provenance mismatch.*v1_development_fold"):
        audit_nested_oof_teacher_predictions(
            bad_v1_df,
            sa_df,
            outer_fold=0,
            teacher_fit_groups_by_inner_fold=expected_nested["fit_groups_by_oi"][0],
            group_key="overlay_group_id",
            fold_col="overlay_development_fold",
        )

    # Cross-fold leakage check on overlay_group_id catches injected contamination
    poisoned_fit = {k: set(v) for k, v in expected_nested["fit_groups_by_oi"][0].items()}
    leaked_ov_gid = next(iter(expected_nested["groups_by_fold"][0]))
    poisoned_fit[1].add(leaked_ov_gid)
    with pytest.raises(OOFLeakageError, match="Cross-fold teacher leakage"):
        audit_nested_oof_teacher_predictions(
            nested_df,
            sa_df,
            outer_fold=0,
            teacher_fit_groups_by_inner_fold=poisoned_fit,
            group_key="overlay_group_id",
            fold_col="overlay_development_fold",
        )

    # Phase 8: Direct vs distilled student preserves overlay_group_id, overlay_development_fold, rw_stream_key & XC thresholds
    train_override_by_fold: dict[int, list[BagTensorSample]] = {}
    for outer_f in (0, 1, 2):
        tr_base = [b for b in samples if b.overlay_development_fold != outer_f]
        tr_iids = {b.instance_id for b in tr_base}
        tr_win_df = win_df[win_df["instance_id"].isin(tr_iids)].copy()
        nested_f = nested_df[nested_df["outer_fold"].astype(int) == outer_f].copy()
        dist_f, _ = attach_aligned_teacher_targets_to_student_bags(tr_base, tr_win_df, nested_f)
        for db in dist_f:
            assert db.overlay_group_id is not None
            assert db.overlay_development_fold is not None
        train_override_by_fold[outer_f] = dist_f

    stu_cfg = MILTrainConfig(
        experiment_id="dscnn_v2_e2e",
        model_family="dscnn_student",
        pooling_mode="mean",
        epochs=1,
        batch_size_bags=4,
        seed=202604,
        bootstrap_replicates=30,
        dataset_release_id=rel_id,
        dataset_manifest_sha256=rel_sha,
        dataset_schema_version=rel_schema,
        split_fold_protocol="option_a_five_fold_combined_train_validation",
        policy_versions_and_hashes=pol_hashes,
        preprocessing_config=pp_cfg,
        model_config={"architecture": "dscnn_student", "width": 8, "num_blocks": 1, "pooling_mode": "mean", "dropout": 0.0},
        source_teacher_oof_sha256=p7_res["nested_oof_teacher_sha256"],
        grouping_overlay_version=ov_ver,
        overlay_manifest_sha256=ov_sha,
        group_key="overlay_group_id",
        fold_col="overlay_development_fold",
        primary_metric="within_xc_macro_average_precision",
        threshold_source="xeno-canto_oof_only",
    )
    p8_dir = tmp_path / "phase8"
    comp = compare_direct_vs_distilled_student(
        samples,
        None,
        lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1, pooling_mode="mean", dropout=0.0),
        stu_cfg,
        p8_dir,
        kd_weight=0.5,
        kd_temperature=2.0,
        train_samples_override_by_fold=train_override_by_fold,
        require_nested_teacher_oof=True,
    )
    assert comp["grouping_overlay_version"] == ov_ver
    assert comp["overlay_manifest_sha256"] == ov_sha
    assert comp["group_key"] == "overlay_group_id"
    assert comp["fold_col"] == "overlay_development_fold"
    assert comp["threshold_source"] == "xeno-canto_oof_only"
    assert comp["pooled_is_headline_metric"] is False


def test_kaggle_notebooks_consistent_and_notebook04_uses_xc_only_baseline() -> None:
    nb_dir = Path("notebooks/kaggle")
    # The v2.1 local wrapper has separate execution-guard tests.
    nbs = sorted(p for p in nb_dir.glob("*.ipynb") if p.name != "08_v2_1_0_phase4_execution.ipynb")
    assert len(nbs) == 8
    commits: set[str] = set()
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        text = "\n".join("".join(c["source"]) for c in nb["cells"])
        for line in text.splitlines():
            if "REPO_COMMIT =" in line:
                commits.add(line.split("=", 1)[1].strip().strip('"').strip("'"))
        if p.name in {
            "01_phase_1_5_data_adequacy.ipynb",
            "02_reference_and_shortcut_baselines.ipynb",
            "03_encoder_benchmarks.ipynb",
            "04_task_trained_mil.ipynb",
            "05_teacher_selection.ipynb",
            "06_student_distillation.ipynb",
        }:
            assert "--overlay-dir" in text, f"{p.name} missing --overlay-dir"
            assert "BIOCASE_OVERLAY_DIR" in text, f"{p.name} missing BIOCASE_OVERLAY_DIR"
            assert "--policy-dir configs/training/v2_xc_primary" in text, f"{p.name} missing v2_xc_primary policy dir"
            assert "--policy-dir configs/training " not in text, f"{p.name} still references legacy v1 policy dir"
            assert "--policy-dir configs/training\"" not in text, f"{p.name} still references legacy v1 policy dir"
            assert "--policy-dir configs/training'" not in text, f"{p.name} still references legacy v1 policy dir"
        if p.name == "04_task_trained_mil.ipynb":
            assert "--baseline-suite" in text
            assert "within_xc_shortcut_suite.json" in text
            assert "--baseline-oof" not in text
            assert "/metadata_plus_duration_oof.parquet" not in text
            assert "/metadata_plus_duration_oof_audit.json" not in text
            assert "from pathlib import Path" in "".join(nb["cells"][3]["source"])
        if p.name == "07_final_evaluation.ipynb":
            assert "--permit-file" in text
            assert "--shared-lock-uri" in text
            assert "eval-locked-test" in text
    assert len(commits) == 1, f"All 8 notebooks must pin the same commit; found {commits}"


def test_resolve_effective_overlay_dir_blocks_legacy_bypass_and_unapproved_v2(tmp_path: Path) -> None:
    from biocase_training.labels.policy import load_development_cv_policy, load_selection_policy

    # 1. Supplying --overlay-dir with a legacy v1 policy MUST fail closed (no CLI bypass!)
    v1_cv, _ = load_development_cv_policy(Path("configs/training/development_cv_policy.yaml"), require_approved=True)
    v1_sel, _ = load_selection_policy(Path("configs/training/selection_policy.yaml"), require_approved=True)
    with pytest.raises(PolicyBlockedError, match="legacy v1 policy"):
        resolve_effective_overlay_dir(
            Path("releases/grouping_overlay_v2_0_0"),
            v1_cv,
            selection_policy=v1_sel,
            command_name="train-mil",
            require_approved=True,
        )

    # 2. Approved v2 policy bundle resolves cleanly; an unapproved v2 copy MUST stay blocked
    v2_cv, _ = load_development_cv_policy(
        Path("configs/training/v2_xc_primary/development_cv_policy.yaml"), require_approved=True
    )
    v2_sel, _ = load_selection_policy(
        Path("configs/training/v2_xc_primary/selection_policy.yaml"), require_approved=True
    )
    v2_cv_unapproved = v2_cv.model_copy(
        update={"metadata": v2_cv.metadata.model_copy(update={"owner_approved": False})}
    )
    with pytest.raises(PolicyBlockedError, match="not owner-approved"):
        resolve_effective_overlay_dir(
            Path("releases/grouping_overlay_v2_0_0"),
            v2_cv_unapproved,
            selection_policy=v2_sel,
            command_name="train-mil",
            require_approved=True,
        )

    # 3. Read-only audit (require_approved=False) succeeds and verifies real overlay SHA-256 on disk
    resolved = resolve_effective_overlay_dir(
        Path("releases/grouping_overlay_v2_0_0"),
        v2_cv,
        selection_policy=v2_sel,
        command_name="phase-1-5-audit",
        require_approved=False,
        verify_manifest_on_disk=True,
    )
    assert resolved == Path("releases/grouping_overlay_v2_0_0")

    # 4. Tampered/mismatched overlay manifest SHA on disk fails closed
    bad_ov_dir = tmp_path / "bad_overlay"
    bad_ov_dir.mkdir()
    (bad_ov_dir / "overlay_manifest.json").write_text('{"grouping_overlay_version":"2.0.0"}', encoding="utf-8")
    with pytest.raises(PolicyBlockedError, match="SHA-256 mismatch"):
        resolve_effective_overlay_dir(
            bad_ov_dir,
            v2_cv,
            selection_policy=v2_sel,
            command_name="phase-1-5-audit",
            require_approved=False,
            verify_manifest_on_disk=True,
        )


def test_prepared_v2_policy_bundle_phase4_approved_and_phase5_safeguards_intact() -> None:
    summary, _ = build_policy_decision_report(
        Path("configs/training/v2_xc_primary"),
        expected_release_id="run_20261220T071549Z",
        expected_schema_version="1.4",
    )
    # Owner explicitly signed off the 5 active Phase 4 v2 policies on 2026-12-23
    assert summary["phase_4_policies_approved"] is True
    assert summary["cross_policy_issues"] == []
    # Phase 5 remains blocked until pretrained checkpoints are verified and pinned
    assert summary["phase_5_policies_approved"] is False
    assert summary["all_required_approved"] is False

    for name, info in summary["policies"].items():
        if name == "cross_target_experiment_policy":
            assert info["enabled"] is False
            continue
        assert info["owner_approved"] is True, f"{name} should be owner_approved: true"
        assert info["unresolved_phase_4"] == [], f"Unexpected unresolved Phase 4 issue in {name}: {info['unresolved_phase_4']}"


def test_real_loader_and_training_path_enforces_xc_only_scope_and_preserves_v1_provenance(tmp_path: Path) -> None:
    """Exercise _load_bag_samples_from_release -> run_mil_cross_validation directly."""
    import soundfile as sf
    from biocase_training.cli import _load_bag_samples_from_release
    from biocase_training.release.reader import DatasetV1Reader

    rel_root = tmp_path / "release"
    (rel_root / "policy").mkdir(parents=True)
    (rel_root / "audio" / "16k").mkdir(parents=True)

    # Create 12 tiny 3.0s WAV files: 3 folds x (2 XC pos/neg, 1 RW pos, 1 ESC50 neg)
    sr = 16000
    rng = np.random.default_rng(7)
    ewi_rows = []
    mf_rows = []
    for f in range(3):
        for cohort, site, ds, tag, state, strat in (
            ("xeno-canto", "xeno-canto", "xc", "xc", "1", "not_applicable"),
            ("xeno-canto", "xeno-canto", "xc", "xc", "0", "other_bird_clean"),
            ("rwtrain", "unknown", "unknown", "rwtrain", "1", "not_applicable"),
            ("esc50", "esc50", "esc50", "esc50", "0", "environment_clean"),
        ):
            iid = f"{cohort}_f{f}_{state}"
            rel_wav = f"audio/16k/{iid}.wav"
            wav_p = rel_root / rel_wav
            sig = rng.normal(0.0, 0.1, size=int(3.0 * sr)).astype(np.float32)
            sf.write(str(wav_p), sig, sr)
            w_sha = sha256_file(wav_p)
            v1_gid = f"v1_orig_{iid}"
            v1_fold = (f + 1) % 3  # deliberately different from overlay_development_fold!
            ov_gid = f"og2_{iid}"
            ov_fold = f
            for wi, (s0, s1) in enumerate(((0.0, 1.5), (1.5, 3.0))):
                ewi_rows.append(
                    {
                        "window_id": f"{iid}_w{wi}",
                        "instance_id": iid,
                        "recording_id": iid,
                        "split_group_id": v1_gid,
                        "hard_group_id": f"hg_{iid}",
                        "session_cluster_id": f"sc_{iid}",
                        "split_role": "train",
                        "development_fold": v1_fold,
                        "formal_use_status": "permitted",
                        "possible_overlap_cross_split": False,
                        "is_teacher_only_view": False,
                        "canonical_32k_path": rel_wav,
                        "canonical_16k_path": rel_wav,
                        "window_length_s": 1.5,
                        "start_s": s0,
                        "end_s": s1,
                        "eligible": True,
                        "is_teacher_view": False,
                        "is_padded": False,
                    }
                )
            for tid in DEFAULT_TARGETS:
                mf_rows.append(
                    {
                        "instance_id": iid,
                        "target_id": tid,
                        "split_group_id": v1_gid,
                        "v1_split_group_id": v1_gid,
                        "development_fold": v1_fold,
                        "v1_development_fold": v1_fold,
                        "overlay_group_id": ov_gid,
                        "overlay_development_fold": ov_fold,
                        "hard_group_id": f"hg_{iid}",
                        "session_cluster_id": f"sc_{iid}",
                        "split_role": "train",
                        "formal_use_status": "permitted",
                        "source_cohort": cohort,
                        "source_site": site,
                        "source_dataset": ds,
                        "raw_source_tag": tag,
                        "target_state": state,
                        "bag_state": state,
                        "release_loss_mask": 1 if state == "1" else 0,
                        "label_origin": "folder_category",
                        "label_strength": "weak",
                        "contamination_screen_complete": True,
                        "clean_negative_eligible": state == "0",
                        "negative_stratum": strat,
                        "decoded_duration_s": 3.0,
                        "canonical_16k_path": rel_wav,
                        "canonical_16k_sha256": w_sha,
                        "rw_stream_key": f"rw_stream:quelea:tail={10 + f}" if cohort == "rwtrain" else None,
                    }
                )

    ewi_df = pd.DataFrame(ewi_rows)
    ewi_df.to_parquet(rel_root / "policy" / "evaluation_window_index.parquet", index=False)
    mf_df = pd.DataFrame(mf_rows)

    lp = TrainingLabelPolicy.model_validate(
        {
            "metadata": {
                "version": "2.0.0",
                "owner_approved": True,
                "approved_by": "test",
                "approval_date": "2026-12-23",
                "rationale": "test",
                "source_release_id": "run_test",
                "dataset_schema_version": "1.4",
            },
            "allowed_development_roles": ["train", "validation"],
            "positives": {"allowed_label_origins": ["folder_category"], "allowed_label_strengths": ["weak"]},
            "negatives": {
                "allowed_negative_strata": ["environment_clean", "other_bird_clean"],
                "authorize_downstream_training_mask_override": True,
            },
            "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
            "balancing_strategy": "none",
            "incomplete_screen_policy": "exclude",
            "cross_split_overlap_policy": "flag_and_sensitivity",
            "pretrained_exposure_policy": "not_applicable_task_trained",
            "unknown_provenance_policy": "retain_disclose",
            "training_cohort_scope": "xeno_canto_only",
        }
    )

    fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=16000, n_mels=16, f_max_hz=7500.0)
    reader = DatasetV1Reader(rel_root)
    samples, _, load_report = _load_bag_samples_from_release(
        reader=reader,
        manifest_df=mf_df,
        label_policy=lp,
        window_length_s=1.5,
        sample_rate_hz=16000,
        fixed_window_count=2,
        feature_cfg=fcfg,
        cache_dir=tmp_path / "cache",
        seed=202604,
        fold_col="overlay_development_fold",
    )
    assert load_report["training_cohort_scope"] == "xeno_canto_only"
    assert load_report["retained_train_scope_instances"] == 6  # XC only!
    assert load_report["retained_eval_only_cross_source_instances"] == 6  # RW + ESC-50 eval only!

    for b in samples:
        if b.source_cohort == "xeno-canto":
            assert b.mask.sum() > 0
        else:
            assert b.mask.sum() == 0, f"Non-XC cohort {b.source_cohort} leaked into training mask!"
            assert b.eval_mask is not None and b.eval_mask.sum() > 0

    cfg = MILTrainConfig(
        experiment_id="xc_scope_e2e",
        model_family="crnn_mil",
        pooling_mode="mean",
        epochs=1,
        batch_size_bags=4,
        seed=202604,
        bootstrap_replicates=20,
        dataset_release_id="run_test",
        dataset_manifest_sha256="1" * 64,
        dataset_schema_version="1.4",
        split_fold_protocol="option_a_five_fold_combined_train_validation",
        grouping_overlay_version="2.0.0",
        overlay_manifest_sha256="2" * 64,
        group_key="overlay_group_id",
        fold_col="overlay_development_fold",
        primary_metric="within_xc_macro_average_precision",
        threshold_source="xeno-canto_oof_only",
    )
    res = run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=4, pooling_mode="mean", dropout=0.0, top_k=1),
        cfg,
        tmp_path / "out",
    )
    oof_df = pd.read_parquet(res["oof_predictions_path"])
    assert {"v1_split_group_id", "v1_development_fold", "overlay_group_id", "overlay_development_fold", "in_training_scope"}.issubset(oof_df.columns)
    assert set(oof_df["source_cohort"].unique()) == {"xeno-canto", "rwtrain", "esc50"}
    assert oof_df.loc[oof_df["source_cohort"] == "xeno-canto", "in_training_scope"].all()
    assert not oof_df.loc[oof_df["source_cohort"] != "xeno-canto", "in_training_scope"].any()
    # Original Dataset v1 fold MUST remain preserved distinctly from overlay_development_fold
    assert (oof_df["v1_development_fold"].astype(int) != oof_df["overlay_development_fold"].astype(int)).all()
    assert res["threshold_source"] == "xeno-canto_oof_only"
    assert res["deployment_thresholds_oof"] == res["primary_within_xc_headline"]["xc_thresholds"]

