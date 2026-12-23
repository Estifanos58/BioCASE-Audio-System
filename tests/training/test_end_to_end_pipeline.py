"""End-to-end integration tests for Phases 0-10 and all corrective review fixes."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import biocase_training.evaluation.locked_test as locked_test_mod
from biocase_training.audio.features import FingerprintedFeatureCache, compute_window_signature
from biocase_training.distillation.oof_align import OOFLeakageError
from biocase_training.evaluation.locked_test import (
    compute_preprocessing_fingerprint_from_config,
    run_one_shot_locked_test_evaluation,
)
from biocase_training.evaluation.metrics import FinalLockedTestPermit, LockedTestGuardError
from biocase_training.export.deployment import (
    HardwareDecisionSpec,
    HardwareGateBlockedError,
    export_esp32_tflite_int8,
    export_host_dynamic_int8_proxy,
)
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    BootstrapConfig,
    CrossTargetExperimentPolicy,
    MinimumSupportConfig,
    NegativeLabelRule,
    PolicyBlockedError,
    PolicyMetadata,
    PositiveLabelRule,
    SelectionPolicy,
    ShortcutGateConfig,
    TrainingLabelPolicy,
    load_cross_target_policy,
)
from biocase_training.models.birdnet.adapter import load_local_birdnet_v3_adapter
from biocase_training.models.interfaces import ModelContractError, ModelRegistryEntry, verify_local_checkpoint_file
from biocase_training.models.optional_transformer.adapter import OptionalTransformerGate
from biocase_training.models.perch.adapter import _compute_savedmodel_digest, load_local_perch_v2_adapter
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.registry.run_registry import get_training_code_fingerprint, sha256_file, sha256_json
from biocase_training.release.reader import DatasetV1Reader
from biocase_training.shortcuts.baselines import build_phase_1_5_data_adequacy_report
from biocase_training.training.encoder_benchmark import run_frozen_encoder_benchmark
from biocase_training.training.mil_runner import BagTensorSample, MILTrainConfig, run_mil_cross_validation
from biocase_training.training.teacher_pipeline import (
    attach_aligned_teacher_targets_to_student_bags,
    compare_direct_vs_distilled_student,
    generate_fitted_teacher_oof_from_folds,
    package_and_audit_oof_teacher_predictions,
    select_research_teacher,
    verify_teacher_oof_artifact,
)
from biocase_training.training.trainer import (
    save_torch_checkpoint,
    verify_all_training_gates,
    verify_phase_1_5_readiness,
)
from tests.training.test_release_and_manifests import _make_synthetic_release


def _write_locked_policy_set(policy_dir: Path, info: object, label_policy_path: Path, selection_policy_path: Path) -> None:
    policy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(label_policy_path, policy_dir / "training_label_policy.yaml")
    shutil.copyfile(selection_policy_path, policy_dir / "selection_policy.yaml")
    selection = yaml.safe_load(selection_policy_path.read_text(encoding="utf-8"))
    meta = dict(selection["metadata"])
    meta["dataset_schema_version"] = str(getattr(info, "schema_version"))
    cv = {
        "metadata": meta,
        "protocol": selection["development_protocol"],
        "validation_role_is_untouched_holdout": False,
        "minimum_positive_groups_per_target_fold": 1,
        "minimum_negative_groups_per_target_fold": 1,
        "minimum_positive_hours_per_target_fold": 0.01,
        "minimum_negative_hours_per_target_fold": 0.01,
    }
    shortcut = {
        "metadata": meta,
        "practical_delta_macro_ap": selection["shortcut_gate"]["practical_delta_macro_ap"],
        "disqualifying_outcomes": [
            "shortcut_gate_failed",
            "within_cohort_shortcut_failed",
            "insufficient_cohort_support",
        ],
    }
    exposure = {
        "metadata": meta,
        "allow_kaggle_private_audio_upload": False,
        "approved_pretrained_checkpoints": ["f" * 64],
    }
    for name, value in (
        ("development_cv_policy.yaml", cv),
        ("shortcut_policy.yaml", shortcut),
        ("exposure_policy.yaml", exposure),
    ):
        (policy_dir / name).write_text(yaml.safe_dump(value), encoding="utf-8")


def _make_approved_label_policy(**overrides: object) -> TrainingLabelPolicy:
    kw: dict[str, object] = {
        "metadata": PolicyMetadata(
            version="1.0",
            owner_approved=True,
            approved_by="owner",
            approval_date="2026-12-20",
            source_release_id="rel_test",
            rationale="synthetic test policy",
        ),
        "allowed_development_roles": ["train", "validation"],
        "positives": PositiveLabelRule(
            allowed_label_origins=["dataset_metadata"],
            allowed_label_strengths=["weak_recording"],
            required_release_loss_mask=1,
            exclude_label_conflicts=True,
        ),
        "negatives": NegativeLabelRule(
            allowed_negative_strata=["environment_clean", "other_bird_clean"],
            require_clean_negative_eligible=True,
            require_contamination_screen_complete=True,
            authorize_downstream_training_mask_override=True,
        ),
        "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
        "balancing_strategy": "none",
        "incomplete_screen_policy": "exclude",
        "cross_split_overlap_policy": "flag_and_sensitivity",
        "pretrained_exposure_policy": "disclose",
        "unknown_provenance_policy": "exclude",
    }
    kw.update(overrides)
    return TrainingLabelPolicy(**kw)  # type: ignore[arg-type]


def _make_synthetic_bags(n_per_fold: int = 8, feat_shape: tuple[int, ...] = (2, 16, 16), seed: int = 42) -> list[BagTensorSample]:
    rng = np.random.default_rng(seed)
    samples: list[BagTensorSample] = []
    for f in (0, 1):
        for i in range(n_per_fold):
            is_pos = i % 2 == 0
            x = rng.normal(loc=1.0 if is_pos else -1.0, scale=0.5, size=feat_shape).astype(np.float32)
            y = np.array([1.0 if is_pos else 0.0, 1.0 if is_pos else 0.0, 1.0 if is_pos else 0.0], dtype=np.float32)
            m = np.ones(3, dtype=np.float32)
            w = np.ones(3, dtype=np.float32)
            samples.append(
                BagTensorSample(
                    instance_id=f"f{f}_i{i}",
                    split_group_id=f"sg_f{f}_{i}",
                    hard_group_id=f"hg_f{f}_{i}",
                    session_cluster_id=f"sc_f{f}_{i}",
                    split_role="train" if f == 0 else "validation",
                    development_fold=f,
                    source_cohort="xeno-canto",
                    features=x,
                    y=y,
                    mask=m,
                    weights=w,
                    decoded_duration_s=5.0,
                    possible_overlap_cross_split=(i == 0),
                    window_ids=tuple(f"f{f}_i{i}_w{w}" for w in range(feat_shape[0])),
                    window_starts_s=tuple(float(w) * 1.5 for w in range(feat_shape[0])),
                    window_ends_s=tuple(float(w) * 1.5 + 1.5 for w in range(feat_shape[0])),
                )
            )
    return samples


def test_checksums_sha256_digest_mismatch_and_non_audio_tamper(tmp_path: Path) -> None:
    rel = _make_synthetic_release(tmp_path / "rel")
    # 1. Tamper a non-audio report file (not in REQUIRED_PARQUET_COLUMNS!)
    card_p = rel / "release/dataset_card.md"
    card_p.write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Artifact checksum mismatch"):
        DatasetV1Reader(rel).preflight(verify_all_audio_checksums=False)

    # 2. Restore card, then corrupt digest inside checksums.sha256 (same paths!)
    rel2 = _make_synthetic_release(tmp_path / "rel2")
    sha_p = rel2 / "release/checksums.sha256"
    lines = sha_p.read_text(encoding="utf-8").splitlines()
    lines[0] = "0" * 64 + "  " + lines[0].split("  ", 1)[1]
    sha_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="digest mismatch vs release_manifest.json"):
        DatasetV1Reader(rel2).preflight(verify_all_audio_checksums=False)


def test_policy_gates_validate_all_decisions_and_cross_target(tmp_path: Path) -> None:
    # Enabled cross-target policy with owner_approved=False or missing rationale MUST fail
    ctp_p = tmp_path / "cross_target_experiment_policy.yaml"
    ctp_p.write_text(
        "enabled: true\nmetadata:\n  owner_approved: true\n  version: '1.0'\n",
        encoding="utf-8",
    )
    with pytest.raises(PolicyBlockedError, match="approved_by"):
        load_cross_target_policy(ctp_p, require_approved_if_enabled=True)

    # Phase 1.5 gate MUST block incomplete policies even if approved_label_policy=True and all folds have both classes
    rel = _make_synthetic_release(tmp_path / "rel")
    reader = DatasetV1Reader(rel)
    from biocase_training.data.manifests import build_recording_target_manifest

    mf = build_recording_target_manifest(reader)
    # Give every target at least one positive per fold in our synthetic test fixture so we test policy/support gates specifically
    mf_bal = mf.copy()
    mf_bal.loc[mf_bal["instance_id"].isin(["inst_p1", "inst_p2"]), "target_state"] = "1"
    mf_bal.loc[mf_bal["instance_id"].isin(["inst_p1", "inst_p2"]), "bag_state"] = "1"
    pay, _ = build_phase_1_5_data_adequacy_report(
        reader,
        mf_bal,
        approved_label_policy=True,
        all_required_policies_approved=False,
        policy_unresolved_count=5,
    )
    assert pay["gate_status"] == "blocked_incomplete_or_unapproved_policies"

    # Support threshold failure blocks even when policies approved
    pay2, _ = build_phase_1_5_data_adequacy_report(
        reader,
        mf_bal,
        approved_label_policy=True,
        all_required_policies_approved=True,
        policy_unresolved_count=0,
        min_pos_groups_per_fold=100,
    )
    assert pay2["gate_status"] == "blocked_below_minimum_fold_support"

    # Missing class in fold blocks on original unbalanced fixture
    pay3, _ = build_phase_1_5_data_adequacy_report(
        reader,
        mf,
        approved_label_policy=True,
        all_required_policies_approved=True,
        policy_unresolved_count=0,
    )
    assert pay3["gate_status"] == "blocked_missing_class_in_fold"


def test_e2e_mil_cv_resume_teacher_oof_distill_export_and_locked_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    samples = _make_synthetic_bags(n_per_fold=8, feat_shape=(2, 16, 16))
    cfg = MILTrainConfig(
        experiment_id="e2e_crnn",
        pooling_mode="attention",
        epochs=2,
        batch_size_bags=4,
        bootstrap_replicates=40,
        spec_augment_train_only=True,
    )
    mil_dir = tmp_path / "mil"
    res = run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="attention"),
        cfg,
        mil_dir,
        resume=False,
    )
    assert res["macro_average_precision"] is not None
    assert "overlap_sensitivity" in res and "cohort_metrics" in res
    assert res["fold_summaries"][0]["pooling_diagnostics"].get("mean_normalized_attention_entropy") is not None

    # Safe resume run re-loads checkpoints without error
    res_r = run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="attention"),
        MILTrainConfig(experiment_id="e2e_crnn", pooling_mode="attention", epochs=3, batch_size_bags=4, bootstrap_replicates=40, spec_augment_train_only=True),
        mil_dir,
        resume=True,
    )
    assert res_r["fold_summaries"][0]["epochs_run"] == 3

    # Phase 6: Teacher selection (qualified vs unqualified)
    sel_pol = SelectionPolicy(
        metadata=PolicyMetadata(version="1", owner_approved=True, approved_by="o", approval_date="2026-12-20", source_release_id="r", rationale="ok"),
        development_protocol="option_a_five_fold_combined_train_validation",
        shortcut_gate=ShortcutGateConfig(practical_delta_macro_ap=0.05, require_paired_ci_lower_bound_above_margin=True),
        minimum_support=MinimumSupportConfig(per_target_per_fold_positive_groups=1, per_target_per_fold_negative_groups=1, per_target_per_cohort_both_classes=1),
        finalist_seeds=1,
        threshold_method="max_f1",
        calibration_method="none",
        tie_breaking_rules=["smaller_model"],
    )
    sel_res = select_research_teacher(
        [
            {"experiment_id": "bad", "macro_average_precision": 0.9, "n_seeds": 1, "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.01, "delta_macro_ap_mean": 0.03}},
        ],
        sel_pol,
        tmp_path / "teacher_none",
    )
    assert sel_res["status"] == "no_qualified_teacher"

    checkpoint_paths = {
        str(fold): mil_dir / f"fold_{fold}" / "checkpoints" / "best_model.pt"
        for fold in res["folds"]
    }
    checkpoint_hashes = {key: sha256_file(path) for key, path in checkpoint_paths.items()}
    qualified_candidate = {
        "experiment_id": "good",
        "macro_average_precision": 0.9,
        "n_seeds": 1,
        "model_family": "task_trained_mil",
        "architecture": "crnn_mil",
        "model_config": {"architecture": "crnn_mil", "pooling_mode": "attention"},
        "checkpoint_hashes": checkpoint_hashes,
        "checkpoint_artifacts": {
            key: {"path": str(checkpoint_paths[key]), "sha256": digest}
            for key, digest in checkpoint_hashes.items()
        },
        "folds": list(res["folds"]),
        "support_summary": res["support_summary"],
        "within_cohort_shortcut_comparison": {"status": "ok", "passed": True},
        "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.12, "delta_macro_ap_mean": 0.20},
    }
    sel_ok = select_research_teacher(
        [qualified_candidate],
        sel_pol,
        tmp_path / "teacher_ok",
    )
    assert sel_ok["status"] == "teacher_selected" and sel_ok["selected_teacher"]["experiment_id"] == "good"

    # Phase 7: OOF teacher packaging & audit
    sa_df = pd.DataFrame([(s.instance_id, s.split_group_id, s.split_role) for s in samples], columns=["instance_id", "split_group_id", "split_role"])
    win_oof = pd.read_parquet(mil_dir / "oof_window_predictions.parquet")
    fit_groups = {int(k): set(v) for k, v in json.loads((mil_dir / "fit_groups_by_fold.json").read_text()).items()}
    oof_audit = package_and_audit_oof_teacher_predictions(
        win_oof, sa_df, fit_groups, teacher_checkpoint_sha256="ck123", fitted_head_sha256="hd123", output_dir=tmp_path / "oof_pkg"
    )
    assert oof_audit["status"] == "passed"

    # Phase 8: Temporal alignment + direct vs distilled DS-CNN student comparison
    stu_win_df = pd.DataFrame(
        [
            {"window_id": wid, "instance_id": s.instance_id, "start_s": s_s, "end_s": e_s}
            for s in samples
            for wid, s_s, e_s in zip(s.window_ids, s.window_starts_s, s.window_ends_s)
        ]
    )
    dist_samples, align_stats = attach_aligned_teacher_targets_to_student_bags(
        samples, stu_win_df, pd.read_parquet(oof_audit["oof_teacher_path"])
    )
    assert align_stats["coverage_fraction"] > 0.0
    comp = compare_direct_vs_distilled_student(
        samples,
        dist_samples,
        lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1),
        MILTrainConfig(experiment_id="stu_e2e", epochs=1, batch_size_bags=4, bootstrap_replicates=30),
        tmp_path / "distill",
        require_nested_teacher_oof=False,
    )
    assert "paired_delta_distilled_minus_direct" in comp

    # Phase 9: Hardware-gated export & quantization drift
    spec = HardwareDecisionSpec(
        board_variant="ESP32-S3",
        flash_budget_kb=4096,
        tensor_arena_ram_kb=512,
        psram_available_kb=8192,
        microphone_model="INMP441",
        inference_runtime="tflite_micro",
        max_window_latency_ms=500.0,
        owner_approved=True,
    )
    stu = build_dscnn_student(n_mels=16, width=8, num_blocks=1)
    rep = export_host_dynamic_int8_proxy(stu, torch.randn(1, 2, 16, 16), spec, tmp_path / "export", warmup_runs=1, timed_runs=2)
    assert rep["esp32_deployable"] is False
    assert rep["export_target"] == "host_pytorch_proxy_only"
    assert rep["host_dynamic_int8_size_kb"] > 0 and "quantization_drift" in rep

    # Phase 10: One-shot locked-test evaluation + release-level lockfile enforcement
    rel = _make_synthetic_release(tmp_path / "rel_lt")
    reader = DatasetV1Reader(rel)
    info = reader.preflight(verify_all_audio_checksums=False)
    from biocase_training.data.manifests import build_recording_target_manifest

    locked_mf = build_recording_target_manifest(reader, allowed_roles={"locked_test"})
    cs_df = reader.read_table("facts/cross_split_candidates.parquet")
    preds_lt = pd.DataFrame(
        [("inst_lt", target, 0.9) for target in DEFAULT_TARGETS],
        columns=["instance_id", "target_id", "prob"],
    )
    ck_p = tmp_path / "final_model.pt"
    model_config = {"architecture": "test_locked_model", "width": 4}
    preprocessing_config = {"feature_type": "ei_mfe", "sample_rate_hz": 16000, "n_mels": 40}
    torch.save(
        {
            "metadata": {
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "model_architecture": "test_locked_model",
                "model_config": model_config,
                "preprocessing_config": preprocessing_config,
            }
        },
        ck_p,
    )
    import yaml as _yaml

    lp_p = tmp_path / "label_policy.yaml"
    lp_p.write_text(
        _yaml.safe_dump(
            {
                "metadata": {"version": "1.0", "owner_approved": True, "approved_by": "owner", "approval_date": "2026-12-21", "source_release_id": info.run_id, "rationale": "test"},
                "allowed_formal_use_statuses": ["permitted"],
                "allowed_development_roles": ["train", "validation"],
                "positives": {"allowed_label_origins": ["folder_and_source_metadata"], "allowed_label_strengths": ["weak"], "required_release_loss_mask": 1},
                "negatives": {"allowed_negative_strata": ["environment_clean"], "require_clean_negative_eligible": True, "require_contamination_screen_complete": True, "authorize_downstream_training_mask_override": True},
                "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
                "balancing_strategy": "none",
                "incomplete_screen_policy": "exclude",
                "cross_split_overlap_policy": "flag_and_sensitivity",
                "pretrained_exposure_policy": "disclose",
                "unknown_provenance_policy": "exclude",
            }
        ),
        encoding="utf-8",
    )
    sp_p = tmp_path / "sel_policy.yaml"
    sp_p.write_text(
        _yaml.safe_dump(
            {
                "metadata": {"version": "1.0", "owner_approved": True, "approved_by": "owner", "approval_date": "2026-12-21", "source_release_id": info.run_id, "rationale": "test"},
                "development_protocol": "option_a_five_fold_combined_train_validation",
                "shortcut_gate": {"practical_delta_macro_ap": 0.05, "require_paired_ci_lower_bound_above_margin": True},
                "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1},
                "finalist_seeds": 1,
                "threshold_method": "max_f1",
                "calibration_method": "none",
                "tie_breaking_rules": ["smaller_model"],
            }
        ),
        encoding="utf-8",
    )
    pp_cfg = tmp_path / "preprocess.yaml"
    pp_cfg.write_text("feature_type: ei_mfe\nsample_rate_hz: 16000\nn_mels: 40\n", encoding="utf-8")
    policy_dir = tmp_path / "locked_policies"
    _write_locked_policy_set(policy_dir, info, lp_p, sp_p)
    pp_fp = compute_preprocessing_fingerprint_from_config(pp_cfg)
    permit = FinalLockedTestPermit(
        code_fingerprint=get_training_code_fingerprint(),
        model_checkpoint_sha256=sha256_file(ck_p),
        preprocessing_fingerprint=pp_fp,
        label_policy_sha256=sha256_file(lp_p),
        selection_policy_sha256=sha256_file(sp_p),
        thresholds_by_target={t: 0.5 for t in DEFAULT_TARGETS},
        preregistered_at_utc="2026-12-20T00:00:00Z",
        owner_confirmed_one_shot=True,
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        model_architecture="test_locked_model",
        model_config_sha256=sha256_json(model_config),
    )
    pred_prov_p = tmp_path / "preds_lt.provenance.json"
    pred_prov_p.write_text(
        json.dumps(
            {
                "model_checkpoint_sha256": permit.model_checkpoint_sha256,
                "preprocessing_fingerprint": pp_fp,
                "code_fingerprint": permit.code_fingerprint,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_release_id": info.run_id,
                "dataset_schema_version": info.schema_version,
                "model_architecture": "test_locked_model",
            }
        ),
        encoding="utf-8",
    )
    lock_dir = tmp_path / "global_locks"
    monkeypatch.setattr(
        locked_test_mod,
        "_default_release_lock_path",
        lambda sha: lock_dir / f"locked_test_executed_{sha[:24]}.json",
    )
    lt_res = run_one_shot_locked_test_evaluation(
        permit=permit,
        predictions_df=preds_lt,
        manifest_df=None,
        cross_split_candidates_df=None,
        output_dir=tmp_path / "lt_out",
        dataset_manifest_sha256=info.manifest_sha256,
        checkpoint_path=ck_p,
        label_policy_path=lp_p,
        selection_policy_path=sp_p,
        preprocessing_config_path=pp_cfg,
        bootstrap_replicates=20,
        dataset_release_id=info.run_id,
        dataset_schema_version=info.schema_version,
        predictions_provenance_path=pred_prov_p,
        manifest_loader=lambda: locked_mf,
        cross_split_candidates_loader=lambda: cs_df,
        policy_dir=policy_dir,
    )
    assert "full_and_candidate_overlap_sensitivity" in lt_res
    assert lt_res["eligibility_contract"] == "approved_training_label_policy_derive_training_masks"
    with pytest.raises(LockedTestGuardError, match="already exists"):
        run_one_shot_locked_test_evaluation(
            permit=permit,
            predictions_df=preds_lt,
            manifest_df=None,
            cross_split_candidates_df=None,
            output_dir=tmp_path / "lt_out_other",  # Changing output_dir MUST NOT bypass release-level lock!
            dataset_manifest_sha256=info.manifest_sha256,
            checkpoint_path=ck_p,
            label_policy_path=lp_p,
            selection_policy_path=sp_p,
            preprocessing_config_path=pp_cfg,
            bootstrap_replicates=20,
            dataset_release_id=info.run_id,
            dataset_schema_version=info.schema_version,
            predictions_provenance_path=pred_prov_p,
            manifest_loader=lambda: locked_mf,
            cross_split_candidates_loader=lambda: cs_df,
            policy_dir=policy_dir,
        )


def test_encoder_benchmark_and_track_d_gate_with_pinned_mock(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    ckpt_p = tmp_path / "mock.bin"
    ckpt_p.write_bytes(b"mock-weights")
    sha = sha256_file(ckpt_p)
    assert verify_local_checkpoint_file(ckpt_p, sha) == sha
    with pytest.raises(ModelContractError, match="mismatch"):
        verify_local_checkpoint_file(ckpt_p, "0" * 64)

    class _MockAdapter:
        def __init__(self, role: str = "pretrained_reference") -> None:
            self.entry = ModelRegistryEntry(
                model_name="MockEnc",
                version="1.0",
                family="mock",
                role=role,
                official_source_url="https://example.org/model",
                license_name="Apache-2.0",
                declared_pretraining_corpora="synthetic",
                checkpoint_sha256=sha,
                sample_rate_hz=16000,
                segment_length_s=1.0,
                variable_length_supported=True,
                channels=1,
                embedding_dim=8,
                backend="mock",
                finetuning_supported=False,
                target_label_mapping={t: t for t in DEFAULT_TARGETS},
                cohort_exposure={"xeno-canto": "possible_overlap"},
            )

        def validate_input(self, wave: np.ndarray, sr_hz: int) -> None:
            assert sr_hz == 16000

        def extract_embeddings(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
            return np.ones((windows.shape[0], 8), dtype=np.float32) * float(windows.mean())

        def predict_native_scores(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
            return np.full((windows.shape[0], 3), 0.7 if float(windows.mean()) > 0 else 0.2, dtype=np.float32)

    rows = []
    wins = {}
    shas = {}
    win_meta = {}
    for f in (0, 1):
        for i in range(6):
            iid = f"e{f}_{i}"
            is_pos = i % 2 == 0
            wins[iid] = np.full((2, 16000), 0.5 if is_pos else -0.5, dtype=np.float32)
            shas[iid] = f"sha_{iid}"
            win_meta[iid] = ((f"{iid}_w0", f"{iid}_w1"), (0.0, 1.0), (1.0, 2.0))
            for t in DEFAULT_TARGETS:
                rows.append((
                    iid, f"sg_{iid}", f"hg_{iid}", f"sc_{iid}", "train", f, "permitted", "xeno-canto", "xeno-canto", "xeno-canto", t,
                    "1" if is_pos else "0", "1" if is_pos else "0", 1 if is_pos else 0,
                    "dataset_metadata", "weak_recording", False, True, not is_pos,
                    "not_negative" if is_pos else "environment_clean", "", 4.0, False,
                ))
    mf = pd.DataFrame(rows, columns=[
        "instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold",
        "formal_use_status", "source_cohort", "source_site", "source_dataset", "target_id", "target_state", "bag_state", "release_loss_mask",
        "label_origin", "label_strength", "provenance_conflict_flag", "contamination_screen_complete",
        "clean_negative_eligible", "negative_stratum", "concordance_state", "decoded_duration_s", "possible_overlap_cross_split",
    ])
    lp = _make_approved_label_policy()

    # Track D gate MUST block optional transformer (both omitted and incomplete gate)
    with pytest.raises(ModelContractError, match="requires OptionalTransformerGate"):
        run_frozen_encoder_benchmark(_MockAdapter("optional_transformer"), wins, shas, mf, tmp_path / "cache", tmp_path / "opt", label_policy=lp, epochs=1, bootstrap_replicates=20, window_meta_by_instance=win_meta, approved_checkpoint_sha256s=[sha], required_exposure_cohorts=["xeno-canto"], allowed_exposure_labels=["possible_overlap"])
    with pytest.raises(ModelContractError, match="Track D optional transformer gate blocked"):
        run_frozen_encoder_benchmark(
            _MockAdapter("optional_transformer"),
            wins,
            shas,
            mf,
            tmp_path / "cache",
            tmp_path / "opt",
            label_policy=lp,
            epochs=1,
            bootstrap_replicates=20,
            optional_transformer_gate=OptionalTransformerGate(),
            window_meta_by_instance=win_meta,
            approved_checkpoint_sha256s=[sha],
            required_exposure_cohorts=["xeno-canto"],
            allowed_exposure_labels=["possible_overlap"],
        )

    res = run_frozen_encoder_benchmark(_MockAdapter("pretrained_reference"), wins, shas, mf, tmp_path / "cache", tmp_path / "enc", label_policy=lp, epochs=1, bootstrap_replicates=20, pooling_mode="linear_mean_pool", window_meta_by_instance=win_meta, approved_checkpoint_sha256s=[sha], required_exposure_cohorts=["xeno-canto"], allowed_exposure_labels=["possible_overlap"])
    assert res["zero_shot_native_summary"]["is_zero_shot_native"] is True
    assert res["zero_shot_native_summary"]["macro_average_precision"] == 1.0
    assert res["fitted_head_cv_summary"]["macro_average_precision"] is not None


def test_phase_1_5_readiness_gate_blocks_missing_blocked_stale_and_low_support(tmp_path: Path) -> None:
    from types import SimpleNamespace

    cv_pol = SimpleNamespace(
        minimum_positive_groups_per_target_fold=5,
        minimum_negative_groups_per_target_fold=5,
        minimum_positive_hours_per_target_fold=0.1,
        minimum_negative_hours_per_target_fold=0.1,
    )
    rep_p = tmp_path / "phase_1_5.json"
    with pytest.raises(PolicyBlockedError, match="missing"):
        verify_phase_1_5_readiness(rep_p, "msha", {"lp": "p1"}, cv_pol)

    base = {
        "gate_status": "ready_for_supervised_phase_4",
        "all_required_policies_approved": True,
        "policy_unresolved_count": 0,
        "all_target_folds_have_both_classes": True,
        "support_failures": [],
        "dataset_manifest_sha256": "msha",
        "policy_hashes": {"lp": "p1"},
        "per_target_fold_support": [
            {"target_id": "red_billed_quelea", "development_fold": 0, "pos_groups": 6, "clean_neg_groups": 6, "pos_hours": 0.2, "clean_neg_hours": 0.2}
        ],
    }
    rep_p.write_text(json.dumps(base), encoding="utf-8")
    assert verify_phase_1_5_readiness(rep_p, "msha", {"lp": "p1"}, cv_pol)["gate_status"] == "ready_for_supervised_phase_4"

    # Blocked status
    rep_p.write_text(json.dumps({**base, "gate_status": "blocked_incomplete_or_unapproved_policies"}), encoding="utf-8")
    with pytest.raises(PolicyBlockedError, match="gate blocked"):
        verify_phase_1_5_readiness(rep_p, "msha", {"lp": "p1"}, cv_pol)

    # Stale manifest hash
    rep_p.write_text(json.dumps({**base, "dataset_manifest_sha256": "old_sha"}), encoding="utf-8")
    with pytest.raises(PolicyBlockedError, match="stale"):
        verify_phase_1_5_readiness(rep_p, "msha", {"lp": "p1"}, cv_pol)

    # Stale policy hash
    rep_p.write_text(json.dumps({**base, "policy_hashes": {"lp": "old_pol"}}), encoding="utf-8")
    with pytest.raises(PolicyBlockedError, match="stale for policy"):
        verify_phase_1_5_readiness(rep_p, "msha", {"lp": "p1"}, cv_pol)

    # Below minimum support thresholds
    rep_p.write_text(
        json.dumps(
            {
                **base,
                "per_target_fold_support": [
                    {"target_id": "red_billed_quelea", "development_fold": 0, "pos_groups": 2, "clean_neg_groups": 6, "pos_hours": 0.05, "clean_neg_hours": 0.2}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(PolicyBlockedError, match="minimum fold support"):
        verify_phase_1_5_readiness(rep_p, "msha", {"lp": "p1"}, cv_pol)


def test_oof_timestamps_reject_missing_window_metadata(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    bad_samples = []
    for s in _make_synthetic_bags(n_per_fold=6, feat_shape=(2, 16, 16)):
        bad_samples.append(
            BagTensorSample(
                instance_id=s.instance_id,
                split_group_id=s.split_group_id,
                hard_group_id=s.hard_group_id,
                session_cluster_id=s.session_cluster_id,
                split_role=s.split_role,
                development_fold=s.development_fold,
                source_cohort=s.source_cohort,
                features=s.features,
                y=s.y,
                mask=s.mask,
                weights=s.weights,
                decoded_duration_s=s.decoded_duration_s,
                possible_overlap_cross_split=s.possible_overlap_cross_split,
                window_ids=(),
                window_starts_s=(),
                window_ends_s=(),
            )
        )
    with pytest.raises(ValueError, match="Refusing to fabricate artificial timestamps"):
        run_mil_cross_validation(
            bad_samples,
            lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            MILTrainConfig(experiment_id="no_ts", epochs=1, batch_size_bags=4, bootstrap_replicates=10),
            tmp_path / "no_ts",
        )


def test_checkpoint_resume_restores_best_epoch_weights_and_history(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    samples = _make_synthetic_bags(n_per_fold=6, feat_shape=(2, 16, 16), seed=7)
    out_dir = tmp_path / "resume_best"
    cfg = MILTrainConfig(experiment_id="resbest", pooling_mode="mean", epochs=1, batch_size_bags=3, bootstrap_replicates=10)
    run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        cfg,
        out_dir,
        resume=False,
    )
    oof_before = pd.read_parquet(out_dir / "oof_predictions.parquet")
    oof_before_f0 = oof_before[oof_before["development_fold"] == 0].sort_values(["instance_id", "target_id"])
    # Tamper latest checkpoint weights to sentinel values while keeping best_model.pt at epoch 0,
    # then resume with epochs=1 (no new epochs run) and verify OOF predictions match best_model.pt, NOT latest!
    ckpt_dir = out_dir / "fold_0" / "checkpoints"
    latest = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8"))
    best_p = ckpt_dir / latest["best_model_file"]
    best_payload = torch.load(str(best_p), map_location="cpu", weights_only=False)

    latest_p = ckpt_dir / latest["checkpoint_file"]
    lat_payload = torch.load(str(latest_p), map_location="cpu", weights_only=False)
    for k in lat_payload["model_state_dict"]:
        if lat_payload["model_state_dict"][k].is_floating_point():
            lat_payload["model_state_dict"][k] = torch.full_like(lat_payload["model_state_dict"][k], 50.0)
    lat_payload["metadata"]["history"] = [{"epoch": 0, "train_loss": 0.123, "val_macro_ap": 0.99}]
    lat_payload["metadata"]["best_val_ap"] = 0.99
    torch.save(lat_payload, str(latest_p))
    latest["checkpoint_sha256"] = sha256_file(latest_p)
    latest["metadata"]["history"] = [{"epoch": 0, "train_loss": 0.123, "val_macro_ap": 0.99}]
    latest["metadata"]["best_val_ap"] = 0.99
    (ckpt_dir / "latest.json").write_text(json.dumps(latest), encoding="utf-8")

    # Verify best_model.pt differs from tampered latest
    first_key = next(k for k, v in best_payload["model_state_dict"].items() if v.is_floating_point())
    assert not torch.allclose(best_payload["model_state_dict"][first_key], lat_payload["model_state_dict"][first_key])

    res_r = run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        MILTrainConfig(experiment_id="resbest", pooling_mode="mean", epochs=1, batch_size_bags=3, bootstrap_replicates=10),
        out_dir,
        resume=True,
    )
    f0 = [x for x in res_r["fold_summaries"] if x["fold"] == 0][0]
    assert f0["best_epoch"] == 0
    assert f0["history"] == [{"epoch": 0, "train_loss": 0.123, "val_macro_ap": 0.99}]
    oof_after = pd.read_parquet(out_dir / "oof_predictions.parquet")
    oof_after_f0 = oof_after[oof_after["development_fold"] == 0].sort_values(["instance_id", "target_id"])
    assert np.allclose(oof_before_f0["prob"].to_numpy(), oof_after_f0["prob"].to_numpy(), atol=1e-6)


def test_local_birdnet_tflite_and_perch_savedmodel_loaders_and_sha_enforcement(tmp_path: Path) -> None:
    """Synthetic loader test (NOT real BirdNET+/Perch checkpoints): verifies TFLite/SavedModel backends & SHA gates."""
    tf = pytest.importorskip("tensorflow")

    labels_p = tmp_path / "labels.txt"
    labels = [
        "Quelea quelea_Red-billed Quelea",
        "Ploceus cucullatus_Village Weaver",
        "Pycnonotus barbatus_Common Bulbul",
        "Other sp_Other",
    ]
    labels_p.write_text("\n".join(labels) + "\n", encoding="utf-8")

    # 1. Tiny synthetic BirdNET-contract TFLite model (embedding dim=8, class dim=4)
    class _TinyBirdNet(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec(shape=[None, 96000], dtype=tf.float32, name="audio")])
        def __call__(self, audio: tf.Tensor) -> dict[str, tf.Tensor]:
            m = tf.reduce_mean(audio, axis=1, keepdims=True)
            emb = tf.tile(m, [1, 8])
            logits = tf.concat([m, m * 2.0, -m, tf.zeros_like(m)], axis=1)
            return {"embedding": emb, "logits": logits}

    bn_sm = tmp_path / "bn_sm"
    tf.saved_model.save(_TinyBirdNet(), str(bn_sm))
    conv = tf.lite.TFLiteConverter.from_saved_model(str(bn_sm))
    tflite_bytes = conv.convert()
    tflite_p = tmp_path / "tiny_birdnet.tflite"
    tflite_p.write_bytes(tflite_bytes)
    good_bn_sha = sha256_file(tflite_p)

    with pytest.raises(ModelContractError, match="mismatch"):
        load_local_birdnet_v3_adapter(tflite_p, labels_p, expected_sha256="0" * 64, license_name="MIT", embedding_dim=8)

    bn = load_local_birdnet_v3_adapter(tflite_p, labels_p, expected_sha256=good_bn_sha, license_name="MIT", embedding_dim=8)
    wave32 = np.full((2, 96000), 0.25, dtype=np.float32)
    emb1 = bn.extract_embeddings(wave32, 32000)
    emb2 = bn.extract_embeddings(wave32, 32000)
    assert emb1.shape == (2, 8) and np.allclose(emb1, emb2)
    sc = bn.predict_native_scores(wave32, 32000)
    assert sc.shape == (2, 3) and 0.0 <= sc.min() <= sc.max() <= 1.0

    # 2. Tiny synthetic Perch-contract TF SavedModel (fixed 5.0s=160000, embedding dim=6, 'label' dim=3)
    perch_labels_p = tmp_path / "perch_labels.csv"
    perch_labels_p.write_text("ebird2021\nQuelea quelea\nPloceus cucullatus\nPycnonotus barbatus\n", encoding="utf-8")

    class _TinyPerch(tf.Module):
        @tf.function(input_signature=[tf.TensorSpec(shape=[None, 160000], dtype=tf.float32, name="inputs")])
        def __call__(self, inputs: tf.Tensor) -> dict[str, tf.Tensor]:
            m = tf.reduce_mean(inputs, axis=1, keepdims=True)
            return {"embedding": tf.tile(m, [1, 6]), "label": tf.concat([m, -m, m * 0.5], axis=1)}

    perch_dir = tmp_path / "tiny_perch_sm"
    tf.saved_model.save(_TinyPerch(), str(perch_dir))
    good_p_sha = _compute_savedmodel_digest(perch_dir)

    with pytest.raises(ModelContractError, match="mismatch"):
        load_local_perch_v2_adapter(perch_dir, perch_labels_p, expected_sha256="f" * 64, license_name="Apache-2.0", embedding_dim=6)

    perch = load_local_perch_v2_adapter(perch_dir, perch_labels_p, expected_sha256=good_p_sha, license_name="Apache-2.0", embedding_dim=6)
    wave5 = np.full((1, 160000), -0.1, dtype=np.float32)
    pe = perch.extract_embeddings(wave5, 32000)
    ps = perch.predict_native_scores(wave5, 32000)
    assert pe.shape == (1, 6) and ps.shape == (1, 3)


def test_generate_fitted_teacher_oof_from_folds_provenance_and_leakage_audit(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    samples = _make_synthetic_bags(n_per_fold=6, feat_shape=(2, 16, 16), seed=11)
    mil_dir = tmp_path / "teacher_mil"
    run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        MILTrainConfig(experiment_id="t_mil", pooling_mode="mean", epochs=1, batch_size_bags=3, bootstrap_replicates=10),
        mil_dir,
    )
    fit_groups = {int(k): set(v) for k, v in json.loads((mil_dir / "fit_groups_by_fold.json").read_text()).items()}
    sa_df = pd.DataFrame(
        [(s.instance_id, s.split_group_id, s.split_role, s.development_fold, "permitted") for s in samples],
        columns=["instance_id", "split_group_id", "split_role", "development_fold", "formal_use_status"],
    )
    oof_dir = tmp_path / "oof_from_folds"
    res = generate_fitted_teacher_oof_from_folds(
        samples=samples,
        model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        fold_checkpoints_dir=mil_dir,
        teacher_checkpoint_sha256="teacher_ckpt_abc",
        split_assignments_df=sa_df,
        output_dir=oof_dir,
        dataset_manifest_sha256="rel_sha_123",
    )
    assert res["status"] == "passed"
    assert res["fit_groups_source"] == "frozen_split_assignments_verified_against_checkpoint_metadata"
    assert set(res["fitted_head_sha256_by_fold"].keys()) == {"0", "1"}
    oof_df = pd.read_parquet(res["oof_teacher_path"])
    assert (oof_df["is_zero_shot_native"] == False).all()  # noqa: E712
    assert set(oof_df["window_id"]) == {wid for s in samples for wid in s.window_ids}
    assert set(oof_df["fitted_head_sha256"]) == set(res["fitted_head_sha256_by_fold"].values())

    # Disagreeing external fit_groups JSON MUST be rejected (not trusted blindly!)
    bad_ext = {0: set(fit_groups[0]) | {"sg_fake"}, 1: set(fit_groups[1])}
    with pytest.raises(OOFLeakageError, match="disagrees with checkpoint metadata"):
        generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            fold_checkpoints_dir=mil_dir,
            teacher_checkpoint_sha256="teacher_ckpt_abc",
            split_assignments_df=sa_df,
            output_dir=tmp_path / "oof_bad_ext",
            fit_groups_by_fold=bad_ext,
        )

    # Tamper fold 0 best_model.pt metadata to leak a held-out group -> MUST fail closed!
    ckpt0_dir = mil_dir / "fold_0" / "checkpoints"
    lat0 = json.loads((ckpt0_dir / "latest.json").read_text(encoding="utf-8"))
    best0_p = ckpt0_dir / lat0["best_model_file"]
    p0_orig = torch.load(str(best0_p), map_location="cpu", weights_only=False)
    p0 = torch.load(str(best0_p), map_location="cpu", weights_only=False)
    leaked_grp = samples[0].split_group_id  # fold 0 held-out group!
    p0["metadata"]["train_split_groups"] = list(set(p0["metadata"]["train_split_groups"]) | {leaked_grp})
    torch.save(p0, str(best0_p))
    lat0["best_model_sha256"] = sha256_file(best0_p)
    (ckpt0_dir / "latest.json").write_text(json.dumps(lat0), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="leaks .* held-out group"):
        generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            fold_checkpoints_dir=mil_dir,
            teacher_checkpoint_sha256="teacher_ckpt_abc",
            split_assignments_df=sa_df,
            output_dir=tmp_path / "oof_leaked",
        )

    # Restore valid train_split_groups, then tamper data_manifest_hash -> MUST fail closed!
    p0_hash = torch.load(str(best0_p), map_location="cpu", weights_only=False)
    p0_hash["metadata"] = {**p0_orig["metadata"], "data_manifest_hash": "0" * 64}
    torch.save(p0_hash, str(best0_p))
    lat0["best_model_sha256"] = sha256_file(best0_p)
    (ckpt0_dir / "latest.json").write_text(json.dumps(lat0), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="data_manifest_hash mismatch"):
        generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            fold_checkpoints_dir=mil_dir,
            teacher_checkpoint_sha256="teacher_ckpt_abc",
            split_assignments_df=sa_df,
            output_dir=tmp_path / "oof_bad_hash",
        )

    # Restore valid data_manifest_hash, then tamper val_split_groups with a training-fold group -> MUST fail closed!
    p0_val = torch.load(str(best0_p), map_location="cpu", weights_only=False)
    train_grp = [s.split_group_id for s in samples if s.development_fold == 1][0]
    p0_val["metadata"] = {**p0_orig["metadata"], "val_split_groups": list(set(p0_orig["metadata"]["val_split_groups"]) | {train_grp})}
    torch.save(p0_val, str(best0_p))
    lat0["best_model_sha256"] = sha256_file(best0_p)
    (ckpt0_dir / "latest.json").write_text(json.dumps(lat0), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="val_split_groups contains .* training-fold group"):
        generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            fold_checkpoints_dir=mil_dir,
            teacher_checkpoint_sha256="teacher_ckpt_abc",
            split_assignments_df=sa_df,
            output_dir=tmp_path / "oof_bad_val",
        )

    # Missing val_split_groups -> MUST fail closed!
    p0_missing_val = torch.load(str(best0_p), map_location="cpu", weights_only=False)
    meta_no_val = dict(p0_orig["metadata"])
    meta_no_val.pop("val_split_groups", None)
    p0_missing_val["metadata"] = meta_no_val
    torch.save(p0_missing_val, str(best0_p))
    lat0["best_model_sha256"] = sha256_file(best0_p)
    (ckpt0_dir / "latest.json").write_text(json.dumps(lat0), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="missing 'val_split_groups'"):
        generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            fold_checkpoints_dir=mil_dir,
            teacher_checkpoint_sha256="teacher_ckpt_abc",
            split_assignments_df=sa_df,
            output_dir=tmp_path / "oof_no_val",
        )


def test_locked_test_verifies_all_hashes_exact_targets_and_release_level_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rel = _make_synthetic_release(tmp_path / "rel_lt2")
    reader = DatasetV1Reader(rel)
    info = reader.preflight(verify_all_audio_checksums=False)
    from biocase_training.data.manifests import build_recording_target_manifest

    mf = build_recording_target_manifest(reader)
    locked_mf = build_recording_target_manifest(reader, allowed_roles={"locked_test"})
    cs_df = reader.read_table("facts/cross_split_candidates.parquet")
    preds_lt = pd.DataFrame(
        [("inst_lt", target, 0.9) for target in DEFAULT_TARGETS],
        columns=["instance_id", "target_id", "prob"],
    )
    ck_p = tmp_path / "m.pt"
    model_config = {"architecture": "test_locked_model", "width": 4}
    preprocessing_config = {"feature_type": "ei_mfe", "sample_rate_hz": 16000}
    torch = pytest.importorskip("torch")
    torch.save(
        {
            "metadata": {
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "model_architecture": "test_locked_model",
                "model_config": model_config,
                "preprocessing_config": preprocessing_config,
            }
        },
        ck_p,
    )
    import yaml as _yaml

    lp_p = tmp_path / "lp.yaml"
    lp_p.write_text(
        _yaml.safe_dump(
            {
                "metadata": {"version": "1.0", "owner_approved": True, "approved_by": "owner", "approval_date": "2026-12-21", "source_release_id": info.run_id, "rationale": "test"},
                "allowed_formal_use_statuses": ["permitted"],
                "allowed_development_roles": ["train", "validation"],
                "positives": {"allowed_label_origins": ["folder_and_source_metadata"], "allowed_label_strengths": ["weak"], "required_release_loss_mask": 1},
                "negatives": {"allowed_negative_strata": ["environment_clean"], "require_clean_negative_eligible": True, "require_contamination_screen_complete": True, "authorize_downstream_training_mask_override": True},
                "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
                "balancing_strategy": "none",
                "incomplete_screen_policy": "exclude",
                "cross_split_overlap_policy": "flag_and_sensitivity",
                "pretrained_exposure_policy": "disclose",
                "unknown_provenance_policy": "exclude",
            }
        ),
        encoding="utf-8",
    )
    sp_p = tmp_path / "sp.yaml"
    sp_p.write_text(
        _yaml.safe_dump(
            {
                "metadata": {"version": "1.0", "owner_approved": True, "approved_by": "owner", "approval_date": "2026-12-21", "source_release_id": info.run_id, "rationale": "test"},
                "development_protocol": "option_a_five_fold_combined_train_validation",
                "shortcut_gate": {"practical_delta_macro_ap": 0.05, "require_paired_ci_lower_bound_above_margin": True},
                "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1},
                "finalist_seeds": 1,
                "threshold_method": "max_f1",
                "calibration_method": "none",
                "tie_breaking_rules": ["smaller_model"],
            }
        ),
        encoding="utf-8",
    )
    pp_cfg = tmp_path / "pp.yaml"
    pp_cfg.write_text("feature_type: ei_mfe\nsample_rate_hz: 16000\n", encoding="utf-8")
    policy_dir = tmp_path / "locked_policies"
    _write_locked_policy_set(policy_dir, info, lp_p, sp_p)
    pp_fp = compute_preprocessing_fingerprint_from_config(pp_cfg)
    live_fp = get_training_code_fingerprint()
    pred_prov_p = tmp_path / "preds.provenance.json"
    pred_prov_p.write_text(
        json.dumps(
            {
                "model_checkpoint_sha256": sha256_file(ck_p),
                "preprocessing_fingerprint": pp_fp,
                "code_fingerprint": live_fp,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_release_id": info.run_id,
                "dataset_schema_version": info.schema_version,
                "model_architecture": "test_locked_model",
            }
        ),
        encoding="utf-8",
    )

    lock_dir = tmp_path / "locks2"
    monkeypatch.setattr(
        locked_test_mod,
        "_default_release_lock_path",
        lambda sha: lock_dir / f"locked_test_executed_{sha[:24]}.json",
    )

    def _base_permit(**overrides: object) -> FinalLockedTestPermit:
        kw = dict(
            code_fingerprint=live_fp,
            model_checkpoint_sha256=sha256_file(ck_p),
            preprocessing_fingerprint=pp_fp,
            label_policy_sha256=sha256_file(lp_p),
            selection_policy_sha256=sha256_file(sp_p),
            thresholds_by_target={t: 0.5 for t in DEFAULT_TARGETS},
            preregistered_at_utc="2026-12-20T00:00:00Z",
            owner_confirmed_one_shot=True,
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            model_architecture="test_locked_model",
            model_config_sha256=sha256_json(model_config),
        )
        kw.update(overrides)
        return FinalLockedTestPermit(**kw)

    _run_one_shot = locked_test_mod.run_one_shot_locked_test_evaluation

    def run_one_shot_locked_test_evaluation(*args: object, **kwargs: object) -> dict:
        normalized_args = list(args)
        if len(normalized_args) > 2:
            normalized_args[2] = None
        if len(normalized_args) > 3:
            normalized_args[3] = None
        kwargs.setdefault("policy_dir", policy_dir)
        kwargs.setdefault("manifest_loader", lambda: locked_mf)
        kwargs.setdefault("cross_split_candidates_loader", lambda: cs_df)
        kwargs.setdefault("dataset_schema_version", info.schema_version)
        return _run_one_shot(*normalized_args, **kwargs)  # type: ignore[arg-type]

    # Wrong code fingerprint
    with pytest.raises(LockedTestGuardError, match="code_fingerprint mismatch"):
        run_one_shot_locked_test_evaluation(_base_permit(code_fingerprint="deadbeef"), preds_lt, mf, cs_df, tmp_path / "o1", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    # Wrong checkpoint hash
    with pytest.raises(LockedTestGuardError, match="model_checkpoint SHA-256 mismatch"):
        run_one_shot_locked_test_evaluation(_base_permit(model_checkpoint_sha256="0" * 64), preds_lt, mf, cs_df, tmp_path / "o2", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    # Wrong preprocessing fingerprint (computed from actual config file!)
    with pytest.raises(LockedTestGuardError, match="preprocessing_fingerprint mismatch"):
        run_one_shot_locked_test_evaluation(_base_permit(preprocessing_fingerprint="wrong"), preds_lt, mf, cs_df, tmp_path / "o3", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    # Tampering config file invalidates previously valid permit!
    pp_cfg_bad = tmp_path / "pp_bad.yaml"
    pp_cfg_bad.write_text("feature_type: log_mel\nsample_rate_hz: 32000\n", encoding="utf-8")
    with pytest.raises(LockedTestGuardError, match="preprocessing_fingerprint mismatch"):
        run_one_shot_locked_test_evaluation(_base_permit(), preds_lt, mf, cs_df, tmp_path / "o3b", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg_bad, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    # Missing target threshold (must be EXACT 3 targets)
    with pytest.raises(LockedTestGuardError, match="EXACTLY"):
        run_one_shot_locked_test_evaluation(_base_permit(thresholds_by_target={"red_billed_quelea": 0.5}), preds_lt, mf, cs_df, tmp_path / "o4", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    # Threshold out of (0, 1)
    with pytest.raises(LockedTestGuardError, match="strictly in"):
        run_one_shot_locked_test_evaluation(_base_permit(thresholds_by_target={**{t: 0.5 for t in DEFAULT_TARGETS}, "common_bulbul": 1.0}), preds_lt, mf, cs_df, tmp_path / "o5", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    # Unbound predictions (missing sidecar) MUST fail BEFORE reading labels or creating lock!
    with pytest.raises(LockedTestGuardError, match="binding provenance sidecar"):
        run_one_shot_locked_test_evaluation(_base_permit(), preds_lt, mf, cs_df, tmp_path / "o_nobind", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=tmp_path / "missing_prov.json")
    # Unapproved policy MUST fail closed BEFORE creating lock!
    lp_unapp = tmp_path / "lp_unapp.yaml"
    lp_unapp.write_text(_yaml.safe_dump({"metadata": {"owner_approved": False}}), encoding="utf-8")
    with pytest.raises(PolicyBlockedError):
        run_one_shot_locked_test_evaluation(_base_permit(label_policy_sha256=sha256_file(lp_unapp)), preds_lt, mf, cs_df, tmp_path / "o_unapp", info.manifest_sha256, ck_p, lp_unapp, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)

    # 1. Invalid prediction schema/values MUST fail BEFORE accessing locked-test labels OR claiming the lock!
    loader_calls = {"n": 0}

    def _spy_manifest_loader() -> pd.DataFrame:
        loader_calls["n"] += 1
        return locked_mf

    def _spy_cs_loader() -> pd.DataFrame:
        return cs_df

    with pytest.raises(PolicyBlockedError, match="complete approved policy directory is mandatory"):
        _run_one_shot(
            _base_permit(),
            preds_lt,
            None,
            None,
            tmp_path / "policy_gate_missing",
            info.manifest_sha256,
            ck_p,
            lp_p,
            sp_p,
            pp_cfg,
            bootstrap_replicates=10,
            manifest_loader=_spy_manifest_loader,
            cross_split_candidates_loader=_spy_cs_loader,
            dataset_release_id=info.run_id,
            dataset_schema_version=info.schema_version,
            predictions_provenance_path=pred_prov_p,
            policy_dir=None,
        )
    assert loader_calls["n"] == 0

    with pytest.raises(ValueError, match="missing required columns"):
        run_one_shot_locked_test_evaluation(_base_permit(), preds_lt[["instance_id", "target_id"]].copy(), None, None, tmp_path / "cov_col", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, manifest_loader=_spy_manifest_loader, cross_split_candidates_loader=_spy_cs_loader, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    with pytest.raises(ValueError, match="duplicate"):
        run_one_shot_locked_test_evaluation(_base_permit(), pd.concat([preds_lt, preds_lt], ignore_index=True), None, None, tmp_path / "cov_dup", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, manifest_loader=_spy_manifest_loader, cross_split_candidates_loader=_spy_cs_loader, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    for bad_prob in (float("nan"), float("inf"), float("-inf"), -0.01, 1.01):
        bad_df = preds_lt.copy()
        bad_df["prob"] = bad_prob
        with pytest.raises(ValueError, match="non-numeric/NaN/infinite|outside \\[0.0, 1.0\\]"):
            run_one_shot_locked_test_evaluation(_base_permit(), bad_df, None, None, tmp_path / "cov_badp", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, manifest_loader=_spy_manifest_loader, cross_split_candidates_loader=_spy_cs_loader, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)

    # Zero locked-test label reads and zero lockfile created for invalid prediction structure/values!
    assert loader_calls["n"] == 0
    assert not list(lock_dir.glob("locked_test_executed_*.json"))

    # 2. Post-lock failure (missing eligible coverage) MUST permanently consume the release lock!
    lock_dir_miss = tmp_path / "locks_miss"
    monkeypatch.setattr(
        locked_test_mod,
        "_default_release_lock_path",
        lambda sha: lock_dir_miss / f"locked_test_executed_{sha[:24]}.json",
    )
    with pytest.raises(ValueError, match="exactly one row for every locked-test instance/target pair"):
        run_one_shot_locked_test_evaluation(_base_permit(), preds_lt.iloc[0:0].copy(), None, None, tmp_path / "cov_miss", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, manifest_loader=_spy_manifest_loader, cross_split_candidates_loader=_spy_cs_loader, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    assert loader_calls["n"] == 1
    miss_lock = lock_dir_miss / f"locked_test_executed_{info.manifest_sha256[:24]}.json"
    assert miss_lock.exists()
    assert json.loads(miss_lock.read_text(encoding="utf-8"))["status"] == "failed_after_access"
    # Retrying with valid predictions AND a different output_dir MUST remain permanently blocked!
    with pytest.raises(LockedTestGuardError, match="already exists"):
        run_one_shot_locked_test_evaluation(_base_permit(), preds_lt, None, None, tmp_path / "cov_retry_other_dir", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, manifest_loader=_spy_manifest_loader, cross_split_candidates_loader=_spy_cs_loader, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    assert loader_calls["n"] == 1

    # 3. Post-lock foreign ID rejection MUST also permanently consume the release lock!
    lock_dir_for = tmp_path / "locks_for"
    monkeypatch.setattr(
        locked_test_mod,
        "_default_release_lock_path",
        lambda sha: lock_dir_for / f"locked_test_executed_{sha[:24]}.json",
    )
    foreign_df = pd.concat(
        [preds_lt, pd.DataFrame([("inst_p1", "red_billed_quelea", 0.2)], columns=["instance_id", "target_id", "prob"])],
        ignore_index=True,
    )
    with pytest.raises(LockedTestGuardError, match="non-locked-test"):
        run_one_shot_locked_test_evaluation(_base_permit(), foreign_df, mf, cs_df, tmp_path / "cov_for", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    for_lock = lock_dir_for / f"locked_test_executed_{info.manifest_sha256[:24]}.json"
    assert for_lock.exists() and json.loads(for_lock.read_text(encoding="utf-8"))["status"] == "failed_after_access"

    # 4. Atomic lock creation succeeds once on fresh lock dir and ignores BIOCASE_LOCK_DIR env var
    monkeypatch.setattr(
        locked_test_mod,
        "_default_release_lock_path",
        lambda sha: lock_dir / f"locked_test_executed_{sha[:24]}.json",
    )
    monkeypatch.setenv("BIOCASE_LOCK_DIR", str(tmp_path / "ignored_env_override"))
    res_ok = run_one_shot_locked_test_evaluation(_base_permit(), preds_lt, mf, cs_df, tmp_path / "o_ok", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)
    assert res_ok["release_lock_path"].startswith(str(lock_dir))
    assert res_ok["lock_persistence"]["cross_machine_guaranteed"] is False
    assert res_ok["lock_persistence"]["lock_scope"] == "local_host_user_home_only"
    assert res_ok["coverage"]["eligible_pairs_evaluated"] == 1
    assert res_ok["coverage"]["dropped_or_masked_locked_test_rows"] >= 0
    assert res_ok["prediction_source"] == "precomputed_verified_sidecar"
    lock_json = json.loads(Path(res_ok["release_lock_path"]).read_text(encoding="utf-8"))
    assert lock_json["status"] == "completed"
    assert lock_json["cross_machine_guaranteed"] is False
    assert lock_json["host"] and lock_json["user"] and lock_json["pid"]
    with pytest.raises(LockedTestGuardError, match="already exists"):
        run_one_shot_locked_test_evaluation(_base_permit(), preds_lt, mf, cs_df, tmp_path / "o_dup", info.manifest_sha256, ck_p, lp_p, sp_p, pp_cfg, bootstrap_replicates=10, dataset_release_id=info.run_id, predictions_provenance_path=pred_prov_p)


def test_encoder_benchmark_applies_label_policy_and_window_cache_keys(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    calls = {"emb": 0, "nat": 0}

    class _CountingAdapter:
        def __init__(self) -> None:
            self.entry = ModelRegistryEntry(
                model_name="CountEnc",
                version="1.0",
                family="mock",
                role="pretrained_reference",
                official_source_url="https://example.org/model",
                license_name="Apache-2.0",
                declared_pretraining_corpora="synthetic",
                checkpoint_sha256="a" * 64,
                sample_rate_hz=16000,
                segment_length_s=1.0,
                variable_length_supported=True,
                channels=1,
                embedding_dim=4,
                backend="mock",
                finetuning_supported=False,
                target_label_mapping={t: t for t in DEFAULT_TARGETS},
                cohort_exposure={"xeno-canto": "possible_overlap"},
            )

        def validate_input(self, wave: np.ndarray, sr_hz: int) -> None:
            assert sr_hz == 16000

        def extract_embeddings(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
            calls["emb"] += 1
            return np.ones((windows.shape[0], 4), dtype=np.float32) * float(windows.mean())

        def predict_native_scores(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
            calls["nat"] += 1
            return np.full((windows.shape[0], 3), 0.8 if float(windows.mean()) > 0 else 0.2, dtype=np.float32)

    rows = []
    wins = {}
    shas = {}
    win_meta = {}
    for f in (0, 1):
        for i in range(6):
            iid = f"p{f}_{i}"
            is_pos = i % 2 == 0
            wins[iid] = np.full((2, 16000), 0.5 if is_pos else -0.5, dtype=np.float32)
            shas[iid] = f"sha_{iid}"
            win_meta[iid] = ((f"{iid}_w0", f"{iid}_w1"), (0.0, 1.0), (1.0, 2.0))
            for t in DEFAULT_TARGETS:
                rows.append((
                    iid, f"sg_{iid}", f"hg_{iid}", f"sc_{iid}", "train", f, "permitted", "xeno-canto", "xeno-canto", "xeno-canto", t,
                    "1" if is_pos else "0", "1" if is_pos else "0", 1 if is_pos else 0,
                    "dataset_metadata", "weak_recording", False, True, not is_pos,
                    "not_negative" if is_pos else "environment_clean", "", 4.0, False,
                ))
    # Add 3 policy-disallowed instances: conflict positive, disallowed origin positive, disallowed negative stratum
    extras = [
        ("bad_conflict", "1", "1", 1, "dataset_metadata", True, False, "not_negative"),
        ("bad_origin", "1", "1", 1, "unapproved_origin", False, False, "not_negative"),
        ("bad_stratum", "0", "0", 0, "dataset_metadata", False, True, "cross_target_weak_negative_clean"),
    ]
    for iid, ts, bs, rlm, orig, conf, cneg, strat in extras:
        wins[iid] = np.full((2, 16000), 0.3, dtype=np.float32)
        shas[iid] = f"sha_{iid}"
        win_meta[iid] = ((f"{iid}_w0", f"{iid}_w1"), (0.0, 1.0), (1.0, 2.0))
        for t in DEFAULT_TARGETS:
            rows.append((
                iid, f"sg_{iid}", f"hg_{iid}", f"sc_{iid}", "train", 0, "permitted", "xeno-canto", "xeno-canto", "xeno-canto", t,
                ts, bs, rlm, orig, "weak_recording", conf, True, cneg, strat, "", 4.0, False,
            ))
    mf = pd.DataFrame(rows, columns=[
        "instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold",
        "formal_use_status", "source_cohort", "source_site", "source_dataset", "target_id", "target_state", "bag_state", "release_loss_mask",
        "label_origin", "label_strength", "provenance_conflict_flag", "contamination_screen_complete",
        "clean_negative_eligible", "negative_stratum", "concordance_state", "decoded_duration_s", "possible_overlap_cross_split",
    ])
    lp = _make_approved_label_policy()
    cache_dir = tmp_path / "enc_cache"

    # Unapproved policy MUST fail closed
    with pytest.raises(PolicyBlockedError, match="unapproved / incomplete"):
        run_frozen_encoder_benchmark(_CountingAdapter(), wins, shas, mf, cache_dir, tmp_path / "unapp", label_policy=TrainingLabelPolicy(), epochs=1, bootstrap_replicates=10, window_meta_by_instance=win_meta)

    run_frozen_encoder_benchmark(_CountingAdapter(), wins, shas, mf, cache_dir, tmp_path / "e1", label_policy=lp, epochs=1, bootstrap_replicates=10, window_meta_by_instance=win_meta, approved_checkpoint_sha256s=["a" * 64], required_exposure_cohorts=["xeno-canto"], allowed_exposure_labels=["possible_overlap"])
    zs = pd.read_parquet(tmp_path / "e1" / "zero_shot_native_predictions.parquet")
    assert set(zs["instance_id"]).isdisjoint({"bad_conflict", "bad_origin", "bad_stratum"})
    oof = pd.read_parquet(tmp_path / "e1" / "fitted_head_cv" / "oof_predictions.parquet")
    assert set(oof["instance_id"]).isdisjoint({"bad_conflict", "bad_origin", "bad_stratum"})

    # Re-run with identical window IDs/timestamps -> 100% cache hit (0 new adapter calls)
    before_calls = dict(calls)
    run_frozen_encoder_benchmark(_CountingAdapter(), wins, shas, mf, cache_dir, tmp_path / "e2", label_policy=lp, epochs=1, bootstrap_replicates=10, window_meta_by_instance=win_meta, approved_checkpoint_sha256s=["a" * 64], required_exposure_cohorts=["xeno-canto"], allowed_exposure_labels=["possible_overlap"])
    assert calls == before_calls

    # Shift ONE timestamp by 1 ms -> MUST miss cache and recompute for that instance!
    win_meta_shifted = dict(win_meta)
    win_meta_shifted["p0_0"] = (("p0_0_w0", "p0_0_w1"), (0.001, 1.0), (1.001, 2.0))
    run_frozen_encoder_benchmark(_CountingAdapter(), wins, shas, mf, cache_dir, tmp_path / "e3", label_policy=lp, epochs=1, bootstrap_replicates=10, window_meta_by_instance=win_meta_shifted, approved_checkpoint_sha256s=["a" * 64], required_exposure_cohorts=["xeno-canto"], allowed_exposure_labels=["possible_overlap"])
    assert calls["emb"] == before_calls["emb"] + 1
    assert calls["nat"] == before_calls["nat"] + 1

    # Direct FingerprintedFeatureCache test: changing window_id invalidates cache
    fc = FingerprintedFeatureCache(tmp_path / "fc")
    sig_a = compute_window_signature(("w0", "w1"), (0.0, 1.5), (1.5, 3.0))
    sig_b = compute_window_signature(("w0", "w2"), (0.0, 1.5), (1.5, 3.0))
    assert sig_a != sig_b
    fc.put("i1", "asha", "csha", "pp", np.ones((2, 4), dtype=np.float32), window_signature=sig_a)
    assert fc.get("i1", "asha", "csha", "pp", window_signature=sig_a) is not None
    assert fc.get("i1", "asha", "csha", "pp", window_signature=sig_b) is None


def test_verify_teacher_oof_artifact_enforces_audit_checksum_and_provenance(tmp_path: Path) -> None:
    samples = _make_synthetic_bags(n_per_fold=4, feat_shape=(2, 8, 8), seed=3)
    sa_df = pd.DataFrame(
        [(s.instance_id, s.split_group_id, s.split_role, s.development_fold, "permitted") for s in samples],
        columns=["instance_id", "split_group_id", "split_role", "development_fold", "formal_use_status"],
    )
    oof_rows = [
        {
            "window_id": wid,
            "instance_id": s.instance_id,
            "development_fold": s.development_fold,
            "start_s": s_s,
            "end_s": e_s,
            "prob_red_billed_quelea": 0.5,
            "prob_village_weaver": 0.5,
            "prob_common_bulbul": 0.5,
        }
        for s in samples
        for wid, s_s, e_s in zip(s.window_ids, s.window_starts_s, s.window_ends_s)
    ]
    oof_raw = pd.DataFrame(oof_rows)
    fit_groups = {
        0: {s.split_group_id for s in samples if s.development_fold != 0},
        1: {s.split_group_id for s in samples if s.development_fold != 1},
    }
    pkg_dir = tmp_path / "pkg"
    info = package_and_audit_oof_teacher_predictions(
        oof_raw, sa_df, fit_groups, teacher_checkpoint_sha256="tsha", fitted_head_sha256="hsha", output_dir=pkg_dir, dataset_manifest_sha256="msha_ok"
    )
    oof_p = Path(info["oof_teacher_path"])
    audit_p = pkg_dir / "oof_teacher_audit.json"

    df_ok, _ = verify_teacher_oof_artifact(oof_p, audit_p, sa_df, expected_dataset_manifest_sha256="msha_ok")
    assert len(df_ok) == len(oof_raw)

    # Missing audit report
    with pytest.raises(OOFLeakageError, match="audit report missing"):
        verify_teacher_oof_artifact(oof_p, tmp_path / "nope.json", sa_df, expected_dataset_manifest_sha256="msha_ok")
    # Wrong release manifest SHA
    with pytest.raises(OOFLeakageError, match="dataset_manifest_sha256 mismatch"):
        verify_teacher_oof_artifact(oof_p, audit_p, sa_df, expected_dataset_manifest_sha256="msha_wrong")
    # Tampered parquet checksum
    oof_bad = tmp_path / "tampered.parquet"
    pd.read_parquet(oof_p).head(2).to_parquet(oof_bad, index=False)
    with pytest.raises(OOFLeakageError, match="SHA-256 mismatch"):
        verify_teacher_oof_artifact(oof_bad, audit_p, sa_df, expected_dataset_manifest_sha256="msha_ok")
    # Zero-shot native rejected for student distillation when require_fitted_oof=True
    zs_dir = tmp_path / "zs_pkg"
    zs_info = package_and_audit_oof_teacher_predictions(
        oof_raw, sa_df, fit_groups, teacher_checkpoint_sha256="tsha", fitted_head_sha256=None, output_dir=zs_dir, is_zero_shot_native=True, dataset_manifest_sha256="msha_ok"
    )
    with pytest.raises(OOFLeakageError, match="is_zero_shot_native=true"):
        verify_teacher_oof_artifact(Path(zs_info["oof_teacher_path"]), zs_dir / "oof_teacher_audit.json", sa_df, expected_dataset_manifest_sha256="msha_ok")


def test_deployment_distinguishes_host_proxy_from_blocked_esp32_export(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    spec = HardwareDecisionSpec(
        board_variant="ESP32-S3",
        flash_budget_kb=4096,
        tensor_arena_ram_kb=512,
        psram_available_kb=8192,
        microphone_model="INMP441",
        inference_runtime="tflite_micro",
        max_window_latency_ms=500.0,
        owner_approved=True,
    )
    stu = build_dscnn_student(n_mels=16, width=8, num_blocks=1)
    with pytest.raises(HardwareGateBlockedError, match="ESP32"):
        export_esp32_tflite_int8(stu, torch.randn(1, 2, 16, 16), spec, tmp_path / "esp32_out")
    rep = export_host_dynamic_int8_proxy(stu, torch.randn(1, 2, 16, 16), spec, tmp_path / "proxy_out", warmup_runs=1, timed_runs=1)
    assert rep["esp32_deployable"] is False
    assert rep["runtime_compatibility"] == "not_esp32_compatible_linear_only_dynamic_quant"
    assert (tmp_path / "proxy_out" / "host_proxy_measurement_report.json").exists()


def test_crnn_genuine_window_predictions_and_padded_window_handling() -> None:
    torch = pytest.importorskip("torch")
    from biocase_training.models.task_trained.models import build_linear_mean_pool_baseline
    from biocase_training.training.mil_runner import _predict_bags

    torch.manual_seed(0)
    crnn = build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="attention")
    crnn.eval()
    # Two sharply distinct windows inside the same bag
    w0 = torch.full((16, 16), -2.0)
    w1 = torch.full((16, 16), 2.0)
    bag_clean = torch.stack([w0, w1], dim=0).unsqueeze(0)  # [1, 2, 16, 16]
    mask_clean = torch.tensor([[True, True]])

    # Add 2 extreme dummy padded windows with valid_mask=False
    w_pad = torch.full((16, 16), 100.0)
    bag_padded = torch.stack([w0, w1, w_pad, w_pad], dim=0).unsqueeze(0)  # [1, 4, 16, 16]
    mask_padded = torch.tensor([[True, True, False, False]])

    with torch.no_grad():
        emb_c = crnn.forward_windows(bag_clean)
        wl_c = crnn.forward_window_logits(bag_clean)
        bl_c, aw_c = crnn(bag_clean, valid_mask=mask_clean)
        bl_p, aw_p = crnn(bag_padded, valid_mask=mask_padded)
        wl_p = crnn.forward_window_logits(bag_padded)

    assert emb_c.shape == (1, 2, 16)
    assert wl_c.shape == (1, 2, 3)
    # Windows MUST produce genuinely distinct embeddings & logits (NOT repeated bag prob!)
    assert not torch.allclose(emb_c[:, 0], emb_c[:, 1], atol=1e-4)
    assert not torch.allclose(wl_c[:, 0], wl_c[:, 1], atol=1e-4)
    # Padded windows with valid_mask=False MUST NOT affect bag logits or real-window weights/logits
    assert torch.allclose(bl_c, bl_p, atol=1e-5)
    assert torch.allclose(aw_c, aw_p[:, :2], atol=1e-5)
    assert torch.allclose(aw_p[:, 2:], torch.zeros_like(aw_p[:, 2:]), atol=1e-5)
    assert torch.allclose(wl_c, wl_p[:, :2], atol=1e-5)

    # _predict_bags returns trimmed real window probs [n, C] and rejects models without window outputs
    samples = _make_synthetic_bags(n_per_fold=2, feat_shape=(2, 16, 16), seed=99)
    # Replace one bag with 3 windows so collation pads the 2-window bag
    s_long = BagTensorSample(
        **{
            **samples[1].__dict__,
            "features": np.random.default_rng(1).normal(size=(3, 16, 16)).astype(np.float32),
            "window_ids": ("w0", "w1", "w2"),
            "window_starts_s": (0.0, 1.5, 3.0),
            "window_ends_s": (1.5, 3.0, 4.5),
        }
    )
    _, _, wps = _predict_bags(crnn, [samples[0], s_long], batch_size=2, require_window_logits=True)
    assert wps[0] is not None and wps[0].shape == (2, 3)
    assert wps[1] is not None and wps[1].shape == (3, 3)

    # Model without per-window logits MUST return None (no silent fallback) and raise when required!
    lin_only = build_linear_mean_pool_baseline(input_dim=8, num_targets=3)
    emb_s = BagTensorSample(
        **{
            **samples[0].__dict__,
            "features": np.ones((2, 8), dtype=np.float32),
        }
    )
    _, _, wp_none = _predict_bags(lin_only, [emb_s], batch_size=1, require_window_logits=False)
    assert wp_none == [None]
    with pytest.raises(ValueError, match="does not expose genuine per-window logits"):
        _predict_bags(lin_only, [emb_s], batch_size=1, require_window_logits=True)


def test_oof_checkpoint_independent_of_outer_held_out_labels(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    base_samples = _make_synthetic_bags(n_per_fold=6, feat_shape=(2, 16, 16), seed=21)
    flipped_samples = []
    for s in base_samples:
        if s.development_fold == 0:
            # Flip EVERY outer held-out fold label!
            flipped_samples.append(BagTensorSample(**{**s.__dict__, "y": 1.0 - s.y}))
        else:
            flipped_samples.append(s)

    for mode in ("fixed_epoch", "inner_group_val"):
        d_a = tmp_path / f"indep_{mode}_a"
        d_b = tmp_path / f"indep_{mode}_b"
        cfg = MILTrainConfig(
            experiment_id=f"indep_{mode}",
            pooling_mode="mean",
            epochs=2,
            batch_size_bags=3,
            seed=123,
            checkpoint_selection_mode=mode,
            inner_val_fraction=0.33,
            bootstrap_replicates=10,
        )
        run_mil_cross_validation(
            base_samples,
            lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            cfg,
            d_a,
        )
        run_mil_cross_validation(
            flipped_samples,
            lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            cfg,
            d_b,
        )
        ck_a = torch.load(str(d_a / "fold_0" / "checkpoints" / "best_model.pt"), map_location="cpu", weights_only=False)
        ck_b = torch.load(str(d_b / "fold_0" / "checkpoints" / "best_model.pt"), map_location="cpu", weights_only=False)
        assert ck_a["metadata"]["outer_val_used_for_selection"] is False
        assert ck_b["metadata"]["outer_val_used_for_selection"] is False
        assert ck_a["best_epoch"] == ck_b["best_epoch"]
        for k in ck_a["model_state_dict"]:
            assert torch.equal(ck_a["model_state_dict"][k], ck_b["model_state_dict"][k]), f"Mismatch on {k} ({mode})"


def test_oof_generation_rejects_unverified_checkpoint_selection(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    samples = _make_synthetic_bags(n_per_fold=6, feat_shape=(2, 16, 16), seed=19)
    mil_dir = tmp_path / "mil_sel"
    run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        MILTrainConfig(experiment_id="ms", pooling_mode="mean", epochs=1, batch_size_bags=3, bootstrap_replicates=10),
        mil_dir,
    )
    sa_df = pd.DataFrame(
        [(s.instance_id, s.split_group_id, s.split_role, s.development_fold, "permitted") for s in samples],
        columns=["instance_id", "split_group_id", "split_role", "development_fold", "formal_use_status"],
    )
    ckpt0 = mil_dir / "fold_0" / "checkpoints"
    lat0 = json.loads((ckpt0 / "latest.json").read_text(encoding="utf-8"))
    best0 = ckpt0 / lat0["best_model_file"]
    p0 = torch.load(str(best0), map_location="cpu", weights_only=False)
    p0["metadata"]["outer_val_used_for_selection"] = True
    torch.save(p0, str(best0))
    lat0["best_model_sha256"] = sha256_file(best0)
    (ckpt0 / "latest.json").write_text(json.dumps(lat0), encoding="utf-8")

    with pytest.raises(OOFLeakageError, match="outer_val_used_for_selection=False"):
        generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
            fold_checkpoints_dir=mil_dir,
            teacher_checkpoint_sha256="tsha",
            split_assignments_df=sa_df,
            output_dir=tmp_path / "oof_rej",
        )


def test_run_manifest_completeness_on_export_and_registry(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from click.testing import CliRunner
    import yaml

    from biocase_training.cli import main

    cfg_p = tmp_path / "student.yaml"
    cfg_p.write_text(
        yaml.safe_dump(
            {
                "n_mels": 16,
                "width": 8,
                "num_blocks": 1,
                "hardware_decision": {
                    "owner_approved": True,
                    "board_variant": "ESP32-S3",
                    "flash_budget_kb": 4096,
                    "tensor_arena_ram_kb": 512,
                    "psram_available_kb": 8192,
                    "microphone_model": "INMP441",
                    "inference_runtime": "tflite_micro",
                    "max_window_latency_ms": 500.0,
                },
            }
        ),
        encoding="utf-8",
    )
    rel = _make_synthetic_release(tmp_path / "rel_exp")
    info = DatasetV1Reader(rel).preflight(verify_all_audio_checksums=False)
    stu = build_dscnn_student(n_mels=16, width=8, num_blocks=1)
    ckpt_p = tmp_path / "stu.pt"
    torch.save(
        {
            "run_id": "stu_train_run",
            "best_epoch": 2,
            "model_state_dict": stu.state_dict(),
            "metadata": {
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "split_fold_protocol": "option_a_five_fold_combined_train_validation",
                "policy_versions_and_hashes": {"training_label_policy": "b" * 64},
                "preprocessing_config": {"feature_type": "ei_mfe", "sample_rate_hz": 16000, "n_mels": 16},
                "training_code_fingerprint": "fp1234567890abcd",
                "data_manifest_hash": "c" * 64,
                "held_out_fold": 0,
                "source_teacher_oof_sha256": "d" * 64,
            },
        },
        str(ckpt_p),
    )
    out_dir = tmp_path / "dep_out"
    res = CliRunner().invoke(
        main,
        [
            "export-student",
            "--release-root",
            str(rel),
            "--student-config",
            str(cfg_p),
            "--checkpoint",
            str(ckpt_p),
            "--mode",
            "host-proxy",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    idx_p = out_dir / "registry" / "registry_index.jsonl"
    assert idx_p.exists()
    idx_entry = json.loads(idx_p.read_text(encoding="utf-8").splitlines()[-1])
    man_p = out_dir / "registry" / idx_entry["manifest_path"]
    assert sha256_file(man_p) == idx_entry["manifest_sha256"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    for key in (
        "training_code_fingerprint",
        "dataset_release_id",
        "dataset_manifest_sha256",
        "dataset_schema_version",
        "input_manifest_hashes",
        "policy_versions_and_hashes",
        "split_fold_protocol",
        "preprocessing_config",
        "runtime_environment",
        "checkpoint_hashes",
        "output_artifact_hashes",
        "metrics",
    ):
        assert man.get(key), f"Missing RunManifest field: {key}"
    assert man["dataset_release_id"] == info.run_id
    assert man["dataset_manifest_sha256"] == info.manifest_sha256
    assert man["dataset_schema_version"] == info.schema_version
    assert man["split_fold_protocol"] == "option_a_five_fold_combined_train_validation"
    assert man["policy_versions_and_hashes"] == {"training_label_policy": "b" * 64}
    assert man["training_hyperparameters"]["source_teacher_oof_sha256"] == "d" * 64
    assert "source_checkpoint" in man["input_manifest_hashes"]
    assert "student_config" in man["input_manifest_hashes"]
    for table_rel in info.verified_table_checksums:
        assert table_rel in man["input_manifest_hashes"]
    assert man["metrics"]["esp32_deployable"] is False
    assert "host_proxy_measurement_report.json" in man["output_artifact_hashes"]
    rep_json = json.loads((out_dir / "host_proxy_measurement_report.json").read_text(encoding="utf-8"))
    assert rep_json["source_checkpoint_sha256"] == sha256_file(ckpt_p)
    assert rep_json["dataset_provenance"]["dataset_manifest_sha256"] == info.manifest_sha256


def test_crnn_and_dscnn_padded_windows_isolated_in_train_and_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    import biocase_training.training.mil_runner as mil_runner_mod
    from biocase_training.losses.masked_bce import masked_bce_with_logits_torch

    def _bn_buffers(model: object) -> dict[str, tuple[object, object]]:
        return {
            name: (mod.running_mean.detach().clone(), mod.running_var.detach().clone())
            for name, mod in model.named_modules()  # type: ignore[attr-defined]
            if isinstance(mod, torch.nn.BatchNorm2d)
        }

    # 1. Training mode with dropout=0.0: unpadded [1, 2, F, T] vs extreme-padded [1, 4, F, T] must match identically
    builders = [
        ("crnn_mean", lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean", dropout=0.0)),
        ("crnn_attn", lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="attention", dropout=0.0)),
        ("dscnn", lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1, pooling_mode="attention", dropout=0.0)),
    ]
    y = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    m = torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float32)
    for label, make_fn in builders:
        torch.manual_seed(17)
        m_clean = make_fn()
        state0 = {k: v.detach().clone() for k, v in m_clean.state_dict().items()}
        m_pad = make_fn()
        m_pad.load_state_dict(state0)

        w0 = torch.randn(16, 16) - 1.5
        w1 = torch.randn(16, 16) + 1.5
        w_ext = torch.full((16, 16), 1.0e6)

        bag_c = torch.stack([w0, w1], dim=0).unsqueeze(0).requires_grad_(True)
        mask_c = torch.tensor([[True, True]])
        bag_p = torch.stack([w0, w1, w_ext, -w_ext], dim=0).unsqueeze(0).requires_grad_(True)
        mask_p = torch.tensor([[True, True, False, False]])

        m_clean.train()
        m_pad.train()
        bl_c, aw_c = m_clean(bag_c, valid_mask=mask_c)
        bl_p, aw_p = m_pad(bag_p, valid_mask=mask_p)

        assert torch.allclose(bl_c, bl_p, atol=1e-5), f"{label} bag logits drifted with extreme padding in train mode"
        assert torch.allclose(aw_c, aw_p[:, :2], atol=1e-5), f"{label} weights drifted in train mode"
        assert torch.allclose(aw_p[:, 2:], torch.zeros_like(aw_p[:, 2:]), atol=1e-6), f"{label} non-zero pad weight"

        bn_c = _bn_buffers(m_clean)
        bn_p = _bn_buffers(m_pad)
        assert bn_c, f"{label} expected BatchNorm2d layers"
        for name in bn_c:
            assert torch.allclose(bn_c[name][0], bn_p[name][0], atol=1e-5), f"{label} BN running_mean corrupted: {name}"
            assert torch.allclose(bn_c[name][1], bn_p[name][1], atol=1e-5), f"{label} BN running_var corrupted: {name}"

        loss_c = masked_bce_with_logits_torch(bl_c, y, m)
        loss_p = masked_bce_with_logits_torch(bl_p, y, m)
        loss_c.backward()
        loss_p.backward()
        assert torch.allclose(loss_c, loss_p, atol=1e-5)
        for (nc, pc), (np_, pp) in zip(m_clean.named_parameters(), m_pad.named_parameters()):
            if pc.grad is None and pp.grad is None:
                continue
            assert pc.grad is not None and pp.grad is not None
            assert torch.isfinite(pp.grad).all(), f"{label} non-finite grad on {np_}"
            assert torch.allclose(pc.grad, pp.grad, atol=1e-5), f"{label} grad mismatch on {nc}"
        assert torch.allclose(bag_c.grad, bag_p.grad[:, :2], atol=1e-5)
        assert torch.equal(bag_p.grad[:, 2:], torch.zeros_like(bag_p.grad[:, 2:]))

    # 2. Training mode with dropout > 0 + NaN/Inf/extreme padding (same shape & seed)
    drop_builders = [
        ("crnn_drop", lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="attention", dropout=0.3)),
        ("dscnn_drop", lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1, pooling_mode="attention", dropout=0.3)),
    ]
    w0_d = torch.randn(16, 16) - 1.0
    w1_d = torch.randn(16, 16) + 1.0
    mask_d = torch.tensor([[True, True, False, False]])
    w_nan = torch.full((16, 16), float("nan"))
    w_inf = torch.full((16, 16), float("inf"))
    for dlabel, dmake in drop_builders:
        torch.manual_seed(31)
        md_zero = dmake()
        md_ext = dmake()
        md_ext.load_state_dict({k: v.detach().clone() for k, v in md_zero.state_dict().items()})
        md_zero.train()
        md_ext.train()

        bag_z = torch.stack([w0_d, w1_d, torch.zeros(16, 16), torch.zeros(16, 16)], dim=0).unsqueeze(0).requires_grad_(True)
        bag_x = torch.stack([w0_d, w1_d, w_nan, w_inf], dim=0).unsqueeze(0).requires_grad_(True)

        torch.manual_seed(999)
        wl_z = md_zero.forward_window_logits(bag_z, valid_mask=mask_d)
        bz, az = md_zero(bag_z, valid_mask=mask_d)
        torch.manual_seed(999)
        wl_x = md_ext.forward_window_logits(bag_x, valid_mask=mask_d)
        bx, ax = md_ext(bag_x, valid_mask=mask_d)

        assert torch.isfinite(wl_x).all() and torch.isfinite(bx).all(), f"{dlabel} non-finite outputs"
        assert torch.allclose(wl_z, wl_x, atol=1e-6), f"{dlabel} window logits drifted with NaN/Inf padding"
        assert torch.equal(wl_x[:, 2:], torch.zeros_like(wl_x[:, 2:])), f"{dlabel} non-zero pad logits"
        assert torch.allclose(bz, bx, atol=1e-6), f"{dlabel} bag logits drifted with NaN/Inf padding"
        assert torch.allclose(az, ax, atol=1e-6), f"{dlabel} attention weights drifted with NaN/Inf padding"
        for name, (rm_z, rv_z) in _bn_buffers(md_zero).items():
            rm_x, rv_x = _bn_buffers(md_ext)[name]
            assert torch.isfinite(rm_x).all() and torch.isfinite(rv_x).all()
            assert torch.allclose(rm_z, rm_x, atol=1e-6), f"{dlabel} BN running_mean corrupted: {name}"
            assert torch.allclose(rv_z, rv_x, atol=1e-6), f"{dlabel} BN running_var corrupted: {name}"
        masked_bce_with_logits_torch(bz, y, m).backward()
        masked_bce_with_logits_torch(bx, y, m).backward()
        assert torch.isfinite(bag_x.grad).all(), f"{dlabel} non-finite input grad"
        assert torch.equal(bag_x.grad[:, 2:], torch.zeros_like(bag_x.grad[:, 2:])), f"{dlabel} non-zero pad grad"

        # 3. Evaluation mode with NaN/Inf/extreme padding & all-False mask edge case
        md_ext.eval()
        bn_eval_before = _bn_buffers(md_ext)
        bag_c_d = torch.stack([w0_d, w1_d], dim=0).unsqueeze(0)
        mask_c_d = torch.tensor([[True, True]])
        with torch.no_grad():
            emb_e_clean = md_ext.forward_windows(bag_c_d, valid_mask=mask_c_d)
            emb_e_ext = md_ext.forward_windows(bag_x.detach(), valid_mask=mask_d)
            wl_e_clean = md_ext.forward_window_logits(bag_c_d, valid_mask=mask_c_d)
            wl_e_ext = md_ext.forward_window_logits(bag_x.detach(), valid_mask=mask_d)
            bl_e_clean, aw_e_clean = md_ext(bag_c_d, valid_mask=mask_c_d)
            bl_e_ext, aw_e_ext = md_ext(bag_x.detach(), valid_mask=mask_d)
            emb_empty = md_ext.forward_windows(bag_x.detach(), valid_mask=torch.zeros_like(mask_d))
        assert torch.isfinite(emb_e_ext).all() and torch.isfinite(wl_e_ext).all() and torch.isfinite(bl_e_ext).all()
        assert torch.allclose(emb_e_clean, emb_e_ext[:, :2], atol=1e-5)
        assert torch.allclose(wl_e_clean, wl_e_ext[:, :2], atol=1e-5)
        assert torch.equal(wl_e_ext[:, 2:], torch.zeros_like(wl_e_ext[:, 2:]))
        assert torch.allclose(bl_e_clean, bl_e_ext, atol=1e-5)
        assert torch.allclose(aw_e_clean, aw_e_ext[:, :2], atol=1e-5)
        assert torch.equal(emb_empty, torch.zeros_like(emb_empty))
        for name, (rm_b, rv_b) in bn_eval_before.items():
            rm_a, rv_a = _bn_buffers(md_ext)[name]
            assert torch.equal(rm_b, rm_a) and torch.equal(rv_b, rv_a)

    # 4. KD training loop inside mil_runner passes valid_mask to window logits even with NaN/extreme padded windows
    base_samples = _make_synthetic_bags(n_per_fold=4, feat_shape=(2, 16, 16), seed=55)
    mixed: list[BagTensorSample] = []
    for idx, s in enumerate(base_samples):
        n_w = 3 if idx % 2 == 0 else 2
        feats = np.random.default_rng(idx).normal(size=(n_w, 16, 16)).astype(np.float32)
        mixed.append(
            BagTensorSample(
                **{
                    **s.__dict__,
                    "features": feats,
                    "window_ids": tuple(f"{s.instance_id}_w{i}" for i in range(n_w)),
                    "window_starts_s": tuple(float(i) for i in range(n_w)),
                    "window_ends_s": tuple(float(i + 1) for i in range(n_w)),
                    "teacher_soft_targets": np.full((n_w, 3), 0.5, dtype=np.float32),
                    "teacher_alignment_mask": np.ones((n_w,), dtype=np.float32),
                }
            )
        )
    orig_collate = mil_runner_mod._collate_bags

    def _poisoned_collate(batch: list[BagTensorSample], apply_spec_aug: bool, rng_seed: int, aug_cfg: object = None) -> dict:
        col = orig_collate(batch, apply_spec_aug=apply_spec_aug, rng_seed=rng_seed, aug_cfg=aug_cfg)
        if not bool(col["valid_mask"].all()):
            x = col["x"].clone()
            x[~col["valid_mask"]] = float("nan")
            col["x"] = x
        return col

    monkeypatch.setattr(mil_runner_mod, "_collate_bags", _poisoned_collate)
    kd_res = run_mil_cross_validation(
        mixed,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean", dropout=0.1),
        MILTrainConfig(
            experiment_id="kd_nan_pad",
            epochs=1,
            batch_size_bags=2,
            kd_weight=0.5,
            bootstrap_replicates=10,
            dataset_release_id="rel_kd",
            dataset_manifest_sha256="f" * 64,
            dataset_schema_version="1.4",
            split_fold_protocol="option_a_five_fold_combined_train_validation",
        ),
        tmp_path / "kd_nan_pad",
    )
    assert kd_res["macro_average_precision"] is not None
    assert kd_res["dataset_release_id"] == "rel_kd"
    assert kd_res["dataset_manifest_sha256"] == "f" * 64


def test_run_manifest_artifact_hashing_and_placeholder_rejection(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from biocase_training.cli import (
        _collect_artifact_hashes,
        _collect_fold_best_checkpoint_hashes,
        _disambiguated_input_hashes,
    )
    from biocase_training.registry.run_registry import RunManifest

    (tmp_path / "exists.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing.json"):
        _collect_artifact_hashes(tmp_path, ["exists.json", "missing.json"])

    # Corrupt / missing fold checkpoints must fail closed
    empty_dir = tmp_path / "empty_ckpts"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="No fold checkpoint metadata"):
        _collect_fold_best_checkpoint_hashes(empty_dir)

    f0_dir = tmp_path / "fold_0" / "checkpoints"
    f0_dir.mkdir(parents=True)
    (f0_dir / "latest.json").write_text(
        json.dumps({"best_model_file": "best_model.pt", "best_model_sha256": "0" * 64}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="best_model.pt"):
        _collect_fold_best_checkpoint_hashes(tmp_path, expected_folds=[0])

    (f0_dir / "best_model.pt").write_bytes(b"weights")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _collect_fold_best_checkpoint_hashes(tmp_path, expected_folds=[0])

    good_sha = sha256_file(f0_dir / "best_model.pt")
    (f0_dir / "latest.json").write_text(
        json.dumps({"best_model_file": "best_model.pt", "best_model_sha256": good_sha}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="fold_1"):
        _collect_fold_best_checkpoint_hashes(tmp_path, expected_folds=[0, 1])
    assert _collect_fold_best_checkpoint_hashes(tmp_path, expected_folds=[0]) == {"fold_0": good_sha}

    # Same-basename candidate summaries must never collide
    pa = tmp_path / "dir_a" / "benchmark_summary.json"
    pb = tmp_path / "dir_b" / "benchmark_summary.json"
    pa.parent.mkdir()
    pb.parent.mkdir()
    pa.write_text('{"a": 1}\n', encoding="utf-8")
    pb.write_text('{"b": 2}\n', encoding="utf-8")
    dh = _disambiguated_input_hashes([pa, pb])
    assert len(dh) == 2 and set(dh.values()) == {sha256_file(pa), sha256_file(pb)}

    # Placeholder provenance values must be rejected by RunManifest
    for bad in ("not_applicable", "not_applicable_checkpoint_export", "summary_inputs_only", "unspecified", "none", "unknown", ""):
        with pytest.raises(ValidationError):
            RunManifest(
                run_id="r1",
                experiment_id="e1",
                phase="6",
                dataset_release_id=bad,
                dataset_manifest_sha256="a" * 64,
                dataset_schema_version="1.4",
                split_fold_protocol="option_a",
                target_order=list(DEFAULT_TARGETS),
            )


def test_phase_6_requires_release_provenance_and_phase_9_rejects_unprovenanced_checkpoint(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import yaml
    from click.testing import CliRunner

    from biocase_training.cli import main

    runner = CliRunner()
    rel = _make_synthetic_release(tmp_path / "rel")
    info = DatasetV1Reader(rel).preflight(verify_all_audio_checksums=False)

    # Create minimal approved policy dir strictly inside tmp_path (NEVER touches configs/training!)
    pdir = tmp_path / "approved_policies"
    pdir.mkdir()
    meta = {
        "version": "1.0",
        "owner_approved": True,
        "approved_by": "test_owner",
        "approval_date": "2026-12-21",
        "source_release_id": info.run_id,
        "rationale": "isolated unit test",
    }
    (pdir / "training_label_policy.yaml").write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "allowed_formal_use_statuses": ["permitted"],
                "allowed_development_roles": ["train", "validation"],
                "positives": {"allowed_label_origins": ["dataset_metadata"], "allowed_label_strengths": ["weak_recording"], "required_release_loss_mask": 1},
                "negatives": {"allowed_negative_strata": ["environment_clean"], "require_clean_negative_eligible": True, "require_contamination_screen_complete": True, "authorize_downstream_training_mask_override": True},
                "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS},
                "balancing_strategy": "none",
                "incomplete_screen_policy": "exclude",
                "cross_split_overlap_policy": "flag_and_sensitivity",
                "pretrained_exposure_policy": "disclose",
                "unknown_provenance_policy": "exclude",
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
                "shortcut_gate": {"practical_delta_macro_ap": 0.05, "require_paired_ci_lower_bound_above_margin": True},
                "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1},
                "finalist_seeds": 1,
                "threshold_method": "max_f1",
                "calibration_method": "none",
                "tie_breaking_rules": ["smaller_model"],
            }
        ),
        encoding="utf-8",
    )
    (pdir / "shortcut_policy.yaml").write_text(
        yaml.safe_dump({"metadata": meta, "practical_delta_macro_ap": 0.05, "disqualifying_outcomes": ["shortcut_gate_failed"]}),
        encoding="utf-8",
    )
    (pdir / "exposure_policy.yaml").write_text(
        yaml.safe_dump({"metadata": meta, "allow_kaggle_private_audio_upload": False, "approved_pretrained_checkpoints": ["f" * 64]}),
        encoding="utf-8",
    )

    # Two candidates sharing the same basename `benchmark_summary.json`
    sa = tmp_path / "cand_a" / "benchmark_summary.json"
    sb = tmp_path / "cand_b" / "benchmark_summary.json"
    sa.parent.mkdir()
    sb.parent.mkdir()
    sa.write_text(
        json.dumps(
            {
                "experiment_id": "cand_a",
                "macro_average_precision": 0.88,
                "n_seeds": 1,
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.10, "delta_macro_ap_mean": 0.15},
            }
        ),
        encoding="utf-8",
    )
    sb.write_text(
        json.dumps(
            {
                "experiment_id": "cand_b",
                "macro_average_precision": 0.92,
                "n_seeds": 1,
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.12, "delta_macro_ap_mean": 0.18},
            }
        ),
        encoding="utf-8",
    )

    # Phase 6 without --release-root MUST fail
    r_miss = runner.invoke(main, ["select-teacher", "--policy-dir", str(pdir), "--candidate-summary", str(sa), "--output-dir", str(tmp_path / "t_miss")])
    assert r_miss.exit_code != 0

    base_cand = {
        "experiment_id": "bad_cand",
        "macro_average_precision": 0.90,
        "n_seeds": 1,
        "dataset_release_id": info.run_id,
        "dataset_manifest_sha256": info.manifest_sha256,
        "dataset_schema_version": info.schema_version,
        "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.10, "delta_macro_ap_mean": 0.15},
    }
    bad_cases: list[tuple[str, dict]] = [
        ("missing_all", {k: v for k, v in base_cand.items() if k not in {"dataset_release_id", "dataset_manifest_sha256", "dataset_schema_version"}}),
        ("missing_release_id", {k: v for k, v in base_cand.items() if k != "dataset_release_id"}),
        ("missing_manifest_sha", {k: v for k, v in base_cand.items() if k != "dataset_manifest_sha256"}),
        ("missing_schema_ver", {k: v for k, v in base_cand.items() if k != "dataset_schema_version"}),
        ("placeholder_release_id", {**base_cand, "dataset_release_id": "not_applicable"}),
        ("placeholder_manifest_sha", {**base_cand, "dataset_manifest_sha256": "summary_inputs_only"}),
        ("placeholder_schema_ver", {**base_cand, "dataset_schema_version": "unspecified"}),
        ("mismatch_release_id", {**base_cand, "dataset_release_id": "wrong_run"}),
        ("mismatch_manifest_sha", {**base_cand, "dataset_manifest_sha256": "0" * 64}),
        ("mismatch_schema_ver", {**base_cand, "dataset_schema_version": "9.9"}),
    ]
    for case_name, payload in bad_cases:
        sbad = tmp_path / f"cand_{case_name}" / "benchmark_summary.json"
        sbad.parent.mkdir()
        sbad.write_text(json.dumps(payload), encoding="utf-8")
        r_bad = runner.invoke(
            main,
            ["select-teacher", "--release-root", str(rel), "--policy-dir", str(pdir), "--candidate-summary", str(sbad), "--output-dir", str(tmp_path / f"t_{case_name}")],
        )
        assert r_bad.exit_code != 0, f"Expected failure for Phase 6 case '{case_name}', got exit_code=0"
        assert not (tmp_path / f"t_{case_name}" / "teacher_freeze.json").exists()

    # Mixing one valid candidate with one unverified candidate MUST still fail closed
    s_unver = tmp_path / "cand_unver" / "benchmark_summary.json"
    s_unver.parent.mkdir()
    s_unver.write_text(
        json.dumps({k: v for k, v in base_cand.items() if k not in {"dataset_release_id", "dataset_manifest_sha256", "dataset_schema_version"}}),
        encoding="utf-8",
    )
    r_mix = runner.invoke(
        main,
        ["select-teacher", "--release-root", str(rel), "--policy-dir", str(pdir), "--candidate-summary", str(sa), "--candidate-summary", str(s_unver), "--output-dir", str(tmp_path / "t_mix")],
    )
    assert r_mix.exit_code != 0
    assert not (tmp_path / "t_mix" / "teacher_freeze.json").exists()

    # Direct select_research_teacher with release provenance MUST also reject unverified / mismatched candidates
    from biocase_training.labels.policy import load_selection_policy

    selp_obj, _ = load_selection_policy(pdir / "selection_policy.yaml", require_approved=True)
    with pytest.raises(ValueError, match="requires real Dataset v1 release provenance"):
        select_research_teacher(
            [{"experiment_id": "unverified", "macro_average_precision": 0.9, "n_seeds": 1}],
            selp_obj,
            tmp_path / "t_direct_unver",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
        )
    with pytest.raises(ValueError, match="provenance mismatch"):
        select_research_teacher(
            [{**base_cand, "dataset_manifest_sha256": "0" * 64}],
            selp_obj,
            tmp_path / "t_direct_mismatch",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
        )

    # Phase 6 rejects summaries that do not bind exact targets, OOF predictions, and checkpoints
    t_out = tmp_path / "t_ok"
    r_ok = runner.invoke(
        main,
        ["select-teacher", "--release-root", str(rel), "--policy-dir", str(pdir), "--candidate-summary", str(sa), "--candidate-summary", str(sb), "--output-dir", str(t_out)],
    )
    assert r_ok.exit_code != 0
    assert "exact three-target coverage" in r_ok.output
    assert not (t_out / "teacher_freeze.json").exists()

    # Phase 9 requires --release-root and rejects missing, placeholder, and mismatched checkpoint provenance
    cfg_p = tmp_path / "student.yaml"
    cfg_p.write_text(
        yaml.safe_dump(
            {
                "n_mels": 16,
                "width": 8,
                "num_blocks": 1,
                "hardware_decision": {
                    "owner_approved": True,
                    "board_variant": "ESP32-S3",
                    "flash_budget_kb": 4096,
                    "tensor_arena_ram_kb": 512,
                    "psram_available_kb": 8192,
                    "microphone_model": "INMP441",
                    "inference_runtime": "tflite_micro",
                    "max_window_latency_ms": 500.0,
                },
            }
        ),
        encoding="utf-8",
    )
    stu = build_dscnn_student(n_mels=16, width=8, num_blocks=1)
    good_meta = {
        "dataset_release_id": info.run_id,
        "dataset_manifest_sha256": info.manifest_sha256,
        "dataset_schema_version": info.schema_version,
        "split_fold_protocol": "option_a_five_fold_combined_train_validation",
    }
    good_ck = tmp_path / "good.pt"
    torch.save({"model_state_dict": stu.state_dict(), "metadata": good_meta}, str(good_ck))

    # Mandatory --release-root in BOTH host-proxy and esp32 modes
    for mode_name in ("host-proxy", "esp32"):
        r_no_rel = runner.invoke(main, ["export-student", "--student-config", str(cfg_p), "--checkpoint", str(good_ck), "--mode", mode_name, "--output-dir", str(tmp_path / f"e_norel_{mode_name}")])
        assert r_no_rel.exit_code != 0
        assert "--release-root" in r_no_rel.output

    # Raw state_dict without metadata (even with --release-root)
    raw_ck = tmp_path / "raw.pt"
    torch.save(stu.state_dict(), str(raw_ck))
    assert runner.invoke(main, ["export-student", "--release-root", str(rel), "--student-config", str(cfg_p), "--checkpoint", str(raw_ck), "--mode", "host-proxy", "--output-dir", str(tmp_path / "e_raw")]).exit_code != 0

    bad_ck_cases: list[tuple[str, dict]] = [
        ("missing_all", {"split_fold_protocol": "option_a"}),
        ("missing_release_id", {k: v for k, v in good_meta.items() if k != "dataset_release_id"}),
        ("missing_manifest_sha", {k: v for k, v in good_meta.items() if k != "dataset_manifest_sha256"}),
        ("missing_schema_ver", {k: v for k, v in good_meta.items() if k != "dataset_schema_version"}),
        ("placeholder_release_id", {**good_meta, "dataset_release_id": "not_applicable"}),
        ("placeholder_manifest_sha", {**good_meta, "dataset_manifest_sha256": "unspecified"}),
        ("placeholder_schema_ver", {**good_meta, "dataset_schema_version": ""}),
        ("mismatch_release_id", {**good_meta, "dataset_release_id": "other_run"}),
        ("mismatch_manifest_sha", {**good_meta, "dataset_manifest_sha256": "0" * 64}),
        ("mismatch_schema_ver", {**good_meta, "dataset_schema_version": "9.9"}),
    ]
    for case_name, meta_dict in bad_ck_cases:
        ck_bad = tmp_path / f"ck_{case_name}.pt"
        torch.save({"model_state_dict": stu.state_dict(), "metadata": meta_dict}, str(ck_bad))
        out_bad = tmp_path / f"e_{case_name}"
        r_ck_bad = runner.invoke(main, ["export-student", "--release-root", str(rel), "--student-config", str(cfg_p), "--checkpoint", str(ck_bad), "--mode", "host-proxy", "--output-dir", str(out_bad)])
        assert r_ck_bad.exit_code != 0, f"Expected failure for Phase 9 case '{case_name}', got exit_code=0"
        assert not (out_bad / "host_proxy_measurement_report.json").exists()

    # In esp32 mode, provenance mismatch MUST fail before reaching HardwareGateBlockedError
    ck_mis = tmp_path / "ck_esp32_mismatch.pt"
    torch.save({"model_state_dict": stu.state_dict(), "metadata": {**good_meta, "dataset_manifest_sha256": "0" * 64}}, str(ck_mis))
    r_esp_bad = runner.invoke(main, ["export-student", "--release-root", str(rel), "--student-config", str(cfg_p), "--checkpoint", str(ck_mis), "--mode", "esp32", "--output-dir", str(tmp_path / "e_esp_bad")])
    assert r_esp_bad.exit_code != 0
    assert "disagrees with --release-root" in r_esp_bad.output

    r_exp = runner.invoke(main, ["export-student", "--release-root", str(rel), "--student-config", str(cfg_p), "--checkpoint", str(good_ck), "--mode", "host-proxy", "--output-dir", str(tmp_path / "e_good")])
    assert r_exp.exit_code == 0, r_exp.output
    exp_idx = json.loads((tmp_path / "e_good" / "registry" / "registry_index.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    exp_man = json.loads((tmp_path / "e_good" / "registry" / exp_idx["manifest_path"]).read_text(encoding="utf-8"))
    assert exp_man["dataset_release_id"] == info.run_id
    assert exp_man["dataset_manifest_sha256"] == info.manifest_sha256
    assert exp_man["dataset_schema_version"] == info.schema_version
    for table_rel in info.verified_table_checksums:
        assert table_rel in exp_man["input_manifest_hashes"]


def test_phase_0_1_1_5_run_manifests_complete_and_hashed(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from biocase_training.cli import main

    runner = CliRunner()
    rel = _make_synthetic_release(tmp_path / "rel")
    info = DatasetV1Reader(rel).preflight(verify_all_audio_checksums=False)

    out_p0 = tmp_path / "p0"
    assert runner.invoke(main, ["preflight", "--release-root", str(rel), "--output-dir", str(out_p0)]).exit_code == 0
    out_p1 = tmp_path / "p1"
    assert runner.invoke(main, ["build-manifests", "--release-root", str(rel), "--output-dir", str(out_p1)]).exit_code == 0
    out_p15 = tmp_path / "p15"
    assert runner.invoke(main, ["phase-1-5-audit", "--release-root", str(rel), "--output-dir", str(out_p15),
                                "--policy-dir", "configs/training"]).exit_code == 0

    for out_d, expected_phase, expected_outs in (
        (out_p0, "0", {"preflight_summary.json", "preflight_report.md"}),
        (out_p1, "1", {"phase_1_manifest_reconciliation.json"}),
        (out_p15, "1.5", {"phase_1_5_data_adequacy.json", "phase_1_5_data_adequacy.md"}),
    ):
        idx_entry = json.loads((out_d / "registry" / "registry_index.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        man_p = out_d / "registry" / idx_entry["manifest_path"]
        assert sha256_file(man_p) == idx_entry["manifest_sha256"]
        man = json.loads(man_p.read_text(encoding="utf-8"))
        assert man["phase"] == expected_phase
        assert man["dataset_release_id"] == info.run_id
        assert man["dataset_manifest_sha256"] == info.manifest_sha256
        assert man["dataset_schema_version"] == info.schema_version
        assert man["input_manifest_hashes"]
        assert set(man["output_artifact_hashes"].keys()) == expected_outs
        for rel_f, digest in man["output_artifact_hashes"].items():
            assert sha256_file(out_d / rel_f) == digest
        if expected_phase == "1.5":
            assert man["policy_versions_and_hashes"]


def test_hintons_kd_temperature_and_student_target_mask(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from biocase_training.distillation.oof_align import masked_distillation_bce_numpy
    from biocase_training.training.mil_runner import train_single_fold_mil

    # 1. Exact minimum of Hinton binary KD loss at tau=3.0 occurs at z_s == z_t (NOT tau * z_t!)
    p_t = np.array([[0.8, 0.25]], dtype=np.float64)
    z_t = np.log(p_t / (1.0 - p_t))
    tau = 3.0
    loss_at_true = masked_distillation_bce_numpy(z_t, p_t, np.array([1.0]), temperature=tau)
    loss_at_biased = masked_distillation_bce_numpy(tau * z_t, p_t, np.array([1.0]), temperature=tau)
    loss_nearby_lo = masked_distillation_bce_numpy(z_t - 0.1, p_t, np.array([1.0]), temperature=tau)
    loss_nearby_hi = masked_distillation_bce_numpy(z_t + 0.1, p_t, np.array([1.0]), temperature=tau)
    assert loss_at_true < loss_at_biased
    assert loss_at_true < loss_nearby_lo and loss_at_true < loss_nearby_hi

    # Invalid temperature / teacher probabilities rejected
    with pytest.raises(ValueError, match="temperature"):
        masked_distillation_bce_numpy(z_t, p_t, np.array([1.0]), temperature=0.0)
    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        masked_distillation_bce_numpy(z_t, np.array([[1.2, 0.5]]), np.array([1.0]), temperature=2.0)

    # 2. Masked unknown target contributes strictly zero KD loss in numpy & PyTorch training loop
    loss_m1 = masked_distillation_bce_numpy(np.array([[0.3, -0.4]]), np.array([[0.9, 0.01]]), np.array([1.0]), temperature=2.0, target_mask=np.array([1.0, 0.0]))
    loss_m2 = masked_distillation_bce_numpy(np.array([[0.3, -0.4]]), np.array([[0.9, 0.99]]), np.array([1.0]), temperature=2.0, target_mask=np.array([1.0, 0.0]))
    assert loss_m1 == pytest.approx(loss_m2, abs=1e-12)

    base = _make_synthetic_bags(n_per_fold=4, feat_shape=(2, 16, 16), seed=41)
    # Give target 1 & 2 unknown mask=0 on fold-1 training samples, varying teacher targets wildly on targets 1 & 2
    def _with_kd(val_unknown: float) -> list[BagTensorSample]:
        out = []
        for s in base:
            if s.development_fold == 1:
                m = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                y = np.array([s.y[0], np.nan, np.nan], dtype=np.float32)
                qt = np.array([[0.7, val_unknown, val_unknown], [0.3, 1.0 - val_unknown, val_unknown]], dtype=np.float32)
            else:
                m = s.mask
                y = s.y
                qt = np.full((2, 3), 0.5, dtype=np.float32)
            out.append(BagTensorSample(**{**s.__dict__, "y": y, "mask": m, "teacher_soft_targets": qt, "teacher_alignment_mask": np.ones(2, dtype=np.float32)}))
        return out

    sa_lo = _with_kd(0.01)
    sa_hi = _with_kd(0.99)
    tr_lo = [s for s in sa_lo if s.development_fold == 1]
    va_lo = [s for s in sa_lo if s.development_fold == 0]
    tr_hi = [s for s in sa_hi if s.development_fold == 1]
    va_hi = [s for s in sa_hi if s.development_fold == 0]
    # Keep all 3 targets active in support check via two unmasked samples with IDENTICAL teacher targets
    for lst in (tr_lo, tr_hi):
        fixed_qt = np.full((2, 3), 0.5, dtype=np.float32)
        lst[0] = BagTensorSample(**{**lst[0].__dict__, "y": np.array([1.0, 1.0, 1.0], dtype=np.float32), "mask": np.ones(3, dtype=np.float32), "teacher_soft_targets": fixed_qt})
        lst[1] = BagTensorSample(**{**lst[1].__dict__, "y": np.array([0.0, 0.0, 0.0], dtype=np.float32), "mask": np.ones(3, dtype=np.float32), "teacher_soft_targets": fixed_qt})

    cfg_kd = MILTrainConfig(experiment_id="kd_mask", epochs=1, batch_size_bags=4, kd_weight=1.0, kd_temperature=2.5, seed=77, bootstrap_replicates=10)
    r_lo = train_single_fold_mil(tr_lo, va_lo, lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1, dropout=0.0), cfg_kd, tmp_path / "kd_lo", held_out_fold=0)
    r_hi = train_single_fold_mil(tr_hi, va_hi, lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1, dropout=0.0), cfg_kd, tmp_path / "kd_hi", held_out_fold=0)
    assert r_lo["history"][0]["train_loss"] == pytest.approx(r_hi["history"][0]["train_loss"], abs=1e-6)
    ck_lo = torch.load(str(Path(r_lo["latest_checkpoint_json"]).parent / "best_model.pt"), map_location="cpu", weights_only=False)
    ck_hi = torch.load(str(Path(r_hi["latest_checkpoint_json"]).parent / "best_model.pt"), map_location="cpu", weights_only=False)
    for k in ck_lo["model_state_dict"]:
        assert torch.allclose(ck_lo["model_state_dict"][k], ck_hi["model_state_dict"][k], atol=1e-6), f"KD leaked into masked target on {k}"


def test_policy_fields_enforced_and_release_mismatch_rejected(tmp_path: Path) -> None:
    import yaml
    from pydantic import ValidationError
    from biocase_training.labels.policy import (
        ShortcutPolicy,
        derive_training_masks,
        build_policy_decision_report,
    )

    rows = [
        # Eligible pos
        ("i1", "red_billed_quelea", "1", "1", 1, "folder_and_source_corroborated", "weak", "train", 0, "permitted", True, False, "target_positive", False, False, "xeno-canto", "xeno-canto"),
        # Incomplete screen POSITIVE -> must be masked when incomplete_screen_policy='exclude'
        ("i2", "red_billed_quelea", "1", "1", 1, "folder_and_source_corroborated", "weak", "train", 0, "permitted", False, False, "target_positive", False, False, "xeno-canto", "xeno-canto"),
        # Cross-split overlap -> must be masked when cross_split_overlap_policy='exclude'
        ("i3", "red_billed_quelea", "1", "1", 1, "folder_category", "weak", "train", 0, "permitted", True, False, "target_positive", False, True, "xeno-canto", "xeno-canto"),
        # Unknown source_site/source_dataset (even with label_origin='source_metadata'!) -> must be masked when unknown_provenance_policy='exclude'
        ("i4", "red_billed_quelea", "0", "0", 0, "source_metadata", "weak", "train", 0, "permitted", True, True, "environment_clean", False, False, "unknown", "unknown"),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "instance_id", "target_id", "target_state", "bag_state", "release_loss_mask",
            "label_origin", "label_strength", "split_role", "development_fold", "formal_use_status",
            "contamination_screen_complete", "clean_negative_eligible", "negative_stratum",
            "provenance_conflict_flag", "possible_overlap_cross_split", "source_site", "source_dataset",
        ],
    )
    lp_excl = _make_approved_label_policy(
        positives=PositiveLabelRule(allowed_label_origins=["folder_and_source_corroborated", "folder_category", "source_metadata"], allowed_label_strengths=["weak"], required_release_loss_mask=1),
        negatives=NegativeLabelRule(allowed_negative_strata=["environment_clean"], authorize_downstream_training_mask_override=True),
        incomplete_screen_policy="exclude",
        cross_split_overlap_policy="exclude",
        pretrained_exposure_policy="not_applicable_task_trained",
        unknown_provenance_policy="exclude",
    )
    masked = derive_training_masks(df, lp_excl, held_out_fold=None, role_filter="eval_only")
    assert masked["training_loss_mask"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert masked["training_mask_reason"].tolist() == [
        "eligible_positive",
        "screen_incomplete",
        "excluded_possible_overlap_cross_split",
        "excluded_unknown_provenance",
    ]

    # Unsupported policy enum values fail validation
    assert lp_excl.model_copy(update={"balancing_strategy": "bogus"}).unresolved_decisions()
    assert lp_excl.model_copy(update={"cross_split_overlap_policy": "ignore"}).unresolved_decisions()
    assert lp_excl.model_copy(update={"pretrained_exposure_policy": "ignore"}).unresolved_decisions()
    with pytest.raises(ValidationError, match="possible_overlap_exposure_policy"):
        TrainingLabelPolicy.model_validate({"possible_overlap_exposure_policy": "flag_and_sensitivity"})
    assert any("target_ids must contain exactly" in issue for issue in lp_excl.model_copy(update={"target_ids": ["other"]}).unresolved_decisions())
    assert any("positives.join_column must" in issue for issue in lp_excl.model_copy(update={"positives": PositiveLabelRule(join_column="wrong")}).unresolved_decisions())
    with pytest.raises(ValidationError):
        TrainingLabelPolicy.model_validate({"unknown_policy_key": True})

    # Selection and CV settings that are not implemented must fail closed instead of being silently ignored.
    assert any(
        "primary_metric must be" in issue
        for issue in SelectionPolicy().model_copy(update={"primary_metric": "roc_auc"}).unresolved_decisions()
    )
    from biocase_training.labels.policy import DevelopmentCVPolicy
    assert any(
        "group_key must be" in issue
        for issue in DevelopmentCVPolicy().model_copy(update={"group_key": "instance_id"}).unresolved_decisions()
    )
    assert any(
        "augmentation_pool=true" in issue
        for issue in DevelopmentCVPolicy().model_copy(update={"allow_validation_role_in_augmentation_pool": True}).unresolved_decisions()
    )
    assert any(
        "feature allowlist" in issue
        for issue in ShortcutPolicy().model_copy(update={"metadata_duration_numeric_cols": ["decoded_duration_s"]}).unresolved_decisions()
    )

    # Cross-policy release/schema/protocol mismatches caught by verify_all_training_gates
    pdir = tmp_path / "pols"
    pdir.mkdir()
    meta = {"version": "1.0", "owner_approved": True, "approved_by": "o", "approval_date": "2026-12-21", "source_release_id": "rel_A", "dataset_schema_version": "1.4", "rationale": "t"}
    (pdir / "training_label_policy.yaml").write_text(yaml.safe_dump({"metadata": meta, "allowed_formal_use_statuses": ["permitted"], "allowed_development_roles": ["train", "validation"], "positives": {"allowed_label_origins": ["folder_and_source_corroborated"], "allowed_label_strengths": ["weak"]}, "negatives": {"allowed_negative_strata": ["environment_clean"], "authorize_downstream_training_mask_override": True}, "per_target_loss_weights": {t: 1.0 for t in DEFAULT_TARGETS}, "balancing_strategy": "inverse_frequency", "incomplete_screen_policy": "exclude", "cross_split_overlap_policy": "exclude", "pretrained_exposure_policy": "disclose", "unknown_provenance_policy": "exclude"}), encoding="utf-8")
    (pdir / "development_cv_policy.yaml").write_text(yaml.safe_dump({"metadata": meta, "protocol": "option_a_five_fold_combined_train_validation", "validation_role_is_untouched_holdout": False, "minimum_positive_groups_per_target_fold": 1, "minimum_negative_groups_per_target_fold": 1, "minimum_positive_hours_per_target_fold": 0.01, "minimum_negative_hours_per_target_fold": 0.01}), encoding="utf-8")
    (pdir / "selection_policy.yaml").write_text(yaml.safe_dump({"metadata": meta, "development_protocol": "option_a_five_fold_combined_train_validation", "shortcut_gate": {"practical_delta_macro_ap": 0.05}, "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1}, "finalist_seeds": 1, "threshold_method": "max_f1", "calibration_method": "none", "tie_breaking_rules": ["smaller_model"]}), encoding="utf-8")
    (pdir / "shortcut_policy.yaml").write_text(yaml.safe_dump({"metadata": meta, "practical_delta_macro_ap": 0.05, "disqualifying_outcomes": ["shortcut_gate_failed"]}), encoding="utf-8")
    (pdir / "exposure_policy.yaml").write_text(yaml.safe_dump({"metadata": meta, "allow_kaggle_private_audio_upload": False, "approved_pretrained_checkpoints": ["f" * 64]}), encoding="utf-8")

    assert verify_all_training_gates(pdir, expected_release_id="rel_A", expected_schema_version="1.4")
    with pytest.raises(PolicyBlockedError, match="does not match current Dataset v1 release"):
        verify_all_training_gates(pdir, expected_release_id="rel_WRONG", expected_schema_version="1.4")
    with pytest.raises(PolicyBlockedError, match="does not match current Dataset v1 schema"):
        verify_all_training_gates(pdir, expected_release_id="rel_A", expected_schema_version="2.0")
    s_bad, _ = build_policy_decision_report(pdir, expected_release_id="rel_WRONG")
    assert s_bad["all_required_approved"] is False and s_bad["cross_policy_issues"]


def test_nested_teacher_oof_distillation_freeze_gate_and_min_coverage(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from biocase_training.distillation.oof_align import audit_nested_oof_teacher_predictions
    from biocase_training.training.mil_runner import run_multi_seed_mil_cv
    from biocase_training.training.teacher_pipeline import (
        generate_nested_teacher_oof_for_distillation,
        verify_nested_teacher_oof_artifact,
        verify_teacher_freeze_artifact,
    )

    # 3-fold synthetic dataset for true nested outer/inner distillation
    rng = np.random.default_rng(101)
    samples: list[BagTensorSample] = []
    for f in (0, 1, 2):
        for i in range(4):
            is_pos = i % 2 == 0
            samples.append(
                BagTensorSample(
                    instance_id=f"n_f{f}_i{i}",
                    split_group_id=f"nsg_f{f}_{i}",
                    hard_group_id=f"nhg_f{f}_{i}",
                    session_cluster_id=f"nsc_f{f}_{i}",
                    split_role="train",
                    development_fold=f,
                    source_cohort="xeno-canto",
                    features=rng.normal(loc=1.0 if is_pos else -1.0, scale=0.4, size=(2, 16, 16)).astype(np.float32),
                    y=np.full(3, 1.0 if is_pos else 0.0, dtype=np.float32),
                    mask=np.ones(3, dtype=np.float32),
                    weights=np.ones(3, dtype=np.float32),
                    decoded_duration_s=3.0,
                    window_ids=(f"n_f{f}_i{i}_w0", f"n_f{f}_i{i}_w1"),
                    window_starts_s=(0.0, 1.5),
                    window_ends_s=(1.5, 3.0),
                )
            )
    sa_df = pd.DataFrame(
        [(s.instance_id, s.split_group_id, s.hard_group_id, s.session_cluster_id, s.split_role, s.development_fold, "permitted") for s in samples],
        columns=["instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold", "formal_use_status"],
    )
    t_cfg = MILTrainConfig(
        experiment_id="nt",
        epochs=1,
        batch_size_bags=4,
        bootstrap_replicates=10,
        dataset_release_id="rel_n",
        dataset_manifest_sha256="e" * 64,
        dataset_schema_version="1.4",
        split_fold_protocol="option_a_five_fold_combined_train_validation",
        policy_versions_and_hashes={"selection_policy": "a" * 64},
        preprocessing_config={"feature_type": "synthetic"},
        model_config={"architecture": "task_trained_mil", "pooling_mode": "mean"},
    )
    ckpt_path = tmp_path / "phase6_teacher.pt"
    torch = pytest.importorskip("torch")
    torch.save(
        {
            "metadata": {
                "dataset_release_id": t_cfg.dataset_release_id,
                "dataset_manifest_sha256": t_cfg.dataset_manifest_sha256,
                "dataset_schema_version": t_cfg.dataset_schema_version,
                "model_architecture": "task_trained_mil",
                "model_config": t_cfg.model_config,
                "preprocessing_config": t_cfg.preprocessing_config,
            }
        },
        ckpt_path,
    )
    checkpoint_hashes = {"fold_0": sha256_file(ckpt_path)}
    teacher_freeze = tmp_path / "teacher_freeze.json"
    teacher_freeze.write_text(
        json.dumps(
            {
                "status": "teacher_selected",
                "dataset_release_id": t_cfg.dataset_release_id,
                "dataset_manifest_sha256": t_cfg.dataset_manifest_sha256,
                "dataset_schema_version": t_cfg.dataset_schema_version,
                "selection_policy_sha256": "a" * 64,
                "selected_teacher": {
                    "experiment_id": "phase6_teacher",
                    "model_family": t_cfg.model_family,
                    "architecture": "task_trained_mil",
                    "model_config": t_cfg.model_config,
                    "model_config_sha256": sha256_json(t_cfg.model_config),
                    "checkpoint_hashes": checkpoint_hashes,
                    "checkpoint_identity_sha256": sha256_json(checkpoint_hashes),
                    "checkpoint_artifacts": {
                        "fold_0": {"path": str(ckpt_path), "sha256": checkpoint_hashes["fold_0"]}
                    },
                    "preprocessing_config": t_cfg.preprocessing_config,
                    "policy_versions_and_hashes": t_cfg.policy_versions_and_hashes,
                    "split_fold_protocol": t_cfg.split_fold_protocol,
                    "training_hyperparameters": {
                        "epochs": t_cfg.epochs,
                        "batch_size_bags": t_cfg.batch_size_bags,
                        "learning_rate": t_cfg.learning_rate,
                        "weight_decay": t_cfg.weight_decay,
                        "seed": t_cfg.seed,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    n_res = generate_nested_teacher_oof_for_distillation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        t_cfg,
        teacher_freeze_path=teacher_freeze,
        split_assignments_df=sa_df,
        output_dir=tmp_path / "nested_oof",
    )
    assert n_res["is_nested_oof"] is True and n_res["status"] == "passed"
    n_df, _ = verify_nested_teacher_oof_artifact(
        Path(n_res["nested_oof_teacher_path"]),
        tmp_path / "nested_oof" / "nested_oof_teacher_audit.json",
        sa_df,
        expected_dataset_manifest_sha256="e" * 64,
        expected_dataset_release_id="rel_n",
        expected_dataset_schema_version="1.4",
        expected_window_df=pd.DataFrame(
            [
                {
                    "window_id": wid,
                    "instance_id": sample.instance_id,
                    "development_fold": sample.development_fold,
                    "start_s": start,
                    "end_s": end,
                }
                for sample in samples
                for wid, start, end in zip(
                    sample.window_ids,
                    sample.window_starts_s,
                    sample.window_ends_s,
                )
            ]
        ),
        expected_policy_hashes=t_cfg.policy_versions_and_hashes,
        expected_teacher_freeze_sha256=sha256_file(teacher_freeze),
    )
    audit_path = tmp_path / "nested_oof" / "nested_oof_teacher_audit.json"
    audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    tampered_head_audit = dict(audit_data)
    tampered_head_audit["fitted_head_sha256_by_outer_inner"] = {
        outer: dict(inner_map) for outer, inner_map in audit_data["fitted_head_sha256_by_outer_inner"].items()
    }
    tampered_head_audit["fitted_head_sha256_by_outer_inner"]["0"]["1"] = "0" * 64
    tampered_head_audit_path = tmp_path / "tampered_head_audit.json"
    tampered_head_audit_path.write_text(json.dumps(tampered_head_audit), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="checkpoint hash mismatch"):
        verify_nested_teacher_oof_artifact(
            Path(n_res["nested_oof_teacher_path"]),
            tampered_head_audit_path,
            sa_df,
            expected_dataset_manifest_sha256="e" * 64,
            expected_dataset_release_id="rel_n",
            expected_dataset_schema_version="1.4",
            expected_window_df=pd.DataFrame(
                [
                    {
                        "window_id": wid,
                        "instance_id": sample.instance_id,
                        "development_fold": sample.development_fold,
                        "start_s": start,
                        "end_s": end,
                    }
                    for sample in samples
                    for wid, start, end in zip(sample.window_ids, sample.window_starts_s, sample.window_ends_s)
                ]
            ),
        )
    nested_path = Path(n_res["nested_oof_teacher_path"])
    incomplete_df = pd.read_parquet(nested_path).iloc[1:].copy()
    incomplete_path = tmp_path / "nested_missing_window.parquet"
    incomplete_df.to_parquet(incomplete_path, index=False)
    incomplete_audit = dict(audit_data)
    incomplete_audit["nested_oof_teacher_sha256"] = sha256_file(incomplete_path)
    incomplete_audit["rows_audited"] = len(incomplete_df)
    incomplete_audit["unique_instances"] = int(incomplete_df["instance_id"].nunique())
    incomplete_audit_path = tmp_path / "nested_missing_window_audit.json"
    incomplete_audit_path.write_text(json.dumps(incomplete_audit), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="exact window coverage mismatch"):
        verify_nested_teacher_oof_artifact(
            incomplete_path,
            incomplete_audit_path,
            sa_df,
            expected_dataset_manifest_sha256="e" * 64,
            expected_dataset_release_id="rel_n",
            expected_dataset_schema_version="1.4",
            expected_window_df=pd.DataFrame(
                [
                    {
                        "window_id": wid,
                        "instance_id": sample.instance_id,
                        "development_fold": sample.development_fold,
                        "start_s": start,
                        "end_s": end,
                    }
                    for sample in samples
                    for wid, start, end in zip(sample.window_ids, sample.window_starts_s, sample.window_ends_s)
                ]
            ),
        )

    # Inject an outer_fold group into inner teacher fit set -> MUST raise OOFLeakageError!
    leaked_outer_sg = samples[0].split_group_id  # fold 0 group
    with pytest.raises(OOFLeakageError, match="Cross-fold teacher leakage"):
        audit_nested_oof_teacher_predictions(n_df, sa_df, outer_fold=0, teacher_fit_groups_by_inner_fold={1: {leaked_outer_sg}, 2: set()})

    # Flat 1-level distillation rejected when require_nested_teacher_oof=True
    with pytest.raises(OOFLeakageError, match="nested teacher OOF"):
        compare_direct_vs_distilled_student(
            samples,
            samples,
            lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1),
            t_cfg,
            tmp_path / "flat_reject",
            require_nested_teacher_oof=True,
        )

    # Enforce minimum distillation coverage
    win_df = pd.DataFrame([{"window_id": wid, "instance_id": s.instance_id, "start_s": s_s, "end_s": e_s} for s in samples for wid, s_s, e_s in zip(s.window_ids, s.window_starts_s, s.window_ends_s)])
    with pytest.raises(ValueError, match="below required minimum"):
        attach_aligned_teacher_targets_to_student_bags(samples, win_df, n_df.iloc[0:1].copy(), min_coverage_fraction=0.5, enforce_min_coverage=True)

    # Build fold-isolated nested distillation training overrides and run multi-seed comparison
    overrides: dict[int, list[BagTensorSample]] = {}
    for f in (0, 1, 2):
        tr_b = [b for b in samples if b.development_fold != f]
        tr_ids = {b.instance_id for b in tr_b}
        dist_f, _ = attach_aligned_teacher_targets_to_student_bags(tr_b, win_df[win_df["instance_id"].isin(tr_ids)], n_df[n_df["outer_fold"] == f], min_coverage_fraction=0.9)
        overrides[f] = dist_f
    comp = compare_direct_vs_distilled_student(
        samples,
        None,
        lambda: build_dscnn_student(n_mels=16, width=8, num_blocks=1),
        t_cfg,
        tmp_path / "nested_cmp",
        kd_weight=0.5,
        kd_temperature=2.0,
        train_samples_override_by_fold=overrides,
        require_nested_teacher_oof=True,
        seeds=[11, 22],
    )
    assert comp["nested_teacher_oof_used"] is True and comp["n_seeds"] == 2
    assert (tmp_path / "nested_cmp" / "direct" / "multi_seed_summary.json").exists()

    # Teacher freeze gate verifies status, release, and selection_policy_sha256
    frz_p = tmp_path / "incomplete_teacher_freeze.json"
    with pytest.raises(OOFLeakageError, match="missing"):
        verify_teacher_freeze_artifact(frz_p, "rel_n", "e" * 64, "1.4", "sel_sha")
    frz_p.write_text(json.dumps({"status": "teacher_selected", "selected_teacher": {"experiment_id": "nt"}, "dataset_release_id": "rel_n", "dataset_manifest_sha256": "e" * 64, "dataset_schema_version": "1.4", "selection_policy_sha256": "sel_sha"}), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="missing or inconsistent architecture/config provenance"):
        verify_teacher_freeze_artifact(frz_p, "rel_n", "e" * 64, "1.4", "sel_sha")
    with pytest.raises(OOFLeakageError, match="selection_policy_sha256 mismatch"):
        verify_teacher_freeze_artifact(teacher_freeze, "rel_n", "e" * 64, "1.4", "other_sha")

    # Inflated n_seeds without seed_summaries rejected by select_research_teacher
    sel_pol = SelectionPolicy(
        metadata=PolicyMetadata(version="1", owner_approved=True, approved_by="o", approval_date="2026-12-21", source_release_id="r", rationale="ok"),
        development_protocol="option_a_five_fold_combined_train_validation",
        shortcut_gate=ShortcutGateConfig(practical_delta_macro_ap=0.05, require_paired_ci_lower_bound_above_margin=True),
        minimum_support=MinimumSupportConfig(per_target_per_fold_positive_groups=1, per_target_per_fold_negative_groups=1, per_target_per_cohort_both_classes=1),
        finalist_seeds=2,
        threshold_method="max_f1",
        calibration_method="none",
        tie_breaking_rules=["smaller_model"],
    )
    sr_bad = select_research_teacher([{"experiment_id": "fake_multi", "macro_average_precision": 0.9, "n_seeds": 2, "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.2}}], sel_pol, tmp_path / "t_fake_ms")
    assert sr_bad["status"] == "no_qualified_teacher"
    assert "unverified_multi_seed_count_missing_seed_summaries" in sr_bad["candidates"][0]["disqualification_reasons"]


def test_baseline_oof_validation_resume_hash_nested_thresholds_and_wave_aug(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from biocase_training.audio.features import FeatureConfig, extract_features
    from biocase_training.evaluation.metrics import compute_nested_oof_threshold_metrics
    from biocase_training.training.mil_runner import (
        AugmentationConfig,
        build_baseline_oof_audit,
        _collate_bags,
        train_single_fold_mil,
        validate_baseline_oof_against_eval,
    )

    # 1. Baseline OOF strict validation (coverage, duplicates, range, locked_test, audit hash)
    records = []
    baseline_records = []
    for iid, group, fold, label, probability in (
        ("i1", "sg1", 0, 1, 0.8),
        ("i2", "sg2", 1, 0, 0.2),
    ):
        for target in DEFAULT_TARGETS:
            records.append((iid, target, group, fold, "train", label, probability))
            baseline_records.append((iid, target, group, fold, "train", label, 0.6 if label else 0.4))
    columns = ["instance_id", "target_id", "split_group_id", "development_fold", "split_role", "y", "prob"]
    eval_df = pd.DataFrame(records, columns=columns)
    base_ok = pd.DataFrame(baseline_records, columns=columns)
    audit = build_baseline_oof_audit(
        base_ok,
        baseline_id="synthetic_baseline",
        baseline_config={"features": ["synthetic"]},
        dataset_release_id="rel_test",
        dataset_manifest_sha256="b" * 64,
        dataset_schema_version="1.4",
        policy_versions_and_hashes={"selection_policy": "a" * 64},
    )
    baseline_expectations = {
        "expected_dataset_release_id": "rel_test",
        "expected_dataset_schema_version": "1.4",
        "expected_policy_hashes": {"selection_policy": "a" * 64},
    }
    assert len(
        validate_baseline_oof_against_eval(
            eval_df,
            base_ok,
            audit,
            "b" * 64,
            **baseline_expectations,
        )
    ) == len(records)
    base_missing = base_ok.iloc[1:].copy()
    audit_missing = build_baseline_oof_audit(
        base_missing,
        baseline_id="synthetic_baseline",
        baseline_config={"features": ["synthetic"]},
        dataset_release_id="rel_test",
        dataset_manifest_sha256="b" * 64,
        dataset_schema_version="1.4",
        policy_versions_and_hashes={"selection_policy": "a" * 64},
    )
    with pytest.raises(ValueError, match="exact instance/target coverage mismatch"):
        validate_baseline_oof_against_eval(eval_df, base_missing, audit_missing, "b" * 64, **baseline_expectations)
    with pytest.raises(ValueError, match="duplicate"):
        validate_baseline_oof_against_eval(
            eval_df,
            pd.concat([base_ok, base_ok.iloc[:1]], ignore_index=True),
            audit,
            "b" * 64,
            **baseline_expectations,
        )
    with pytest.raises(ValueError, match="outside"):
        validate_baseline_oof_against_eval(
            eval_df,
            base_ok.assign(prob=[1.5] + base_ok["prob"].tolist()[1:]),
            audit,
            "b" * 64,
            **baseline_expectations,
        )
    with pytest.raises(LockedTestGuardError):
        validate_baseline_oof_against_eval(
            eval_df,
            base_ok.assign(split_role=["locked_test"] + ["train"] * (len(base_ok) - 1)),
            audit,
            "b" * 64,
            **baseline_expectations,
        )
    with pytest.raises(ValueError, match="dataset_manifest_sha256 mismatch"):
        validate_baseline_oof_against_eval(eval_df, base_ok, audit, "old", **baseline_expectations)

    # 2. Resume refuses changed preprocessing/policy/hyperparams (resume_config_hash)
    samples = _make_synthetic_bags(n_per_fold=6, feat_shape=(2, 16, 16), seed=5)
    tr = [s for s in samples if s.development_fold == 1]
    va = [s for s in samples if s.development_fold == 0]
    ckpt_out = tmp_path / "resume_cfg"
    cfg_a = MILTrainConfig(experiment_id="rc", epochs=1, batch_size_bags=3, preprocessing_config={"n_mels": 16}, bootstrap_replicates=10)
    cfg_b = MILTrainConfig(experiment_id="rc", epochs=2, batch_size_bags=3, preprocessing_config={"n_mels": 32}, bootstrap_replicates=10)
    train_single_fold_mil(tr, va, lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8), cfg_a, ckpt_out, held_out_fold=0, resume=False)
    with pytest.raises(AssertionError, match="resume_config_hash mismatch"):
        train_single_fold_mil(tr, va, lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8), cfg_b, ckpt_out, held_out_fold=0, resume=True)

    # 3. Nested OOF threshold evaluation reports nested_out_of_fold
    tdf = pd.DataFrame(
        [(f"x{i}", f"g{i}", i % 3, "train", 1 if i % 2 == 0 else 0, 0.85 if i % 2 == 0 else 0.15, 5.0) for i in range(18)],
        columns=["instance_id", "split_group_id", "development_fold", "split_role", "y", "prob", "decoded_duration_s"],
    )
    nm = compute_nested_oof_threshold_metrics(tdf, method="youden_j")
    assert nm["threshold_eval_mode"] == "nested_out_of_fold"
    assert set(nm["nested_oof_thresholds_by_fold"].keys()) == {"0", "1", "2"}
    altered_fold_zero = tdf.copy()
    altered_fold_zero.loc[altered_fold_zero["development_fold"] == 0, "prob"] = 0.99
    nm_altered = compute_nested_oof_threshold_metrics(altered_fold_zero, method="youden_j")
    assert nm_altered["nested_oof_thresholds_by_fold"]["0"] == nm["nested_oof_thresholds_by_fold"]["0"]

    # 4. Waveform augmentation wired in _collate_bags (gain + time shift + SpecAugment)
    fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=16000, n_fft=512, win_length=512, hop_length=160, n_mels=16, f_max_hz=7500.0)
    wave = (0.2 * np.sin(2 * np.pi * 1000 * np.arange(8000) / 16000)).astype(np.float32)
    raw_w = np.stack([wave, wave], axis=0)
    clean_f = np.stack([extract_features(wave, fcfg), extract_features(wave, fcfg)], axis=0)
    ws = BagTensorSample(**{**samples[0].__dict__, "features": clean_f, "raw_windows": raw_w, "sample_rate_hz": 16000, "feature_cfg_for_aug": fcfg})
    aug_cfg = AugmentationConfig(gain_db_range=(-6.0, 6.0), max_time_shift_ms=50.0, spec_augment_enabled=True, max_freq_mask=3, max_time_mask=5)
    col_clean = _collate_bags([ws], apply_spec_aug=False, rng_seed=42, aug_cfg=None)
    col_aug1 = _collate_bags([ws], apply_spec_aug=False, rng_seed=42, aug_cfg=aug_cfg)
    col_aug2 = _collate_bags([ws], apply_spec_aug=False, rng_seed=42, aug_cfg=aug_cfg)
    assert not np.allclose(col_clean["x"].numpy(), col_aug1["x"].numpy())
    assert np.allclose(col_aug1["x"].numpy(), col_aug2["x"].numpy())

    # synthetic_mixing_enabled=True fails closed
    with pytest.raises(PolicyBlockedError, match="synthetic_mixing_enabled"):
        train_single_fold_mil(tr, va, lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8), MILTrainConfig(epochs=1, augmentation_config=AugmentationConfig(synthetic_mixing_enabled=True)), tmp_path / "synmix_block", held_out_fold=0)


def test_distillation_config_disabled_and_invalid_settings_fail_closed() -> None:
    import click

    from biocase_training.cli import _validate_distillation_config

    default_config = yaml.safe_load(
        Path("configs/training/distillation.yaml").read_text(encoding="utf-8")
    )
    with pytest.raises(click.ClickException, match="Knowledge distillation is disabled"):
        _validate_distillation_config(default_config)
    enabled = {
        "enabled": True,
        "alignment_method": "overlap_weighted_mean",
        "min_overlap_fraction": 0.5,
        "min_coverage_fraction": 0.5,
        "temperature": 2.0,
        "kd_weight": 0.5,
        "require_oof_audit_pass": True,
        "exclude_locked_test_from_targets": True,
    }
    assert _validate_distillation_config(enabled)["enabled"] is True
    with pytest.raises(click.ClickException, match="Unsupported distillation config key"):
        _validate_distillation_config({**enabled, "ignored_setting": True})
    with pytest.raises(click.ClickException, match="min_coverage_fraction"):
        _validate_distillation_config({**enabled, "min_coverage_fraction": 0.0})
