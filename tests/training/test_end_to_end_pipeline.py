"""End-to-end integration tests for Phases 0-10 and all corrective review fixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biocase_training.evaluation.locked_test import run_one_shot_locked_test_evaluation
from biocase_training.evaluation.metrics import FinalLockedTestPermit, LockedTestGuardError
from biocase_training.export.deployment import HardwareDecisionSpec, export_and_measure_student
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    BootstrapConfig,
    CrossTargetExperimentPolicy,
    MinimumSupportConfig,
    PolicyBlockedError,
    PolicyMetadata,
    SelectionPolicy,
    ShortcutGateConfig,
    load_cross_target_policy,
)
from biocase_training.models.interfaces import ModelContractError, ModelRegistryEntry, verify_local_checkpoint_file
from biocase_training.models.optional_transformer.adapter import OptionalTransformerGate
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.registry.run_registry import sha256_file
from biocase_training.release.reader import DatasetV1Reader
from biocase_training.shortcuts.baselines import build_phase_1_5_data_adequacy_report
from biocase_training.training.encoder_benchmark import run_frozen_encoder_benchmark
from biocase_training.training.mil_runner import BagTensorSample, MILTrainConfig, run_mil_cross_validation
from biocase_training.training.teacher_pipeline import (
    attach_aligned_teacher_targets_to_student_bags,
    compare_direct_vs_distilled_student,
    package_and_audit_oof_teacher_predictions,
    select_research_teacher,
)
from biocase_training.training.trainer import verify_all_training_gates
from tests.training.test_release_and_manifests import _make_synthetic_release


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


def test_e2e_mil_cv_resume_teacher_oof_distill_export_and_locked_test(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    samples = _make_synthetic_bags(n_per_fold=8, feat_shape=(2, 16, 16))
    base_oof = pd.DataFrame(
        [
            (s.instance_id, t, 0.5)
            for s in samples
            for t in DEFAULT_TARGETS
        ],
        columns=["instance_id", "target_id", "prob"],
    )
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
        baseline_oof_df=base_oof,
        practical_delta_macro_ap=0.05,
    )
    assert res["macro_average_precision"] is not None
    assert "overlap_sensitivity" in res and "cohort_metrics" in res
    assert res["fold_summaries"][0]["pooling_diagnostics"].get("mean_normalized_attention_entropy") is not None

    # Safe resume run re-loads checkpoints without error
    res_r = run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="attention"),
        MILTrainConfig(experiment_id="e2e_crnn", pooling_mode="attention", epochs=3, batch_size_bags=4, bootstrap_replicates=40),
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

    sel_ok = select_research_teacher(
        [
            {"experiment_id": "good", "macro_average_precision": 0.9, "n_seeds": 1, "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.12, "delta_macro_ap_mean": 0.20}},
        ],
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
        [{"window_id": f"{s.instance_id}_w{i}", "instance_id": s.instance_id, "start_s": float(i), "end_s": float(i + 1)} for s in samples for i in range(2)]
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
    rep = export_and_measure_student(stu, torch.randn(1, 2, 16, 16), spec, tmp_path / "export", warmup_runs=1, timed_runs=2)
    assert rep["quant_int8_size_kb"] > 0 and "quantization_drift" in rep

    # Phase 10: One-shot locked-test evaluation + lockfile enforcement
    rel = _make_synthetic_release(tmp_path / "rel_lt")
    reader = DatasetV1Reader(rel)
    from biocase_training.data.manifests import build_recording_target_manifest

    mf = build_recording_target_manifest(reader)
    cs_df = reader.read_table("facts/cross_split_candidates.parquet")
    preds_lt = pd.DataFrame([("inst_lt", "red_billed_quelea", 0.9)], columns=["instance_id", "target_id", "prob"])
    permit = FinalLockedTestPermit(
        code_fingerprint="fp",
        model_checkpoint_sha256="ck",
        preprocessing_fingerprint="pp",
        label_policy_sha256="lp",
        selection_policy_sha256="sp",
        thresholds_by_target={"red_billed_quelea": 0.5},
        preregistered_at_utc="2026-12-20T00:00:00Z",
        owner_confirmed_one_shot=True,
    )
    lt_res = run_one_shot_locked_test_evaluation(permit, preds_lt, mf, cs_df, tmp_path / "lt_out", bootstrap_replicates=20)
    assert "full_and_candidate_overlap_sensitivity" in lt_res
    with pytest.raises(LockedTestGuardError, match="ALREADY executed"):
        run_one_shot_locked_test_evaluation(permit, preds_lt, mf, cs_df, tmp_path / "lt_out", bootstrap_replicates=20)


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
    for f in (0, 1):
        for i in range(6):
            iid = f"e{f}_{i}"
            is_pos = i % 2 == 0
            wins[iid] = np.full((2, 16000), 0.5 if is_pos else -0.5, dtype=np.float32)
            shas[iid] = f"sha_{iid}"
            for t in DEFAULT_TARGETS:
                rows.append((iid, f"sg_{iid}", f"hg_{iid}", f"sc_{iid}", "train", f, "permitted", "xeno-canto", t, "1" if is_pos else "0", "1" if is_pos else "0", not is_pos, 4.0, False))
    mf = pd.DataFrame(rows, columns=["instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold", "formal_use_status", "source_cohort", "target_id", "target_state", "bag_state", "clean_negative_eligible", "decoded_duration_s", "possible_overlap_cross_split"])

    # Track D gate MUST block optional transformer (both omitted and incomplete gate)
    with pytest.raises(ModelContractError, match="requires OptionalTransformerGate"):
        run_frozen_encoder_benchmark(_MockAdapter("optional_transformer"), wins, shas, mf, tmp_path / "cache", tmp_path / "opt", epochs=1, bootstrap_replicates=20)
    with pytest.raises(ModelContractError, match="Track D optional transformer gate blocked"):
        run_frozen_encoder_benchmark(
            _MockAdapter("optional_transformer"),
            wins,
            shas,
            mf,
            tmp_path / "cache",
            tmp_path / "opt",
            epochs=1,
            bootstrap_replicates=20,
            optional_transformer_gate=OptionalTransformerGate(),
        )

    res = run_frozen_encoder_benchmark(_MockAdapter("pretrained_reference"), wins, shas, mf, tmp_path / "cache", tmp_path / "enc", epochs=1, bootstrap_replicates=20, pooling_mode="linear_mean_pool")
    assert res["zero_shot_native_summary"]["is_zero_shot_native"] is True
    assert res["zero_shot_native_summary"]["macro_average_precision"] == 1.0
    assert res["fitted_head_cv_summary"]["macro_average_precision"] is not None
