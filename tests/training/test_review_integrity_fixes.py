"""Regression tests for the four BioCASE review integrity fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
import yaml
from click.testing import CliRunner

import biocase_training.evaluation.locked_test as locked_test_mod
from biocase_training.audio.features import FeatureConfig
from biocase_training.cli import main
from biocase_training.distillation.oof_align import (
    OOFLeakageError,
    audit_nested_oof_teacher_predictions,
)
from biocase_training.evaluation.metrics import (
    FinalLockedTestPermit,
    compute_nested_oof_threshold_metrics,
    select_oof_threshold,
)
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    MinimumSupportConfig,
    PolicyMetadata,
    SelectionPolicy,
    ShortcutGateConfig,
    ShortcutPolicy,
    TrainingLabelPolicy,
    NegativeLabelRule,
    PositiveLabelRule,
)
from biocase_training.models.interfaces import (
    ModelContractError,
    ModelRegistryEntry,
    reconstruct_model_from_verified_checkpoint,
    validate_model_config_for_architecture,
)
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.registry.run_registry import (
    get_training_code_fingerprint,
    sha256_file,
    sha256_json,
)
from biocase_training.release.reader import DatasetV1Reader
from biocase_training.training.encoder_benchmark import run_frozen_encoder_benchmark
from biocase_training.training.mil_runner import (
    BagTensorSample,
    MILTrainConfig,
    build_baseline_oof_audit,
    run_mil_cross_validation,
)
from biocase_training.training.teacher_pipeline import (
    compute_oof_fold_rows_sha256,
    generate_nested_teacher_oof_for_distillation,
    select_research_teacher,
    verify_nested_teacher_oof_artifact,
)
from tests.training.test_end_to_end_pipeline import _write_locked_policy_set


def _make_approved_label_policy(release_id: str = "rel_test") -> TrainingLabelPolicy:
    return TrainingLabelPolicy(
        metadata=PolicyMetadata(
            version="1.0",
            owner_approved=True,
            approved_by="owner",
            approval_date="2026-12-21",
            source_release_id=release_id,
            rationale="regression test policy",
        ),
        allowed_formal_use_statuses=["permitted"],
        allowed_development_roles=["train", "validation"],
        positives=PositiveLabelRule(
            allowed_label_origins=["folder_and_source_metadata"],
            allowed_label_strengths=["weak"],
            required_release_loss_mask=1,
            exclude_label_conflicts=True,
        ),
        negatives=NegativeLabelRule(
            allowed_negative_strata=["environment_clean", "other_bird_clean"],
            require_clean_negative_eligible=True,
            require_contamination_screen_complete=True,
            authorize_downstream_training_mask_override=True,
        ),
        per_target_loss_weights={t: 1.0 for t in DEFAULT_TARGETS},
        balancing_strategy="none",
        incomplete_screen_policy="exclude",
        cross_split_overlap_policy="flag_and_sensitivity",
        pretrained_exposure_policy="disclose",
        unknown_provenance_policy="exclude",
    )


def _make_runnable_synthetic_release(root: Path) -> Path:
    """Create a minimal Dataset v1 release with real 16kHz canonical WAVs and balanced 2-fold dev data."""
    for sub in ("release", "policy", "facts", "derived", "canonical_audio/32k", "canonical_audio/16k"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    dev_specs: list[tuple[str, str, int, int]] = []
    for fold in (0, 1):
        for i in range(4):
            is_pos = i % 2 == 0
            dev_specs.append((f"dev_f{fold}_{i}", "train" if fold == 0 else "validation", fold, 1 if is_pos else 0))
    all_specs = dev_specs + [("inst_lt", "locked_test", -1, 1)]

    sa_rows = []
    sg_rows = []
    tl_rows = []
    ns_rows = []
    mc_rows = []
    sm_rows = []
    am_rows = []
    dr_rows = []
    sh_rows = []
    ms_rows = []
    sf_rows = []
    can_rows = []
    we_rows = []
    ewi_rows = []
    wtl_rows = []
    swl_rows = []
    aug_rows = []

    sr16 = 16000
    t_axis = np.arange(sr16 * 3, dtype=np.float32) / float(sr16)
    for idx, (iid, role, fold, y_val) in enumerate(all_specs):
        sg_id = f"sg_{iid}"
        hg_id = f"hg_{iid}"
        sc_id = f"sc_{iid}"
        sa_rows.append((iid, hg_id, sc_id, sg_id, role, fold, "permitted", False))
        sg_rows.append((sg_id, 1, True, True, False, False))

        # Write real deterministic 3s WAV at 16 kHz
        freq = 2200.0 if y_val == 1 else 600.0
        wave = (0.25 * np.sin(2.0 * np.pi * freq * t_axis)).astype(np.float32)
        wav16_rel = f"canonical_audio/16k/{iid}.wav"
        wav16_p = root / wav16_rel
        sf.write(str(wav16_p), wave, sr16, subtype="PCM_16")
        sha16 = sha256_file(wav16_p)
        can_rows.append((f"d_{iid}_16", iid, 16000, wav16_rel, 3.0, sha16, "ok"))

        for t in DEFAULT_TARGETS:
            st = "1" if y_val == 1 else "0"
            lm = 1 if y_val == 1 else 0
            wne = y_val == 0
            strat = "target_positive" if y_val == 1 else "environment_clean"
            cneg = y_val == 0
            tl_rows.append((f"tl_{iid}_{t}", iid, t, st, "recording", "folder_and_source_metadata", "weak", lm, wne, "weak_recording_label", "ev1"))
            ns_rows.append((f"ns_{iid}_{t}", iid, t, hg_id, role, "permitted", "target_bird" if y_val else "environment", st, wne, True, False, False, strat, cneg, 3.0, 3.0, "ok"))
            mc_rows.append((iid, t, st, "ok", "possible_public_training_archive_overlap", 0.1, "single_model_birdnet_only", False))

        sm_rows.append((iid, f"rec_{iid}", "red_billed_quelea" if y_val else "background", "xeno-canto", "xeno-canto", "xc", "", False, "permitted"))
        am_rows.append((iid, 3.0, 16000, 1, "pcm_s16le", "wav"))
        dr_rows.append((iid, "ok", True, "ok", False))
        sh_rows.append((iid, 0.0, 0.01, 6000.0, -20.0, -40.0, 20.0))
        ms_rows.append((iid, "BirdNET-Analyzer", "possible_public_training_archive_overlap", "ok"))
        sf_rows.append((iid, sg_id, role, "permitted", "xeno-canto", "xeno-canto", "wav", "pcm_s16le", 16000, 1, 3.0, True))
        we_rows.append((iid, role, "permitted", 1.5, False, 3.0, True, 2, True))
        for w_i, (s_s, e_s) in enumerate(((0.0, 1.5), (1.5, 3.0))):
            wid = f"{iid}_w{w_i}"
            ewi_rows.append((wid, iid, sg_id, hg_id, sc_id, role, fold, "permitted", False, 1.5, s_s, e_s, False, False, "", wav16_rel))
        wtl_rows.append((f"wtl_{iid}", f"{iid}_w0", iid, "window", "red_billed_quelea", "unknown", "1" if y_val else "0", 0, "unlocalized"))
        swl_rows.append((f"swl_{iid}", f"{iid}_w0", iid, "red_billed_quelea", role, "permitted", "unknown", 0, "possible_public_training_archive_overlap", False, False))
        if role in {"train", "validation"} and idx < 4:
            aug_rows.append((iid, hg_id, sg_id, role, "permitted", "foreground_target" if y_val else "background_environment_clean", "red_billed_quelea" if y_val else "non_target", "unverified"))

    tables = {
        "policy/target_labels.parquet": pd.DataFrame(tl_rows, columns=["target_label_id", "entity_id", "target_id", "state", "label_scope", "label_origin", "label_strength", "loss_mask", "weak_negative_eligible", "eval_label_basis", "evidence_ids"]),
        "policy/split_assignments.parquet": pd.DataFrame(sa_rows, columns=["instance_id", "hard_group_id", "session_cluster_id", "split_group_id", "split_role", "development_fold", "formal_use_status", "possible_overlap_cross_split"]),
        "policy/split_groups.parquet": pd.DataFrame(sg_rows, columns=["split_group_id", "member_count", "split_eligible", "all_members_permitted", "has_cross_class_conflict", "oversized_component_flag"]),
        "policy/negative_strata.parquet": pd.DataFrame(ns_rows, columns=["negative_record_id", "instance_id", "target_id", "hard_group_id", "split_role", "formal_use_status", "taxonomy_supergroup", "bag_state", "weak_negative_eligible", "contamination_screen_complete", "contamination_flagged_for_target", "contamination_flagged_any_target", "negative_stratum", "clean_negative_eligible", "decoded_duration_s", "hard_group_rep_duration_s", "exclusion_reason"]),
        "policy/window_eligibility.parquet": pd.DataFrame(we_rows, columns=["instance_id", "split_role", "formal_use_status", "window_length_s", "is_teacher_only_view", "canonical_32k_duration_s", "is_eligible", "student_window_count", "common_eligible_all_student_lengths"]),
        "policy/evaluation_window_index.parquet": pd.DataFrame(ewi_rows, columns=["window_id", "instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold", "formal_use_status", "possible_overlap_cross_split", "window_length_s", "start_s", "end_s", "is_padded", "is_teacher_only_view", "canonical_32k_path", "canonical_16k_path"]),
        "policy/window_target_labels.parquet": pd.DataFrame(wtl_rows, columns=["target_label_id", "entity_id", "instance_id", "label_scope", "target_id", "state", "bag_state", "loss_mask", "eval_label_basis"]),
        "policy/silver_window_labels.parquet": pd.DataFrame(swl_rows, columns=["silver_label_id", "window_id", "instance_id", "target_id", "split_role", "formal_use_status", "silver_state", "silver_loss_mask", "birdnet_exposure", "is_verified_ground_truth", "may_use_for_natural_window_eval"]),
        "derived/augmentation_pool_manifest.parquet": pd.DataFrame(aug_rows, columns=["instance_id", "hard_group_id", "split_group_id", "split_role", "formal_use_status", "pool_role", "target_id", "foreground_purity"]),
        "facts/canonical_audio_manifest.parquet": pd.DataFrame(can_rows, columns=["derivative_id", "instance_id", "target_sample_rate_hz", "relative_path", "duration_s", "file_sha256", "status"]),
        "facts/group_links.parquet": pd.DataFrame(columns=["link_id", "left_instance_id", "right_instance_id", "relation_type", "method", "score"]),
        "facts/cross_split_candidates.parquet": pd.DataFrame(columns=["link_id", "left_instance_id", "right_instance_id", "left_split_role", "right_split_role", "candidate_type", "score"]),
        "facts/source_metadata.parquet": pd.DataFrame(sm_rows, columns=["instance_id", "recording_id", "folder_category", "source_site", "source_dataset", "raw_source_tag", "also_species", "provenance_conflict_flag", "formal_use_status"]),
        "facts/model_concordance.parquet": pd.DataFrame(mc_rows, columns=["instance_id", "target_id", "weak_bag_state", "birdnet_screen_status", "birdnet_exposure", "birdnet_max_confidence", "concordance_state", "contamination_candidate"]),
        "facts/model_screen_summary.parquet": pd.DataFrame(ms_rows, columns=["instance_id", "model_name", "model_exposure", "screen_status"]),
        "facts/shortcut_features.parquet": pd.DataFrame(sf_rows, columns=["instance_id", "split_group_id", "split_role", "formal_use_status", "source_site", "source_dataset", "container_format", "codec_name", "native_sample_rate_hz", "channels", "decoded_duration_s", "low_activity_probe_available"]),
        "facts/audio_measurements.parquet": pd.DataFrame(am_rows, columns=["instance_id", "decoded_duration_s", "native_sample_rate_hz", "channels", "codec_name", "container_format"]),
        "facts/decode_results.parquet": pd.DataFrame(dr_rows, columns=["instance_id", "decode_status", "model_eligible", "truncation_status", "truncation_suspected"]),
        "facts/signal_health.parquet": pd.DataFrame(sh_rows, columns=["instance_id", "clipping_fraction", "near_silence_fraction", "effective_bandwidth_hz", "rms_dbfs", "noise_floor_dbfs", "dynamic_range_db"]),
    }
    artifacts_sha: dict[str, str] = {}
    for rel, df in tables.items():
        p = root / rel
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p)
        artifacts_sha[rel] = sha256_file(p)
    for (_, _, _, rel_p, _, d, _) in can_rows:
        artifacts_sha[rel_p] = d

    for doc in ("release/dataset_card.md", "release/dataset_v1_schema.md", "release/limitations_and_claims.md", "release/final_audit_report.md"):
        p = root / doc
        p.write_text(f"# {doc}\n", encoding="utf-8")
        artifacts_sha[doc] = sha256_file(p)
    val_p = root / "release/release_validation.json"
    val_p.write_text(json.dumps({"overall_passed": True, "gates": {"source_immutability": {"passed": True}}}), encoding="utf-8")
    artifacts_sha["release/release_validation.json"] = sha256_file(val_p)

    sha_lines = [f"{d}  {r}" for r, d in sorted(artifacts_sha.items())]
    (root / "release/checksums.sha256").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (root / "release/release_manifest.json").write_text(
        json.dumps(
            {
                "dataset_version": "1.0.0",
                "schema_version": "1.4",
                "run_id": "syn_run_full",
                "code_fingerprint": "abc",
                "config_hash": "cfg",
                "files_signature": "fs",
                "overall_passed": True,
                "artifacts_sha256": artifacts_sha,
            }
        ),
        encoding="utf-8",
    )
    return root


def _write_test_policies(policy_dir: Path, release_id: str, schema_version: str = "1.4", margin: float = -1.0) -> dict[str, str]:
    lp_p = policy_dir / "_lp.yaml"
    sp_p = policy_dir / "_sp.yaml"
    policy_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": "1.0",
        "owner_approved": True,
        "approved_by": "owner",
        "approval_date": "2026-12-21",
        "source_release_id": release_id,
        "dataset_schema_version": schema_version,
        "rationale": "regression test",
    }
    lp_p.write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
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
    sp_p.write_text(
        yaml.safe_dump(
            {
                "metadata": meta,
                "development_protocol": "option_a_five_fold_combined_train_validation",
                "shortcut_gate": {"practical_delta_macro_ap": margin, "require_paired_ci_lower_bound_above_margin": True},
                "minimum_support": {"per_target_per_fold_positive_groups": 1, "per_target_per_fold_negative_groups": 1, "per_target_per_cohort_both_classes": 1},
                "finalist_seeds": 1,
                "threshold_method": "max_f1",
                "calibration_method": "none",
                "tie_breaking_rules": ["smaller_model"],
            }
        ),
        encoding="utf-8",
    )

    class _Info:
        schema_version = "1.4"

    _write_locked_policy_set(policy_dir, _Info(), lp_p, sp_p)
    lp_p.unlink()
    sp_p.unlink()
    from biocase_training.training.trainer import verify_all_training_gates

    return verify_all_training_gates(policy_dir, expected_release_id=release_id, expected_schema_version=schema_version)


def test_nested_oof_verifies_actual_inner_checkpoints_and_reconstructs_groups(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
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
                    features=rng.normal(loc=1.0 if is_pos else -1.0, scale=0.3, size=(2, 16, 16)).astype(np.float32),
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
    win_df = pd.DataFrame(
        [
            {"window_id": wid, "instance_id": s.instance_id, "development_fold": s.development_fold, "start_s": st, "end_s": en}
            for s in samples
            for wid, st, en in zip(s.window_ids, s.window_starts_s, s.window_ends_s)
        ]
    )
    t_cfg = MILTrainConfig(
        experiment_id="nt_reg",
        epochs=1,
        batch_size_bags=4,
        bootstrap_replicates=10,
        dataset_release_id="rel_reg",
        dataset_manifest_sha256="e" * 64,
        dataset_schema_version="1.4",
        split_fold_protocol="option_a_five_fold_combined_train_validation",
        policy_versions_and_hashes={"selection_policy": "a" * 64},
        preprocessing_config={"feature_type": "synthetic"},
        model_config={"architecture": "task_trained_mil", "pooling_mode": "mean"},
    )
    freeze_ckpt = tmp_path / "freeze_teacher.pt"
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
        freeze_ckpt,
    )
    ck_hashes = {"fold_0": sha256_file(freeze_ckpt)}
    freeze_p = tmp_path / "teacher_freeze.json"
    freeze_p.write_text(
        json.dumps(
            {
                "status": "teacher_selected",
                "dataset_release_id": t_cfg.dataset_release_id,
                "dataset_manifest_sha256": t_cfg.dataset_manifest_sha256,
                "dataset_schema_version": t_cfg.dataset_schema_version,
                "selection_policy_sha256": "a" * 64,
                "selected_teacher": {
                    "experiment_id": "t_reg",
                    "model_family": t_cfg.model_family,
                    "architecture": "task_trained_mil",
                    "model_config": t_cfg.model_config,
                    "model_config_sha256": sha256_json(t_cfg.model_config),
                    "checkpoint_hashes": ck_hashes,
                    "checkpoint_identity_sha256": sha256_json(ck_hashes),
                    "checkpoint_artifacts": {"fold_0": {"path": str(freeze_ckpt), "sha256": ck_hashes["fold_0"]}},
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

    out_dir = tmp_path / "nested_out"
    res = generate_nested_teacher_oof_for_distillation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        t_cfg,
        teacher_freeze_path=freeze_p,
        split_assignments_df=sa_df,
        output_dir=out_dir,
    )
    parquet_p = Path(res["nested_oof_teacher_path"])
    audit_p = out_dir / "nested_oof_teacher_audit.json"
    audit_data = json.loads(audit_p.read_text(encoding="utf-8"))
    assert "fitted_head_checkpoints_by_outer_inner" in audit_data

    # Non-default index & absent formal_use_status must still succeed without index misalignment
    sa_reindexed = sa_df.drop(columns=["formal_use_status"]).copy()
    sa_reindexed.index = np.arange(100, 100 + len(sa_reindexed))
    verify_nested_teacher_oof_artifact(
        parquet_p,
        audit_p,
        sa_reindexed,
        expected_dataset_manifest_sha256="e" * 64,
        expected_dataset_release_id="rel_reg",
        expected_dataset_schema_version="1.4",
        expected_window_df=win_df,
        expected_policy_hashes=t_cfg.policy_versions_and_hashes,
        expected_teacher_freeze_sha256=sha256_file(freeze_p),
    )

    # 1. Incomplete expected_window_df hiding missing coverage MUST fail
    with pytest.raises(OOFLeakageError, match="window index instance coverage"):
        verify_nested_teacher_oof_artifact(parquet_p, audit_p, sa_df, expected_window_df=win_df.iloc[2:].copy())

    # 2. Missing fitted_head_checkpoints_by_outer_inner in audit MUST fail
    no_ckpt_audit = {k: v for k, v in audit_data.items() if k != "fitted_head_checkpoints_by_outer_inner"}
    no_ckpt_audit_p = tmp_path / "no_ckpt_audit.json"
    no_ckpt_audit_p.write_text(json.dumps(no_ckpt_audit), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="fitted_head_checkpoints_by_outer_inner"):
        verify_nested_teacher_oof_artifact(parquet_p, no_ckpt_audit_p, sa_df, expected_window_df=win_df)

    # 3. Non-hex SHA-256 in parquet rejected by audit_nested_oof_teacher_predictions
    bad_hex_df = pd.read_parquet(parquet_p).copy()
    bad_hex_df["fitted_head_sha256"] = "z" * 64
    with pytest.raises(OOFLeakageError, match="valid SHA-256"):
        audit_nested_oof_teacher_predictions(
            bad_hex_df,
            sa_df,
            outer_fold=0,
            teacher_fit_groups_by_inner_fold={
                1: set(audit_data["fit_groups_by_outer_inner"]["0"]["1"]),
                2: set(audit_data["fit_groups_by_outer_inner"]["0"]["2"]),
            },
        )

    # 4. Tamper actual inner-fold checkpoint file on disk -> SHA-256 mismatch detected
    inner_ckpt_p = Path(audit_data["fitted_head_checkpoints_by_outer_inner"]["0"]["1"]["path"])
    orig_bytes = inner_ckpt_p.read_bytes()
    inner_ckpt_p.write_bytes(orig_bytes + b"tampered")
    with pytest.raises(OOFLeakageError, match="file SHA-256 mismatch"):
        verify_nested_teacher_oof_artifact(parquet_p, audit_p, sa_df, expected_window_df=win_df)

    # 5. Tamper inner-fold checkpoint metadata AND re-sign parquet/audit hashes -> still rejected!
    payload = torch.load(str(out_dir / "outer_0" / "inner_2" / "fold_2" / "checkpoints" / "best_model.pt"), map_location="cpu", weights_only=False)
    payload["metadata"]["outer_val_used_for_selection"] = True
    torch.save(payload, str(inner_ckpt_p))
    new_sha = sha256_file(inner_ckpt_p)
    resigned_df = pd.read_parquet(parquet_p).copy()
    resigned_df.loc[(resigned_df["outer_fold"] == 0) & (resigned_df["inner_fold"] == 1), "fitted_head_sha256"] = new_sha
    resigned_pq = tmp_path / "resigned.parquet"
    resigned_df.to_parquet(resigned_pq, index=False)
    resigned_audit = json.loads(json.dumps(audit_data))
    resigned_audit["nested_oof_teacher_sha256"] = sha256_file(resigned_pq)
    resigned_audit["fitted_head_sha256_by_outer_inner"]["0"]["1"] = new_sha
    resigned_audit["fitted_head_checkpoints_by_outer_inner"]["0"]["1"]["sha256"] = new_sha
    resigned_audit_p = tmp_path / "resigned_audit.json"
    resigned_audit_p.write_text(json.dumps(resigned_audit), encoding="utf-8")
    with pytest.raises(OOFLeakageError, match="group/isolation metadata mismatch"):
        verify_nested_teacher_oof_artifact(resigned_pq, resigned_audit_p, sa_df, expected_window_df=win_df)

    # 6. Delete inner-fold checkpoint file -> missing checkpoint rejected
    inner_ckpt_p.unlink()
    with pytest.raises(OOFLeakageError, match="checkpoint file missing"):
        verify_nested_teacher_oof_artifact(parquet_p, audit_p, sa_df, expected_window_df=win_df)


def test_teacher_selection_oof_binding_and_fabricated_predictions_rejected(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from biocase_training.data.manifests import build_recording_target_manifest

    # Part A: direct select_research_teacher rejects missing/tampered bindings & forged within-cohort pass flag
    sel_pol = SelectionPolicy(
        metadata=PolicyMetadata(version="1", owner_approved=True, approved_by="o", approval_date="2026-12-21", source_release_id="r", rationale="ok"),
        development_protocol="option_a_five_fold_combined_train_validation",
        shortcut_gate=ShortcutGateConfig(practical_delta_macro_ap=0.05, require_paired_ci_lower_bound_above_margin=True),
        minimum_support=MinimumSupportConfig(per_target_per_fold_positive_groups=1, per_target_per_fold_negative_groups=1, per_target_per_cohort_both_classes=1),
        finalist_seeds=1,
        threshold_method="max_f1",
        calibration_method="none",
        tie_breaking_rules=["smaller_model"],
    )
    sc_pol = ShortcutPolicy(
        metadata=PolicyMetadata(version="1", owner_approved=True, approved_by="o", approval_date="2026-12-21", source_release_id="r", rationale="ok"),
        practical_delta_macro_ap=0.05,
        require_within_cohort_check=True,
        disqualifying_outcomes=["shortcut_gate_failed", "within_cohort_shortcut_failed"],
    )
    rng = np.random.default_rng(13)
    bags = [
        BagTensorSample(
            instance_id=f"c_f{f}_{i}",
            split_group_id=f"csg_f{f}_{i}",
            hard_group_id=f"chg_f{f}_{i}",
            session_cluster_id=f"csc_f{f}_{i}",
            split_role="train" if f == 0 else "validation",
            development_fold=f,
            source_cohort="xeno-canto",
            features=rng.normal(loc=1.0 if i % 2 == 0 else -1.0, scale=0.3, size=(2, 16, 16)).astype(np.float32),
            y=np.full(3, 1.0 if i % 2 == 0 else 0.0, dtype=np.float32),
            mask=np.ones(3, dtype=np.float32),
            weights=np.ones(3, dtype=np.float32),
            decoded_duration_s=3.0,
            window_ids=(f"c_f{f}_{i}_w0", f"c_f{f}_{i}_w1"),
            window_starts_s=(0.0, 1.5),
            window_ends_s=(1.5, 3.0),
        )
        for f in (0, 1)
        for i in range(4)
    ]
    mil_out = tmp_path / "sel_mil"
    mil_res = run_mil_cross_validation(
        bags,
        lambda: build_task_trained_crnn_mil(n_mels=16, base_channels=4, rnn_hidden=8, pooling_mode="mean"),
        MILTrainConfig(experiment_id="sel_test", epochs=1, batch_size_bags=4, bootstrap_replicates=20),
        mil_out,
    )
    base_cand: dict[str, Any] = {
        "experiment_id": "cand",
        "model_family": "task_trained_mil",
        "architecture": "crnn_mil",
        "model_config": {"architecture": "crnn_mil", "pooling_mode": "mean"},
        "macro_average_precision": mil_res["macro_average_precision"],
        "n_seeds": 1,
        "folds": list(mil_res["folds"]),
        "checkpoint_hashes": mil_res["checkpoint_hashes"],
        "checkpoint_artifacts": {
            k: {"path": str(mil_out / rel_p), "sha256": mil_res["checkpoint_hashes"][k]}
            for k, rel_p in mil_res["checkpoint_paths"].items()
        },
        "oof_predictions_path": mil_res["oof_predictions_path"],
        "oof_predictions_sha256": mil_res["oof_predictions_sha256"],
        "fold_oof_bindings": mil_res["fold_oof_bindings"],
        "support_summary": mil_res["support_summary"],
        "shortcut_comparison": {"status": "ok", "delta_ci_low": 0.15, "delta_macro_ap_mean": 0.25},
        "within_cohort_shortcut_comparison": {
            "status": "ok",
            "passed": True,
            "paired_comparison": {"status": "ok", "delta_ci_low": 0.10, "delta_macro_ap_mean": 0.20},
        },
    }
    assert select_research_teacher([base_cand], sel_pol, tmp_path / "sr_ok", shortcut_policy=sc_pol)["status"] == "teacher_selected"

    # Missing fold_oof_bindings disqualified
    sr_nobind = select_research_teacher(
        [{**base_cand, "fold_oof_bindings": None}],
        sel_pol,
        tmp_path / "sr_nobind",
        shortcut_policy=sc_pol,
    )
    assert sr_nobind["status"] == "no_qualified_teacher"
    assert any("missing_fold_oof_bindings" in r for r in sr_nobind["candidates"][0]["disqualification_reasons"])

    # Tampered OOF predictions (even with updated file SHA-256) fail binding check
    tampered_oof = pd.read_parquet(mil_res["oof_predictions_path"]).copy()
    tampered_oof.loc[0, "prob"] = 1.0 - float(tampered_oof.loc[0, "prob"])
    tampered_oof_p = tmp_path / "tampered_oof.parquet"
    tampered_oof.to_parquet(tampered_oof_p, index=False)
    sr_bad_oof = select_research_teacher(
        [{**base_cand, "oof_predictions_path": str(tampered_oof_p), "oof_predictions_sha256": sha256_file(tampered_oof_p)}],
        sel_pol,
        tmp_path / "sr_bad_oof",
        shortcut_policy=sc_pol,
    )
    assert sr_bad_oof["status"] == "no_qualified_teacher"
    assert any("fold_oof_rows_sha_mismatch" in r for r in sr_bad_oof["candidates"][0]["disqualification_reasons"])

    # Forged within_cohort passed=True with failing paired_comparison MUST fail
    sr_forged_wc = select_research_teacher(
        [
            {
                **base_cand,
                "within_cohort_shortcut_comparison": {
                    "status": "ok",
                    "passed": True,
                    "paired_comparison": {"status": "ok", "delta_ci_low": -0.02, "delta_macro_ap_mean": 0.01},
                },
            }
        ],
        sel_pol,
        tmp_path / "sr_forged_wc",
        shortcut_policy=sc_pol,
    )
    assert sr_forged_wc["status"] == "no_qualified_teacher"
    assert "within_cohort_shortcut_passed_flag_mismatch" in sr_forged_wc["candidates"][0]["disqualification_reasons"]

    # Part B: CLI select-teacher detects fabricated OOF probabilities even when ALL summary hashes are re-signed!
    rel = _make_runnable_synthetic_release(tmp_path / "rel_sel")
    reader = DatasetV1Reader(rel)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_dir = tmp_path / "sel_policies"
    policy_hashes = _write_test_policies(policy_dir, info.run_id, info.schema_version, margin=0.05)
    manifest_df = build_recording_target_manifest(reader)
    from biocase_training.cli import _load_bag_samples_from_release

    lp = _make_approved_label_policy(info.run_id)
    fcfg = FeatureConfig(feature_type="ei_mfe", sample_rate_hz=16000, n_mels=16, f_max_hz=7500.0)
    pp_cfg = {
        "feature_type": fcfg.feature_type,
        "sample_rate_hz": fcfg.sample_rate_hz,
        "n_mels": fcfg.n_mels,
        "window_length_s": 1.5,
        "fixed_window_count": 2,
        "fingerprint": fcfg.fingerprint(),
    }
    model_cfg = {"architecture": "dscnn_student", "width": 6, "num_blocks": 1, "pooling_mode": "mean", "dropout": 0.1}
    samples, _, _ = _load_bag_samples_from_release(reader, manifest_df, lp, 1.5, 16000, 2, fcfg, tmp_path / "fcache", seed=202604)
    cand_dir = tmp_path / "cli_cand"
    cv_res = run_mil_cross_validation(
        samples,
        lambda: build_dscnn_student(n_mels=16, width=6, num_blocks=1, pooling_mode="mean", dropout=0.1),
        MILTrainConfig(
            experiment_id="cli_stu",
            model_family="dscnn_student",
            pooling_mode="mean",
            epochs=1,
            batch_size_bags=4,
            seed=202604,
            bootstrap_replicates=100,
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            split_fold_protocol="option_a_five_fold_combined_train_validation",
            policy_versions_and_hashes=policy_hashes,
            preprocessing_config=pp_cfg,
            model_config=model_cfg,
        ),
        cand_dir,
    )
    real_oof = pd.read_parquet(cv_res["oof_predictions_path"])
    base_oof = real_oof[["instance_id", "target_id", "split_group_id", "development_fold", "split_role", "y"]].copy()
    base_oof["prob"] = 0.5
    base_oof_p = tmp_path / "base_oof.parquet"
    base_oof.to_parquet(base_oof_p, index=False)
    base_audit = build_baseline_oof_audit(
        base_oof,
        baseline_id="const_0.5",
        baseline_config={"const": 0.5},
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        policy_versions_and_hashes=policy_hashes,
        oof_predictions_sha256=sha256_file(base_oof_p),
    )
    base_audit_p = tmp_path / "base_audit.json"
    base_audit_p.write_text(json.dumps(base_audit), encoding="utf-8")

    from biocase_training.evaluation.metrics import evaluate_shortcut_gate, paired_cluster_bootstrap_delta_ap
    from biocase_training.training.mil_runner import validate_baseline_oof_against_eval
    from sklearn.metrics import average_precision_score

    def _build_cand_summary(oof_df: pd.DataFrame, oof_p: Path, summary_p: Path, ck_hashes: dict[str, str], ck_paths: dict[str, str], bindings: dict[str, Any], *, force_within_passed: bool | None = None) -> None:
        merged = validate_baseline_oof_against_eval(
            oof_df,
            base_oof,
            baseline_audit=base_audit,
            expected_dataset_manifest_sha256=info.manifest_sha256,
            expected_dataset_release_id=info.run_id,
            expected_dataset_schema_version=info.schema_version,
            expected_policy_hashes=policy_hashes,
        )
        sc = paired_cluster_bootstrap_delta_ap(merged, "prob", "base_prob", replicates=100, seed=202604)
        wc = paired_cluster_bootstrap_delta_ap(merged[merged["source_cohort"] == "xeno-canto"], "prob", "base_prob", replicates=100, seed=202604)
        wc_gate = evaluate_shortcut_gate(wc, practical_delta_macro_ap=0.05, require_ci_lower_above_margin=True)
        aps = [float(average_precision_score(oof_df[oof_df["target_id"] == t]["y"], oof_df[oof_df["target_id"] == t]["prob"])) for t in DEFAULT_TARGETS]
        support = {
            "per_target_per_fold": [
                {"target_id": str(t), "development_fold": int(f), "positive_groups": int(g.loc[g["y"] == 1, "split_group_id"].nunique()), "negative_groups": int(g.loc[g["y"] == 0, "split_group_id"].nunique())}
                for (t, f), g in oof_df.groupby(["target_id", "development_fold"], sort=True)
            ],
            "per_target_per_cohort": [
                {"target_id": str(t), "source_cohort": str(c), "positive_groups": int(g.loc[g["y"] == 1, "split_group_id"].nunique()), "negative_groups": int(g.loc[g["y"] == 0, "split_group_id"].nunique())}
                for (t, c), g in oof_df.groupby(["target_id", "source_cohort"], sort=True)
            ],
        }
        payload = {
            "experiment_id": "cli_stu",
            "model_family": "dscnn_student",
            "architecture": "dscnn_student",
            "model_config": model_cfg,
            "preprocessing_config": pp_cfg,
            "policy_versions_and_hashes": policy_hashes,
            "split_fold_protocol": "option_a_five_fold_combined_train_validation",
            "dataset_release_id": info.run_id,
            "dataset_manifest_sha256": info.manifest_sha256,
            "dataset_schema_version": info.schema_version,
            "target_ids": list(DEFAULT_TARGETS),
            "folds": list(cv_res["folds"]),
            "n_seeds": 1,
            "macro_average_precision": round(float(np.mean(aps)), 5),
            "support_summary": support,
            "training_hyperparameters": {"epochs": 1, "bootstrap_replicates": 100, "seed": 202604},
            "shortcut_comparison": sc,
            "within_cohort_shortcut_comparison": {
                **wc_gate,
                "status": wc["status"],
                "passed": bool(wc_gate["passed"]) if force_within_passed is None else bool(force_within_passed),
                "paired_comparison": wc,
            },
            "baseline_oof_path": str(base_oof_p),
            "baseline_oof_sha256": sha256_file(base_oof_p),
            "baseline_audit_path": str(base_audit_p),
            "baseline_audit_sha256": sha256_file(base_audit_p),
            "baseline_audit": base_audit,
            "oof_predictions_path": str(oof_p),
            "oof_predictions_sha256": sha256_file(oof_p),
            "checkpoint_hashes": ck_hashes,
            "checkpoint_paths": ck_paths,
            "fold_oof_bindings": bindings,
        }
        summary_p.write_text(json.dumps(payload), encoding="utf-8")

    runner = CliRunner()
    good_sum = cand_dir / "good_summary.json"
    _build_cand_summary(real_oof, Path(cv_res["oof_predictions_path"]), good_sum, cv_res["checkpoint_hashes"], cv_res["checkpoint_paths"], cv_res["fold_oof_bindings"])
    r_ok = runner.invoke(main, ["select-teacher", "--release-root", str(rel), "--policy-dir", str(policy_dir), "--candidate-summary", str(good_sum), "--output-dir", str(tmp_path / "t_cli_ok")])
    assert r_ok.exit_code == 0, r_ok.output

    # Fabricate perfect OOF probabilities AND re-sign every hash & binding -> MUST still fail forward-pass verification!
    fab_oof = real_oof.copy()
    fab_oof["prob"] = fab_oof["y"].astype(float)
    fab_oof_p = cand_dir / "fab_oof.parquet"
    fab_oof.to_parquet(fab_oof_p, index=False)
    fab_bindings = {
        f"fold_{f}": {
            "fold": int(f),
            "checkpoint_sha256": cv_res["checkpoint_hashes"][f"fold_{f}"],
            "oof_rows_sha256": compute_oof_fold_rows_sha256(fab_oof[fab_oof["development_fold"] == f]),
            "row_count": int((fab_oof["development_fold"] == f).sum()),
        }
        for f in cv_res["folds"]
    }
    fab_sum = cand_dir / "fab_summary.json"
    _build_cand_summary(fab_oof, fab_oof_p, fab_sum, cv_res["checkpoint_hashes"], cv_res["checkpoint_paths"], fab_bindings)
    r_fab = runner.invoke(main, ["select-teacher", "--release-root", str(rel), "--policy-dir", str(policy_dir), "--candidate-summary", str(fab_sum), "--output-dir", str(tmp_path / "t_cli_fab")])
    assert r_fab.exit_code != 0
    assert "prediction mismatch vs verified checkpoint" in r_fab.output

    # Incomplete fold checkpoints rejected
    miss_sum = cand_dir / "miss_summary.json"
    _build_cand_summary(
        real_oof,
        Path(cv_res["oof_predictions_path"]),
        miss_sum,
        {"fold_0": cv_res["checkpoint_hashes"]["fold_0"]},
        {"fold_0": cv_res["checkpoint_paths"]["fold_0"]},
        cv_res["fold_oof_bindings"],
    )
    r_miss = runner.invoke(main, ["select-teacher", "--release-root", str(rel), "--policy-dir", str(policy_dir), "--candidate-summary", str(miss_sum), "--output-dir", str(tmp_path / "t_cli_miss")])
    assert r_miss.exit_code != 0
    assert "checkpoint key coverage mismatch" in r_miss.output

    # Forged within-cohort passed flag disagrees with recomputed gate
    forged_wc_sum = cand_dir / "forged_wc_summary.json"
    good_payload = json.loads(good_sum.read_text(encoding="utf-8"))
    actual_wc_passed = bool(good_payload["within_cohort_shortcut_comparison"]["passed"])
    _build_cand_summary(
        real_oof,
        Path(cv_res["oof_predictions_path"]),
        forged_wc_sum,
        cv_res["checkpoint_hashes"],
        cv_res["checkpoint_paths"],
        cv_res["fold_oof_bindings"],
        force_within_passed=not actual_wc_passed,
    )
    r_forged_wc = runner.invoke(main, ["select-teacher", "--release-root", str(rel), "--policy-dir", str(policy_dir), "--candidate-summary", str(forged_wc_sum), "--output-dir", str(tmp_path / "t_cli_forged_wc")])
    assert r_forged_wc.exit_code != 0
    assert "disagrees with recomputed gate result" in r_forged_wc.output


def test_locked_test_reconstructs_model_from_verified_model_config_and_fails_before_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    # 1. Model-config validation rejects invalid configurations
    with pytest.raises(ModelContractError, match="Unsupported model architecture"):
        validate_model_config_for_architecture("bogus_arch", {"architecture": "bogus_arch"})
    with pytest.raises(ModelContractError, match="does not match declared architecture"):
        validate_model_config_for_architecture("dscnn_student", {"architecture": "crnn_mil", "width": 8, "num_blocks": 1, "pooling_mode": "mean", "dropout": 0.1})
    with pytest.raises(ModelContractError, match="keys invalid"):
        validate_model_config_for_architecture("crnn_mil", {"architecture": "crnn_mil", "base_channels": 4, "rnn_hidden": 8, "pooling_mode": "mean", "dropout": 0.1})
    with pytest.raises(ModelContractError, match="invalid pooling_mode"):
        validate_model_config_for_architecture("dscnn_student", {"architecture": "dscnn_student", "width": 8, "num_blocks": 1, "pooling_mode": "bad", "dropout": 0.1})
    with pytest.raises(ModelContractError, match="integer 'width'"):
        validate_model_config_for_architecture("dscnn_student", {"architecture": "dscnn_student", "width": True, "num_blocks": 1, "pooling_mode": "mean", "dropout": 0.1})
    with pytest.raises(ModelContractError, match="'dropout'"):
        validate_model_config_for_architecture("dscnn_student", {"architecture": "dscnn_student", "width": 8, "num_blocks": 1, "pooling_mode": "mean", "dropout": 1.0})

    # 2. Direct reconstruction builds non-default CRNN (including top_k & lse_temperature) identically
    crnn_cfg = {
        "architecture": "crnn_mil",
        "base_channels": 4,
        "rnn_hidden": 6,
        "pooling_mode": "top_k_mean",
        "dropout": 0.1,
        "top_k": 3,
        "lse_temperature": 0.5,
    }
    crnn_fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=16000, n_mels=16, f_max_hz=7500.0)
    crnn_pp = {
        "feature_type": crnn_fcfg.feature_type,
        "sample_rate_hz": crnn_fcfg.sample_rate_hz,
        "n_mels": crnn_fcfg.n_mels,
        "window_length_s": 1.5,
        "fixed_window_count": 2,
        "fingerprint": crnn_fcfg.fingerprint(),
    }
    orig_crnn = build_task_trained_crnn_mil(
        n_mels=16, base_channels=4, rnn_hidden=6, pooling_mode="top_k_mean", dropout=0.1, top_k=3, lse_temperature=0.5
    )
    orig_crnn.eval()
    crnn_ck = tmp_path / "crnn.pt"
    torch.save(
        {
            "model_state_dict": orig_crnn.state_dict(),
            "metadata": {
                "dataset_release_id": "rel_x",
                "dataset_manifest_sha256": "a" * 64,
                "dataset_schema_version": "1.4",
                "model_family": "crnn_mil",
                "model_architecture": "crnn_mil",
                "model_config": crnn_cfg,
                "preprocessing_config": crnn_pp,
            },
        },
        crnn_ck,
    )
    rec_model, _, rec_fcfg, rec_wl, rec_fwc = reconstruct_model_from_verified_checkpoint(
        crnn_ck,
        expected_checkpoint_sha256=sha256_file(crnn_ck),
        expected_dataset_release_id="rel_x",
        expected_dataset_manifest_sha256="a" * 64,
        expected_dataset_schema_version="1.4",
        expected_architecture="crnn_mil",
        expected_model_family="crnn_mil",
        expected_model_config_sha256=sha256_json(crnn_cfg),
        expected_preprocessing_config=crnn_pp,
        expected_preprocessing_fingerprint=sha256_json(crnn_pp),
    )
    assert rec_wl == 1.5 and rec_fwc == 2 and rec_fcfg.n_mels == 16
    x_in = torch.randn(1, 2, 16, 40)
    with torch.no_grad():
        assert torch.allclose(orig_crnn(x_in)[0], rec_model(x_in)[0], atol=1e-6)

    # 3. CLI eval-locked-test --infer-from-checkpoint validates before lock acquisition
    rel = _make_runnable_synthetic_release(tmp_path / "rel_lt_infer")
    info = DatasetV1Reader(rel).preflight(verify_all_audio_checksums=False)
    policy_dir = tmp_path / "lt_policies"
    policy_hashes = _write_test_policies(policy_dir, info.run_id, info.schema_version, margin=0.05)

    stu_fcfg = FeatureConfig(feature_type="ei_mfe", sample_rate_hz=16000, n_mels=16, f_max_hz=7500.0)
    stu_pp = {
        "feature_type": stu_fcfg.feature_type,
        "sample_rate_hz": stu_fcfg.sample_rate_hz,
        "n_mels": stu_fcfg.n_mels,
        "window_length_s": 1.5,
        "fixed_window_count": 2,
        "fingerprint": stu_fcfg.fingerprint(),
    }
    stu_pp_p = tmp_path / "preprocess.yaml"
    stu_pp_p.write_text(yaml.safe_dump(stu_pp), encoding="utf-8")
    stu_cfg = {"architecture": "dscnn_student", "width": 6, "num_blocks": 2, "pooling_mode": "attention", "dropout": 0.2}
    stu_model = build_dscnn_student(n_mels=16, width=6, num_blocks=2, pooling_mode="attention", dropout=0.2)
    ck_p = tmp_path / "student_lt.pt"
    torch.save(
        {
            "model_state_dict": stu_model.state_dict(),
            "metadata": {
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "model_family": "dscnn_student",
                "model_architecture": "dscnn_student",
                "model_config": stu_cfg,
                "preprocessing_config": stu_pp,
            },
        },
        ck_p,
    )
    permit = FinalLockedTestPermit(
        code_fingerprint=get_training_code_fingerprint(),
        model_checkpoint_sha256=sha256_file(ck_p),
        preprocessing_fingerprint=sha256_json(stu_pp),
        label_policy_sha256=policy_hashes["training_label_policy"],
        selection_policy_sha256=policy_hashes["selection_policy"],
        thresholds_by_target={t: 0.5 for t in DEFAULT_TARGETS},
        preregistered_at_utc="2026-12-21T00:00:00Z",
        owner_confirmed_one_shot=True,
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        model_architecture="dscnn_student",
        model_config_sha256=sha256_json(stu_cfg),
    )
    permit_p = tmp_path / "permit.json"
    permit_p.write_text(json.dumps(permit.__dict__), encoding="utf-8")

    lock_dir = tmp_path / "lt_locks"
    monkeypatch.setattr(locked_test_mod, "_default_release_lock_path", lambda sha: lock_dir / f"locked_test_executed_{sha[:24]}.json")
    runner = CliRunner()

    # Wrong --model-family fails BEFORE creating lockfile
    r_bad_fam = runner.invoke(
        main,
        [
            "eval-locked-test", "--release-root", str(rel), "--permit-file", str(permit_p),
            "--infer-from-checkpoint", "--model-family", "crnn_mil", "--checkpoint", str(ck_p),
            "--policy-dir", str(policy_dir), "--label-policy", str(policy_dir / "training_label_policy.yaml"),
            "--selection-policy", str(policy_dir / "selection_policy.yaml"),
            "--preprocessing-config", str(stu_pp_p), "--output-dir", str(tmp_path / "lt_bad_fam"),
        ],
    )
    assert r_bad_fam.exit_code != 0
    assert not list(lock_dir.glob("*.json")) if lock_dir.exists() else True

    # Invalid model_config (even with matching permit hash) fails BEFORE creating lockfile
    bad_cfg = {"architecture": "dscnn_student", "width": 6, "num_blocks": 2, "pooling_mode": "attention"}  # missing dropout
    bad_ck = tmp_path / "bad_cfg.pt"
    torch.save(
        {
            "model_state_dict": stu_model.state_dict(),
            "metadata": {
                "dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version,
                "model_family": "dscnn_student",
                "model_architecture": "dscnn_student",
                "model_config": bad_cfg,
                "preprocessing_config": stu_pp,
            },
        },
        bad_ck,
    )
    bad_permit = FinalLockedTestPermit(**{**permit.__dict__, "model_checkpoint_sha256": sha256_file(bad_ck), "model_config_sha256": sha256_json(bad_cfg)})
    bad_permit_p = tmp_path / "bad_permit.json"
    bad_permit_p.write_text(json.dumps(bad_permit.__dict__), encoding="utf-8")
    r_bad_cfg = runner.invoke(
        main,
        [
            "eval-locked-test", "--release-root", str(rel), "--permit-file", str(bad_permit_p),
            "--infer-from-checkpoint", "--model-family", "dscnn_student", "--checkpoint", str(bad_ck),
            "--policy-dir", str(policy_dir), "--label-policy", str(policy_dir / "training_label_policy.yaml"),
            "--selection-policy", str(policy_dir / "selection_policy.yaml"),
            "--preprocessing-config", str(stu_pp_p), "--output-dir", str(tmp_path / "lt_bad_cfg"),
        ],
    )
    assert r_bad_cfg.exit_code != 0
    assert not list(lock_dir.glob("*.json")) if lock_dir.exists() else True

    # Valid call succeeds using non-default checkpoint model_config (absent from preprocess.yaml!)
    out_lt = tmp_path / "lt_ok"
    r_ok = runner.invoke(
        main,
        [
            "eval-locked-test", "--release-root", str(rel), "--permit-file", str(permit_p),
            "--infer-from-checkpoint", "--model-family", "dscnn_student", "--checkpoint", str(ck_p),
            "--policy-dir", str(policy_dir), "--label-policy", str(policy_dir / "training_label_policy.yaml"),
            "--selection-policy", str(policy_dir / "selection_policy.yaml"),
            "--preprocessing-config", str(stu_pp_p), "--output-dir", str(out_lt),
        ],
    )
    assert r_ok.exit_code == 0, r_ok.output
    assert (out_lt / "locked_test_evaluation.json").exists()
    assert len(list(lock_dir.glob("*.json"))) == 1


def test_zero_shot_encoder_benchmark_uses_independent_nested_thresholds(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    ckpt_p = tmp_path / "zs_mock.bin"
    ckpt_p.write_bytes(b"zs-weights")
    sha = sha256_file(ckpt_p)

    # Fold 0 and Fold 1 have shifted score calibrations so in-sample threshold tuning is optimistic
    class _ShiftedMockAdapter:
        def __init__(self) -> None:
            self.entry = ModelRegistryEntry(
                model_name="ShiftedMock",
                version="1.0",
                family="mock",
                role="pretrained_reference",
                official_source_url="https://example.org/mock",
                license_name="Apache-2.0",
                declared_pretraining_corpora="synthetic",
                checkpoint_sha256=sha,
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
            return np.ones((windows.shape[0], 4), dtype=np.float32) * float(windows.mean())

        def predict_native_scores(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
            val = float(np.clip(windows.mean(), 0.01, 0.99))
            return np.full((windows.shape[0], 3), val, dtype=np.float32)

    rows = []
    wins: dict[str, np.ndarray] = {}
    shas: dict[str, str] = {}
    win_meta: dict[str, tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]] = {}
    # Fold 0: pos=0.9, neg=0.7; Fold 1: pos=0.3, neg=0.1
    specs = [
        (0, 1, 0.9), (0, 1, 0.88), (0, 0, 0.72), (0, 0, 0.70),
        (1, 1, 0.30), (1, 1, 0.28), (1, 0, 0.12), (1, 0, 0.10),
    ]
    for idx, (fold, y_val, prob) in enumerate(specs):
        iid = f"zs_f{fold}_{idx}"
        wins[iid] = np.full((2, 16000), prob, dtype=np.float32)
        shas[iid] = f"sha_{iid}"
        win_meta[iid] = ((f"{iid}_w0", f"{iid}_w1"), (0.0, 1.0), (1.0, 2.0))
        for t in DEFAULT_TARGETS:
            rows.append((
                iid, f"sg_{iid}", f"hg_{iid}", f"sc_{iid}", "train" if fold == 0 else "validation", fold, "permitted",
                "xeno-canto", "xeno-canto", "xeno-canto", t, "1" if y_val else "0", "1" if y_val else "0", y_val,
                "folder_and_source_metadata", "weak", False, True, y_val == 0,
                "target_positive" if y_val else "environment_clean", "", 2.0, False,
            ))
    mf = pd.DataFrame(rows, columns=[
        "instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold",
        "formal_use_status", "source_cohort", "source_site", "source_dataset", "target_id", "target_state", "bag_state", "release_loss_mask",
        "label_origin", "label_strength", "provenance_conflict_flag", "contamination_screen_complete",
        "clean_negative_eligible", "negative_stratum", "concordance_state", "decoded_duration_s", "possible_overlap_cross_split",
    ])
    res = run_frozen_encoder_benchmark(
        adapter=_ShiftedMockAdapter(),
        windows_by_instance=wins,
        audio_sha_by_instance=shas,
        manifest_df=mf,
        cache_dir=tmp_path / "zs_cache",
        output_dir=tmp_path / "zs_out",
        label_policy=_make_approved_label_policy(),
        epochs=1,
        bootstrap_replicates=20,
        pooling_mode="linear_mean_pool",
        window_meta_by_instance=win_meta,
        approved_checkpoint_sha256s=[sha],
        required_exposure_cohorts=["xeno-canto"],
        allowed_exposure_labels=["possible_overlap"],
        threshold_method="youden_j",
    )
    zs = res["zero_shot_native_summary"]
    assert zs["threshold_eval_mode"] == "nested_out_of_fold"
    assert zs["threshold_method"] == "youden_j"
    t0 = zs["per_target"][DEFAULT_TARGETS[0]]
    assert t0["threshold_eval_mode"] == "nested_out_of_fold"
    assert set(t0["nested_oof_thresholds_by_fold"].keys()) == {"0", "1"}
    # Fold 0 threshold fit strictly on Fold 1 (~0.13-0.28), Fold 1 threshold fit strictly on Fold 0 (~0.73-0.88)
    assert t0["nested_oof_thresholds_by_fold"]["0"] < 0.35
    assert t0["nested_oof_thresholds_by_fold"]["1"] > 0.65
    # Verify independent evaluation gives strictly lower F1 than optimistic in-sample threshold selection
    zs_df = pd.read_parquet(tmp_path / "zs_out" / "zero_shot_native_predictions.parquet")
    tdf = zs_df[zs_df["target_id"] == DEFAULT_TARGETS[0]]
    in_sample_th = select_oof_threshold(tdf["y"].to_numpy(), tdf["prob"].to_numpy(), method="youden_j")
    in_sample_pred = (tdf["prob"].to_numpy() >= in_sample_th).astype(int)
    from sklearn.metrics import f1_score

    in_sample_f1 = float(f1_score(tdf["y"].to_numpy(), in_sample_pred, zero_division=0))
    assert t0["f1"] < in_sample_f1

    # Negative fold IDs and cross-fold split_group_id leakage handled fail-closed
    neg_fold_df = tdf.assign(development_fold=-1)
    assert compute_nested_oof_threshold_metrics(neg_fold_df)["threshold_eval_mode"] == "unavailable_insufficient_folds"
    leaked_grp_df = tdf.copy()
    leaked_grp_df.loc[leaked_grp_df.index[0], "split_group_id"] = leaked_grp_df.loc[leaked_grp_df.index[-1], "split_group_id"]
    with pytest.raises(ValueError, match="group leakage"):
        compute_nested_oof_threshold_metrics(leaked_grp_df)
