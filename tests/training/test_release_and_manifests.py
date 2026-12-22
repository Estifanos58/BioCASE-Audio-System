"""Tests for Phase 0 release reader and Phase 1 exact joins/reconciliation/duration accounting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from biocase_training.data.manifests import (
    build_fold_manifest,
    build_recording_target_manifest,
    compute_negative_duration_budget,
    reconcile_manifest_counts,
    summarize_cross_target_candidates,
)
from biocase_training.registry.run_registry import sha256_file
from biocase_training.release.reader import DatasetV1Reader, assert_output_outside_release


def _make_synthetic_release(root: Path) -> Path:
    for sub in ("release", "policy", "facts", "derived", "canonical_audio/32k", "canonical_audio/16k"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    instances = ["inst_p1", "inst_p2", "inst_n1", "inst_n2", "inst_q1", "inst_lt"]
    targets = ["red_billed_quelea", "village_weaver", "common_bulbul"]

    sa = pd.DataFrame(
        [
            ("inst_p1", "hg1", "sc1", "sg1", "train", 0, "permitted", False),
            ("inst_p2", "hg2", "sc2", "sg2", "validation", 1, "permitted", False),
            ("inst_n1", "hg3", "sc3", "sg3", "train", 0, "permitted", False),
            ("inst_n2", "hg4", "sc4", "sg4", "validation", 1, "permitted", False),
            ("inst_q1", "hg5", "sc5", "sg5", "train", 0, "permitted", False),
            ("inst_lt", "hg6", "sc6", "sg6", "locked_test", -1, "permitted", True),
        ],
        columns=[
            "instance_id",
            "hard_group_id",
            "session_cluster_id",
            "split_group_id",
            "split_role",
            "development_fold",
            "formal_use_status",
            "possible_overlap_cross_split",
        ],
    )
    sg = pd.DataFrame(
        [(f"sg{i}", 1, True, True, False, False) for i in range(1, 7)],
        columns=["split_group_id", "member_count", "split_eligible", "all_members_permitted", "has_cross_class_conflict", "oversized_component_flag"],
    )

    tl_rows = []
    ns_rows = []
    mc_rows = []
    for iid, role, hg in zip(instances, sa["split_role"], sa["hard_group_id"]):
        for t in targets:
            if iid in ("inst_p1", "inst_p2", "inst_lt") and t == "red_billed_quelea":
                st, lm, wne, strat, cneg, sc_ok = "1", 1, False, "target_positive", False, True
            elif iid in ("inst_n1", "inst_n2"):
                st, lm, wne, strat, cneg, sc_ok = "0", 0, True, "environment_clean", True, True
            elif iid == "inst_q1":
                st, lm, wne, strat, cneg, sc_ok = "0", 0, True, "quarantined_contaminated", False, True
            else:
                st, lm, wne, strat, cneg, sc_ok = "unknown", 0, False, "unknown_not_negative", False, True
            tl_rows.append((f"tl_{iid}_{t}", iid, t, st, "recording", "folder_and_source_metadata", "weak", lm, wne, "weak_recording_label", "ev1"))
            ns_rows.append((f"ns_{iid}_{t}", iid, t, hg, role, "permitted", "environment" if iid.startswith("inst_n") else "target_bird", st, wne, sc_ok, iid == "inst_q1", iid == "inst_q1", strat, cneg, 3600.0 if iid == "inst_n1" else 1800.0, 3600.0 if iid == "inst_n1" else 1800.0, "ok"))
            mc_rows.append((iid, t, st, "ok", "possible_public_training_archive_overlap", 0.1, "single_model_birdnet_only", iid == "inst_q1"))

    tl = pd.DataFrame(tl_rows, columns=["target_label_id", "entity_id", "target_id", "state", "label_scope", "label_origin", "label_strength", "loss_mask", "weak_negative_eligible", "eval_label_basis", "evidence_ids"])
    ns = pd.DataFrame(ns_rows, columns=["negative_record_id", "instance_id", "target_id", "hard_group_id", "split_role", "formal_use_status", "taxonomy_supergroup", "bag_state", "weak_negative_eligible", "contamination_screen_complete", "contamination_flagged_for_target", "contamination_flagged_any_target", "negative_stratum", "clean_negative_eligible", "decoded_duration_s", "hard_group_rep_duration_s", "exclusion_reason"])
    mc = pd.DataFrame(mc_rows, columns=["instance_id", "target_id", "weak_bag_state", "birdnet_screen_status", "birdnet_exposure", "birdnet_max_confidence", "concordance_state", "contamination_candidate"])

    sm = pd.DataFrame([(i, f"rec_{i}", "background" if "n" in i else "red_billed_quelea", "github_karolpiczak_esc50" if "n" in i else "xeno-canto", "ESC-50" if "n" in i else "xeno-canto", "esc50" if "n" in i else "xc", "", False, "permitted") for i in instances], columns=["instance_id", "recording_id", "folder_category", "source_site", "source_dataset", "raw_source_tag", "also_species", "provenance_conflict_flag", "formal_use_status"])
    am = pd.DataFrame([(i, 3600.0 if i == "inst_n1" else 1800.0, 32000, 1, "pcm_s16le", "wav") for i in instances], columns=["instance_id", "decoded_duration_s", "native_sample_rate_hz", "channels", "codec_name", "container_format"])
    dr = pd.DataFrame([(i, "ok", True, "ok", False) for i in instances], columns=["instance_id", "decode_status", "model_eligible", "truncation_status", "truncation_suspected"])
    sh = pd.DataFrame([(i, 0.0, 0.01, 6000.0, -20.0, -40.0, 20.0) for i in instances], columns=["instance_id", "clipping_fraction", "near_silence_fraction", "effective_bandwidth_hz", "rms_dbfs", "noise_floor_dbfs", "dynamic_range_db"])
    ms = pd.DataFrame([(i, "BirdNET-Analyzer", "possible_public_training_archive_overlap", "ok") for i in instances], columns=["instance_id", "model_name", "model_exposure", "screen_status"])
    sf_df = pd.DataFrame([(i, sg_id, role, "permitted", "github_karolpiczak_esc50" if "n" in i else "xeno-canto", "ESC-50" if "n" in i else "xeno-canto", "wav", "pcm_s16le", 32000, 1, 10.0, True) for i, sg_id, role in zip(instances, sa["split_group_id"], sa["split_role"])], columns=["instance_id", "split_group_id", "split_role", "formal_use_status", "source_site", "source_dataset", "container_format", "codec_name", "native_sample_rate_hz", "channels", "decoded_duration_s", "low_activity_probe_available"])
    can = pd.DataFrame([(f"d_{i}_{sr}", i, sr, f"canonical_audio/{sr//1000}k/{i}.wav", 10.0, "abc", "ok") for i in instances for sr in (32000, 16000)], columns=["derivative_id", "instance_id", "target_sample_rate_hz", "relative_path", "duration_s", "file_sha256", "status"])
    gl = pd.DataFrame(columns=["link_id", "left_instance_id", "right_instance_id", "relation_type", "method", "score"])
    cs = pd.DataFrame([("cs1", "inst_p1", "inst_lt", "train", "locked_test", "soft", 0.5)], columns=["link_id", "left_instance_id", "right_instance_id", "left_split_role", "right_split_role", "candidate_type", "score"])
    we = pd.DataFrame([(i, role, "permitted", 1.5, False, 10.0, True, 6, True) for i, role in zip(instances, sa["split_role"])], columns=["instance_id", "split_role", "formal_use_status", "window_length_s", "is_teacher_only_view", "canonical_32k_duration_s", "is_eligible", "student_window_count", "common_eligible_all_student_lengths"])
    ewi = pd.DataFrame([("w1", "inst_p1", "sg1", "hg1", "sc1", "train", 0, "permitted", False, 1.5, 0.0, 1.5, False, False, "", "")], columns=["window_id", "instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold", "formal_use_status", "possible_overlap_cross_split", "window_length_s", "start_s", "end_s", "is_padded", "is_teacher_only_view", "canonical_32k_path", "canonical_16k_path"])
    wtl = pd.DataFrame([("wtl1", "w1", "inst_p1", "window", "red_billed_quelea", "unknown", "1", 0, "unlocalized")], columns=["target_label_id", "entity_id", "instance_id", "label_scope", "target_id", "state", "bag_state", "loss_mask", "eval_label_basis"])
    swl = pd.DataFrame([("swl1", "w1", "inst_p1", "red_billed_quelea", "train", "permitted", "unknown", 0, "possible_public_training_archive_overlap", False, False)], columns=["silver_label_id", "window_id", "instance_id", "target_id", "split_role", "formal_use_status", "silver_state", "silver_loss_mask", "birdnet_exposure", "is_verified_ground_truth", "may_use_for_natural_window_eval"])
    aug = pd.DataFrame([("inst_p1", "hg1", "sg1", "train", "permitted", "foreground_target", "red_billed_quelea", "unverified"), ("inst_n1", "hg3", "sg3", "train", "permitted", "background_environment_clean", "non_target", "unverified")], columns=["instance_id", "hard_group_id", "split_group_id", "split_role", "formal_use_status", "pool_role", "target_id", "foreground_purity"])

    tables = {
        "policy/target_labels.parquet": tl,
        "policy/split_assignments.parquet": sa,
        "policy/split_groups.parquet": sg,
        "policy/negative_strata.parquet": ns,
        "policy/window_eligibility.parquet": we,
        "policy/evaluation_window_index.parquet": ewi,
        "policy/window_target_labels.parquet": wtl,
        "policy/silver_window_labels.parquet": swl,
        "derived/augmentation_pool_manifest.parquet": aug,
        "facts/canonical_audio_manifest.parquet": can,
        "facts/group_links.parquet": gl,
        "facts/cross_split_candidates.parquet": cs,
        "facts/source_metadata.parquet": sm,
        "facts/model_concordance.parquet": mc,
        "facts/model_screen_summary.parquet": ms,
        "facts/shortcut_features.parquet": sf_df,
        "facts/audio_measurements.parquet": am,
        "facts/decode_results.parquet": dr,
        "facts/signal_health.parquet": sh,
    }
    artifacts_sha: dict[str, str] = {}
    for rel, df in tables.items():
        p = root / rel
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p)
        artifacts_sha[rel] = sha256_file(p)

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
        json.dumps({"dataset_version": "1.0.0", "schema_version": "1.4", "run_id": "syn_run", "code_fingerprint": "abc", "config_hash": "cfg", "files_signature": "fs", "overall_passed": True, "artifacts_sha256": artifacts_sha}),
        encoding="utf-8",
    )
    return root


def test_release_reader_preflight_and_tamper_detection(tmp_path: Path) -> None:
    rel = _make_synthetic_release(tmp_path / "rel")
    reader = DatasetV1Reader(rel)
    info = reader.preflight()
    assert info.overall_passed is True
    assert info.dataset_version == "1.0.0"

    with pytest.raises(PermissionError):
        assert_output_outside_release(rel / "training_out", rel)
    assert_output_outside_release(tmp_path / "training_out", rel)

    # Tamper one table -> checksum check must fail closed
    pq.write_table(pa.Table.from_pandas(reader.read_table("policy/split_assignments.parquet").iloc[:1]), rel / "policy/split_assignments.parquet")
    with pytest.raises(AssertionError, match="Checksum mismatch"):
        DatasetV1Reader(rel).preflight()


def test_exact_joins_reconciliation_and_union_negative_hours(tmp_path: Path) -> None:
    rel = _make_synthetic_release(tmp_path / "rel")
    reader = DatasetV1Reader(rel)
    mf = build_recording_target_manifest(reader)
    assert len(mf) == 15
    assert "locked_test" not in set(mf["split_role"].astype(str))
    assert "instance_id" in mf.columns

    # target_summed = (1.0h + 0.5h) * 3 targets = 4.5h; physical union = 1.0h + 0.5h = 1.5h!
    budget = compute_negative_duration_budget(mf)
    assert budget.target_summed_hours_formal == pytest.approx(4.5, abs=1e-4)
    assert budget.union_unique_hours_formal == pytest.approx(1.5, abs=1e-4)
    assert budget.union_unique_hard_groups_formal == 2

    rec = reconcile_manifest_counts(mf)
    assert rec["unique_instances"] == 5
    assert rec["cross_target_clean_negative_rows"] == 0

    ct = summarize_cross_target_candidates(mf)
    assert ct["policy_default_enabled"] is False
    assert ct["existing_stage9_cross_target_clean_rows"] == 0

    fm = build_fold_manifest(reader, mf, held_out_fold=0, allowed_roles={"train", "validation"})
    assert set(fm["train_split_groups"]).isdisjoint(set(fm["val_split_groups"]))
    with pytest.raises(AssertionError, match="locked_test"):
        build_fold_manifest(reader, mf, held_out_fold=0, allowed_roles={"train", "locked_test"})


def test_real_dataset_v1_release_read_only_smoke() -> None:
    rel = Path(r"D:\Thesis\biocase_dataset_v1_r2")
    if not (rel / "release/release_manifest.json").exists():
        pytest.skip("Local Dataset v1 release not present.")
    reader = DatasetV1Reader(rel)
    info = reader.preflight(verify_all_audio_checksums=False)
    assert info.overall_passed is True
    # Development pool ONLY (train + validation); NEVER access locked_test labels in dev smoke test.
    mf = build_recording_target_manifest(reader, allowed_roles={"train", "validation"})
    assert "locked_test" not in set(mf["split_role"].astype(str))
    assert "excluded" not in set(mf["split_role"].astype(str))
    rec = reconcile_manifest_counts(mf)
    assert rec["unique_instances"] == 4612
    assert rec["total_target_label_rows"] == 13836
    assert rec["cross_target_clean_negative_rows"] == 0
    assert rec["unknown_provenance_instances"] == 2645
    assert rec["known_provenance_instances"] == 1967
    assert rec["possible_overlap_cross_split_instances"] == 2571
    budget = compute_negative_duration_budget(mf)
    assert budget.union_unique_hours_formal == pytest.approx(6.6646 + 1.0067, abs=1e-3)
