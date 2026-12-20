"""Tests for evaluation metrics, bootstrap, shortcut gate, baselines, OOF audit, alignment, and quantization drift."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biocase_training.distillation.oof_align import (
    OOFLeakageError,
    align_teacher_to_student_windows,
    audit_oof_teacher_predictions,
    masked_distillation_bce_numpy,
)
from biocase_training.evaluation.metrics import (
    LockedTestGuardError,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_cohort_metrics,
    evaluate_full_and_candidate_clean,
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
    select_oof_threshold,
)
from biocase_training.export.deployment import compute_quantization_drift
from biocase_training.shortcuts.baselines import run_task_matched_shortcut_baseline


def test_metrics_bootstrap_shortcut_gate_and_overlap_sensitivity() -> None:
    y = np.array([1, 1, 1, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.6, 0.3, 0.2, 0.1])
    m = compute_binary_target_metrics(y, p, threshold=0.5, n_groups=6, eligible_hours=1.0)
    assert m["status"] == "ok" and m["average_precision"] == 1.0 and m["roc_auc"] == 1.0

    # Single-class cohort MUST NOT report discrimination metric
    single_df = pd.DataFrame(
        [("i1", "g1", "esc50", "red_billed_quelea", 0, 0.2), ("i2", "g2", "esc50", "red_billed_quelea", 0, 0.1)],
        columns=["instance_id", "split_group_id", "source_cohort", "target_id", "y", "prob"],
    )
    c_rows = compute_cohort_metrics(single_df, prob_col="prob")
    assert c_rows[0]["average_precision"] is None
    assert "single_class" in c_rows[0]["status"]

    # Threshold selection rejects locked_test
    with pytest.raises(LockedTestGuardError):
        select_oof_threshold(y, p, split_roles=pd.Series(["train"] * 5 + ["locked_test"]))

    # Cluster bootstrap + paired delta + shortcut gate
    rows = []
    rng = np.random.default_rng(7)
    for g in range(20):
        yv = 1 if g % 2 == 0 else 0
        for t in ("red_billed_quelea", "village_weaver"):
            mp = 0.9 if yv else 0.1
            bp = float(rng.uniform(0.2, 0.8))  # uninformative ranking baseline
            rows.append((f"i{g}_{t}", f"g{g}", t, yv, mp, bp, 10.0))
    ev = pd.DataFrame(rows, columns=["instance_id", "split_group_id", "target_id", "y", "model_p", "base_p", "decoded_duration_s"])
    ci = cluster_bootstrap_macro_ap(ev, prob_col="model_p", replicates=100, seed=42)
    assert ci["status"] == "ok" and ci["macro_ap"]["ci_low"] is not None
    paired = paired_cluster_bootstrap_delta_ap(ev, "model_p", "base_p", replicates=100, seed=42)
    assert paired["status"] == "ok"
    assert evaluate_shortcut_gate(paired, practical_delta_macro_ap=None)["passed"] is False
    assert evaluate_shortcut_gate(paired, practical_delta_macro_ap=0.05)["passed"] is True

    sens = evaluate_full_and_candidate_clean(ev, "model_p", candidate_excluded_ids={"i0_red_billed_quelea"})
    assert sens["excluded_instance_count"] == 1
    assert sens["full_set"]["macro_average_precision"] is not None
    assert sens["candidate_overlap_excluded_sensitivity"]["macro_average_precision"] is not None


def test_task_matched_shortcut_baseline_and_drift() -> None:
    rows = []
    sf_rows = []
    for i in range(20):
        iid = f"i{i}"
        fold = i % 2
        is_pos = i < 10
        rows.append((iid, f"sg{i}", "train", fold, "permitted", "xeno-canto" if is_pos else "esc50", "red_billed_quelea", "1" if is_pos else "0", "1" if is_pos else "0", not is_pos, "target_positive" if is_pos else "environment_clean", 30.0 if is_pos else 5.0))
        sf_rows.append((iid, "xeno-canto" if is_pos else "esc50", "XC" if is_pos else "ESC-50", "wav", "pcm_s16le", 32000, 1, 30.0 if is_pos else 5.0, -15.0 if is_pos else -30.0, -40.0, 20.0, 6000.0, 0.0, 0.0, 0.1, True))
    mf = pd.DataFrame(rows, columns=["instance_id", "split_group_id", "split_role", "development_fold", "formal_use_status", "source_cohort", "target_id", "target_state", "bag_state", "clean_negative_eligible", "negative_stratum", "decoded_duration_s"])
    sf = pd.DataFrame(sf_rows, columns=["instance_id", "source_site", "source_dataset", "container_format", "codec_name", "native_sample_rate_hz", "channels", "decoded_duration_s", "rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz", "clipping_fraction", "dc_offset", "near_silence_fraction", "low_activity_probe_available"])
    oof, summ = run_task_matched_shortcut_baseline(mf, sf, "metadata_plus_duration", ["source_site"], ["decoded_duration_s", "rms_dbfs"], bootstrap_replicates=50, seed=42)
    assert summ["status"] == "ok" and summ["locked_test_excluded"] is True and len(oof) == 20

    drift = compute_quantization_drift(np.array([[0.2, 0.8, 0.5]]), np.array([[0.21, 0.78, 0.5]]), ["q", "w", "b"])
    assert drift["overall_max_abs_diff"] == pytest.approx(0.02, abs=1e-5)


def test_oof_teacher_audit_and_temporal_alignment() -> None:
    sa = pd.DataFrame(
        [("i1", "sg1", "train"), ("i2", "sg2", "train"), ("i3", "sg3", "locked_test")],
        columns=["instance_id", "split_group_id", "split_role"],
    )
    ok_oof = pd.DataFrame(
        [("i1", 0, 0.0, 5.0, "ck1", "hd1")],
        columns=["instance_id", "development_fold", "start_s", "end_s", "teacher_checkpoint_sha256", "fitted_head_sha256"],
    )
    res = audit_oof_teacher_predictions(ok_oof, sa, teacher_fit_groups_by_fold={0: {"sg2"}})
    assert res["status"] == "passed"

    # In-sample fitted teacher MUST raise OOFLeakageError
    with pytest.raises(OOFLeakageError, match="In-sample teacher leakage"):
        audit_oof_teacher_predictions(ok_oof, sa, teacher_fit_groups_by_fold={0: {"sg1"}})

    # Zero-shot native predictions exempt from Dataset-v1 fit check, still block locked_test
    zs_bad = pd.DataFrame(
        [("i3", -1, 0.0, 5.0, "ck1")],
        columns=["instance_id", "development_fold", "start_s", "end_s", "teacher_checkpoint_sha256"],
    )
    with pytest.raises(OOFLeakageError, match="locked_test"):
        audit_oof_teacher_predictions(zs_bad, sa, teacher_fit_groups_by_fold={}, is_zero_shot_native=True)

    # Temporal alignment: 5.0s overlapping teacher -> 1.5s student (covers full, partial, uncovered gap)
    teacher_w = pd.DataFrame(
        [
            ("tw1", "i1", 0.0, 5.0, 0.8, 0.1),
            ("tw2", "i1", 2.5, 7.5, 0.2, 0.9),
        ],
        columns=["window_id", "instance_id", "start_s", "end_s", "pq", "pw"],
    )
    student_w = pd.DataFrame(
        [
            ("sw1", "i1", 0.0, 1.5),   # covered 100% by tw1 only
            ("sw2", "i1", 3.0, 4.5),   # covered 100% by union of tw1+tw2 (equal overlap weights)
            ("sw3", "i1", 7.2, 8.7),   # only 0.3s / 1.5s = 20% covered -> masked out!
            ("sw4", "i1", 9.0, 10.5),  # 0% covered -> masked out!
        ],
        columns=["window_id", "instance_id", "start_s", "end_s"],
    )
    aligned = align_teacher_to_student_windows(teacher_w, student_w, ["pq", "pw"], min_overlap_fraction=0.5)
    assert aligned[0].alignment_mask == 1.0 and aligned[0].soft_target_probs == pytest.approx((0.8, 0.1))
    assert aligned[1].overlap_coverage_fraction == pytest.approx(1.0)
    assert aligned[1].soft_target_probs == pytest.approx((0.5, 0.5))
    assert aligned[2].alignment_mask == 0.0 and aligned[2].overlap_coverage_fraction == pytest.approx(0.2)
    assert aligned[3].alignment_mask == 0.0

    kd = masked_distillation_bce_numpy(np.zeros((2, 2)), np.array([[0.8, 0.2], [0.5, 0.5]]), np.array([1.0, 0.0]))
    assert np.isfinite(kd) and kd > 0.0
