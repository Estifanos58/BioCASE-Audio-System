"""Evaluation package exports."""

from biocase_training.evaluation.metrics import (
    FinalLockedTestPermit,
    LockedTestGuardError,
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_cohort_metrics,
    compute_ece,
    evaluate_full_and_candidate_clean,
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
    select_oof_threshold,
)

__all__ = [
    "FinalLockedTestPermit",
    "LockedTestGuardError",
    "assert_locked_test_excluded",
    "cluster_bootstrap_macro_ap",
    "compute_binary_target_metrics",
    "compute_cohort_metrics",
    "compute_ece",
    "evaluate_full_and_candidate_clean",
    "evaluate_shortcut_gate",
    "paired_cluster_bootstrap_delta_ap",
    "select_oof_threshold",
]
