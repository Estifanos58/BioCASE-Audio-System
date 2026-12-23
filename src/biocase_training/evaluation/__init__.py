"""Evaluation package exports."""

from biocase_training.evaluation.confounding_eval import (
    assess_rwandan_cohort_adequacy,
    assign_rw_stream_key,
    evaluate_xc_primary_and_cross_source,
    make_xc_primary_headline_summary,
    select_xc_oof_thresholds,
    verify_rwandan_filename_tokens,
)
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
    "assess_rwandan_cohort_adequacy",
    "assign_rw_stream_key",
    "cluster_bootstrap_macro_ap",
    "compute_binary_target_metrics",
    "compute_cohort_metrics",
    "compute_ece",
    "evaluate_full_and_candidate_clean",
    "evaluate_shortcut_gate",
    "evaluate_xc_primary_and_cross_source",
    "make_xc_primary_headline_summary",
    "paired_cluster_bootstrap_delta_ap",
    "select_oof_threshold",
    "select_xc_oof_thresholds",
    "verify_rwandan_filename_tokens",
]
