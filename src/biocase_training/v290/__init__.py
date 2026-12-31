"""BioCASE v2.9.0 leak-free audit-fixed training, pooling, QAT, calibration, and parity utilities."""

from biocase_training.v290.core import (
    FakeQuantAct,
    FakeQuantConv2dBN,
    FakeQuantLinear,
    ModelEMA,
    VALID_POOLING_MODES_V290,
    build_v290_student,
    compute_kd_loss_v290,
    compute_lsb_parity_stats,
    compute_v290_masked_nested_metrics,
    evaluate_parity_gate,
    mixup_batch_v290,
    paired_group_bootstrap,
    pool_window_logits_numpy,
    pool_window_logits_torch,
    seed_everything_v290,
    select_stratified_calibration_windows,
)

__all__ = [
    "FakeQuantAct",
    "FakeQuantConv2dBN",
    "FakeQuantLinear",
    "ModelEMA",
    "VALID_POOLING_MODES_V290",
    "build_v290_student",
    "compute_kd_loss_v290",
    "compute_lsb_parity_stats",
    "compute_v290_masked_nested_metrics",
    "evaluate_parity_gate",
    "mixup_batch_v290",
    "paired_group_bootstrap",
    "pool_window_logits_numpy",
    "pool_window_logits_torch",
    "seed_everything_v290",
    "select_stratified_calibration_windows",
]
