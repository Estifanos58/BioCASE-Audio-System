"""MIL package exports."""

from biocase_training.mil.pooling import (
    VALID_POOLING_MODES,
    attention_concentration_entropy,
    build_torch_mil_head,
    compute_pooling_diagnostics,
    pool_bag_numpy,
)

__all__ = [
    "VALID_POOLING_MODES",
    "attention_concentration_entropy",
    "build_torch_mil_head",
    "compute_pooling_diagnostics",
    "pool_bag_numpy",
]
