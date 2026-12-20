"""Augmentation package exports."""

from biocase_training.augmentation.fold_pool import (
    SyntheticMixProvenance,
    apply_conservative_gain,
    apply_small_time_shift,
    apply_spec_augment,
    build_fold_augmentation_pool,
    mix_with_provenance,
)

__all__ = [
    "SyntheticMixProvenance",
    "apply_conservative_gain",
    "apply_small_time_shift",
    "apply_spec_augment",
    "build_fold_augmentation_pool",
    "mix_with_provenance",
]
