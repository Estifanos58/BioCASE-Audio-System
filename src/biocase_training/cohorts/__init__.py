"""Cohorts package exports."""

from biocase_training.cohorts.exposure import (
    COHORT_ORDER,
    DEFAULT_MODEL_EXPOSURE_MATRIX,
    VALID_EXPOSURE_LABELS,
    ExposureEntry,
    annotate_cohorts,
    compute_cohort_label_crosstab,
    derive_source_cohort,
    exposure_matrix_as_records,
)

__all__ = [
    "COHORT_ORDER",
    "DEFAULT_MODEL_EXPOSURE_MATRIX",
    "ExposureEntry",
    "VALID_EXPOSURE_LABELS",
    "annotate_cohorts",
    "compute_cohort_label_crosstab",
    "derive_source_cohort",
    "exposure_matrix_as_records",
]
