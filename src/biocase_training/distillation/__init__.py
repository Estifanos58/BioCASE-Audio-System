"""Distillation package exports."""

from biocase_training.distillation.oof_align import (
    AlignedDistillationTarget,
    OOFLeakageError,
    align_teacher_to_student_windows,
    audit_oof_teacher_predictions,
    masked_distillation_bce_numpy,
)

__all__ = [
    "AlignedDistillationTarget",
    "OOFLeakageError",
    "align_teacher_to_student_windows",
    "audit_oof_teacher_predictions",
    "masked_distillation_bce_numpy",
]
