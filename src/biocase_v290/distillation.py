"""Leakage-free fold-excluded teacher planning and verification for BioCASE v2.9.0.

Enforces strict independence between each student outer evaluation fold and the teacher
checkpoint used to generate KD targets for that fold:
  - Every outer fold k teacher MUST exclude all overlay_group_id values in fold k.
  - Zero locked_test or ESC-50 eval folds [4, 5] may enter teacher training or target generation.
  - Student KD targets are keyed explicitly by (instance_id, window_index).
  - Teacher targets never overwrite authoritative known hard labels.
"""
from __future__ import annotations

from typing import Any

from biocase_v290.core import EXPECTED_OVERLAY_V210_SHA256


def verify_teacher_fold_exclusion(
    teacher_manifest: dict[str, Any],
    held_out_fold: int,
    held_out_group_ids: set[str] | list[str],
    *,
    expected_overlay_sha256: str = EXPECTED_OVERLAY_V210_SHA256,
) -> dict[str, Any]:
    """Fail-closed check that a teacher checkpoint excluded all groups of the student's held-out fold."""
    held_set = {str(g) for g in held_out_group_ids}
    if teacher_manifest.get("locked_test_used", True) is not False:
        raise PermissionError("Teacher manifest indicates locked_test data was used or unspecified.")
    if teacher_manifest.get("esc50_eval_used", True) is not False:
        raise PermissionError("Teacher manifest indicates ESC-50 eval folds [4, 5] were used or unspecified.")
    overlay_sha = str(teacher_manifest.get("grouping_overlay_v210_sha256", ""))
    if overlay_sha != expected_overlay_sha256:
        raise ValueError(f"Teacher overlay SHA mismatch: {overlay_sha} != {expected_overlay_sha256}")

    train_groups = {str(g) for g in teacher_manifest.get("train_group_ids", [])}
    excluded_groups = {str(g) for g in teacher_manifest.get("excluded_group_ids", [])}
    overlap = sorted(held_set & train_groups)
    if overlap:
        raise PermissionError(
            f"Second-order leakage detected for outer fold {held_out_fold}: "
            f"{len(overlap)} held-out group(s) present in teacher training set (e.g. {overlap[:5]})."
        )
    missing_excl = sorted(held_set - excluded_groups)
    if missing_excl:
        raise ValueError(
            f"Teacher manifest for outer fold {held_out_fold} does not explicitly record "
            f"{len(missing_excl)} held-out group(s) in excluded_group_ids (e.g. {missing_excl[:5]})."
        )
    return {
        "held_out_fold": int(held_out_fold),
        "n_held_out_groups": len(held_set),
        "n_teacher_train_groups": len(train_groups),
        "overlap_count": 0,
        "teacher_leak_label": "fold_excluded",
        "verified": True,
    }


def estimate_fold_excluded_teacher_budget(
    *,
    outer_folds: int = 5,
    inner_folds: int = 4,
    minutes_per_inner_fold: float = 7.5,
    checkpoint_mb: float = 195.0,
) -> dict[str, Any]:
    """Estimate compute (GPU-hours) and storage (GB) for a leak-free nested teacher matrix."""
    total_models = int(outer_folds) * int(inner_folds)
    gpu_hours = (total_models * float(minutes_per_inner_fold)) / 60.0
    storage_gb = (total_models * float(checkpoint_mb)) / 1024.0
    return {
        "outer_folds": int(outer_folds),
        "inner_folds": int(inner_folds),
        "total_teacher_checkpoints": total_models,
        "estimated_gpu_hours": round(gpu_hours, 2),
        "estimated_storage_gb": round(storage_gb, 2),
        "note": (
            "Each outer fold k uses inner-OOF predictions from the 4 teachers trained strictly "
            "on development folds != k (plus ESC-50 train folds [1, 2, 3] only). "
            "Zero locked_test and zero ESC-50 eval [4, 5] data."
        ),
    }


def align_window_teacher_targets(
    student_keys: list[tuple[str, int]],
    teacher_target_map: dict[tuple[str, int], Any],
) -> tuple[list[Any], int]:
    """Align teacher window logits by exact (instance_id, window_index), failing closed on mismatch."""
    aligned = []
    missing = []
    for k in student_keys:
        if k not in teacher_target_map:
            missing.append(k)
        else:
            aligned.append(teacher_target_map[k])
    if missing:
        raise KeyError(
            f"Teacher target alignment failed: missing {len(missing)} window key(s), e.g. {missing[:5]}."
        )
    return aligned, len(aligned)
