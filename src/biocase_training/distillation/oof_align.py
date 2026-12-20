"""Phase 7 & 8: OOF teacher prediction audit, temporal interval alignment, and masked KD loss."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class OOFLeakageError(AssertionError):
    """Raised when a fitted teacher prediction violates out-of-fold group separation."""


@dataclass(frozen=True)
class AlignedDistillationTarget:
    student_window_id: str
    instance_id: str
    start_s: float
    end_s: float
    soft_target_probs: tuple[float, ...]
    alignment_mask: float  # 0.0 when uncovered/partial below min_overlap_fraction
    overlap_coverage_fraction: float
    contributing_teacher_windows: tuple[str, ...]
    alignment_method: str = "overlap_weighted_mean"


def derive_expected_fit_groups_by_fold(
    split_assignments_df: pd.DataFrame,
    allowed_roles: set[str] | None = None,
) -> tuple[dict[int, set[str]], dict[int, set[str]]]:
    """Derive expected (fit_groups_by_fold, held_out_groups_by_fold) directly from frozen Dataset v1 folds.

    Strictly excludes `locked_test` and `excluded` (and non-permitted rows when `formal_use_status` is present).
    """
    required = {"split_group_id", "split_role", "development_fold"}
    missing = [c for c in required if c not in split_assignments_df.columns]
    if missing:
        raise ValueError(f"split_assignments_df missing required columns to derive fold groups: {missing}")
    roles = set(allowed_roles or {"train", "validation"}) - {"locked_test", "excluded"}
    df = split_assignments_df[split_assignments_df["split_role"].astype(str).isin(roles)].copy()
    if "formal_use_status" in df.columns:
        df = df[df["formal_use_status"].astype(str) == "permitted"].copy()
    df["development_fold"] = df["development_fold"].astype(int)
    df = df[df["development_fold"] >= 0].copy()

    folds = sorted(int(f) for f in df["development_fold"].unique())
    fit_by_fold: dict[int, set[str]] = {}
    val_by_fold: dict[int, set[str]] = {}
    for f in folds:
        fit_by_fold[f] = set(df.loc[df["development_fold"] != f, "split_group_id"].astype(str))
        val_by_fold[f] = set(df.loc[df["development_fold"] == f, "split_group_id"].astype(str))
    return fit_by_fold, val_by_fold


def audit_oof_teacher_predictions(
    oof_df: pd.DataFrame,
    split_assignments_df: pd.DataFrame,
    teacher_fit_groups_by_fold: dict[int, set[str]],
    is_zero_shot_native: bool = False,
) -> dict[str, Any]:
    """Verify OOF teacher prediction integrity (Master Plan Section 10.3).

    - Zero-shot native scores from an untouched pretrained model are exempt from Dataset-v1 OOF fitting.
    - ANY teacher with a component fitted on Dataset v1 (including a MIL head on frozen embeddings!)
      MUST have zero split_group_id overlap with the fold fit set that generated each prediction.
    - locked_test predictions MUST NEVER be used as distillation targets for fitting a student.
    """
    required_cols = {"instance_id", "development_fold", "start_s", "end_s", "teacher_checkpoint_sha256"}
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF teacher table missing required columns: {missing}")

    sa_sub = split_assignments_df[["instance_id", "split_group_id", "split_role"]]
    joined = oof_df.merge(sa_sub, on="instance_id", how="left", validate="many_to_one")
    if joined["split_group_id"].isna().any():
        raise OOFLeakageError("OOF teacher table contains instance_id(s) absent from split_assignments.")
    if (joined["split_role"] == "locked_test").any():
        raise OOFLeakageError("locked_test rows detected in OOF teacher distillation targets!")

    if not is_zero_shot_native:
        if "fitted_head_sha256" not in oof_df.columns:
            raise ValueError("Fitted teacher OOF predictions must record fitted_head_sha256.")
        for r in joined.itertuples(index=False):
            fold = int(r.development_fold)
            sg = str(r.split_group_id)
            fit_groups = teacher_fit_groups_by_fold.get(fold)
            if fit_groups is None:
                raise OOFLeakageError(f"Missing teacher fit group record for fold {fold}.")
            if sg in fit_groups:
                raise OOFLeakageError(
                    f"In-sample teacher leakage! instance_id={r.instance_id} (split_group_id={sg}) "
                    f"was inside fold {fold} teacher fit set."
                )

    return {
        "status": "passed",
        "is_zero_shot_native": bool(is_zero_shot_native),
        "rows_audited": int(len(joined)),
        "unique_instances": int(joined["instance_id"].nunique()),
        "folds_present": sorted(int(f) for f in joined["development_fold"].unique()),
    }


def align_teacher_to_student_windows(
    teacher_windows_df: pd.DataFrame,
    student_windows_df: pd.DataFrame,
    prob_cols: list[str],
    min_overlap_fraction: float = 0.5,
    method: str = "overlap_weighted_mean",
) -> list[AlignedDistillationTarget]:
    """Map teacher interval predictions onto student windows along the original recording time axis.

    Handles differing window lengths (e.g., 5.0s Perch -> 1.5s student), overlapping teacher hops,
    short tails, and gaps. Uncovered/insufficiently covered regions receive alignment_mask=0.0.
    """
    t_by_iid: dict[str, pd.DataFrame] = {
        str(iid): g for iid, g in teacher_windows_df.groupby("instance_id", sort=False)
    }
    n_targets = len(prob_cols)
    results: list[AlignedDistillationTarget] = []

    for s in student_windows_df.itertuples(index=False):
        iid = str(s.instance_id)
        s_start = float(s.start_s)
        s_end = float(s.end_s)
        s_dur = max(0.0, s_end - s_start)
        swid = str(s.window_id)
        t_df = t_by_iid.get(iid)
        if t_df is None or s_dur <= 1e-9:
            results.append(
                AlignedDistillationTarget(
                    student_window_id=swid,
                    instance_id=iid,
                    start_s=s_start,
                    end_s=s_end,
                    soft_target_probs=tuple(0.0 for _ in range(n_targets)),
                    alignment_mask=0.0,
                    overlap_coverage_fraction=0.0,
                    contributing_teacher_windows=(),
                    alignment_method=method,
                )
            )
            continue

        # Compute exact interval overlaps and union coverage (avoid double-counting overlapping teacher hops in coverage!)
        weights: list[float] = []
        probs_list: list[np.ndarray] = []
        twids: list[str] = []
        covered_intervals: list[tuple[float, float]] = []

        for t in t_df.itertuples(index=False):
            t_start = float(t.start_s)
            t_end = float(t.end_s)
            ov_s = max(s_start, t_start)
            ov_e = min(s_end, t_end)
            ov = max(0.0, ov_e - ov_s)
            if ov <= 1e-9:
                continue
            weights.append(ov)
            probs_list.append(np.array([float(getattr(t, c)) for c in prob_cols], dtype=np.float64))
            twids.append(str(getattr(t, "window_id", f"{iid}:{t_start:.3f}-{t_end:.3f}")))
            covered_intervals.append((ov_s, ov_e))

        if not weights:
            results.append(
                AlignedDistillationTarget(
                    student_window_id=swid,
                    instance_id=iid,
                    start_s=s_start,
                    end_s=s_end,
                    soft_target_probs=tuple(0.0 for _ in range(n_targets)),
                    alignment_mask=0.0,
                    overlap_coverage_fraction=0.0,
                    contributing_teacher_windows=(),
                    alignment_method=method,
                )
            )
            continue

        # Union length of covered sub-intervals
        covered_intervals.sort()
        cur_s, cur_e = covered_intervals[0]
        union_cov = 0.0
        for a, b in covered_intervals[1:]:
            if a <= cur_e:
                cur_e = max(cur_e, b)
            else:
                union_cov += cur_e - cur_s
                cur_s, cur_e = a, b
        union_cov += cur_e - cur_s
        cov_frac = min(1.0, union_cov / s_dur)

        w_arr = np.asarray(weights, dtype=np.float64)
        p_mat = np.stack(probs_list, axis=0)
        if method == "overlap_weighted_mean":
            agg = (w_arr[:, None] * p_mat).sum(axis=0) / w_arr.sum()
        elif method == "max_overlap_window":
            agg = p_mat[int(np.argmax(w_arr))]
        else:
            raise ValueError(f"Unsupported alignment method: {method}")

        valid_mask = 1.0 if cov_frac >= float(min_overlap_fraction) else 0.0
        results.append(
            AlignedDistillationTarget(
                student_window_id=swid,
                instance_id=iid,
                start_s=s_start,
                end_s=s_end,
                soft_target_probs=tuple(round(float(x), 6) for x in agg.tolist()),
                alignment_mask=valid_mask,
                overlap_coverage_fraction=round(float(cov_frac), 6),
                contributing_teacher_windows=tuple(twids),
                alignment_method=method,
            )
        )
    return results


def masked_distillation_bce_numpy(
    student_logits: np.ndarray,
    teacher_probs: np.ndarray,
    alignment_mask: np.ndarray,
    temperature: float = 1.0,
) -> float:
    """Masked soft-target distillation BCE (zero loss on uncovered/unapproved windows)."""
    tau = max(1e-3, float(temperature))
    z = np.asarray(student_logits, dtype=np.float64) / tau
    q = np.clip(np.asarray(teacher_probs, dtype=np.float64), 0.0, 1.0)
    m = np.asarray(alignment_mask, dtype=np.float64)
    if m.ndim == 1:
        m = m[:, None]
    eff_m = np.broadcast_to(m, z.shape)
    bce = np.maximum(z, 0.0) - z * q + np.log1p(np.exp(-np.abs(z)))
    denom = float(eff_m.sum())
    if denom <= 0.0:
        return 0.0
    return float((bce * eff_m).sum() / denom) * (tau**2)
