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


def _is_valid_sha256_hex(value: Any) -> bool:
    s = str(value or "")
    return len(s) == 64 and all(ch in "0123456789abcdef" for ch in s.lower())


def derive_expected_nested_fold_sets(
    split_assignments_df: pd.DataFrame,
    allowed_roles: set[str] | None = None,
    *,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
) -> dict[str, Any]:
    """Independently reconstruct expected outer/inner fit and validation sets from frozen folds.

    Respects `group_key` (e.g. `overlay_group_id`) and `fold_col` (e.g. `overlay_development_fold`)
    without mutating or overwriting original Dataset v1 grouping fields.
    Strictly excludes `locked_test`, `excluded`, and non-permitted rows (when `formal_use_status` is present).
    """
    required = {"instance_id", group_key, "split_role", fold_col}
    missing = [c for c in required if c not in split_assignments_df.columns]
    if missing:
        raise ValueError(f"split_assignments_df missing required columns to derive nested fold sets: {missing}")
    roles = set(allowed_roles or {"train", "validation"}) - {"locked_test", "excluded"}
    df = split_assignments_df[split_assignments_df["split_role"].astype(str).isin(roles)].copy()
    if "formal_use_status" in df.columns:
        df = df[df["formal_use_status"].astype(str) == "permitted"].copy()
    fold_num = pd.to_numeric(df[fold_col], errors="coerce")
    if fold_num.isna().any() or not fold_num.eq(np.floor(fold_num)).all():
        raise ValueError(f"split_assignments_df contains non-integer or missing {fold_col} values.")
    df[fold_col] = fold_num.astype(int)
    df = df[df[fold_col] >= 0].copy()
    df["instance_id"] = df["instance_id"].astype(str)
    df[group_key] = df[group_key].astype(str)
    if df["instance_id"].duplicated().any():
        raise OOFLeakageError("split_assignments_df contains duplicate permitted development instance_id rows.")

    folds = sorted(int(f) for f in df[fold_col].unique())
    instances_by_fold: dict[int, set[str]] = {}
    groups_by_fold: dict[int, set[str]] = {}
    for f in folds:
        f_rows = df[df[fold_col] == f]
        instances_by_fold[f] = set(f_rows["instance_id"])
        groups_by_fold[f] = set(f_rows[group_key])

    fit_groups_by_oi: dict[int, dict[int, set[str]]] = {}
    val_groups_by_oi: dict[int, dict[int, set[str]]] = {}
    fit_instances_by_oi: dict[int, dict[int, set[str]]] = {}
    val_instances_by_oi: dict[int, dict[int, set[str]]] = {}
    for outer_f in folds:
        fit_groups_by_oi[outer_f] = {}
        val_groups_by_oi[outer_f] = {}
        fit_instances_by_oi[outer_f] = {}
        val_instances_by_oi[outer_f] = {}
        for inner_f in folds:
            if inner_f == outer_f:
                continue
            fit_rows = df[(df[fold_col] != outer_f) & (df[fold_col] != inner_f)]
            val_rows = df[df[fold_col] == inner_f]
            fit_groups_by_oi[outer_f][inner_f] = set(fit_rows[group_key])
            val_groups_by_oi[outer_f][inner_f] = set(val_rows[group_key])
            fit_instances_by_oi[outer_f][inner_f] = set(fit_rows["instance_id"])
            val_instances_by_oi[outer_f][inner_f] = set(val_rows["instance_id"])

    return {
        "filtered_df": df,
        "folds": folds,
        "group_key": group_key,
        "fold_col": fold_col,
        "instances_by_fold": instances_by_fold,
        "groups_by_fold": groups_by_fold,
        "fit_groups_by_oi": fit_groups_by_oi,
        "val_groups_by_oi": val_groups_by_oi,
        "fit_instances_by_oi": fit_instances_by_oi,
        "val_instances_by_oi": val_instances_by_oi,
    }


def derive_expected_fit_groups_by_fold(
    split_assignments_df: pd.DataFrame,
    allowed_roles: set[str] | None = None,
    *,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
) -> tuple[dict[int, set[str]], dict[int, set[str]]]:
    """Derive expected (fit_groups_by_fold, held_out_groups_by_fold) directly from frozen folds.

    Strictly excludes `locked_test` and `excluded` (and non-permitted rows when `formal_use_status` is present).
    """
    required = {group_key, "split_role", fold_col}
    missing = [c for c in required if c not in split_assignments_df.columns]
    if missing:
        raise ValueError(f"split_assignments_df missing required columns to derive fold groups: {missing}")
    roles = set(allowed_roles or {"train", "validation"}) - {"locked_test", "excluded"}
    df = split_assignments_df[split_assignments_df["split_role"].astype(str).isin(roles)].copy()
    if "formal_use_status" in df.columns:
        df = df[df["formal_use_status"].astype(str) == "permitted"].copy()
    df[fold_col] = df[fold_col].astype(int)
    df = df[df[fold_col] >= 0].copy()

    folds = sorted(int(f) for f in df[fold_col].unique())
    fit_by_fold: dict[int, set[str]] = {}
    val_by_fold: dict[int, set[str]] = {}
    for f in folds:
        fit_by_fold[f] = set(df.loc[df[fold_col] != f, group_key].astype(str))
        val_by_fold[f] = set(df.loc[df[fold_col] == f, group_key].astype(str))
    return fit_by_fold, val_by_fold


def audit_oof_teacher_predictions(
    oof_df: pd.DataFrame,
    split_assignments_df: pd.DataFrame,
    teacher_fit_groups_by_fold: dict[int, set[str]],
    is_zero_shot_native: bool = False,
    *,
    group_key: str = "split_group_id",
) -> dict[str, Any]:
    """Verify OOF teacher prediction integrity (Master Plan Section 10.3).

    - Zero-shot native scores from an untouched pretrained model are exempt from Dataset-v1 OOF fitting.
    - ANY teacher with a component fitted on Dataset v1 (including a MIL head on frozen embeddings!)
      MUST have zero `group_key` overlap with the fold fit set that generated each prediction.
    - locked_test predictions MUST NEVER be used as distillation targets for fitting a student.
    """
    required_cols = {"instance_id", "development_fold", "start_s", "end_s", "teacher_checkpoint_sha256"}
    missing = [c for c in required_cols if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF teacher table missing required columns: {missing}")

    if group_key not in split_assignments_df.columns:
        raise OOFLeakageError(f"split_assignments_df missing required group_key column '{group_key}'.")
    sa_sub = split_assignments_df[["instance_id", group_key, "split_role"]].rename(columns={group_key: "_audit_group_id"})
    joined = oof_df.merge(sa_sub, on="instance_id", how="left", validate="many_to_one")
    if joined["_audit_group_id"].isna().any():
        raise OOFLeakageError("OOF teacher table contains instance_id(s) absent from split_assignments.")
    if (joined["split_role"] == "locked_test").any():
        raise OOFLeakageError("locked_test rows detected in OOF teacher distillation targets!")

    if not is_zero_shot_native:
        if "fitted_head_sha256" not in oof_df.columns:
            raise ValueError("Fitted teacher OOF predictions must record fitted_head_sha256.")
        for iid_v, fold_v, sg_v in zip(
            joined["instance_id"].astype(str),
            joined["development_fold"].astype(int),
            joined["_audit_group_id"].astype(str),
        ):
            fit_groups = teacher_fit_groups_by_fold.get(fold_v)
            if fit_groups is None:
                raise OOFLeakageError(f"Missing teacher fit group record for fold {fold_v}.")
            if sg_v in fit_groups:
                raise OOFLeakageError(
                    f"In-sample teacher leakage! instance_id={iid_v} ({group_key}={sg_v}) "
                    f"was inside fold {fold_v} teacher fit set."
                )

    if group_key == "overlay_group_id":
        for req_ov in ("overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"):
            if req_ov not in oof_df.columns:
                raise OOFLeakageError(
                    f"OOF teacher table under overlay v2 is missing required provenance column '{req_ov}'."
                )
        if "split_group_id" not in split_assignments_df.columns or "development_fold" not in split_assignments_df.columns:
            raise OOFLeakageError(
                "split_assignments_df missing original Dataset v1 columns ('split_group_id', 'development_fold') "
                "required to verify overlay v2 OOF provenance."
            )
        provenance_cols = ["instance_id", "development_fold", "overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"]
        if oof_df[provenance_cols].isna().any().any():
            raise OOFLeakageError("Null overlay v2 OOF provenance.")
        if "split_group_id" in oof_df and (oof_df["split_group_id"].isna().any() or not oof_df["split_group_id"].eq(oof_df["overlay_group_id"]).all()):
            raise OOFLeakageError("Generic split_group_id differs from active overlay group.")
        if not oof_df["development_fold"].eq(oof_df["overlay_development_fold"]).all():
            raise OOFLeakageError("Generic development_fold differs from active overlay fold.")
        identity = ["instance_id", "window_id"] if "window_id" in oof_df else ["instance_id", "target_id"] if "target_id" in oof_df else ["instance_id", "start_s", "end_s"]
        if "outer_fold" in oof_df:
            identity = ["outer_fold"] + identity
            if not {"inner_fold", "outer_fold"}.issubset(oof_df.columns) or oof_df[["inner_fold", "outer_fold"]].isna().any().any():
                raise OOFLeakageError("Missing nested fold provenance.")
            if not oof_df["inner_fold"].eq(oof_df["development_fold"]).all() or oof_df["outer_fold"].eq(oof_df["inner_fold"]).any():
                raise OOFLeakageError("Nested inner/outer fold provenance mismatch.")
        if oof_df.duplicated(identity).any():
            raise OOFLeakageError("Duplicate OOF provenance rows.")
        prov_chk = oof_df[
            ["instance_id", "overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"]
        ].merge(
            split_assignments_df[
                ["instance_id", "overlay_group_id", "overlay_development_fold", "split_group_id", "development_fold"]
            ].rename(
                columns={
                    "overlay_group_id": "_exp_ov_gid",
                    "overlay_development_fold": "_exp_ov_fold",
                    "split_group_id": "_exp_v1_gid",
                    "development_fold": "_exp_v1_fold",
                }
            ),
            on="instance_id",
            how="left",
            validate="many_to_one",
        )
        for act_c, exp_c, lbl in (
            ("overlay_group_id", "_exp_ov_gid", "overlay_group_id"),
            ("overlay_development_fold", "_exp_ov_fold", "overlay_development_fold"),
            ("v1_split_group_id", "_exp_v1_gid", "v1_split_group_id"),
            ("v1_development_fold", "_exp_v1_fold", "v1_development_fold"),
        ):
            if prov_chk[exp_c].isna().any() or not (prov_chk[act_c].astype(str) == prov_chk[exp_c].astype(str)).all():
                raise OOFLeakageError(f"OOF teacher provenance mismatch against frozen assignments on '{lbl}'.")

    return {
        "status": "passed",
        "is_zero_shot_native": bool(is_zero_shot_native),
        "group_key": group_key,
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


def audit_nested_oof_teacher_predictions(
    nested_df: pd.DataFrame,
    split_assignments_df: pd.DataFrame,
    outer_fold: int,
    teacher_fit_groups_by_inner_fold: dict[int, set[str]],
    *,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
) -> dict[str, Any]:
    """Verify nested teacher OOF predictions for student outer fold `outer_fold` have zero cross-fold leakage.

    Guarantees:
    1. Zero `locked_test` rows anywhere.
    2. Every teacher fit set used to generate soft targets for student outer fold `outer_fold`
       excludes ALL `group_key`, `hard_group_id`, and `session_cluster_id` values belonging
       to `outer_fold` (the student's held-out evaluation fold).
    3. Every predicted row is out-of-sample with respect to the inner teacher fit set that produced it.
    """
    required_cols = {"instance_id", "outer_fold", "inner_fold", "start_s", "end_s", "teacher_checkpoint_sha256", "fitted_head_sha256"}
    missing = [c for c in required_cols if c not in nested_df.columns]
    if missing:
        raise ValueError(f"Nested OOF teacher table missing required columns: {missing}")

    sub = nested_df[nested_df["outer_fold"].astype(int) == int(outer_fold)].copy()
    if sub.empty:
        raise OOFLeakageError(f"No nested teacher OOF predictions found for student outer_fold={outer_fold}.")

    if group_key not in split_assignments_df.columns or fold_col not in split_assignments_df.columns:
        raise OOFLeakageError(
            f"split_assignments_df missing required overlay/grouping columns: ({group_key!r}, {fold_col!r})."
        )
    sa_cols = ["instance_id", group_key, "split_role", fold_col]
    if "formal_use_status" in split_assignments_df.columns:
        sa_cols.append("formal_use_status")
    for opt in ("hard_group_id", "session_cluster_id", "overlay_group_id"):
        if opt in split_assignments_df.columns and opt not in sa_cols:
            sa_cols.append(opt)
    sa_sub = split_assignments_df[sa_cols].rename(
        columns={fold_col: "_sa_development_fold", group_key: "_sa_group_id"}
    ).copy()
    if "formal_use_status" in sa_sub.columns:
        sa_sub = sa_sub[sa_sub["formal_use_status"].astype(str) == "permitted"].copy()
    sa_sub = sa_sub[sa_sub["split_role"].astype(str).isin({"train", "validation"})].copy()
    sa_sub = sa_sub[sa_sub["_sa_development_fold"].astype(int) >= 0]
    joined = sub.merge(sa_sub, on="instance_id", how="left", validate="many_to_one")
    if joined["_sa_group_id"].isna().any():
        raise OOFLeakageError("Nested OOF teacher table contains instance_id(s) absent from split_assignments.")
    if (joined["split_role"].astype(str) == "locked_test").any():
        raise OOFLeakageError("locked_test rows detected in nested OOF teacher distillation targets!")
    if (joined["_sa_development_fold"].astype(int) == int(outer_fold)).any():
        raise OOFLeakageError(
            f"Nested OOF teacher table for outer_fold={outer_fold} contains held-out outer_fold instances as targets."
        )
    if (joined["inner_fold"].astype(int) != joined["_sa_development_fold"].astype(int)).any():
        raise OOFLeakageError(
            f"Nested OOF teacher table for outer_fold={outer_fold} has inner_fold disagreeing with frozen split_assignments."
        )

    expected_fold_ids = set(sa_sub["_sa_development_fold"].astype(int).unique()) - {int(outer_fold)}
    actual_fold_ids = set(sub["inner_fold"].astype(int).unique())
    if actual_fold_ids != expected_fold_ids or set(int(f) for f in teacher_fit_groups_by_inner_fold) != expected_fold_ids:
        raise OOFLeakageError(
            f"Nested OOF fold coverage mismatch for outer_fold={outer_fold}: "
            f"expected_inner_folds={sorted(expected_fold_ids)}, predictions={sorted(actual_fold_ids)}, "
            f"fit_records={sorted(int(f) for f in teacher_fit_groups_by_inner_fold)}."
        )
    prob_cols = [c for c in nested_df.columns if str(c).startswith("prob_")]
    if not prob_cols:
        raise OOFLeakageError("Nested OOF teacher table has no target probability columns.")
    probs = nested_df[prob_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all() or bool(((probs < 0.0) | (probs > 1.0)).any()):
        raise OOFLeakageError("Nested OOF teacher probabilities must be finite values in [0.0, 1.0].")
    if not np.isfinite(joined["start_s"].to_numpy(dtype=np.float64)).all() or not np.isfinite(
        joined["end_s"].to_numpy(dtype=np.float64)
    ).all() or bool((joined["end_s"].astype(float) <= joined["start_s"].astype(float)).any()):
        raise OOFLeakageError("Nested OOF teacher timestamps must be finite intervals with end_s > start_s.")
    if "window_id" not in sub.columns or sub["window_id"].astype(str).str.strip().eq("").any():
        raise OOFLeakageError("Nested OOF teacher rows require non-empty window_id values.")
    if sub.duplicated(["outer_fold", "window_id"]).any():
        raise OOFLeakageError("Nested OOF teacher table contains duplicate window_id rows within an outer fold.")

    outer_rows = sa_sub[sa_sub["_sa_development_fold"].astype(int) == int(outer_fold)]
    outer_split_groups = set(outer_rows["_sa_group_id"].astype(str))
    sa_by_sg = sa_sub.groupby("_sa_group_id", sort=False)
    outer_hard_groups = set(outer_rows["hard_group_id"].astype(str)) if "hard_group_id" in outer_rows.columns else set()
    outer_session_groups = set(outer_rows["session_cluster_id"].astype(str)) if "session_cluster_id" in outer_rows.columns else set()

    for inner_f, fit_groups in teacher_fit_groups_by_inner_fold.items():
        expected_fit = set(
            sa_sub.loc[
                (sa_sub["_sa_development_fold"].astype(int) != int(outer_fold))
                & (sa_sub["_sa_development_fold"].astype(int) != int(inner_f)),
                "_sa_group_id",
            ].astype(str)
        )
        fg = {str(g) for g in fit_groups}
        ov_sg = fg & outer_split_groups
        if ov_sg:
            raise OOFLeakageError(
                f"Cross-fold teacher leakage! outer_fold={outer_fold}, inner_fold={inner_f} fit set contains "
                f"{len(ov_sg)} held-out outer {group_key}(s): {sorted(ov_sg)[:5]}"
            )
        if fg != expected_fit:
            raise OOFLeakageError(
                f"Nested OOF fit groups are not the exact frozen assignment for outer_fold={outer_fold}, "
                f"inner_fold={inner_f}: missing={len(expected_fit - fg)}, extra={len(fg - expected_fit)}."
            )
        if outer_hard_groups:
            fit_hg = {str(h) for g in fg if g in sa_by_sg.groups for h in sa_by_sg.get_group(g)["hard_group_id"].astype(str)}
            ov_hg = fit_hg & outer_hard_groups
            if ov_hg:
                raise OOFLeakageError(
                    f"Cross-fold teacher leakage on hard_group_id for outer_fold={outer_fold}, inner_fold={inner_f}: "
                    f"{len(ov_hg)} shared group(s)."
                )
        if outer_session_groups:
            fit_sc = {str(s) for g in fg if g in sa_by_sg.groups for s in sa_by_sg.get_group(g)["session_cluster_id"].astype(str)}
            ov_sc = fit_sc & outer_session_groups
            if ov_sc:
                raise OOFLeakageError(
                    f"Cross-fold teacher leakage on session_cluster_id for outer_fold={outer_fold}, inner_fold={inner_f}: "
                    f"{len(ov_sc)} shared cluster(s)."
                )

        expected_instances = set(
            sa_sub.loc[sa_sub["_sa_development_fold"].astype(int) == int(inner_f), "instance_id"].astype(str)
        )
        actual_instances = set(
            sub.loc[sub["inner_fold"].astype(int) == int(inner_f), "instance_id"].astype(str)
        )
        if actual_instances != expected_instances:
            raise OOFLeakageError(
                f"Nested OOF prediction group coverage mismatch for outer_fold={outer_fold}, inner_fold={inner_f}: "
                f"missing={len(expected_instances - actual_instances)}, extra={len(actual_instances - expected_instances)}."
            )
        head_shas = set(sub.loc[sub["inner_fold"].astype(int) == int(inner_f), "fitted_head_sha256"].astype(str))
        if len(head_shas) != 1 or any(not _is_valid_sha256_hex(h) for h in head_shas):
            raise OOFLeakageError(
                f"Nested OOF inner fold {inner_f} must bind exactly one valid SHA-256 checkpoint identity."
            )
        teacher_shas = set(sub.loc[sub["inner_fold"].astype(int) == int(inner_f), "teacher_checkpoint_sha256"].astype(str))
        if len(teacher_shas) != 1 or any(not _is_valid_sha256_hex(h) for h in teacher_shas):
            raise OOFLeakageError(
                f"Nested OOF inner fold {inner_f} must bind exactly one valid teacher_checkpoint_sha256."
            )

    for iid_v, inf_f, sg_v in zip(
        joined["instance_id"].astype(str),
        joined["inner_fold"].astype(int),
        joined["_sa_group_id"].astype(str),
    ):
        fg = teacher_fit_groups_by_inner_fold.get(inf_f)
        if fg is None:
            raise OOFLeakageError(f"Missing nested teacher fit group record for (outer_fold={outer_fold}, inner_fold={inf_f}).")
        if sg_v in fg:
            raise OOFLeakageError(
                f"In-sample nested teacher leakage! instance_id={iid_v} ({group_key}={sg_v}) "
                f"was inside fit set for (outer_fold={outer_fold}, inner_fold={inf_f})."
            )

    if group_key == "overlay_group_id" or fold_col == "overlay_development_fold":
        for req_ov in ("overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"):
            if req_ov not in sub.columns:
                raise OOFLeakageError(
                    f"Nested OOF teacher table under overlay v2 is missing required provenance column '{req_ov}'."
                )
        if "split_group_id" not in split_assignments_df.columns or "development_fold" not in split_assignments_df.columns:
            raise OOFLeakageError(
                "split_assignments_df missing original Dataset v1 columns ('split_group_id', 'development_fold') "
                "required to verify nested OOF v2 provenance."
            )
        cols = ["development_fold", "inner_fold", "outer_fold", "overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"]
        if sub[cols].isna().any().any() or not sub["development_fold"].eq(sub["overlay_development_fold"]).all() or not sub["inner_fold"].eq(sub["development_fold"]).all() or sub["outer_fold"].eq(sub["inner_fold"]).any():
            raise OOFLeakageError("Nested OOF active fold aliases or provenance mismatch.")
        if sub.duplicated(["outer_fold", "window_id"]).any():
            raise OOFLeakageError("Duplicate nested OOF window provenance.")
        prov_chk = sub[
            ["instance_id", "overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"]
        ].merge(
            split_assignments_df[
                ["instance_id", "overlay_group_id", "overlay_development_fold", "split_group_id", "development_fold"]
            ].rename(
                columns={
                    "overlay_group_id": "_exp_ov_gid",
                    "overlay_development_fold": "_exp_ov_fold",
                    "split_group_id": "_exp_v1_gid",
                    "development_fold": "_exp_v1_fold",
                }
            ),
            on="instance_id",
            how="left",
            validate="many_to_one",
        )
        for act_c, exp_c, lbl in (
            ("overlay_group_id", "_exp_ov_gid", "overlay_group_id"),
            ("overlay_development_fold", "_exp_ov_fold", "overlay_development_fold"),
            ("v1_split_group_id", "_exp_v1_gid", "v1_split_group_id"),
            ("v1_development_fold", "_exp_v1_fold", "v1_development_fold"),
        ):
            if prov_chk[exp_c].isna().any() or not (prov_chk[act_c].astype(str) == prov_chk[exp_c].astype(str)).all():
                raise OOFLeakageError(f"Nested OOF teacher provenance mismatch against frozen assignments on '{lbl}'.")

    return {
        "status": "passed",
        "outer_fold": int(outer_fold),
        "group_key": group_key,
        "fold_col": fold_col,
        "rows_audited": int(len(joined)),
        "unique_instances": int(joined["instance_id"].nunique()),
        "inner_folds_present": sorted(int(f) for f in joined["inner_fold"].unique()),
    }


def masked_distillation_bce_numpy(
    student_logits: np.ndarray,
    teacher_probs: np.ndarray,
    alignment_mask: np.ndarray,
    temperature: float = 1.0,
    target_mask: np.ndarray | None = None,
    eps: float = 1e-6,
) -> float:
    """Hinton-style temperature-softened masked binary distillation BCE.

    Softens BOTH student logits and teacher probabilities (converted from T=1 probs via logit)
    by the same temperature `tau`, scales by `tau**2`, and applies both window alignment mask
    and optional per-target student label mask so unknown targets are never supervised.
    """
    tau = float(temperature)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"Distillation temperature must be positive and finite; got {temperature!r}.")
    z_s = np.asarray(student_logits, dtype=np.float64)
    p_t = np.asarray(teacher_probs, dtype=np.float64)
    if not np.all(np.isfinite(p_t)):
        raise ValueError("Distillation teacher_probs contains non-finite values.")
    if float(p_t.min()) < 0.0 or float(p_t.max()) > 1.0:
        raise ValueError("Distillation teacher_probs must lie in [0.0, 1.0].")
    p_clamped = np.clip(p_t, float(eps), 1.0 - float(eps))
    z_t = np.log(p_clamped / (1.0 - p_clamped))
    q_soft = 1.0 / (1.0 + np.exp(-z_t / tau))

    z = z_s / tau
    m = np.asarray(alignment_mask, dtype=np.float64)
    if m.ndim == 1:
        m = m[:, None]
    eff_m = np.broadcast_to(m, z.shape).astype(np.float64, copy=True)
    if target_mask is not None:
        tm = np.asarray(target_mask, dtype=np.float64)
        if tm.ndim == 1:
            tm = tm[None, :]
        eff_m = eff_m * np.broadcast_to(tm, z.shape)
    bce = np.maximum(z, 0.0) - z * q_soft + np.log1p(np.exp(-np.abs(z)))
    denom = float(eff_m.sum())
    if denom <= 0.0:
        return 0.0
    return float((bce * eff_m).sum() / denom) * (tau**2)
