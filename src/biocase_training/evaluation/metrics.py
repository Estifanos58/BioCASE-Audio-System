"""Evaluation metrics, cluster bootstrap, paired shortcut gate, cohort checks, and locked-test guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score


class LockedTestGuardError(PermissionError):
    """Raised when locked_test data is accessed outside the pre-registered one-shot final event."""


def assert_locked_test_excluded(split_roles: pd.Series, context: str) -> None:
    """Fail-closed guard ensuring locked_test rows never enter training, tuning, or calibration."""
    bad = int((split_roles.astype(str) == "locked_test").sum())
    if bad > 0:
        raise LockedTestGuardError(f"locked_test leakage blocked in '{context}': {bad} locked_test row(s) detected.")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute binned Expected Calibration Error with explicit sample-size caveat."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = y.size
    if n == 0:
        return {"ece": None, "n_bins": n_bins, "n_samples": 0, "caveat": "no_samples"}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(sel.sum())
        if cnt == 0:
            continue
        acc = float(y[sel].mean())
        conf = float(p[sel].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins_info.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": cnt, "mean_pred": round(conf, 4), "emp_rate": round(acc, 4)})
    return {
        "ece": round(float(ece), 5),
        "n_bins": int(n_bins),
        "n_samples": n,
        "caveat": "binned_ece_sensitive_to_bin_count_and_low_sample_size" if n < 200 else "binned_ece_with_fixed_bins",
        "bins": bins_info,
    }


def compute_binary_target_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_groups: int | None = None,
    eligible_hours: float | None = None,
) -> dict[str, Any]:
    """Compute AP, ROC-AUC, Brier, ECE, P/R/F1/specificity, prevalence, and confusion counts."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape:
        raise ValueError(f"y_true and y_prob must be same-length 1D arrays; got {y.shape} and {p.shape}.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must contain only binary 0/1 labels.")
    if not np.isfinite(p).all() or bool(((p < 0.0) | (p > 1.0)).any()):
        raise ValueError("y_prob must contain finite probabilities in [0.0, 1.0].")
    if not np.isfinite(float(threshold)) or not 0.0 <= float(threshold) <= 1.0:
        raise ValueError(f"threshold must be finite and in [0.0, 1.0]; got {threshold!r}.")
    n = int(y.size)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if n == 0 or pos == 0 or neg == 0:
        return {
            "status": "single_class_or_empty_not_discrimination_metric",
            "n_instances": n,
            "n_groups": n_groups,
            "eligible_hours": round(float(eligible_hours), 4) if eligible_hours is not None else None,
            "positives": pos,
            "negatives": neg,
            "prevalence": round(float(pos / n), 5) if n > 0 else None,
            "average_precision": None,
            "roc_auc": None,
            "brier_score": None,
            "ece": None,
            "threshold": float(threshold),
            "precision": None,
            "recall": None,
            "f1": None,
            "specificity": None,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }

    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    ece_obj = compute_ece(y, p, n_bins=10)
    return {
        "status": "ok",
        "n_instances": n,
        "n_groups": n_groups,
        "eligible_hours": round(float(eligible_hours), 4) if eligible_hours is not None else None,
        "positives": pos,
        "negatives": neg,
        "prevalence": round(float(pos / n), 5),
        "average_precision": round(float(average_precision_score(y, p)), 5),
        "roc_auc": round(float(roc_auc_score(y, p)), 5),
        "brier_score": round(float(brier_score_loss(y, np.clip(p, 0.0, 1.0))), 5),
        "ece": ece_obj["ece"],
        "ece_caveat": ece_obj["caveat"],
        "threshold": float(threshold),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y, pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 5),
        "specificity": round(spec, 5),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def select_oof_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    split_roles: pd.Series | None = None,
    method: str = "max_f1",
) -> float:
    """Select decision threshold strictly on development OOF predictions (NEVER locked_test!)."""
    if split_roles is not None:
        assert_locked_test_excluded(split_roles, "select_oof_threshold")
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    if y.size == 0 or (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return 0.5
    grid = np.linspace(0.05, 0.95, 91)
    best_t, best_s = 0.5, -1.0
    pos_mask = y == 1
    neg_mask = ~pos_mask
    for t in grid:
        pred_pos = p >= t
        if method == "max_f1":
            tp = float((pred_pos & pos_mask).sum())
            fp = float((pred_pos & neg_mask).sum())
            fn = float((~pred_pos & pos_mask).sum())
            denom = 2.0 * tp + fp + fn
            score = (2.0 * tp / denom) if denom > 0.0 else 0.0
        elif method == "youden_j":
            tp = float((pred_pos & pos_mask).sum())
            fn = float((~pred_pos & pos_mask).sum())
            tn = float((~pred_pos & neg_mask).sum())
            fp = float((pred_pos & neg_mask).sum())
            tpr = tp / max(1.0, tp + fn)
            fpr = fp / max(1.0, fp + tn)
            score = tpr - fpr
        else:
            raise ValueError(f"Unsupported threshold selection method: {method}")
        if score > best_s:
            best_s = score
            best_t = float(t)
    return round(best_t, 4)


def compute_nested_oof_threshold_metrics(
    target_df: pd.DataFrame,
    method: str = "max_f1",
    n_groups: int | None = None,
    eligible_hours: float | None = None,
    fold_col: str = "development_fold",
) -> dict[str, Any]:
    """Compute binary target metrics with nested out-of-fold threshold selection.

    Avoids evaluating precision/recall/F1/specificity at a threshold fit on the same OOF rows:
    for each held-out fold `f`, fits threshold `th_f` strictly on `fold != f` and evaluates on `fold == f`.
    Also returns `deployment_threshold` (fit on all dev OOF rows for permit freezing, NOT used for eval).
    """
    if "split_roles" in target_df.columns:
        assert_locked_test_excluded(target_df["split_roles"], "compute_nested_oof_threshold_metrics")
    if "split_role" in target_df.columns:
        assert_locked_test_excluded(target_df["split_role"], "compute_nested_oof_threshold_metrics")

    y_all = target_df["y"].to_numpy(dtype=np.int64)
    p_all = target_df["prob"].to_numpy(dtype=np.float64)
    deploy_th = select_oof_threshold(y_all, p_all, split_roles=target_df.get("split_role"), method=method)

    base = compute_binary_target_metrics(
        y_all,
        p_all,
        threshold=deploy_th,
        n_groups=n_groups,
        eligible_hours=eligible_hours,
    )
    if fold_col in target_df.columns:
        fold_num = pd.to_numeric(target_df[fold_col], errors="coerce")
        if fold_num.isna().any() or not fold_num.eq(np.floor(fold_num)).all():
            raise ValueError(f"Column '{fold_col}' must contain integer fold assignments.")
        fold_vals = fold_num.to_numpy(dtype=np.int64)
        if bool((fold_vals < 0).any()):
            folds = []
        else:
            folds = sorted(int(f) for f in np.unique(fold_vals))
    else:
        fold_vals = np.array([], dtype=np.int64)
        folds = []
    if len(folds) < 2 or base["status"] != "ok":
        if base["status"] == "ok":
            base.update(
                {
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "specificity": None,
                    "tp": None,
                    "fp": None,
                    "tn": None,
                    "fn": None,
                }
            )
        return {
            **base,
            "threshold_eval_mode": "unavailable_insufficient_folds",
            "threshold_method": method,
            "deployment_threshold": deploy_th,
            "nested_oof_thresholds_by_fold": {},
        }

    nested_preds = np.zeros_like(y_all, dtype=np.int64)
    nested_ths: dict[str, float] = {}
    has_group_col = "split_group_id" in target_df.columns
    for f in folds:
        val_m = fold_vals == f
        tr_m = ~val_m
        if has_group_col:
            tr_groups = set(target_df.loc[tr_m, "split_group_id"].astype(str))
            val_groups = set(target_df.loc[val_m, "split_group_id"].astype(str))
            ov = tr_groups & val_groups
            if ov:
                raise ValueError(
                    f"Threshold evaluation group leakage across fold {f}: {len(ov)} shared split_group_id(s)."
                )
        th_f = select_oof_threshold(
            y_all[tr_m],
            p_all[tr_m],
            split_roles=target_df.loc[tr_m, "split_role"] if "split_role" in target_df.columns else None,
            method=method,
        )
        nested_ths[str(f)] = th_f
        nested_preds[val_m] = (p_all[val_m] >= th_f).astype(np.int64)

    tp = int(((nested_preds == 1) & (y_all == 1)).sum())
    fp = int(((nested_preds == 1) & (y_all == 0)).sum())
    tn = int(((nested_preds == 0) & (y_all == 0)).sum())
    fn = int(((nested_preds == 0) & (y_all == 1)).sum())
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        **base,
        "threshold_eval_mode": "nested_out_of_fold",
        "threshold_method": method,
        "deployment_threshold": deploy_th,
        "nested_oof_thresholds_by_fold": nested_ths,
        "precision": round(float(precision_score(y_all, nested_preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y_all, nested_preds, zero_division=0)), 5),
        "f1": round(float(f1_score(y_all, nested_preds, zero_division=0)), 5),
        "specificity": round(spec, 5),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def _fast_average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact tie-aware match to sklearn.metrics.average_precision_score without wrapper overhead."""
    y = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    total_pos = float(y.sum())
    if total_pos <= 0.0:
        return 0.0
    desc = np.argsort(s, kind="mergesort")[::-1]
    s_sorted = s[desc]
    y_sorted = y[desc]
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[distinct]
    fps = (1.0 + distinct) - tps
    prec = tps / (tps + fps)
    rec = tps / total_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def cluster_bootstrap_macro_ap(
    df: pd.DataFrame,
    prob_col: str,
    y_col: str = "y",
    target_col: str = "target_id",
    group_col: str = "split_group_id",
    replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 202604,
) -> dict[str, Any]:
    """Cluster bootstrap over `split_group_id` for macro & per-target AP confidence intervals."""
    groups = sorted(df[group_col].astype(str).unique().tolist())
    n_g = len(groups)
    if n_g < 2:
        return {"status": "insufficient_groups", "n_groups": n_g, "replicates_valid": 0}

    targets = sorted(df[target_col].astype(str).unique().tolist())
    # Pre-index rows per group for fast resampling
    grp_rows: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for g, gdf in df.groupby(group_col, sort=True):
        entry: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t, tdf in gdf.groupby(target_col, sort=True):
            entry[str(t)] = (tdf[y_col].to_numpy(dtype=np.int64), tdf[prob_col].to_numpy(dtype=np.float64))
        grp_rows[str(g)] = entry

    rng = np.random.default_rng(int(seed))
    macro_samples: list[float] = []
    per_t_samples: dict[str, list[float]] = {t: [] for t in targets}

    for _ in range(int(replicates)):
        sampled = rng.integers(0, n_g, size=n_g)
        t_aps: list[float] = []
        for t in targets:
            ys: list[np.ndarray] = []
            ps: list[np.ndarray] = []
            for gi in sampled:
                tup = grp_rows[groups[int(gi)]].get(t)
                if tup is not None:
                    ys.append(tup[0])
                    ps.append(tup[1])
            if not ys:
                continue
            y_all = np.concatenate(ys)
            p_all = np.concatenate(ps)
            if (y_all == 1).sum() == 0 or (y_all == 0).sum() == 0:
                continue
            ap = _fast_average_precision_np(y_all, p_all)
            t_aps.append(ap)
            per_t_samples[t].append(ap)
        if len(t_aps) == len(targets):
            macro_samples.append(float(np.mean(t_aps)))

    alpha = (1.0 - float(confidence_level)) / 2.0
    def _ci(vals: list[float]) -> dict[str, Any]:
        if len(vals) < 10:
            return {"mean": None, "ci_low": None, "ci_high": None, "replicates_valid": len(vals)}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 5),
            "ci_low": round(float(np.quantile(arr, alpha)), 5),
            "ci_high": round(float(np.quantile(arr, 1.0 - alpha)), 5),
            "replicates_valid": int(arr.size),
        }

    return {
        "status": "ok" if len(macro_samples) >= 10 else "insufficient_valid_replicates",
        "cluster_key": group_col,
        "confidence_level": float(confidence_level),
        "n_groups": n_g,
        "replicates_requested": int(replicates),
        "macro_ap": _ci(macro_samples),
        "per_target_ap": {t: _ci(per_t_samples[t]) for t in targets},
    }


def paired_cluster_bootstrap_delta_ap(
    df: pd.DataFrame,
    model_prob_col: str,
    baseline_prob_col: str,
    y_col: str = "y",
    target_col: str = "target_id",
    group_col: str = "split_group_id",
    replicates: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 202604,
) -> dict[str, Any]:
    """Paired cluster-bootstrap CI for (model macro-AP - baseline macro-AP) on identical examples/groups."""
    groups = sorted(df[group_col].astype(str).unique().tolist())
    n_g = len(groups)
    targets = sorted(df[target_col].astype(str).unique().tolist())
    if n_g < 2:
        return {"status": "insufficient_groups", "n_groups": n_g}

    grp_rows: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for g, gdf in df.groupby(group_col, sort=True):
        entry: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for t, tdf in gdf.groupby(target_col, sort=True):
            entry[str(t)] = (
                tdf[y_col].to_numpy(dtype=np.int64),
                tdf[model_prob_col].to_numpy(dtype=np.float64),
                tdf[baseline_prob_col].to_numpy(dtype=np.float64),
            )
        grp_rows[str(g)] = entry

    rng = np.random.default_rng(int(seed))
    deltas: list[float] = []
    for _ in range(int(replicates)):
        sampled = rng.integers(0, n_g, size=n_g)
        m_aps: list[float] = []
        b_aps: list[float] = []
        for t in targets:
            ys, pm, pb = [], [], []
            for gi in sampled:
                tup = grp_rows[groups[int(gi)]].get(t)
                if tup is not None:
                    ys.append(tup[0])
                    pm.append(tup[1])
                    pb.append(tup[2])
            if not ys:
                continue
            y_all = np.concatenate(ys)
            if (y_all == 1).sum() == 0 or (y_all == 0).sum() == 0:
                continue
            m_aps.append(_fast_average_precision_np(y_all, np.concatenate(pm)))
            b_aps.append(_fast_average_precision_np(y_all, np.concatenate(pb)))
        if len(m_aps) == len(targets) and len(b_aps) == len(targets):
            deltas.append(float(np.mean(m_aps) - np.mean(b_aps)))

    alpha = (1.0 - float(confidence_level)) / 2.0
    if len(deltas) < 10:
        return {"status": "insufficient_valid_replicates", "replicates_valid": len(deltas)}
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "status": "ok",
        "cluster_key": group_col,
        "confidence_level": float(confidence_level),
        "replicates_valid": int(arr.size),
        "delta_macro_ap_mean": round(float(arr.mean()), 5),
        "delta_ci_low": round(float(np.quantile(arr, alpha)), 5),
        "delta_ci_high": round(float(np.quantile(arr, 1.0 - alpha)), 5),
    }


def evaluate_shortcut_gate(
    paired_delta: dict[str, Any],
    practical_delta_macro_ap: float | None,
    require_ci_lower_above_margin: bool = True,
) -> dict[str, Any]:
    """Apply pre-registered Section 9.6 shortcut pass/fail rule (fail-closed if margin unset)."""
    if practical_delta_macro_ap is None:
        return {
            "status": "inconclusive_margin_unset",
            "passed": False,
            "reason": "shortcut_gate.practical_delta_macro_ap is unset; owner must set after Phase 1.5.",
        }
    if paired_delta.get("status") != "ok":
        return {"status": "inconclusive_insufficient_replicates", "passed": False, "reason": str(paired_delta.get("status"))}
    val = float(paired_delta["delta_ci_low"] if require_ci_lower_above_margin else paired_delta["delta_macro_ap_mean"])
    passed = val > float(practical_delta_macro_ap)
    return {
        "status": "passed" if passed else "failed_shortcut_gate",
        "passed": passed,
        "compared_value": val,
        "criterion": "paired_ci_low > margin" if require_ci_lower_above_margin else "paired_mean > margin",
        "margin": float(practical_delta_macro_ap),
    }


def evaluate_full_and_candidate_clean(
    eval_df: pd.DataFrame,
    prob_col: str,
    candidate_excluded_ids: set[str],
    thresholds: dict[str, float] | None = None,
    y_col: str = "y",
    target_col: str = "target_id",
    group_col: str = "split_group_id",
) -> dict[str, Any]:
    """Compute BOTH full-set and candidate-overlap-excluded sensitivity metrics (Section 9.7)."""
    th_map = thresholds or {}

    def _run(sub: pd.DataFrame) -> dict[str, Any]:
        per_t: dict[str, Any] = {}
        aps: list[float] = []
        for t in sorted(sub[target_col].astype(str).unique().tolist()):
            tdf = sub[sub[target_col] == t]
            dur_h = float(tdf["decoded_duration_s"].fillna(0.0).sum() / 3600.0) if "decoded_duration_s" in tdf.columns else None
            m = compute_binary_target_metrics(
                tdf[y_col].to_numpy(dtype=np.int64),
                tdf[prob_col].to_numpy(dtype=np.float64),
                threshold=float(th_map.get(t, 0.5)),
                n_groups=int(tdf[group_col].nunique()) if len(tdf) else 0,
                eligible_hours=dur_h,
            )
            per_t[t] = m
            if m["average_precision"] is not None:
                aps.append(float(m["average_precision"]))
        return {
            "rows": int(len(sub)),
            "unique_instances": int(sub["instance_id"].nunique()) if "instance_id" in sub.columns else None,
            "unique_groups": int(sub[group_col].nunique()) if len(sub) else 0,
            "macro_average_precision": round(float(np.mean(aps)), 5) if aps else None,
            "per_target": per_t,
        }

    full_res = _run(eval_df)
    clean_df = eval_df[~eval_df["instance_id"].astype(str).isin(candidate_excluded_ids)]
    clean_res = _run(clean_df)
    return {
        "full_set": full_res,
        "candidate_overlap_excluded_sensitivity": clean_res,
        "excluded_instance_count": int(len(set(eval_df["instance_id"].astype(str)) & candidate_excluded_ids)),
        "note": "candidate-overlap-excluded is a sensitivity check, NOT proof of source independence.",
    }


def compute_cohort_metrics(
    eval_df: pd.DataFrame,
    prob_col: str,
    cohort_col: str = "source_cohort",
    y_col: str = "y",
    target_col: str = "target_id",
    thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Report cohort-level metrics strictly marking single-class cohorts as non-discrimination coverage."""
    rows: list[dict[str, Any]] = []
    for (cohort, tid), g in eval_df.groupby([cohort_col, target_col], sort=True):
        m = compute_binary_target_metrics(
            g[y_col].to_numpy(dtype=np.int64),
            g[prob_col].to_numpy(dtype=np.float64),
            threshold=float(thresholds[str(tid)]) if thresholds is not None else 0.5,
            n_groups=int(g["split_group_id"].nunique()) if "split_group_id" in g.columns else None,
        )
        rows.append({"source_cohort": str(cohort), "target_id": str(tid), **m})
    return rows


@dataclass(frozen=True)
class FinalLockedTestPermit:
    """Pre-registered freeze record required before running the one-shot locked-test evaluation."""

    code_fingerprint: str
    model_checkpoint_sha256: str
    preprocessing_fingerprint: str
    label_policy_sha256: str
    selection_policy_sha256: str
    thresholds_by_target: dict[str, float]
    preregistered_at_utc: str
    owner_confirmed_one_shot: bool = False
    dataset_release_id: str | None = None
    dataset_manifest_sha256: str | None = None
    dataset_schema_version: str | None = None
    model_architecture: str | None = None
    model_config_sha256: str | None = None

    def validate(self) -> None:
        if not self.owner_confirmed_one_shot:
            raise LockedTestGuardError("Locked-test evaluation blocked: owner_confirmed_one_shot is false.")
        for name, val in (
            ("code_fingerprint", self.code_fingerprint),
            ("model_checkpoint_sha256", self.model_checkpoint_sha256),
            ("preprocessing_fingerprint", self.preprocessing_fingerprint),
            ("label_policy_sha256", self.label_policy_sha256),
            ("selection_policy_sha256", self.selection_policy_sha256),
            ("preregistered_at_utc", self.preregistered_at_utc),
        ):
            if not str(val).strip():
                raise LockedTestGuardError(f"Locked-test evaluation blocked: missing pre-registered '{name}'.")
        for name, val in (
            ("dataset_release_id", self.dataset_release_id),
            ("dataset_manifest_sha256", self.dataset_manifest_sha256),
            ("dataset_schema_version", self.dataset_schema_version),
            ("model_architecture", self.model_architecture),
            ("model_config_sha256", self.model_config_sha256),
        ):
            if not str(val or "").strip():
                raise LockedTestGuardError(f"Locked-test evaluation blocked: missing pre-registered '{name}'.")


def cross_target_diagnostics(oof: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare scores on observed positives with jointly observed labels only."""
    required = {"instance_id", "target_id", "y", "prob", "source_cohort"}
    if not required.issubset(oof.columns):
        raise ValueError("Cross-target diagnostics require labeled OOF rows.")
    if oof.duplicated(["instance_id", "target_id"]).any():
        raise ValueError("Duplicate instance/target rows in cross-target diagnostics.")
    rows = []
    for cohort, group in [("pooled", oof), *list(oof.groupby("source_cohort", sort=True))]:
        for target, positives in group[group["y"] == 1].groupby("target_id"):
            for other in sorted(group["target_id"].unique()):
                if other == target:
                    continue
                paired = positives[["instance_id"]].merge(
                    group[group["target_id"] == other][["instance_id", "y", "prob"]],
                    on="instance_id", validate="one_to_one")
                rows.append({"cohort": str(cohort), "positive_target": str(target),
                             "other_target": str(other), "jointly_observed": len(paired),
                             "other_positive": int((paired["y"] == 1).sum()),
                             "other_negative": int((paired["y"] == 0).sum()),
                             "mean_other_score": float(paired["prob"].mean()) if len(paired) else None})
    return rows
