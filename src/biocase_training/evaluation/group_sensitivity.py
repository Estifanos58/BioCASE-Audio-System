"""Development-only paired group bootstrap for recording and group-balanced AP."""
from __future__ import annotations

import numpy as np
import pandas as pd
from biocase_training.labels.policy import DEFAULT_TARGETS


def _weighted_ap(y, score, weights):
    """Average precision for each row of weights, with sklearn-compatible score ties."""
    order = np.argsort(-score, kind="stable")
    s, labels, w = score[order], y[order], weights[:, order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.cumsum(w * labels, axis=1)[:, ends]
    total = np.cumsum(w, axis=1)[:, ends]
    increments = np.diff(np.c_[np.zeros(len(tp)), tp], axis=1)
    precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
    positives = tp[:, -1]
    negatives = total[:, -1] - positives
    return np.divide((precision * increments).sum(axis=1), positives,
                     out=np.full(len(tp), np.nan), where=(positives > 0) & (negatives > 0))


def group_balanced_sensitivity(frame: pd.DataFrame, *, replicates=1000, seed=202604):
    """Compare AP on identical eligible XC rows; resample whole groups jointly."""
    required = {"instance_id", "target_id", "overlay_group_id", "overlay_development_fold",
                "split_role", "source_cohort", "y", "prob"}
    if not required.issubset(frame) or frame.empty or replicates < 100:
        raise ValueError("Incomplete sensitivity input or bootstrap configuration.")
    if (frame[list(required)].isna().any().any() or frame.duplicated(["instance_id", "target_id"]).any()
            or not frame.split_role.isin(["train", "validation"]).all()
            or not frame.source_cohort.eq("xeno-canto").all() or not frame.y.isin([0, 1]).all()
            or not frame.overlay_development_fold.isin(range(5)).all()
            or not frame.prob.between(0, 1).all()
            or frame.groupby("overlay_group_id").overlay_development_fold.nunique().gt(1).any()
            or frame.groupby("instance_id").overlay_group_id.nunique().gt(1).any()):
        raise ValueError("Sensitivity requires unique, grouped, development-only XC OOF rows.")
    rng = np.random.default_rng(seed)
    results = []
    for fold in [None, *range(5)]:
        scope = frame if fold is None else frame[frame.overlay_development_fold.eq(fold)]
        if scope.empty:
            raise ValueError("Missing fold in sensitivity input.")
        if set(scope.target_id) != set(DEFAULT_TARGETS):
            raise ValueError("Sensitivity requires all three targets in every scope.")
        groups = sorted(scope.overlay_group_id.unique())
        index = {g: i for i, g in enumerate(groups)}
        # Shared draws preserve dependence between targets and between weighting schemes.
        draws = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=replicates)
        target_results, target_samples = [], []
        for target, rows in scope.groupby("target_id", sort=True):
            ids = rows.overlay_group_id.map(index).to_numpy()
            sizes = rows.groupby("overlay_group_id").size()
            inv = 1 / rows.overlay_group_id.map(sizes).to_numpy(dtype=float)
            y, score = rows.y.to_numpy(dtype=float), rows.prob.to_numpy(dtype=float)
            weights = draws[:, ids].astype(float)
            rw = _weighted_ap(y, score, np.vstack([np.ones(len(rows)), weights]))
            gb = _weighted_ap(y, score, np.vstack([inv, weights * inv]))
            target_samples.append((rw, gb))
            n = len(rows)
            result = {"target": str(target), "recordings": n, "groups": len(sizes),
                      "largest_group": int(sizes.max()), "top_five_share": float(sizes.nlargest(5).sum()/n),
                      "effective_groups": float(n*n/(sizes*sizes).sum())}
            result.update(_summarize_ap(rw, gb))
            target_results.append(result)
        results.append({"fold": fold, "targets": target_results,
                        "macro": _summarize_ap(np.mean([v[0] for v in target_samples], axis=0),
                                               np.mean([v[1] for v in target_samples], axis=0))})
    return {"metric": "average_precision", "seed": seed, "replicates": replicates,
            "weighting": "Within each target and scope, each recording receives 1 / eligible recordings in its group. "
                         "Whole groups are resampled with replacement; paired percentile 95% intervals.",
            "scope": "development XC shortcut sensitivity only; primary metric unchanged", "results": results}


def _summarize_ap(recording, balanced):
    valid = np.isfinite(recording[1:]) & np.isfinite(balanced[1:])
    def ci(values):
        return [float(x) for x in np.quantile(values[1:][valid], [0.025, 0.975])] if valid.any() else None
    def point(values):
        return float(values[0]) if np.isfinite(values[0]) else None
    return {"recording_ap": point(recording), "group_balanced_ap": point(balanced),
            "difference_balanced_minus_recording": point(balanced - recording),
            "recording_ci95": ci(recording), "balanced_ci95": ci(balanced),
            "difference_ci95": ci(balanced - recording), "valid_replicates": int(valid.sum())}
