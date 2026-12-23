"""Confounding-aware evaluation: within-Xeno-canto primary benchmark + separate cross-source tests.

Implements the BioCASE revised evaluation contract:
1. Primary species-discrimination benchmark: within-`xeno-canto` target vs clean-negative rows only.
2. Threshold selection: strictly derived from `xeno-canto` OOF predictions (nested OOF for unbiased
   within-XC thresholded metrics; XC-only deployment thresholds applied unchanged to cross-source tests).
3. Cross-source Rwandan recall test: per-species, `rwtrain` vs `rwtest`, and per-stream recall at
   XC-derived thresholds, with explicit `leave_node_out_supported=False` evidence boundaries
   (highlighting the single-stream Village Weaver cohort and unverified filename tokens).
4. Cross-source ESC-50 false-positive test: FPR, FP count, FP/hour, and per-class FP breakdown at
   XC-derived thresholds.
5. Pooled metrics: explicitly demoted to secondary diagnostic metadata (`is_headline_metric=False`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_nested_oof_threshold_metrics,
    select_oof_threshold,
)


PRIMARY_COHORT = "xeno-canto"
RW_COHORTS = ("rwtrain", "rwtest")
ESC50_COHORT = "esc50"


def assign_rw_stream_key(
    folder_category: str,
    raw_date_token: Any,
    raw_time_token: Any,
    raw_tail_token: Any,
    decoded_duration_s: float | None = None,
    raw_selection_token: Any = None,
) -> tuple[str, str]:
    """Assign a conservative species-scoped RW stream/burst key WITHOUT claiming node identity.

    Rules verified from Dataset v1 forensic audit (2026-12-23):
    - `raw_tail_token` has ZERO source-metadata confirmation (no embedded tags, no sidecars).
    - Bulk 3.0 s streams show independent `sel_01..N` resets, contiguous `dt_s=3..6s`, and
      cross-midnight continuity (`quelea tail=52` 240629->240630, `quelea tail=87` 240719->240720).
      These are grouped by **species-scoped** `rw_stream:<species>:tail=<tail>` to avoid merging
      birthday-paradox 2-digit collisions across species/dates (e.g. `bulbul 240629 tail=82` vs
      `quelea 240719 tail=82`).
    - Non-3.0 s outliers (`|duration - 3.0| > 0.05s`) represent anomalous variable-length crops;
      in Dataset v1 all 5 are consecutive `common_bulbul` selections `sel_193..199` at
      `240629 20:58:31..20:58:52` with 5 distinct `tail` tokens (`32, 35, 19, 55, 91`). They are
      grouped into `rw_burst:<species>:<date>:<HHMM>` so they cannot leak across splits.
    """
    cat = str(folder_category or "unknown").strip().lower()
    d_tok = "" if raw_date_token is None or pd.isna(raw_date_token) else str(raw_date_token).strip()
    t_tok = "" if raw_time_token is None or pd.isna(raw_time_token) else str(raw_time_token).strip()
    tail_tok = "" if raw_tail_token is None or pd.isna(raw_tail_token) else str(raw_tail_token).strip()
    _ = raw_selection_token

    dur_ok = decoded_duration_s is not None and pd.notna(decoded_duration_s)
    is_non_3s = bool(dur_ok and abs(float(decoded_duration_s) - 3.0) > 0.05)

    if is_non_3s and d_tok and len(t_tok) >= 4:
        hhmm = t_tok[:4]
        return f"rw_burst:{cat}:{d_tok}:{hhmm}", "unverified_non3s_burst_same_date_minute"
    if tail_tok:
        return f"rw_stream:{cat}:tail={tail_tok}", "unverified_species_scoped_tail_token"
    if d_tok:
        return f"rw_date:{cat}:{d_tok}", "unverified_species_date_fallback"
    return f"rw_unparsed:{cat}", "unverified_no_tokens"


def verify_rwandan_filename_tokens(meta_df: pd.DataFrame) -> dict[str, Any]:
    """Audit whether source metadata confirms RW filename tokens and measure stream/collision properties.

    Strictly metadata-only (does NOT read target labels or locked-test model outcomes).
    """
    if "raw_source_tag" not in meta_df.columns:
        raise ValueError("meta_df must include 'raw_source_tag'.")
    rw = meta_df[meta_df["raw_source_tag"].isin(RW_COHORTS)].copy()
    if rw.empty:
        return {"status": "no_rwandan_rows", "n_rwandan": 0}

    n_rw = int(len(rw))
    n_embedded = int(rw["has_embedded_tags"].astype(bool).sum()) if "has_embedded_tags" in rw.columns else 0
    n_sidecar = int(rw["has_sidecar_metadata"].astype(bool).sum()) if "has_sidecar_metadata" in rw.columns else 0
    n_known_site = int((rw["source_site"].astype(str).str.lower() != "unknown").sum()) if "source_site" in rw.columns else 0
    n_known_ds = int((rw["source_dataset"].astype(str).str.lower() != "unknown").sum()) if "source_dataset" in rw.columns else 0

    keys = [
        assign_rw_stream_key(
            r.folder_category,
            getattr(r, "raw_date_token", None),
            getattr(r, "raw_time_token", None),
            getattr(r, "raw_tail_token", None),
            getattr(r, "decoded_duration_s", None),
            getattr(r, "raw_selection_token", None),
        )
        for r in rw.itertuples(index=False)
    ]
    rw["rw_stream_key"] = [k[0] for k in keys]
    rw["rw_grouping_basis"] = [k[1] for k in keys]

    # Birthday-paradox collision check: tail tokens appearing in multiple species
    cross_species_tails: dict[str, dict[str, int]] = {}
    if "raw_tail_token" in rw.columns:
        for tail_v, grp in rw[rw["raw_tail_token"].notna()].groupby("raw_tail_token", sort=True):
            cats = sorted(grp["folder_category"].astype(str).unique().tolist())
            if len(cats) > 1:
                counts = {
                    f"{c}|{d}": int(cnt)
                    for (c, d), cnt in grp.groupby(["folder_category", "raw_date_token"], dropna=False).size().items()
                }
                cross_species_tails[str(tail_v)] = counts

    n_species_streams = int(rw["rw_stream_key"].nunique())
    # Expected pairwise collisions drawing k items uniformly from 100 two-digit tokens
    expected_2digit_collisions = (
        round((n_species_streams * (n_species_streams - 1) / 2.0) / 100.0, 3) if n_species_streams > 1 else 0.0
    )

    stream_rows: list[dict[str, Any]] = []
    shared_rwtrain_rwtest_streams = 0
    cross_midnight_streams: list[str] = []
    for skey, grp in rw.groupby("rw_stream_key", sort=True):
        n_tr = int((grp["raw_source_tag"] == "rwtrain").sum())
        n_te = int((grp["raw_source_tag"] == "rwtest").sum())
        dates = sorted(str(d) for d in grp["raw_date_token"].dropna().unique())
        if n_tr > 0 and n_te > 0:
            shared_rwtrain_rwtest_streams += 1
        if len(dates) > 1:
            cross_midnight_streams.append(str(skey))
        sr_vals = sorted(int(x) for x in grp["native_sample_rate_hz"].dropna().unique()) if "native_sample_rate_hz" in grp.columns else []
        stream_rows.append(
            {
                "rw_stream_key": str(skey),
                "folder_category": str(grp["folder_category"].iloc[0]),
                "rw_grouping_basis": str(grp["rw_grouping_basis"].iloc[0]),
                "n_instances": int(len(grp)),
                "rwtrain_count": n_tr,
                "rwtest_count": n_te,
                "rwtest_fraction": round(float(n_te / len(grp)), 4),
                "dates": dates,
                "time_min": str(grp["raw_time_token"].min()) if "raw_time_token" in grp.columns else None,
                "time_max": str(grp["raw_time_token"].max()) if "raw_time_token" in grp.columns else None,
                "sample_rates_hz": sr_vals,
                "median_noise_floor_dbfs": (
                    round(float(grp["noise_floor_dbfs"].median()), 2)
                    if "noise_floor_dbfs" in grp.columns and grp["noise_floor_dbfs"].notna().any()
                    else None
                ),
                "median_duration_s": (
                    round(float(grp["decoded_duration_s"].median()), 4)
                    if "decoded_duration_s" in grp.columns and grp["decoded_duration_s"].notna().any()
                    else None
                ),
                "n_non_3s_clips": (
                    int(((grp["decoded_duration_s"] - 3.0).abs() > 0.05).sum())
                    if "decoded_duration_s" in grp.columns
                    else 0
                ),
                "shares_rwtrain_and_rwtest": bool(n_tr > 0 and n_te > 0),
            }
        )

    non3_anomalies = []
    if "decoded_duration_s" in rw.columns:
        anom = rw[(rw["decoded_duration_s"] - 3.0).abs() > 0.05].sort_values(["folder_category", "raw_date_token", "raw_time_token"])
        for r in anom.itertuples(index=False):
            non3_anomalies.append(
                {
                    "instance_id": str(r.instance_id),
                    "folder_category": str(r.folder_category),
                    "raw_source_tag": str(r.raw_source_tag),
                    "raw_date_token": str(getattr(r, "raw_date_token", "")),
                    "raw_time_token": str(getattr(r, "raw_time_token", "")),
                    "raw_selection_token": str(getattr(r, "raw_selection_token", "")),
                    "raw_tail_token": str(getattr(r, "raw_tail_token", "")),
                    "decoded_duration_s": round(float(r.decoded_duration_s), 5),
                    "rw_stream_key": str(r.rw_stream_key),
                }
            )

    return {
        "status": "unverified_filename_tokens_only",
        "node_meaning_confirmed_by_source_metadata": bool(n_embedded > 0 or n_sidecar > 0 or n_known_site > 0),
        "n_rwandan_instances": n_rw,
        "has_embedded_tags_count": n_embedded,
        "has_sidecar_metadata_count": n_sidecar,
        "known_source_site_count": n_known_site,
        "known_source_dataset_count": n_known_ds,
        "unique_raw_tail_tokens": int(rw["raw_tail_token"].nunique(dropna=True)) if "raw_tail_token" in rw.columns else 0,
        "unique_rw_stream_keys": n_species_streams,
        "shared_rwtrain_and_rwtest_streams": int(shared_rwtrain_rwtest_streams),
        "cross_midnight_streams": cross_midnight_streams,
        "cross_species_tail_collisions": cross_species_tails,
        "expected_2digit_birthday_collisions": expected_2digit_collisions,
        "non_3s_burst_anomalies": non3_anomalies,
        "streams": stream_rows,
        "caveat": (
            "Zero embedded tags or sidecars exist for all Rwandan files; `raw_tail_token` cannot be "
            "confirmed as a recording node ID from source metadata. Bulk 3.0s streams exhibit strong "
            "parent-stream behavior (sel_01 resets, 3-6s spacing, cross-midnight continuity), whereas "
            "the 5 non-3.0s common_bulbul selections (sel_193..199 at 240629 20:58:31..52) have 5 "
            "distinct tail tokens within 21s, showing tail tokens are not universally constant per node."
        ),
    }


def assess_rwandan_cohort_adequacy(meta_df: pd.DataFrame) -> dict[str, Any]:
    """Assess per-species Rwandan independent stream/date adequacy and valid generalization claims."""
    rw = meta_df[meta_df["raw_source_tag"].isin(RW_COHORTS)].copy()
    if rw.empty:
        return {"status": "no_rwandan_rows", "per_species": {}}

    keys = [
        assign_rw_stream_key(
            r.folder_category,
            getattr(r, "raw_date_token", None),
            getattr(r, "raw_time_token", None),
            getattr(r, "raw_tail_token", None),
            getattr(r, "decoded_duration_s", None),
            getattr(r, "raw_selection_token", None),
        )
        for r in rw.itertuples(index=False)
    ]
    rw["rw_stream_key"] = [k[0] for k in keys]
    rw["rw_grouping_basis"] = [k[1] for k in keys]

    per_species: dict[str, Any] = {}
    for cat, grp in sorted(rw.groupby("folder_category", sort=True)):
        stream_sizes = grp.groupby("rw_stream_key").size().sort_values(ascending=False)
        bulk_streams = stream_sizes[stream_sizes >= 10]
        dominant_stream = str(stream_sizes.index[0])
        dominant_frac = float(stream_sizes.iloc[0] / len(grp))
        dates = sorted(str(d) for d in grp["raw_date_token"].dropna().unique())
        shared_streams = int(
            sum(
                ((sg["raw_source_tag"] == "rwtrain").any() and (sg["raw_source_tag"] == "rwtest").any())
                for _, sg in grp.groupby("rw_stream_key")
            )
        )
        n_bulk = int(len(bulk_streams))
        n_dates = len(dates)
        n_anom_sr = int((grp["native_sample_rate_hz"] != 32000).sum()) if "native_sample_rate_hz" in grp.columns else 0
        n_non3 = int(((grp["decoded_duration_s"] - 3.0).abs() > 0.05).sum()) if "decoded_duration_s" in grp.columns else 0

        if n_bulk <= 1:
            adequacy_tier = "single_bulk_stream_insufficient_for_lno"
            claim_limit = (
                f"Cannot claim leave-node-out or leave-date-out generalization: {stream_sizes.iloc[0]}/{len(grp)} "
                f"({dominant_frac:.1%}) instances belong to a single unverified stream ({dominant_stream})."
            )
            leave_stream_exploratory = False
        elif n_dates <= 1:
            adequacy_tier = "single_date_multi_stream_exploratory_only"
            claim_limit = (
                f"All {len(grp)} instances come from a single capture date ({dates[0]}); "
                "leave-date-out and leave-node-out generalization are NOT supported. "
                "Only exploratory leave-stream-out within one date is feasible."
            )
            leave_stream_exploratory = True
        else:
            adequacy_tier = "multi_stream_two_or_more_dates_unverified_tokens"
            claim_limit = (
                f"Spans {n_dates} dates and {n_bulk} bulk streams (>=10 clips), but node IDs are unverified "
                "filename tokens with zero metadata confirmation; leave-node-out generalization is NOT verified."
            )
            leave_stream_exploratory = True

        per_species[str(cat)] = {
            "n_instances": int(len(grp)),
            "rwtrain_count": int((grp["raw_source_tag"] == "rwtrain").sum()),
            "rwtest_count": int((grp["raw_source_tag"] == "rwtest").sum()),
            "unique_dates": dates,
            "n_unique_dates": n_dates,
            "n_stream_groups_total": int(len(stream_sizes)),
            "n_bulk_streams_ge_10": n_bulk,
            "dominant_stream_key": dominant_stream,
            "dominant_stream_count": int(stream_sizes.iloc[0]),
            "dominant_stream_fraction": round(dominant_frac, 4),
            "shared_rwtrain_rwtest_streams": shared_streams,
            "n_non_32khz_anomalies": n_anom_sr,
            "n_non_3s_duration_anomalies": n_non3,
            "leave_node_out_supported": False,
            "leave_stream_out_exploratory_supported": leave_stream_exploratory,
            "leave_date_out_supported": False,
            "adequacy_tier": adequacy_tier,
            "claim_limitation": claim_limit,
        }

    return {
        "status": "assessed_unverified_tokens",
        "any_species_supports_verified_leave_node_out": False,
        "per_species": per_species,
    }


def select_xc_oof_thresholds(
    oof_df: pd.DataFrame,
    *,
    method: str = "max_f1",
    fold_col: str = "development_fold",
    xc_cohort: str = PRIMARY_COHORT,
    cluster_col: str = "split_group_id",
) -> dict[str, Any]:
    """Derive deployment AND nested-OOF thresholds strictly from Xeno-canto OOF predictions only.

    Fails closed if `locked_test` rows appear anywhere in `oof_df`.
    """
    if "split_role" in oof_df.columns:
        assert_locked_test_excluded(oof_df["split_role"], "select_xc_oof_thresholds")
    if "source_cohort" not in oof_df.columns:
        raise ValueError("oof_df must contain 'source_cohort' to isolate Xeno-canto threshold tuning.")

    xc = oof_df[oof_df["source_cohort"].astype(str) == xc_cohort].copy()
    if xc.empty:
        raise ValueError(f"No rows found for primary cohort '{xc_cohort}' in oof_df.")

    deployment_thresholds: dict[str, float] = {}
    nested_by_target: dict[str, dict[str, float]] = {}
    per_target_metrics: dict[str, Any] = {}

    for tid in sorted(xc["target_id"].astype(str).unique().tolist()):
        tdf = xc[xc["target_id"].astype(str) == tid].copy()
        if cluster_col != "split_group_id" and cluster_col in tdf.columns:
            tdf["split_group_id"] = tdf[cluster_col].astype(str)
        m = compute_nested_oof_threshold_metrics(
            tdf,
            method=method,
            n_groups=int(tdf[cluster_col].nunique()) if cluster_col in tdf.columns else None,
            eligible_hours=float(tdf["decoded_duration_s"].fillna(0.0).sum() / 3600.0) if "decoded_duration_s" in tdf.columns else None,
            fold_col=fold_col,
        )
        deployment_thresholds[tid] = float(m["deployment_threshold"])
        nested_by_target[tid] = dict(m.get("nested_oof_thresholds_by_fold") or {})
        per_target_metrics[tid] = m

    return {
        "threshold_source": f"{xc_cohort}_oof_only",
        "method": str(method),
        "xc_rows_used": int(len(xc)),
        "non_xc_rows_ignored": int(len(oof_df) - len(xc)),
        "deployment_thresholds": deployment_thresholds,
        "nested_oof_thresholds_by_target_fold": nested_by_target,
        "per_target_xc_metrics": per_target_metrics,
    }


def evaluate_xc_primary_and_cross_source(
    oof_df: pd.DataFrame,
    *,
    threshold_method: str = "max_f1",
    fold_col: str = "development_fold",
    cluster_col: str = "split_group_id",
    rw_stream_col: str | None = None,
    esc50_class_col: str | None = None,
    rw_cohort_adequacy: dict[str, Any] | None = None,
    bootstrap_replicates: int = 500,
    seed: int = 202604,
) -> dict[str, Any]:
    """Evaluate predictions using within-XC as primary benchmark and RW/ESC-50 as separate cross-source tests."""
    if "split_role" in oof_df.columns:
        assert_locked_test_excluded(oof_df["split_role"], "evaluate_xc_primary_and_cross_source")
    required = {"instance_id", "source_cohort", "target_id", "y", "prob"}
    missing = sorted(required - set(oof_df.columns))
    if missing:
        raise ValueError(f"oof_df missing required columns: {missing}")

    # 1. Primary benchmark: strictly within Xeno-canto (target vs clean negative)
    xc_thresh_res = select_xc_oof_thresholds(
        oof_df,
        method=threshold_method,
        fold_col=fold_col,
        xc_cohort=PRIMARY_COHORT,
        cluster_col=cluster_col,
    )
    deploy_th = xc_thresh_res["deployment_thresholds"]
    xc_per_t = xc_thresh_res["per_target_xc_metrics"]
    xc_aps = [float(m["average_precision"]) for m in xc_per_t.values() if m.get("average_precision") is not None]
    xc_df = oof_df[oof_df["source_cohort"].astype(str) == PRIMARY_COHORT].copy()
    xc_ci = (
        cluster_bootstrap_macro_ap(
            xc_df,
            prob_col="prob",
            group_col=cluster_col if cluster_col in xc_df.columns else "split_group_id",
            replicates=bootstrap_replicates,
            seed=seed,
        )
        if bootstrap_replicates > 0 and cluster_col in xc_df.columns and xc_df[cluster_col].nunique() >= 2
        else {"status": "skipped_or_insufficient_groups"}
    )
    primary_xc = {
        "is_headline_metric": True,
        "cohort": PRIMARY_COHORT,
        "threshold_source": xc_thresh_res["threshold_source"],
        "threshold_method": threshold_method,
        "threshold_eval_mode": "nested_out_of_fold_within_xc",
        "deployment_thresholds_from_xc": deploy_th,
        "rows": int(len(xc_df)),
        "unique_instances": int(xc_df["instance_id"].nunique()),
        "unique_clusters": int(xc_df[cluster_col].nunique()) if cluster_col in xc_df.columns else None,
        "cluster_col": cluster_col,
        "macro_average_precision": round(float(np.mean(xc_aps)), 5) if xc_aps else None,
        "cluster_bootstrap": xc_ci,
        "per_target": xc_per_t,
    }

    # 2. Cross-source test A: Rwandan recall (positives-only; NEVER compute AP/AUC/F1 here!)
    rw_df = oof_df[oof_df["source_cohort"].isin(RW_COHORTS)].copy()
    rw_per_target: dict[str, Any] = {}
    adequacy_map = (rw_cohort_adequacy or {}).get("per_species", {})
    for tid in sorted(deploy_th.keys()):
        th = float(deploy_th[tid])
        sub = rw_df[rw_df["target_id"].astype(str) == tid].copy()
        if sub.empty:
            rw_per_target[tid] = {"status": "no_rwandan_rows", "threshold_from_xc": th}
            continue
        pos = sub[sub["y"].astype(int) == 1].copy()
        preds = (pos["prob"].to_numpy(dtype=np.float64) >= th).astype(np.int64)
        n_pos = int(len(pos))
        tp = int(preds.sum())
        recall = round(float(tp / n_pos), 5) if n_pos > 0 else None

        by_split_tag: dict[str, Any] = {}
        for tag in RW_COHORTS:
            tag_sub = pos[pos["source_cohort"].astype(str) == tag]
            if tag_sub.empty:
                by_split_tag[tag] = {"n": 0, "tp": 0, "recall": None}
            else:
                tag_tp = int((tag_sub["prob"].to_numpy(dtype=np.float64) >= th).sum())
                by_split_tag[tag] = {
                    "n": int(len(tag_sub)),
                    "tp": tag_tp,
                    "recall": round(float(tag_tp / len(tag_sub)), 5),
                }

        stream_stats: dict[str, Any] = {"status": "no_stream_column"}
        if rw_stream_col and rw_stream_col in pos.columns:
            st_rows = []
            for skey, sgrp in pos.groupby(rw_stream_col, sort=True):
                s_tp = int((sgrp["prob"].to_numpy(dtype=np.float64) >= th).sum())
                st_rows.append(
                    {
                        "stream_key": str(skey),
                        "n": int(len(sgrp)),
                        "tp": s_tp,
                        "recall": round(float(s_tp / len(sgrp)), 5),
                    }
                )
            ge10 = [r["recall"] for r in st_rows if r["n"] >= 10]
            stream_stats = {
                "stream_col": rw_stream_col,
                "n_streams": len(st_rows),
                "n_streams_ge_10": len(ge10),
                "per_stream": st_rows,
                "ge_10_recall_min": round(float(min(ge10)), 5) if ge10 else None,
                "ge_10_recall_median": round(float(np.median(ge10)), 5) if ge10 else None,
                "ge_10_recall_max": round(float(max(ge10)), 5) if ge10 else None,
                "ge_10_recall_std": round(float(np.std(ge10)), 5) if len(ge10) >= 2 else None,
            }

        adeq = adequacy_map.get(tid, {})
        rw_per_target[tid] = {
            "status": "ok_recall_only_single_class_cohort",
            "threshold_from_xc": th,
            "n_positives": n_pos,
            "tp": tp,
            "fn": int(n_pos - tp),
            "recall": recall,
            "mean_prob": round(float(pos["prob"].mean()), 5) if n_pos > 0 else None,
            "by_rw_tag": by_split_tag,
            "stream_breakdown": stream_stats,
            "leave_node_out_supported": False,
            "adequacy_tier": adeq.get("adequacy_tier", "unverified_tokens"),
            "claim_limitation": adeq.get(
                "claim_limitation",
                "Rwandan node tokens are unverified; rwtrain/rwtest share streams and are NOT independent.",
            ),
        }

    cross_source_rw = {
        "is_headline_metric": False,
        "test_type": "cross_source_recall_only",
        "cohorts": list(RW_COHORTS),
        "threshold_source": "xeno-canto_oof_only",
        "per_target": rw_per_target,
        "note": (
            "Rwandan cohorts contain weak positives only (0 negatives). Only recall at XC-derived "
            "thresholds is meaningful. Never compute AP/AUC/F1 within RW alone."
        ),
    }

    # 3. Cross-source test B: ESC-50 false positives (negatives-only; NEVER compute AP/AUC/F1 here!)
    esc_df = oof_df[oof_df["source_cohort"].astype(str) == ESC50_COHORT].copy()
    esc_per_target: dict[str, Any] = {}
    for tid in sorted(deploy_th.keys()):
        th = float(deploy_th[tid])
        sub = esc_df[(esc_df["target_id"].astype(str) == tid) & (esc_df["y"].astype(int) == 0)].copy()
        if sub.empty:
            esc_per_target[tid] = {"status": "no_esc50_rows", "threshold_from_xc": th}
            continue
        n_neg = int(len(sub))
        fp_mask = sub["prob"].to_numpy(dtype=np.float64) >= th
        fp = int(fp_mask.sum())
        hours = float(sub["decoded_duration_s"].fillna(0.0).sum() / 3600.0) if "decoded_duration_s" in sub.columns else 0.0
        fp_per_h = round(float(fp / hours), 4) if hours > 0 else None

        class_breakdown: dict[str, int] = {}
        if esc50_class_col and esc50_class_col in sub.columns and fp > 0:
            fp_classes = sub.loc[fp_mask, esc50_class_col].value_counts().sort_index()
            class_breakdown = {
                (str(int(k)) if isinstance(k, (int, float, np.number)) and math.isfinite(float(k)) and float(k).is_integer() else str(k)): int(v)
                for k, v in fp_classes.head(15).items()
            }

        esc_per_target[tid] = {
            "status": "ok_false_positive_only_single_class_cohort",
            "threshold_from_xc": th,
            "n_negatives": n_neg,
            "fp": fp,
            "tn": int(n_neg - fp),
            "false_positive_rate": round(float(fp / n_neg), 5),
            "specificity": round(float((n_neg - fp) / n_neg), 5),
            "clean_negative_hours": round(hours, 4),
            "fp_per_hour": fp_per_h,
            "mean_prob": round(float(sub["prob"].mean()), 5),
            "top_fp_esc50_classes": class_breakdown,
        }

    cross_source_esc50 = {
        "is_headline_metric": False,
        "test_type": "cross_source_false_positives_only",
        "cohort": ESC50_COHORT,
        "threshold_source": "xeno-canto_oof_only",
        "per_target": esc_per_target,
        "note": (
            "ESC-50 contains clean environmental negatives only (0 positives). Only FPR / FP counts / "
            "FP-per-hour at XC-derived thresholds are meaningful. Do NOT extrapolate ESC-50 FP/h to Ethiopian farms."
        ),
    }

    # 4. Demoted pooled diagnostic (explicitly NOT headline!)
    pooled_per_t: dict[str, Any] = {}
    pooled_aps: list[float] = []
    for tid in sorted(oof_df["target_id"].astype(str).unique().tolist()):
        tdf = oof_df[oof_df["target_id"].astype(str) == tid]
        m = compute_binary_target_metrics(
            tdf["y"].to_numpy(dtype=np.int64),
            tdf["prob"].to_numpy(dtype=np.float64),
            threshold=float(deploy_th.get(tid, 0.5)),
            n_groups=int(tdf[cluster_col].nunique()) if cluster_col in tdf.columns else None,
        )
        pooled_per_t[tid] = m
        if m.get("average_precision") is not None:
            pooled_aps.append(float(m["average_precision"]))

    secondary_pooled = {
        "is_headline_metric": False,
        "status": "diagnostic_only_source_confounded",
        "macro_average_precision": round(float(np.mean(pooled_aps)), 5) if pooled_aps else None,
        "per_target_at_xc_thresholds": pooled_per_t,
        "warning": (
            "DO NOT use pooled metrics as headline species-discrimination results: `esc50` is "
            "negatives-only (44.1 kHz, 5.0s WAV) and `rwtrain`/`rwtest` are positives-only (32 kHz, "
            "3.0s WAV). Pooled AP/AUC heavily rewards source/recording-chain shortcuts."
        ),
    }

    return {
        "evaluation_protocol": "within_xc_primary_separate_cross_source_v2",
        "locked_test_excluded": True,
        "primary_within_xc": primary_xc,
        "cross_source_rwandan_recall": cross_source_rw,
        "cross_source_esc50_false_positives": cross_source_esc50,
        "secondary_pooled_diagnostic": secondary_pooled,
    }


def make_xc_primary_headline_summary(eval_res: dict[str, Any]) -> dict[str, Any]:
    """Extract compact headline table fields highlighting XC-primary + separate cross-source metrics."""
    px = eval_res["primary_within_xc"]
    rw = eval_res["cross_source_rwandan_recall"]["per_target"]
    es = eval_res["cross_source_esc50_false_positives"]["per_target"]
    return {
        "primary_xc_macro_ap": px.get("macro_average_precision"),
        "primary_xc_ci_low": (px.get("cluster_bootstrap") or {}).get("macro_ap", {}).get("ci_low"),
        "primary_xc_ci_high": (px.get("cluster_bootstrap") or {}).get("macro_ap", {}).get("ci_high"),
        "xc_thresholds": px.get("deployment_thresholds_from_xc", {}),
        "rw_recall_by_target": {t: v.get("recall") for t, v in rw.items()},
        "esc50_fpr_by_target": {t: v.get("false_positive_rate") for t, v in es.items()},
        "esc50_fp_per_hour_by_target": {t: v.get("fp_per_hour") for t, v in es.items()},
        "secondary_pooled_macro_ap_NOT_headline": eval_res["secondary_pooled_diagnostic"].get("macro_average_precision"),
    }
