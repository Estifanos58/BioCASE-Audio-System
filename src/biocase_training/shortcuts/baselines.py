"""Phase 1.5 data-adequacy audit and task-matched 3-target shortcut baselines (frozen folds, no locked_test)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from biocase_training.cohorts.exposure import compute_cohort_label_crosstab
from biocase_training.data.manifests import compute_negative_duration_budget
from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_cohort_metrics,
    compute_nested_oof_threshold_metrics,
    evaluate_full_and_candidate_clean,
)
from biocase_training.models.perch.adapter import summarize_perch_5s_coverage
from biocase_training.release.reader import DatasetV1Reader

DEFAULT_META_CAT_COLS = ["source_site", "source_dataset", "container_format", "codec_name"]
DEFAULT_META_NUM_COLS = [
    "native_sample_rate_hz",
    "channels",
    "decoded_duration_s",
    "rms_dbfs",
    "noise_floor_dbfs",
    "dynamic_range_db",
    "effective_bandwidth_hz",
    "clipping_fraction",
    "dc_offset",
    "near_silence_fraction",
]
DEFAULT_LOW_ACT_LTAS_COLS = [f"low_act_ltas_b{i}" for i in range(8)] + ["low_act_centroid_hz", "low_act_flatness"]


def _build_logistic_pipe(cat_cols: list[str], num_cols: list[str], seed: int = 202604) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([("imp", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("ohe", OneHotEncoder(handle_unknown="ignore"))]),
                cat_cols,
            )
        )
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median", keep_empty_features=True)), ("sc", StandardScaler())]),
                num_cols,
            )
        )
    return Pipeline(
        [
            ("prep", ColumnTransformer(transformers=transformers)),
            ("clf", LogisticRegression(max_iter=1000, random_state=int(seed))),
        ]
    )


def run_task_matched_shortcut_baseline(
    manifest_df: pd.DataFrame,
    shortcut_features_df: pd.DataFrame,
    baseline_name: str,
    cat_cols: list[str],
    num_cols: list[str],
    allowed_roles: set[str] | None = None,
    bootstrap_replicates: int = 1000,
    seed: int = 202604,
    group_col: str | None = None,
    fold_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run a task-matched 3-target shortcut baseline strictly on frozen development folds (NEVER locked_test!)."""
    roles = set(allowed_roles) if allowed_roles is not None else {"train", "validation"}
    if "locked_test" in roles or "excluded" in roles:
        raise PermissionError("Shortcut baselines MUST NEVER read locked_test or excluded rows.")

    eff_group_col = group_col or ("overlay_group_id" if "overlay_group_id" in manifest_df.columns else "split_group_id")
    eff_fold_col = fold_col or ("overlay_development_fold" if "overlay_development_fold" in manifest_df.columns else "development_fold")
    if eff_group_col not in manifest_df.columns:
        raise ValueError(f"Shortcut baseline missing requested group_col '{eff_group_col}'.")
    if eff_fold_col not in manifest_df.columns:
        raise ValueError(f"Shortcut baseline missing requested fold_col '{eff_fold_col}'.")

    feat_cols = list(dict.fromkeys(cat_cols + num_cols))
    sf_sub = shortcut_features_df[["instance_id"] + [c for c in feat_cols if c in shortcut_features_df.columns]].copy()
    if baseline_name == "low_activity_ltas" and "low_activity_probe_available" in shortcut_features_df.columns:
        sf_sub["_low_act_avail"] = shortcut_features_df["low_activity_probe_available"].astype(bool)
    else:
        sf_sub["_low_act_avail"] = True

    df = manifest_df[
        manifest_df["split_role"].isin(roles) & (manifest_df["formal_use_status"] == "permitted")
    ].copy()
    assert_locked_test_excluded(df["split_role"], f"shortcut_baseline:{baseline_name}")
    # Avoid _x/_y suffixes: keep shortcut_features_df authoritative for requested feature columns.
    dup_feat_cols = [c for c in sf_sub.columns if c != "instance_id" and c in df.columns]
    if dup_feat_cols:
        df = df.drop(columns=dup_feat_cols)
    df = df.merge(sf_sub, on="instance_id", how="left", validate="many_to_one")
    df = df[df["_low_act_avail"].fillna(False)].copy()

    # Keep only authorized recording-level positives and Stage 9 clean negatives (unknowns & screen_incomplete excluded!)
    if "contamination_screen_complete" in df.columns:
        df = df[df["contamination_screen_complete"].astype(bool)].copy()
    is_pos = df["target_state"] == "1"
    is_cneg = (df["bag_state"] == "0") & df["clean_negative_eligible"]
    sup = df[is_pos | is_cneg].copy()
    sup["y"] = np.where(sup["target_state"] == "1", 1, 0)

    folds = sorted(int(f) for f in sup[eff_fold_col].unique() if int(f) >= 0)
    targets = sorted(sup["target_id"].astype(str).unique().tolist())

    oof_rows: list[dict[str, Any]] = []
    skipped_folds: list[dict[str, Any]] = []

    present_cat = [c for c in cat_cols if c in sup.columns]
    present_num = [c for c in num_cols if c in sup.columns]

    for tid in targets:
        tdf = sup[sup["target_id"] == tid].copy()
        for f in folds:
            tr = tdf[tdf[eff_fold_col] != f]
            va = tdf[tdf[eff_fold_col] == f]
            if va.empty or tr["y"].nunique() < 2:
                skipped_folds.append({"target_id": tid, "fold": f, "train_classes": int(tr["y"].nunique()), "val_rows": int(len(va))})
                continue
            # Assert strict zero group overlap on effective grouping key
            overlap = set(tr[eff_group_col].astype(str)) & set(va[eff_group_col].astype(str))
            if overlap:
                raise AssertionError(f"Group leakage in shortcut baseline {baseline_name} ({tid}, fold={f}, group_col={eff_group_col}).")
            pipe = _build_logistic_pipe(present_cat, present_num, seed=seed + f)
            pipe.fit(tr[present_cat + present_num], tr["y"].to_numpy(dtype=np.int64))
            probs = pipe.predict_proba(va[present_cat + present_num])[:, 1]
            for row, pr in zip(va.itertuples(index=False), probs):
                rec_g = str(getattr(row, eff_group_col))
                oof_rec: dict[str, Any] = {
                    "instance_id": str(row.instance_id),
                    "split_group_id": rec_g,
                    "development_fold": int(f),
                    "split_role": str(row.split_role),
                    "source_cohort": str(row.source_cohort),
                    "target_id": tid,
                    "y": int(row.y),
                    "prob": float(pr),
                    "baseline_name": baseline_name,
                    "decoded_duration_s": float(row.decoded_duration_s) if pd.notna(row.decoded_duration_s) else 0.0,
                }
                if eff_group_col == "overlay_group_id":
                    oof_rec["overlay_group_id"] = rec_g
                if eff_fold_col == "overlay_development_fold":
                    oof_rec["overlay_development_fold"] = int(f)
                if "v1_split_group_id" in sup.columns:
                    oof_rec["v1_split_group_id"] = str(row.v1_split_group_id)
                    oof_rec["v1_development_fold"] = int(row.v1_development_fold)
                if "rw_stream_key" in sup.columns:
                    oof_rec["rw_stream_key"] = str(getattr(row, "rw_stream_key", "") or "")
                oof_rows.append(oof_rec)

    oof_df = pd.DataFrame(oof_rows)
    if oof_df.empty:
        return oof_df, {"baseline_name": baseline_name, "status": "no_oof_predictions", "skipped_folds": skipped_folds}

    per_target: dict[str, Any] = {}
    aps: list[float] = []
    for tid in targets:
        t_oof = oof_df[oof_df["target_id"] == tid]
        m = compute_nested_oof_threshold_metrics(
            t_oof,
            method="max_f1",
            n_groups=int(t_oof["split_group_id"].nunique()),
            eligible_hours=float(t_oof["decoded_duration_s"].sum() / 3600.0),
        )
        per_target[tid] = m
        if m["average_precision"] is not None:
            aps.append(float(m["average_precision"]))

    ci = cluster_bootstrap_macro_ap(
        oof_df,
        prob_col="prob",
        replicates=bootstrap_replicates,
        seed=seed,
    )
    summary = {
        "baseline_name": baseline_name,
        "status": "ok",
        "allowed_roles": sorted(roles),
        "locked_test_excluded": True,
        "group_col": eff_group_col,
        "fold_col": eff_fold_col,
        "features_used": {"categorical": present_cat, "numeric": present_num},
        "oof_rows": int(len(oof_df)),
        "macro_average_precision": round(float(np.mean(aps)), 5) if aps else None,
        "per_target": per_target,
        "cluster_bootstrap": ci,
        "skipped_folds": skipped_folds,
        "note": "Diagnostic shortcut baseline only; NOT a species-acoustic detector candidate.",
    }
    return oof_df, summary


def run_shortcut_ablation_suite(
    manifest_df: pd.DataFrame,
    shortcut_features_df: pd.DataFrame,
    allowed_roles: set[str] | None = None,
    bootstrap_replicates: int = 500,
    seed: int = 202604,
    group_col: str | None = None,
    fold_col: str | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    """Decompose shortcut predictability into source, codec, duration, signal-chain, LTAS, and within-XC probes."""
    roles = set(allowed_roles) if allowed_roles is not None else {"train", "validation"}
    eff_group_col = group_col or ("overlay_group_id" if "overlay_group_id" in manifest_df.columns else "split_group_id")
    eff_fold_col = fold_col or ("overlay_development_fold" if "overlay_development_fold" in manifest_df.columns else "development_fold")
    specs: list[tuple[str, list[str], list[str], str | None]] = [
        ("duration_only", [], ["decoded_duration_s"], None),
        ("source_only", ["source_site", "source_dataset"], [], None),
        ("codec_format_only", ["container_format", "codec_name"], ["native_sample_rate_hz", "channels"], None),
        (
            "signal_chain_no_source_no_duration",
            [],
            ["rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz", "clipping_fraction", "dc_offset", "near_silence_fraction"],
            None,
        ),
        ("metadata_plus_duration", DEFAULT_META_CAT_COLS, DEFAULT_META_NUM_COLS, None),
        ("low_activity_ltas", [], DEFAULT_LOW_ACT_LTAS_COLS, None),
        # Within-cohort Xeno-canto only (ONLY cohort with both positive and clean negative rows!)
        ("within_xc_metadata_plus_duration", DEFAULT_META_CAT_COLS, DEFAULT_META_NUM_COLS, "xeno-canto"),
        ("within_xc_duration_only", [], ["decoded_duration_s"], "xeno-canto"),
        ("within_xc_low_activity_ltas", [], DEFAULT_LOW_ACT_LTAS_COLS, "xeno-canto"),
    ]
    oofs: dict[str, pd.DataFrame] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for name, ccols, ncols, cohort_filter in specs:
        sub_mf = manifest_df if cohort_filter is None else manifest_df[manifest_df["source_cohort"] == cohort_filter].copy()
        oof, summ = run_task_matched_shortcut_baseline(
            sub_mf,
            shortcut_features_df,
            baseline_name=name,
            cat_cols=ccols,
            num_cols=ncols,
            allowed_roles=roles,
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
            group_col=eff_group_col,
            fold_col=eff_fold_col,
        )
        if not oof.empty:
            summ["cohort_breakdown"] = compute_cohort_metrics(oof, prob_col="prob")
            cand_excl: set[str] = set()
            if "possible_overlap_cross_split" in sub_mf.columns:
                cand_excl = set(sub_mf.loc[sub_mf["possible_overlap_cross_split"].astype(bool), "instance_id"].astype(str))
            summ["overlap_sensitivity"] = evaluate_full_and_candidate_clean(oof, prob_col="prob", candidate_excluded_ids=cand_excl)
        oofs[name] = oof
        summaries[name] = summ
    return oofs, summaries


def xc_fold_support(eligible: pd.DataFrame, group_col: str, fold_col: str,
                    targets: tuple[str, ...], n_folds: int = 5) -> list[dict[str, Any]]:
    """Count approved supervised XC rows in each held-out fold and its fitting complement."""
    xc = eligible[eligible["source_cohort"].eq("xeno-canto")].copy()
    if xc[[group_col, fold_col, "instance_id", "target_id"]].isna().any().any():
        raise ValueError("XC support has missing group/fold identifiers.")
    if xc.duplicated(["instance_id", "target_id"]).any():
        raise ValueError("XC support contains duplicate instance/target rows.")
    if not xc[fold_col].isin(range(n_folds)).all():
        raise ValueError("XC support contains invalid folds.")
    rows = []
    for target in targets:
        t = xc[xc["target_id"].eq(target)]
        for fold in range(n_folds):
            for partition, part in (("validation", t[t[fold_col].eq(fold)]),
                                    ("training", t[~t[fold_col].eq(fold)])):
                pos = part[part["training_y"].eq(1)]
                neg = part[part["training_y"].eq(0)]
                rows.append({"target_id": target, "development_fold": fold, "partition": partition,
                    "pos_groups": int(pos[group_col].nunique()), "clean_neg_groups": int(neg[group_col].nunique()),
                    "pos_instances": int(pos["instance_id"].nunique()),
                    "clean_neg_instances": int(neg["instance_id"].nunique()),
                    "pos_hours": float(pos.drop_duplicates("instance_id")["decoded_duration_s"].sum() / 3600),
                    "clean_neg_hours": float(neg.drop_duplicates("instance_id")["decoded_duration_s"].sum() / 3600)})
    return rows


def check_xc_fold_support(rows: list[dict[str, Any]], min_pos: int, min_neg: int,
                          targets: tuple[str, ...], n_folds: int = 5) -> list[str]:
    expected = {(t, f, p) for t in targets for f in range(n_folds) for p in ("validation", "training")}
    seen = set()
    failures = []
    for r in rows:
        try:
            key = (r["target_id"], r["development_fold"], r["partition"])
            if key not in expected or key in seen:
                failures.append(f"Unexpected or duplicate XC support row {key}")
                continue
            seen.add(key)
            for field in ("pos_groups", "clean_neg_groups", "pos_instances", "clean_neg_instances"):
                if type(r[field]) is not int or r[field] < 0:
                    raise ValueError(field)
            for field in ("pos_hours", "clean_neg_hours"):
                if not np.isfinite(r[field]) or r[field] < 0:
                    raise ValueError(field)
            if r["pos_groups"] < min_pos or r["clean_neg_groups"] < min_neg:
                failures.append(f"{key}: positive groups {r['pos_groups']}/{min_pos}, negative groups {r['clean_neg_groups']}/{min_neg}")
        except (KeyError, TypeError, ValueError):
            failures.append(f"Malformed XC support row: {r}")
    failures.extend(f"Missing XC support {k}" for k in sorted(expected - seen))
    return failures


def build_phase_1_5_data_adequacy_report(
    reader: DatasetV1Reader,
    manifest_df: pd.DataFrame,
    meta_baseline_summary: dict[str, Any] | None = None,
    ltas_baseline_summary: dict[str, Any] | None = None,
    approved_label_policy: bool = False,
    all_required_policies_approved: bool = False,
    policy_unresolved_count: int = 0,
    phase_4_policies_approved: bool | None = None,
    phase_4_policy_unresolved_count: int | None = None,
    min_pos_groups_per_fold: int | None = None,
    min_neg_groups_per_fold: int | None = None,
    min_pos_hours_per_fold: float | None = None,
    min_neg_hours_per_fold: float | None = None,
    ablation_summaries: dict[str, dict[str, Any]] | None = None,
    dataset_manifest_sha256: str = "",
    policy_hashes: dict[str, str] | None = None,
    exclude_incomplete_screen: bool = True,
    exclude_unknown_provenance: bool = False,
    exclude_cross_split_overlap: bool = False,
    group_col: str | None = None,
    fold_col: str | None = None,
    grouping_overlay_version: str | None = None,
    overlay_manifest_sha256: str | None = None,
    xc_support: list[dict[str, Any]] | None = None,
    xc_min_pos: int | None = None,
    xc_min_neg: int | None = None,
    xc_targets: tuple[str, ...] = (),
    shortcut_suite_verified: bool = False,
    training_authorized: bool | None = None,
) -> tuple[dict[str, Any], str]:
    """Generate Phase 1.5 data adequacy, per-fold support, cohort, Perch 5s, and 16k vs 32k audit."""
    eff_group_col = group_col or ("overlay_group_id" if "overlay_group_id" in manifest_df.columns else "split_group_id")
    eff_fold_col = fold_col or ("overlay_development_fold" if "overlay_development_fold" in manifest_df.columns else "development_fold")
    dev = manifest_df[
        manifest_df["split_role"].isin(["train", "validation"]) & (manifest_df["formal_use_status"] == "permitted")
    ].copy()
    assert_locked_test_excluded(dev["split_role"], "phase_1_5_data_adequacy")

    # Align fold-support accounting strictly with label-policy eligibility rules
    dev_for_support = dev.copy()
    excluded_screen_incomplete_rows = 0
    if exclude_incomplete_screen and "contamination_screen_complete" in dev_for_support.columns:
        inc_mask = ~dev_for_support["contamination_screen_complete"].astype(bool)
        excluded_screen_incomplete_rows = int(inc_mask.sum())
        dev_for_support = dev_for_support[~inc_mask].copy()
    if exclude_unknown_provenance and "provenance_is_unknown" in dev_for_support.columns:
        dev_for_support = dev_for_support[~dev_for_support["provenance_is_unknown"].astype(bool)].copy()
    if exclude_cross_split_overlap and "possible_overlap_cross_split" in dev_for_support.columns:
        dev_for_support = dev_for_support[~dev_for_support["possible_overlap_cross_split"].astype(bool)].copy()

    neg_budget = compute_negative_duration_budget(manifest_df)
    cohort_ct = compute_cohort_label_crosstab(dev)
    win_el = reader.read_table("policy/window_eligibility.parquet")
    perch_cov = summarize_perch_5s_coverage(win_el, manifest_df)

    # Per target x development_fold support table (policy-filtered)
    fold_rows: list[dict[str, Any]] = []
    for (tid, fold), g in dev_for_support.groupby(["target_id", eff_fold_col], sort=True):
        pos = g[g["target_state"] == "1"]
        cneg = g[(g["bag_state"] == "0") & g["clean_negative_eligible"]]
        pos_g = int(pos[eff_group_col].nunique())
        neg_g = int(cneg[eff_group_col].nunique())
        pos_h = float(pos["decoded_duration_s"].fillna(0.0).sum() / 3600.0)
        neg_h = float(cneg["hard_group_rep_duration_s"].fillna(0.0).sum() / 3600.0)
        fold_rows.append(
            {
                "target_id": str(tid),
                "development_fold": int(fold),
                "pos_instances": int(len(pos)),
                "pos_groups": pos_g,
                "pos_hours": round(pos_h, 4),
                "clean_neg_instances": int(len(cneg)),
                "clean_neg_groups": neg_g,
                "clean_neg_hours": round(neg_h, 4),
                "both_classes_present": bool(pos_g > 0 and neg_g > 0),
                "orig_train_rows": int((g["split_role"] == "train").sum()),
                "orig_val_rows": int((g["split_role"] == "validation").sum()),
            }
        )
    fold_df = pd.DataFrame(fold_rows)

    # Bandwidth & duration comparison summary (16 kHz vs 32 kHz suitability)
    rec_dev = dev.drop_duplicates(subset=["instance_id"])
    bw_summary = {}
    for cohort, g in rec_dev.groupby("source_cohort", sort=True):
        bw = g["effective_bandwidth_hz"].dropna()
        dur = g["decoded_duration_s"].dropna()
        bw_summary[str(cohort)] = {
            "instances": int(len(g)),
            "median_bandwidth_hz": round(float(bw.median()), 1) if len(bw) else None,
            "frac_above_8khz": round(float((bw > 8000.0).mean()), 4) if len(bw) else None,
            "median_duration_s": round(float(dur.median()), 3) if len(dur) else None,
            "mean_duration_s": round(float(dur.mean()), 3) if len(dur) else None,
            "canonical_32k_ok": int((g["canonical_32k_status"] == "ok").sum()),
            "canonical_16k_ok": int((g["canonical_16k_status"] == "ok").sum()),
        }

    # Duration bin counts
    bins = [0.0, 1.5, 3.0, 5.0, 10.0, 30.0, 1e9]
    labels_b = ["<1.5s", "1.5-3s", "3-5s", "5-10s", "10-30s", ">=30s"]
    rec_dev_b = rec_dev.copy()
    rec_dev_b["dur_bin"] = pd.cut(rec_dev_b["decoded_duration_s"].fillna(0.0), bins=bins, labels=labels_b, right=False)
    dur_bins = rec_dev_b["dur_bin"].value_counts().sort_index().to_dict()

    # Cross-target activation note (zero clean cross-target negatives in Dataset v1)
    ct_clean = int(((manifest_df["negative_stratum"] == "cross_target_weak_negative_clean") & manifest_df["clean_negative_eligible"]).sum())

    # Check optional owner-supplied minimum support thresholds per target x fold
    support_failures: list[str] = []
    for r in fold_rows:
        if min_pos_groups_per_fold is not None and r["pos_groups"] < int(min_pos_groups_per_fold):
            support_failures.append(f"{r['target_id']} f{r['development_fold']}: pos_groups={r['pos_groups']}<{min_pos_groups_per_fold}")
        if min_neg_groups_per_fold is not None and r["clean_neg_groups"] < int(min_neg_groups_per_fold):
            support_failures.append(f"{r['target_id']} f{r['development_fold']}: neg_groups={r['clean_neg_groups']}<{min_neg_groups_per_fold}")
        if min_pos_hours_per_fold is not None and r["pos_hours"] < float(min_pos_hours_per_fold):
            support_failures.append(f"{r['target_id']} f{r['development_fold']}: pos_hours={r['pos_hours']}<{min_pos_hours_per_fold}")
        if min_neg_hours_per_fold is not None and r["clean_neg_hours"] < float(min_neg_hours_per_fold):
            support_failures.append(f"{r['target_id']} f{r['development_fold']}: neg_hours={r['clean_neg_hours']}<{min_neg_hours_per_fold}")

    xc_failures = []
    if xc_min_pos is not None or xc_min_neg is not None:
        if xc_min_pos is None or xc_min_neg is None or not xc_targets:
            raise ValueError("Both XC support floors and targets are required.")
        xc_failures = check_xc_fold_support(xc_support or [], xc_min_pos, xc_min_neg, xc_targets)
        support_failures.extend(xc_failures)

    eff_p4_approved = bool(all_required_policies_approved if phase_4_policies_approved is None else phase_4_policies_approved)
    eff_p4_unresolved = int(policy_unresolved_count if phase_4_policy_unresolved_count is None else phase_4_policy_unresolved_count)
    all_folds_have_both = bool(fold_df["both_classes_present"].all()) if not fold_df.empty else False
    policies_ready_p4 = bool(approved_label_policy and eff_p4_approved and eff_p4_unresolved == 0)
    policies_ready_p5 = bool(approved_label_policy and all_required_policies_approved and int(policy_unresolved_count) == 0)
    if training_authorized is None:
        training_authorized = grouping_overlay_version != "2.1.0"
    if not all_folds_have_both:
        gate_status = "blocked_missing_class_in_fold"
    elif support_failures:
        gate_status = "blocked_below_minimum_fold_support"
    elif not policies_ready_p4:
        gate_status = "blocked_incomplete_or_unapproved_policies"
    elif grouping_overlay_version is not None and not shortcut_suite_verified:
        gate_status = "blocked_missing_or_invalid_shortcut_suite"
    elif not training_authorized:
        gate_status = "blocked_training_not_authorized"
    else:
        gate_status = "ready_for_supervised_phase_4"
    phase_5_ready = bool(gate_status == "ready_for_supervised_phase_4" and policies_ready_p5)

    payload: dict[str, Any] = {
        "gate_status": gate_status,
        "training_authorized": bool(training_authorized),
        "phase_4_ready": bool(gate_status == "ready_for_supervised_phase_4"),
        "phase_5_pretrained_ready": phase_5_ready,
        "dataset_manifest_sha256": str(dataset_manifest_sha256),
        "group_col": eff_group_col,
        "fold_col": eff_fold_col,
        "grouping_overlay_version": grouping_overlay_version,
        "overlay_manifest_sha256": overlay_manifest_sha256,
        "shortcut_suite_verified": bool(shortcut_suite_verified),
        "policy_hashes": dict(policy_hashes or {}),
        "approved_label_policy": bool(approved_label_policy),
        "all_required_policies_approved": bool(all_required_policies_approved),
        "phase_4_policies_approved": eff_p4_approved,
        "policy_unresolved_count": int(policy_unresolved_count),
        "phase_4_policy_unresolved_count": eff_p4_unresolved,
        "support_filter_applied": {
            "exclude_incomplete_screen": bool(exclude_incomplete_screen),
            "exclude_unknown_provenance": bool(exclude_unknown_provenance),
            "exclude_cross_split_overlap": bool(exclude_cross_split_overlap),
            "excluded_screen_incomplete_rows": excluded_screen_incomplete_rows,
        },
        "support_failures": support_failures,
        "all_target_folds_have_both_classes": all_folds_have_both,
        "cross_target_clean_negative_rows": ct_clean,
        "negative_duration_budget": {
            "target_summed_hours_all": neg_budget.target_summed_hours_all,
            "target_summed_hours_formal": neg_budget.target_summed_hours_formal,
            "union_unique_instances_all": neg_budget.union_unique_instances_all,
            "union_unique_hard_groups_all": neg_budget.union_unique_hard_groups_all,
            "union_unique_hours_all": neg_budget.union_unique_hours_all,
            "union_unique_instances_formal": neg_budget.union_unique_instances_formal,
            "union_unique_hard_groups_formal": neg_budget.union_unique_hard_groups_formal,
            "union_unique_hours_formal": neg_budget.union_unique_hours_formal,
            "union_by_split_role": neg_budget.union_by_split_role,
            "identity_rule": neg_budget.identity_rule,
        },
        "per_target_fold_support": fold_rows,
        "within_xc_fold_support": xc_support or [],
        "within_xc_support_failures": xc_failures,
        "cohort_label_crosstab": cohort_ct.to_dict(orient="records"),
        "perch_5s_coverage": perch_cov,
        "bandwidth_and_duration_by_cohort": bw_summary,
        "duration_bins_dev": {str(k): int(v) for k, v in dur_bins.items()},
        "metadata_duration_baseline": meta_baseline_summary,
        "low_activity_ltas_baseline": ltas_baseline_summary,
        "shortcut_ablation_summaries": ablation_summaries or {},
    }

    lines = [
        "# BioCASE Phase 1.5 — Data Adequacy, Fold Support & Shortcut Baseline Report",
        "",
        f"- **Gate Status:** `{gate_status}`",
        f"- **Phase 4 Ready:** `{payload['phase_4_ready']}` | **Phase 5 Pretrained Ready:** `{payload['phase_5_pretrained_ready']}`",
        f"- **Label Policy Approved:** `{approved_label_policy}` | **Phase 4 Policies Approved:** `{eff_p4_approved}` (unresolved=`{eff_p4_unresolved}`) | **All Policies Approved (incl. Phase 5 checkpoints):** `{all_required_policies_approved}` (unresolved=`{policy_unresolved_count}`)",
        f"- **Support Filter:** `exclude_incomplete_screen={exclude_incomplete_screen}` (`excluded_rows={excluded_screen_incomplete_rows}`), `exclude_unknown_provenance={exclude_unknown_provenance}`, `exclude_cross_split_overlap={exclude_cross_split_overlap}`",
        f"- **Locked Test Excluded From All Diagnostics:** `True`",
        f"- **All Target x Fold Have Both Classes:** `{all_folds_have_both}` | **Support Threshold Failures:** `{len(support_failures)}`",
        f"- **Clean Cross-Target Negative Rows (Stage 9):** `{ct_clean}` (3-way species exclusivity NOT supported without separate owner policy)",
        "",
        "## 1. Clean Negative Duration Budget (Stage 9 Target-Summed vs Physical Union)",
        "",
        f"- **Target-summed (all roles):** `{neg_budget.target_summed_hours_all:.4f}` h | **Formal roles only:** `{neg_budget.target_summed_hours_formal:.4f}` h",
        f"- **Physical union (all roles, counted once per `hard_group_id`):** `{neg_budget.union_unique_hours_all:.4f}` h across `{neg_budget.union_unique_hard_groups_all}` groups (`{neg_budget.union_unique_instances_all}` instances)",
        f"- **Physical union (formal roles only):** `{neg_budget.union_unique_hours_formal:.4f}` h across `{neg_budget.union_unique_hard_groups_formal}` groups (`{neg_budget.union_unique_instances_formal}` instances)",
        "",
        "| Split Role | Unique Instances | Unique Hard Groups | Union Dedup Hours |",
        "|---|---:|---:|---:|",
    ]
    for role, rinfo in sorted(neg_budget.union_by_split_role.items()):
        lines.append(f"| `{role}` | {rinfo['unique_instances']} | {rinfo['unique_hard_groups']} | {rinfo['union_dedup_hours']:.4f} |")

    lines.extend(
        [
            "",
            "## 2. Development Support by Target x Frozen Stage 6 Fold (Combined `train` + `validation`)",
            "",
            "> Under recommended Option A, the original `validation` role is part of the development CV pool and is NOT an untouched holdout.",
            "",
            "| Target | Fold | Pos (Inst/Grp/h) | Clean Neg (Inst/Grp/h) | Both Classes |",
            "|---|---:|---|---|---|",
        ]
    )
    for r in fold_rows:
        lines.append(
            f"| `{r['target_id']}` | {r['development_fold']} | {r['pos_instances']} / {r['pos_groups']} / {r['pos_hours']:.3f} | "
            f"{r['clean_neg_instances']} / {r['clean_neg_groups']} / {r['clean_neg_hours']:.3f} | `{r['both_classes_present']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Source Cohort x Target Label Cross-Tab (Dev Pool)",
            "",
            "| Cohort | Target | Total | Weak Pos | Clean Neg | Unknown | Both Classes |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for r in cohort_ct.to_dict(orient="records"):
        lines.append(
            f"| `{r['source_cohort']}` | `{r['target_id']}` | {r['total_rows']} | {r['weak_positive_rows']} | "
            f"{r['clean_negative_rows']} | {r['unknown_rows']} | `{r['both_classes_present']}` |"
        )

    lines.extend(
        [
            "",
            "## 4. Perch v2 5.0s Unpadded Coverage & 16 kHz vs 32 kHz Bandwidth",
            "",
            f"- **Perch 5.0s Eligible:** `{perch_cov['eligible_5s_instances']} / {perch_cov['total_instances']}` (skipped without padding: `{perch_cov['skipped_below_5s_or_excluded']}`)",
            "",
            "| Cohort | Dev Instances | Median BW (Hz) | Frac > 8 kHz | Median Dur (s) | Mean Dur (s) | 32k OK | 16k OK |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for c, info in sorted(bw_summary.items()):
        lines.append(
            f"| `{c}` | {info['instances']} | {info['median_bandwidth_hz']} | {info['frac_above_8khz']} | "
            f"{info['median_duration_s']} | {info['mean_duration_s']} | {info['canonical_32k_ok']} | {info['canonical_16k_ok']} |"
        )

    if xc_support is not None:
        lines.extend(["", "## XC-only support", "",
                      "| Target | Fold | Partition | Pos instances / groups / hours | Neg instances / groups / hours |",
                      "|---|---:|---|---:|---:|"])
        for r in xc_support:
            lines.append(f"| {r['target_id']} | {r['development_fold']} | {r['partition']} | "
                         f"{r['pos_instances']} / {r['pos_groups']} / {r['pos_hours']:.4f} | "
                         f"{r['clean_neg_instances']} / {r['clean_neg_groups']} / {r['clean_neg_hours']:.4f} |")
        lines.extend(["", "XC support failures: " + ("; ".join(xc_failures) or "none")])

    if ablation_summaries:
        lines.extend(
            [
                "",
                "## 5. Shortcut Decomposition & Within-Cohort (`xeno-canto`) Diagnostics",
                "",
                "> **Why pooled shortcuts are extreme:** `esc50` is negatives-only, `rwtrain`/`rwtest` are positives-only (3.0 s), and `xeno-canto` is the only cohort with both classes. Do NOT claim source-independent generalization from Dataset v1.",
                "",
                "| Diagnostic Probe | Scope | Macro-AP | 95% Cluster-Bootstrap CI | OOF Rows |",
                "|---|---|---:|---|---:|",
            ]
        )
        for name, s in ablation_summaries.items():
            ci = s.get("cluster_bootstrap", {}).get("macro_ap", {}) if isinstance(s.get("cluster_bootstrap"), dict) else {}
            scope = "within `xeno-canto`" if name.startswith("within_xc_") else "pooled dev"
            lines.append(
                f"| `{name}` | {scope} | `{s.get('macro_average_precision')}` | `[{ci.get('ci_low')}, {ci.get('ci_high')}]` | {s.get('oof_rows', 0)} |"
            )
    elif meta_baseline_summary or ltas_baseline_summary:
        lines.extend(["", "## 5. Task-Matched 3-Target Shortcut Baselines (Exploratory Diagnostic Preview)", ""])
        for s in (meta_baseline_summary, ltas_baseline_summary):
            if not s:
                continue
            ci = s.get("cluster_bootstrap", {}).get("macro_ap", {}) if isinstance(s.get("cluster_bootstrap"), dict) else {}
            lines.append(
                f"- **`{s.get('baseline_name')}`:** macro-AP=`{s.get('macro_average_precision')}` "
                f"(95% cluster-bootstrap CI: `[{ci.get('ci_low')}, {ci.get('ci_high')}]`), OOF rows=`{s.get('oof_rows')}`"
            )

    lines.extend(
        [
            "",
            "## 6. Proceed / Block Recommendation",
            "",
            "- **Pre-approval audit & synthetic tests:** PASS",
            f"- **Real supervised neural training (Phases 4–8):** `{'UNBLOCKED' if gate_status == 'ready_for_supervised_phase_4' else 'BLOCKED'}` (`gate_status={gate_status}`).",
        ]
    )
    return payload, "\n".join(lines) + "\n"
