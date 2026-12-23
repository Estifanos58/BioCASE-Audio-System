"""Expanded reproducible dataset-confounding and shortcut audit across all cohorts.

Covers:
- Source, node/stream token (unverified), date, recordist, country/location
- Duration, sample rate, codec, container, channels, bit rate
- Effective bandwidth, RMS, noise floor, dynamic range, digital-zero artifact (-240 dBFS)
- Call density / activity (`active_fraction`, `high_fraction`, `peak_tier`, `near_silence_fraction`)
- Low-activity background LTAS
- Within-Xeno-canto OOF probes on BOTH v1.0.0 frozen folds AND grouping overlay v2.0.0 folds
- Separate cross-source Rwandan recall & ESC-50 false-positive evaluation using XC-derived thresholds only.

Strictly excludes `locked_test` from ALL label-dependent diagnostics and probes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.data.grouping_overlay import (
    GROUPING_OVERLAY_VERSION,
    build_grouping_overlay_from_frames,
    load_grouping_overlay,
)
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.evaluation.confounding_eval import (
    evaluate_xc_primary_and_cross_source,
    make_xc_primary_headline_summary,
)
from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    compute_nested_oof_threshold_metrics,
)
from biocase_training.labels.policy import load_training_label_policy, derive_training_masks
from biocase_training.registry.run_registry import atomic_write_json, sha256_file
from biocase_training.release.reader import DatasetV1Reader
from biocase_training.shortcuts.baselines import (
    DEFAULT_LOW_ACT_LTAS_COLS,
    DEFAULT_META_CAT_COLS,
    DEFAULT_META_NUM_COLS,
    run_task_matched_shortcut_baseline,
)


def _roc_auc_np(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / cnt)[inv]
    u = float(ranks[y == 1].sum()) - n1 * (n1 + 1) / 2.0
    return round(u / (n1 * n0), 5)


def compute_univariate_xc_aucs(dev_eligible_df: pd.DataFrame, feat_df: pd.DataFrame) -> dict[str, dict[str, float | None]]:
    """Compute univariate ROC-AUC per target strictly inside Xeno-canto dev pool."""
    assert_locked_test_excluded(dev_eligible_df["split_role"], "compute_univariate_xc_aucs")
    xc = dev_eligible_df[dev_eligible_df["source_cohort"].astype(str) == "xeno-canto"].copy()
    dup_cols = [c for c in feat_df.columns if c != "instance_id" and c in xc.columns]
    if dup_cols:
        xc = xc.drop(columns=dup_cols)
    xc = xc.merge(feat_df, on="instance_id", how="left", validate="many_to_one")

    candidate_num = [
        "decoded_duration_s",
        "native_sample_rate_hz",
        "channels",
        "bit_rate_bps",
        "effective_bandwidth_hz",
        "rms_dbfs",
        "noise_floor_dbfs",
        "dynamic_range_db",
        "clipping_fraction",
        "dc_offset",
        "near_silence_fraction",
        "active_fraction",
        "high_fraction",
        "low_act_centroid_hz",
        "low_act_flatness",
        "low_act_ltas_b0",
        "low_act_ltas_b3",
        "low_act_ltas_b6",
    ]
    out: dict[str, dict[str, float | None]] = {}
    for tid in sorted(xc["target_id"].astype(str).unique().tolist()):
        tdf = xc[xc["target_id"].astype(str) == tid]
        y = tdf["y"].to_numpy(dtype=np.int64)
        aucs: dict[str, float | None] = {}
        for col in candidate_num:
            if col in tdf.columns:
                aucs[col] = _roc_auc_np(y, pd.to_numeric(tdf[col], errors="coerce").to_numpy(dtype=np.float64))
        out[tid] = dict(sorted(aucs.items(), key=lambda kv: abs((kv[1] if kv[1] is not None else 0.5) - 0.5), reverse=True))
    return out


def compute_cohort_recording_summary(meta_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize codec/SR/channel/duration/bandwidth/energy/activity/digital-zero stats by cohort (metadata only)."""
    summary: dict[str, Any] = {}
    num_cols = [
        "decoded_duration_s",
        "effective_bandwidth_hz",
        "rms_dbfs",
        "noise_floor_dbfs",
        "dynamic_range_db",
        "clipping_fraction",
        "near_silence_fraction",
        "active_fraction",
        "bit_rate_bps",
    ]
    for cohort, grp in meta_df.groupby("source_cohort", sort=True):
        codecs = {str(k): int(v) for k, v in grp["codec_name"].value_counts(dropna=False).items()} if "codec_name" in grp.columns else {}
        srs = {str(k): int(v) for k, v in grp["native_sample_rate_hz"].value_counts(dropna=False).sort_index().items()} if "native_sample_rate_hz" in grp.columns else {}
        chs = {str(k): int(v) for k, v in grp["channels"].value_counts(dropna=False).sort_index().items()} if "channels" in grp.columns else {}
        nf_zero = int((grp["noise_floor_dbfs"] <= -200.0).sum()) if "noise_floor_dbfs" in grp.columns else 0
        stats: dict[str, Any] = {}
        for col in num_cols:
            if col not in grp.columns:
                continue
            vals = pd.to_numeric(grp[col], errors="coerce").dropna()
            if vals.empty:
                continue
            stats[col] = {
                "n": int(len(vals)),
                "min": round(float(vals.min()), 4),
                "p25": round(float(vals.quantile(0.25)), 4),
                "median": round(float(vals.median()), 4),
                "p75": round(float(vals.quantile(0.75)), 4),
                "max": round(float(vals.max()), 4),
            }
        summary[str(cohort)] = {
            "instances": int(len(grp)),
            "codecs": codecs,
            "sample_rates_hz": srs,
            "channels": chs,
            "digital_zero_noise_floor_le_neg200_count": nf_zero,
            "numeric_stats": stats,
        }
    return summary


def compute_xc_country_distribution(dev_meta_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Summarize Xeno-canto dev country x folder_category distribution (dev pool only)."""
    assert_locked_test_excluded(dev_meta_df["split_role"], "compute_xc_country_distribution")
    xc = dev_meta_df[dev_meta_df["source_cohort"].astype(str) == "xeno-canto"].copy()
    if xc.empty:
        return {}
    countries = (
        xc["locality"]
        .fillna("MISSING")
        .astype(str)
        .str.strip()
        .apply(lambda s: s.split(",")[-1].strip() if s and s != "MISSING" else "MISSING")
    )
    xc["_country"] = countries
    ct = pd.crosstab(xc["_country"], xc["folder_category"])
    ct["_total"] = ct.sum(axis=1)
    ct = ct.sort_values("_total", ascending=False).drop(columns=["_total"])
    return {
        str(country): {str(col): int(row[col]) for col in ct.columns if int(row[col]) > 0}
        for country, row in ct.iterrows()
    }


def _run_probe_compact(
    manifest_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    name: str,
    cat_cols: list[str],
    num_cols: list[str],
    *,
    fold_col: str,
    group_col: str,
    bootstrap_replicates: int,
    seed: int,
    rw_stream_col: str | None = None,
    esc50_class_col: str | None = None,
    rw_cohort_adequacy: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    mf = manifest_df.copy()
    # Map requested fold/group columns onto the standard columns consumed by run_task_matched_shortcut_baseline
    mf["_orig_dev_fold"] = mf["development_fold"]
    mf["_orig_split_group_id"] = mf["split_group_id"]
    mf["development_fold"] = mf[fold_col]
    mf["split_group_id"] = mf[group_col]

    oof_df, raw_sum = run_task_matched_shortcut_baseline(
        mf,
        feat_df,
        baseline_name=name,
        cat_cols=cat_cols,
        num_cols=num_cols,
        allowed_roles={"train", "validation"},
        bootstrap_replicates=0,
        seed=seed,
    )
    if oof_df.empty:
        return oof_df, raw_sum

    extra_cols = [c for c in (rw_stream_col, esc50_class_col) if c and c in mf.columns]
    if extra_cols:
        meta_lk = mf[["instance_id"] + extra_cols].drop_duplicates(subset=["instance_id"])
        oof_df = oof_df.merge(meta_lk, on="instance_id", how="left", validate="many_to_one")

    # Apply the NEW evaluation strategy: XC-primary + separate RW recall + ESC-50 FP!
    xc_rows = oof_df[oof_df["source_cohort"].astype(str) == "xeno-canto"]
    if not xc_rows.empty:
        eval_v2 = evaluate_xc_primary_and_cross_source(
            oof_df,
            threshold_method="max_f1",
            fold_col="development_fold",
            cluster_col="split_group_id",
            rw_stream_col=rw_stream_col,
            esc50_class_col=esc50_class_col,
            rw_cohort_adequacy=rw_cohort_adequacy,
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
        )
        headline = make_xc_primary_headline_summary(eval_v2)
        return oof_df, {
            "baseline_name": name,
            "fold_col": fold_col,
            "group_col": group_col,
            "features_used": raw_sum.get("features_used"),
            "oof_rows": int(len(oof_df)),
            "headline": headline,
            "evaluation_v2": eval_v2,
        }
    return oof_df, raw_sum


def run_full_confounding_audit(
    reader: DatasetV1Reader,
    policy_dir: Path,
    overlay_dir: Path,
    output_dir: Path,
    *,
    bootstrap_replicates: int = 300,
    seed: int = 202604,
) -> dict[str, Any]:
    """Execute the complete reproducible confounding audit (NEVER modifies source/release/policies)."""
    info = reader.preflight(verify_all_audio_checksums=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load or fail-closed check grouping overlay v2.0.0
    if not (overlay_dir / "overlay_manifest.json").exists():
        raise FileNotFoundError(
            f"Grouping overlay not found at '{overlay_dir}'. Run `build-grouping-overlay` first."
        )
    ov_df, ov_manifest = load_grouping_overlay(
        overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256,
    )
    rw_ver = json.loads((overlay_dir / "rw_token_verification.json").read_text(encoding="utf-8"))
    rw_adeq = json.loads((overlay_dir / "rw_cohort_adequacy.json").read_text(encoding="utf-8"))
    leak_cmp = json.loads((overlay_dir / "leakage_comparison.json").read_text(encoding="utf-8"))

    # 2. Metadata-only cohort summary across all 5,445 instances (ZERO test labels read!)
    sm_all = reader.read_table("facts/source_metadata.parquet")
    am_all = reader.read_table("facts/audio_measurements.parquet")
    sh_all = reader.read_table("facts/signal_health.parquet")
    act_all = reader.read_table("facts/activity_summary.parquet")
    sf_all = reader.read_table("facts/shortcut_features.parquet")

    meta_all = (
        ov_df[["instance_id", "source_cohort", "folder_category", "split_role", "development_fold", "overlay_group_id", "overlay_development_fold", "rw_stream_key", "xc_country", "shares_rwtrain_and_rwtest", "shares_overlay_group_with_v1_locked_test"]]
        .merge(sm_all[["instance_id", "recordist", "recording_date", "locality", "esc50_class_id", "esc50_fold", "vocalization_type", "also_species", "has_embedded_tags", "has_sidecar_metadata"]], on="instance_id", how="left")
        .merge(am_all[["instance_id", "container_format", "codec_name", "native_sample_rate_hz", "channels", "bit_depth", "bit_rate_bps", "decoded_duration_s"]], on="instance_id", how="left")
        .merge(sh_all[["instance_id", "rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz", "clipping_fraction", "dc_offset", "near_silence_fraction"]], on="instance_id", how="left")
        .merge(act_all[["instance_id", "active_fraction", "low_fraction", "medium_fraction", "high_fraction", "peak_tier"]], on="instance_id", how="left")
    )
    cohort_summary = compute_cohort_recording_summary(meta_all)
    xc_country_dist = compute_xc_country_distribution(meta_all[meta_all["split_role"].isin(["train", "validation"])])

    # 3. Build dev-pool supervised manifest (strictly train + validation; NEVER locked_test!)
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=False)
    dev_manifest = build_recording_target_manifest(reader, allowed_roles={"train", "validation"})
    assert_locked_test_excluded(dev_manifest["split_role"], "run_full_confounding_audit:dev_manifest")
    masked = derive_training_masks(dev_manifest, lp, held_out_fold=None, role_filter="eval_only")
    eligible = masked[masked["training_loss_mask"] > 0.0].copy()
    eligible["y"] = eligible["training_y"].astype(np.int64)

    # Merge overlay groups, recordist, country, esc50_class_id, activity features
    extra_cols = [
        "instance_id",
        "overlay_group_id",
        "overlay_xc_session_group_id",
        "overlay_date_group_id",
        "overlay_development_fold",
        "rw_stream_key",
        "xc_country",
    ]
    eligible = eligible.merge(ov_df[extra_cols], on="instance_id", how="left", validate="many_to_one")
    eligible = eligible.merge(
        meta_all[["instance_id", "esc50_class_id", "bit_rate_bps", "recordist", "active_fraction", "high_fraction", "peak_tier"]],
        on="instance_id",
        how="left",
        validate="many_to_one",
    )

    # Augmented feature frame for expanded shortcut probes
    feat_df = sf_all.merge(
        meta_all[["instance_id", "bit_rate_bps", "recordist", "xc_country", "active_fraction", "low_fraction", "medium_fraction", "high_fraction", "peak_tier"]],
        on="instance_id",
        how="left",
        validate="one_to_one",
    )

    # 4. Univariate ROC-AUCs inside Xeno-canto
    univariate_xc = compute_univariate_xc_aucs(eligible, feat_df)

    # 5. Expanded pooled-dev probes (evaluated with XC-primary + separate RW/ESC-50!)
    # Use overlay v2.0.0 folds & groups!
    pooled_probe_specs = [
        ("source_only", ["source_site", "source_dataset"], []),
        ("codec_format_sr_ch_bitrate", ["container_format", "codec_name"], ["native_sample_rate_hz", "channels", "bit_rate_bps"]),
        ("duration_only", [], ["decoded_duration_s"]),
        ("bandwidth_only", [], ["effective_bandwidth_hz"]),
        ("signal_chain_no_source_no_duration", [], ["rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz", "clipping_fraction", "dc_offset", "near_silence_fraction"]),
        ("call_density_activity_only", ["peak_tier"], ["active_fraction", "low_fraction", "medium_fraction", "high_fraction", "near_silence_fraction"]),
        ("metadata_plus_duration", DEFAULT_META_CAT_COLS, DEFAULT_META_NUM_COLS),
        ("low_activity_ltas", [], DEFAULT_LOW_ACT_LTAS_COLS),
    ]
    pooled_probes: dict[str, Any] = {}
    for pname, ccols, ncols in pooled_probe_specs:
        print(f"[audit] pooled probe: {pname}", flush=True)
        _, res = _run_probe_compact(
            eligible,
            feat_df,
            pname,
            ccols,
            ncols,
            fold_col="overlay_development_fold",
            group_col="overlay_group_id",
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
            rw_stream_col="rw_stream_key",
            esc50_class_col="esc50_class_id",
            rw_cohort_adequacy=rw_adeq,
        )
        pooled_probes[pname] = res

    # 6. Within-XC shortcut ablations: compare v1.0.0 folds vs overlay v2.0.0 recordist-grouped folds!
    xc_eligible = eligible[eligible["source_cohort"].astype(str) == "xeno-canto"].copy()
    xc_probe_specs = [
        ("within_xc_duration_only", [], ["decoded_duration_s"]),
        ("within_xc_codec_sr_ch_bitrate", ["container_format", "codec_name"], ["native_sample_rate_hz", "channels", "bit_rate_bps"]),
        ("within_xc_bandwidth_only", [], ["effective_bandwidth_hz"]),
        ("within_xc_signal_chain", [], ["rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz", "clipping_fraction", "dc_offset", "near_silence_fraction"]),
        ("within_xc_call_density_activity", ["peak_tier"], ["active_fraction", "low_fraction", "medium_fraction", "high_fraction", "near_silence_fraction"]),
        ("within_xc_country_location", ["xc_country"], []),
        ("within_xc_recordist_only", ["recordist"], []),
        ("within_xc_low_activity_ltas", [], DEFAULT_LOW_ACT_LTAS_COLS),
        ("within_xc_metadata_plus_duration", DEFAULT_META_CAT_COLS, DEFAULT_META_NUM_COLS),
        (
            "within_xc_all_non_species_shortcuts",
            ["container_format", "codec_name", "xc_country", "peak_tier"],
            ["native_sample_rate_hz", "channels", "bit_rate_bps", "decoded_duration_s", "rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz", "clipping_fraction", "dc_offset", "near_silence_fraction", "active_fraction"] + DEFAULT_LOW_ACT_LTAS_COLS,
        ),
    ]
    xc_probes_v1: dict[str, Any] = {}
    xc_probes_v2: dict[str, Any] = {}
    for pname, ccols, ncols in xc_probe_specs:
        print(f"[audit] within-xc probe: {pname}", flush=True)
        _, r1 = _run_probe_compact(
            xc_eligible,
            feat_df,
            f"{pname}__v1_folds",
            ccols,
            ncols,
            fold_col="development_fold",
            group_col="split_group_id",
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
        )
        xc_probes_v1[pname] = r1
        _, r2 = _run_probe_compact(
            xc_eligible,
            feat_df,
            f"{pname}__overlay_v2_folds",
            ccols,
            ncols,
            fold_col="overlay_development_fold",
            group_col="overlay_group_id",
            bootstrap_replicates=bootstrap_replicates,
            seed=seed,
        )
        xc_probes_v2[pname] = r2

    # 7. Per-cohort x target class distribution in dev pool (screen-complete)
    dev_ct: list[dict[str, Any]] = []
    for (cohort, tid), grp in dev_manifest.groupby(["source_cohort", "target_id"], sort=True):
        dev_ct.append(
            {
                "source_cohort": str(cohort),
                "target_id": str(tid),
                "total_rows": int(len(grp)),
                "weak_positive_rows": int((grp["target_state"] == "1").sum()),
                "clean_negative_rows": int(((grp["bag_state"] == "0") & grp["clean_negative_eligible"]).sum()),
                "unknown_rows": int((grp["target_state"] == "unknown").sum()),
                "screen_incomplete_rows": int((~grp["contamination_screen_complete"]).sum()),
                "both_classes_present": bool(
                    (grp["target_state"] == "1").any()
                    and ((grp["bag_state"] == "0") & grp["clean_negative_eligible"]).any()
                ),
            }
        )

    # 8. XC fold support comparison (v1 vs overlay v2.0.0)
    xc_fold_support_v1: list[dict[str, Any]] = []
    xc_fold_support_v2: list[dict[str, Any]] = []
    for (tid, f), grp in xc_eligible.groupby(["target_id", "development_fold"], sort=True):
        xc_fold_support_v1.append(
            {
                "target_id": str(tid),
                "fold": int(f),
                "pos_inst": int((grp["y"] == 1).sum()),
                "pos_groups": int(grp.loc[grp["y"] == 1, "split_group_id"].nunique()),
                "neg_inst": int((grp["y"] == 0).sum()),
                "neg_groups": int(grp.loc[grp["y"] == 0, "split_group_id"].nunique()),
            }
        )
    for (tid, f), grp in xc_eligible.groupby(["target_id", "overlay_development_fold"], sort=True):
        xc_fold_support_v2.append(
            {
                "target_id": str(tid),
                "fold": int(f),
                "pos_inst": int((grp["y"] == 1).sum()),
                "pos_groups": int(grp.loc[grp["y"] == 1, "overlay_group_id"].nunique()),
                "neg_inst": int((grp["y"] == 0).sum()),
                "neg_groups": int(grp.loc[grp["y"] == 0, "overlay_group_id"].nunique()),
            }
        )

    audit_payload = {
        "audit_version": "2.0.0",
        "dataset_release_id": info.run_id,
        "dataset_manifest_sha256": info.manifest_sha256,
        "dataset_schema_version": info.schema_version,
        "grouping_overlay_version": ov_manifest["grouping_overlay_version"],
        "grouping_overlay_dir": str(overlay_dir),
        "grouping_overlay_manifest_sha256": sha256_file(overlay_dir / "overlay_manifest.json"),
        "locked_test_labels_accessed": False,
        "policy_approval_metadata_modified": False,
        "original_audio_modified": False,
        "dev_cohort_target_crosstab": dev_ct,
        "cohort_recording_summary": cohort_summary,
        "xc_country_distribution_dev": xc_country_dist,
        "rw_token_verification_summary": {k: v for k, v in rw_ver.items() if k != "streams"},
        "rw_cohort_adequacy": rw_adeq,
        "leakage_comparison": leak_cmp,
        "xc_fold_support_v1": xc_fold_support_v1,
        "xc_fold_support_overlay_v2": xc_fold_support_v2,
        "univariate_xc_aucs": univariate_xc,
        "pooled_probes_eval_v2": pooled_probes,
        "within_xc_probes_v1_folds": xc_probes_v1,
        "within_xc_probes_overlay_v2_folds": xc_probes_v2,
    }
    atomic_write_json(output_dir / "confounding_audit_full.json", audit_payload)
    return audit_payload
