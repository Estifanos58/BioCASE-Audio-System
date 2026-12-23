"""Phase 5: Executable encoder benchmark runner (BirdNET+ V3.0.1, Perch v2, gated Track D)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.audio.features import FingerprintedFeatureCache, compute_window_signature
from biocase_training.evaluation.confounding_eval import (
    evaluate_xc_primary_and_cross_source,
    make_xc_primary_headline_summary,
)
from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_cohort_metrics,
    compute_nested_oof_threshold_metrics,
    evaluate_full_and_candidate_clean,
)
from biocase_training.labels.policy import DEFAULT_TARGETS, PolicyBlockedError, TrainingLabelPolicy, derive_training_masks
from biocase_training.models.interfaces import AudioEncoderAdapter, ModelContractError
from biocase_training.models.optional_transformer.adapter import OptionalTransformerGate
from biocase_training.models.task_trained.models import build_linear_mean_pool_baseline
from biocase_training.registry.run_registry import atomic_write_json
from biocase_training.training.mil_runner import BagTensorSample, MILTrainConfig, run_mil_cross_validation


def run_frozen_encoder_benchmark(
    adapter: AudioEncoderAdapter,
    windows_by_instance: dict[str, np.ndarray],
    audio_sha_by_instance: dict[str, str],
    manifest_df: pd.DataFrame,
    cache_dir: Path,
    output_dir: Path,
    label_policy: TrainingLabelPolicy,
    pooling_mode: str = "mean",
    epochs: int = 5,
    seed: int = 202604,
    bootstrap_replicates: int = 200,
    common_eligible_ids: set[str] | None = None,
    optional_transformer_gate: OptionalTransformerGate | None = None,
    window_meta_by_instance: dict[str, tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]] | None = None,
    dataset_release_id: str | None = None,
    dataset_manifest_sha256: str | None = None,
    dataset_schema_version: str | None = None,
    split_fold_protocol: str | None = None,
    policy_versions_and_hashes: dict[str, Any] | None = None,
    approved_checkpoint_sha256s: list[str] | None = None,
    required_exposure_cohorts: list[str] | None = None,
    allowed_exposure_labels: list[str] | None = None,
    threshold_method: str = "max_f1",
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
    grouping_overlay_version: str | None = None,
    overlay_manifest_sha256: str | None = None,
    primary_metric: str = "macro_average_precision",
    threshold_source: str | None = None,
) -> dict[str, Any]:
    """Run zero-shot native reference + frozen-embedding linear/MIL CV benchmark.

    - Enforces approved `TrainingLabelPolicy` via `derive_training_masks` (positive-source rules,
      conflict exclusions, and permitted negative strata) for BOTH zero-shot eval and fitted head CV.
    - Requires pinned checkpoint_sha256 & verified license on adapter.entry.
    - Enforces OptionalTransformerGate when adapter.entry.role == 'optional_transformer'.
    - Caches embeddings/native scores under (instance_id, audio_sha256, checkpoint_sha256, preprocess_fp, window_signature).
    - Separates zero-shot native scores (`is_zero_shot_native=True`) from fitted head OOF scores (`False`).
    """
    issues = label_policy.unresolved_decisions()
    if issues:
        raise PolicyBlockedError(
            "Encoder benchmark blocked by unapproved / incomplete training_label_policy: " + "; ".join(issues)
        )
    entry = adapter.entry
    entry.validate_pinned(require_checkpoint_sha256=True)
    allowed_shas = {str(s).strip().lower() for s in (approved_checkpoint_sha256s or []) if str(s).strip()}
    if not allowed_shas or str(entry.checkpoint_sha256).strip().lower() not in allowed_shas:
        raise PolicyBlockedError(
            f"Pretrained checkpoint SHA-256 {entry.checkpoint_sha256!r} is not in the non-empty "
            "exposure_policy.approved_pretrained_checkpoints allowlist."
        )
    exposures = entry.cohort_exposure
    if not required_exposure_cohorts or not allowed_exposure_labels or not isinstance(exposures, dict):
        raise PolicyBlockedError("Encoder benchmark requires the approved exposure matrix policy and model cohort exposures.")
    missing_cohorts = sorted(set(required_exposure_cohorts) - set(map(str, exposures)))
    if missing_cohorts:
        raise PolicyBlockedError(f"Model exposure declaration is missing required cohort(s): {missing_cohorts}.")
    invalid_exposures = {
        str(cohort): str(exposures[cohort])
        for cohort in required_exposure_cohorts
        if str(exposures[cohort]) not in set(allowed_exposure_labels)
    }
    if invalid_exposures:
        raise PolicyBlockedError(f"Model exposure declaration contains labels not allowed by policy: {invalid_exposures}.")
    if label_policy.pretrained_exposure_policy == "not_applicable_task_trained":
        raise PolicyBlockedError(
            "Encoder benchmark blocked: training_label_policy.pretrained_exposure_policy cannot be "
            "'not_applicable_task_trained' for a pretrained encoder benchmark."
        )
    if entry.role == "optional_transformer":
        if optional_transformer_gate is None:
            raise ModelContractError("Track D optional transformer benchmark requires OptionalTransformerGate.")
        optional_transformer_gate.check()

    output_dir.mkdir(parents=True, exist_ok=True)
    cache = FingerprintedFeatureCache(cache_dir)
    preprocess_fp = f"{entry.model_name}_{entry.version}_{entry.sample_rate_hz}_{entry.segment_length_s}"

    # Apply BOTH training-scope mask (for fitting) and full cross-source eval mask (for diagnostics)
    train_masked = derive_training_masks(
        manifest_df,
        label_policy,
        held_out_fold=None,
        role_filter="development_all",
        model_cohort_exposure=dict(exposures),
        apply_training_cohort_scope=True,
        fold_col=fold_col,
    )
    dev = derive_training_masks(
        manifest_df,
        label_policy,
        held_out_fold=None,
        role_filter="eval_only",
        model_cohort_exposure=dict(exposures),
        apply_training_cohort_scope=False,
        fold_col=fold_col,
    )
    allowed_roles = set(label_policy.allowed_development_roles) - set(label_policy.forbidden_roles) - {"locked_test", "excluded"}
    dev = dev[dev["split_role"].isin(allowed_roles)].copy()
    train_masked = train_masked[train_masked["split_role"].isin(allowed_roles)].copy()
    assert_locked_test_excluded(dev["split_role"], f"encoder_benchmark:{entry.model_name}")

    target_ids = list(DEFAULT_TARGETS)
    rec_ids = sorted(i for i in dev["instance_id"].astype(str).unique() if i in windows_by_instance)
    skipped_ids = sorted(set(dev["instance_id"].astype(str).unique()) - set(rec_ids))

    # Extract/cache frozen embeddings & native scores WITH exact window ID/timestamp signature
    emb_by_iid: dict[str, np.ndarray] = {}
    native_by_iid: dict[str, np.ndarray] = {}
    for iid in rec_ids:
        a_sha = str(audio_sha_by_instance.get(iid, ""))
        if not a_sha:
            raise ValueError(f"Missing audio_sha256 for '{iid}' in encoder benchmark cache.")
        if window_meta_by_instance is None or iid not in window_meta_by_instance:
            raise ValueError(
                f"Missing exact Dataset v1 window IDs/timestamps for instance '{iid}' in run_frozen_encoder_benchmark. "
                "Supply window_meta_by_instance={iid: (window_ids, starts_s, ends_s)}."
            )
        w_ids, w_starts, w_ends = window_meta_by_instance[iid]
        wins = windows_by_instance[iid]
        if not (len(w_ids) == len(w_starts) == len(w_ends) == int(wins.shape[0])):
            raise ValueError(
                f"Window metadata length mismatch for '{iid}': wins={wins.shape[0]}, "
                f"ids={len(w_ids)}, starts={len(w_starts)}, ends={len(w_ends)}."
            )
        win_sig = compute_window_signature(w_ids, w_starts, w_ends)
        adapter.validate_input(wins, entry.sample_rate_hz)

        emb = cache.get(iid, a_sha, str(entry.checkpoint_sha256), f"{preprocess_fp}_emb", window_signature=win_sig)
        if emb is None:
            emb = adapter.extract_embeddings(wins, entry.sample_rate_hz)
            cache.put(
                iid,
                a_sha,
                str(entry.checkpoint_sha256),
                f"{preprocess_fp}_emb",
                emb,
                window_signature=win_sig,
                extra_meta={"window_ids": list(w_ids), "starts_s": list(w_starts), "ends_s": list(w_ends)},
            )
        emb_by_iid[iid] = emb

        nat = cache.get(iid, a_sha, str(entry.checkpoint_sha256), f"{preprocess_fp}_native", window_signature=win_sig)
        if nat is None:
            nat = adapter.predict_native_scores(wins, entry.sample_rate_hz)
            cache.put(
                iid,
                a_sha,
                str(entry.checkpoint_sha256),
                f"{preprocess_fp}_native",
                nat,
                window_signature=win_sig,
                extra_meta={"window_ids": list(w_ids), "starts_s": list(w_starts), "ends_s": list(w_ends)},
            )
        native_by_iid[iid] = nat

    # 1. Evaluate zero-shot native target scores strictly on policy-masked rows (NOT Dataset-v1-fitted!)
    zs_rows: list[dict[str, Any]] = []
    by_iid_target = dev.set_index(["instance_id", "target_id"])
    for iid in rec_ids:
        bag_nat = native_by_iid[iid].mean(axis=0)
        for c, tid in enumerate(target_ids):
            if (iid, tid) not in by_iid_target.index:
                continue
            r = by_iid_target.loc[(iid, tid)]
            if float(r["training_loss_mask"]) <= 0.0:
                continue
            eff_gid = str(r[group_key]) if group_key in r.index else str(r["split_group_id"])
            eff_fld = int(r[fold_col]) if fold_col in r.index else int(r["development_fold"])
            v1_gid = str(r["v1_split_group_id"]) if "v1_split_group_id" in r.index else str(r["split_group_id"])
            v1_fld = int(r["v1_development_fold"]) if "v1_development_fold" in r.index else int(r["development_fold"])
            zs_rec: dict[str, Any] = {
                "instance_id": iid,
                "split_group_id": eff_gid,
                "development_fold": eff_fld,
                "v1_split_group_id": v1_gid,
                "v1_development_fold": v1_fld,
                "split_role": str(r["split_role"]),
                "source_cohort": str(r["source_cohort"]),
                "target_id": tid,
                "y": int(round(float(r["training_y"]))),
                "prob": float(bag_nat[c]),
                "decoded_duration_s": float(r["decoded_duration_s"]) if pd.notna(r["decoded_duration_s"]) else 0.0,
                "possible_overlap_cross_split": bool(r.get("possible_overlap_cross_split", False)),
                "is_zero_shot_native": True,
            }
            if group_key == "overlay_group_id":
                zs_rec["overlay_group_id"] = eff_gid
            if fold_col == "overlay_development_fold":
                zs_rec["overlay_development_fold"] = eff_fld
            if "rw_stream_key" in r.index and pd.notna(r["rw_stream_key"]):
                zs_rec["rw_stream_key"] = str(r["rw_stream_key"])
            zs_rows.append(zs_rec)
    zs_df = pd.DataFrame(zs_rows)
    zs_summary: dict[str, Any] = {"status": "empty", "is_zero_shot_native": True}
    if not zs_df.empty:
        zs_df.to_parquet(output_dir / "zero_shot_native_predictions.parquet", index=False)
        zs_per_t: dict[str, Any] = {}
        zs_thresholds: dict[str, float] = {}
        zs_aps: list[float] = []
        eval_modes: set[str] = set()
        for tid in sorted(zs_df["target_id"].unique()):
            tdf = zs_df[zs_df["target_id"] == tid]
            elig_h = (
                float(tdf["decoded_duration_s"].fillna(0.0).sum() / 3600.0)
                if "decoded_duration_s" in tdf.columns
                else None
            )
            m = compute_nested_oof_threshold_metrics(
                tdf,
                method=str(threshold_method),
                n_groups=int(tdf["split_group_id"].nunique()),
                eligible_hours=elig_h,
            )
            zs_per_t[tid] = m
            zs_thresholds[tid] = float(m["deployment_threshold"])
            if m.get("status") == "ok":
                eval_modes.add(str(m.get("threshold_eval_mode")))
            if m["average_precision"] is not None:
                zs_aps.append(float(m["average_precision"]))
        zs_eval_mode = (
            "nested_out_of_fold"
            if eval_modes == {"nested_out_of_fold"}
            else (next(iter(eval_modes)) if len(eval_modes) == 1 else "unavailable_insufficient_folds")
        )
        zs_xc_eval: dict[str, Any] | None = None
        zs_xc_headline: dict[str, Any] | None = None
        if "source_cohort" in zs_df.columns and (zs_df["source_cohort"].astype(str) == "xeno-canto").any():
            zs_xc_eval = evaluate_xc_primary_and_cross_source(
                zs_df,
                threshold_method=str(threshold_method),
                fold_col="development_fold",
                cluster_col="split_group_id",
                rw_stream_col="rw_stream_key" if "rw_stream_key" in zs_df.columns else None,
                bootstrap_replicates=bootstrap_replicates,
                seed=seed,
            )
            zs_xc_headline = make_xc_primary_headline_summary(zs_xc_eval)
        zs_v2_th = bool(
            zs_xc_eval is not None
            and (
                threshold_source == "xeno-canto_oof_only"
                or primary_metric == "within_xc_macro_average_precision"
                or overlay_manifest_sha256 is not None
            )
        )
        zs_canonical_th = dict(zs_xc_headline["xc_thresholds"]) if zs_v2_th and zs_xc_headline is not None else zs_thresholds
        zs_summary = {
            "status": "ok",
            "is_zero_shot_native": True,
            "threshold_method": str(threshold_method),
            "threshold_eval_mode": zs_eval_mode,
            "threshold_source": "xeno-canto_oof_only" if zs_v2_th else "pooled_oof_legacy",
            "thresholds_oof": zs_canonical_th,
            "deployment_thresholds_oof": zs_canonical_th,
            "pooled_diagnostic_thresholds_oof": zs_thresholds,
            "pooled_is_headline_metric": False,
            "within_xc_macro_average_precision": (
                zs_xc_headline["primary_xc_macro_ap"] if zs_xc_headline is not None else None
            ),
            "primary_within_xc_headline": zs_xc_headline,
            "xc_primary_and_cross_source": zs_xc_eval,
            "macro_average_precision": round(float(np.mean(zs_aps)), 5) if zs_aps else None,
            "per_target": zs_per_t,
            "cluster_bootstrap": cluster_bootstrap_macro_ap(zs_df, prob_col="prob", replicates=bootstrap_replicates, seed=seed),
            "cohort_metrics": compute_cohort_metrics(zs_df, prob_col="prob"),
            "overlap_sensitivity": evaluate_full_and_candidate_clean(
                zs_df,
                prob_col="prob",
                candidate_excluded_ids=set(zs_df.loc[zs_df["possible_overlap_cross_split"], "instance_id"].astype(str)),
            ),
        }

    # 2. Build BagTensorSamples for frozen-embedding linear/MIL 5-fold CV (requires OOF!)
    # Training uses `train_masked` (honoring training_cohort_scope); eval retains `dev` cross-source rows.
    tr_by_iid = {str(k): g for k, g in train_masked.groupby("instance_id", sort=False)}
    samples: list[BagTensorSample] = []
    for iid in rec_ids:
        if common_eligible_ids is not None and iid not in common_eligible_ids:
            continue
        sub = dev[dev["instance_id"] == iid]
        sub_tr = tr_by_iid.get(iid)
        first = sub.iloc[0]
        y = np.full(len(target_ids), np.nan, dtype=np.float32)
        m = np.zeros(len(target_ids), dtype=np.float32)
        w = np.ones(len(target_ids), dtype=np.float32)
        ev_y = np.full(len(target_ids), np.nan, dtype=np.float32)
        ev_m = np.zeros(len(target_ids), dtype=np.float32)
        for c, tid in enumerate(target_ids):
            tr_ev = sub[sub["target_id"] == tid]
            if not tr_ev.empty:
                re = tr_ev.iloc[0]
                if float(re["training_loss_mask"]) > 0.0:
                    ev_y[c] = float(re["training_y"])
                    ev_m[c] = 1.0
            if sub_tr is not None:
                tr_row = sub_tr[sub_tr["target_id"] == tid]
                if not tr_row.empty:
                    rt = tr_row.iloc[0]
                    if float(rt["training_loss_mask"]) > 0.0:
                        y[c] = float(rt["training_y"])
                        m[c] = 1.0
                        w[c] = float(rt["training_target_weight"])
        if m.sum() == 0 and ev_m.sum() == 0:
            continue
        w_ids, w_starts, w_ends = window_meta_by_instance[iid]  # type: ignore[index]
        samples.append(
            BagTensorSample(
                instance_id=iid,
                split_group_id=str(first["split_group_id"]),
                hard_group_id=str(first["hard_group_id"]),
                session_cluster_id=str(first["session_cluster_id"]),
                split_role=str(first["split_role"]),
                development_fold=int(first["development_fold"]),
                source_cohort=str(first["source_cohort"]),
                features=emb_by_iid[iid],
                y=y,
                mask=m,
                weights=w,
                decoded_duration_s=float(first["decoded_duration_s"]) if pd.notna(first["decoded_duration_s"]) else 0.0,
                possible_overlap_cross_split=bool(first.get("possible_overlap_cross_split", False)),
                window_ids=w_ids,
                window_starts_s=w_starts,
                window_ends_s=w_ends,
                overlay_group_id=(
                    str(first["overlay_group_id"])
                    if "overlay_group_id" in first.index and pd.notna(first["overlay_group_id"])
                    else None
                ),
                overlay_development_fold=(
                    int(first["overlay_development_fold"])
                    if "overlay_development_fold" in first.index and pd.notna(first["overlay_development_fold"])
                    else None
                ),
                rw_stream_key=(
                    str(first["rw_stream_key"])
                    if "rw_stream_key" in first.index and pd.notna(first["rw_stream_key"]) and str(first["rw_stream_key"]).strip()
                    else None
                ),
                v1_split_group_id=str(first["v1_split_group_id"]) if "v1_split_group_id" in first.index else str(first["split_group_id"]),
                v1_development_fold=int(first["v1_development_fold"]) if "v1_development_fold" in first.index else int(first["development_fold"]),
                eval_y=ev_y,
                eval_mask=ev_m,
            )
        )

    emb_dim = int(entry.embedding_dim)
    from biocase_training.mil.pooling import build_torch_mil_head

    def _factory() -> Any:
        if pooling_mode == "linear_mean_pool":
            return build_linear_mean_pool_baseline(input_dim=emb_dim, num_targets=len(target_ids))
        return build_torch_mil_head(input_dim=emb_dim, num_targets=len(target_ids), mode=pooling_mode)

    mil_cfg = MILTrainConfig(
        experiment_id=f"{entry.model_name}_{pooling_mode}",
        model_family=entry.family,
        pooling_mode="mean" if pooling_mode == "linear_mean_pool" else pooling_mode,
        epochs=epochs,
        seed=seed,
        threshold_method=threshold_method,
        bootstrap_replicates=bootstrap_replicates,
        dataset_release_id=dataset_release_id,
        dataset_manifest_sha256=dataset_manifest_sha256,
        dataset_schema_version=dataset_schema_version,
        split_fold_protocol=split_fold_protocol,
        policy_versions_and_hashes=dict(policy_versions_and_hashes or {}),
        grouping_overlay_version=grouping_overlay_version,
        overlay_manifest_sha256=overlay_manifest_sha256,
        group_key=group_key,
        fold_col=fold_col,
        primary_metric=primary_metric,
        threshold_source=threshold_source,
        preprocessing_config={
            "preprocess_fp": preprocess_fp,
            "sample_rate_hz": entry.sample_rate_hz,
            "segment_length_s": entry.segment_length_s,
            "checkpoint_sha256": entry.checkpoint_sha256,
        },
    )
    fitted_summary = run_mil_cross_validation(samples, _factory, mil_cfg, output_dir / "fitted_head_cv")

    result = {
        "model_name": entry.model_name,
        "version": entry.version,
        "dataset_release_id": dataset_release_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_schema_version": dataset_schema_version,
        "grouping_overlay_version": grouping_overlay_version,
        "overlay_manifest_sha256": overlay_manifest_sha256,
        "group_key": group_key,
        "fold_col": fold_col,
        "primary_metric": primary_metric,
        "threshold_source": threshold_source,
        "checkpoint_sha256": entry.checkpoint_sha256,
        "license_name": entry.license_name,
        "cohort_exposure": entry.cohort_exposure,
        "pretrained_exposure_policy_applied": str(label_policy.pretrained_exposure_policy),
        "exposure_status_row_counts": {
            str(k): int(v) for k, v in dev["pretrained_exposure_status"].value_counts().sort_index().items()
        }
        if "pretrained_exposure_status" in dev.columns
        else {},
        "instances_evaluated": len(rec_ids),
        "instances_skipped": len(skipped_ids),
        "common_subset_filtered": common_eligible_ids is not None,
        "zero_shot_native_summary": zs_summary,
        "fitted_head_cv_summary": fitted_summary,
    }
    atomic_write_json(output_dir / "benchmark_summary.json", result)
    return result
