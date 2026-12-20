"""Phase 5: Executable encoder benchmark runner (BirdNET+ V3.0.1, Perch v2, gated Track D)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.audio.features import FingerprintedFeatureCache
from biocase_training.evaluation.metrics import (
    assert_locked_test_excluded,
    cluster_bootstrap_macro_ap,
    compute_binary_target_metrics,
    compute_cohort_metrics,
    evaluate_full_and_candidate_clean,
    select_oof_threshold,
)
from biocase_training.labels.policy import DEFAULT_TARGETS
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
    pooling_mode: str = "mean",
    epochs: int = 5,
    seed: int = 202604,
    bootstrap_replicates: int = 200,
    common_eligible_ids: set[str] | None = None,
    optional_transformer_gate: OptionalTransformerGate | None = None,
    window_meta_by_instance: dict[str, tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]] | None = None,
) -> dict[str, Any]:
    """Run zero-shot native reference + frozen-embedding linear/MIL CV benchmark.

    - Requires pinned checkpoint_sha256 & verified license on adapter.entry.
    - Enforces OptionalTransformerGate when adapter.entry.role == 'optional_transformer'.
    - Caches embeddings/native scores under (instance_id, audio_sha256, checkpoint_sha256, preprocess_fp).
    - Separates zero-shot native scores (`is_zero_shot_native=True`) from fitted head OOF scores (`False`).
    """
    entry = adapter.entry
    entry.validate_pinned(require_checkpoint_sha256=True)
    if entry.role == "optional_transformer":
        if optional_transformer_gate is None:
            raise ModelContractError("Track D optional transformer benchmark requires OptionalTransformerGate.")
        optional_transformer_gate.check()

    output_dir.mkdir(parents=True, exist_ok=True)
    cache = FingerprintedFeatureCache(cache_dir)
    preprocess_fp = f"{entry.model_name}_{entry.version}_{entry.sample_rate_hz}_{entry.segment_length_s}"

    dev = manifest_df[
        manifest_df["split_role"].isin(["train", "validation"]) & (manifest_df["formal_use_status"] == "permitted")
    ].copy()
    assert_locked_test_excluded(dev["split_role"], f"encoder_benchmark:{entry.model_name}")

    target_ids = list(DEFAULT_TARGETS)
    rec_ids = sorted(i for i in dev["instance_id"].astype(str).unique() if i in windows_by_instance)
    skipped_ids = sorted(set(dev["instance_id"].astype(str).unique()) - set(rec_ids))

    # Extract/cache frozen embeddings & native scores
    emb_by_iid: dict[str, np.ndarray] = {}
    native_by_iid: dict[str, np.ndarray] = {}
    for iid in rec_ids:
        a_sha = str(audio_sha_by_instance.get(iid, ""))
        if not a_sha:
            raise ValueError(f"Missing audio_sha256 for '{iid}' in encoder benchmark cache.")
        wins = windows_by_instance[iid]
        adapter.validate_input(wins, entry.sample_rate_hz)

        emb = cache.get(iid, a_sha, str(entry.checkpoint_sha256), f"{preprocess_fp}_emb")
        if emb is None:
            emb = adapter.extract_embeddings(wins, entry.sample_rate_hz)
            cache.put(iid, a_sha, str(entry.checkpoint_sha256), f"{preprocess_fp}_emb", emb)
        emb_by_iid[iid] = emb

        nat = cache.get(iid, a_sha, str(entry.checkpoint_sha256), f"{preprocess_fp}_native")
        if nat is None:
            nat = adapter.predict_native_scores(wins, entry.sample_rate_hz)
            cache.put(iid, a_sha, str(entry.checkpoint_sha256), f"{preprocess_fp}_native", nat)
        native_by_iid[iid] = nat

    # 1. Evaluate zero-shot native target scores (mean across recording windows; NOT Dataset-v1-fitted!)
    zs_rows: list[dict[str, Any]] = []
    by_iid_target = dev.set_index(["instance_id", "target_id"])
    for iid in rec_ids:
        bag_nat = native_by_iid[iid].mean(axis=0)
        for c, tid in enumerate(target_ids):
            if (iid, tid) not in by_iid_target.index:
                continue
            r = by_iid_target.loc[(iid, tid)]
            is_pos = str(r["target_state"]) == "1"
            is_cneg = str(r["bag_state"]) == "0" and bool(r["clean_negative_eligible"])
            if not (is_pos or is_cneg):
                continue
            zs_rows.append(
                {
                    "instance_id": iid,
                    "split_group_id": str(r["split_group_id"]),
                    "development_fold": int(r["development_fold"]),
                    "split_role": str(r["split_role"]),
                    "source_cohort": str(r["source_cohort"]),
                    "target_id": tid,
                    "y": 1 if is_pos else 0,
                    "prob": float(bag_nat[c]),
                    "decoded_duration_s": float(r["decoded_duration_s"]) if pd.notna(r["decoded_duration_s"]) else 0.0,
                    "possible_overlap_cross_split": bool(r.get("possible_overlap_cross_split", False)),
                    "is_zero_shot_native": True,
                }
            )
    zs_df = pd.DataFrame(zs_rows)
    zs_summary: dict[str, Any] = {"status": "empty", "is_zero_shot_native": True}
    if not zs_df.empty:
        zs_df.to_parquet(output_dir / "zero_shot_native_predictions.parquet", index=False)
        zs_per_t: dict[str, Any] = {}
        zs_aps: list[float] = []
        for tid in sorted(zs_df["target_id"].unique()):
            tdf = zs_df[zs_df["target_id"] == tid]
            th = select_oof_threshold(tdf["y"].to_numpy(), tdf["prob"].to_numpy(), split_roles=tdf["split_role"])
            m = compute_binary_target_metrics(tdf["y"].to_numpy(), tdf["prob"].to_numpy(), threshold=th, n_groups=int(tdf["split_group_id"].nunique()))
            zs_per_t[tid] = m
            if m["average_precision"] is not None:
                zs_aps.append(float(m["average_precision"]))
        zs_summary = {
            "status": "ok",
            "is_zero_shot_native": True,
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
    samples: list[BagTensorSample] = []
    for iid in rec_ids:
        if common_eligible_ids is not None and iid not in common_eligible_ids:
            continue
        sub = dev[dev["instance_id"] == iid]
        first = sub.iloc[0]
        y = np.full(len(target_ids), np.nan, dtype=np.float32)
        m = np.zeros(len(target_ids), dtype=np.float32)
        w = np.ones(len(target_ids), dtype=np.float32)
        for c, tid in enumerate(target_ids):
            tr = sub[sub["target_id"] == tid]
            if tr.empty:
                continue
            r = tr.iloc[0]
            if str(r["target_state"]) == "1":
                y[c], m[c] = 1.0, 1.0
            elif str(r["bag_state"]) == "0" and bool(r["clean_negative_eligible"]):
                y[c], m[c] = 0.0, 1.0
        if m.sum() == 0:
            continue
        if window_meta_by_instance is None or iid not in window_meta_by_instance:
            raise ValueError(
                f"Missing exact Dataset v1 window IDs/timestamps for instance '{iid}' in run_frozen_encoder_benchmark. "
                "Supply window_meta_by_instance={iid: (window_ids, starts_s, ends_s)}."
            )
        w_ids, w_starts, w_ends = window_meta_by_instance[iid]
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
        bootstrap_replicates=bootstrap_replicates,
    )
    fitted_summary = run_mil_cross_validation(samples, _factory, mil_cfg, output_dir / "fitted_head_cv")

    result = {
        "model_name": entry.model_name,
        "version": entry.version,
        "checkpoint_sha256": entry.checkpoint_sha256,
        "license_name": entry.license_name,
        "cohort_exposure": entry.cohort_exposure,
        "instances_evaluated": len(rec_ids),
        "instances_skipped": len(skipped_ids),
        "common_subset_filtered": common_eligible_ids is not None,
        "zero_shot_native_summary": zs_summary,
        "fitted_head_cv_summary": fitted_summary,
    }
    atomic_write_json(output_dir / "benchmark_summary.json", result)
    return result
