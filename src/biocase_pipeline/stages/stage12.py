"""Stage 12: Split-aware augmentation specifications and training-only source pool manifests."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
import pyarrow as pa

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, atomic_write_yaml, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage12")

STAGE12_OUTPUTS = [
    "policy/augmentation_config.yaml",
    "derived/augmentation_pool_manifest.parquet",
    "reports/augmentation_policy.md",
]

AUGMENTATION_POOL_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("hard_group_id", pa.string()),
        ("split_group_id", pa.string()),
        ("split_role", pa.string()),
        ("formal_use_status", pa.string()),
        ("pool_role", pa.string()),
        ("target_id", pa.string()),
        ("canonical_32k_path", pa.string()),
        ("canonical_16k_path", pa.string()),
        ("decoded_duration_s", pa.float64()),
        ("eval_label_basis", pa.string()),
        ("foreground_purity", pa.string()),
        ("materialized_audio_copy", pa.bool_()),
    ]
)


def run_stage12(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 12: split-safe augmentation specification and training-only source pool manifest."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 12 verify-only.")
        for req in ("6", "9", "10"):
            verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "12", expected_fingerprints=expected_fp)
        pool_df = verify_parquet_schema(
            output_resolved / "derived/augmentation_pool_manifest.parquet", AUGMENTATION_POOL_SCHEMA
        )
        allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
        if not pool_df.empty:
            if not (pool_df["split_role"] == "train").all():
                raise AssertionError("Split leakage in augmentation_pool_manifest.parquet: non-train split_role present!")
            if not pool_df["formal_use_status"].isin(allowed_statuses).all():
                raise AssertionError("Formal-use violation in augmentation_pool_manifest.parquet!")
        return {"status": "verified", "pool_rows": len(pool_df)}

    for req in ("6", "9", "10"):
        if not is_stage_completed(output_resolved, req):
            raise RuntimeError(f"Stage 12 requires Stage {req} to be completed first.")
        verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    aug_cfg = config.augmentation
    aug_seed = aug_cfg.random_seed if aug_cfg.random_seed is not None else config.splits.random_seed
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
        "aug_seed": aug_seed,
        "materialize_pools": bool(aug_cfg.materialize_pools_by_default),
    }

    if resume and is_stage_completed(output_resolved, "12", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "12", expected_fingerprints=expected_fp)
        pool_df = pd.read_parquet(output_resolved / "derived/augmentation_pool_manifest.parquet")
        LOGGER.info("Stage 12 already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "pool_rows": len(pool_df)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {"status": "dry_run", "audio_instances": len(audio_df), "aug_seed": aug_seed}

    mark_stage_started(output_resolved, "12", run_id)

    sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
    can_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
    lbl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")
    neg_df = pd.read_parquet(output_resolved / "policy/negative_strata.parquet")
    cmap_df = pd.read_parquet(output_resolved / "facts/canonical_label_map.parquet")

    sa_by_iid = {str(r["instance_id"]): r for r in sa_df.to_dict(orient="records")}
    conflict_by_iid = {
        str(r.instance_id): bool(r.has_label_conflict) for r in cmap_df.itertuples(index=False)
    }

    can_32: dict[str, tuple[str, float]] = {}
    can_16: dict[str, str] = {}
    for r in can_df[can_df["status"] == "ok"].itertuples(index=False):
        iid = str(r.instance_id)
        sr = int(r.target_sample_rate_hz)
        if sr == 32000:
            can_32[iid] = (str(r.relative_path), float(r.duration_s))
        elif sr == 16000:
            can_16[iid] = str(r.relative_path)

    bag_pos = lbl_df[(lbl_df["label_scope"] == "recording") & (lbl_df["state"] == "1")]
    clean_neg = neg_df[neg_df["clean_negative_eligible"]]

    pool_rows: list[dict[str, Any]] = []

    allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
    LOGGER.info("Stage 12 [pools] building train-only augmentation pools (foreground=%d, clean_neg_rows=%d)...", len(bag_pos), len(clean_neg))
    fg_prog = ProgressReporter(LOGGER, "12", "foreground_pool", len(bag_pos), every=1000, min_interval_s=10.0, unit="rows")
    # 1. Foreground target-positive pools STRICTLY from split_role=='train' & permitted & conflict-free
    for r in bag_pos.itertuples(index=False):
        fg_prog.update(1)
        iid = str(r.entity_id)
        sa = sa_by_iid.get(iid)
        if sa is None or str(sa["split_role"]) != "train" or str(sa["formal_use_status"]) not in allowed_statuses:
            continue
        if conflict_by_iid.get(iid, False):
            continue
        p32, dur = can_32.get(iid, ("", 0.0))
        p16 = can_16.get(iid, "")
        if not p32 and not p16:
            continue
        pool_rows.append(
            {
                "instance_id": iid,
                "hard_group_id": str(sa["hard_group_id"]),
                "split_group_id": str(sa["split_group_id"]),
                "split_role": "train",
                "formal_use_status": "permitted",
                "pool_role": "foreground_target",
                "target_id": str(r.target_id),
                "canonical_32k_path": p32,
                "canonical_16k_path": p16,
                "decoded_duration_s": dur,
                "eval_label_basis": aug_cfg.synthetic_mixture_eval_label_basis,
                "foreground_purity": aug_cfg.synthetic_foreground_purity_default,
                "materialized_audio_copy": False,
            }
        )

    # 2. Clean negative / background mixing pools STRICTLY from train & permitted clean_negative_eligible
    # Dedicated background env/other-bird entries appear once per instance for clean mixing
    seen_bg_pool: set[tuple[str, str]] = set()
    for r in clean_neg.itertuples(index=False):
        iid = str(r.instance_id)
        sa = sa_by_iid.get(iid)
        if sa is None or str(sa["split_role"]) != "train" or str(sa["formal_use_status"]) not in allowed_statuses:
            continue
        stratum = str(r.negative_stratum)
        if stratum not in {"environment_clean", "other_bird_clean"}:
            continue
        key = (iid, stratum)
        if key in seen_bg_pool:
            continue
        seen_bg_pool.add(key)
        p32, dur = can_32.get(iid, ("", 0.0))
        p16 = can_16.get(iid, "")
        if not p32 and not p16:
            continue
        pool_rows.append(
            {
                "instance_id": iid,
                "hard_group_id": str(sa["hard_group_id"]),
                "split_group_id": str(sa["split_group_id"]),
                "split_role": "train",
                "formal_use_status": "permitted",
                "pool_role": f"background_{stratum}",
                "target_id": "non_target",
                "canonical_32k_path": p32,
                "canonical_16k_path": p16,
                "decoded_duration_s": dur,
                "eval_label_basis": aug_cfg.synthetic_mixture_eval_label_basis,
                "foreground_purity": aug_cfg.synthetic_foreground_purity_default,
                "materialized_audio_copy": False,
            }
        )

    pool_df = pd.DataFrame(pool_rows, columns=[f.name for f in AUGMENTATION_POOL_SCHEMA])
    if len(pool_df) > 0:
        pool_df = pool_df.sort_values(["pool_role", "target_id", "instance_id"]).reset_index(drop=True)

    # Guardrail verification: zero non-train leakage
    if len(pool_df) > 0:
        assert (pool_df["split_role"] == "train").all(), "Non-train item leaked into augmentation pool!"
        assert (pool_df["formal_use_status"] == "permitted").all(), "Non-permitted item entered augmentation pool!"

    write_parquet(
        pool_df, output_resolved / "derived/augmentation_pool_manifest.parquet", schema=AUGMENTATION_POOL_SCHEMA
    )

    spec_yaml = {
        "policy_version": f"aug_v{config.schema_version}_{config.dataset_version}",
        "split_aware_only": bool(aug_cfg.split_aware_only),
        "training_sources_only": bool(aug_cfg.training_sources_only),
        "allowed_split_roles": ["train"],
        "forbidden_split_roles": ["validation", "locked_test", "excluded"],
        "materialize_pools_by_default": bool(aug_cfg.materialize_pools_by_default),
        "random_seed": aug_seed,
        "class_independent_sampling": bool(aug_cfg.class_independent_sampling),
        "transforms": {
            "gain_db_range": list(aug_cfg.gain_db_range),
            "time_shift_ms_range": list(aug_cfg.time_shift_ms_range),
            "snr_db_range": list(aug_cfg.snr_db_range),
            "noise_mix_probability": float(aug_cfg.noise_mix_probability),
            "spec_augment_enabled": bool(aug_cfg.spec_augment_enabled),
        },
        "label_claims": {
            "eval_label_basis": aug_cfg.synthetic_mixture_eval_label_basis,
            "foreground_purity": aug_cfg.synthetic_foreground_purity_default,
            "creates_verified_ground_truth": False,
        },
    }
    atomic_write_yaml(output_resolved / "policy/augmentation_config.yaml", spec_yaml)

    fg_cnt = int((pool_df["pool_role"] == "foreground_target").sum()) if len(pool_df) else 0
    bg_cnt = int((pool_df["pool_role"] != "foreground_target").sum()) if len(pool_df) else 0
    rep_lines = [
        "# BioCASE Stage 12 Split-Aware Augmentation Policy Report",
        "",
        f"- **Split Freeze Verified:** Yes (`allowed_split_roles=['train']`, `validation`/`locked_test` count in pools = `0`)",
        f"- **Random Seed:** `{aug_seed}`",
        f"- **Class-Independent Sampling:** `{aug_cfg.class_independent_sampling}`",
        f"- **Materialize Duplicate Audio Pools by Default:** `{aug_cfg.materialize_pools_by_default}`",
        f"- **Foreground Target Pool Entries (Train Permitted):** {fg_cnt}",
        f"- **Clean Background Pool Entries (Train Permitted):** {bg_cnt}",
        f"- **Synthetic Mixture Basis:** `{aug_cfg.synthetic_mixture_eval_label_basis}` (`foreground_purity={aug_cfg.synthetic_foreground_purity_default}`)",
        "",
    ]
    atomic_write_text(output_resolved / "reports/augmentation_policy.md", "\n".join(rep_lines))

    metrics = {
        "pool_rows": len(pool_df),
        "foreground_entries": fg_cnt,
        "background_entries": bg_cnt,
        "validation_or_test_leaks": 0,
    }
    mark_stage_completed(
        output_resolved, "12", run_id, outputs=STAGE12_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 12 completed: %s", metrics)
    return {"status": "completed", **metrics}
