"""Command-line interface for the BioCASE downstream model-training pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import click
from click.core import ParameterSource
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score

from biocase_training.audio.bags import build_recording_bags
from biocase_training.audio.canonical import load_canonical_audio
from biocase_training.audio.features import (
    FeatureConfig,
    FingerprintedFeatureCache,
    compute_window_signature,
    extract_features,
)
from biocase_training.augmentation.fold_pool import build_fold_augmentation_pool
from biocase_training.cohorts.exposure import exposure_matrix_as_records
from biocase_training.data.manifests import (
    build_fold_manifest,
    build_recording_target_manifest,
    compute_negative_duration_budget,
    reconcile_manifest_counts,
    summarize_cross_target_candidates,
)
from biocase_training.distillation.oof_align import OOFLeakageError
from biocase_training.evaluation.locked_test import (
    compute_preprocessing_fingerprint_from_config,
    run_one_shot_locked_test_evaluation,
)
from biocase_training.evaluation.metrics import (
    FinalLockedTestPermit,
    LockedTestGuardError,
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
)
from biocase_training.export.deployment import (
    HardwareDecisionSpec,
    HardwareGateBlockedError,
    export_esp32_tflite_int8,
    export_host_dynamic_int8_proxy,
)
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    PolicyBlockedError,
    build_policy_decision_report,
    derive_training_masks,
    load_development_cv_policy,
    load_cross_target_policy,
    load_exposure_policy,
    load_selection_policy,
    load_shortcut_policy,
    load_training_label_policy,
)
from biocase_training.models.birdnet.adapter import load_local_birdnet_v3_adapter
from biocase_training.models.interfaces import (
    ModelContractError,
    SUPPORTED_TRAINING_ARCHITECTURES,
    reconstruct_model_from_verified_checkpoint,
)
from biocase_training.models.perch.adapter import load_local_perch_v2_adapter
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.registry.run_registry import (
    RunManifest,
    get_git_commit,
    is_git_dirty,
    get_training_code_fingerprint,
    atomic_write_json,
    atomic_write_text,
    inspect_runtime,
    is_placeholder_provenance_value,
    register_run_manifest,
    sha256_file,
    sha256_json,
    validate_dataset_provenance,
)
from biocase_training.release.reader import DatasetV1Reader, assert_output_outside_release
from biocase_training.shortcuts.suite import SPECS as XC_SUITE_SPECS, SUITE_ID, write_suite, load_suite, compare_suite, validate_policy_features
from biocase_training.shortcuts.baselines import run_task_matched_shortcut_baseline
from biocase_training.shortcuts.baselines import (
    build_phase_1_5_data_adequacy_report,
    xc_fold_support,
    run_shortcut_ablation_suite,
)
from biocase_training.training.encoder_benchmark import run_frozen_encoder_benchmark
from biocase_training.training.mil_runner import (
    AugmentationConfig,
    BagTensorSample,
    MILTrainConfig,
    run_mil_cross_validation,
    run_multi_seed_mil_cv,
    build_baseline_oof_audit,
    validate_baseline_oof_against_eval,
)
from biocase_training.training.teacher_pipeline import (
    attach_aligned_teacher_targets_to_student_bags,
    compare_direct_vs_distilled_student,
    compute_oof_fold_rows_sha256,
    generate_fitted_teacher_oof_from_folds,
    generate_nested_teacher_oof_for_distillation,
    package_and_audit_oof_teacher_predictions,
    select_research_teacher,
    verify_nested_teacher_oof_artifact,
    verify_teacher_freeze_artifact,
    verify_teacher_oof_artifact,
)
from biocase_training.training.trainer import (
    require_gate_or_raise,
    resolve_effective_overlay_dir,
    verify_phase_1_5_readiness,
)


def _run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def _collect_artifact_hashes(base_dir: Path, rel_paths: list[str]) -> dict[str, str]:
    """Compute SHA-256 digests for all required output files; fail closed if any is missing."""
    out: dict[str, str] = {}
    missing: list[str] = []
    for rel in rel_paths:
        p = base_dir / rel
        if not p.exists() or not p.is_file():
            missing.append(rel)
            continue
        out[rel] = sha256_file(p)
    if missing:
        raise FileNotFoundError(
            f"Required output artifact(s) missing under '{base_dir}': {', '.join(missing)}"
        )
    return out


def _collect_fold_best_checkpoint_hashes(
    base_dir: Path,
    expected_folds: list[int] | None = None,
) -> dict[str, str]:
    """Collect and verify best_model.pt SHA-256 hashes for every completed fold checkpoint."""
    out: dict[str, str] = {}
    for latest_p in sorted(base_dir.glob("fold_*/checkpoints/latest.json")):
        fold_key = latest_p.parts[-3]
        meta = json.loads(latest_p.read_text(encoding="utf-8"))
        best_file = meta.get("best_model_file")
        best_sha = meta.get("best_model_sha256")
        if not best_file or not best_sha:
            raise ValueError(f"Checkpoint metadata '{latest_p}' missing best_model_file or best_model_sha256.")
        best_p = latest_p.parent / str(best_file)
        if not best_p.exists() or not best_p.is_file():
            raise FileNotFoundError(f"Missing best-model checkpoint referenced by '{latest_p}': {best_p}")
        actual_sha = sha256_file(best_p)
        if actual_sha != str(best_sha):
            raise ValueError(
                f"Best-model checkpoint SHA-256 mismatch for '{best_p}': expected={best_sha}, actual={actual_sha}."
            )
        out[fold_key] = actual_sha
    if expected_folds is not None:
        missing_folds = [f"fold_{int(f)}" for f in expected_folds if f"fold_{int(f)}" not in out]
        if missing_folds:
            raise FileNotFoundError(
                f"Missing best-model checkpoint metadata under '{base_dir}' for fold(s): {', '.join(missing_folds)}"
            )
    elif not out:
        raise FileNotFoundError(f"No fold checkpoint metadata (fold_*/checkpoints/latest.json) found under '{base_dir}'.")
    return out


def _disambiguated_input_hashes(paths: list[Path] | tuple[Path, ...]) -> dict[str, str]:
    """Hash input files using collision-free keys even when multiple files share the same basename."""
    out: dict[str, str] = {}
    name_counts: dict[str, int] = {}
    for p in paths:
        name_counts[p.name] = name_counts.get(p.name, 0) + 1
    for i, p in enumerate(paths):
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Required input artifact missing: {p}")
        key = p.name if name_counts[p.name] == 1 else f"{p.parent.name}/{p.name}"
        if key in out:
            key = f"{i}:{p.as_posix()}"
        out[key] = sha256_file(p)
    return out


def _extract_checkpoint_state_and_provenance(checkpoint_path: Path) -> tuple[dict, dict]:
    """Load a Phase 4/8 training checkpoint and require valid non-placeholder Dataset v1 provenance."""
    import torch

    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        raise click.ClickException(f"Checkpoint file missing: {checkpoint_path}")
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise click.ClickException(
            f"Checkpoint '{checkpoint_path}' must be a training checkpoint dict containing 'model_state_dict' and 'metadata' "
            "with Dataset v1 provenance (raw state_dict without provenance is rejected)."
        )
    ck_meta = payload.get("metadata")
    if not isinstance(ck_meta, dict):
        raise click.ClickException(
            f"Checkpoint '{checkpoint_path}' is missing 'metadata' dict with Dataset v1 provenance."
        )
    try:
        rel_id, rel_sha, rel_schema = validate_dataset_provenance(
            ck_meta.get("dataset_release_id"),
            ck_meta.get("dataset_manifest_sha256"),
            ck_meta.get("dataset_schema_version"),
            context=f"Checkpoint '{checkpoint_path.name}'",
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from None
    raw_proto = str(ck_meta.get("split_fold_protocol") or "").strip()
    if is_placeholder_provenance_value(raw_proto):
        raise click.ClickException(
            f"Checkpoint '{checkpoint_path}' is missing valid 'split_fold_protocol' metadata (got {ck_meta.get('split_fold_protocol')!r})."
        )
    provenance = {
        "dataset_release_id": rel_id,
        "dataset_manifest_sha256": rel_sha,
        "dataset_schema_version": rel_schema,
        "split_fold_protocol": raw_proto,
        "policy_versions_and_hashes": dict(ck_meta.get("policy_versions_and_hashes") or {}),
        "preprocessing_config": dict(ck_meta.get("preprocessing_config") or {}),
        "training_code_fingerprint": ck_meta.get("training_code_fingerprint"),
        "data_manifest_hash": ck_meta.get("data_manifest_hash"),
        "held_out_fold": ck_meta.get("held_out_fold"),
        "fold_col": ck_meta.get("fold_col"),
        "grouping_overlay_version": ck_meta.get("grouping_overlay_version"),
        "overlay_manifest_sha256": ck_meta.get("overlay_manifest_sha256"),
        "source_teacher_oof_sha256": ck_meta.get("source_teacher_oof_sha256"),
    }
    return payload["model_state_dict"], provenance


def _cli_overrode(ctx: click.Context, param_name: str) -> bool:
    return ctx.get_parameter_source(param_name) == ParameterSource.COMMANDLINE


def _load_yaml_dict_optional(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise click.ClickException(f"Config file must be a YAML mapping: {path}")
    return raw


def _validate_distillation_config(raw: dict) -> dict:
    allowed = {
        "enabled",
        "alignment_method",
        "min_overlap_fraction",
        "min_coverage_fraction",
        "temperature",
        "kd_weight",
        "require_oof_audit_pass",
        "exclude_locked_test_from_targets",
    }
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise click.ClickException(f"Unsupported distillation config key(s): {unknown}.")
    if raw.get("enabled") is not True:
        raise click.ClickException("Knowledge distillation is disabled in distillation.yaml; refusing KD execution.")
    if raw.get("require_oof_audit_pass") is not True:
        raise click.ClickException("distillation.require_oof_audit_pass must be true.")
    if raw.get("exclude_locked_test_from_targets") is not True:
        raise click.ClickException("distillation.exclude_locked_test_from_targets must be true.")
    method = str(raw.get("alignment_method", ""))
    if method not in {"overlap_weighted_mean", "max_overlap_window"}:
        raise click.ClickException(f"Unsupported distillation alignment_method: {method!r}.")
    vals = {
        "min_overlap_fraction": float(raw.get("min_overlap_fraction", float("nan"))),
        "min_coverage_fraction": float(raw.get("min_coverage_fraction", float("nan"))),
        "temperature": float(raw.get("temperature", float("nan"))),
        "kd_weight": float(raw.get("kd_weight", float("nan"))),
    }
    if not 0.0 < vals["min_overlap_fraction"] <= 1.0:
        raise click.ClickException("distillation.min_overlap_fraction must lie in (0, 1].")
    if not 0.0 < vals["min_coverage_fraction"] <= 1.0:
        raise click.ClickException("distillation.min_coverage_fraction must lie in (0, 1].")
    if not np.isfinite(vals["temperature"]) or vals["temperature"] <= 0.0:
        raise click.ClickException("distillation.temperature must be positive and finite.")
    if not np.isfinite(vals["kd_weight"]) or not 0.0 < vals["kd_weight"] <= 1.0:
        raise click.ClickException("distillation.kd_weight must lie in (0, 1].")
    return {
        "enabled": True,
        "alignment_method": method,
        **vals,
        "require_oof_audit_pass": True,
        "exclude_locked_test_from_targets": True,
    }


def _resolve_seeds(raw_cfg: dict, cli_seed: int | None, cli_seeds: str | None) -> list[int]:
    if cli_seeds is not None and cli_seeds.strip():
        vals = [int(x.strip()) for x in cli_seeds.split(",") if x.strip()]
        if not vals:
            raise click.UsageError("--seeds must contain at least one integer seed.")
        return vals
    if cli_seed is not None:
        return [int(cli_seed)]
    if isinstance(raw_cfg.get("seeds"), list) and raw_cfg["seeds"]:
        return [int(x) for x in raw_cfg["seeds"]]
    return [int(raw_cfg.get("seed", 202604))]


def _load_augmentation_config(policy_dir: Path, allow_val_sources_default: bool = False) -> AugmentationConfig:
    aug_p = policy_dir / "augmentation.yaml"
    raw = _load_yaml_dict_optional(aug_p)
    if not raw:
        return AugmentationConfig(allow_validation_role_sources=allow_val_sources_default)
    tr = raw.get("transforms") or {}
    sa = tr.get("spec_augment") or {}
    gain = tr.get("gain_db_range", [0.0, 0.0])
    gain_pair = (float(gain[0]), float(gain[1])) if isinstance(gain, (list, tuple)) and len(gain) == 2 else (0.0, 0.0)
    return AugmentationConfig(
        training_only=bool(raw.get("training_only", True)),
        fold_specific_filtering_required=bool(raw.get("fold_specific_filtering_required", True)),
        allow_validation_role_sources=bool(raw.get("allow_validation_role_sources", allow_val_sources_default)),
        synthetic_mixing_enabled=bool(raw.get("synthetic_mixing_enabled", False)),
        gain_db_range=gain_pair,
        max_time_shift_ms=float(tr.get("max_time_shift_ms", 0.0)),
        spec_augment_enabled=bool(sa.get("enabled", False)),
        max_freq_mask=int(sa.get("max_freq_mask", 8)),
        max_time_mask=int(sa.get("max_time_mask", 16)),
        num_freq_masks=int(sa.get("num_freq_masks", 1)),
        num_time_masks=int(sa.get("num_time_masks", 1)),
    )


def _compute_fold_aug_pool_hashes(reader: DatasetV1Reader, allow_validation_role_sources: bool) -> dict[str, str]:
    sa_df = reader.read_table("policy/split_assignments.parquet")
    aug_df = reader.read_table("derived/augmentation_pool_manifest.parquet")
    folds = sorted(
        int(f)
        for f in sa_df.loc[sa_df["split_role"].isin(["train", "validation"]), "development_fold"].unique()
        if int(f) >= 0
    )
    out: dict[str, str] = {}
    for f in folds:
        _, meta = build_fold_augmentation_pool(
            aug_df, sa_df, held_out_fold=f, allow_validation_role_sources=allow_validation_role_sources
        )
        out[str(f)] = str(meta["pool_manifest_sha256"])
    return out


def _build_feature_config_from_dict(
    fc_dict: dict,
    default_feature_type: str,
    default_sample_rate_hz: int,
    default_n_mels: int,
    default_f_max_hz: float,
) -> FeatureConfig:
    sr = int(fc_dict.get("sample_rate_hz", default_sample_rate_hz))
    f_max_cap = sr / 2.0 - (200.0 if sr <= 16000 else 500.0)
    return FeatureConfig(
        feature_type=str(fc_dict.get("feature_type", default_feature_type)),
        sample_rate_hz=sr,
        channels=int(fc_dict.get("channels", 1)),
        n_fft=int(fc_dict.get("n_fft", 1024)),
        win_length=int(fc_dict.get("win_length", 1024)),
        hop_length=int(fc_dict.get("hop_length", 320)),
        n_mels=int(fc_dict.get("n_mels", default_n_mels)),
        f_min_hz=float(fc_dict.get("f_min_hz", 100.0)),
        f_max_hz=min(float(fc_dict.get("f_max_hz", default_f_max_hz)), f_max_cap),
        eps=float(fc_dict.get("eps", 1e-6)),
        common_bandwidth_hz=(float(fc_dict["common_bandwidth_hz"]) if fc_dict.get("common_bandwidth_hz") is not None else None),
        pre_emphasis=float(fc_dict.get("pre_emphasis", 0.0)),
        ei_noise_floor_db=float(fc_dict.get("ei_noise_floor_db", -52.0)),
    )


def _load_bag_samples_from_release(
    reader: DatasetV1Reader,
    manifest_df: pd.DataFrame,
    label_policy: object,
    window_length_s: float,
    sample_rate_hz: int,
    fixed_window_count: int,
    feature_cfg: FeatureConfig,
    cache_dir: Path,
    seed: int = 202604,
    load_raw_waveforms: bool = False,
    all_windows: bool = False,
    fold_col: str = "development_fold",
) -> tuple[list[BagTensorSample], pd.DataFrame, dict]:
    """Load real canonical audio bags & fingerprinted spectrograms strictly honoring no-padding & policy masks.

    Derives separate training masks (enforcing `training_cohort_scope`) and evaluation masks
    (retaining cross-source RW/ESC-50 cohorts for diagnostics), while independently preserving
    original Dataset v1 grouping fields (`v1_split_group_id`, `v1_development_fold`).
    """
    ewi = reader.read_table("policy/evaluation_window_index.parquet")
    allowed_roles = set(getattr(label_policy, "allowed_development_roles")) - {"locked_test", "excluded"}
    bags, bag_stats = build_recording_bags(
        ewi,
        window_length_s=window_length_s,
        fixed_window_count=None if all_windows else fixed_window_count,
        seed=seed,
        teacher_view=False,
        allowed_roles=allowed_roles,
        sampling_strategy="uniform_stratified",
    )
    eff_fold_col = fold_col if fold_col in manifest_df.columns else "development_fold"
    train_masked = derive_training_masks(
        manifest_df,
        label_policy,
        held_out_fold=None,
        role_filter="development_all",
        apply_training_cohort_scope=True,
        fold_col=eff_fold_col,
    )
    eval_masked = derive_training_masks(
        manifest_df,
        label_policy,
        held_out_fold=None,
        role_filter="eval_only",
        apply_training_cohort_scope=False,
        fold_col=eff_fold_col,
    )
    mask_reason_counts = {
        str(k): int(v) for k, v in train_masked["training_mask_reason"].value_counts().sort_index().items()
    }
    eval_by_iid = {str(k): g for k, g in eval_masked.groupby("instance_id", sort=False)}
    train_by_iid = {str(k): g for k, g in train_masked.groupby("instance_id", sort=False)}
    cache = FingerprintedFeatureCache(cache_dir)
    f_fp = feature_cfg.fingerprint()
    sr_col = "canonical_32k_path" if int(sample_rate_hz) == 32000 else "canonical_16k_path"
    sha_col = "canonical_32k_sha256" if int(sample_rate_hz) == 32000 else "canonical_16k_sha256"

    samples: list[BagTensorSample] = []
    win_records: list[dict] = []
    dropped_missing_manifest = 0
    dropped_missing_audio = 0
    dropped_all_masked = 0
    retained_pos_rows = 0
    retained_neg_rows = 0
    retained_train_scope_instances = 0
    retained_eval_only_cross_source_instances = 0

    for bag in bags:
        if all_windows and bag.selected_window_count < fixed_window_count:
            continue
        sub_eval = eval_by_iid.get(bag.instance_id)
        sub_train = train_by_iid.get(bag.instance_id)
        if sub_eval is None:
            dropped_missing_manifest += 1
            continue
        first = sub_eval.iloc[0]
        rel_p = str(first.get(sr_col) or "")
        a_sha = str(first.get(sha_col) or "")
        if not rel_p:
            dropped_missing_audio += 1
            continue
        y = np.full(len(DEFAULT_TARGETS), np.nan, dtype=np.float32)
        m = np.zeros(len(DEFAULT_TARGETS), dtype=np.float32)
        w = np.ones(len(DEFAULT_TARGETS), dtype=np.float32)
        ev_y = np.full(len(DEFAULT_TARGETS), np.nan, dtype=np.float32)
        ev_m = np.zeros(len(DEFAULT_TARGETS), dtype=np.float32)
        for c, tid in enumerate(DEFAULT_TARGETS):
            tr_ev = sub_eval[sub_eval["target_id"] == tid]
            if not tr_ev.empty:
                re = tr_ev.iloc[0]
                if float(re["training_loss_mask"]) > 0.0:
                    ev_y[c] = float(re["training_y"])
                    ev_m[c] = 1.0
            if sub_train is not None:
                tr_row = sub_train[sub_train["target_id"] == tid]
                if not tr_row.empty:
                    rt = tr_row.iloc[0]
                    if float(rt["training_loss_mask"]) > 0.0:
                        y[c] = float(rt["training_y"])
                        m[c] = 1.0
                        w[c] = float(rt["training_target_weight"])
                        if y[c] == 1.0:
                            retained_pos_rows += 1
                        elif y[c] == 0.0:
                            retained_neg_rows += 1
        if m.sum() == 0 and ev_m.sum() == 0:
            dropped_all_masked += 1
            continue
        if m.sum() > 0:
            retained_train_scope_instances += 1
        else:
            retained_eval_only_cross_source_instances += 1
        win_sig = compute_window_signature(bag.window_ids, bag.start_s, bag.end_s)
        cached = cache.get(
            bag.instance_id,
            a_sha,
            "raw_wave",
            f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
            window_signature=win_sig,
            mmap_mode="r",
        )
        if cached is None or load_raw_waveforms:
            # Verify SHA-256 and audio-plan membership without retaining waveforms in RAM.
            wave, sr = load_canonical_audio(reader.release_root, rel_p, expected_sr_hz=sample_rate_hz, expected_sha256=a_sha or None)
            if cached is None:
                segs = [wave[int(round(s_s * sr)) : int(round(e_s * sr))] for s_s, e_s in zip(bag.start_s, bag.end_s)]
                feats_arr = np.stack([extract_features(seg, feature_cfg) for seg in segs], axis=0)
                cache.put(
                    bag.instance_id,
                    a_sha,
                    "raw_wave",
                    f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
                    feats_arr,
                    window_signature=win_sig,
                    extra_meta={
                        "window_ids": [str(w_id) for w_id in bag.window_ids],
                        "starts_s": [float(s_s) for s_s in bag.start_s],
                        "ends_s": [float(e_s) for e_s in bag.end_s],
                    },
                )
                del segs, feats_arr
                cached = cache.get(
                    bag.instance_id,
                    a_sha,
                    "raw_wave",
                    f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
                    window_signature=win_sig,
                    mmap_mode="r",
                )
                if cached is None:
                    raise RuntimeError(f"Failed to reopen cached features for {bag.instance_id} in mmap mode.")
            del wave
        for wid, s_s, e_s in zip(bag.window_ids, bag.start_s, bag.end_s):
            win_records.append({"window_id": wid, "instance_id": bag.instance_id, "start_s": s_s, "end_s": e_s})
        samples.append(
            BagTensorSample(
                instance_id=bag.instance_id,
                split_group_id=bag.split_group_id,
                hard_group_id=bag.hard_group_id,
                session_cluster_id=bag.session_cluster_id,
                split_role=bag.split_role,
                development_fold=bag.development_fold,
                source_cohort=str(first["source_cohort"]),
                features=cached,
                y=y,
                mask=m,
                weights=w,
                decoded_duration_s=float(first["decoded_duration_s"]) if pd.notna(first["decoded_duration_s"]) else 0.0,
                possible_overlap_cross_split=bool(first.get("possible_overlap_cross_split", False)),
                window_ids=tuple(str(wid) for wid in bag.window_ids),
                window_starts_s=tuple(float(s_s) for s_s in bag.start_s),
                window_ends_s=tuple(float(e_s) for e_s in bag.end_s),
                raw_windows=None,
                sample_rate_hz=int(sample_rate_hz) if load_raw_waveforms else None,
                feature_cfg_for_aug=feature_cfg if load_raw_waveforms else None,
                release_root=Path(reader.release_root) if load_raw_waveforms else None,
                audio_relative_path=str(rel_p) if load_raw_waveforms else None,
                audio_sha256=str(a_sha) if load_raw_waveforms and a_sha else None,
                lazy_raw_waveforms=bool(load_raw_waveforms),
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
                v1_split_group_id=(
                    str(first["v1_split_group_id"])
                    if "v1_split_group_id" in first.index and pd.notna(first["v1_split_group_id"])
                    else str(bag.split_group_id)
                ),
                v1_development_fold=(
                    int(first["v1_development_fold"])
                    if "v1_development_fold" in first.index and pd.notna(first["v1_development_fold"])
                    else int(bag.development_fold)
                ),
                eval_y=ev_y,
                eval_mask=ev_m,
            )
        )
    report = {
        "total_bags_from_index": int(len(bags)),
        "bag_build_stats": bag_stats,
        "dropped_missing_from_manifest": int(dropped_missing_manifest),
        "dropped_missing_audio_path": int(dropped_missing_audio),
        "dropped_all_targets_masked": int(dropped_all_masked),
        "retained_instances": int(len(samples)),
        "retained_train_scope_instances": int(retained_train_scope_instances),
        "retained_eval_only_cross_source_instances": int(retained_eval_only_cross_source_instances),
        "retained_positive_rows": int(retained_pos_rows),
        "retained_clean_negative_rows": int(retained_neg_rows),
        "training_cohort_scope": getattr(label_policy, "training_cohort_scope", None),
        "mask_reason_counts": mask_reason_counts,
        "raw_waveforms_loaded_for_aug": bool(load_raw_waveforms),
    }
    return samples, pd.DataFrame(win_records), report


class _CleanGateGroup(click.Group):
    """Convert expected fail-closed governance gate errors into clean CLI messages without tracebacks."""

    def invoke(self, ctx: click.Context) -> object:
        try:
            return super().invoke(ctx)
        except (PolicyBlockedError, HardwareGateBlockedError, LockedTestGuardError, ModelContractError, OOFLeakageError) as exc:
            raise click.ClickException(str(exc)) from None


@click.group(cls=_CleanGateGroup)
def main() -> None:
    """BioCASE Model-Training Pipeline CLI (read-only over frozen Dataset v1)."""


@main.command("runtime-info")
@click.option("--output", type=click.Path(path_type=Path), default=None)
def runtime_info_cmd(output: Path | None) -> None:
    """Inspect active local or Kaggle compute environment."""
    info = inspect_runtime(output)
    click.echo(json.dumps(info, indent=2))
    if output is not None:
        atomic_write_json(output, info)


@main.command("preflight")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/release_preflight"))
@click.option("--verify-audio", is_flag=True, default=False, help="Verify SHA-256 of every canonical WAV.")
def preflight_cmd(release_root: Path, output_dir: Path, verify_audio: bool) -> None:
    """Phase 0: Verify frozen Dataset v1 release integrity strictly read-only."""
    assert_output_outside_release(output_dir, release_root)
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=verify_audio)
    rt = inspect_runtime(output_dir)
    payload = {
        "phase": "phase_0_preflight",
        "release_root": str(info.release_root),
        "dataset_version": info.dataset_version,
        "schema_version": info.schema_version,
        "dataset_run_id": info.run_id,
        "dataset_code_fingerprint": info.code_fingerprint,
        "dataset_config_hash": info.config_hash,
        "dataset_manifest_sha256": info.manifest_sha256,
        "overall_passed": info.overall_passed,
        "artifact_count": info.artifact_count,
        "verified_tables": len(info.verified_table_checksums),
        "verified_non_audio_checksums": info.verified_non_audio_checksums,
        "verified_audio_checksums": info.verified_audio_checksums,
        "all_checksums_verified": info.all_checksums_verified,
        "gates": info.gates,
        "runtime": rt,
    }
    atomic_write_json(output_dir / "preflight_summary.json", payload)
    md = [
        "# BioCASE Model Training â€” Phase 0 Release Preflight",
        "",
        f"- **Dataset Release:** `{info.dataset_version}` (`{info.run_id}`, schema `{info.schema_version}`)",
        f"- **Release Code Fingerprint:** `{info.code_fingerprint}`",
        f"- **Release Manifest SHA-256:** `{info.manifest_sha256}`",
        f"- **Overall Passed:** `{info.overall_passed}` | **Artifacts Listed:** `{info.artifact_count}`",
        f"- **Tables Checksummed & Schema-Verified:** `{len(info.verified_table_checksums)}`",
        f"- **Non-Audio Artifact Checksums Verified:** `{info.verified_non_audio_checksums}`",
        f"- **Canonical Audio Checksums Verified:** `{info.verified_audio_checksums}` (`all_checksums_verified={info.all_checksums_verified}`)",
        f"- **Kaggle Runtime Detected:** `{rt['is_kaggle']}` | **GPU Available:** `{rt['gpu']['available']}`",
        "",
    ]
    atomic_write_text(output_dir / "preflight_report.md", "\n".join(md))
    register_run_manifest(
        RunManifest(
            run_id=_run_id("phase0"),
            experiment_id="phase_0_release_preflight",
            phase="0",
            status="completed" if info.overall_passed else "failed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=info.verified_table_checksums,
            split_fold_protocol="audit_frozen_stage6_five_fold",
            target_order=list(DEFAULT_TARGETS),
            runtime_environment=rt,
            output_artifact_hashes=_collect_artifact_hashes(
                output_dir,
                ["preflight_summary.json", "preflight_report.md"],
            ),
            metrics={
                "overall_passed": info.overall_passed,
                "artifact_count": info.artifact_count,
                "verified_tables": len(info.verified_table_checksums),
                "verified_non_audio_checksums": info.verified_non_audio_checksums,
                "verified_audio_checksums": info.verified_audio_checksums,
                "all_checksums_verified": info.all_checksums_verified,
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(
        f"Phase 0 preflight passed: {info.dataset_version} "
        f"({info.verified_non_audio_checksums} non-audio + {info.verified_audio_checksums} audio checksums verified)."
    )


@main.command("build-manifests")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/release_preflight"))
def build_manifests_cmd(release_root: Path, output_dir: Path) -> None:
    """Phase 1: Build reconciled manifest summary, fold manifests, fold-specific aug pool audit & exposure matrix."""
    assert_output_outside_release(output_dir, release_root)
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    manifest_df = build_recording_target_manifest(reader)
    reconcile = reconcile_manifest_counts(manifest_df)
    neg_budget = compute_negative_duration_budget(manifest_df)
    cross_target_audit = summarize_cross_target_candidates(manifest_df)

    sa_df = reader.read_table("policy/split_assignments.parquet")
    aug_df = reader.read_table("derived/augmentation_pool_manifest.parquet")
    folds = sorted(int(f) for f in sa_df.loc[sa_df["split_role"].isin(["train", "validation"]), "development_fold"].unique() if int(f) >= 0)

    fold_summaries: list[dict] = []
    for f in folds:
        fm = build_fold_manifest(reader, manifest_df, held_out_fold=f, allowed_roles={"train", "validation"})
        _, aug_meta = build_fold_augmentation_pool(aug_df, sa_df, held_out_fold=f, allow_validation_role_sources=False)
        fold_summaries.append(
            {
                "fold": f,
                "train_instances": len(fm["train_instance_ids"]),
                "val_instances": len(fm["val_instance_ids"]),
                "train_groups": len(fm["train_split_groups"]),
                "val_groups": len(fm["val_split_groups"]),
                "fold_manifest_sha256": fm["manifest_sha256"],
                "soft_overlap_audit": fm["soft_overlap_audit"],
                "fold_augmentation_pool": aug_meta,
            }
        )

    payload = {
        "phase": "phase_1_manifests",
        "dataset_run_id": info.run_id,
        "reconciliation": reconcile,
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
        "cross_target_candidate_audit": cross_target_audit,
        "development_folds": fold_summaries,
        "model_exposure_matrix": exposure_matrix_as_records(),
    }
    atomic_write_json(output_dir / "phase_1_manifest_reconciliation.json", payload)
    register_run_manifest(
        RunManifest(
            run_id=_run_id("phase1"),
            experiment_id="phase_1_manifest_reconciliation",
            phase="1",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=info.verified_table_checksums,
            split_fold_protocol="audit_frozen_stage6_five_fold",
            target_order=list(DEFAULT_TARGETS),
            label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": False},
            fold_augmentation_pool_hashes={str(x["fold"]): x["fold_augmentation_pool"]["pool_manifest_sha256"] for x in fold_summaries},
            runtime_environment=inspect_runtime(output_dir),
            output_artifact_hashes=_collect_artifact_hashes(output_dir, ["phase_1_manifest_reconciliation.json"]),
            metrics={"unique_instances": reconcile["unique_instances"], "union_formal_clean_neg_hours": neg_budget.union_unique_hours_formal},
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(
        f"Phase 1 manifests reconciled: {reconcile['unique_instances']} instances, "
        f"{reconcile['total_target_label_rows']} label rows, "
        f"{neg_budget.union_unique_hours_formal:.4f} union formal clean-neg hours."
    )


@main.command("audit-policies")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--release-root", type=click.Path(path_type=Path), default=None, help="Optional Dataset v1 release root to verify release ID and schema version.")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def audit_policies_cmd(policy_dir: Path, release_root: Path | None, output_dir: Path) -> None:
    """Phase 2: Validate all training governance policies and list unset owner decisions."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "release_preflight"
    exp_rid: str | None = None
    exp_sv: str | None = None
    if release_root is not None:
        assert_output_outside_release(output_dir, release_root)
        info = DatasetV1Reader(release_root).preflight(verify_all_audio_checksums=False)
        exp_rid = info.run_id
        exp_sv = info.schema_version
    summary, md = build_policy_decision_report(
        policy_dir,
        expected_release_id=exp_rid,
        expected_schema_version=exp_sv,
    )
    atomic_write_json(output_dir / "policy_decision_audit.json", summary)
    atomic_write_text(output_dir / "policy_decision_audit.md", md)
    click.echo(
        f"Policy audit complete: phase_4_policies_approved={summary.get('phase_4_policies_approved')}, "
        f"all_required_approved={summary['all_required_approved']}"
    )


def _training_report_root(policy_dir: Path) -> Path:
    """Resolve report defaults from the selected policy, including historical v2."""
    policy = yaml.safe_load((policy_dir / "development_cv_policy.yaml").read_text(encoding="utf8"))
    version = str(policy["metadata"]["version"])
    roots = {"2.0.0": Path("reports/model_training"), "2.1.0": Path("reports/model_training/v2_1_0")}
    if version not in roots:
        raise click.ClickException(f"No report defaults registered for policy version {version!r}.")
    return roots[version]


def _phase15_report(policy_dir: Path, explicit: Path | None) -> Path:
    return explicit if explicit is not None else _training_report_root(policy_dir) / "data_adequacy/phase_1_5_data_adequacy.json"


@main.command("phase-1-5-audit")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None, help="Versioned grouping overlay directory (e.g. releases/grouping_overlay_v2_0_0). Fail-closed if missing or mismatched.")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
@click.option("--run-shortcut-baselines", is_flag=True, default=False)
@click.option("--bootstrap-replicates", type=int, default=500)
def phase_1_5_audit_cmd(
    release_root: Path,
    policy_dir: Path,
    overlay_dir: Path | None,
    output_dir: Path | None,
    run_shortcut_baselines: bool,
    bootstrap_replicates: int,
) -> None:
    """Phase 1.5: Generate data-adequacy, fold-support, Perch 5s, bandwidth & shortcut-ablation report."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "data_adequacy"
    source_git_commit = get_git_commit()
    source_git_dirty = is_git_dirty()
    source_code_fp = get_training_code_fingerprint()
    assert_output_outside_release(output_dir, release_root)
    from biocase_training.release.development_reader import DevelopmentAuditReader
    reader = DevelopmentAuditReader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=False)
    selp_raw, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=False)
    eff_overlay_dir = resolve_effective_overlay_dir(
        overlay_dir,
        cvp,
        selection_policy=selp_raw,
        command_name="phase-1-5-audit",
        require_approved=False,
    )
    if cvp.uses_grouping_overlay():
        shortcut_policy, _ = load_shortcut_policy(policy_dir / "shortcut_policy.yaml", require_approved=True)
        validate_policy_features(shortcut_policy)
        run_shortcut_baselines = True
    manifest_df = build_recording_target_manifest(
        reader,
        overlay_dir=eff_overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256 if eff_overlay_dir is not None else None,
    )
    eff_group_col = "overlay_group_id" if eff_overlay_dir is not None else "split_group_id"
    eff_fold_col = "overlay_development_fold" if eff_overlay_dir is not None else "development_fold"
    ov_version: str | None = None
    ov_manifest_sha: str | None = None
    if eff_overlay_dir is not None:
        ov_version = str(manifest_df["grouping_overlay_version"].iloc[0])
        ov_manifest_sha = str(manifest_df["overlay_manifest_sha256"].iloc[0])
    pol_summary, _ = build_policy_decision_report(
        policy_dir,
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
    )
    approved_lp = bool(pol_summary["policies"].get("training_label_policy", {}).get("owner_approved", False))
    all_ok = bool(pol_summary.get("all_required_approved", False))
    p4_ok = bool(pol_summary.get("phase_4_policies_approved", all_ok))
    unresolved_cnt = sum(len(v.get("unresolved", [])) for v in pol_summary.get("policies", {}).values()) + len(
        pol_summary.get("cross_policy_issues", [])
    )
    p4_unresolved_cnt = sum(
        len(v.get("unresolved_phase_4", v.get("unresolved", []))) for v in pol_summary.get("policies", {}).values()
    ) + len(pol_summary.get("cross_policy_issues", []))
    policy_hashes = {
        str(k): str(v["sha256"])
        for k, v in pol_summary.get("policies", {}).items()
        if isinstance(v, dict) and v.get("sha256")
    }

    # Match the active gate hash set used by training. A disabled experimental
    # policy is audited separately and is not part of the supervised arm.
    cross_path = policy_dir / "cross_target_experiment_policy.yaml"
    if cross_path.exists():
        cross_policy, _ = load_cross_target_policy(cross_path, require_approved_if_enabled=False)
        if not cross_policy.enabled:
            policy_hashes.pop("cross_target_experiment_policy", None)
    lp_raw, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=False)

    eligible = derive_training_masks(manifest_df, lp_raw, role_filter="eval_only")
    eligible = eligible[eligible["training_loss_mask"] > 0].copy()
    xc_rows = xc_fold_support(eligible, eff_group_col, eff_fold_col, DEFAULT_TARGETS) if eff_overlay_dir else None
    ablation_sums = None
    meta_sum = None
    ltas_sum = None
    if run_shortcut_baselines:
        sf_df = reader.read_table("facts/shortcut_features.parquet")
        sc_dir = output_dir.parent / "shortcut_baselines"
        sc_dir.mkdir(parents=True, exist_ok=True)
        oofs, ablation_sums = run_shortcut_ablation_suite(
            eligible,
            sf_df,
            bootstrap_replicates=bootstrap_replicates,
            group_col=eff_group_col,
            fold_col=eff_fold_col,
        )
        suite_path = None
        if eff_overlay_dir is not None:
            features = sf_df.copy()
            sources = [
                (reader.read_table("facts/source_metadata.parquet"), ["recordist"]),
                (reader.read_table("facts/audio_measurements.parquet"), ["bit_rate_bps"]),
                (reader.read_table("facts/activity_summary.parquet"), ["active_fraction", "low_fraction", "medium_fraction", "high_fraction", "peak_tier"]),
                (manifest_df, ["xc_country", "source_site", "source_dataset"]),
            ]
            for table, columns in sources:
                extra = [c for c in columns if c not in features.columns]
                if extra:
                    features = features.merge(table[["instance_id"] + extra].drop_duplicates("instance_id"),
                                              on="instance_id", how="left", validate="one_to_one")
            required = {c for cats, nums in XC_SUITE_SPECS.values() for c in cats + nums}
            if not required.issubset(features.columns):
                raise ValueError(f"Missing registered XC shortcut features: {required - set(features.columns)}")
            xc = eligible[eligible["source_cohort"].eq("xeno-canto")].copy()
            xc_features = xc[["instance_id"]].drop_duplicates().merge(
                features, on="instance_id", how="left", validate="one_to_one")
            union_cols = sum((list(cols) for cols in XC_SUITE_SPECS[SUITE_ID]), [])
            feature_coverage = {}
            for col in union_cols:
                values = xc_features[col]
                observed = values.notna() & values.astype(str).str.strip().ne("")
                feature_coverage[col] = {"observed": int(observed.sum()), "recordings": int(len(values))}
            for name, (cats, nums) in XC_SUITE_SPECS.items():
                odf, summary = run_task_matched_shortcut_baseline(
                    xc, features, name, cats, nums, bootstrap_replicates=bootstrap_replicates,
                    group_col=eff_group_col, fold_col=eff_fold_col)
                oofs[name], ablation_sums[name] = odf, summary
        for name, odf in oofs.items():
            if not odf.empty:
                oof_path = sc_dir / f"{name}_oof.parquet"
                odf.to_parquet(oof_path, index=False)
                summary = ablation_sums[name]
                audit = build_baseline_oof_audit(
                    odf,
                    baseline_id=name,
                    baseline_config={
                        "features_used": summary.get("features_used"),
                        "allowed_roles": summary.get("allowed_roles"),
                        "seed": 202604,
                        "bootstrap_replicates": bootstrap_replicates,
                        "group_col": eff_group_col,
                        "fold_col": eff_fold_col,
                        **({"feature_coverage": feature_coverage} if name == SUITE_ID else {}),
                    },
                    dataset_release_id=info.run_id,
                    dataset_manifest_sha256=info.manifest_sha256,
                    dataset_schema_version=info.schema_version,
                    policy_versions_and_hashes=policy_hashes,
                    oof_predictions_sha256=sha256_file(oof_path),
                    grouping_overlay_version=ov_version,
                    overlay_manifest_sha256=ov_manifest_sha,
                    group_key=eff_group_col,
                    fold_col=eff_fold_col,
                )
                atomic_write_json(sc_dir / f"{name}_oof_audit.json", audit)
        meta_sum = ablation_sums.get("metadata_plus_duration")
        ltas_sum = ablation_sums.get("low_activity_ltas")
        atomic_write_json(sc_dir / "shortcut_baselines_summary.json", ablation_sums)
        if eff_overlay_dir is not None:
            suite_path = write_suite(sc_dir, {
                "dataset_release_id": info.run_id, "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version, "policy_versions_and_hashes": policy_hashes,
                "grouping_overlay_version": ov_version, "overlay_manifest_sha256": ov_manifest_sha,
            }, generated={name for name, df in oofs.items() if not df.empty})
            load_suite(suite_path, {
                "dataset_release_id": info.run_id, "dataset_manifest_sha256": info.manifest_sha256,
                "dataset_schema_version": info.schema_version, "policy_versions_and_hashes": policy_hashes,
                "grouping_overlay_version": ov_version, "overlay_manifest_sha256": ov_manifest_sha,
            })

    from biocase_training.training.trainer import training_authorization_granted
    payload, md = build_phase_1_5_data_adequacy_report(
        reader,
        manifest_df,
        meta_baseline_summary=meta_sum,
        ltas_baseline_summary=ltas_sum,
        approved_label_policy=approved_lp,
        all_required_policies_approved=all_ok,
        policy_unresolved_count=unresolved_cnt,
        phase_4_policies_approved=p4_ok,
        phase_4_policy_unresolved_count=p4_unresolved_cnt,
        min_pos_groups_per_fold=cvp.minimum_positive_groups_per_target_fold,
        min_neg_groups_per_fold=cvp.minimum_negative_groups_per_target_fold,
        min_pos_hours_per_fold=cvp.minimum_positive_hours_per_target_fold,
        min_neg_hours_per_fold=cvp.minimum_negative_hours_per_target_fold,
        ablation_summaries=ablation_sums,
        dataset_manifest_sha256=info.manifest_sha256,
        policy_hashes=policy_hashes,
        exclude_incomplete_screen=(lp_raw.incomplete_screen_policy != "retain_disclose"),
        exclude_unknown_provenance=(lp_raw.unknown_provenance_policy == "exclude"),
        exclude_cross_split_overlap=(lp_raw.cross_split_overlap_policy == "exclude"),
        group_col=eff_group_col,
        fold_col=eff_fold_col,
        grouping_overlay_version=ov_version,
        overlay_manifest_sha256=ov_manifest_sha,
        xc_support=xc_rows,
        xc_min_pos=cvp.minimum_within_xc_positive_groups_per_target_fold if eff_overlay_dir else None,
        xc_min_neg=cvp.minimum_within_xc_negative_groups_per_target_fold if eff_overlay_dir else None,
        xc_targets=DEFAULT_TARGETS,
        shortcut_suite_verified=bool(run_shortcut_baselines and suite_path is not None),
        training_authorized=training_authorization_granted(policy_dir, cvp, policy_hashes),
    )
    if run_shortcut_baselines and suite_path is not None:
        payload["shortcut_suite_manifest_sha256"] = sha256_file(suite_path)
    payload.update(source_git_commit=source_git_commit, source_git_dirty=source_git_dirty,
                   training_code_fingerprint=source_code_fp, dataset_release_id=info.run_id,
                   dataset_schema_version=info.schema_version,
                   release_integrity_scope="manifest_and_development_projection; full release verification required before training")
    atomic_write_json(output_dir / "phase_1_5_data_adequacy.json", payload)
    atomic_write_text(output_dir / "phase_1_5_data_adequacy.md", md)
    p15_out_hashes = _collect_artifact_hashes(
        output_dir,
        ["phase_1_5_data_adequacy.json", "phase_1_5_data_adequacy.md"],
    )
    if run_shortcut_baselines:
        sc_dir = output_dir.parent / "shortcut_baselines"
        sc_req = ["shortcut_baselines_summary.json"] + [
            f"{name}_oof.parquet" for name, odf in oofs.items() if not odf.empty
        ] + [f"{name}_oof_audit.json" for name, odf in oofs.items() if not odf.empty]
        if suite_path is not None:
            sc_req.append(suite_path.name)
        for rel, digest in _collect_artifact_hashes(sc_dir, sc_req).items():
            p15_out_hashes[f"shortcut_baselines/{rel}"] = digest
    register_run_manifest(
        RunManifest(
            run_id=_run_id("phase1_5"),
            experiment_id="phase_1_5_data_adequacy",
            git_commit=source_git_commit, git_dirty=source_git_dirty,
            training_code_fingerprint=source_code_fp,
            phase="1.5",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes={"release_manifest": info.manifest_sha256, **info.verified_table_checksums},
            policy_versions_and_hashes=policy_hashes,
            split_fold_protocol=str(cvp.protocol or "audit_frozen_stage6_five_fold"),
            target_order=list(DEFAULT_TARGETS),
            runtime_environment=inspect_runtime(output_dir),
            output_artifact_hashes=p15_out_hashes,
            metrics={
                "gate_status": payload["gate_status"],
                "policy_unresolved_count": unresolved_cnt,
                "run_shortcut_baselines": bool(run_shortcut_baselines),
                "bootstrap_replicates": int(bootstrap_replicates),
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(f"Phase 1.5 report written: gate_status={payload['gate_status']}")


@main.command("train-mil")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None, help="Versioned grouping overlay directory (e.g. releases/grouping_overlay_v2_0_0). Fail-closed if missing or mismatched.")
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=None)
@click.option("--config", "cfg_path", type=click.Path(path_type=Path), default=Path("configs/training/baseline_mil.yaml"))
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
@click.option("--window-length-s", type=float, default=1.5)
@click.option("--sample-rate-hz", type=int, default=32000)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--epochs", type=int, default=5)
@click.option("--pooling-mode", type=str, default="mean")
@click.option("--seed", type=int, default=None)
@click.option("--seeds", type=str, default=None, help="Comma-separated seed list overriding YAML `seeds`.")
@click.option("--resume", is_flag=True, default=False)
@click.option("--baseline-suite", type=click.Path(path_type=Path), default=None)
@click.option("--baseline-oof", type=click.Path(path_type=Path), default=None)
@click.option("--baseline-audit", type=click.Path(path_type=Path), default=None)
@click.option("--eval-window-chunk-size", type=int, default=64, help="Bounded window chunk size for exact mean-MIL evaluation.")
@click.option("--time-budget-seconds", type=float, default=None, help="Controlled epoch-boundary pause budget in seconds.")
@click.pass_context
def train_mil_cmd(
    ctx: click.Context,
    release_root: Path,
    policy_dir: Path,
    overlay_dir: Path | None,
    phase_1_5_report: Path | None,
    cfg_path: Path,
    output_dir: Path,
    window_length_s: float,
    sample_rate_hz: int,
    fixed_window_count: int,
    epochs: int,
    pooling_mode: str,
    seed: int | None,
    seeds: str | None,
    resume: bool,
    baseline_oof: Path | None,
    baseline_audit: Path | None,
    baseline_suite: Path | None,
    eval_window_chunk_size: int,
    time_budget_seconds: float | None,
) -> None:
    """Phase 4: Supervised task-trained CRNN+MIL cross-validation (fail-closed until policies & Phase 1.5 pass)."""
    # Reject unapproved policies and unauthorized runtime environments before touching release data.
    from biocase_training.training.trainer import enforce_execution_environment

    require_gate_or_raise(policy_dir, "train-mil", phase="phase_4_task_trained")
    enforce_execution_environment(policy_dir, phase="phase_4_task_trained")
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "benchmarks/crnn_mil"
    phase_1_5_report = _phase15_report(policy_dir, phase_1_5_report)
    assert_output_outside_release(output_dir, release_root)
    # Fail closed on unapproved Phase 4 policies BEFORE touching release data when policies are incomplete
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir,
        "train-mil",
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
        phase="phase_4_task_trained",
    )
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    raw_cfg = _load_yaml_dict_optional(cfg_path)
    aug_cfg = _load_augmentation_config(policy_dir, allow_val_sources_default=cvp.allow_validation_role_in_augmentation_pool)

    eff_overlay_dir = resolve_effective_overlay_dir(
        overlay_dir, cvp, selection_policy=selp, command_name="train-mil", require_approved=True
    )
    manifest_df = build_recording_target_manifest(
        reader,
        overlay_dir=eff_overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256 if eff_overlay_dir is not None else None,
    )
    eff_group_key = "overlay_group_id" if eff_overlay_dir is not None else "split_group_id"
    eff_fold_col = "overlay_development_fold" if eff_overlay_dir is not None else "development_fold"
    ov_version: str | None = None
    ov_manifest_sha: str | None = None
    if eff_overlay_dir is not None:
        ov_version = str(manifest_df["grouping_overlay_version"].iloc[0])
        ov_manifest_sha = str(manifest_df["overlay_manifest_sha256"].iloc[0])
        if getattr(cvp, "grouping_overlay_version", None) and str(cvp.grouping_overlay_version) != ov_version:
            raise click.ClickException(
                f"Grouping overlay version mismatch: policy={cvp.grouping_overlay_version!r}, overlay={ov_version!r}."
            )
        if getattr(cvp, "overlay_manifest_sha256", None) and str(cvp.overlay_manifest_sha256) != ov_manifest_sha:
            raise click.ClickException(
                f"Grouping overlay manifest SHA-256 mismatch: policy={cvp.overlay_manifest_sha256!r}, overlay={ov_manifest_sha!r}."
            )
    verify_phase_1_5_readiness(
        phase_1_5_report,
        info.manifest_sha256,
        policy_hashes,
        cvp,
        phase="phase_4_task_trained",
        expected_overlay_manifest_sha256=ov_manifest_sha,
        expected_grouping_overlay_version=ov_version,
    )

    suite = None
    if selp.shortcut_gate.baseline == SUITE_ID:
        if baseline_suite is None or baseline_oof is not None or baseline_audit is not None:
            raise click.ClickException("Approved policy requires --baseline-suite exclusively.")
        report = json.loads(phase_1_5_report.read_text(encoding="utf8"))
        if sha256_file(baseline_suite) != report.get("shortcut_suite_manifest_sha256"):
            raise click.ClickException("Baseline suite does not match Phase 1.5 report.")
        suite = load_suite(baseline_suite, {
            "dataset_release_id": info.run_id, "dataset_manifest_sha256": info.manifest_sha256,
            "dataset_schema_version": info.schema_version, "policy_versions_and_hashes": policy_hashes,
            "grouping_overlay_version": ov_version, "overlay_manifest_sha256": ov_manifest_sha})
    elif baseline_suite is not None:
        raise click.ClickException("Unexpected shortcut suite for active policy.")

    eff_window_len = float(window_length_s) if _cli_overrode(ctx, "window_length_s") else float(raw_cfg.get("window_length_s", window_length_s))
    eff_fixed_wc = int(fixed_window_count) if _cli_overrode(ctx, "fixed_window_count") else int(raw_cfg.get("fixed_window_count", fixed_window_count))
    eff_epochs = int(epochs) if _cli_overrode(ctx, "epochs") else int(raw_cfg.get("epochs", epochs))
    eff_pool = str(pooling_mode) if _cli_overrode(ctx, "pooling_mode") else str(raw_cfg.get("pooling_mode", pooling_mode))
    fc_dict = dict(raw_cfg.get("feature_config") or {})
    if _cli_overrode(ctx, "sample_rate_hz"):
        fc_dict["sample_rate_hz"] = int(sample_rate_hz)
    fcfg = _build_feature_config_from_dict(fc_dict, "log_mel", sample_rate_hz, 64, 14000.0)
    seed_list = _resolve_seeds(raw_cfg, seed, seeds)

    samples, _, load_report = _load_bag_samples_from_release(
        reader,
        manifest_df,
        lp,
        eff_window_len,
        fcfg.sample_rate_hz,
        eff_fixed_wc,
        fcfg,
        output_dir / "feature_cache",
        seed=seed_list[0],
        load_raw_waveforms=aug_cfg.has_waveform_transforms,
        all_windows=True,
        fold_col=eff_fold_col,
    )
    atomic_write_json(output_dir / "data_loading_report.json", load_report)
    fold_aug_hashes = _compute_fold_aug_pool_hashes(reader, allow_validation_role_sources=cvp.allow_validation_role_in_augmentation_pool)

    if (baseline_oof is None) != (baseline_audit is None):
        raise click.ClickException("--baseline-oof and --baseline-audit must be supplied together.")
    if baseline_oof is not None and not baseline_oof.is_file():
        raise FileNotFoundError(f"Specified --baseline-oof file does not exist: {baseline_oof}")
    if baseline_audit is not None and not baseline_audit.is_file():
        raise FileNotFoundError(f"Specified --baseline-audit file does not exist: {baseline_audit}")
    base_df = pd.read_parquet(baseline_oof) if baseline_oof is not None else None
    base_aud = json.loads(baseline_audit.read_text(encoding="utf-8")) if baseline_audit is not None else None
    if baseline_oof is not None:
        if not isinstance(base_aud, dict):
            raise click.ClickException("--baseline-audit must contain a JSON object.")
        if str(base_aud.get("oof_predictions_sha256") or "") != sha256_file(baseline_oof):
            raise click.ClickException("--baseline-audit oof_predictions_sha256 does not match --baseline-oof.")
        if ov_manifest_sha is not None and str(base_aud.get("overlay_manifest_sha256") or "") != ov_manifest_sha:
            raise click.ClickException(
                f"--baseline-audit overlay_manifest_sha256={base_aud.get('overlay_manifest_sha256')!r} "
                f"does not match active overlay {ov_manifest_sha!r}."
            )
    pp_cfg = {
        "feature_type": fcfg.feature_type,
        "common_bandwidth_hz": fcfg.common_bandwidth_hz,
        "sample_rate_hz": fcfg.sample_rate_hz,
        "n_fft": fcfg.n_fft,
        "win_length": fcfg.win_length,
        "hop_length": fcfg.hop_length,
        "n_mels": fcfg.n_mels,
        "f_min_hz": fcfg.f_min_hz,
        "f_max_hz": fcfg.f_max_hz,
        "window_length_s": eff_window_len,
        "fixed_window_count": eff_fixed_wc,
        "fingerprint": fcfg.fingerprint(),
    }
    atomic_write_json(output_dir / "preprocessing_config.json", pp_cfg)
    base_ch = int(raw_cfg.get("base_channels", 32))
    rnn_h = int(raw_cfg.get("rnn_hidden", 128))
    dropout = float(raw_cfg.get("dropout", 0.25))
    top_k = int(raw_cfg.get("top_k", 2))
    lse_t = float(raw_cfg.get("lse_temperature", 1.0))

    mil_cfg = MILTrainConfig(
        training_windows_per_bag=eff_fixed_wc,
        experiment_id=str(raw_cfg.get("experiment_id", "crnn_mil")),
        model_family="crnn_mil",
        pooling_mode=eff_pool,
        epochs=eff_epochs,
        batch_size_bags=int(raw_cfg.get("batch_size_bags", 8)),
        learning_rate=float(raw_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(raw_cfg.get("weight_decay", 1e-4)),
        seed=seed_list[0],
        spec_augment_train_only=aug_cfg.spec_augment_enabled,
        augmentation_config=aug_cfg,
        balancing_strategy=str(lp.balancing_strategy or "none"),
        threshold_method=str(selp.threshold_method or "max_f1"),
        bootstrap_replicates=int(raw_cfg.get("bootstrap_replicates", selp.bootstrap.replicates)),
        checkpoint_selection_mode=str(raw_cfg.get("checkpoint_selection_mode", "fixed_epoch")),
        inner_val_fraction=float(raw_cfg.get("inner_val_fraction", 0.2)),
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        split_fold_protocol=str(selp.development_protocol),
        policy_versions_and_hashes=dict(policy_hashes),
        preprocessing_config=pp_cfg,
        grouping_overlay_version=ov_version,
        overlay_manifest_sha256=ov_manifest_sha,
        group_key=eff_group_key,
        fold_col=eff_fold_col,
        primary_metric=str(selp.primary_metric),
        threshold_source=selp.threshold_source,
        eval_window_chunk_size=max(1, int(eval_window_chunk_size)),
        time_budget_deadline=(
            __import__("time").monotonic() + float(time_budget_seconds)
            if time_budget_seconds is not None and float(time_budget_seconds) > 0
            else None
        ),
        model_config={
            "architecture": "crnn_mil",
            "base_channels": base_ch,
            "rnn_hidden": rnn_h,
            "dropout": dropout,
            "top_k": top_k,
            "lse_temperature": lse_t,
            "pooling_mode": eff_pool,
        },
    )
    if suite is not None:
        from biocase_training.training.mil_runner import validate_baseline_before_training
        cohort_counts = pd.Series([b.source_cohort for b in samples]).astype(str).value_counts(dropna=False).to_dict()
        xc_samples = [b for b in samples if str(b.source_cohort) == "xeno-canto"]
        if not xc_samples:
            raise click.ClickException(
                "Pre-training shortcut suite validation failed: zero xeno-canto bags loaded "
                f"(cohort_counts={cohort_counts}, mask_reasons={load_report.get('mask_reason_counts')})."
            )
        for component, (predictions, audit) in suite.items():
            validate_baseline_before_training(xc_samples, mil_cfg, predictions, audit)
            expected = {b.instance_id: (b.v1_split_group_id, b.v1_development_fold) for b in xc_samples}
            for row in predictions.itertuples(index=False):
                if expected.get(row.instance_id) != (row.v1_split_group_id, row.v1_development_fold):
                    raise click.ClickException(f"Baseline {component} original grouping mismatch.")

    res = run_multi_seed_mil_cv(
        samples,
        lambda: build_task_trained_crnn_mil(
            n_mels=fcfg.n_mels,
            base_channels=base_ch,
            rnn_hidden=rnn_h,
            pooling_mode=eff_pool,
            dropout=dropout,
            top_k=top_k,
            lse_temperature=lse_t,
        ),
        mil_cfg,
        seed_list,
        output_dir,
        resume=resume,
        baseline_oof_df=base_df,
        baseline_audit=base_aud,
        practical_delta_macro_ap=selp.shortcut_gate.practical_delta_macro_ap,
        data_loading_report=load_report,
    )
    if suite is not None:
        comparison = compare_suite(pd.read_parquet(res["oof_predictions_path"]), suite,
            release_id=info.run_id, manifest_sha=info.manifest_sha256, schema_version=info.schema_version,
            policy_hashes=policy_hashes, overlay_sha=ov_manifest_sha, overlay_version=ov_version,
            replicates=mil_cfg.bootstrap_replicates, seed=seed_list[0],
            margin=selp.shortcut_gate.practical_delta_macro_ap)
        res["shortcut_gate"] = comparison
        res["shortcut_comparison"] = comparison
        res["within_cohort_shortcut_comparison"] = comparison
        res["baseline_suite_path"] = str(baseline_suite.resolve())
        res["baseline_suite_sha256"] = sha256_file(baseline_suite)
    res["architecture"] = "crnn_mil"
    res["target_ids"] = list(DEFAULT_TARGETS)
    res["grouping_overlay_version"] = ov_version
    res["overlay_manifest_sha256"] = ov_manifest_sha
    res["group_key"] = eff_group_key
    res["fold_col"] = eff_fold_col
    res["model_config"] = dict(mil_cfg.model_config)
    res["preprocessing_config"] = dict(mil_cfg.preprocessing_config)
    res["policy_versions_and_hashes"] = dict(policy_hashes)
    res["split_fold_protocol"] = mil_cfg.split_fold_protocol
    res["augmentation_config"] = aug_cfg.to_dict()
    res["training_hyperparameters"] = {
        "epochs": mil_cfg.epochs,
        "batch_size_bags": mil_cfg.batch_size_bags,
        "learning_rate": mil_cfg.learning_rate,
        "weight_decay": mil_cfg.weight_decay,
        "seed": mil_cfg.seed,
        "bootstrap_replicates": mil_cfg.bootstrap_replicates,
    }
    if baseline_oof is not None and baseline_audit is not None:
        res["baseline_oof_path"] = str(baseline_oof.resolve())
        res["baseline_oof_sha256"] = sha256_file(baseline_oof)
        res["baseline_audit_path"] = str(baseline_audit.resolve())
        res["baseline_audit_sha256"] = sha256_file(baseline_audit)
        res["baseline_audit"] = base_aud
    res["oof_predictions_sha256"] = sha256_file(Path(res["oof_predictions_path"]))
    mil_inputs = dict(info.verified_table_checksums)
    mil_inputs["phase_1_5_report"] = sha256_file(phase_1_5_report)
    if cfg_path.exists():
        mil_inputs[f"config/{cfg_path.name}"] = sha256_file(cfg_path)
    if (policy_dir / "augmentation.yaml").exists():
        mil_inputs["config/augmentation.yaml"] = sha256_file(policy_dir / "augmentation.yaml")
    if baseline_oof is not None:
        mil_inputs[f"baseline_oof/{baseline_oof.name}"] = sha256_file(baseline_oof)
    if baseline_audit is not None:
        mil_inputs[f"baseline_audit/{baseline_audit.name}"] = sha256_file(baseline_audit)
    if eff_overlay_dir is not None:
        mil_inputs["grouping_overlay/overlay_manifest.json"] = ov_manifest_sha or sha256_file(eff_overlay_dir / "overlay_manifest.json")
    if len(seed_list) > 1:
        ckpt_hashes = {
            f"seed_{s}_{k}": v
            for s in seed_list
            for k, v in _collect_fold_best_checkpoint_hashes(output_dir / f"seed_{s}", expected_folds=res["folds"]).items()
        }
        oof_hashes = _collect_artifact_hashes(output_dir, ["oof_predictions.parquet"])
        out_hashes = _collect_artifact_hashes(output_dir, ["cv_summary.json", "multi_seed_summary.json", "data_loading_report.json"])
        checkpoint_paths = {
            f"seed_{s}_{fold_key}": f"seed_{s}/{fold_key}/checkpoints/best_model.pt"
            for s in seed_list
            for fold_key in _collect_fold_best_checkpoint_hashes(
                output_dir / f"seed_{s}", expected_folds=res["folds"]
            )
        }
    else:
        ckpt_hashes = _collect_fold_best_checkpoint_hashes(output_dir, expected_folds=res["folds"])
        oof_hashes = _collect_artifact_hashes(output_dir, ["oof_predictions.parquet", "oof_window_predictions.parquet"])
        out_hashes = _collect_artifact_hashes(output_dir, ["cv_summary.json", "cv_summary.md", "fit_groups_by_fold.json", "data_loading_report.json"])
        checkpoint_paths = {
            fold_key: f"{fold_key}/checkpoints/best_model.pt" for fold_key in ckpt_hashes
        }
    res["checkpoint_hashes"] = dict(ckpt_hashes)
    res["checkpoint_paths"] = checkpoint_paths
    atomic_write_json(output_dir / "cv_summary.json", res)
    if len(seed_list) > 1:
        out_hashes = _collect_artifact_hashes(
            output_dir, ["cv_summary.json", "multi_seed_summary.json", "data_loading_report.json"]
        )
    else:
        out_hashes = _collect_artifact_hashes(
            output_dir, ["cv_summary.json", "cv_summary.md", "fit_groups_by_fold.json", "data_loading_report.json"]
        )
    register_run_manifest(
        RunManifest(
            run_id=_run_id("mil"),
            experiment_id=mil_cfg.experiment_id,
            phase="4",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=mil_inputs,
            policy_versions_and_hashes=policy_hashes,
            split_fold_protocol=str(selp.development_protocol),
            target_order=list(DEFAULT_TARGETS),
            label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": bool(lp.allow_cross_target_negatives)},
            model_family=mil_cfg.model_family,
            architecture="crnn_mil",
            preprocessing_config=pp_cfg,
            augmentation_config=aug_cfg.to_dict(),
            fold_augmentation_pool_hashes=fold_aug_hashes,
            training_hyperparameters={
                "pooling_mode": eff_pool,
                "epochs": eff_epochs,
                "seeds": seed_list,
                "batch_size_bags": mil_cfg.batch_size_bags,
                "learning_rate": mil_cfg.learning_rate,
                "weight_decay": mil_cfg.weight_decay,
                "base_channels": base_ch,
                "rnn_hidden": rnn_h,
                "dropout": dropout,
                "balancing_strategy": mil_cfg.balancing_strategy,
                "threshold_method": mil_cfg.threshold_method,
                "checkpoint_selection_mode": mil_cfg.checkpoint_selection_mode,
            },
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes=ckpt_hashes,
            oof_prediction_hashes=oof_hashes,
            output_artifact_hashes=out_hashes,
            metrics={"macro_average_precision": res["macro_average_precision"], "n_seeds": len(seed_list)},
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(f"Phase 4 MIL CV completed: macro_ap={res['macro_average_precision']} (n_seeds={len(seed_list)})")


@main.command("benchmark-encoders")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None, help="Versioned grouping overlay directory (e.g. releases/grouping_overlay_v2_0_0). Fail-closed if missing or mismatched.")
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=None)
@click.option("--model-type", type=click.Choice(["birdnet_v3", "perch_v2"]), required=True)
@click.option("--model-config", type=click.Path(path_type=Path), required=True)
@click.option("--checkpoint-path", type=click.Path(path_type=Path), required=True)
@click.option("--labels-path", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
@click.option("--cache-dir", type=click.Path(path_type=Path), default=None)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--pooling-mode", type=str, default="mean")
@click.option("--epochs", type=int, default=5)
@click.option("--bootstrap-replicates", type=int, default=200)
def benchmark_encoders_cmd(
    release_root: Path,
    policy_dir: Path,
    overlay_dir: Path | None,
    phase_1_5_report: Path | None,
    model_type: str,
    model_config: Path,
    checkpoint_path: Path,
    labels_path: Path,
    output_dir: Path,
    cache_dir: Path,
    fixed_window_count: int,
    pooling_mode: str,
    epochs: int,
    bootstrap_replicates: int,
) -> None:
    """Phase 5: Load verified BirdNET+ V3.0.1 or Perch v2 local backend and run frozen-encoder CV benchmark."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "benchmarks/encoder"
    cache_dir = cache_dir if cache_dir is not None else _training_report_root(policy_dir) / "benchmarks/encoder_cache"
    phase_1_5_report = _phase15_report(policy_dir, phase_1_5_report)
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "benchmark-encoders", phase="phase_5_pretrained_benchmark")
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir,
        "benchmark-encoders",
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
        phase="phase_5_pretrained_benchmark",
    )
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    exp_pol, _ = load_exposure_policy(
        policy_dir / "exposure_policy.yaml",
        require_approved=True,
        require_approved_checkpoints=True,
    )
    exposure_matrix_as_records(
        required_cohorts=exp_pol.required_cohorts,
        allowed_exposure_labels=exp_pol.allowed_exposure_labels,
        require_evidence_for_disjoint=exp_pol.require_evidence_for_disjoint,
    )

    raw = yaml.safe_load(model_config.read_text(encoding="utf-8"))
    if model_type == "birdnet_v3":
        adapter = load_local_birdnet_v3_adapter(
            checkpoint_path=checkpoint_path,
            labels_path=labels_path,
            expected_sha256=str(raw.get("checkpoint_sha256") or ""),
            license_name=str(raw.get("license_name") or ""),
            embedding_dim=int(raw.get("embedding_dim", 1280)),
            target_mapping=raw.get("target_label_mapping"),
        )
    else:
        adapter = load_local_perch_v2_adapter(
            checkpoint_path=checkpoint_path,
            labels_path=labels_path,
            expected_sha256=str(raw.get("checkpoint_sha256") or ""),
            license_name=str(raw.get("license_name") or ""),
            embedding_dim=int(raw.get("embedding_dim", 1536)),
            target_mapping=raw.get("target_label_mapping"),
        )

    eff_overlay_dir = resolve_effective_overlay_dir(
        overlay_dir, cvp, selection_policy=selp, command_name="benchmark-encoders", require_approved=True
    )
    manifest_df = build_recording_target_manifest(
        reader,
        overlay_dir=eff_overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256 if eff_overlay_dir is not None else None,
    )
    eff_group_key = "overlay_group_id" if eff_overlay_dir is not None else "split_group_id"
    eff_fold_col = "overlay_development_fold" if eff_overlay_dir is not None else "development_fold"
    ov_version: str | None = None
    ov_manifest_sha: str | None = None
    if eff_overlay_dir is not None:
        ov_version = str(manifest_df["grouping_overlay_version"].iloc[0])
        ov_manifest_sha = str(manifest_df["overlay_manifest_sha256"].iloc[0])
        if getattr(cvp, "grouping_overlay_version", None) and str(cvp.grouping_overlay_version) != ov_version:
            raise click.ClickException(
                f"Grouping overlay version mismatch: policy={cvp.grouping_overlay_version!r}, overlay={ov_version!r}."
            )
        if getattr(cvp, "overlay_manifest_sha256", None) and str(cvp.overlay_manifest_sha256) != ov_manifest_sha:
            raise click.ClickException(
                f"Grouping overlay manifest SHA-256 mismatch: policy={cvp.overlay_manifest_sha256!r}, overlay={ov_manifest_sha!r}."
            )
    verify_phase_1_5_readiness(
        phase_1_5_report,
        info.manifest_sha256,
        policy_hashes,
        cvp,
        phase="phase_5_pretrained_benchmark",
        expected_overlay_manifest_sha256=ov_manifest_sha,
        expected_grouping_overlay_version=ov_version,
    )
    ewi = reader.read_table("policy/evaluation_window_index.parquet")
    allowed_roles = set(lp.allowed_development_roles) - {"locked_test", "excluded"}
    bags, _ = build_recording_bags(
        ewi,
        window_length_s=float(adapter.entry.segment_length_s),
        fixed_window_count=fixed_window_count,
        seed=202604,
        teacher_view=(model_type == "perch_v2"),
        allowed_roles=allowed_roles,
        sampling_strategy="uniform_stratified",
    )

    audio_meta = manifest_df.drop_duplicates(subset=["instance_id"]).set_index("instance_id")
    windows_by_instance: dict[str, np.ndarray] = {}
    audio_sha_by_instance: dict[str, str] = {}
    window_meta_by_instance: dict[str, tuple[tuple[str, ...], tuple[float, ...], tuple[float, ...]]] = {}
    for bag in bags:
        if bag.instance_id not in audio_meta.index:
            continue
        row = audio_meta.loc[bag.instance_id]
        rel_p = str(row.get("canonical_32k_path") or "")
        a_sha = str(row.get("canonical_32k_sha256") or "")
        if not rel_p or not a_sha:
            continue
        wave, sr = load_canonical_audio(reader.release_root, rel_p, expected_sr_hz=32000, expected_sha256=a_sha)
        seg_list = []
        for s_s, e_s in zip(bag.start_s, bag.end_s):
            i0, i1 = int(round(s_s * sr)), int(round(e_s * sr))
            seg_list.append(wave[i0:i1])
        windows_by_instance[bag.instance_id] = np.stack(seg_list, axis=0)
        audio_sha_by_instance[bag.instance_id] = a_sha
        window_meta_by_instance[bag.instance_id] = (
            tuple(str(w) for w in bag.window_ids),
            tuple(float(s_s) for s_s in bag.start_s),
            tuple(float(e_s) for e_s in bag.end_s),
        )

    enc_protocol = str(cvp.protocol or "frozen_stage6_folds")
    res = run_frozen_encoder_benchmark(
        adapter=adapter,
        windows_by_instance=windows_by_instance,
        audio_sha_by_instance=audio_sha_by_instance,
        manifest_df=manifest_df,
        cache_dir=cache_dir,
        output_dir=output_dir,
        label_policy=lp,
        pooling_mode=pooling_mode,
        epochs=epochs,
        bootstrap_replicates=bootstrap_replicates,
        window_meta_by_instance=window_meta_by_instance,
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        split_fold_protocol=enc_protocol,
        policy_versions_and_hashes=policy_hashes,
        approved_checkpoint_sha256s=list(exp_pol.approved_pretrained_checkpoints),
        required_exposure_cohorts=list(exp_pol.required_cohorts),
        allowed_exposure_labels=list(exp_pol.allowed_exposure_labels),
        threshold_method=str(selp.threshold_method or "max_f1"),
        group_key=eff_group_key,
        fold_col=eff_fold_col,
        grouping_overlay_version=ov_version,
        overlay_manifest_sha256=ov_manifest_sha,
        primary_metric=str(selp.primary_metric),
        threshold_source=selp.threshold_source,
    )
    enc_inputs = dict(info.verified_table_checksums)
    enc_inputs["phase_1_5_report"] = sha256_file(phase_1_5_report)
    enc_inputs["model_config"] = sha256_file(model_config)
    enc_inputs["labels_path"] = sha256_file(labels_path)
    if eff_overlay_dir is not None:
        enc_inputs["grouping_overlay/overlay_manifest.json"] = ov_manifest_sha or sha256_file(eff_overlay_dir / "overlay_manifest.json")
    enc_oof_req = ["fitted_head_cv/oof_predictions.parquet"]
    if res["zero_shot_native_summary"].get("status") == "ok":
        enc_oof_req.append("zero_shot_native_predictions.parquet")
    if int(res["fitted_head_cv_summary"].get("window_predictions_count", 0)) > 0:
        enc_oof_req.append("fitted_head_cv/oof_window_predictions.parquet")
    register_run_manifest(
        RunManifest(
            run_id=_run_id(f"enc_{model_type}"),
            experiment_id=f"{adapter.entry.model_name}_{pooling_mode}",
            phase="5",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=enc_inputs,
            policy_versions_and_hashes=policy_hashes,
            split_fold_protocol=enc_protocol,
            target_order=list(DEFAULT_TARGETS),
            label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": bool(lp.allow_cross_target_negatives)},
            model_family=adapter.entry.family,
            architecture=f"{adapter.entry.model_name}+{pooling_mode}",
            pretrained_checkpoint={
                "checkpoint_sha256": adapter.entry.checkpoint_sha256,
                "license_name": adapter.entry.license_name,
                "official_source_url": adapter.entry.official_source_url,
            },
            cohort_exposure_matrix=dict(adapter.entry.cohort_exposure),
            preprocessing_config={
                "sample_rate_hz": adapter.entry.sample_rate_hz,
                "segment_length_s": adapter.entry.segment_length_s,
                "fixed_window_count": fixed_window_count,
                "teacher_view": bool(model_type == "perch_v2"),
            },
            training_hyperparameters={"pooling_mode": pooling_mode, "epochs": epochs, "bootstrap_replicates": bootstrap_replicates},
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes={
                "encoder": str(adapter.entry.checkpoint_sha256),
                **_collect_fold_best_checkpoint_hashes(output_dir / "fitted_head_cv", expected_folds=res["fitted_head_cv_summary"]["folds"]),
            },
            oof_prediction_hashes=_collect_artifact_hashes(output_dir, enc_oof_req),
            output_artifact_hashes=_collect_artifact_hashes(
                output_dir,
                [
                    "benchmark_summary.json",
                    "fitted_head_cv/cv_summary.json",
                    "fitted_head_cv/cv_summary.md",
                    "fitted_head_cv/fit_groups_by_fold.json",
                ],
            ),
            metrics={
                "zero_shot_macro_ap": res["zero_shot_native_summary"].get("macro_average_precision"),
                "fitted_macro_ap": res["fitted_head_cv_summary"].get("macro_average_precision"),
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(
        f"Phase 5 encoder benchmark completed ({res['model_name']}): "
        f"zero_shot_macro_ap={res['zero_shot_native_summary'].get('macro_average_precision')}, "
        f"fitted_macro_ap={res['fitted_head_cv_summary'].get('macro_average_precision')}"
    )


@main.command("select-teacher")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None, help="Versioned grouping overlay directory (e.g. releases/grouping_overlay_v2_0_0). Fail-closed if missing or mismatched.")
@click.option("--release-root", type=click.Path(path_type=Path), required=True, help="Dataset v1 release root required for manifest provenance.")
@click.option("--candidate-summary", "summaries", type=click.Path(path_type=Path), multiple=True, required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def select_teacher_cmd(policy_dir: Path, overlay_dir: Path | None, release_root: Path, summaries: tuple[Path, ...], output_dir: Path) -> None:
    """Phase 6: Pre-registered research teacher selection over completed candidate summaries."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "teacher"
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "select-teacher", phase="phase_6_teacher_selection")
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir,
        "select-teacher",
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
        phase="phase_6_teacher_selection",
    )
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    shortcut_policy, _ = load_shortcut_policy(policy_dir / "shortcut_policy.yaml", require_approved=True)
    label_policy, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    eff_overlay_dir = resolve_effective_overlay_dir(
        overlay_dir, cvp, selection_policy=selp, command_name="select-teacher", require_approved=True
    )
    candidate_manifest = build_recording_target_manifest(
        reader,
        overlay_dir=eff_overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256 if eff_overlay_dir is not None else None,
    )
    eff_group_key = "overlay_group_id" if eff_overlay_dir is not None else "split_group_id"
    eff_fold_col = "overlay_development_fold" if eff_overlay_dir is not None else "development_fold"
    ov_version: str | None = None
    ov_manifest_sha: str | None = None
    if eff_overlay_dir is not None:
        ov_version = str(candidate_manifest["grouping_overlay_version"].iloc[0])
        ov_manifest_sha = str(candidate_manifest["overlay_manifest_sha256"].iloc[0])
        if getattr(cvp, "grouping_overlay_version", None) and str(cvp.grouping_overlay_version) != ov_version:
            raise click.ClickException(
                f"Grouping overlay version mismatch: policy={cvp.grouping_overlay_version!r}, overlay={ov_version!r}."
            )
        if getattr(cvp, "overlay_manifest_sha256", None) and str(cvp.overlay_manifest_sha256) != ov_manifest_sha:
            raise click.ClickException(
                f"Grouping overlay manifest SHA-256 mismatch: policy={cvp.overlay_manifest_sha256!r}, overlay={ov_manifest_sha!r}."
            )
    eligible_candidate_rows = derive_training_masks(
        candidate_manifest,
        label_policy,
        role_filter="development_all",
        fold_col=eff_fold_col,
    )
    eligible_candidate_rows = eligible_candidate_rows[
        (eligible_candidate_rows["training_loss_mask"] > 0.0)
        & (eligible_candidate_rows[eff_fold_col].astype(int) >= 0)
    ].copy()

    candidates: list[dict] = []
    candidate_sources: list[dict[str, str]] = []
    summary_hashes = _disambiguated_input_hashes(summaries)
    for (s_key, s_sha), p in zip(summary_hashes.items(), summaries):
        cand = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(cand, dict):
            raise click.ClickException(f"Candidate summary '{p}' must be a JSON object.")
        try:
            c_rel, c_sha, c_sch = validate_dataset_provenance(
                cand.get("dataset_release_id"),
                cand.get("dataset_manifest_sha256"),
                cand.get("dataset_schema_version"),
                context=f"Candidate summary '{p}'",
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from None
        mismatches: list[str] = []
        if c_rel != str(info.run_id):
            mismatches.append(f"dataset_release_id={c_rel!r} != {info.run_id!r}")
        if c_sha != str(info.manifest_sha256):
            mismatches.append(f"dataset_manifest_sha256={c_sha!r} != {info.manifest_sha256!r}")
        if c_sch != str(info.schema_version):
            mismatches.append(f"dataset_schema_version={c_sch!r} != {info.schema_version!r}")
        if mismatches:
            raise click.ClickException(
                f"Candidate summary '{p}' Dataset v1 provenance mismatch against release '{release_root}': "
                + "; ".join(mismatches)
            )
        if set(cand.get("target_ids") or []) != set(DEFAULT_TARGETS):
            raise click.ClickException(f"Candidate summary '{p}' must declare exact three-target coverage.")
        if cand.get("policy_versions_and_hashes") != policy_hashes:
            raise click.ClickException(f"Candidate summary '{p}' policy hashes do not match the currently approved policies.")
        oof_path_raw = cand.get("oof_predictions_path")
        oof_sha_expected = str(cand.get("oof_predictions_sha256") or "")
        if not oof_path_raw or not oof_sha_expected:
            raise click.ClickException(f"Candidate summary '{p}' must bind an OOF predictions file and its SHA-256.")
        oof_path = Path(str(oof_path_raw))
        if not oof_path.is_absolute():
            oof_path = (p.parent / oof_path).resolve()
        if not oof_path.is_file() or sha256_file(oof_path) != oof_sha_expected:
            raise click.ClickException(f"Candidate OOF artifact missing or hash-mismatched: {oof_path}.")
        candidate_oof = pd.read_parquet(oof_path)
        required_oof_cols = {
            "instance_id",
            "target_id",
            "split_group_id",
            "development_fold",
            "split_role",
            "source_cohort",
            "y",
            "prob",
        }
        if not required_oof_cols.issubset(candidate_oof.columns):
            raise click.ClickException(f"Candidate OOF artifact '{oof_path}' lacks required columns.")
        if candidate_oof.duplicated(["instance_id", "target_id"]).any():
            raise click.ClickException(f"Candidate OOF artifact '{oof_path}' contains duplicate instance/target rows.")
        probabilities = pd.to_numeric(candidate_oof["prob"], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(probabilities).all() or bool(((probabilities < 0.0) | (probabilities > 1.0)).any()):
            raise click.ClickException(f"Candidate OOF artifact '{oof_path}' contains invalid probabilities.")
        if not set(candidate_oof["split_role"].astype(str)).issubset({"train", "validation"}):
            raise click.ClickException(f"Candidate OOF artifact '{oof_path}' contains non-development rows.")
        if (pd.to_numeric(candidate_oof["development_fold"], errors="coerce") < 0).any():
            raise click.ClickException(f"Candidate OOF artifact '{oof_path}' contains invalid development folds.")
        eligible_candidate_rows["instance_id"] = eligible_candidate_rows["instance_id"].astype(str)
        eligible_candidate_rows["target_id"] = eligible_candidate_rows["target_id"].astype(str)
        candidate_oof["instance_id"] = candidate_oof["instance_id"].astype(str)
        candidate_oof["target_id"] = candidate_oof["target_id"].astype(str)
        expected_keyed = eligible_candidate_rows.set_index(["instance_id", "target_id"]).sort_index()
        actual_keyed = candidate_oof.set_index(["instance_id", "target_id"]).sort_index()
        if set(actual_keyed.index) != set(expected_keyed.index):
            raise click.ClickException(
                f"Candidate OOF exact target/instance coverage mismatch: {oof_path} "
                f"(missing={len(set(expected_keyed.index) - set(actual_keyed.index))}, "
                f"extra={len(set(actual_keyed.index) - set(expected_keyed.index))})."
            )
        compare = actual_keyed.join(
            expected_keyed[[eff_group_key, eff_fold_col, "split_role", "training_y"]].rename(
                columns={eff_group_key: "split_group_id", eff_fold_col: "development_fold"}
            ),
            how="left",
            rsuffix="_expected",
            validate="one_to_one",
        )
        for col in ("split_group_id", "development_fold", "split_role"):
            if not (compare[col].astype(str) == compare[f"{col}_expected"].astype(str)).all():
                raise click.ClickException(f"Candidate OOF {col} assignments mismatch against frozen Dataset v1.")
        if eff_overlay_dir is not None:
            for req_v2_col in ("overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"):
                if req_v2_col not in compare.columns:
                    raise click.ClickException(
                        f"Candidate OOF under overlay v2 is missing required provenance column '{req_v2_col}'."
                    )
            for v1_col in ("v1_split_group_id", "v1_development_fold"):
                if v1_col not in expected_keyed.columns:
                    raise click.ClickException(f"Expected manifest missing original Dataset v1 column '{v1_col}'.")
                v1_exp = expected_keyed[v1_col].reindex(compare.index)
                if not (compare[v1_col].astype(str) == v1_exp.astype(str)).all():
                    raise click.ClickException(
                        f"Candidate OOF {v1_col} provenance mismatch against original Dataset v1."
                    )
            for ov_col in ("overlay_group_id", "overlay_development_fold"):
                ov_exp = expected_keyed[ov_col].reindex(compare.index)
                if not (compare[ov_col].astype(str) == ov_exp.astype(str)).all():
                    raise click.ClickException(
                        f"Candidate OOF {ov_col} provenance mismatch against grouping overlay v2."
                    )
        if not np.array_equal(
            pd.to_numeric(compare["y"], errors="coerce").to_numpy(dtype=np.float64),
            compare["training_y"].to_numpy(dtype=np.float64),
        ):
            raise click.ClickException("Candidate OOF labels mismatch against the approved development label policy.")
        expected_macro_aps: list[float] = []
        for target in DEFAULT_TARGETS:
            target_rows = compare.loc[compare.index.get_level_values("target_id") == target]
            labels = pd.to_numeric(target_rows["y"], errors="coerce").to_numpy(dtype=np.float64)
            if set(labels.tolist()) != {0.0, 1.0}:
                raise click.ClickException(
                    f"Candidate OOF target '{target}' lacks both classes under the approved development mask."
                )
            expected_macro_aps.append(
                float(average_precision_score(labels, pd.to_numeric(target_rows["prob"], errors="coerce")))
            )
        recomputed_macro_ap = round(float(np.mean(expected_macro_aps)), 5)
        declared_macro_ap = cand.get("macro_average_precision")
        if declared_macro_ap is None or not np.isclose(
            float(declared_macro_ap), recomputed_macro_ap, rtol=0.0, atol=0.00001
        ):
            raise click.ClickException(
                f"Candidate summary macro_average_precision={declared_macro_ap!r} does not match "
                f"verified OOF predictions ({recomputed_macro_ap})."
            )
        cand["macro_average_precision"] = recomputed_macro_ap
        expected_folds = sorted(
            int(f) for f in eligible_candidate_rows[eff_fold_col].astype(int).unique() if int(f) >= 0
        )
        recorded_folds = sorted(int(f) for f in cand.get("folds", []))
        if not recorded_folds or recorded_folds != expected_folds:
            raise click.ClickException(
                f"Candidate summary folds do not match frozen eligible Dataset v1 folds: "
                f"recorded={recorded_folds}, expected={expected_folds}."
            )
        expected_support = {
            "per_target_per_fold": [
                {
                    "target_id": str(target),
                    "development_fold": int(fold),
                    "positive_groups": int(group.loc[group["y"] == 1, "split_group_id"].nunique()),
                    "negative_groups": int(group.loc[group["y"] == 0, "split_group_id"].nunique()),
                }
                for (target, fold), group in compare.groupby(["target_id", "development_fold"], sort=True)
            ],
            "per_target_per_cohort": [
                {
                    "target_id": str(target),
                    "source_cohort": str(cohort),
                    "positive_groups": int(group.loc[group["y"] == 1, "split_group_id"].nunique()),
                    "negative_groups": int(group.loc[group["y"] == 0, "split_group_id"].nunique()),
                }
                for (target, cohort), group in compare.groupby(["target_id", "source_cohort"], sort=True)
            ],
        }
        if cand.get("support_summary") != expected_support:
            raise click.ClickException(f"Candidate summary support_summary does not match verified OOF rows: {p}.")
        cand["support_summary"] = expected_support
        if selp.shortcut_gate.baseline == SUITE_ID:
            raw_suite = cand.get("baseline_suite_path")
            if not raw_suite or not cand.get("baseline_suite_sha256"):
                raise click.ClickException("Candidate missing bound approved shortcut suite.")
            sp = Path(raw_suite)
            if not sp.is_absolute():
                sp = (p.parent / sp).resolve()
            if not sp.is_file() or sha256_file(sp) != cand["baseline_suite_sha256"]:
                raise click.ClickException("Candidate shortcut suite hash mismatch.")
            suite = load_suite(sp, {"dataset_release_id": info.run_id,
                "dataset_manifest_sha256": info.manifest_sha256, "dataset_schema_version": info.schema_version,
                "policy_versions_and_hashes": policy_hashes, "grouping_overlay_version": ov_version,
                "overlay_manifest_sha256": ov_manifest_sha})
            hp = cand.get("training_hyperparameters", {})
            verified = compare_suite(candidate_oof, suite, release_id=info.run_id,
                manifest_sha=info.manifest_sha256, schema_version=info.schema_version, policy_hashes=policy_hashes,
                overlay_sha=ov_manifest_sha, overlay_version=ov_version,
                replicates=int(hp["bootstrap_replicates"]), seed=int(hp["seed"]),
                margin=selp.shortcut_gate.practical_delta_macro_ap)
            if cand.get("within_cohort_shortcut_comparison") != verified:
                raise click.ClickException("Candidate suite results disagree with recomputed paired comparisons.")
            cand["shortcut_gate"] = verified
        else:
            baseline_path_raw = cand.get("baseline_oof_path")
            baseline_sha = str(cand.get("baseline_oof_sha256") or "")
            baseline_audit_path_raw = cand.get("baseline_audit_path")
            baseline_audit_sha = str(cand.get("baseline_audit_sha256") or "")
            if not baseline_path_raw or not baseline_sha or not baseline_audit_path_raw or not baseline_audit_sha:
                raise click.ClickException(
                    f"Candidate summary '{p}' must bind the baseline OOF file and its provenance audit."
                )
            baseline_path = Path(str(baseline_path_raw))
            if not baseline_path.is_absolute():
                baseline_path = (p.parent / baseline_path).resolve()
            baseline_audit_path = Path(str(baseline_audit_path_raw))
            if not baseline_audit_path.is_absolute():
                baseline_audit_path = (p.parent / baseline_audit_path).resolve()
            if not baseline_path.is_file() or sha256_file(baseline_path) != baseline_sha:
                raise click.ClickException(f"Candidate baseline OOF file missing or hash-mismatched: {baseline_path}.")
            if not baseline_audit_path.is_file() or sha256_file(baseline_audit_path) != baseline_audit_sha:
                raise click.ClickException(f"Candidate baseline OOF audit missing or hash-mismatched: {baseline_audit_path}.")
            baseline_audit = json.loads(baseline_audit_path.read_text(encoding="utf-8"))
            if not isinstance(baseline_audit, dict) or cand.get("baseline_audit") != baseline_audit:
                raise click.ClickException(f"Candidate summary '{p}' baseline audit does not match its bound audit file.")
            if str(baseline_audit.get("oof_predictions_sha256") or "") != sha256_file(baseline_path):
                raise click.ClickException(f"Baseline audit OOF checksum does not match {baseline_path}.")
            baseline_oof = pd.read_parquet(baseline_path)
            try:
                verified_comparison_rows = validate_baseline_oof_against_eval(
                    candidate_oof,
                    baseline_oof,
                    baseline_audit=baseline_audit,
                    expected_dataset_manifest_sha256=info.manifest_sha256,
                    expected_dataset_release_id=info.run_id,
                    expected_dataset_schema_version=info.schema_version,
                    expected_policy_hashes=policy_hashes,
                    expected_overlay_manifest_sha256=ov_manifest_sha,
                    expected_grouping_overlay_version=ov_version,
                )
            except ValueError as exc:
                raise click.ClickException(f"Candidate baseline provenance/coverage verification failed: {exc}") from None
            is_xc_only_base = bool(
                str(baseline_audit.get("baseline_id") or "").startswith("within_xc_")
                or str(baseline_audit.get("cohort_scope") or "") == "xeno-canto"
            )
            hyperparameters = cand.get("training_hyperparameters")
            if not isinstance(hyperparameters, dict):
                raise click.ClickException(f"Candidate summary '{p}' is missing training hyperparameters for baseline verification.")
            try:
                bootstrap_replicates = int(hyperparameters["bootstrap_replicates"])
                comparison_seed = int(hyperparameters["seed"])
            except (KeyError, TypeError, ValueError):
                raise click.ClickException(f"Candidate summary '{p}' has invalid baseline comparison settings.") from None
            if bootstrap_replicates < 100:
                raise click.ClickException(f"Candidate summary '{p}' bootstrap_replicates must be >= 100.")
            if is_xc_only_base:
                verified_shortcut = {
                    "status": "not_applicable_xc_only_baseline",
                    "baseline_id": str(baseline_audit.get("baseline_id")),
                }
                xeno_rows = verified_comparison_rows.copy()
            else:
                verified_shortcut = paired_cluster_bootstrap_delta_ap(
                    verified_comparison_rows,
                    model_prob_col="prob",
                    baseline_prob_col="base_prob",
                    replicates=bootstrap_replicates,
                    seed=comparison_seed,
                )
                reported_shortcut = cand.get("shortcut_comparison")
                for key in ("status", "delta_ci_low", "delta_macro_ap_mean"):
                    actual_value = reported_shortcut.get(key) if isinstance(reported_shortcut, dict) else None
                    expected_value = verified_shortcut.get(key)
                    if isinstance(expected_value, (int, float)):
                        if actual_value is None or not np.isclose(float(actual_value), float(expected_value), rtol=0.0, atol=1e-8):
                            raise click.ClickException(f"Candidate summary shortcut_comparison.{key} does not match verified OOF data.")
                    elif actual_value != expected_value:
                        raise click.ClickException(f"Candidate summary shortcut_comparison.{key} does not match verified OOF data.")
                xeno_rows = verified_comparison_rows[
                    verified_comparison_rows["source_cohort"].astype(str) == "xeno-canto"
                ].copy()
            cand["shortcut_comparison"] = verified_shortcut
            if xeno_rows.empty:
                raise click.ClickException("Candidate OOF does not provide the required xeno-canto within-cohort shortcut coverage.")
            verified_within = paired_cluster_bootstrap_delta_ap(
                xeno_rows,
                model_prob_col="prob",
                baseline_prob_col="base_prob",
                replicates=bootstrap_replicates,
                seed=comparison_seed,
            )
            verified_within_gate = evaluate_shortcut_gate(
                verified_within,
                practical_delta_macro_ap=selp.shortcut_gate.practical_delta_macro_ap,
                require_ci_lower_above_margin=bool(selp.shortcut_gate.require_paired_ci_lower_bound_above_margin),
            )
            reported_within = cand.get("within_cohort_shortcut_comparison")
            reported_pair = reported_within.get("paired_comparison") if isinstance(reported_within, dict) else None
            if not isinstance(reported_pair, dict) or any(
                reported_pair.get(key) != verified_within.get(key)
                for key in ("status", "delta_ci_low", "delta_macro_ap_mean")
            ):
                raise click.ClickException("Candidate within-cohort shortcut comparison does not match verified OOF data.")
            if reported_within.get("passed") is not None and bool(reported_within.get("passed")) != bool(verified_within_gate.get("passed", False)):
                raise click.ClickException(
                    "Candidate within-cohort shortcut 'passed' flag disagrees with recomputed gate result."
                )
            cand["within_cohort_shortcut_comparison"] = {
                **reported_within,
                **verified_within_gate,
                "status": verified_within.get("status"),
                "paired_comparison": verified_within,
            }
        ck_hashes = cand.get("checkpoint_hashes")
        ck_paths = cand.get("checkpoint_paths")
        if not isinstance(ck_hashes, dict) or not ck_hashes or not isinstance(ck_paths, dict) or set(ck_hashes) != set(ck_paths):
            raise click.ClickException(f"Candidate summary '{p}' must bind every checkpoint hash to a checkpoint path.")
        n_seeds = int(cand.get("n_seeds", 1))
        if n_seeds < 1:
            raise click.ClickException(f"Candidate summary '{p}' has invalid n_seeds={n_seeds}.")
        expected_ck_keys: set[str]
        resolved_seed_sums: list[dict] | None = None
        if n_seeds == 1:
            expected_ck_keys = {f"fold_{f}" for f in expected_folds}
        else:
            raw_seed_sums = cand.get("seed_summaries")
            if not isinstance(raw_seed_sums, list) or len(raw_seed_sums) != n_seeds:
                raise click.ClickException(
                    f"Candidate summary '{p}' declares n_seeds={n_seeds} without matching seed_summaries."
                )
            expected_ck_keys = set()
            resolved_seed_sums = []
            seen_seeds: set[int] = set()
            for s_entry in raw_seed_sums:
                if not isinstance(s_entry, dict) or s_entry.get("seed") is None:
                    raise click.ClickException(f"Candidate summary '{p}' has invalid seed_summaries entry.")
                s_val = int(s_entry["seed"])
                if s_val in seen_seeds:
                    raise click.ClickException(f"Candidate summary '{p}' contains duplicate seed {s_val}.")
                seen_seeds.add(s_val)
                s_oof_raw = s_entry.get("oof_predictions_path")
                s_oof_sha = str(s_entry.get("oof_predictions_sha256") or "")
                if not s_oof_raw or not s_oof_sha:
                    raise click.ClickException(f"Candidate summary '{p}' seed {s_val} lacks OOF binding.")
                s_oof_p = Path(str(s_oof_raw))
                if not s_oof_p.is_absolute():
                    s_oof_p = (p.parent / s_oof_p).resolve()
                if not s_oof_p.is_file() or sha256_file(s_oof_p) != s_oof_sha:
                    raise click.ClickException(f"Candidate seed {s_val} OOF file missing or hash-mismatched: {s_oof_p}.")
                for f in expected_folds:
                    expected_ck_keys.add(f"seed_{s_val}_fold_{f}")
                resolved_seed_sums.append({**s_entry, "oof_predictions_path": str(s_oof_p)})
            cand["seed_summaries"] = resolved_seed_sums
        if set(ck_hashes.keys()) != expected_ck_keys:
            raise click.ClickException(
                f"Candidate summary '{p}' checkpoint key coverage mismatch: "
                f"missing={sorted(expected_ck_keys - set(ck_hashes))}, extra={sorted(set(ck_hashes) - expected_ck_keys)}."
            )

        artifacts: dict[str, dict[str, str]] = {}
        loaded_models_by_key: dict[str, tuple[object, object, float, int]] = {}
        for ck_key, expected_ck_sha in ck_hashes.items():
            ck_path = Path(str(ck_paths[ck_key]))
            if not ck_path.is_absolute():
                ck_path = (p.parent / ck_path).resolve()
            if not ck_path.is_file() or sha256_file(ck_path) != str(expected_ck_sha):
                raise click.ClickException(f"Candidate checkpoint missing or hash-mismatched: {ck_path}.")
            try:
                ck_fold = int(str(ck_key).split("_")[-1])
            except ValueError:
                raise click.ClickException(f"Candidate checkpoint key does not identify a fold: {ck_key!r}.") from None
            fit_rows = eligible_candidate_rows[eligible_candidate_rows[eff_fold_col].astype(int) != ck_fold]
            val_rows = eligible_candidate_rows[eligible_candidate_rows[eff_fold_col].astype(int) == ck_fold]
            expected_fit_groups = set(fit_rows[eff_group_key].astype(str))
            expected_val_groups = set(val_rows[eff_group_key].astype(str))
            expected_data_hash = sha256_json(
                {
                    "fold": ck_fold,
                    "train_ids": sorted(fit_rows["instance_id"].astype(str).unique()),
                    "val_ids": sorted(val_rows["instance_id"].astype(str).unique()),
                }
            )
            cand_arch = str(cand.get("architecture") or "")
            if cand_arch in SUPPORTED_TRAINING_ARCHITECTURES:
                try:
                    ck_model, ck_meta, ck_fcfg, ck_wl, ck_fwc = reconstruct_model_from_verified_checkpoint(
                        ck_path,
                        expected_checkpoint_sha256=str(expected_ck_sha),
                        expected_dataset_release_id=info.run_id,
                        expected_dataset_manifest_sha256=info.manifest_sha256,
                        expected_dataset_schema_version=info.schema_version,
                        expected_architecture=cand_arch,
                        expected_model_family=str(cand.get("model_family") or ""),
                        expected_model_config_sha256=sha256_json(cand.get("model_config") or {}),
                        expected_preprocessing_config=cand.get("preprocessing_config"),
                    )
                except (ModelContractError, FileNotFoundError) as exc:
                    raise click.ClickException(f"Candidate checkpoint '{ck_key}' validation failed: {exc}") from None
                loaded_models_by_key[str(ck_key)] = (ck_model, ck_fcfg, ck_wl, ck_fwc)
            else:
                try:
                    import torch
                except ImportError as exc:
                    raise click.ClickException("PyTorch is required to verify candidate checkpoint provenance.") from exc
                ck_payload = torch.load(str(ck_path), map_location="cpu", weights_only=False)
                ck_meta = ck_payload.get("metadata") if isinstance(ck_payload, dict) else None
                if not isinstance(ck_meta, dict) or not isinstance(ck_payload.get("model_state_dict"), dict):
                    raise click.ClickException(f"Candidate checkpoint is missing metadata or model_state_dict: {ck_path}.")
            checkpoint_mismatches = []
            for key, expected_value in (
                ("dataset_release_id", info.run_id),
                ("dataset_manifest_sha256", info.manifest_sha256),
                ("dataset_schema_version", info.schema_version),
                ("model_family", cand.get("model_family")),
                ("model_architecture", cand.get("architecture")),
                ("model_config", cand.get("model_config")),
                ("preprocessing_config", cand.get("preprocessing_config")),
                ("policy_versions_and_hashes", policy_hashes),
                ("split_fold_protocol", cand.get("split_fold_protocol")),
                ("data_manifest_hash", expected_data_hash),
            ):
                if ck_meta.get(key) != expected_value:
                    checkpoint_mismatches.append(key)
            if (
                int(ck_meta.get("held_out_fold", -1)) != ck_fold
                or set(map(str, ck_meta.get("train_split_groups", []))) != expected_fit_groups
                or set(map(str, ck_meta.get("val_split_groups", []))) != expected_val_groups
                or ck_meta.get("outer_val_used_for_selection") is not False
            ):
                checkpoint_mismatches.append("frozen_fold_groups_or_selection_isolation")
            if checkpoint_mismatches:
                raise click.ClickException(
                    f"Candidate checkpoint provenance/group mismatch for {ck_key}: {sorted(set(checkpoint_mismatches))}."
                )
            artifacts[str(ck_key)] = {"path": str(ck_path), "sha256": str(expected_ck_sha)}

        # Verify fold-level OOF bindings AND actual forward-pass predictions from verified fold checkpoints
        def _verify_oof_matches_checkpoints(oof_to_check: pd.DataFrame, ck_key_prefix: str) -> None:
            import torch

            bag_seed = int(hyperparameters.get("seed", 202604))
            sample_cache: dict[tuple[str, float, int, int], list[BagTensorSample]] = {}
            for fold in expected_folds:
                ck_k = f"{ck_key_prefix}fold_{fold}"
                if ck_k not in loaded_models_by_key:
                    continue
                ck_model, ck_fcfg, ck_wl, ck_fwc = loaded_models_by_key[ck_k]
                cache_k = (str(ck_fcfg.fingerprint()), float(ck_wl), int(ck_fwc), int(bag_seed))
                if cache_k not in sample_cache:
                    b_samples, _, _ = _load_bag_samples_from_release(
                        reader,
                        candidate_manifest,
                        label_policy,
                        ck_wl,
                        ck_fcfg.sample_rate_hz,
                        ck_fwc,
                        ck_fcfg,
                        output_dir / "_verify_feature_cache",
                        seed=bag_seed,
                        load_raw_waveforms=False,
                        fold_col=eff_fold_col,
                    )
                    sample_cache[cache_k] = b_samples
                val_bags = [
                    b
                    for b in sample_cache[cache_k]
                    if int(b.overlay_development_fold if eff_fold_col == "overlay_development_fold" else b.development_fold) == int(fold)
                ]
                fold_oof = oof_to_check[pd.to_numeric(oof_to_check["development_fold"], errors="coerce") == int(fold)].copy()
                pred_map: dict[tuple[str, str], float] = {}
                with torch.no_grad():
                    for b in val_bags:
                        x = torch.tensor(b.features, dtype=torch.float32).unsqueeze(0)
                        vm = torch.ones((1, int(b.features.shape[0])), dtype=torch.bool)
                        logits, _ = ck_model(x, valid_mask=vm)
                        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
                        for c_idx, tid in enumerate(DEFAULT_TARGETS):
                            pred_map[(str(b.instance_id), str(tid))] = float(probs[c_idx])
                for r in fold_oof.itertuples(index=False):
                    key = (str(r.instance_id), str(r.target_id))
                    if key not in pred_map:
                        raise click.ClickException(
                            f"Candidate OOF row {key} for '{ck_k}' has no matching development validation bag."
                        )
                    if not np.isclose(float(r.prob), pred_map[key], rtol=1e-4, atol=1e-4):
                        raise click.ClickException(
                            f"Candidate OOF prediction mismatch vs verified checkpoint '{ck_k}' for {key}: "
                            f"oof={float(r.prob):.6f}, checkpoint={pred_map[key]:.6f}."
                        )

        if n_seeds == 1:
            fold_bindings = cand.get("fold_oof_bindings")
            if not isinstance(fold_bindings, dict) or set(fold_bindings.keys()) != {f"fold_{f}" for f in expected_folds}:
                raise click.ClickException(f"Candidate summary '{p}' missing complete fold_oof_bindings.")
            for f in expected_folds:
                fk = f"fold_{f}"
                b = fold_bindings.get(fk)
                fdf = candidate_oof[pd.to_numeric(candidate_oof["development_fold"], errors="coerce") == int(f)]
                if (
                    not isinstance(b, dict)
                    or str(b.get("checkpoint_sha256") or "") != str(ck_hashes[fk])
                    or str(b.get("oof_rows_sha256") or "") != compute_oof_fold_rows_sha256(fdf)
                    or int(b.get("row_count", -1)) != len(fdf)
                ):
                    raise click.ClickException(f"Candidate summary '{p}' OOF-to-checkpoint binding mismatch for '{fk}'.")
            if loaded_models_by_key:
                _verify_oof_matches_checkpoints(candidate_oof, "")
                cand["oof_checkpoint_inference_verified"] = True
        else:
            assert resolved_seed_sums is not None
            seed_oofs: list[pd.DataFrame] = []
            for s_entry in resolved_seed_sums:
                s_val = int(s_entry["seed"])
                s_oof = pd.read_parquet(Path(str(s_entry["oof_predictions_path"])))
                s_bindings = s_entry.get("fold_oof_bindings")
                if not isinstance(s_bindings, dict) or set(s_bindings.keys()) != {f"fold_{f}" for f in expected_folds}:
                    raise click.ClickException(f"Candidate summary '{p}' seed {s_val} missing complete fold_oof_bindings.")
                for f in expected_folds:
                    fk = f"fold_{f}"
                    s_ck_k = f"seed_{s_val}_fold_{f}"
                    b = s_bindings.get(fk)
                    fdf = s_oof[pd.to_numeric(s_oof["development_fold"], errors="coerce") == int(f)]
                    if (
                        not isinstance(b, dict)
                        or str(b.get("checkpoint_sha256") or "") != str(ck_hashes[s_ck_k])
                        or str(b.get("oof_rows_sha256") or "") != compute_oof_fold_rows_sha256(fdf)
                        or int(b.get("row_count", -1)) != len(fdf)
                    ):
                        raise click.ClickException(
                            f"Candidate summary '{p}' OOF-to-checkpoint binding mismatch for '{s_ck_k}'."
                        )
                if loaded_models_by_key:
                    _verify_oof_matches_checkpoints(s_oof, f"seed_{s_val}_")
                seed_oofs.append(s_oof[["instance_id", "target_id", "prob"]].assign(
                    instance_id=lambda d: d["instance_id"].astype(str),
                    target_id=lambda d: d["target_id"].astype(str),
                ))
            mean_seed_oof = pd.concat(seed_oofs, ignore_index=True).groupby(["instance_id", "target_id"], as_index=False)["prob"].mean()
            chk_mean = candidate_oof[["instance_id", "target_id", "prob"]].merge(
                mean_seed_oof.rename(columns={"prob": "seed_mean_prob"}),
                on=["instance_id", "target_id"],
                how="outer",
                validate="one_to_one",
            )
            if chk_mean["prob"].isna().any() or chk_mean["seed_mean_prob"].isna().any() or not np.allclose(
                chk_mean["prob"].to_numpy(dtype=np.float64),
                chk_mean["seed_mean_prob"].to_numpy(dtype=np.float64),
                rtol=1e-5,
                atol=1e-5,
            ):
                raise click.ClickException(
                    f"Candidate summary '{p}' ensemble OOF does not match the mean of verified per-seed OOF files."
                )
            if loaded_models_by_key:
                cand["oof_checkpoint_inference_verified"] = True

        cand["checkpoint_artifacts"] = artifacts
        cand["oof_predictions_path"] = str(oof_path)
        candidates.append(cand)
        candidate_sources.append(
            {
                "experiment_id": str(cand.get("experiment_id") or cand.get("model_name") or "unknown"),
                "path": s_key,
                "sha256": s_sha,
                "dataset_release_id": c_rel,
                "dataset_manifest_sha256": c_sha,
                "dataset_schema_version": c_sch,
                "oof_predictions_path": str(oof_path),
                "oof_predictions_sha256": oof_sha_expected,
                "checkpoint_artifacts": artifacts,
            }
        )

    res = select_research_teacher(
        candidates,
        selp,
        output_dir,
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        selection_policy_sha256=sel_sha,
        candidate_sources=candidate_sources,
        shortcut_policy=shortcut_policy,
        expected_grouping_overlay_version=ov_version,
        expected_overlay_manifest_sha256=ov_manifest_sha,
    )
    sel_inputs = dict(info.verified_table_checksums)
    for k, v in summary_hashes.items():
        sel_inputs[f"candidate_summary/{k}"] = v
    register_run_manifest(
        RunManifest(
            run_id=_run_id("teacher_sel"),
            experiment_id="phase_6_teacher_selection",
            phase="6",
            status=str(res["status"]),
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=sel_inputs,
            policy_versions_and_hashes=policy_hashes,
            split_fold_protocol=str(selp.development_protocol),
            target_order=list(DEFAULT_TARGETS),
            runtime_environment=inspect_runtime(output_dir),
            output_artifact_hashes=_collect_artifact_hashes(output_dir, ["teacher_freeze.json", "teacher_selection_report.md"]),
            metrics={
                "status": res["status"],
                "selected_experiment_id": res["selected_teacher"]["experiment_id"] if res.get("selected_teacher") else None,
                "candidate_count": len(candidates),
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(f"Phase 6 teacher selection complete: status={res['status']}")


@main.command("generate-oof")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None, help="Versioned grouping overlay directory (e.g. releases/grouping_overlay_v2_0_0). Fail-closed if missing or mismatched.")
@click.option("--oof-windows", type=click.Path(path_type=Path), default=None, help="Existing OOF window parquet to package & audit.")
@click.option("--fold-checkpoints-dir", type=click.Path(path_type=Path), default=None, help="Generate fitted-head OOF from fold_*/checkpoints/best_model.pt.")
@click.option("--nested", is_flag=True, default=False, help="Generate strictly nested outer/inner teacher OOF predictions for Phase 8 distillation.")
@click.option("--config", "cfg_path", type=click.Path(path_type=Path), default=None, help="Optional YAML config for --nested teacher training.")
@click.option("--teacher-freeze", type=click.Path(path_type=Path), default=None)
@click.option("--fit-groups", type=click.Path(path_type=Path), default=None, help="Optional fit_groups_by_fold.json to cross-check (required only in --oof-windows mode).")
@click.option("--fitted-head-sha256", type=str, default=None)
@click.option("--zero-shot-native", is_flag=True, default=False)
@click.option("--model-family", type=click.Choice(["crnn_mil", "dscnn_student"]), default="crnn_mil")
@click.option("--window-length-s", type=float, default=1.5)
@click.option("--sample-rate-hz", type=int, default=32000)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--pooling-mode", type=str, default="mean")
@click.option("--epochs", type=int, default=5)
@click.option("--learning-rate", type=float, default=1e-3)
@click.option("--seed", type=int, default=202604)
@click.option("--batch-size", type=int, default=8)
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def generate_oof_cmd(
    release_root: Path,
    policy_dir: Path,
    overlay_dir: Path | None,
    oof_windows: Path | None,
    fold_checkpoints_dir: Path | None,
    nested: bool,
    cfg_path: Path | None,
    teacher_freeze: Path,
    fit_groups: Path | None,
    fitted_head_sha256: str | None,
    zero_shot_native: bool,
    model_family: str,
    window_length_s: float,
    sample_rate_hz: int,
    fixed_window_count: int,
    pooling_mode: str,
    epochs: int,
    learning_rate: float,
    seed: int,
    batch_size: int,
    output_dir: Path,
) -> None:
    """Phase 7: Generate or audit checksummed out-of-fold teacher predictions (zero-shot kept separate)."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "teacher/oof"
    teacher_freeze = teacher_freeze if teacher_freeze is not None else _training_report_root(policy_dir) / "teacher/teacher_freeze.json"
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "generate-oof", phase="phase_7_oof_generation")
    if nested:
        if oof_windows is not None or fold_checkpoints_dir is not None or zero_shot_native:
            raise click.UsageError("`--nested` trains nested inner teacher folds from scratch; do not combine with `--oof-windows`, `--fold-checkpoints-dir`, or `--zero-shot-native`.")
    elif bool(oof_windows) == bool(fold_checkpoints_dir):
        raise click.UsageError("Supply exactly one of `--nested`, `--oof-windows` (audit mode), or `--fold-checkpoints-dir` (fitted-head generation mode).")
    if fold_checkpoints_dir is not None and zero_shot_native:
        raise click.UsageError("Cannot combine `--fold-checkpoints-dir` with `--zero-shot-native`; keep zero-shot native predictions separate.")

    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir,
        "generate-oof",
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
        phase="phase_7_oof_generation",
    )
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    eff_overlay_dir = resolve_effective_overlay_dir(
        overlay_dir, cvp, selection_policy=selp, command_name="generate-oof", require_approved=True
    )
    manifest_df = build_recording_target_manifest(
        reader,
        overlay_dir=eff_overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256 if eff_overlay_dir is not None else None,
    )
    eff_group_key = "overlay_group_id" if eff_overlay_dir is not None else "split_group_id"
    eff_fold_col = "overlay_development_fold" if eff_overlay_dir is not None else "development_fold"
    ov_version: str | None = None
    ov_manifest_sha: str | None = None
    if eff_overlay_dir is not None:
        ov_version = str(manifest_df["grouping_overlay_version"].iloc[0])
        ov_manifest_sha = str(manifest_df["overlay_manifest_sha256"].iloc[0])
        if getattr(cvp, "grouping_overlay_version", None) and str(cvp.grouping_overlay_version) != ov_version:
            raise click.ClickException(
                f"Grouping overlay version mismatch: policy={cvp.grouping_overlay_version!r}, overlay={ov_version!r}."
            )
        if getattr(cvp, "overlay_manifest_sha256", None) and str(cvp.overlay_manifest_sha256) != ov_manifest_sha:
            raise click.ClickException(
                f"Grouping overlay manifest SHA-256 mismatch: policy={cvp.overlay_manifest_sha256!r}, overlay={ov_manifest_sha!r}."
            )
    freeze = verify_teacher_freeze_artifact(
        teacher_freeze,
        expected_release_id=info.run_id,
        expected_manifest_sha256=info.manifest_sha256,
        expected_schema_version=info.schema_version,
        expected_selection_policy_sha256=policy_hashes.get("selection_policy"),
        expected_policy_hashes=policy_hashes,
        expected_grouping_overlay_version=ov_version,
        expected_overlay_manifest_sha256=ov_manifest_sha,
    )
    selected_teacher = freeze["selected_teacher"]
    teacher_checkpoint_sha256 = str(selected_teacher["checkpoint_identity_sha256"])
    if str(selected_teacher["model_family"]) != model_family or str(selected_teacher["architecture"]) != model_family:
        raise click.ClickException(
            f"Requested teacher family/architecture {model_family!r} does not match the Phase 6 selected teacher "
            f"({selected_teacher['model_family']!r}/{selected_teacher['architecture']!r})."
        )
    oof_protocol = str(cvp.protocol or "frozen_stage6_folds")
    sa_df = reader.read_table("policy/split_assignments.parquet")
    attach_cols = ["instance_id", "formal_use_status"]
    if eff_overlay_dir is not None:
        attach_cols.extend(["overlay_group_id", "overlay_development_fold"])
    status_lut = manifest_df[attach_cols].drop_duplicates(subset=["instance_id"])
    sa_with_status = sa_df.merge(status_lut, on="instance_id", how="left")
    fg_map = None
    if fit_groups is not None:
        raw_fg = json.loads(fit_groups.read_text(encoding="utf-8"))
        fg_map = {int(k): set(v) for k, v in raw_fg.items()}

    oof_base_inputs = dict(info.verified_table_checksums)
    oof_base_inputs["teacher_freeze"] = sha256_file(teacher_freeze)
    if fit_groups is not None:
        oof_base_inputs[f"fit_groups/{fit_groups.name}"] = sha256_file(fit_groups)

    if nested:
        lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
        raw_cfg = _load_yaml_dict_optional(cfg_path)
        aug_cfg = _load_augmentation_config(policy_dir, allow_val_sources_default=cvp.allow_validation_role_in_augmentation_pool)
        frozen_pp = dict(selected_teacher.get("preprocessing_config") or {})
        model_config = dict(selected_teacher["model_config"])
        train_config = dict(selected_teacher.get("training_hyperparameters") or {})
        eff_window_length_s = float(frozen_pp.get("window_length_s", float("nan")))
        eff_fixed_window_count = int(frozen_pp.get("fixed_window_count", 0))
        if not np.isfinite(eff_window_length_s) or eff_window_length_s <= 0 or eff_fixed_window_count <= 0:
            raise click.ClickException("Phase 6 selected teacher has invalid frozen window preprocessing configuration.")
        if raw_cfg:
            for key, frozen_val in model_config.items():
                if key in raw_cfg and raw_cfg[key] != frozen_val:
                    raise click.ClickException(f"--config value {key!r} differs from the Phase 6 frozen teacher config.")
        if model_family == "dscnn_student":
            fcfg = _build_feature_config_from_dict(frozen_pp, str(frozen_pp.get("feature_type", "ei_mfe")), sample_rate_hz, 40, 7500.0)
            factory = lambda: build_dscnn_student(n_mels=fcfg.n_mels, width=int(model_config["width"]), num_blocks=int(model_config["num_blocks"]), pooling_mode=str(model_config["pooling_mode"]), dropout=float(model_config["dropout"]))  # noqa: E731
        else:
            fcfg = _build_feature_config_from_dict(frozen_pp, str(frozen_pp.get("feature_type", "log_mel")), sample_rate_hz, 64, 14000.0)
            factory = lambda: build_task_trained_crnn_mil(n_mels=fcfg.n_mels, base_channels=int(model_config["base_channels"]), rnn_hidden=int(model_config["rnn_hidden"]), pooling_mode=str(model_config["pooling_mode"]), dropout=float(model_config.get("dropout", 0.25)), top_k=int(model_config.get("top_k", 2)), lse_temperature=float(model_config.get("lse_temperature", 1.0)))  # noqa: E731
        samples, _, load_report = _load_bag_samples_from_release(
            reader, manifest_df, lp, eff_window_length_s, fcfg.sample_rate_hz, eff_fixed_window_count, fcfg, output_dir / "feature_cache",
            seed=seed, load_raw_waveforms=aug_cfg.has_waveform_transforms, fold_col=eff_fold_col,
        )
        atomic_write_json(output_dir / "data_loading_report.json", load_report)
        pp_cfg = frozen_pp
        base_cfg = MILTrainConfig(
            experiment_id=f"nested_teacher_{model_family}",
            model_family=model_family,
            pooling_mode=str(model_config.get("pooling_mode", pooling_mode)),
            epochs=int(train_config.get("epochs", epochs)),
            batch_size_bags=int(train_config.get("batch_size_bags", batch_size)),
            learning_rate=float(train_config.get("learning_rate", learning_rate)),
            weight_decay=float(train_config.get("weight_decay", 1e-4)),
            seed=int(train_config.get("seed", seed)),
            augmentation_config=aug_cfg,
            spec_augment_train_only=aug_cfg.spec_augment_enabled,
            balancing_strategy=str(lp.balancing_strategy or "none"),
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            split_fold_protocol=oof_protocol,
            policy_versions_and_hashes=dict(policy_hashes),
            preprocessing_config=pp_cfg,
            model_config=model_config,
            grouping_overlay_version=ov_version,
            overlay_manifest_sha256=ov_manifest_sha,
            group_key=eff_group_key,
            fold_col=eff_fold_col,
            primary_metric=str(selp.primary_metric),
            threshold_source=selp.threshold_source,
        )
        res = generate_nested_teacher_oof_for_distillation(
            samples=samples,
            model_factory=factory,
            base_cfg=base_cfg,
            teacher_freeze_path=teacher_freeze,
            split_assignments_df=sa_with_status,
            output_dir=output_dir,
            batch_size=batch_size,
        )
        register_run_manifest(
            RunManifest(
                run_id=_run_id("nested_oof"),
                experiment_id=f"phase_7_nested_oof_{model_family}",
                phase="7",
                status=str(res["status"]),
                dataset_release_id=info.run_id,
                dataset_manifest_sha256=info.manifest_sha256,
                dataset_schema_version=info.schema_version,
                input_manifest_hashes=oof_base_inputs,
                policy_versions_and_hashes=policy_hashes,
                split_fold_protocol=oof_protocol,
                target_order=list(DEFAULT_TARGETS),
                label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": bool(lp.allow_cross_target_negatives)},
                model_family=model_family,
                preprocessing_config=pp_cfg,
                augmentation_config=aug_cfg.to_dict(),
                runtime_environment=inspect_runtime(output_dir),
                checkpoint_hashes={
                    "teacher_checkpoint_sha256": teacher_checkpoint_sha256,
                    **{f"o{ok}_i{ik}": hv for ok, im in res["fitted_head_sha256_by_outer_inner"].items() for ik, hv in im.items()},
                },
                oof_prediction_hashes={"nested_oof_teacher_predictions.parquet": str(res["nested_oof_teacher_sha256"])},
                output_artifact_hashes=_collect_artifact_hashes(output_dir, ["nested_oof_teacher_predictions.parquet", "nested_oof_teacher_audit.json", "data_loading_report.json"]),
                metrics={"rows_audited": res["rows_audited"], "unique_instances": res["unique_instances"], "is_nested_oof": True},
            ),
            registry_dir=output_dir / "registry",
        )
        click.echo(f"Phase 7 nested OOF teacher predictions generated & audited: {res['rows_audited']} rows persisted.")
        return

    if fold_checkpoints_dir is not None:
        lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
        if model_family == "dscnn_student":
            fcfg = FeatureConfig(feature_type="ei_mfe", sample_rate_hz=sample_rate_hz, n_mels=40, f_max_hz=min(7500.0, sample_rate_hz / 2.0 - 200.0))
            factory = lambda: build_dscnn_student(n_mels=fcfg.n_mels)  # noqa: E731
        else:
            fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=sample_rate_hz, f_max_hz=min(14000.0, sample_rate_hz / 2.0 - 500.0))
            factory = lambda: build_task_trained_crnn_mil(n_mels=fcfg.n_mels, pooling_mode=pooling_mode)  # noqa: E731
        samples, _, _ = _load_bag_samples_from_release(
            reader, manifest_df, lp, window_length_s, sample_rate_hz, fixed_window_count, fcfg, output_dir / "feature_cache",
            fold_col=eff_fold_col,
        )
        res = generate_fitted_teacher_oof_from_folds(
            samples=samples,
            model_factory=factory,
            fold_checkpoints_dir=fold_checkpoints_dir,
            teacher_checkpoint_sha256=teacher_checkpoint_sha256,
            split_assignments_df=sa_with_status,
            output_dir=output_dir,
            fit_groups_by_fold=fg_map,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_release_id=info.run_id,
            dataset_schema_version=info.schema_version,
            batch_size=batch_size,
            group_key=eff_group_key,
            fold_col=eff_fold_col,
            grouping_overlay_version=ov_version,
            overlay_manifest_sha256=ov_manifest_sha,
        )
        register_run_manifest(
            RunManifest(
                run_id=_run_id("oof"),
                experiment_id=f"phase_7_oof_{model_family}",
                phase="7",
                status=str(res["status"]),
                dataset_release_id=info.run_id,
                dataset_manifest_sha256=info.manifest_sha256,
                dataset_schema_version=info.schema_version,
                input_manifest_hashes=oof_base_inputs,
                policy_versions_and_hashes=policy_hashes,
                split_fold_protocol=oof_protocol,
                target_order=list(DEFAULT_TARGETS),
                label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": bool(lp.allow_cross_target_negatives)},
                model_family=model_family,
                preprocessing_config={
                    "feature_type": fcfg.feature_type,
                    "sample_rate_hz": sample_rate_hz,
                    "window_length_s": window_length_s,
                    "fixed_window_count": fixed_window_count,
                    "fingerprint": fcfg.fingerprint(),
                },
                runtime_environment=inspect_runtime(output_dir),
                checkpoint_hashes={
                    "teacher_checkpoint_sha256": teacher_checkpoint_sha256,
                    **{f"fold_{k}": v for k, v in (res.get("fitted_head_sha256_by_fold") or {}).items()},
                },
                oof_prediction_hashes={"oof_teacher_predictions.parquet": str(res["oof_teacher_sha256"])},
                output_artifact_hashes=_collect_artifact_hashes(output_dir, ["oof_teacher_predictions.parquet", "oof_teacher_audit.json"]),
                metrics={"rows_audited": res["rows_audited"], "unique_instances": res["unique_instances"]},
            ),
            registry_dir=output_dir / "registry",
        )
        click.echo(f"Phase 7 fitted-head OOF generated & audited: {res['rows_audited']} rows persisted.")
        return

    if fg_map is None:
        raise click.UsageError("`--fit-groups` is required when packaging precomputed `--oof-windows`.")
    assert oof_windows is not None
    oof_df = pd.read_parquet(oof_windows)
    res = package_and_audit_oof_teacher_predictions(
        oof_df,
        sa_with_status,
        fit_groups_by_fold=fg_map,
        teacher_checkpoint_sha256=teacher_checkpoint_sha256,
        fitted_head_sha256=fitted_head_sha256,
        output_dir=output_dir,
        is_zero_shot_native=zero_shot_native,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_release_id=info.run_id,
        dataset_schema_version=info.schema_version,
        group_key=eff_group_key,
        fold_col=eff_fold_col,
        grouping_overlay_version=ov_version,
        overlay_manifest_sha256=ov_manifest_sha,
    )
    oof_pkg_inputs = {
        **oof_base_inputs,
        f"oof_windows/{oof_windows.name}": sha256_file(oof_windows),
    }
    register_run_manifest(
        RunManifest(
            run_id=_run_id("oof_pkg"),
            experiment_id="phase_7_oof_packaging",
            phase="7",
            status=str(res["status"]),
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=oof_pkg_inputs,
            policy_versions_and_hashes=policy_hashes,
            split_fold_protocol=oof_protocol,
            target_order=list(DEFAULT_TARGETS),
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes={
                "teacher_checkpoint_sha256": teacher_checkpoint_sha256,
                **({"fitted_head_sha256": fitted_head_sha256} if fitted_head_sha256 else {}),
            },
            oof_prediction_hashes={"oof_teacher_predictions.parquet": str(res["oof_teacher_sha256"])},
            output_artifact_hashes=_collect_artifact_hashes(output_dir, ["oof_teacher_predictions.parquet", "oof_teacher_audit.json"]),
            metrics={"rows_audited": res["rows_audited"], "unique_instances": res["unique_instances"], "is_zero_shot_native": bool(zero_shot_native)},
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(f"Phase 7 OOF teacher audit passed: {res['rows_audited']} rows persisted.")


@main.command("train-student")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None, help="Versioned grouping overlay directory (e.g. releases/grouping_overlay_v2_0_0). Fail-closed if missing or mismatched.")
@click.option("--student-config", type=click.Path(path_type=Path), default=Path("configs/training/student.yaml"))
@click.option("--distillation-config", type=click.Path(path_type=Path), default=Path("configs/training/distillation.yaml"))
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=None)
@click.option("--teacher-freeze", type=click.Path(path_type=Path), default=None, help="Required Phase 6 teacher_freeze.json proving a qualified teacher was selected.")
@click.option("--teacher-oof", type=click.Path(path_type=Path), required=True, help="Nested OOF teacher predictions parquet (from `generate-oof --nested`).")
@click.option("--teacher-oof-audit", type=click.Path(path_type=Path), default=None, help="Path to nested_oof_teacher_audit.json (defaults to <teacher-oof dir>/nested_oof_teacher_audit.json).")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
@click.option("--sample-rate-hz", type=int, default=16000)
@click.option("--window-length-s", type=float, default=1.5)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--epochs", type=int, default=5)
@click.option("--kd-weight", type=float, default=0.5)
@click.option("--kd-temperature", type=float, default=2.0)
@click.option("--min-distill-coverage", type=float, default=0.5)
@click.option("--seed", type=int, default=None)
@click.option("--seeds", type=str, default=None)
@click.option("--resume", is_flag=True, default=False)
@click.pass_context
def train_student_cmd(
    ctx: click.Context,
    release_root: Path,
    policy_dir: Path,
    overlay_dir: Path | None,
    student_config: Path,
    distillation_config: Path,
    phase_1_5_report: Path | None,
    teacher_freeze: Path,
    teacher_oof: Path,
    teacher_oof_audit: Path | None,
    output_dir: Path,
    sample_rate_hz: int,
    window_length_s: float,
    fixed_window_count: int,
    epochs: int,
    kd_weight: float,
    kd_temperature: float,
    min_distill_coverage: float,
    seed: int | None,
    seeds: str | None,
    resume: bool,
) -> None:
    """Phase 8: Controlled direct vs nested-OOF-distilled DS-CNN student comparison (fail-closed)."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "distillation"
    teacher_freeze = teacher_freeze if teacher_freeze is not None else _training_report_root(policy_dir) / "teacher/teacher_freeze.json"
    phase_1_5_report = _phase15_report(policy_dir, phase_1_5_report)
    assert_output_outside_release(output_dir, release_root)
    dist_cfg_raw = _validate_distillation_config(_load_yaml_dict_optional(distillation_config))
    require_gate_or_raise(policy_dir, "train-student", phase="phase_8_distillation")
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir,
        "train-student",
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
        phase="phase_8_distillation",
    )
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    eff_overlay_dir = resolve_effective_overlay_dir(
        overlay_dir, cvp, selection_policy=selp, command_name="train-student", require_approved=True
    )
    manifest_df = build_recording_target_manifest(
        reader,
        overlay_dir=eff_overlay_dir,
        expected_parent_manifest_sha256=info.manifest_sha256 if eff_overlay_dir is not None else None,
    )
    eff_group_key = "overlay_group_id" if eff_overlay_dir is not None else "split_group_id"
    eff_fold_col = "overlay_development_fold" if eff_overlay_dir is not None else "development_fold"
    ov_version: str | None = None
    ov_manifest_sha: str | None = None
    if eff_overlay_dir is not None:
        ov_version = str(manifest_df["grouping_overlay_version"].iloc[0])
        ov_manifest_sha = str(manifest_df["overlay_manifest_sha256"].iloc[0])
        if getattr(cvp, "grouping_overlay_version", None) and str(cvp.grouping_overlay_version) != ov_version:
            raise click.ClickException(
                f"Grouping overlay version mismatch: policy={cvp.grouping_overlay_version!r}, overlay={ov_version!r}."
            )
        if getattr(cvp, "overlay_manifest_sha256", None) and str(cvp.overlay_manifest_sha256) != ov_manifest_sha:
            raise click.ClickException(
                f"Grouping overlay manifest SHA-256 mismatch: policy={cvp.overlay_manifest_sha256!r}, overlay={ov_manifest_sha!r}."
            )
    verify_phase_1_5_readiness(
        phase_1_5_report,
        info.manifest_sha256,
        policy_hashes,
        cvp,
        phase="phase_4_task_trained",
        expected_overlay_manifest_sha256=ov_manifest_sha,
        expected_grouping_overlay_version=ov_version,
    )

    # Require a selected, frozen Phase 6 teacher matching this release & selection policy
    freeze_data = verify_teacher_freeze_artifact(
        teacher_freeze,
        expected_release_id=info.run_id,
        expected_manifest_sha256=info.manifest_sha256,
        expected_schema_version=info.schema_version,
        expected_selection_policy_sha256=sel_sha,
        expected_policy_hashes=policy_hashes,
        expected_grouping_overlay_version=ov_version,
        expected_overlay_manifest_sha256=ov_manifest_sha,
    )

    stu_cfg_raw = _load_yaml_dict_optional(student_config)
    aug_cfg = _load_augmentation_config(policy_dir, allow_val_sources_default=cvp.allow_validation_role_in_augmentation_pool)

    eff_sr = int(sample_rate_hz) if _cli_overrode(ctx, "sample_rate_hz") else int(stu_cfg_raw.get("sample_rate_hz", sample_rate_hz))
    eff_wl = float(window_length_s) if _cli_overrode(ctx, "window_length_s") else float(stu_cfg_raw.get("window_length_s", window_length_s))
    eff_fwc = int(fixed_window_count) if _cli_overrode(ctx, "fixed_window_count") else int(stu_cfg_raw.get("fixed_window_count", fixed_window_count))
    eff_epochs = int(epochs) if _cli_overrode(ctx, "epochs") else int(stu_cfg_raw.get("epochs", epochs))
    eff_kd_w = float(kd_weight) if _cli_overrode(ctx, "kd_weight") else float(dist_cfg_raw.get("kd_weight", kd_weight))
    eff_kd_t = float(kd_temperature) if _cli_overrode(ctx, "kd_temperature") else float(dist_cfg_raw.get("temperature", kd_temperature))
    eff_min_cov = float(min_distill_coverage) if _cli_overrode(ctx, "min_distill_coverage") else float(dist_cfg_raw.get("min_coverage_fraction", min_distill_coverage))
    align_method = str(dist_cfg_raw["alignment_method"])
    min_ov = float(dist_cfg_raw["min_overlap_fraction"])
    seed_list = _resolve_seeds(stu_cfg_raw, seed, seeds)

    sa_df = reader.read_table("policy/split_assignments.parquet")
    attach_cols = ["instance_id", "formal_use_status"]
    if eff_overlay_dir is not None:
        attach_cols.extend(["overlay_group_id", "overlay_development_fold"])
    status_lut = manifest_df[attach_cols].drop_duplicates(subset=["instance_id"])
    sa_with_status = sa_df.merge(status_lut, on="instance_id", how="left")
    audit_path = teacher_oof_audit if teacher_oof_audit is not None else teacher_oof.parent / "nested_oof_teacher_audit.json"
    stu_ftype = str(stu_cfg_raw.get("feature_type", "ei_mfe"))
    stu_pre = float(stu_cfg_raw.get("pre_emphasis", 0.97 if stu_ftype == "ei_mfe" else 0.0))
    fcfg = FeatureConfig(
        feature_type=stu_ftype,
        sample_rate_hz=eff_sr,
        n_mels=int(stu_cfg_raw.get("n_mels", 40)),
        f_max_hz=min(7500.0, eff_sr / 2.0 - 200.0),
        pre_emphasis=stu_pre,
    )
    base_samples, win_df, load_report = _load_bag_samples_from_release(
        reader, manifest_df, lp, eff_wl, eff_sr, eff_fwc, fcfg, output_dir / "feature_cache",
        seed=seed_list[0], load_raw_waveforms=aug_cfg.has_waveform_transforms, fold_col=eff_fold_col,
    )
    atomic_write_json(output_dir / "data_loading_report.json", load_report)
    nested_oof, _ = verify_nested_teacher_oof_artifact(
        nested_oof_path=teacher_oof,
        audit_report_path=audit_path,
        split_assignments_df=sa_with_status,
        expected_dataset_manifest_sha256=info.manifest_sha256,
        expected_dataset_release_id=info.run_id,
        expected_dataset_schema_version=info.schema_version,
        expected_window_df=win_df,
        expected_policy_hashes=policy_hashes,
        expected_teacher_freeze_sha256=sha256_file(teacher_freeze),
        group_key=eff_group_key,
        fold_col=eff_fold_col,
        expected_grouping_overlay_version=ov_version,
        expected_overlay_manifest_sha256=ov_manifest_sha,
    )
    fold_aug_hashes = _compute_fold_aug_pool_hashes(reader, allow_validation_role_sources=cvp.allow_validation_role_in_augmentation_pool)

    # Build fold-isolated nested distillation training sets (outer fold f never enters its own teacher!)
    from biocase_training.training.mil_runner import _sample_fold

    outer_folds = sorted({_sample_fold(b, eff_fold_col) for b in base_samples if _sample_fold(b, eff_fold_col) >= 0})
    train_override_by_fold: dict[int, list[BagTensorSample]] = {}
    align_stats_by_fold: dict[str, dict] = {}
    for f in outer_folds:
        tr_base = [b for b in base_samples if _sample_fold(b, eff_fold_col) != f]
        tr_iids = {b.instance_id for b in tr_base}
        tr_win_df = win_df[win_df["instance_id"].isin(tr_iids)].copy()
        nested_f = nested_oof[nested_oof["outer_fold"].astype(int) == int(f)].copy()
        dist_f, ast_f = attach_aligned_teacher_targets_to_student_bags(
            tr_base,
            tr_win_df,
            nested_f,
            min_overlap_fraction=min_ov,
            method=align_method,
            min_coverage_fraction=eff_min_cov,
            enforce_min_coverage=True,
        )
        train_override_by_fold[f] = dist_f
        align_stats_by_fold[str(f)] = ast_f
    atomic_write_json(output_dir / "teacher_student_alignment.json", {"by_outer_fold": align_stats_by_fold})

    stu_protocol = str(cvp.protocol or "frozen_stage6_folds")
    stu_pp_cfg = {
        "feature_type": fcfg.feature_type,
        "sample_rate_hz": eff_sr,
        "channels": fcfg.channels,
        "n_fft": fcfg.n_fft,
        "win_length": fcfg.win_length,
        "hop_length": fcfg.hop_length,
        "n_mels": fcfg.n_mels,
        "f_min_hz": fcfg.f_min_hz,
        "f_max_hz": fcfg.f_max_hz,
        "eps": fcfg.eps,
        "pre_emphasis": fcfg.pre_emphasis,
        "ei_noise_floor_db": fcfg.ei_noise_floor_db,
        "window_length_s": eff_wl,
        "fixed_window_count": eff_fwc,
        "fingerprint": fcfg.fingerprint(),
    }
    atomic_write_json(output_dir / "preprocessing_config.json", stu_pp_cfg)
    teacher_oof_sha = sha256_file(teacher_oof)
    base_cfg = MILTrainConfig(
        experiment_id="dscnn_student",
        model_family="dscnn_student",
        pooling_mode=str(stu_cfg_raw.get("pooling_mode", "mean")),
        epochs=eff_epochs,
        batch_size_bags=int(stu_cfg_raw.get("batch_size_bags", 8)),
        learning_rate=float(stu_cfg_raw.get("learning_rate", 1e-3)),
        weight_decay=float(stu_cfg_raw.get("weight_decay", 1e-4)),
        seed=seed_list[0],
        spec_augment_train_only=aug_cfg.spec_augment_enabled,
        augmentation_config=aug_cfg,
        balancing_strategy=str(lp.balancing_strategy or "none"),
        threshold_method=str(selp.threshold_method or "max_f1"),
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        split_fold_protocol=stu_protocol,
        policy_versions_and_hashes=dict(policy_hashes),
        preprocessing_config=stu_pp_cfg,
        grouping_overlay_version=ov_version,
        overlay_manifest_sha256=ov_manifest_sha,
        group_key=eff_group_key,
        fold_col=eff_fold_col,
        primary_metric=str(selp.primary_metric),
        threshold_source=selp.threshold_source,
        model_config={
            "architecture": "dscnn_student",
            "width": int(stu_cfg_raw.get("width", 48)),
            "num_blocks": int(stu_cfg_raw.get("num_blocks", 3)),
            "dropout": float(stu_cfg_raw.get("dropout", 0.15)),
            "pooling_mode": str(stu_cfg_raw.get("pooling_mode", "mean")),
        },
        source_teacher_oof_sha256=teacher_oof_sha,
    )
    stu_width = int(stu_cfg_raw.get("width", 48))
    stu_blocks = int(stu_cfg_raw.get("num_blocks", 3))
    stu_dropout = float(stu_cfg_raw.get("dropout", 0.15))
    comp = compare_direct_vs_distilled_student(
        base_samples,
        None,
        lambda: build_dscnn_student(
            n_mels=fcfg.n_mels,
            width=stu_width,
            num_blocks=stu_blocks,
            pooling_mode=base_cfg.pooling_mode,
            dropout=stu_dropout,
        ),
        base_cfg,
        output_dir,
        kd_weight=eff_kd_w,
        kd_temperature=eff_kd_t,
        resume=resume,
        train_samples_override_by_fold=train_override_by_fold,
        require_nested_teacher_oof=True,
        seeds=seed_list,
        data_loading_report=load_report,
    )
    stu_inputs = dict(info.verified_table_checksums)
    stu_inputs["phase_1_5_report"] = sha256_file(phase_1_5_report)
    stu_inputs["teacher_freeze"] = sha256_file(teacher_freeze)
    stu_inputs["teacher_oof"] = teacher_oof_sha
    stu_inputs["teacher_oof_audit"] = sha256_file(audit_path)
    if student_config.exists():
        stu_inputs["config/student.yaml"] = sha256_file(student_config)
    if distillation_config.exists():
        stu_inputs["config/distillation.yaml"] = sha256_file(distillation_config)
    if (policy_dir / "augmentation.yaml").exists():
        stu_inputs["config/augmentation.yaml"] = sha256_file(policy_dir / "augmentation.yaml")
    if len(seed_list) > 1:
        stu_ckpt_hashes = {
            **{f"direct_s{s}_{k}": v for s in seed_list for k, v in _collect_fold_best_checkpoint_hashes(output_dir / "direct" / f"seed_{s}", expected_folds=comp["folds"]).items()},
            **{f"distilled_s{s}_{k}": v for s in seed_list for k, v in _collect_fold_best_checkpoint_hashes(output_dir / "distilled" / f"seed_{s}", expected_folds=comp["folds"]).items()},
        }
        stu_oof_req = ["direct/oof_predictions.parquet", "distilled/oof_predictions.parquet"]
        stu_out_req = [
            "direct_vs_distilled_comparison.json",
            "teacher_student_alignment.json",
            "data_loading_report.json",
            "direct/cv_summary.json",
            "direct/multi_seed_summary.json",
            "distilled/cv_summary.json",
            "distilled/multi_seed_summary.json",
        ]
    else:
        stu_ckpt_hashes = {
            **{f"direct_{k}": v for k, v in _collect_fold_best_checkpoint_hashes(output_dir / "direct", expected_folds=comp["folds"]).items()},
            **{f"distilled_{k}": v for k, v in _collect_fold_best_checkpoint_hashes(output_dir / "distilled", expected_folds=comp["folds"]).items()},
        }
        stu_oof_req = [
            "direct/oof_predictions.parquet",
            "direct/oof_window_predictions.parquet",
            "distilled/oof_predictions.parquet",
            "distilled/oof_window_predictions.parquet",
        ]
        stu_out_req = [
            "direct_vs_distilled_comparison.json",
            "teacher_student_alignment.json",
            "data_loading_report.json",
            "direct/cv_summary.json",
            "direct/cv_summary.md",
            "direct/fit_groups_by_fold.json",
            "distilled/cv_summary.json",
            "distilled/cv_summary.md",
            "distilled/fit_groups_by_fold.json",
        ]
    register_run_manifest(
        RunManifest(
            run_id=_run_id("student"),
            experiment_id="dscnn_student_direct_vs_distilled",
            phase="8",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=stu_inputs,
            policy_versions_and_hashes=policy_hashes,
            split_fold_protocol=stu_protocol,
            target_order=list(DEFAULT_TARGETS),
            label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": bool(lp.allow_cross_target_negatives)},
            model_family="dscnn_student",
            architecture="dscnn_student",
            preprocessing_config=stu_pp_cfg,
            augmentation_config=aug_cfg.to_dict(),
            fold_augmentation_pool_hashes=fold_aug_hashes,
            training_hyperparameters={
                "epochs": eff_epochs,
                "seeds": seed_list,
                "kd_weight": eff_kd_w,
                "kd_temperature": eff_kd_t,
                "min_distill_coverage": eff_min_cov,
                "distillation_config": {
                    **dist_cfg_raw,
                    "effective_kd_weight": eff_kd_w,
                    "effective_temperature": eff_kd_t,
                    "effective_min_coverage_fraction": eff_min_cov,
                    "effective_alignment_method": align_method,
                    "effective_min_overlap_fraction": min_ov,
                },
                "nested_teacher_oof_used": True,
                "checkpoint_selection_mode": base_cfg.checkpoint_selection_mode,
            },
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes=stu_ckpt_hashes,
            oof_prediction_hashes=_collect_artifact_hashes(output_dir, stu_oof_req),
            output_artifact_hashes=_collect_artifact_hashes(output_dir, stu_out_req),
            metrics={
                "direct_macro_ap": comp["direct_macro_ap"],
                "distilled_macro_ap": comp["distilled_macro_ap"],
                "distillation_statistically_supported": comp["distillation_statistically_supported"],
                "n_seeds": len(seed_list),
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(f"Phase 8 comparison complete: direct={comp['direct_macro_ap']} distilled={comp['distilled_macro_ap']}")


@main.command("export-student")
@click.option("--student-config", type=click.Path(path_type=Path), default=Path("configs/training/student.yaml"))
@click.option("--checkpoint", type=click.Path(path_type=Path), required=True)
@click.option("--release-root", type=click.Path(path_type=Path), required=True, help="Dataset v1 release root required to verify checkpoint provenance.")
@click.option("--mode", type=click.Choice(["esp32", "host-proxy"]), default="esp32", help="'esp32' gates real TFLite Micro INT8 export; 'host-proxy' runs non-ESP32 PyTorch dynamic INT8 Linear check.")
@click.option("--calibration-npy", type=click.Path(exists=True, path_type=Path), default=None, help="Approved representative NHWC float32 calibration spectrograms [N, n_mels, n_frames, 1] required for --mode esp32.")
@click.option("--calibration-manifest", type=click.Path(exists=True, path_type=Path), default=None, help="JSON provenance manifest verified against policy/split_assignments.parquet (required with --calibration-npy).")
@click.option("--overlay-dir", type=click.Path(exists=True, path_type=Path), default=None, help="Grouping overlay directory matching checkpoint provenance (required when checkpoint used an overlay).")
@click.option("--emit-c-dir", type=click.Path(path_type=Path), default=None, help="Optional directory for generated model_data.{h,cc} (defaults to <output-dir>/firmware).")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/deployment"))
def export_student_cmd(
    student_config: Path,
    checkpoint: Path,
    release_root: Path,
    mode: str,
    calibration_npy: Path | None,
    calibration_manifest: Path | None,
    overlay_dir: Path | None,
    emit_c_dir: Path | None,
    output_dir: Path,
) -> None:
    """Phase 9: Hardware-gated ESP32 TFLite INT8 export or clearly labeled host-only dynamic INT8 proxy."""
    import torch

    from biocase_training.export.tflite_int8 import (
        build_validated_feature_config,
        derive_single_window_shape,
        verify_calibration_provenance,
    )

    assert_output_outside_release(output_dir, release_root)
    if emit_c_dir is not None:
        assert_output_outside_release(emit_c_dir, release_root)
    if mode == "host-proxy" and (calibration_npy is not None or calibration_manifest is not None):
        raise click.ClickException(
            "--calibration-npy and --calibration-manifest are only valid with --mode esp32."
        )
    raw = yaml.safe_load(student_config.read_text(encoding="utf-8"))
    spec = HardwareDecisionSpec(**raw.get("hardware_decision", {}))
    spec.validate()
    state_dict, ck_prov = _extract_checkpoint_state_and_provenance(checkpoint)
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    if (
        ck_prov["dataset_release_id"] != info.run_id
        or ck_prov["dataset_manifest_sha256"] != info.manifest_sha256
        or ck_prov["dataset_schema_version"] != info.schema_version
    ):
        raise click.ClickException(
            "Checkpoint Dataset v1 provenance disagrees with --release-root: "
            f"checkpoint=({ck_prov['dataset_release_id']}, {ck_prov['dataset_manifest_sha256']}, {ck_prov['dataset_schema_version']}) "
            f"vs release=({info.run_id}, {info.manifest_sha256}, {info.schema_version})."
        )
    export_inputs = {
        **info.verified_table_checksums,
        "student_config": sha256_file(student_config),
        "source_checkpoint": sha256_file(checkpoint),
    }
    if calibration_npy is not None:
        export_inputs["calibration_npy"] = sha256_file(calibration_npy)
    if calibration_manifest is not None:
        export_inputs["calibration_manifest"] = sha256_file(calibration_manifest)

    # Derive exact single-window [n_mels, n_frames] from frozen checkpoint preprocessing_config
    # (or student YAML config when absent) rather than hardcoding 64 frames.
    pp_src = ck_prov.get("preprocessing_config") if isinstance(ck_prov.get("preprocessing_config"), dict) and ck_prov.get("preprocessing_config") else raw
    pp_dict = dict(pp_src)
    pp_dict.setdefault("sample_rate_hz", int(raw.get("sample_rate_hz", 16000)))
    pp_dict.setdefault("window_length_s", float(raw.get("window_length_s", 1.5)))
    pp_dict.setdefault("n_mels", int(raw.get("n_mels", 40)))
    pp_dict.setdefault("feature_type", str(raw.get("feature_type", "ei_mfe")))
    fcfg, _ = build_validated_feature_config(pp_dict)
    n_mels, n_frames = derive_single_window_shape(pp_dict)

    model = build_dscnn_student(
        n_mels=n_mels,
        width=int(raw.get("width", 48)),
        num_blocks=int(raw.get("num_blocks", 3)),
        pooling_mode=str(raw.get("pooling_mode", "mean")),
        dropout=float(raw.get("dropout", 0.15)),
    )
    model.load_state_dict(state_dict)
    src_ckpt_sha = sha256_file(checkpoint)
    sample_x = torch.randn(1, 1, n_mels, n_frames)
    if mode == "esp32":
        cal_arr = None
        cal_prov = None
        ck_ov_ver = ck_prov.get("grouping_overlay_version")
        ck_ov_sha = ck_prov.get("overlay_manifest_sha256")
        ck_fold_col = ck_prov.get("fold_col")
        expects_overlay = bool(ck_ov_ver or ck_ov_sha or ck_fold_col == "overlay_development_fold")
        if expects_overlay and overlay_dir is None:
            raise click.ClickException(
                "Student checkpoint records grouping-overlay provenance "
                f"(version={ck_ov_ver!r}, sha256={ck_ov_sha!r}, fold_col={ck_fold_col!r}); "
                "--overlay-dir is required and cannot be omitted."
            )
        if not expects_overlay and overlay_dir is not None:
            raise click.ClickException(
                "Student checkpoint has no grouping-overlay provenance, but --overlay-dir was supplied."
            )
        if calibration_npy is not None:
            if calibration_manifest is None:
                raise click.ClickException(
                    "--calibration-npy requires --calibration-manifest verified against policy/split_assignments.parquet "
                    "to prevent validation/locked-test calibration leakage."
                )
            sa_df = reader.read_table("policy/split_assignments.parquet")
            eff_fold_col = "development_fold"
            ov_ver_verified: str | None = None
            ov_sha_verified: str | None = None
            if overlay_dir is not None:
                from biocase_training.data.grouping_overlay import load_grouping_overlay

                ov_df, ov_meta = load_grouping_overlay(
                    overlay_dir,
                    expected_parent_manifest_sha256=info.manifest_sha256,
                    require_parent_match=True,
                    development_only=True,
                )
                ov_ver_verified = str(ov_meta.get("grouping_overlay_version") or "")
                ov_sha_verified = str(ov_meta.get("overlay_manifest_sha256") or "")
                if ck_ov_ver and str(ck_ov_ver) != ov_ver_verified:
                    raise click.ClickException(
                        f"Grouping overlay version mismatch: checkpoint={ck_ov_ver!r} vs overlay={ov_ver_verified!r}."
                    )
                if ck_ov_sha and str(ck_ov_sha) != ov_sha_verified:
                    raise click.ClickException(
                        f"Grouping overlay manifest SHA-256 mismatch: checkpoint={ck_ov_sha!r} vs overlay={ov_sha_verified!r}."
                    )
                export_inputs["grouping_overlay/overlay_manifest.json"] = ov_sha_verified
                sa_df = sa_df.drop(columns=["overlay_development_fold"], errors="ignore").merge(
                    ov_df[["instance_id", "overlay_development_fold"]],
                    on="instance_id",
                    how="left",
                )
                dev_missing_ov = sa_df.loc[
                    sa_df["split_role"].isin(["train", "validation"]) & sa_df["overlay_development_fold"].isna(),
                    "instance_id",
                ].tolist()
                if dev_missing_ov:
                    raise click.ClickException(
                        f"Grouping overlay missing fold assignment for {len(dev_missing_ov)} development row(s): "
                        f"{dev_missing_ov[:5]}"
                    )
                eff_fold_col = "overlay_development_fold"
            can_df = reader.read_table(
                "facts/canonical_audio_manifest.parquet",
                columns=["instance_id", "target_sample_rate_hz", "relative_path", "file_sha256", "status"],
            )
            expected_pp_fp = (
                str(ck_prov["preprocessing_config"].get("fingerprint"))
                if isinstance(ck_prov.get("preprocessing_config"), dict) and ck_prov["preprocessing_config"].get("fingerprint")
                else fcfg.fingerprint()
            )
            raw_ho_fold = ck_prov.get("held_out_fold")
            ho_fold = int(raw_ho_fold) if isinstance(raw_ho_fold, (int, np.integer)) and not isinstance(raw_ho_fold, bool) else None
            try:
                cal_arr, cal_prov = verify_calibration_provenance(
                    calibration_npy,
                    calibration_manifest,
                    split_assignments_df=sa_df,
                    canonical_audio_df=can_df,
                    expected_dataset_release_id=info.run_id,
                    expected_dataset_manifest_sha256=info.manifest_sha256,
                    expected_dataset_schema_version=info.schema_version,
                    expected_preprocessing_fingerprint=expected_pp_fp,
                    expected_sample_rate_hz=fcfg.sample_rate_hz,
                    expected_shape_hw=(n_mels, n_frames),
                    held_out_fold=ho_fold,
                    fold_col=eff_fold_col,
                    expected_grouping_overlay_version=ov_ver_verified,
                    expected_overlay_manifest_sha256=ov_sha_verified,
                    allowed_roles=frozenset({"train"}),
                    reverify_from_release_root=release_root,
                    reverify_pp_cfg=pp_dict,
                )
            except ValueError as exc:
                raise click.ClickException(f"Calibration provenance check failed: {exc}") from exc

        c_out_dir = emit_c_dir if emit_c_dir is not None else (output_dir / "firmware")
        rep = export_esp32_tflite_int8(
            model,
            sample_x,
            spec,
            output_dir,
            calibration_data=cal_arr,
            emit_c_dir=c_out_dir,
            num_targets=len(DEFAULT_TARGETS),
            source_checkpoint_sha256=src_ckpt_sha,
            dataset_provenance=ck_prov,
            calibration_provenance=cal_prov,
        )
        out_hashes = _collect_artifact_hashes(
            output_dir,
            [
                "esp32_tflite_export_report.json",
                Path(rep["fp32_tflite"]["path"]).name,
                Path(rep["int8_tflite"]["path"]).name,
            ],
        )
        if rep.get("c_model_files"):
            hdr_p = Path(rep["c_model_files"]["header_path"])
            src_p = Path(rep["c_model_files"]["source_path"])
            try:
                hdr_key = hdr_p.resolve().relative_to(output_dir.resolve()).as_posix()
                src_key = src_p.resolve().relative_to(output_dir.resolve()).as_posix()
            except ValueError:
                hdr_key = str(hdr_p)
                src_key = str(src_p)
            out_hashes[hdr_key] = str(rep["c_model_files"]["header_sha256"])
            out_hashes[src_key] = str(rep["c_model_files"]["source_sha256"])
        register_run_manifest(
            RunManifest(
                run_id=_run_id("export_esp32"),
                experiment_id="phase_9_esp32_tflite_int8",
                phase="9",
                status="completed_host_export_pending_on_device_validation",
                dataset_release_id=ck_prov["dataset_release_id"],
                dataset_manifest_sha256=ck_prov["dataset_manifest_sha256"],
                dataset_schema_version=ck_prov["dataset_schema_version"],
                input_manifest_hashes=export_inputs,
                policy_versions_and_hashes=ck_prov["policy_versions_and_hashes"],
                split_fold_protocol=ck_prov["split_fold_protocol"],
                target_order=list(DEFAULT_TARGETS),
                model_family="dscnn_student",
                architecture="dscnn_student",
                preprocessing_config=ck_prov["preprocessing_config"],
                training_hyperparameters={
                    "export_mode": mode,
                    "board_variant": spec.board_variant,
                    "derived_input_shape_nhwc": rep["derived_single_window_shape_nhwc"],
                    "calibration_samples": rep["calibration_samples"],
                    "calibration_provenance_verified": bool(rep["calibration_provenance"].get("verified")),
                    "calibration_schema_version": rep["calibration_provenance"].get("schema_version"),
                    "calibration_row_hashes_verified": bool(rep["calibration_provenance"].get("row_hashes_verified")),
                    "parity_eval_source": rep["parity"].get("eval_source"),
                    "parity_eval_is_independent": rep["parity"].get("eval_is_independent"),
                    "source_held_out_fold": ck_prov["held_out_fold"],
                    "source_training_code_fingerprint": ck_prov["training_code_fingerprint"],
                },
                runtime_environment=inspect_runtime(output_dir),
                checkpoint_hashes={
                    "source_fp32": src_ckpt_sha,
                    "exported_fp32_tflite": str(rep["fp32_tflite"]["sha256"]),
                    "exported_full_int8_tflite": str(rep["int8_tflite"]["sha256"]),
                },
                output_artifact_hashes=out_hashes,
                metrics={
                    "int8_size_bytes": rep["int8_tflite"]["size_bytes"],
                    "within_flash_budget_model_only": rep["within_flash_budget_model_only"],
                    "fp32_vs_int8_max_abs_diff": rep["parity"]["tflite_fp32_vs_tflite_int8"]["max_abs_diff"],
                },
            ),
            registry_dir=output_dir / "registry",
        )
        click.echo(
            f"Phase 9 ESP32 full-INT8 export complete (on_device_measurement_required=True): "
            f"int8_size_bytes={rep['int8_tflite']['size_bytes']}"
        )
        return
    src_ckpt_sha = sha256_file(checkpoint)
    rep = export_host_dynamic_int8_proxy(
        model,
        sample_x,
        spec,
        output_dir,
        source_checkpoint_sha256=src_ckpt_sha,
        dataset_provenance=ck_prov,
    )
    register_run_manifest(
        RunManifest(
            run_id=_run_id("export_proxy"),
            experiment_id="phase_9_host_dynamic_int8_proxy",
            phase="9",
            status="completed_host_proxy_only",
            dataset_release_id=ck_prov["dataset_release_id"],
            dataset_manifest_sha256=ck_prov["dataset_manifest_sha256"],
            dataset_schema_version=ck_prov["dataset_schema_version"],
            input_manifest_hashes=export_inputs,
            policy_versions_and_hashes=ck_prov["policy_versions_and_hashes"],
            split_fold_protocol=ck_prov["split_fold_protocol"],
            target_order=list(DEFAULT_TARGETS),
            model_family="dscnn_student",
            architecture="dscnn_student",
            preprocessing_config=ck_prov["preprocessing_config"],
            training_hyperparameters={
                "export_mode": mode,
                "board_variant": spec.board_variant,
                "source_held_out_fold": ck_prov["held_out_fold"],
                "source_training_code_fingerprint": ck_prov["training_code_fingerprint"],
                "source_data_manifest_hash": ck_prov["data_manifest_hash"],
                "source_teacher_oof_sha256": ck_prov["source_teacher_oof_sha256"],
            },
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes={
                "source_fp32": src_ckpt_sha,
                "exported_fp32_proxy": str(rep["fp32_sha256"]),
                "exported_dynamic_int8_proxy": str(rep["host_dynamic_int8_sha256"]),
            },
            output_artifact_hashes=_collect_artifact_hashes(
                output_dir,
                ["host_proxy_measurement_report.json", "student_fp32_host_proxy.pt", "student_dynamic_int8_host_proxy.pt"],
            ),
            metrics={
                "esp32_deployable": rep["esp32_deployable"],
                "host_dynamic_int8_size_kb": rep["host_dynamic_int8_size_kb"],
                "overall_max_abs_drift": rep["quantization_drift"]["overall_max_abs_diff"],
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(
        f"Phase 9 HOST-PROXY report written (esp32_deployable={rep['esp32_deployable']}): "
        f"host_dynamic_int8_size_kb={rep['host_dynamic_int8_size_kb']}"
    )


@main.command("eval-locked-test")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--permit-file", type=click.Path(path_type=Path), required=True)
@click.option("--predictions", type=click.Path(path_type=Path), default=None, help="Precomputed predictions parquet (requires --predictions-provenance sidecar).")
@click.option("--predictions-provenance", type=click.Path(path_type=Path), default=None, help="Binding provenance sidecar JSON for --predictions.")
@click.option("--infer-from-checkpoint", is_flag=True, default=False, help="Run inference directly from --checkpoint over locked-test canonical audio AFTER lock acquisition.")
@click.option("--model-family", type=click.Choice(["dscnn_student", "crnn_mil"]), default="dscnn_student")
@click.option("--checkpoint", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"), show_default=True)
@click.option("--label-policy", type=click.Path(path_type=Path), default=None)
@click.option("--selection-policy", type=click.Path(path_type=Path), default=None)
@click.option("--threshold-oof", type=click.Path(path_type=Path), default=None, help="Checkpoint-bound development OOF parquet for XC threshold verification.")
@click.option("--threshold-summary", type=click.Path(path_type=Path), default=None, help="Single-seed CV summary containing checkpoint and OOF bindings.")
@click.option("--preprocessing-config", type=click.Path(path_type=Path), required=True, help="Actual YAML/JSON preprocessing config artifact used to compute the fingerprint.")
@click.option("--shared-lock-uri", type=str, default=None, envvar="BIOCASE_SHARED_LOCK_URI", help="Shared persistent lock URI (`gs://`, `s3://`, or `file://`) for cross-machine / Kaggle one-shot enforcement.")
@click.option("--allow-local-only-lock", is_flag=True, default=False, help="Explicitly permit host-local ~/.biocase_locks only on non-shared hosts (not recommended in Kaggle).")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def eval_locked_test_cmd(
    release_root: Path,
    permit_file: Path,
    predictions: Path | None,
    predictions_provenance: Path | None,
    infer_from_checkpoint: bool,
    model_family: str,
    checkpoint: Path,
    policy_dir: Path | None,
    label_policy: Path | None,
    selection_policy: Path | None,
    threshold_oof: Path | None,
    threshold_summary: Path | None,
    preprocessing_config: Path,
    shared_lock_uri: str | None,
    allow_local_only_lock: bool,
    output_dir: Path,
) -> None:
    """Phase 10: One-shot pre-registered report-only locked-test evaluation (atomic, non-overridable release lock)."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "final_locked_test"
    assert_output_outside_release(output_dir, release_root)
    policy_dir = policy_dir or Path("configs/training/v2_1_0_xc_primary")
    require_gate_or_raise(policy_dir, "eval-locked-test", phase="phase_10_locked_test")
    label_policy = label_policy or policy_dir / "training_label_policy.yaml"
    selection_policy = selection_policy or policy_dir / "selection_policy.yaml"
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    if not cvp.uses_grouping_overlay():
        raise click.ClickException("Final evaluation requires the approved v2 XC policy.")
    if threshold_oof is None or threshold_summary is None:
        raise click.ClickException("Final evaluation requires --threshold-oof and --threshold-summary.")
    if bool(predictions) == bool(infer_from_checkpoint):
        raise click.UsageError("Supply exactly one of `--infer-from-checkpoint` or `--predictions` (with `--predictions-provenance`).")
    if not permit_file.exists():
        raise click.ClickException(f"Locked-test permit file missing: {permit_file}")
    permit = FinalLockedTestPermit(**json.loads(permit_file.read_text(encoding="utf-8")))
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(metadata_only=True)
    overlay_dir = resolve_effective_overlay_dir(None, cvp, command_name="eval-locked-test", require_approved=True)
    preds_df = None
    prov_path = (
        predictions_provenance
        if predictions_provenance is not None
        else (predictions.with_suffix(predictions.suffix + ".provenance.json") if predictions is not None else None)
    )

    verified_infer_bundle: tuple[object, object, float, int] | None = None
    if infer_from_checkpoint:
        # Validate preprocessing artifact, checkpoint hash, release provenance, architecture,
        # model_config, and state_dict compatibility BEFORE acquiring the irreversible one-shot lock.
        computed_pp_fp = compute_preprocessing_fingerprint_from_config(preprocessing_config)
        pp_text = preprocessing_config.read_text(encoding="utf-8")
        pp_parsed = (
            json.loads(pp_text)
            if preprocessing_config.suffix.lower() == ".json"
            else yaml.safe_load(pp_text)
        )
        if not isinstance(pp_parsed, dict) or not pp_parsed:
            raise click.ClickException(f"Preprocessing config '{preprocessing_config}' must be a non-empty mapping.")
        if str(permit.model_architecture or "") != str(model_family):
            raise click.ClickException(
                f"Requested --model-family={model_family!r} disagrees with permit.model_architecture={permit.model_architecture!r}."
            )
        try:
            v_model, _, v_fcfg, v_wl, v_fwc = reconstruct_model_from_verified_checkpoint(
                checkpoint,
                expected_checkpoint_sha256=permit.model_checkpoint_sha256,
                expected_dataset_release_id=info.run_id,
                expected_dataset_manifest_sha256=info.manifest_sha256,
                expected_dataset_schema_version=info.schema_version,
                expected_architecture=str(permit.model_architecture),
                expected_model_family=str(model_family),
                expected_model_config_sha256=str(permit.model_config_sha256),
                expected_preprocessing_config=pp_parsed,
                expected_preprocessing_fingerprint=computed_pp_fp,
            )
        except (ModelContractError, FileNotFoundError) as exc:
            raise click.ClickException(f"Locked-test checkpoint reconstruction failed before lock acquisition: {exc}") from None
        verified_infer_bundle = (v_model, v_fcfg, v_wl, v_fwc)

    def _infer_locked_test() -> pd.DataFrame:
        import torch

        reader.preflight()
        assert verified_infer_bundle is not None
        model, fcfg, wl, fwc = verified_infer_bundle
        model.eval()
        ewi = reader.read_table("policy/evaluation_window_index.parquet", filters=[("split_role", "==", "locked_test")])
        mf_lt = build_recording_target_manifest(reader, allowed_roles={"locked_test"}, overlay_dir=overlay_dir,
                                                expected_parent_manifest_sha256=info.manifest_sha256)
        bags, _ = build_recording_bags(
            ewi,
            window_length_s=wl,
            fixed_window_count=fwc,
            seed=202604,
            teacher_view=False,
            allowed_roles={"locked_test"},
            sampling_strategy="uniform_stratified",
        )
        sr_col = "canonical_32k_path" if fcfg.sample_rate_hz == 32000 else "canonical_16k_path"
        sha_col = "canonical_32k_sha256" if fcfg.sample_rate_hz == 32000 else "canonical_16k_sha256"
        audio_meta = mf_lt[mf_lt["split_role"] == "locked_test"].drop_duplicates(subset=["instance_id"]).set_index("instance_id")
        rows: list[dict] = []
        with torch.no_grad():
            for bag in bags:
                if bag.instance_id not in audio_meta.index:
                    continue
                row = audio_meta.loc[bag.instance_id]
                rel_p = str(row.get(sr_col) or "")
                a_sha = str(row.get(sha_col) or "")
                if not rel_p or not a_sha:
                    raise LockedTestGuardError(
                        f"Locked-test instance '{bag.instance_id}' missing canonical audio path or SHA-256 ({sr_col})."
                    )
                wave, sr = load_canonical_audio(reader.release_root, rel_p, expected_sr_hz=fcfg.sample_rate_hz, expected_sha256=a_sha)
                specs = [extract_features(wave[int(round(s_s * sr)) : int(round(e_s * sr))], fcfg) for s_s, e_s in zip(bag.start_s, bag.end_s)]
                x = torch.tensor(np.stack(specs, axis=0), dtype=torch.float32).unsqueeze(0)
                valid_mask = torch.ones((1, len(specs)), dtype=torch.bool)
                logits, _ = model(x, valid_mask=valid_mask)
                probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
                for c, tid in enumerate(DEFAULT_TARGETS):
                    rows.append({"instance_id": bag.instance_id, "target_id": tid, "prob": float(probs[c])})
        return pd.DataFrame(rows)

    def _load_locked_manifest():
        reader.preflight()
        return build_recording_target_manifest(reader, allowed_roles={"locked_test"}, overlay_dir=overlay_dir,
                                               expected_parent_manifest_sha256=info.manifest_sha256)

    res = run_one_shot_locked_test_evaluation(
        permit=permit,
        predictions_df=preds_df,
        manifest_df=None,
        cross_split_candidates_df=None,
        output_dir=output_dir,
        dataset_manifest_sha256=info.manifest_sha256,
        checkpoint_path=checkpoint,
        label_policy_path=label_policy,
        selection_policy_path=selection_policy,
        preprocessing_config_path=preprocessing_config,
        manifest_loader=_load_locked_manifest,
        cross_split_candidates_loader=lambda: reader.read_table("facts/cross_split_candidates.parquet"),
        dataset_release_id=info.run_id,
        dataset_schema_version=info.schema_version,
        policy_dir=policy_dir,
        checkpoint_inference_fn=_infer_locked_test if infer_from_checkpoint else None,
        predictions_file_path=predictions,
        predictions_provenance_path=prov_path,
        shared_lock_uri=shared_lock_uri,
        require_shared_lock=(False if allow_local_only_lock else None),
        threshold_oof_path=threshold_oof,
        threshold_summary_path=threshold_summary,
    )
    lt_inputs = dict(info.verified_table_checksums)
    lt_inputs["permit_file"] = sha256_file(permit_file)
    if predictions is not None:
        lt_inputs["predictions"] = sha256_file(predictions)
    if prov_path is not None and prov_path.exists():
        lt_inputs["predictions_provenance"] = sha256_file(prov_path)
    lt_inputs["label_policy"] = sha256_file(label_policy)
    lt_inputs["selection_policy"] = sha256_file(selection_policy)
    lt_inputs["preprocessing_config"] = sha256_file(preprocessing_config)
    register_run_manifest(
        RunManifest(
            run_id=_run_id("locked_test"),
            experiment_id="phase_10_final_locked_test",
            phase="10",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=lt_inputs,
            policy_versions_and_hashes={
                "label_policy_sha256": permit.label_policy_sha256,
                "selection_policy_sha256": permit.selection_policy_sha256,
            },
            split_fold_protocol="locked_test_one_shot_report_only",
            target_order=list(DEFAULT_TARGETS),
            preprocessing_config={"preprocessing_fingerprint": res["permit"]["preprocessing_fingerprint"]},
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes={"model_checkpoint_sha256": permit.model_checkpoint_sha256},
            oof_prediction_hashes={"locked_test_predictions.parquet": str(res["predictions_sha256"])},
            output_artifact_hashes=_collect_artifact_hashes(
                output_dir,
                ["locked_test_evaluation.json", "locked_test_model_card.md", "locked_test_predictions.parquet", "locked_test_executed.json"],
            ),
            metrics={
                "full_macro_ap": res["full_and_candidate_overlap_sensitivity"]["full_set"]["macro_average_precision"],
                "candidate_overlap_excluded_macro_ap": res["full_and_candidate_overlap_sensitivity"]["candidate_overlap_excluded_sensitivity"]["macro_average_precision"],
            },
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(
        f"Phase 10 one-shot locked-test evaluation complete: "
        f"full_macro_ap={res['full_and_candidate_overlap_sensitivity']['full_set']['macro_average_precision']}"
    )


@main.command("build-grouping-overlay")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("releases/grouping_overlay_v2_0_0"))
@click.option(
    "--xc-grouping-mode",
    type=click.Choice(["recordist_and_session", "session_iso_only"]),
    default="recordist_and_session",
)
@click.option("--n-folds", type=int, default=5)
@click.option("--seed", type=int, default=202604)
def build_grouping_overlay_cmd(
    release_root: Path,
    output_dir: Path,
    xc_grouping_mode: str,
    n_folds: int,
    seed: int,
) -> None:
    """Build a versioned metadata-only grouping overlay fixing RW stream/burst and XC session/recordist leakage."""
    from biocase_training.data.grouping_overlay import write_grouping_overlay_release

    reader = DatasetV1Reader(release_root)
    manifest = write_grouping_overlay_release(
        reader,
        output_dir,
        xc_grouping_mode=xc_grouping_mode,
        n_folds=n_folds,
        seed=seed,
    )
    click.echo(
        f"Grouping overlay v{manifest['grouping_overlay_version']} written to {output_dir}: "
        f"{manifest['unique_v1_split_groups']} v1 groups -> {manifest['unique_overlay_groups']} overlay groups "
        f"(manifest_sha256={manifest['overlay_manifest_sha256'][:16]}...)."
    )


@main.command("run-confounding-audit")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training/v2_1_0_xc_primary"))
@click.option("--overlay-dir", type=click.Path(path_type=Path), default=None)
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
@click.option("--bootstrap-replicates", type=int, default=300)
@click.option("--seed", type=int, default=202604)
def run_confounding_audit_cmd(
    release_root: Path,
    policy_dir: Path,
    overlay_dir: Path,
    output_dir: Path,
    bootstrap_replicates: int,
    seed: int,
) -> None:
    """Run the full reproducible confounding, leakage, and XC-primary shortcut audit (dev pool only)."""
    output_dir = output_dir if output_dir is not None else _training_report_root(policy_dir) / "confounding_audit"
    from biocase_training.shortcuts.confounding_audit import run_full_confounding_audit

    assert_output_outside_release(output_dir, release_root)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml")
    overlay_dir = resolve_effective_overlay_dir(overlay_dir, cvp, command_name="run-confounding-audit")
    reader = DatasetV1Reader(release_root)
    payload = run_full_confounding_audit(
        reader,
        policy_dir=policy_dir,
        overlay_dir=overlay_dir,
        output_dir=output_dir,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    click.echo(
        f"Confounding audit v{payload['audit_version']} complete: "
        f"output={output_dir / 'confounding_audit_full.json'} "
        f"(locked_test_labels_accessed={payload['locked_test_labels_accessed']})."
    )
