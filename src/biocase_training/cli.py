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
from biocase_training.evaluation.locked_test import run_one_shot_locked_test_evaluation
from biocase_training.evaluation.metrics import FinalLockedTestPermit, LockedTestGuardError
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
    load_exposure_policy,
    load_selection_policy,
    load_training_label_policy,
)
from biocase_training.models.birdnet.adapter import load_local_birdnet_v3_adapter
from biocase_training.models.interfaces import ModelContractError
from biocase_training.models.perch.adapter import load_local_perch_v2_adapter
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.registry.run_registry import (
    RunManifest,
    atomic_write_json,
    atomic_write_text,
    inspect_runtime,
    is_placeholder_provenance_value,
    register_run_manifest,
    sha256_file,
    validate_dataset_provenance,
)
from biocase_training.release.reader import DatasetV1Reader, assert_output_outside_release
from biocase_training.shortcuts.baselines import (
    build_phase_1_5_data_adequacy_report,
    run_shortcut_ablation_suite,
)
from biocase_training.training.encoder_benchmark import run_frozen_encoder_benchmark
from biocase_training.training.mil_runner import (
    AugmentationConfig,
    BagTensorSample,
    MILTrainConfig,
    run_mil_cross_validation,
    run_multi_seed_mil_cv,
)
from biocase_training.training.teacher_pipeline import (
    attach_aligned_teacher_targets_to_student_bags,
    compare_direct_vs_distilled_student,
    generate_fitted_teacher_oof_from_folds,
    generate_nested_teacher_oof_for_distillation,
    package_and_audit_oof_teacher_predictions,
    select_research_teacher,
    verify_nested_teacher_oof_artifact,
    verify_teacher_freeze_artifact,
    verify_teacher_oof_artifact,
)
from biocase_training.training.trainer import require_gate_or_raise, verify_phase_1_5_readiness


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
) -> tuple[list[BagTensorSample], pd.DataFrame, dict]:
    """Load real canonical audio bags & fingerprinted spectrograms strictly honoring no-padding & policy masks."""
    ewi = reader.read_table("policy/evaluation_window_index.parquet")
    allowed_roles = set(getattr(label_policy, "allowed_development_roles")) - {"locked_test", "excluded"}
    bags, bag_stats = build_recording_bags(
        ewi,
        window_length_s=window_length_s,
        fixed_window_count=fixed_window_count,
        seed=seed,
        teacher_view=False,
        allowed_roles=allowed_roles,
        sampling_strategy="uniform_stratified",
    )
    masked = derive_training_masks(manifest_df, label_policy, held_out_fold=None, role_filter="eval_only")  # type: ignore[arg-type]
    mask_reason_counts = {
        str(k): int(v) for k, v in masked["training_mask_reason"].value_counts().sort_index().items()
    }
    by_iid = {str(k): g for k, g in masked.groupby("instance_id", sort=False)}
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

    for bag in bags:
        sub = by_iid.get(bag.instance_id)
        if sub is None:
            dropped_missing_manifest += 1
            continue
        first = sub.iloc[0]
        rel_p = str(first.get(sr_col) or "")
        a_sha = str(first.get(sha_col) or "")
        if not rel_p:
            dropped_missing_audio += 1
            continue
        y = np.full(len(DEFAULT_TARGETS), np.nan, dtype=np.float32)
        m = np.zeros(len(DEFAULT_TARGETS), dtype=np.float32)
        w = np.ones(len(DEFAULT_TARGETS), dtype=np.float32)
        for c, tid in enumerate(DEFAULT_TARGETS):
            tr = sub[sub["target_id"] == tid]
            if tr.empty:
                continue
            r = tr.iloc[0]
            if float(r["training_loss_mask"]) > 0.0:
                y[c] = float(r["training_y"])
                m[c] = 1.0
                w[c] = float(r["training_target_weight"])
                if y[c] == 1.0:
                    retained_pos_rows += 1
                elif y[c] == 0.0:
                    retained_neg_rows += 1
        if m.sum() == 0:
            dropped_all_masked += 1
            continue
        win_sig = compute_window_signature(bag.window_ids, bag.start_s, bag.end_s)
        cached = cache.get(
            bag.instance_id,
            a_sha,
            "raw_wave",
            f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
            window_signature=win_sig,
        )
        raw_win_arr: np.ndarray | None = None
        if cached is None or load_raw_waveforms:
            wave, sr = load_canonical_audio(reader.release_root, rel_p, expected_sr_hz=sample_rate_hz, expected_sha256=a_sha or None)
            segs = [wave[int(round(s_s * sr)) : int(round(e_s * sr))] for s_s, e_s in zip(bag.start_s, bag.end_s)]
            if load_raw_waveforms:
                raw_win_arr = np.stack(segs, axis=0)
            if cached is None:
                cached = np.stack([extract_features(seg, feature_cfg) for seg in segs], axis=0)
                cache.put(
                    bag.instance_id,
                    a_sha,
                    "raw_wave",
                    f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
                    cached,
                    window_signature=win_sig,
                    extra_meta={
                        "window_ids": [str(w_id) for w_id in bag.window_ids],
                        "starts_s": [float(s_s) for s_s in bag.start_s],
                        "ends_s": [float(e_s) for e_s in bag.end_s],
                    },
                )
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
                raw_windows=raw_win_arr,
                sample_rate_hz=int(sample_rate_hz) if load_raw_waveforms else None,
                feature_cfg_for_aug=feature_cfg if load_raw_waveforms else None,
            )
        )
    report = {
        "total_bags_from_index": int(len(bags)),
        "bag_build_stats": bag_stats,
        "dropped_missing_from_manifest": int(dropped_missing_manifest),
        "dropped_missing_audio_path": int(dropped_missing_audio),
        "dropped_all_targets_masked": int(dropped_all_masked),
        "retained_instances": int(len(samples)),
        "retained_positive_rows": int(retained_pos_rows),
        "retained_clean_negative_rows": int(retained_neg_rows),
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
        "# BioCASE Model Training — Phase 0 Release Preflight",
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/release_preflight"))
def audit_policies_cmd(policy_dir: Path, output_dir: Path) -> None:
    """Phase 2: Validate all training governance policies and list unset owner decisions."""
    summary, md = build_policy_decision_report(policy_dir)
    atomic_write_json(output_dir / "policy_decision_audit.json", summary)
    atomic_write_text(output_dir / "policy_decision_audit.md", md)
    click.echo(f"Policy audit complete: all_required_approved={summary['all_required_approved']}")


@main.command("phase-1-5-audit")
@click.option("--release-root", type=click.Path(path_type=Path), required=True)
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/data_adequacy"))
@click.option("--run-shortcut-baselines", is_flag=True, default=False)
@click.option("--bootstrap-replicates", type=int, default=500)
def phase_1_5_audit_cmd(
    release_root: Path,
    policy_dir: Path,
    output_dir: Path,
    run_shortcut_baselines: bool,
    bootstrap_replicates: int,
) -> None:
    """Phase 1.5: Generate data-adequacy, fold-support, Perch 5s, bandwidth & shortcut-ablation report."""
    assert_output_outside_release(output_dir, release_root)
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    manifest_df = build_recording_target_manifest(reader)
    pol_summary, _ = build_policy_decision_report(
        policy_dir,
        expected_release_id=info.run_id,
        expected_schema_version=info.schema_version,
    )
    approved_lp = bool(pol_summary["policies"].get("training_label_policy", {}).get("owner_approved", False))
    all_ok = bool(pol_summary.get("all_required_approved", False))
    unresolved_cnt = sum(len(v.get("unresolved", [])) for v in pol_summary.get("policies", {}).values()) + len(
        pol_summary.get("cross_policy_issues", [])
    )
    policy_hashes = {
        str(k): str(v["sha256"])
        for k, v in pol_summary.get("policies", {}).items()
        if isinstance(v, dict) and v.get("sha256")
    }

    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=False)

    ablation_sums = None
    meta_sum = None
    ltas_sum = None
    if run_shortcut_baselines:
        sf_df = reader.read_table("facts/shortcut_features.parquet")
        sc_dir = output_dir.parent / "shortcut_baselines"
        sc_dir.mkdir(parents=True, exist_ok=True)
        oofs, ablation_sums = run_shortcut_ablation_suite(
            manifest_df,
            sf_df,
            bootstrap_replicates=bootstrap_replicates,
        )
        for name, odf in oofs.items():
            if not odf.empty:
                odf.to_parquet(sc_dir / f"{name}_oof.parquet", index=False)
        meta_sum = ablation_sums.get("metadata_plus_duration")
        ltas_sum = ablation_sums.get("low_activity_ltas")
        atomic_write_json(sc_dir / "shortcut_baselines_summary.json", ablation_sums)

    payload, md = build_phase_1_5_data_adequacy_report(
        reader,
        manifest_df,
        meta_baseline_summary=meta_sum,
        ltas_baseline_summary=ltas_sum,
        approved_label_policy=approved_lp,
        all_required_policies_approved=all_ok,
        policy_unresolved_count=unresolved_cnt,
        min_pos_groups_per_fold=cvp.minimum_positive_groups_per_target_fold,
        min_neg_groups_per_fold=cvp.minimum_negative_groups_per_target_fold,
        min_pos_hours_per_fold=cvp.minimum_positive_hours_per_target_fold,
        min_neg_hours_per_fold=cvp.minimum_negative_hours_per_target_fold,
        ablation_summaries=ablation_sums,
        dataset_manifest_sha256=info.manifest_sha256,
        policy_hashes=policy_hashes,
    )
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
        ]
        for rel, digest in _collect_artifact_hashes(sc_dir, sc_req).items():
            p15_out_hashes[f"shortcut_baselines/{rel}"] = digest
    register_run_manifest(
        RunManifest(
            run_id=_run_id("phase1_5"),
            experiment_id="phase_1_5_data_adequacy",
            phase="1.5",
            status="completed",
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            input_manifest_hashes=info.verified_table_checksums,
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=Path("reports/model_training/data_adequacy/phase_1_5_data_adequacy.json"))
@click.option("--config", "cfg_path", type=click.Path(path_type=Path), default=Path("configs/training/baseline_mil.yaml"))
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/benchmarks/crnn_mil"))
@click.option("--window-length-s", type=float, default=1.5)
@click.option("--sample-rate-hz", type=int, default=32000)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--epochs", type=int, default=5)
@click.option("--pooling-mode", type=str, default="mean")
@click.option("--seed", type=int, default=None)
@click.option("--seeds", type=str, default=None, help="Comma-separated seed list overriding YAML `seeds`.")
@click.option("--resume", is_flag=True, default=False)
@click.option("--baseline-oof", type=click.Path(path_type=Path), default=None)
@click.option("--baseline-audit", type=click.Path(path_type=Path), default=None)
@click.pass_context
def train_mil_cmd(
    ctx: click.Context,
    release_root: Path,
    policy_dir: Path,
    phase_1_5_report: Path,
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
) -> None:
    """Phase 4: Supervised task-trained CRNN+MIL cross-validation (fail-closed until policies & Phase 1.5 pass)."""
    assert_output_outside_release(output_dir, release_root)
    # Fail closed on unapproved policies BEFORE touching release data when policies are incomplete
    require_gate_or_raise(policy_dir, "train-mil")
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir, "train-mil", expected_release_id=info.run_id, expected_schema_version=info.schema_version
    )
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    raw_cfg = _load_yaml_dict_optional(cfg_path)
    aug_cfg = _load_augmentation_config(policy_dir, allow_val_sources_default=cvp.allow_validation_role_in_augmentation_pool)

    verify_phase_1_5_readiness(phase_1_5_report, info.manifest_sha256, policy_hashes, cvp)
    manifest_df = build_recording_target_manifest(reader)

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
    )
    atomic_write_json(output_dir / "data_loading_report.json", load_report)
    fold_aug_hashes = _compute_fold_aug_pool_hashes(reader, allow_validation_role_sources=cvp.allow_validation_role_in_augmentation_pool)

    if baseline_oof is not None and not baseline_oof.exists():
        raise FileNotFoundError(f"Specified --baseline-oof file does not exist: {baseline_oof}")
    base_df = pd.read_parquet(baseline_oof) if baseline_oof is not None else None
    base_aud = json.loads(baseline_audit.read_text(encoding="utf-8")) if baseline_audit is not None else None
    pp_cfg = {
        "feature_type": fcfg.feature_type,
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
    base_ch = int(raw_cfg.get("base_channels", 32))
    rnn_h = int(raw_cfg.get("rnn_hidden", 128))
    dropout = float(raw_cfg.get("dropout", 0.25))
    top_k = int(raw_cfg.get("top_k", 2))
    lse_t = float(raw_cfg.get("lse_temperature", 1.0))

    mil_cfg = MILTrainConfig(
        experiment_id=str(raw_cfg.get("experiment_id", "crnn_mil")),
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
    )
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
    if len(seed_list) > 1:
        ckpt_hashes = {
            f"seed_{s}_{k}": v
            for s in seed_list
            for k, v in _collect_fold_best_checkpoint_hashes(output_dir / f"seed_{s}", expected_folds=res["folds"]).items()
        }
        oof_hashes = _collect_artifact_hashes(output_dir, ["oof_predictions.parquet"])
        out_hashes = _collect_artifact_hashes(output_dir, ["cv_summary.json", "multi_seed_summary.json", "data_loading_report.json"])
    else:
        ckpt_hashes = _collect_fold_best_checkpoint_hashes(output_dir, expected_folds=res["folds"])
        oof_hashes = _collect_artifact_hashes(output_dir, ["oof_predictions.parquet", "oof_window_predictions.parquet"])
        out_hashes = _collect_artifact_hashes(output_dir, ["cv_summary.json", "cv_summary.md", "fit_groups_by_fold.json", "data_loading_report.json"])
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=Path("reports/model_training/data_adequacy/phase_1_5_data_adequacy.json"))
@click.option("--model-type", type=click.Choice(["birdnet_v3", "perch_v2"]), required=True)
@click.option("--model-config", type=click.Path(path_type=Path), required=True)
@click.option("--checkpoint-path", type=click.Path(path_type=Path), required=True)
@click.option("--labels-path", type=click.Path(path_type=Path), required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/benchmarks/encoder"))
@click.option("--cache-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/benchmarks/encoder_cache"))
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--pooling-mode", type=str, default="mean")
@click.option("--epochs", type=int, default=5)
@click.option("--bootstrap-replicates", type=int, default=200)
def benchmark_encoders_cmd(
    release_root: Path,
    policy_dir: Path,
    phase_1_5_report: Path,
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
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "benchmark-encoders")
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir, "benchmark-encoders", expected_release_id=info.run_id, expected_schema_version=info.schema_version
    )
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    exp_pol, _ = load_exposure_policy(policy_dir / "exposure_policy.yaml", require_approved=True)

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

    verify_phase_1_5_readiness(phase_1_5_report, info.manifest_sha256, policy_hashes, cvp)
    manifest_df = build_recording_target_manifest(reader)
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
        threshold_method=str(selp.threshold_method or "max_f1"),
    )
    enc_inputs = dict(info.verified_table_checksums)
    enc_inputs["phase_1_5_report"] = sha256_file(phase_1_5_report)
    enc_inputs["model_config"] = sha256_file(model_config)
    enc_inputs["labels_path"] = sha256_file(labels_path)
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--release-root", type=click.Path(path_type=Path), required=True, help="Dataset v1 release root required for manifest provenance.")
@click.option("--candidate-summary", "summaries", type=click.Path(path_type=Path), multiple=True, required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/teacher"))
def select_teacher_cmd(policy_dir: Path, release_root: Path, summaries: tuple[Path, ...], output_dir: Path) -> None:
    """Phase 6: Pre-registered research teacher selection over completed candidate summaries."""
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "select-teacher")
    info = DatasetV1Reader(release_root).preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir, "select-teacher", expected_release_id=info.run_id, expected_schema_version=info.schema_version
    )
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)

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
        candidates.append(cand)
        candidate_sources.append(
            {
                "experiment_id": str(cand.get("experiment_id") or cand.get("model_name") or "unknown"),
                "path": s_key,
                "sha256": s_sha,
                "dataset_release_id": c_rel,
                "dataset_manifest_sha256": c_sha,
                "dataset_schema_version": c_sch,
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--oof-windows", type=click.Path(path_type=Path), default=None, help="Existing OOF window parquet to package & audit.")
@click.option("--fold-checkpoints-dir", type=click.Path(path_type=Path), default=None, help="Generate fitted-head OOF from fold_*/checkpoints/best_model.pt.")
@click.option("--nested", is_flag=True, default=False, help="Generate strictly nested outer/inner teacher OOF predictions for Phase 8 distillation.")
@click.option("--config", "cfg_path", type=click.Path(path_type=Path), default=None, help="Optional YAML config for --nested teacher training.")
@click.option("--fit-groups", type=click.Path(path_type=Path), default=None, help="Optional fit_groups_by_fold.json to cross-check (required only in --oof-windows mode).")
@click.option("--teacher-checkpoint-sha256", type=str, required=True)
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
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/teacher/oof"))
def generate_oof_cmd(
    release_root: Path,
    policy_dir: Path,
    oof_windows: Path | None,
    fold_checkpoints_dir: Path | None,
    nested: bool,
    cfg_path: Path | None,
    fit_groups: Path | None,
    teacher_checkpoint_sha256: str,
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
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "generate-oof")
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
        policy_dir, "generate-oof", expected_release_id=info.run_id, expected_schema_version=info.schema_version
    )
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    oof_protocol = str(cvp.protocol or "frozen_stage6_folds")
    sa_df = reader.read_table("policy/split_assignments.parquet")
    manifest_df = build_recording_target_manifest(reader)
    status_lut = manifest_df[["instance_id", "formal_use_status"]].drop_duplicates(subset=["instance_id"])
    sa_with_status = sa_df.merge(status_lut, on="instance_id", how="left")
    fg_map = None
    if fit_groups is not None:
        raw_fg = json.loads(fit_groups.read_text(encoding="utf-8"))
        fg_map = {int(k): set(v) for k, v in raw_fg.items()}

    oof_base_inputs = dict(info.verified_table_checksums)
    if fit_groups is not None:
        oof_base_inputs[f"fit_groups/{fit_groups.name}"] = sha256_file(fit_groups)

    if nested:
        lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
        raw_cfg = _load_yaml_dict_optional(cfg_path)
        aug_cfg = _load_augmentation_config(policy_dir, allow_val_sources_default=cvp.allow_validation_role_in_augmentation_pool)
        if model_family == "dscnn_student":
            fcfg = _build_feature_config_from_dict(dict(raw_cfg.get("feature_config") or {}), "ei_mfe", sample_rate_hz, 40, 7500.0)
            factory = lambda: build_dscnn_student(n_mels=fcfg.n_mels, width=int(raw_cfg.get("width", 48)), num_blocks=int(raw_cfg.get("num_blocks", 3)), pooling_mode=pooling_mode)  # noqa: E731
        else:
            fcfg = _build_feature_config_from_dict(dict(raw_cfg.get("feature_config") or {}), "log_mel", sample_rate_hz, 64, 14000.0)
            factory = lambda: build_task_trained_crnn_mil(n_mels=fcfg.n_mels, base_channels=int(raw_cfg.get("base_channels", 32)), rnn_hidden=int(raw_cfg.get("rnn_hidden", 128)), pooling_mode=pooling_mode)  # noqa: E731
        samples, _, load_report = _load_bag_samples_from_release(
            reader, manifest_df, lp, window_length_s, fcfg.sample_rate_hz, fixed_window_count, fcfg, output_dir / "feature_cache",
            seed=seed, load_raw_waveforms=aug_cfg.has_waveform_transforms,
        )
        atomic_write_json(output_dir / "data_loading_report.json", load_report)
        pp_cfg = {"feature_type": fcfg.feature_type, "sample_rate_hz": fcfg.sample_rate_hz, "n_mels": fcfg.n_mels, "window_length_s": window_length_s, "fixed_window_count": fixed_window_count, "fingerprint": fcfg.fingerprint()}
        base_cfg = MILTrainConfig(
            experiment_id=str(raw_cfg.get("experiment_id", f"nested_teacher_{model_family}")),
            model_family=model_family,
            pooling_mode=pooling_mode,
            epochs=int(raw_cfg.get("epochs", epochs)),
            batch_size_bags=int(raw_cfg.get("batch_size_bags", batch_size)),
            learning_rate=float(raw_cfg.get("learning_rate", learning_rate)),
            seed=int(raw_cfg.get("seed", seed)),
            augmentation_config=aug_cfg,
            spec_augment_train_only=aug_cfg.spec_augment_enabled,
            balancing_strategy=str(lp.balancing_strategy or "none"),
            dataset_release_id=info.run_id,
            dataset_manifest_sha256=info.manifest_sha256,
            dataset_schema_version=info.schema_version,
            split_fold_protocol=oof_protocol,
            policy_versions_and_hashes=dict(policy_hashes),
            preprocessing_config=pp_cfg,
        )
        res = generate_nested_teacher_oof_for_distillation(
            samples=samples,
            model_factory=factory,
            base_cfg=base_cfg,
            teacher_checkpoint_sha256=teacher_checkpoint_sha256,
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
            reader, manifest_df, lp, window_length_s, sample_rate_hz, fixed_window_count, fcfg, output_dir / "feature_cache"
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
@click.option("--student-config", type=click.Path(path_type=Path), default=Path("configs/training/student.yaml"))
@click.option("--distillation-config", type=click.Path(path_type=Path), default=Path("configs/training/distillation.yaml"))
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=Path("reports/model_training/data_adequacy/phase_1_5_data_adequacy.json"))
@click.option("--teacher-freeze", type=click.Path(path_type=Path), default=Path("reports/model_training/teacher/teacher_freeze.json"), help="Required Phase 6 teacher_freeze.json proving a qualified teacher was selected.")
@click.option("--teacher-oof", type=click.Path(path_type=Path), required=True, help="Nested OOF teacher predictions parquet (from `generate-oof --nested`).")
@click.option("--teacher-oof-audit", type=click.Path(path_type=Path), default=None, help="Path to nested_oof_teacher_audit.json (defaults to <teacher-oof dir>/nested_oof_teacher_audit.json).")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/distillation"))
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
    student_config: Path,
    distillation_config: Path,
    phase_1_5_report: Path,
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
    assert_output_outside_release(output_dir, release_root)
    require_gate_or_raise(policy_dir, "train-student")
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    policy_hashes = require_gate_or_raise(
        policy_dir, "train-student", expected_release_id=info.run_id, expected_schema_version=info.schema_version
    )
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    verify_phase_1_5_readiness(phase_1_5_report, info.manifest_sha256, policy_hashes, cvp)

    # Require a selected, frozen Phase 6 teacher matching this release & selection policy
    verify_teacher_freeze_artifact(
        teacher_freeze,
        expected_release_id=info.run_id,
        expected_manifest_sha256=info.manifest_sha256,
        expected_schema_version=info.schema_version,
        expected_selection_policy_sha256=sel_sha,
    )

    stu_cfg_raw = _load_yaml_dict_optional(student_config)
    dist_cfg_raw = _load_yaml_dict_optional(distillation_config)
    aug_cfg = _load_augmentation_config(policy_dir, allow_val_sources_default=cvp.allow_validation_role_in_augmentation_pool)

    eff_sr = int(sample_rate_hz) if _cli_overrode(ctx, "sample_rate_hz") else int(stu_cfg_raw.get("sample_rate_hz", sample_rate_hz))
    eff_wl = float(window_length_s) if _cli_overrode(ctx, "window_length_s") else float(stu_cfg_raw.get("window_length_s", window_length_s))
    eff_fwc = int(fixed_window_count) if _cli_overrode(ctx, "fixed_window_count") else int(stu_cfg_raw.get("fixed_window_count", fixed_window_count))
    eff_epochs = int(epochs) if _cli_overrode(ctx, "epochs") else int(stu_cfg_raw.get("epochs", epochs))
    eff_kd_w = float(kd_weight) if _cli_overrode(ctx, "kd_weight") else float(dist_cfg_raw.get("kd_weight", kd_weight))
    eff_kd_t = float(kd_temperature) if _cli_overrode(ctx, "kd_temperature") else float(dist_cfg_raw.get("temperature", kd_temperature))
    eff_min_cov = float(min_distill_coverage) if _cli_overrode(ctx, "min_distill_coverage") else float(dist_cfg_raw.get("min_coverage_fraction", min_distill_coverage))
    align_method = str(dist_cfg_raw.get("alignment_method", "overlap_weighted_mean"))
    min_ov = float(dist_cfg_raw.get("min_overlap_fraction", 0.5))
    seed_list = _resolve_seeds(stu_cfg_raw, seed, seeds)

    manifest_df = build_recording_target_manifest(reader)
    sa_df = reader.read_table("policy/split_assignments.parquet")
    status_lut = manifest_df[["instance_id", "formal_use_status"]].drop_duplicates(subset=["instance_id"])
    sa_with_status = sa_df.merge(status_lut, on="instance_id", how="left")
    audit_path = teacher_oof_audit if teacher_oof_audit is not None else teacher_oof.parent / "nested_oof_teacher_audit.json"
    nested_oof, _ = verify_nested_teacher_oof_artifact(
        nested_oof_path=teacher_oof,
        audit_report_path=audit_path,
        split_assignments_df=sa_with_status,
        expected_dataset_manifest_sha256=info.manifest_sha256,
        expected_dataset_release_id=info.run_id,
        expected_dataset_schema_version=info.schema_version,
    )
    fcfg = FeatureConfig(
        feature_type=str(stu_cfg_raw.get("feature_type", "ei_mfe")),
        sample_rate_hz=eff_sr,
        n_mels=int(stu_cfg_raw.get("n_mels", 40)),
        f_max_hz=min(7500.0, eff_sr / 2.0 - 200.0),
    )
    base_samples, win_df, load_report = _load_bag_samples_from_release(
        reader, manifest_df, lp, eff_wl, eff_sr, eff_fwc, fcfg, output_dir / "feature_cache",
        seed=seed_list[0], load_raw_waveforms=aug_cfg.has_waveform_transforms,
    )
    atomic_write_json(output_dir / "data_loading_report.json", load_report)
    fold_aug_hashes = _compute_fold_aug_pool_hashes(reader, allow_validation_role_sources=cvp.allow_validation_role_in_augmentation_pool)

    # Build fold-isolated nested distillation training sets (outer fold f never enters its own teacher!)
    outer_folds = sorted({int(b.development_fold) for b in base_samples if int(b.development_fold) >= 0})
    train_override_by_fold: dict[int, list[BagTensorSample]] = {}
    align_stats_by_fold: dict[str, dict] = {}
    for f in outer_folds:
        tr_base = [b for b in base_samples if int(b.development_fold) != f]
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
        "n_mels": fcfg.n_mels,
        "window_length_s": eff_wl,
        "fixed_window_count": eff_fwc,
        "fingerprint": fcfg.fingerprint(),
    }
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
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/deployment"))
def export_student_cmd(student_config: Path, checkpoint: Path, release_root: Path, mode: str, output_dir: Path) -> None:
    """Phase 9: Hardware-gated ESP32 TFLite INT8 export or clearly labeled host-only dynamic INT8 proxy."""
    import torch

    assert_output_outside_release(output_dir, release_root)
    raw = yaml.safe_load(student_config.read_text(encoding="utf-8"))
    spec = HardwareDecisionSpec(**raw.get("hardware_decision", {}))
    spec.validate()
    state_dict, ck_prov = _extract_checkpoint_state_and_provenance(checkpoint)
    info = DatasetV1Reader(release_root).preflight(verify_all_audio_checksums=False)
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

    model = build_dscnn_student(
        n_mels=int(raw.get("n_mels", 40)),
        width=int(raw.get("width", 48)),
        num_blocks=int(raw.get("num_blocks", 3)),
        pooling_mode=str(raw.get("pooling_mode", "mean")),
        dropout=float(raw.get("dropout", 0.15)),
    )
    model.load_state_dict(state_dict)
    sample_x = torch.randn(1, 1, int(raw.get("n_mels", 40)), 64)
    if mode == "esp32":
        rep = export_esp32_tflite_int8(model, sample_x, spec, output_dir)
        click.echo(f"Phase 9 ESP32 export complete: {rep}")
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
@click.option("--policy-dir", type=click.Path(path_type=Path), default=None, help="Optional policy directory to enforce full cross-policy approval gate.")
@click.option("--label-policy", type=click.Path(path_type=Path), default=Path("configs/training/training_label_policy.yaml"))
@click.option("--selection-policy", type=click.Path(path_type=Path), default=Path("configs/training/selection_policy.yaml"))
@click.option("--preprocessing-config", type=click.Path(path_type=Path), required=True, help="Actual YAML/JSON preprocessing config artifact used to compute the fingerprint.")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/final_locked_test"))
def eval_locked_test_cmd(
    release_root: Path,
    permit_file: Path,
    predictions: Path | None,
    predictions_provenance: Path | None,
    infer_from_checkpoint: bool,
    model_family: str,
    checkpoint: Path,
    policy_dir: Path | None,
    label_policy: Path,
    selection_policy: Path,
    preprocessing_config: Path,
    output_dir: Path,
) -> None:
    """Phase 10: One-shot pre-registered report-only locked-test evaluation (atomic, non-overridable release lock)."""
    assert_output_outside_release(output_dir, release_root)
    if bool(predictions) == bool(infer_from_checkpoint):
        raise click.UsageError("Supply exactly one of `--infer-from-checkpoint` or `--predictions` (with `--predictions-provenance`).")
    if not permit_file.exists():
        raise click.ClickException(f"Locked-test permit file missing: {permit_file}")
    permit = FinalLockedTestPermit(**json.loads(permit_file.read_text(encoding="utf-8")))
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    preds_df = pd.read_parquet(predictions) if predictions is not None else None
    prov_path = (
        predictions_provenance
        if predictions_provenance is not None
        else (predictions.with_suffix(predictions.suffix + ".provenance.json") if predictions is not None else None)
    )

    def _infer_locked_test() -> pd.DataFrame:
        import torch

        state_dict, _ = _extract_checkpoint_state_and_provenance(checkpoint)
        pp_raw = _load_yaml_dict_optional(preprocessing_config)
        fcfg = _build_feature_config_from_dict(pp_raw, "ei_mfe" if model_family == "dscnn_student" else "log_mel", int(pp_raw.get("sample_rate_hz", 16000)), int(pp_raw.get("n_mels", 40)), 7500.0)
        wl = float(pp_raw.get("window_length_s", 1.5))
        fwc = int(pp_raw.get("fixed_window_count", 2))
        if model_family == "dscnn_student":
            model = build_dscnn_student(
                n_mels=fcfg.n_mels,
                width=int(pp_raw.get("width", 48)),
                num_blocks=int(pp_raw.get("num_blocks", 3)),
                pooling_mode=str(pp_raw.get("pooling_mode", "mean")),
                dropout=float(pp_raw.get("dropout", 0.15)),
            )
        else:
            model = build_task_trained_crnn_mil(
                n_mels=fcfg.n_mels,
                base_channels=int(pp_raw.get("base_channels", 32)),
                rnn_hidden=int(pp_raw.get("rnn_hidden", 128)),
                pooling_mode=str(pp_raw.get("pooling_mode", "mean")),
                dropout=float(pp_raw.get("dropout", 0.25)),
            )
        model.load_state_dict(state_dict)
        model.eval()
        ewi = reader.read_table("policy/evaluation_window_index.parquet")
        mf_lt = build_recording_target_manifest(reader)
        bags, _ = build_recording_bags(ewi, window_length_s=wl, fixed_window_count=fwc, seed=202604, teacher_view=False, allowed_roles={"locked_test"}, sampling_strategy="uniform_stratified")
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
                if not rel_p:
                    continue
                wave, sr = load_canonical_audio(reader.release_root, rel_p, expected_sr_hz=fcfg.sample_rate_hz, expected_sha256=a_sha or None)
                specs = [extract_features(wave[int(round(s_s * sr)) : int(round(e_s * sr))], fcfg) for s_s, e_s in zip(bag.start_s, bag.end_s)]
                x = torch.tensor(np.stack(specs, axis=0), dtype=torch.float32).unsqueeze(0)
                logits, _ = model(x)
                probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
                for c, tid in enumerate(DEFAULT_TARGETS):
                    rows.append({"instance_id": bag.instance_id, "target_id": tid, "prob": float(probs[c])})
        return pd.DataFrame(rows)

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
        manifest_loader=lambda: build_recording_target_manifest(reader),
        cross_split_candidates_loader=lambda: reader.read_table("facts/cross_split_candidates.parquet"),
        dataset_release_id=info.run_id,
        dataset_schema_version=info.schema_version,
        policy_dir=policy_dir,
        checkpoint_inference_fn=_infer_locked_test if infer_from_checkpoint else None,
        predictions_file_path=predictions,
        predictions_provenance_path=prov_path,
        require_approved_policies=True,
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
