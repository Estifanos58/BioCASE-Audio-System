"""Command-line interface for the BioCASE downstream model-training pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import click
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
from biocase_training.training.mil_runner import BagTensorSample, MILTrainConfig, run_mil_cross_validation
from biocase_training.training.teacher_pipeline import (
    attach_aligned_teacher_targets_to_student_bags,
    compare_direct_vs_distilled_student,
    generate_fitted_teacher_oof_from_folds,
    package_and_audit_oof_teacher_predictions,
    select_research_teacher,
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
) -> tuple[list[BagTensorSample], pd.DataFrame]:
    """Load real canonical audio bags & fingerprinted spectrograms strictly honoring no-padding & policy masks."""
    ewi = reader.read_table("policy/evaluation_window_index.parquet")
    allowed_roles = set(getattr(label_policy, "allowed_development_roles")) - {"locked_test", "excluded"}
    bags, _ = build_recording_bags(
        ewi,
        window_length_s=window_length_s,
        fixed_window_count=fixed_window_count,
        seed=seed,
        teacher_view=False,
        allowed_roles=allowed_roles,
        sampling_strategy="uniform_stratified",
    )
    masked = derive_training_masks(manifest_df, label_policy, held_out_fold=None, role_filter="eval_only")  # type: ignore[arg-type]
    by_iid = {str(k): g for k, g in masked.groupby("instance_id", sort=False)}
    cache = FingerprintedFeatureCache(cache_dir)
    f_fp = feature_cfg.fingerprint()
    sr_col = "canonical_32k_path" if int(sample_rate_hz) == 32000 else "canonical_16k_path"
    sha_col = "canonical_32k_sha256" if int(sample_rate_hz) == 32000 else "canonical_16k_sha256"

    samples: list[BagTensorSample] = []
    win_records: list[dict] = []
    for bag in bags:
        sub = by_iid.get(bag.instance_id)
        if sub is None:
            continue
        first = sub.iloc[0]
        rel_p = str(first.get(sr_col) or "")
        a_sha = str(first.get(sha_col) or "")
        if not rel_p:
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
        if m.sum() == 0:
            continue
        win_sig = compute_window_signature(bag.window_ids, bag.start_s, bag.end_s)
        cached = cache.get(
            bag.instance_id,
            a_sha,
            "raw_wave",
            f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
            window_signature=win_sig,
        )
        if cached is None:
            wave, sr = load_canonical_audio(reader.release_root, rel_p, expected_sr_hz=sample_rate_hz, expected_sha256=a_sha or None)
            specs = []
            for s_s, e_s in zip(bag.start_s, bag.end_s):
                i0, i1 = int(round(s_s * sr)), int(round(e_s * sr))
                specs.append(extract_features(wave[i0:i1], feature_cfg))
            cached = np.stack(specs, axis=0)
            cache.put(
                bag.instance_id,
                a_sha,
                "raw_wave",
                f"{f_fp}_{bag.window_length_s}_{bag.selected_window_count}",
                cached,
                window_signature=win_sig,
                extra_meta={
                    "window_ids": [str(w) for w in bag.window_ids],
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
            )
        )
    return samples, pd.DataFrame(win_records)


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
    pol_summary, _ = build_policy_decision_report(policy_dir)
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
@click.option("--resume", is_flag=True, default=False)
@click.option("--baseline-oof", type=click.Path(path_type=Path), default=None)
def train_mil_cmd(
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
    resume: bool,
    baseline_oof: Path | None,
) -> None:
    """Phase 4: Supervised task-trained CRNN+MIL cross-validation (fail-closed until policies & Phase 1.5 pass)."""
    assert_output_outside_release(output_dir, release_root)
    policy_hashes = require_gate_or_raise(policy_dir, "train-mil")
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, _ = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    verify_phase_1_5_readiness(phase_1_5_report, info.manifest_sha256, policy_hashes, cvp)
    manifest_df = build_recording_target_manifest(reader)
    fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=sample_rate_hz, f_max_hz=min(14000.0, sample_rate_hz / 2.0 - 500.0))
    samples, _ = _load_bag_samples_from_release(
        reader, manifest_df, lp, window_length_s, sample_rate_hz, fixed_window_count, fcfg, output_dir / "feature_cache"
    )
    if baseline_oof is not None and not baseline_oof.exists():
        raise FileNotFoundError(f"Specified --baseline-oof file does not exist: {baseline_oof}")
    base_df = pd.read_parquet(baseline_oof) if baseline_oof is not None else None
    pp_cfg = {
        "feature_type": fcfg.feature_type,
        "sample_rate_hz": fcfg.sample_rate_hz,
        "n_mels": fcfg.n_mels,
        "window_length_s": window_length_s,
        "fixed_window_count": fixed_window_count,
        "fingerprint": fcfg.fingerprint(),
    }
    mil_cfg = MILTrainConfig(
        experiment_id=str(raw_cfg.get("experiment_id", "crnn_mil")),
        pooling_mode=pooling_mode,
        epochs=epochs,
        seed=int(raw_cfg.get("seed", 202604)),
        spec_augment_train_only=True,
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        split_fold_protocol=str(selp.development_protocol),
        policy_versions_and_hashes=dict(policy_hashes),
        preprocessing_config=pp_cfg,
    )
    res = run_mil_cross_validation(
        samples,
        lambda: build_task_trained_crnn_mil(n_mels=fcfg.n_mels, pooling_mode=pooling_mode),
        mil_cfg,
        output_dir,
        resume=resume,
        baseline_oof_df=base_df,
        practical_delta_macro_ap=selp.shortcut_gate.practical_delta_macro_ap,
    )
    mil_inputs = dict(info.verified_table_checksums)
    mil_inputs["phase_1_5_report"] = sha256_file(phase_1_5_report)
    if cfg_path.exists():
        mil_inputs[f"config/{cfg_path.name}"] = sha256_file(cfg_path)
    if baseline_oof is not None:
        mil_inputs[f"baseline_oof/{baseline_oof.name}"] = sha256_file(baseline_oof)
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
            training_hyperparameters={
                "pooling_mode": pooling_mode,
                "epochs": epochs,
                "seed": mil_cfg.seed,
                "checkpoint_selection_mode": mil_cfg.checkpoint_selection_mode,
                "spec_augment_train_only": mil_cfg.spec_augment_train_only,
            },
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes=_collect_fold_best_checkpoint_hashes(output_dir, expected_folds=res["folds"]),
            oof_prediction_hashes=_collect_artifact_hashes(output_dir, ["oof_predictions.parquet", "oof_window_predictions.parquet"]),
            output_artifact_hashes=_collect_artifact_hashes(output_dir, ["cv_summary.json", "cv_summary.md", "fit_groups_by_fold.json"]),
            metrics={"macro_average_precision": res["macro_average_precision"]},
        ),
        registry_dir=output_dir / "registry",
    )
    click.echo(f"Phase 4 MIL CV completed: macro_ap={res['macro_average_precision']}")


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
    policy_hashes = require_gate_or_raise(policy_dir, "benchmark-encoders")
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)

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

    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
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
    policy_hashes = require_gate_or_raise(policy_dir, "select-teacher")
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    info = DatasetV1Reader(release_root).preflight(verify_all_audio_checksums=False)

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
@click.option("--fit-groups", type=click.Path(path_type=Path), default=None, help="Optional fit_groups_by_fold.json to cross-check (required only in --oof-windows mode).")
@click.option("--teacher-checkpoint-sha256", type=str, required=True)
@click.option("--fitted-head-sha256", type=str, default=None)
@click.option("--zero-shot-native", is_flag=True, default=False)
@click.option("--model-family", type=click.Choice(["crnn_mil", "dscnn_student"]), default="crnn_mil")
@click.option("--window-length-s", type=float, default=1.5)
@click.option("--sample-rate-hz", type=int, default=32000)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--pooling-mode", type=str, default="mean")
@click.option("--batch-size", type=int, default=8)
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/teacher/oof"))
def generate_oof_cmd(
    release_root: Path,
    policy_dir: Path,
    oof_windows: Path | None,
    fold_checkpoints_dir: Path | None,
    fit_groups: Path | None,
    teacher_checkpoint_sha256: str,
    fitted_head_sha256: str | None,
    zero_shot_native: bool,
    model_family: str,
    window_length_s: float,
    sample_rate_hz: int,
    fixed_window_count: int,
    pooling_mode: str,
    batch_size: int,
    output_dir: Path,
) -> None:
    """Phase 7: Generate or audit checksummed out-of-fold teacher predictions (zero-shot kept separate)."""
    assert_output_outside_release(output_dir, release_root)
    policy_hashes = require_gate_or_raise(policy_dir, "generate-oof")
    if bool(oof_windows) == bool(fold_checkpoints_dir):
        raise click.UsageError("Supply exactly one of `--oof-windows` (audit mode) or `--fold-checkpoints-dir` (fitted-head generation mode).")
    if fold_checkpoints_dir is not None and zero_shot_native:
        raise click.UsageError("Cannot combine `--fold-checkpoints-dir` with `--zero-shot-native`; keep zero-shot native predictions separate.")

    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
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

    if fold_checkpoints_dir is not None:
        lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
        if model_family == "dscnn_student":
            fcfg = FeatureConfig(feature_type="ei_mfe", sample_rate_hz=sample_rate_hz, n_mels=40, f_max_hz=min(7500.0, sample_rate_hz / 2.0 - 200.0))
            factory = lambda: build_dscnn_student(n_mels=fcfg.n_mels)  # noqa: E731
        else:
            fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=sample_rate_hz, f_max_hz=min(14000.0, sample_rate_hz / 2.0 - 500.0))
            factory = lambda: build_task_trained_crnn_mil(n_mels=fcfg.n_mels, pooling_mode=pooling_mode)  # noqa: E731
        samples, _ = _load_bag_samples_from_release(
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
@click.option("--phase-1-5-report", type=click.Path(path_type=Path), default=Path("reports/model_training/data_adequacy/phase_1_5_data_adequacy.json"))
@click.option("--teacher-oof", type=click.Path(path_type=Path), required=True)
@click.option("--teacher-oof-audit", type=click.Path(path_type=Path), default=None, help="Path to oof_teacher_audit.json (defaults to <teacher-oof dir>/oof_teacher_audit.json).")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/distillation"))
@click.option("--sample-rate-hz", type=int, default=16000)
@click.option("--window-length-s", type=float, default=1.5)
@click.option("--fixed-window-count", type=int, default=2)
@click.option("--epochs", type=int, default=5)
@click.option("--kd-weight", type=float, default=0.5)
@click.option("--kd-temperature", type=float, default=2.0)
@click.option("--resume", is_flag=True, default=False)
def train_student_cmd(
    release_root: Path,
    policy_dir: Path,
    phase_1_5_report: Path,
    teacher_oof: Path,
    teacher_oof_audit: Path | None,
    output_dir: Path,
    sample_rate_hz: int,
    window_length_s: float,
    fixed_window_count: int,
    epochs: int,
    kd_weight: float,
    kd_temperature: float,
    resume: bool,
) -> None:
    """Phase 8: Controlled direct vs OOF-distilled DS-CNN student comparison (fail-closed)."""
    assert_output_outside_release(output_dir, release_root)
    policy_hashes = require_gate_or_raise(policy_dir, "train-student")
    lp, _ = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    verify_phase_1_5_readiness(phase_1_5_report, info.manifest_sha256, policy_hashes, cvp)
    manifest_df = build_recording_target_manifest(reader)
    sa_df = reader.read_table("policy/split_assignments.parquet")
    status_lut = manifest_df[["instance_id", "formal_use_status"]].drop_duplicates(subset=["instance_id"])
    sa_with_status = sa_df.merge(status_lut, on="instance_id", how="left")
    audit_path = teacher_oof_audit if teacher_oof_audit is not None else teacher_oof.parent / "oof_teacher_audit.json"
    t_oof, _ = verify_teacher_oof_artifact(
        teacher_oof_path=teacher_oof,
        audit_report_path=audit_path,
        split_assignments_df=sa_with_status,
        expected_dataset_manifest_sha256=info.manifest_sha256,
        require_fitted_oof=True,
    )
    fcfg = FeatureConfig(feature_type="ei_mfe", sample_rate_hz=sample_rate_hz, n_mels=40, f_max_hz=min(7500.0, sample_rate_hz / 2.0 - 200.0))
    base_samples, win_df = _load_bag_samples_from_release(
        reader, manifest_df, lp, window_length_s, sample_rate_hz, fixed_window_count, fcfg, output_dir / "feature_cache"
    )
    dist_samples, align_stats = attach_aligned_teacher_targets_to_student_bags(base_samples, win_df, t_oof)
    atomic_write_json(output_dir / "teacher_student_alignment.json", align_stats)
    stu_protocol = str(cvp.protocol or "frozen_stage6_folds")
    stu_pp_cfg = {
        "feature_type": fcfg.feature_type,
        "sample_rate_hz": sample_rate_hz,
        "n_mels": fcfg.n_mels,
        "window_length_s": window_length_s,
        "fixed_window_count": fixed_window_count,
        "fingerprint": fcfg.fingerprint(),
    }
    teacher_oof_sha = sha256_file(teacher_oof)
    base_cfg = MILTrainConfig(
        experiment_id="dscnn_student",
        model_family="dscnn_student",
        epochs=epochs,
        dataset_release_id=info.run_id,
        dataset_manifest_sha256=info.manifest_sha256,
        dataset_schema_version=info.schema_version,
        split_fold_protocol=stu_protocol,
        policy_versions_and_hashes=dict(policy_hashes),
        preprocessing_config=stu_pp_cfg,
        source_teacher_oof_sha256=teacher_oof_sha,
    )
    comp = compare_direct_vs_distilled_student(
        base_samples,
        dist_samples,
        lambda: build_dscnn_student(n_mels=fcfg.n_mels),
        base_cfg,
        output_dir,
        kd_weight=kd_weight,
        kd_temperature=kd_temperature,
        resume=resume,
    )
    stu_inputs = dict(info.verified_table_checksums)
    stu_inputs["phase_1_5_report"] = sha256_file(phase_1_5_report)
    stu_inputs["teacher_oof"] = teacher_oof_sha
    stu_inputs["teacher_oof_audit"] = sha256_file(audit_path)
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
            training_hyperparameters={
                "epochs": epochs,
                "kd_weight": kd_weight,
                "kd_temperature": kd_temperature,
                "checkpoint_selection_mode": base_cfg.checkpoint_selection_mode,
            },
            runtime_environment=inspect_runtime(output_dir),
            checkpoint_hashes={
                **{f"direct_{k}": v for k, v in _collect_fold_best_checkpoint_hashes(output_dir / "direct", expected_folds=comp["folds"]).items()},
                **{f"distilled_{k}": v for k, v in _collect_fold_best_checkpoint_hashes(output_dir / "distilled", expected_folds=comp["folds"]).items()},
            },
            oof_prediction_hashes=_collect_artifact_hashes(
                output_dir,
                [
                    "direct/oof_predictions.parquet",
                    "direct/oof_window_predictions.parquet",
                    "distilled/oof_predictions.parquet",
                    "distilled/oof_window_predictions.parquet",
                ],
            ),
            output_artifact_hashes=_collect_artifact_hashes(
                output_dir,
                [
                    "direct_vs_distilled_comparison.json",
                    "teacher_student_alignment.json",
                    "direct/cv_summary.json",
                    "direct/cv_summary.md",
                    "direct/fit_groups_by_fold.json",
                    "distilled/cv_summary.json",
                    "distilled/cv_summary.md",
                    "distilled/fit_groups_by_fold.json",
                ],
            ),
            metrics={
                "direct_macro_ap": comp["direct_macro_ap"],
                "distilled_macro_ap": comp["distilled_macro_ap"],
                "distillation_statistically_supported": comp["distillation_statistically_supported"],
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

    model = build_dscnn_student(n_mels=int(raw.get("n_mels", 40)), width=int(raw.get("width", 48)), num_blocks=int(raw.get("num_blocks", 3)))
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
@click.option("--predictions", type=click.Path(path_type=Path), required=True)
@click.option("--checkpoint", type=click.Path(path_type=Path), required=True)
@click.option("--label-policy", type=click.Path(path_type=Path), default=Path("configs/training/training_label_policy.yaml"))
@click.option("--selection-policy", type=click.Path(path_type=Path), default=Path("configs/training/selection_policy.yaml"))
@click.option("--preprocessing-config", type=click.Path(path_type=Path), required=True, help="Actual YAML/JSON preprocessing config artifact used to compute the fingerprint.")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("reports/model_training/final_locked_test"))
def eval_locked_test_cmd(
    release_root: Path,
    permit_file: Path,
    predictions: Path,
    checkpoint: Path,
    label_policy: Path,
    selection_policy: Path,
    preprocessing_config: Path,
    output_dir: Path,
) -> None:
    """Phase 10: One-shot pre-registered report-only locked-test evaluation (atomic, non-overridable release lock)."""
    assert_output_outside_release(output_dir, release_root)
    if not permit_file.exists():
        raise click.ClickException(f"Locked-test permit file missing: {permit_file}")
    permit = FinalLockedTestPermit(**json.loads(permit_file.read_text(encoding="utf-8")))
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    preds_df = pd.read_parquet(predictions)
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
    )
    lt_inputs = dict(info.verified_table_checksums)
    lt_inputs["permit_file"] = sha256_file(permit_file)
    lt_inputs["predictions"] = sha256_file(predictions)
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
