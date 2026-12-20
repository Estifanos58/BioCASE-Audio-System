"""Command-line interface for the BioCASE downstream model-training pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import click
import pandas as pd

from biocase_training.augmentation.fold_pool import build_fold_augmentation_pool
from biocase_training.cohorts.exposure import exposure_matrix_as_records
from biocase_training.data.manifests import (
    build_fold_manifest,
    build_recording_target_manifest,
    compute_negative_duration_budget,
    reconcile_manifest_counts,
    summarize_cross_target_candidates,
)
from biocase_training.labels.policy import build_policy_decision_report
from biocase_training.registry.run_registry import (
    RunManifest,
    atomic_write_json,
    atomic_write_text,
    inspect_runtime,
    register_run_manifest,
)
from biocase_training.release.reader import DatasetV1Reader, assert_output_outside_release
from biocase_training.shortcuts.baselines import (
    DEFAULT_LOW_ACT_LTAS_COLS,
    DEFAULT_META_CAT_COLS,
    DEFAULT_META_NUM_COLS,
    build_phase_1_5_data_adequacy_report,
    run_task_matched_shortcut_baseline,
)
from biocase_training.training.trainer import require_gate_or_raise


def _run_id(prefix: str) -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


@click.group()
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
        "verified_audio_checksums": info.verified_audio_checksums,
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
        f"- **Canonical Audio Checksums Verified:** `{info.verified_audio_checksums}`",
        f"- **Kaggle Runtime Detected:** `{rt['is_kaggle']}` | **GPU Available:** `{rt['gpu']['available']}`",
        "",
    ]
    atomic_write_text(output_dir / "preflight_report.md", "\n".join(md))
    click.echo(f"Phase 0 preflight passed: {info.dataset_version} ({len(info.verified_table_checksums)} tables verified).")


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
    reg_dir = output_dir / "registry"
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
            target_order=["red_billed_quelea", "village_weaver", "common_bulbul"],
            label_mask_semantics={"unknown_is_not_negative": True, "cross_target_negatives_enabled": False},
            fold_augmentation_pool_hashes={str(x["fold"]): x["fold_augmentation_pool"]["pool_manifest_sha256"] for x in fold_summaries},
            runtime_environment=inspect_runtime(output_dir),
            metrics={"unique_instances": reconcile["unique_instances"], "union_formal_clean_neg_hours": neg_budget.union_unique_hours_formal},
        ),
        registry_dir=reg_dir,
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
@click.option("--bootstrap-replicates", type=int, default=1000)
def phase_1_5_audit_cmd(
    release_root: Path,
    policy_dir: Path,
    output_dir: Path,
    run_shortcut_baselines: bool,
    bootstrap_replicates: int,
) -> None:
    """Phase 1.5: Generate data-adequacy, fold-support, Perch 5s, bandwidth & shortcut-baseline report."""
    assert_output_outside_release(output_dir, release_root)
    reader = DatasetV1Reader(release_root)
    reader.preflight(verify_all_audio_checksums=False)
    manifest_df = build_recording_target_manifest(reader)
    pol_summary, _ = build_policy_decision_report(policy_dir)
    approved_lp = bool(pol_summary["policies"].get("training_label_policy", {}).get("owner_approved", False))

    meta_sum = None
    ltas_sum = None
    if run_shortcut_baselines:
        sf_df = reader.read_table("facts/shortcut_features.parquet")
        sc_dir = output_dir.parent / "shortcut_baselines"
        meta_oof, meta_sum = run_task_matched_shortcut_baseline(
            manifest_df,
            sf_df,
            baseline_name="metadata_plus_duration",
            cat_cols=DEFAULT_META_CAT_COLS,
            num_cols=DEFAULT_META_NUM_COLS,
            bootstrap_replicates=bootstrap_replicates,
        )
        ltas_oof, ltas_sum = run_task_matched_shortcut_baseline(
            manifest_df,
            sf_df,
            baseline_name="low_activity_ltas",
            cat_cols=[],
            num_cols=DEFAULT_LOW_ACT_LTAS_COLS,
            bootstrap_replicates=bootstrap_replicates,
        )
        sc_dir.mkdir(parents=True, exist_ok=True)
        if not meta_oof.empty:
            meta_oof.to_parquet(sc_dir / "metadata_plus_duration_oof.parquet", index=False)
        if not ltas_oof.empty:
            ltas_oof.to_parquet(sc_dir / "low_activity_ltas_oof.parquet", index=False)
        atomic_write_json(sc_dir / "shortcut_baselines_summary.json", {"metadata_plus_duration": meta_sum, "low_activity_ltas": ltas_sum})

    payload, md = build_phase_1_5_data_adequacy_report(
        reader,
        manifest_df,
        meta_baseline_summary=meta_sum,
        ltas_baseline_summary=ltas_sum,
        approved_label_policy=approved_lp,
    )
    atomic_write_json(output_dir / "phase_1_5_data_adequacy.json", payload)
    atomic_write_text(output_dir / "phase_1_5_data_adequacy.md", md)
    click.echo(f"Phase 1.5 report written: gate_status={payload['gate_status']}")


@main.command("train-mil")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
def train_mil_cmd(policy_dir: Path) -> None:
    """Phase 4: Supervised MIL training (fail-closed until owner policies are approved)."""
    require_gate_or_raise(policy_dir, "train-mil")
    raise click.ClickException("Phase 4 execution requires a Kaggle/GPU config run invocation after Phase 1.5 sign-off.")


@main.command("benchmark-encoders")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
def benchmark_encoders_cmd(policy_dir: Path) -> None:
    """Phase 5: Pretrained encoder benchmark (fail-closed until policies & pinned checkpoints are verified)."""
    require_gate_or_raise(policy_dir, "benchmark-encoders")
    raise click.ClickException("Phase 5 requires pinned official BirdNET+ V3.0.1 / Perch v2 checkpoint SHA-256 & license.")


@main.command("select-teacher")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
def select_teacher_cmd(policy_dir: Path) -> None:
    """Phase 6: Research teacher selection (fail-closed until policies & Phase 5 benchmarks complete)."""
    require_gate_or_raise(policy_dir, "select-teacher")
    raise click.ClickException("Phase 6 requires completed Phase 4/5 OOF predictions and approved shortcut margin.")


@main.command("generate-oof")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
def generate_oof_cmd(policy_dir: Path) -> None:
    """Phase 7: Out-of-fold teacher prediction generation (fail-closed)."""
    require_gate_or_raise(policy_dir, "generate-oof")
    raise click.ClickException("Phase 7 requires a frozen Phase 6 research teacher.")


@main.command("train-student")
@click.option("--policy-dir", type=click.Path(path_type=Path), default=Path("configs/training"))
def train_student_cmd(policy_dir: Path) -> None:
    """Phase 8: Direct vs distilled deployment student training (fail-closed)."""
    require_gate_or_raise(policy_dir, "train-student")
    raise click.ClickException("Phase 8 requires approved Phase 7 OOF teacher targets and hardware/policy sign-off.")


@main.command("eval-locked-test")
@click.option("--permit-file", type=click.Path(path_type=Path), required=True)
def eval_locked_test_cmd(permit_file: Path) -> None:
    """Phase 10: One-shot pre-registered report-only locked-test evaluation (fail-closed)."""
    from biocase_training.evaluation.metrics import FinalLockedTestPermit

    if not permit_file.exists():
        raise click.ClickException(f"Locked-test permit file missing: {permit_file}")
    raw = json.loads(permit_file.read_text(encoding="utf-8"))
    permit = FinalLockedTestPermit(**raw)
    permit.validate()
    raise click.ClickException("Locked-test permit validated; supply frozen checkpoint runner before one-shot execution.")
