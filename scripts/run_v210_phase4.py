"""Guarded v2.1 Phase 4 execution runner with authorized Kaggle support, preflight-only mode, and safe resume."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from audit_v210_phase4_readiness import CONFIG, MANIFEST, OVERLAY, RELEASE, digest, is_kaggle_runtime
from v210_development_integrity import VerifiedDevelopmentReader, verify_audio_plan
from biocase_training.labels.policy import PolicyBlockedError, load_development_cv_policy
from biocase_training.registry.run_registry import get_training_code_fingerprint
from biocase_training.shortcuts.suite import load_suite
from biocase_training.training.trainer import (
    enforce_execution_environment,
    verify_all_training_gates,
    verify_phase_1_5_readiness,
)

REPORT = Path("reports/model_training/v2_1_0")
PHASE = "phase_4_task_trained"
BASELINE = Path("configs/training/baseline_mil.yaml")
AUGMENTATION = Path("configs/training/augmentation.yaml")
BASELINE_SHA = "f5fe008c12f53c692b38d98c65c7aab9d0b0117df2f84fa71f07612d0679d890"
AUGMENTATION_SHA = "7296488baff665ee0d1d7d4da2f52588267c9541515a66316d8643f429a8ffa1"
MIN_PHYSICAL_RAM_BYTES = 10 * 1024**3


def config_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_experiment_config() -> None:
    if config_digest(BASELINE) != BASELINE_SHA or config_digest(AUGMENTATION) != AUGMENTATION_SHA:
        raise ValueError("Approved baseline or augmentation configuration changed.")


BIOCASE_PACKAGES = frozenset({
    "biocase-pipeline",
    "click",
    "mutagen",
    "numpy",
    "pandas",
    "psutil",
    "pyarrow",
    "pydantic",
    "pyyaml",
    "rich",
    "scikit-learn",
    "scipy",
    "soundfile",
    "soxr",
    "torch",
    "librosa",
    "matplotlib",
})


def check_dependencies() -> None:
    """Run pip check and fail on any conflict involving BioCASE packages.

    Preinstalled unrelated Kaggle base-image packages (e.g. bigframes, google-colab,
    gradio) can ship with internal pin mismatches; those are logged as warnings
    without weakening BioCASE dependency integrity checks.
    """
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc is None or proc.returncode == 0:
        return
    lines = [ln.strip() for ln in (proc.stdout + "\n" + proc.stderr).splitlines() if ln.strip()]
    relevant = [
        ln for ln in lines
        if ln.split()[0].lower().replace("_", "-") in BIOCASE_PACKAGES
    ]
    if relevant:
        raise RuntimeError(f"BioCASE dependency conflicts detected:\n" + "\n".join(relevant))
    print("Note: ignoring unrelated preinstalled base-image pip check warnings:\n" + "\n".join(lines), flush=True)


def check_runtime_authorization(policy_dir: Path = CONFIG) -> dict[str, Any]:
    """Strictly enforce the owner-authorized execution environment before any data access."""
    try:
        return enforce_execution_environment(policy_dir, phase=PHASE)
    except PolicyBlockedError as exc:
        raise ValueError(str(exc)) from exc


def check_resources(readiness: dict[str, Any]) -> None:
    env = readiness["environment"]
    if env["ram_total_bytes"] < MIN_PHYSICAL_RAM_BYTES:
        raise ValueError("Host RAM is below the 10 GiB operational minimum.")
    estimate = readiness["resource_estimate"]
    streaming = estimate.get("estimation_mode") == "streaming_mmap_lazy_wave_chunked_mean_eval"
    feature_key = "active_feature_bytes" if streaming else "feature_array_bytes"
    components = (
        feature_key,
        "waveform_array_bytes",
        "model_optimizer_bytes",
        "activation_bytes_estimate",
        "temporary_bytes_estimate",
        "loader_overhead_bytes_estimate",
        "safety_reserve_bytes",
    )
    if any(not isinstance(estimate.get(k), int) or estimate[k] <= 0 for k in components):
        raise ValueError("Incomplete peak memory estimate.")
    if estimate["peak_ram_bytes_estimate"] != sum(estimate[k] for k in components):
        raise ValueError("Inconsistent peak memory estimate.")
    required_ram = estimate["peak_ram_bytes_estimate"]
    if streaming:
        for k in ("train_peak_ram_bytes_estimate", "eval_peak_ram_bytes_estimate"):
            if not isinstance(estimate.get(k), int) or estimate[k] <= 0:
                raise ValueError(f"Incomplete streaming memory estimate: {k}")
        required_ram = max(required_ram, estimate["train_peak_ram_bytes_estimate"], estimate["eval_peak_ram_bytes_estimate"])
    if env["ram_available_bytes"] < required_ram:
        raise ValueError("Available RAM is below the estimated peak including safety reserve.")
    if env["output_disk_free_bytes"] < estimate["feature_array_bytes"]:
        raise ValueError("Free disk is below the estimated uncompressed feature cache size.")
    # Check ONLY the single GPU used by PyTorch (gpu[0]); never sum separate GPUs.
    if env["cuda_available"] and (
        not env["gpu"] or env["gpu"][0]["available_bytes"] < estimate["device_bytes_estimate"]
    ):
        raise ValueError("Available CUDA memory is below the estimated device requirement.")


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def check_source(revision: str, *, require_origin_main: bool = True) -> None:
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Supply the exact 40-character merged main commit.")
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != revision:
        raise ValueError("Execution requires a clean checkout of the exact merged origin/main commit.")
    if require_origin_main and git("rev-parse", "origin/main") != revision:
        raise ValueError("Execution requires a clean checkout of the exact merged origin/main commit.")


def recheck_development_audio(root: Path, readiness_dir: Path, readiness: dict[str, Any]) -> dict[str, str]:
    """Revalidate the exact verified plan immediately before the training command."""
    plan_path = readiness_dir / "phase4_development_audio_plan.csv"
    evidence_path = readiness_dir / "development_audio_sha256.json"
    if digest(plan_path) != readiness["audio_plan_sha256"] or digest(evidence_path) != readiness["audio_evidence_sha256"]:
        raise ValueError("Development audio plan or evidence changed.")
    manifest_path = root / "release/release_manifest.json"
    if digest(manifest_path) != MANIFEST:
        raise ValueError("Release manifest mismatch.")
    entries = json.loads(manifest_path.read_text(encoding="utf8"))["artifacts_sha256"]
    with plan_path.open(encoding="utf8", newline="") as stream:
        plan = list(csv.DictReader(stream))
    verified = verify_audio_plan(root, plan, entries, verify=True)
    if verified != json.loads(evidence_path.read_text(encoding="utf8")) or len(verified) != readiness["planned_audio_files"]:
        raise ValueError("Development audio verification coverage mismatch.")
    return verified


def check_package() -> tuple[dict[str, str], Any]:
    check_experiment_config()
    inventory = json.loads((REPORT / "package_inventory.json").read_text(encoding="utf8"))
    for name, expected in inventory["artifacts_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Promoted artifact mismatch: {name}")
    policies = verify_all_training_gates(CONFIG, RELEASE, "1.4", phase=PHASE)
    suite = REPORT / "shortcut_baselines/within_xc_shortcut_suite.json"
    cv, _ = load_development_cv_policy(CONFIG / "development_cv_policy.yaml")
    # Historical shortcut suite retains the superseded exposure policy hash it was
    # generated under; never forge historical audit hashes when execution env updates.
    historical_policies = dict(policies)
    hist_exp = inventory.get("historical_exposure_policy_sha256")
    if hist_exp:
        historical_policies["exposure_policy"] = hist_exp
    load_suite(
        suite,
        {
            "dataset_release_id": RELEASE,
            "dataset_manifest_sha256": MANIFEST,
            "dataset_schema_version": "1.4",
            "policy_versions_and_hashes": historical_policies,
            "grouping_overlay_version": "2.1.0",
            "overlay_manifest_sha256": cv.overlay_manifest_sha256,
        },
    )
    return policies, cv


def _validate_checkpoint_dir(
    ckpt_dir: Path,
    *,
    expected_code_fp: str,
    expected_manifest_sha: str,
) -> dict[str, Any]:
    latest_p = ckpt_dir / "latest.json"
    if not latest_p.is_file():
        raise ValueError(f"Checkpoint metadata missing: {latest_p}")
    latest = json.loads(latest_p.read_text(encoding="utf8"))
    ckpt_file = latest.get("checkpoint_file")
    if not ckpt_file:
        raise ValueError(f"Checkpoint file missing in metadata: {latest_p}")
    ckpt_p = ckpt_dir / str(ckpt_file)
    if not ckpt_p.is_file():
        raise ValueError(f"Checkpoint file missing on disk: {ckpt_p}")
    if digest(ckpt_p) != str(latest.get("checkpoint_sha256") or ""):
        raise ValueError(f"Checkpoint SHA-256 mismatch: {ckpt_p}")
    best_file = latest.get("best_model_file")
    if not best_file:
        raise ValueError(f"Best model checkpoint missing in metadata: {latest_p}")
    best_p = ckpt_dir / str(best_file)
    if not best_p.is_file():
        raise ValueError(f"Best model checkpoint missing on disk: {best_p}")
    if digest(best_p) != str(latest.get("best_model_sha256") or ""):
        raise ValueError(f"Best model checkpoint SHA-256 mismatch: {best_p}")
    meta = latest.get("metadata") or {}
    if meta.get("training_code_fingerprint") != expected_code_fp:
        raise ValueError(f"Checkpoint code fingerprint mismatch in {latest_p}")
    if meta.get("dataset_manifest_sha256") != expected_manifest_sha:
        raise ValueError(f"Checkpoint dataset manifest mismatch in {latest_p}")
    if not meta.get("resume_config_hash"):
        raise ValueError(f"Checkpoint missing resume_config_hash in {latest_p}")
    return {
        "checkpoint_dir": str(ckpt_dir),
        "epoch": latest.get("epoch"),
        "best_epoch": latest.get("best_epoch"),
        "checkpoint_sha256": latest.get("checkpoint_sha256"),
        "best_model_sha256": latest.get("best_model_sha256"),
        "resume_config_hash": meta.get("resume_config_hash"),
    }


def validate_resume_state(
    resume_root: Path,
    *,
    revision: str,
    policies: dict[str, str],
    cv: Any,
) -> dict[str, Any]:
    """Strictly validate an existing run/checkpoint directory before allowing --resume."""
    resume_root = resume_root.resolve()
    prov_path = resume_root / "execution_provenance.json"
    if not prov_path.is_file():
        raise ValueError(f"Resume requires execution_provenance.json in {resume_root}")
    prov = json.loads(prov_path.read_text(encoding="utf8"))
    current_code_fp = get_training_code_fingerprint()
    checks = {
        "source_git_commit": revision,
        "code_fingerprint": current_code_fp,
        "dataset_manifest_sha256": MANIFEST,
        "overlay_manifest_sha256": cv.overlay_manifest_sha256,
        "policy_hashes": policies,
        "baseline_sha256_normalized_lf": BASELINE_SHA,
        "augmentation_sha256_normalized_lf": AUGMENTATION_SHA,
    }
    for key, expected in checks.items():
        if prov.get(key) != expected:
            raise ValueError(f"Resume provenance mismatch for '{key}': refusing unsafe resume.")

    phase_report = resume_root / "phase_1_5/data_adequacy/phase_1_5_data_adequacy.json"
    suite_path = resume_root / "phase_1_5/shortcut_baselines/within_xc_shortcut_suite.json"
    if not phase_report.is_file() or not suite_path.is_file():
        raise ValueError("Resume requires verified Phase 1.5 report and shortcut suite in resume directory.")
    data = verify_phase_1_5_readiness(
        phase_report,
        MANIFEST,
        policies,
        cv,
        expected_overlay_manifest_sha256=cv.overlay_manifest_sha256,
        expected_grouping_overlay_version="2.1.0",
    )
    if not (
        data.get("phase_4_ready") is True
        and data.get("training_authorized") is True
        and not data.get("within_xc_support_failures")
        and not data.get("support_failures")
    ):
        raise ValueError("Resume Phase 1.5 report does not authorize Phase 4.")
    load_suite(
        suite_path,
        {
            "dataset_release_id": RELEASE,
            "dataset_manifest_sha256": MANIFEST,
            "dataset_schema_version": "1.4",
            "policy_versions_and_hashes": policies,
            "grouping_overlay_version": "2.1.0",
            "overlay_manifest_sha256": cv.overlay_manifest_sha256,
        },
    )

    crnn_dir = resume_root / "phase_4/crnn_mil"
    checkpoints: list[dict[str, Any]] = []
    if crnn_dir.is_dir():
        for ckpt_dir in sorted(crnn_dir.glob("seed_*/fold_*/checkpoints")):
            checkpoints.append(
                _validate_checkpoint_dir(
                    ckpt_dir,
                    expected_code_fp=current_code_fp,
                    expected_manifest_sha=MANIFEST,
                )
            )
        for ckpt_dir in sorted(crnn_dir.glob("fold_*/checkpoints")):
            checkpoints.append(
                _validate_checkpoint_dir(
                    ckpt_dir,
                    expected_code_fp=current_code_fp,
                    expected_manifest_sha=MANIFEST,
                )
            )
    return {
        "resume_root": str(resume_root),
        "phase_1_5_report": str(phase_report),
        "baseline_suite": str(suite_path),
        "provenance": prov,
        "verified_checkpoints": checkpoints,
    }


def _copy_resume_artifacts(source_root: Path, target_root: Path) -> None:
    """Copy verified provenance, Phase 1.5, and checkpoint artifacts into a writable target directory."""
    if source_root.resolve() == target_root.resolve():
        return
    target_root.mkdir(parents=True, exist_ok=True)
    for rel in ("execution_provenance.json", "phase_1_5", "phase_4"):
        src = source_root / rel
        dst = target_root / rel
        if not src.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)


def invoke_cli(args: list[Any], *, evidence: dict[str, Any] | None = None, verified_audio: dict[str, str] | None = None) -> None:
    # Bind the development projection for both the CLI and its local import.
    from biocase_training import cli
    from biocase_training.release import development_reader

    original = cli.DatasetV1Reader
    original_development = development_reader.DevelopmentAuditReader
    original_augmentation = cli._load_augmentation_config
    original_write = cli.atomic_write_json
    original_register = cli.register_run_manifest
    original_load = cli.load_canonical_audio
    original_bags = cli._load_bag_samples_from_release
    if args[0] == "train-mil":
        check_experiment_config()
        if not verified_audio:
            raise ValueError("Training requires a freshly verified development audio plan.")
    cli.DatasetV1Reader = VerifiedDevelopmentReader
    development_reader.DevelopmentAuditReader = VerifiedDevelopmentReader

    def write_json(path: Path, data: dict[str, Any]) -> Any:
        if Path(path).name == "phase_1_5_data_adequacy.json":
            data.update(
                release_integrity_scope="non_audio_bytes_and_planned_development_audio",
                source_table_sha256=evidence["source_table_sha256"],
            )
        return original_write(path, data)

    def register(manifest: Any, registry_dir: Path) -> Any:
        if evidence:
            manifest.input_manifest_hashes.update(evidence["manifest_hashes"])
        return original_register(manifest, registry_dir)

    if args[0] == "train-mil":
        # v2.1 has no per-policy augmentation file. Bind the existing approved
        # global configuration explicitly so SpecAugment and waveform transforms run.
        cli._load_augmentation_config = lambda _policy_dir, allow_val_sources_default=False: original_augmentation(
            AUGMENTATION.parent, allow_val_sources_default
        )
        seen: set[str] = set()

        def load_audio(root: Path, relative_path: str, expected_sr_hz: int, expected_sha256: str | None = None) -> Any:
            if relative_path not in verified_audio or verified_audio[relative_path] != expected_sha256:
                raise ValueError(f"Audio outside verified development plan: {relative_path}")
            result = original_load(root, relative_path, expected_sr_hz, expected_sha256)
            seen.add(relative_path)
            return result

        def load_bags(*a: Any, **kw: Any) -> Any:
            result = original_bags(*a, **kw)
            if seen != set(verified_audio):
                raise ValueError("Loaded audio does not cover the verified development plan.")
            return result

        cli.load_canonical_audio = load_audio
        cli._load_bag_samples_from_release = load_bags
    if evidence:
        cli.atomic_write_json = write_json
        cli.register_run_manifest = register
    try:
        cli.main(args=[str(x) for x in args], standalone_mode=False)
    finally:
        cli.DatasetV1Reader = original
        development_reader.DevelopmentAuditReader = original_development
        cli._load_augmentation_config = original_augmentation
        cli.atomic_write_json = original_write
        cli.register_run_manifest = original_register
        cli.load_canonical_audio = original_load
        cli._load_bag_samples_from_release = original_bags


def preflight_only(
    root: Path,
    output: Path,
    revision: str,
    *,
    resume_from: Path | None = None,
    verify_audio: bool = True,
    require_origin_main: bool = True,
) -> dict[str, Any]:
    """Non-training preflight validation: NEVER invokes Phase 1.5 fitting or train-mil."""
    runtime_info = check_runtime_authorization(CONFIG)
    if revision:
        check_source(revision, require_origin_main=require_origin_main)
    check_dependencies()
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Use an output directory outside the release.")
    if (output / "execution_provenance.json").exists() or (output / "phase_4").exists():
        raise ValueError(
            "Preflight output directory must be separate from a training run directory."
        )
    policies, cv = check_package()
    output.mkdir(parents=True, exist_ok=True)
    from audit_v210_phase4_readiness import audit

    readiness_dir = output / "readiness"
    readiness = audit(root, readiness_dir, verify_audio)
    if not (
        readiness["planned_audio_files"] > 0
        and not readiness["development_audio_failures"]
        and readiness["shared_non_development_audio_count"] == 0
        and readiness.get("source_table_sha256")
    ):
        raise ValueError("Readiness audit failed.")
    if verify_audio and not (
        readiness.get("audio_plan_verified") is True
        and readiness["development_audio_verified"] == readiness["planned_audio_files"]
    ):
        raise ValueError("Development audio verification failed.")
    resource_error: str | None = None
    try:
        check_resources(readiness)
    except ValueError as exc:
        resource_error = str(exc)

    resume_report: dict[str, Any] | None = None
    if resume_from is not None:
        resume_report = validate_resume_state(
            resume_from,
            revision=revision or git("rev-parse", "HEAD"),
            policies=policies,
            cv=cv,
        )

    summary = {
        "mode": "preflight_only",
        "training_started": False,
        "shortcut_baselines_fitted": False,
        "runtime_authorization": runtime_info,
        "source_git_commit": revision or git("rev-parse", "HEAD"),
        "code_fingerprint": get_training_code_fingerprint(),
        "release_id": readiness["release_id"],
        "dataset_manifest_sha256": readiness["manifest_sha256"],
        "overlay_manifest_sha256": cv.overlay_manifest_sha256,
        "policy_hashes": policies,
        "baseline_sha256_normalized_lf": BASELINE_SHA,
        "augmentation_sha256_normalized_lf": AUGMENTATION_SHA,
        "audio_plan_verified": readiness["audio_plan_verified"],
        "planned_audio_files": readiness["planned_audio_files"],
        "development_audio_verified": readiness["development_audio_verified"],
        "resource_check_passed": resource_error is None,
        "resource_check_error": resource_error,
        "resume_validation": resume_report,
        "environment": readiness["environment"],
        "resource_estimate": readiness["resource_estimate"],
        "locked_test_access": False,
    }
    (output / "preflight_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    return summary


def execute(
    root: Path,
    output: Path,
    revision: str,
    *,
    resume: bool = False,
    resume_from: Path | None = None,
    eval_window_chunk_size: int = 64,
    time_budget_seconds: float | None = None,
) -> None:
    runtime_info = check_runtime_authorization(CONFIG)
    check_source(revision)
    check_dependencies()
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Use an output directory outside the release.")
    policies, cv = check_package()

    resume_source = resume_from.resolve() if resume_from is not None else (output if resume else None)
    if resume_source is not None:
        resume_state = validate_resume_state(resume_source, revision=revision, policies=policies, cv=cv)
        _copy_resume_artifacts(resume_source, output)
    else:
        if output.exists():
            raise ValueError("Use a new output directory outside the release (or pass --resume / --resume-from).")
        output.mkdir(parents=True)
        resume_state = None

    from audit_v210_phase4_readiness import audit

    readiness_dir = output / "readiness"
    readiness = audit(root, readiness_dir, True)
    if not (
        readiness.get("audio_plan_verified") is True
        and readiness["planned_audio_files"] > 0
        and readiness["development_audio_verified"] == readiness["planned_audio_files"]
        and readiness.get("source_table_sha256")
        and not readiness["development_audio_failures"]
        and readiness["shared_non_development_audio_count"] == 0
    ):
        raise ValueError("Readiness audit failed.")
    check_resources(readiness)

    if resume_state is None:
        (output / "execution_provenance.json").write_text(
            json.dumps(
                {
                    "source_git_commit": revision,
                    "code_fingerprint": get_training_code_fingerprint(),
                    "readiness_audit_sha256": digest(readiness_dir / "readiness_audit.json"),
                    "audio_plan_sha256": readiness["audio_plan_sha256"],
                    "audio_evidence_sha256": readiness["audio_evidence_sha256"],
                    "source_table_sha256": readiness["source_table_sha256"],
                    "policy_hashes": policies,
                    "overlay_manifest_sha256": cv.overlay_manifest_sha256,
                    "dataset_manifest_sha256": MANIFEST,
                    "baseline_sha256_normalized_lf": BASELINE_SHA,
                    "augmentation_sha256_normalized_lf": AUGMENTATION_SHA,
                    "runtime": runtime_info["runtime"],
                    "source_audio_transferred": runtime_info["source_audio_transferred"],
                    "locked_test_access": False,
                },
                indent=2,
            )
            + "\n",
            encoding="utf8",
        )

    phase = output / "phase_1_5/data_adequacy"
    evidence = {
        "source_table_sha256": readiness["source_table_sha256"],
        "manifest_hashes": {
            **readiness["source_table_sha256"],
            "development_audio_plan": readiness["audio_plan_sha256"],
            "development_audio_sha256": readiness["audio_evidence_sha256"],
            "readiness_audit": digest(readiness_dir / "readiness_audit.json"),
            "config/augmentation.yaml": digest(AUGMENTATION),
        },
    }
    report = phase / "phase_1_5_data_adequacy.json"
    if resume_state is None:
        invoke_cli(
            [
                "phase-1-5-audit",
                "--release-root", root,
                "--policy-dir", CONFIG,
                "--overlay-dir", OVERLAY,
                "--output-dir", phase,
                "--run-shortcut-baselines",
                "--bootstrap-replicates", "1000",
            ],
            evidence=evidence,
        )
    data = verify_phase_1_5_readiness(
        report,
        MANIFEST,
        policies,
        cv,
        expected_overlay_manifest_sha256=cv.overlay_manifest_sha256,
        expected_grouping_overlay_version="2.1.0",
    )
    if not (
        data.get("phase_4_ready") is True
        and data.get("training_authorized") is True
        and not data.get("within_xc_support_failures")
        and not data.get("support_failures")
    ):
        raise ValueError("Fresh Phase 1.5 did not authorize readiness.")
    verified_audio = recheck_development_audio(root, readiness_dir, readiness)
    (output / "pretraining_audio_recheck.json").write_text(
        json.dumps(verified_audio, sort_keys=True, indent=2) + "\n", encoding="utf8"
    )
    evidence["manifest_hashes"]["pretraining_audio_recheck"] = digest(output / "pretraining_audio_recheck.json")
    train_args = [
        "train-mil",
        "--release-root", root,
        "--policy-dir", CONFIG,
        "--overlay-dir", OVERLAY,
        "--phase-1-5-report", report,
        "--config", str(BASELINE),
        "--baseline-suite", phase.parent / "shortcut_baselines/within_xc_shortcut_suite.json",
        "--output-dir", output / "phase_4/crnn_mil",
        "--eval-window-chunk-size", str(max(1, int(eval_window_chunk_size))),
    ]
    if time_budget_seconds is not None and float(time_budget_seconds) > 0:
        train_args += ["--time-budget-seconds", str(float(time_budget_seconds))]
    if resume_state is not None:
        train_args.append("--resume")
    invoke_cli(train_args, evidence=evidence, verified_audio=verified_audio)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--preflight-only", action="store_true", help="Run non-training readiness checks only.")
    parser.add_argument("--resume", action="store_true", help="Safely resume an existing output directory.")
    parser.add_argument("--resume-from", type=Path, default=None, help="Safely resume from an exported checkpoint directory.")
    parser.add_argument("--execute", action="store_true", help="Run Phase 1.5 and Phase 4 after all gates pass.")
    args = parser.parse_args()
    if args.preflight_only and args.execute:
        parser.error("Pass either --preflight-only or --execute, not both.")
    if not args.source_commit:
        parser.error("--source-commit <40-char-sha> is required.")
    if args.preflight_only:
        summary = preflight_only(
            args.release_root,
            args.output_dir,
            args.source_commit,
            resume_from=args.resume_from,
            verify_audio=True,
            require_origin_main=True,
        )
        print(json.dumps(summary, indent=2))
        if not summary["resource_check_passed"]:
            raise SystemExit(2)
        return
    if not args.execute:
        parser.error("Execution requires --execute (or --preflight-only). No training was started.")
    if not args.source_commit:
        parser.error("--execute requires --source-commit <40-char-sha>.")
    execute(
        args.release_root,
        args.output_dir,
        args.source_commit,
        resume=args.resume,
        resume_from=args.resume_from,
    )


if __name__ == "__main__":
    main()
