"""Guarded, local-only v2.1 Phase 4 execution after the authorization PR merges.

A separately produced, trusted full-preflight summary is required because the
standard full preflight opens locked audio. This runner never performs that step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from audit_v210_phase4_readiness import CONFIG, MANIFEST, OVERLAY, RELEASE, digest
from biocase_training.registry.run_registry import get_training_code_fingerprint
from biocase_training.shortcuts.suite import load_suite
from biocase_training.training.trainer import verify_all_training_gates, verify_phase_1_5_readiness
from biocase_training.labels.policy import load_development_cv_policy

REPORT = Path("reports/model_training/v2_1_0")
PHASE = "phase_4_task_trained"
BASELINE = Path("configs/training/baseline_mil.yaml")
AUGMENTATION = Path("configs/training/augmentation.yaml")
BASELINE_SHA = "1bf4ca3e9c77d371ee7aeae61b5dc1f58696b11577029317de17273802e8fe2a"
AUGMENTATION_SHA = "7296488baff665ee0d1d7d4da2f52588267c9541515a66316d8643f429a8ffa1"


def config_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_experiment_config():
    if config_digest(BASELINE) != BASELINE_SHA or config_digest(AUGMENTATION) != AUGMENTATION_SHA:
        raise ValueError("Approved baseline or augmentation configuration changed.")


def check_resources(readiness):
    env = readiness["environment"]
    if env["ram_available_bytes"] < readiness["estimated_minimum_loaded_array_bytes"]:
        raise ValueError("Available RAM is below the estimated minimum loaded feature and waveform arrays.")
    if env["output_disk_free_bytes"] < readiness["estimated_feature_array_bytes"]:
        raise ValueError("Free disk is below the estimated uncompressed feature cache size.")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_source(revision):
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Supply the exact 40-character merged main commit.")
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != revision or git("rev-parse", "origin/main") != revision:
        raise ValueError("Execution requires a clean checkout of the exact merged origin/main commit.")


def check_preflight(path, expected_sha, root):
    if not expected_sha or digest(path) != expected_sha:
        raise ValueError("Full preflight summary SHA-256 mismatch.")
    report = json.loads(path.read_text(encoding="utf8"))
    manifest = root / "release/release_manifest.json"
    if digest(manifest) != MANIFEST:
        raise ValueError("Release manifest mismatch.")
    entries = json.loads(manifest.read_text(encoding="utf8"))["artifacts_sha256"]
    audio = sum(name.startswith("canonical_audio/") for name in entries)
    if not (report.get("overall_passed") is True and report.get("all_checksums_verified") is True
            and report.get("dataset_run_id") == RELEASE and report.get("schema_version") == "1.4"
            and report.get("dataset_manifest_sha256") == MANIFEST
            and report.get("artifact_count") == len(entries)
            and report.get("verified_audio_checksums") == audio
            and report.get("verified_non_audio_checksums") == len(entries) - audio):
        raise ValueError("A complete, matching full-release preflight is required.")
    return report


def check_package():
    check_experiment_config()
    inventory = json.loads((REPORT / "package_inventory.json").read_text(encoding="utf8"))
    for name, expected in inventory["artifacts_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Promoted artifact mismatch: {name}")
    policies = verify_all_training_gates(CONFIG, RELEASE, "1.4", phase=PHASE)
    suite = REPORT / "shortcut_baselines/within_xc_shortcut_suite.json"
    cv, _ = load_development_cv_policy(CONFIG / "development_cv_policy.yaml")
    load_suite(suite, {"dataset_release_id": RELEASE, "dataset_manifest_sha256": MANIFEST,
                      "dataset_schema_version": "1.4", "policy_versions_and_hashes": policies,
                      "grouping_overlay_version": "2.1.0", "overlay_manifest_sha256": cv.overlay_manifest_sha256})
    return policies, cv


def invoke_cli(args):
    # The stock reader hashes all release files. Restrict all CLI table reads
    # to development rows, including the training and policy-audit paths.
    from biocase_training import cli
    from biocase_training.release.development_reader import DevelopmentAuditReader
    original = cli.DatasetV1Reader
    original_augmentation = cli._load_augmentation_config
    if args[0] == "train-mil":
        check_experiment_config()
    cli.DatasetV1Reader = DevelopmentAuditReader
    if args[0] == "train-mil":
        # v2.1 has no per-policy augmentation file. Bind the existing approved
        # global configuration explicitly so SpecAugment and waveform transforms run.
        cli._load_augmentation_config = lambda _policy_dir, allow_val_sources_default=False: original_augmentation(
            AUGMENTATION.parent, allow_val_sources_default)
    try:
        cli.main(args=[str(x) for x in args], standalone_mode=False)
    finally:
        cli.DatasetV1Reader = original
        cli._load_augmentation_config = original_augmentation


def execute(root, output, revision, preflight, preflight_sha):
    if any(k.startswith(("KAGGLE_", "COLAB_")) for k in os.environ):
        raise ValueError("Cloud execution and source-audio transfer are not authorized.")
    check_source(revision)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents or output.exists():
        raise ValueError("Use a new output directory outside the release.")
    check_preflight(preflight, preflight_sha, root)
    policies, cv = check_package()
    output.mkdir(parents=True)
    from audit_v210_phase4_readiness import audit
    readiness = audit(root, output / "readiness", False)
    if readiness["environment"]["local_only"] is not True or readiness["development_audio_failures"]:
        raise ValueError("Readiness audit failed.")
    check_resources(readiness)
    (output / "execution_provenance.json").write_text(json.dumps({
        "source_git_commit": revision, "code_fingerprint": get_training_code_fingerprint(),
        "preflight_summary_sha256": preflight_sha, "policy_hashes": policies,
        "overlay_manifest_sha256": cv.overlay_manifest_sha256, "dataset_manifest_sha256": MANIFEST,
        "baseline_sha256_normalized_lf": BASELINE_SHA, "augmentation_sha256_normalized_lf": AUGMENTATION_SHA,
        "source_audio_transferred": False, "locked_test_access": False,
    }, indent=2), encoding="utf8")
    phase = output / "phase_1_5/data_adequacy"
    invoke_cli(["phase-1-5-audit", "--release-root", root, "--policy-dir", CONFIG,
                "--overlay-dir", OVERLAY, "--output-dir", phase, "--run-shortcut-baselines",
                "--bootstrap-replicates", "1000"])
    report = phase / "phase_1_5_data_adequacy.json"
    data = verify_phase_1_5_readiness(report, MANIFEST, policies, cv,
                                      expected_overlay_manifest_sha256=cv.overlay_manifest_sha256,
                                      expected_grouping_overlay_version="2.1.0")
    if not (data.get("phase_4_ready") is True and data.get("training_authorized") is True
            and not data.get("within_xc_support_failures") and not data.get("support_failures")):
        raise ValueError("Fresh Phase 1.5 did not authorize readiness.")
    invoke_cli(["train-mil", "--release-root", root, "--policy-dir", CONFIG, "--overlay-dir", OVERLAY,
                "--phase-1-5-report", report, "--config", "configs/training/baseline_mil.yaml",
                "--baseline-suite", phase.parent / "shortcut_baselines/within_xc_shortcut_suite.json",
                "--output-dir", output / "phase_4/crnn_mil"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--full-preflight-summary", type=Path, required=True)
    parser.add_argument("--full-preflight-sha256", required=True)
    parser.add_argument("--execute", action="store_true", help="Run Phase 1.5 and Phase 4 after all gates pass")
    args = parser.parse_args()
    if not args.execute:
        parser.error("Execution requires --execute. No training was started.")
    execute(args.release_root, args.output_dir, args.source_commit,
            args.full_preflight_summary, args.full_preflight_sha256)


if __name__ == "__main__":
    main()
