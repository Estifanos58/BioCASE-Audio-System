"""Guarded, local-only v2.1 Phase 4 execution after authorization merges."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from audit_v210_phase4_readiness import CONFIG, MANIFEST, OVERLAY, RELEASE, digest
from v210_development_integrity import VerifiedDevelopmentReader, verify_audio_plan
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
MIN_PHYSICAL_RAM_BYTES = 10 * 1024**3


def config_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_experiment_config():
    if config_digest(BASELINE) != BASELINE_SHA or config_digest(AUGMENTATION) != AUGMENTATION_SHA:
        raise ValueError("Approved baseline or augmentation configuration changed.")


def check_resources(readiness):
    env = readiness["environment"]
    if env["ram_total_bytes"] < MIN_PHYSICAL_RAM_BYTES:
        raise ValueError("Host RAM is below the 10 GiB operational minimum.")
    estimate = readiness["resource_estimate"]
    components = ("feature_array_bytes", "waveform_array_bytes", "model_optimizer_bytes",
                  "activation_bytes_estimate", "temporary_bytes_estimate",
                  "loader_overhead_bytes_estimate", "safety_reserve_bytes")
    if any(not isinstance(estimate.get(k), int) or estimate[k] <= 0 for k in components):
        raise ValueError("Incomplete peak memory estimate.")
    if estimate["peak_ram_bytes_estimate"] != sum(estimate[k] for k in components):
        raise ValueError("Inconsistent peak memory estimate.")
    if env["ram_available_bytes"] < estimate["peak_ram_bytes_estimate"]:
        raise ValueError("Available RAM is below the estimated peak including safety reserve.")
    if env["output_disk_free_bytes"] < estimate["feature_array_bytes"]:
        raise ValueError("Free disk is below the estimated uncompressed feature cache size.")
    if env["cuda_available"] and (not env["gpu"] or env["gpu"][0]["available_bytes"] < estimate["device_bytes_estimate"]):
        raise ValueError("Available CUDA memory is below the estimated device requirement.")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_source(revision):
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Supply the exact 40-character merged main commit.")
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != revision or git("rev-parse", "origin/main") != revision:
        raise ValueError("Execution requires a clean checkout of the exact merged origin/main commit.")


def recheck_development_audio(root, readiness_dir, readiness):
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


def invoke_cli(args, *, evidence=None, verified_audio=None):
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

    def write_json(path, data):
        if Path(path).name == "phase_1_5_data_adequacy.json":
            data.update(release_integrity_scope="non_audio_bytes_and_planned_development_audio",
                        source_table_sha256=evidence["source_table_sha256"])
        return original_write(path, data)

    def register(manifest, registry_dir):
        if evidence:
            manifest.input_manifest_hashes.update(evidence["manifest_hashes"])
        return original_register(manifest, registry_dir)

    if args[0] == "train-mil":
        # v2.1 has no per-policy augmentation file. Bind the existing approved
        # global configuration explicitly so SpecAugment and waveform transforms run.
        cli._load_augmentation_config = lambda _policy_dir, allow_val_sources_default=False: original_augmentation(
            AUGMENTATION.parent, allow_val_sources_default)
        seen = set()

        def load_audio(root, relative_path, expected_sr_hz, expected_sha256=None):
            if relative_path not in verified_audio or verified_audio[relative_path] != expected_sha256:
                raise ValueError(f"Audio outside verified development plan: {relative_path}")
            result = original_load(root, relative_path, expected_sr_hz, expected_sha256)
            seen.add(relative_path)
            return result

        def load_bags(*a, **kw):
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


def execute(root, output, revision):
    if any(k.startswith(("KAGGLE_", "COLAB_")) for k in os.environ):
        raise ValueError("Cloud execution and source-audio transfer are not authorized.")
    check_source(revision)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents or output.exists():
        raise ValueError("Use a new output directory outside the release.")
    policies, cv = check_package()
    output.mkdir(parents=True)
    from audit_v210_phase4_readiness import audit
    readiness_dir = output / "readiness"
    readiness = audit(root, readiness_dir, True)
    if not (readiness["environment"]["local_only"] is True
            and readiness.get("audio_plan_verified") is True
            and readiness["planned_audio_files"] > 0
            and readiness["development_audio_verified"] == readiness["planned_audio_files"]
            and readiness.get("source_table_sha256")
            and not readiness["development_audio_failures"]
            and readiness["shared_non_development_audio_count"] == 0):
        raise ValueError("Readiness audit failed.")
    check_resources(readiness)
    (output / "execution_provenance.json").write_text(json.dumps({
        "source_git_commit": revision, "code_fingerprint": get_training_code_fingerprint(),
        "readiness_audit_sha256": digest(readiness_dir / "readiness_audit.json"),
        "audio_plan_sha256": readiness["audio_plan_sha256"],
        "audio_evidence_sha256": readiness["audio_evidence_sha256"],
        "source_table_sha256": readiness["source_table_sha256"], "policy_hashes": policies,
        "overlay_manifest_sha256": cv.overlay_manifest_sha256, "dataset_manifest_sha256": MANIFEST,
        "baseline_sha256_normalized_lf": BASELINE_SHA, "augmentation_sha256_normalized_lf": AUGMENTATION_SHA,
        "source_audio_transferred": False, "locked_test_access": False,
    }, indent=2), encoding="utf8")
    phase = output / "phase_1_5/data_adequacy"
    evidence = {"source_table_sha256": readiness["source_table_sha256"], "manifest_hashes": {
        **readiness["source_table_sha256"],
        "development_audio_plan": readiness["audio_plan_sha256"],
        "development_audio_sha256": readiness["audio_evidence_sha256"],
        "readiness_audit": digest(readiness_dir / "readiness_audit.json"),
        "config/augmentation.yaml": digest(AUGMENTATION),
    }}
    invoke_cli(["phase-1-5-audit", "--release-root", root, "--policy-dir", CONFIG,
                "--overlay-dir", OVERLAY, "--output-dir", phase, "--run-shortcut-baselines",
                "--bootstrap-replicates", "1000"], evidence=evidence)
    report = phase / "phase_1_5_data_adequacy.json"
    data = verify_phase_1_5_readiness(report, MANIFEST, policies, cv,
                                      expected_overlay_manifest_sha256=cv.overlay_manifest_sha256,
                                      expected_grouping_overlay_version="2.1.0")
    if not (data.get("phase_4_ready") is True and data.get("training_authorized") is True
            and not data.get("within_xc_support_failures") and not data.get("support_failures")):
        raise ValueError("Fresh Phase 1.5 did not authorize readiness.")
    verified_audio = recheck_development_audio(root, readiness_dir, readiness)
    (output / "pretraining_audio_recheck.json").write_text(json.dumps(verified_audio, sort_keys=True, indent=2), encoding="utf8")
    evidence["manifest_hashes"]["pretraining_audio_recheck"] = digest(output / "pretraining_audio_recheck.json")
    invoke_cli(["train-mil", "--release-root", root, "--policy-dir", CONFIG, "--overlay-dir", OVERLAY,
                "--phase-1-5-report", report, "--config", "configs/training/baseline_mil.yaml",
                "--baseline-suite", phase.parent / "shortcut_baselines/within_xc_shortcut_suite.json",
                "--output-dir", output / "phase_4/crnn_mil"], evidence=evidence, verified_audio=verified_audio)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--execute", action="store_true", help="Run Phase 1.5 and Phase 4 after all gates pass")
    args = parser.parse_args()
    if not args.execute:
        parser.error("Execution requires --execute. No training was started.")
    execute(args.release_root, args.output_dir, args.source_commit)


if __name__ == "__main__":
    main()
