import json
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_v210_phase4
    return run_v210_phase4


def test_full_preflight_must_match_all_counts(runner, tmp_path, monkeypatch):
    root = tmp_path / "release"
    (root / "release").mkdir(parents=True)
    manifest = root / "release/release_manifest.json"
    manifest.write_text(json.dumps({"artifacts_sha256": {"canonical_audio/a.wav": "a", "policy/a": "b"}}))
    monkeypatch.setattr(runner, "MANIFEST", runner.digest(manifest))
    report = tmp_path / "summary.json"
    data = {"overall_passed": True, "all_checksums_verified": True, "dataset_run_id": runner.RELEASE,
            "schema_version": "1.4", "dataset_manifest_sha256": runner.MANIFEST,
            "artifact_count": 2, "verified_audio_checksums": 1, "verified_non_audio_checksums": 1}
    report.write_text(json.dumps(data))
    assert runner.check_preflight(report, runner.digest(report), root) == data
    data["verified_audio_checksums"] = 0
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="complete"):
        runner.check_preflight(report, runner.digest(report), root)
    with pytest.raises(ValueError, match="SHA-256"):
        runner.check_preflight(report, "wrong", root)


def test_execution_requires_exact_clean_merged_revision(runner, monkeypatch):
    sha = "a" * 40
    monkeypatch.setattr(runner, "git", lambda *args: {"status": "", "rev-parse": sha}[args[0]])
    runner.check_source(sha)
    monkeypatch.setattr(runner, "git", lambda *args: "dirty" if args[0] == "status" else sha)
    with pytest.raises(ValueError, match="clean"):
        runner.check_source(sha)
    with pytest.raises(ValueError, match="40-character"):
        runner.check_source("main")
    monkeypatch.setattr(runner, "git", lambda *args: "" if args[0] == "status" else "b" * 40)
    with pytest.raises(ValueError, match="merged"):
        runner.check_source(sha)


def test_cloud_execution_is_rejected_before_data_access(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    with pytest.raises(ValueError, match="Cloud execution"):
        runner.execute(tmp_path, tmp_path / "out", "a" * 40, tmp_path / "missing", "sha")
    assert not (tmp_path / "out").exists()


def test_resource_guard_rejects_insufficient_ram_and_disk(runner):
    report = {"environment": {"ram_available_bytes": 9, "output_disk_free_bytes": 20},
              "estimated_minimum_loaded_array_bytes": 10, "estimated_feature_array_bytes": 15}
    with pytest.raises(ValueError, match="RAM"):
        runner.check_resources(report)
    report["environment"].update(ram_available_bytes=10, output_disk_free_bytes=14)
    with pytest.raises(ValueError, match="disk"):
        runner.check_resources(report)


def test_training_wrapper_binds_approved_augmentation_without_running_training(runner, monkeypatch):
    from biocase_training import cli
    original = cli._load_augmentation_config
    seen = []
    def inspect_only(**kwargs):
        cfg = cli._load_augmentation_config(runner.CONFIG)
        seen.append(cfg)
    monkeypatch.setattr(cli, "main", inspect_only)
    runner.invoke_cli(["train-mil"])
    assert seen[0].spec_augment_enabled and seen[0].has_waveform_transforms
    assert seen[0].training_only and seen[0].fold_specific_filtering_required
    assert not seen[0].synthetic_mixing_enabled
    assert cli._load_augmentation_config is original


def test_notebook_is_disabled_and_code_cells_compile():
    notebook = json.loads(Path("notebooks/kaggle/08_v2_1_0_phase4_execution.ipynb").read_text(encoding="utf8"))
    source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    compile(source, "phase4_notebook", "exec")
    assert "RUN = False" in source and "SOURCE_COMMIT = ''" in source
