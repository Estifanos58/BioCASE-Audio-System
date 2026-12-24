import json
from pathlib import Path

import pytest


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_v210_phase4
    return run_v210_phase4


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
        runner.execute(tmp_path, tmp_path / "out", "a" * 40)
    assert not (tmp_path / "out").exists()


def test_resource_guard_rejects_insufficient_ram_and_disk(runner):
    estimate = dict(feature_array_bytes=10, waveform_array_bytes=10, model_optimizer_bytes=10,
                    activation_bytes_estimate=10, temporary_bytes_estimate=10,
                    loader_overhead_bytes_estimate=10, safety_reserve_bytes=10,
                    peak_ram_bytes_estimate=70, device_bytes_estimate=20)
    report = {"environment": {"ram_total_bytes": 8 * 1024**3, "ram_available_bytes": 69, "output_disk_free_bytes": 20,
                              "cuda_available": False, "gpu": []}, "resource_estimate": estimate}
    with pytest.raises(ValueError, match="10 GiB"):
        runner.check_resources(report)
    report["environment"]["ram_total_bytes"] = 16 * 1024**3
    with pytest.raises(ValueError, match="RAM"):
        runner.check_resources(report)
    report["environment"].update(ram_available_bytes=70, output_disk_free_bytes=9)
    with pytest.raises(ValueError, match="disk"):
        runner.check_resources(report)
    report["environment"].update(output_disk_free_bytes=10, cuda_available=True, gpu=[{"available_bytes": 19}])
    with pytest.raises(ValueError, match="CUDA"):
        runner.check_resources(report)
    report["environment"]["gpu"][0]["available_bytes"] = 20
    runner.check_resources(report)


def test_training_wrapper_binds_approved_augmentation_without_running_training(runner, monkeypatch):
    from biocase_training import cli
    original = cli._load_augmentation_config
    seen = []
    def inspect_only(**kwargs):
        cfg = cli._load_augmentation_config(runner.CONFIG)
        seen.append(cfg)
    monkeypatch.setattr(cli, "main", inspect_only)
    runner.invoke_cli(["train-mil"], verified_audio={"canonical_audio/32k/test.wav": "test"})
    assert seen[0].spec_augment_enabled and seen[0].has_waveform_transforms
    assert seen[0].training_only and seen[0].fold_specific_filtering_required
    assert not seen[0].synthetic_mixing_enabled
    assert cli._load_augmentation_config is original


def test_training_wrapper_rejects_unplanned_and_incomplete_loading(runner, monkeypatch, tmp_path):
    from biocase_training import cli
    planned = "canonical_audio/32k/allowed.wav"
    loaded = []
    monkeypatch.setattr(cli, "load_canonical_audio", lambda *a: loaded.append(a))
    monkeypatch.setattr(cli, "_load_bag_samples_from_release", lambda: [])
    def inspect_only(**kwargs):
        with pytest.raises(ValueError, match="outside verified"):
            cli.load_canonical_audio(tmp_path, "canonical_audio/32k/locked.wav", 32000, "bad")
        with pytest.raises(ValueError, match="does not cover"):
            cli._load_bag_samples_from_release()
        cli.load_canonical_audio(tmp_path, planned, 32000, "hash")
        assert cli._load_bag_samples_from_release() == []
    monkeypatch.setattr(cli, "main", inspect_only)
    runner.invoke_cli(["train-mil"], verified_audio={planned: "hash"})
    assert len(loaded) == 1


def test_cli_binds_scoped_reader_and_manifest_evidence(runner, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from biocase_training import cli
    from biocase_training.release import development_reader
    original = development_reader.DevelopmentAuditReader
    table_hashes = {"policy/target_labels.parquet": "a" * 64}
    evidence = {"source_table_sha256": table_hashes,
                "manifest_hashes": {**table_hashes, "development_audio_sha256": "b" * 64}}
    saved = []
    monkeypatch.setattr(cli, "register_run_manifest", lambda m, _: saved.append(m.input_manifest_hashes.copy()))
    def inspect_only(**kwargs):
        assert cli.DatasetV1Reader is runner.VerifiedDevelopmentReader
        assert development_reader.DevelopmentAuditReader is runner.VerifiedDevelopmentReader
        cli.atomic_write_json(tmp_path / "phase_1_5_data_adequacy.json", {})
        cli.register_run_manifest(SimpleNamespace(input_manifest_hashes={}), tmp_path)
    monkeypatch.setattr(cli, "main", inspect_only)
    runner.invoke_cli(["phase-1-5-audit"], evidence=evidence)
    assert development_reader.DevelopmentAuditReader is original
    assert saved == [evidence["manifest_hashes"]]
    report = json.loads((tmp_path / "phase_1_5_data_adequacy.json").read_text())
    assert report["source_table_sha256"] == table_hashes


def test_notebook_is_disabled_and_code_cells_compile():
    notebook = json.loads(Path("notebooks/kaggle/08_v2_1_0_phase4_execution.ipynb").read_text(encoding="utf8"))
    source = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
    compile(source, "phase4_notebook", "exec")
    assert "RUN = False" in source and "SOURCE_COMMIT = ''" in source
