import hashlib
import json
import tarfile
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_v210_phase4
    return run_v210_phase4


@pytest.fixture
def kaggle_runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import run_v210_phase4_kaggle
    return run_v210_phase4_kaggle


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


def test_colab_execution_is_rejected_before_data_access(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "1")
    with pytest.raises(ValueError, match="Colab"):
        runner.execute(tmp_path, tmp_path / "out", "a" * 40)
    assert not (tmp_path / "out").exists()


def test_kaggle_runtime_authorization_checks_active_policies(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    # Active repo policy authorizes Kaggle Notebooks with private Kaggle Dataset.
    info = runner.check_runtime_authorization(runner.CONFIG)
    assert info["is_kaggle"] is True
    assert info["runtime"] == "kaggle"
    assert info["source_audio_transferred"] is True
    assert info["locked_test_access_authorized"] is False

    # Missing/disabled Kaggle authorization fails closed.
    exp = yaml.safe_load((runner.CONFIG / "exposure_policy.yaml").read_text(encoding="utf8"))
    exp["allow_kaggle_private_audio_upload"] = False
    (tmp_path / "exposure_policy.yaml").write_text(yaml.safe_dump(exp), encoding="utf8")
    (tmp_path / "training_authorization.yaml").write_text(
        (runner.CONFIG / "training_authorization.yaml").read_text(encoding="utf8"),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="allow_kaggle_private_audio_upload"):
        runner.check_runtime_authorization(tmp_path)


def test_kaggle_dataset_discovery_and_output_isolation(kaggle_runner, tmp_path):
    inp = tmp_path / "input"
    rel = inp / "biocase-v1" / "release"
    rel.mkdir(parents=True)
    manifest_bytes = b'{"ok": true}\n'
    expected = hashlib.sha256(manifest_bytes).hexdigest()
    (rel / "release_manifest.json").write_bytes(manifest_bytes)

    found = kaggle_runner.discover_kaggle_release(inp, expected_manifest_sha256=expected)
    assert found == (inp / "biocase-v1").resolve()

    with pytest.raises(ValueError, match="unexpected SHA-256"):
        kaggle_runner.discover_kaggle_release(inp, expected_manifest_sha256="0" * 64)

    dup = inp / "biocase-dup" / "release"
    dup.mkdir(parents=True)
    (dup / "release_manifest.json").write_bytes(manifest_bytes)
    with pytest.raises(ValueError, match="Ambiguous"):
        kaggle_runner.discover_kaggle_release(inp, expected_manifest_sha256=expected)

    with pytest.raises(ValueError, match="outside read-only"):
        kaggle_runner.resolve_output_dir(inp / "out", found, input_root=inp)
    with pytest.raises(ValueError, match="outside release root"):
        kaggle_runner.resolve_output_dir(found / "out", found, input_root=tmp_path / "other")


def test_checkpoint_export_and_safe_resume_validation(runner, kaggle_runner, monkeypatch, tmp_path):
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "phase_4/crnn_mil/seed_202604/fold_0/checkpoints"
    ckpt_dir.mkdir(parents=True)
    phase_dir = run_dir / "phase_1_5/data_adequacy"
    phase_dir.mkdir(parents=True)
    (phase_dir / "phase_1_5_data_adequacy.json").write_text("{}", encoding="utf8")
    (run_dir / "phase_1_5/shortcut_baselines").mkdir(parents=True)
    (run_dir / "phase_1_5/shortcut_baselines/within_xc_shortcut_suite.json").write_text("{}", encoding="utf8")

    sha = "c" * 40
    code_fp = runner.get_training_code_fingerprint()
    prov = {
        "source_git_commit": sha,
        "code_fingerprint": code_fp,
        "dataset_manifest_sha256": runner.MANIFEST,
        "overlay_manifest_sha256": "ov_sha",
        "policy_hashes": {"exposure_policy": "e_sha"},
        "baseline_sha256_normalized_lf": runner.BASELINE_SHA,
        "augmentation_sha256_normalized_lf": runner.AUGMENTATION_SHA,
    }
    (run_dir / "execution_provenance.json").write_text(json.dumps(prov), encoding="utf8")

    ckpt_file = ckpt_dir / "last.pt"
    ckpt_file.write_bytes(b"ckpt")
    best_file = ckpt_dir / "best_model.pt"
    best_file.write_bytes(b"best")
    latest = {
        "epoch": 3,
        "best_epoch": 2,
        "checkpoint_file": "last.pt",
        "checkpoint_sha256": hashlib.sha256(b"ckpt").hexdigest(),
        "best_model_file": "best_model.pt",
        "best_model_sha256": hashlib.sha256(b"best").hexdigest(),
        "metadata": {
            "training_code_fingerprint": code_fp,
            "dataset_manifest_sha256": runner.MANIFEST,
            "resume_config_hash": "cfg_hash",
        },
    }
    (ckpt_dir / "latest.json").write_text(json.dumps(latest), encoding="utf8")

    # Export bundle contains expected entries
    archive = kaggle_runner.export_checkpoint_bundle(run_dir, tmp_path / "export.tar.gz")
    assert archive.is_file()
    with tarfile.open(archive, "r:gz") as tf:
        names = {n.lstrip("./") for n in tf.getnames()}
    assert "execution_provenance.json" in names
    assert any(n.startswith("phase_4/") for n in names)

    class FakeCV:
        overlay_manifest_sha256 = "ov_sha"

    monkeypatch.setattr(
        runner,
        "verify_phase_1_5_readiness",
        lambda *a, **kw: {"phase_4_ready": True, "training_authorized": True, "within_xc_support_failures": [], "support_failures": []},
    )
    monkeypatch.setattr(runner, "load_suite", lambda *a, **kw: {})

    state = runner.validate_resume_state(run_dir, revision=sha, policies={"exposure_policy": "e_sha"}, cv=FakeCV())
    assert len(state["verified_checkpoints"]) == 1

    # Commit mismatch fails closed
    with pytest.raises(ValueError, match="source_git_commit"):
        runner.validate_resume_state(run_dir, revision="d" * 40, policies={"exposure_policy": "e_sha"}, cv=FakeCV())

    # Corrupted checkpoint fails closed
    ckpt_file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        runner.validate_resume_state(run_dir, revision=sha, policies={"exposure_policy": "e_sha"}, cv=FakeCV())


def test_resource_guard_rejects_insufficient_ram_and_disk(runner):
    estimate = dict(
        feature_array_bytes=10,
        waveform_array_bytes=10,
        model_optimizer_bytes=10,
        activation_bytes_estimate=10,
        temporary_bytes_estimate=10,
        loader_overhead_bytes_estimate=10,
        safety_reserve_bytes=10,
        peak_ram_bytes_estimate=70,
        device_bytes_estimate=20,
    )
    report = {
        "environment": {
            "ram_total_bytes": 8 * 1024**3,
            "ram_available_bytes": 69,
            "output_disk_free_bytes": 20,
            "cuda_available": False,
            "gpu": [],
        },
        "resource_estimate": estimate,
    }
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


def test_preflight_only_never_invokes_training(runner, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    called = []
    monkeypatch.setattr(runner, "invoke_cli", lambda *a, **kw: called.append(a))
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "check_package", lambda: ({"exposure_policy": "e"}, type("CV", (), {"overlay_manifest_sha256": "ov"})()))
    monkeypatch.setattr(runner, "git", lambda *a: "e" * 40 if a[0] == "rev-parse" else "")
    import audit_v210_phase4_readiness as audit_mod
    monkeypatch.setattr(
        audit_mod,
        "audit",
        lambda *a, **kw: {
            "release_id": runner.RELEASE,
            "manifest_sha256": runner.MANIFEST,
            "planned_audio_files": 2,
            "development_audio_verified": 2,
            "audio_plan_verified": True,
            "development_audio_failures": [],
            "shared_non_development_audio_count": 0,
            "source_table_sha256": {"t": "h"},
            "environment": {
                "ram_total_bytes": 16 * 1024**3,
                "ram_available_bytes": 12 * 1024**3,
                "output_disk_free_bytes": 20 * 1024**3,
                "cuda_available": False,
                "gpu": [],
            },
            "resource_estimate": {
                "feature_array_bytes": 100,
                "waveform_array_bytes": 100,
                "model_optimizer_bytes": 100,
                "activation_bytes_estimate": 100,
                "temporary_bytes_estimate": 100,
                "loader_overhead_bytes_estimate": 100,
                "safety_reserve_bytes": 100,
                "peak_ram_bytes_estimate": 700,
                "device_bytes_estimate": 200,
            },
        },
    )
    summary = runner.preflight_only(tmp_path / "rel", tmp_path / "out", "e" * 40)
    assert called == []
    assert summary["training_started"] is False
    assert summary["shortcut_baselines_fitted"] is False
    assert summary["resource_check_passed"] is True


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


def test_overlay_grouping_takes_precedence_in_bootstrap_metrics():
    import pandas as pd
    from biocase_training.evaluation.metrics import cluster_bootstrap_macro_ap

    # Deliberately give v1_split_group_id only 1 group while overlay_group_id has 4 groups.
    rows = []
    for i in range(8):
        rows.append({
            "instance_id": f"inst_{i}",
            "target_id": "red_billed_quelea",
            "v1_split_group_id": "single_v1_group",
            "split_group_id": f"ov_grp_{i // 2}",
            "overlay_group_id": f"ov_grp_{i // 2}",
            "development_fold": i % 2,
            "overlay_development_fold": i % 2,
            "y": 1 if i % 2 == 0 else 0,
            "prob": 0.9 if i % 2 == 0 else 0.1,
        })
    df = pd.DataFrame(rows)
    res_ov = cluster_bootstrap_macro_ap(df, prob_col="prob", group_col="overlay_group_id", replicates=20, seed=42)
    assert res_ov["status"] == "ok"
    assert res_ov["n_groups"] == 4
    assert res_ov["cluster_key"] == "overlay_group_id"
    res_v1 = cluster_bootstrap_macro_ap(df, prob_col="prob", group_col="v1_split_group_id", replicates=20, seed=42)
    assert res_v1["status"] == "insufficient_groups"


def test_pointer_and_kaggle_notebooks_are_disabled_and_compile():
    pointer = json.loads(Path("notebooks/kaggle/08_v2_1_0_phase4_execution.ipynb").read_text(encoding="utf8"))
    pointer_src = "\n".join("".join(c["source"]) for c in pointer["cells"] if c["cell_type"] == "code")
    compile(pointer_src, "phase4_pointer_notebook", "exec")
    assert "RUN = False" in pointer_src and "SOURCE_COMMIT = ''" in pointer_src

    nb = json.loads(Path("notebooks/biocase_phase4_kaggle.ipynb").read_text(encoding="utf8"))
    nb_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    md_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    compile(nb_src, "biocase_phase4_kaggle", "exec")
    assert "RUN_TRAINING = False" in nb_src
    assert "SOURCE_COMMIT = ''" in nb_src
    for heading in (
        "## 1. Environment and hardware inspection",
        "## 2. Repository / source-code setup",
        "## 3. Dataset discovery and validation",
        "## 4. Configuration and authorization verification",
        "## 5. Dependency installation",
        "## 6. Resource and disk-space checks",
        "## 7. Phase 4 readiness / preflight validation",
        "## 8. Training execution",
        "## 9. Output and checkpoint export instructions",
    ):
        assert heading in md_src
