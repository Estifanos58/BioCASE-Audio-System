import hashlib
import json
import tarfile
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner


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


def _fake_audit_result(runner):
    return {
        "release_id": runner.RELEASE,
        "manifest_sha256": runner.MANIFEST,
        "planned_audio_files": 2,
        "development_audio_verified": 2,
        "audio_plan_verified": True,
        "development_audio_failures": [],
        "shared_non_development_audio_count": 0,
        "source_table_sha256": {"t": "h"},
        "audio_plan_sha256": "plan_sha",
        "audio_evidence_sha256": "ev_sha",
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
    }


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


def test_colab_and_local_execution_are_rejected_before_data_access(runner, monkeypatch, tmp_path):
    # Google Colab rejected
    monkeypatch.setenv("COLAB_RELEASE_TAG", "1")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    with pytest.raises(ValueError, match="Colab"):
        runner.execute(tmp_path, tmp_path / "out", "a" * 40)
    assert not (tmp_path / "out").exists()

    # Kaggle runtime with inherited COLAB_* env var must still be recognized as Kaggle.
    monkeypatch.setenv("COLAB_RELEASE_TAG", "1")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    info_kaggle_with_colab_env = runner.check_runtime_authorization(runner.CONFIG)
    assert info_kaggle_with_colab_env["is_kaggle"] is True
    assert info_kaggle_with_colab_env["runtime"] == "kaggle"

    # Local preflight and local execution rejected under Kaggle-only authorization
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setattr(runner.Path, "is_dir", lambda self: False if self.as_posix() == "/kaggle/working" else True)
    with pytest.raises(ValueError, match="Kaggle Notebooks only"):
        runner.preflight_only(tmp_path, tmp_path / "preflight", "a" * 40)
    assert not (tmp_path / "preflight").exists()
    with pytest.raises(ValueError, match="Kaggle Notebooks only"):
        runner.execute(tmp_path, tmp_path / "out", "a" * 40)
    assert not (tmp_path / "out").exists()


def test_kaggle_runtime_authorization_checks_active_policies(runner, monkeypatch, tmp_path):
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    info = runner.check_runtime_authorization(runner.CONFIG)
    assert info["is_kaggle"] is True
    assert info["runtime"] == "kaggle"
    assert info["compute_platform"] == "kaggle_notebooks"
    assert info["source_audio_transferred"] is True
    assert info["locked_test_access_authorized"] is False

    # Disabled allow_kaggle_private_audio_upload fails closed
    exp = yaml.safe_load((runner.CONFIG / "exposure_policy.yaml").read_text(encoding="utf8"))
    exp["allow_kaggle_private_audio_upload"] = False
    (tmp_path / "exposure_policy.yaml").write_text(yaml.safe_dump(exp), encoding="utf8")
    (tmp_path / "training_authorization.yaml").write_text(
        (runner.CONFIG / "training_authorization.yaml").read_text(encoding="utf8"),
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="allow_kaggle_private_audio_upload"):
        runner.check_runtime_authorization(tmp_path)

    # Missing source_audio_transfer_authorized fails closed
    exp["allow_kaggle_private_audio_upload"] = True
    (tmp_path / "exposure_policy.yaml").write_text(yaml.safe_dump(exp), encoding="utf8")
    auth = yaml.safe_load((runner.CONFIG / "training_authorization.yaml").read_text(encoding="utf8"))
    auth["execution_environment"]["source_audio_transfer_authorized"] = False
    (tmp_path / "training_authorization.yaml").write_text(yaml.safe_dump(auth), encoding="utf8")
    with pytest.raises(ValueError, match="source_audio_transfer_authorized"):
        runner.check_runtime_authorization(tmp_path)


def test_lower_level_train_mil_cli_cannot_bypass_kaggle_authorization(monkeypatch, tmp_path):
    from biocase_training import cli
    from biocase_training.labels.policy import PolicyBlockedError

    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    real_is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda self: False if self.as_posix() == "/kaggle/working" else real_is_dir(self))
    result = CliRunner().invoke(
        cli.main,
        [
            "train-mil",
            "--release-root", str(tmp_path),
            "--policy-dir", "configs/training/v2_1_0_xc_primary",
        ],
    )
    assert result.exit_code != 0
    assert "Kaggle Notebooks only" in result.output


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
    with pytest.raises(ValueError, match="separate"):
        kaggle_runner.validate_distinct_directories(tmp_path / "same", tmp_path / "same")
    with pytest.raises(ValueError, match="separate"):
        kaggle_runner.validate_distinct_directories(tmp_path / "parent", tmp_path / "parent" / "child")


def test_check_dependencies_ignores_unrelated_base_conflicts_but_blocks_biocase(runner, monkeypatch):
    from types import SimpleNamespace

    # Unrelated Kaggle base-image conflict passes with note.
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1,
            stdout="google-colab 1.0.0 has requirement pandas==2.2.3, but you have pandas 2.3.3.\n",
            stderr="",
        ),
    )
    runner.check_dependencies()

    # Conflict originating from a BioCASE package fails closed.
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1,
            stdout="biocase-pipeline 0.1.0 requires mutagen>=1.47.0, which is not installed.\n",
            stderr="",
        ),
    )
    with pytest.raises(RuntimeError, match="BioCASE dependency conflicts"):
        runner.check_dependencies()


def test_preflight_and_first_run_directory_lifecycle(runner, kaggle_runner, monkeypatch, tmp_path):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(
        runner,
        "check_package",
        lambda: ({"exposure_policy": "e"}, type("CV", (), {"overlay_manifest_sha256": "ov"})()),
    )
    sha = "e" * 40
    monkeypatch.setattr(runner, "git", lambda *a: sha if a[0] == "rev-parse" else "")
    import audit_v210_phase4_readiness as audit_mod

    def fake_audit(root, out, verify):
        out.mkdir(parents=True, exist_ok=True)
        (out / "readiness_audit.json").write_text("{}", encoding="utf8")
        return _fake_audit_result(runner)

    monkeypatch.setattr(audit_mod, "audit", fake_audit)
    called = []
    monkeypatch.setattr(runner, "invoke_cli", lambda args, **kw: called.append(args[0]))
    monkeypatch.setattr(
        runner,
        "verify_phase_1_5_readiness",
        lambda *a, **kw: {"phase_4_ready": True, "training_authorized": True, "within_xc_support_failures": [], "support_failures": []},
    )
    monkeypatch.setattr(runner, "recheck_development_audio", lambda *a, **kw: {"a.wav": "h"})

    preflight_dir = tmp_path / "biocase_v210_phase4_preflight"
    run_dir = tmp_path / "biocase_v210_phase4_run"
    kaggle_runner.validate_distinct_directories(preflight_dir, run_dir)

    # 1. Fresh preflight creates only PREFLIGHT_DIR; RUN_DIR stays absent.
    summary = runner.preflight_only(tmp_path / "rel", preflight_dir, sha)
    assert summary["training_started"] is False
    assert summary["shortcut_baselines_fitted"] is False
    assert (preflight_dir / "preflight_summary.json").is_file()
    assert not run_dir.exists()
    assert called == []

    # 2. Repeated preflight does not touch RUN_DIR.
    runner.preflight_only(tmp_path / "rel", preflight_dir, sha)
    assert not run_dir.exists()

    # 3. First execution setup succeeds after preflight because RUN_DIR is distinct and absent.
    runner.execute(tmp_path / "rel", run_dir, sha)
    assert (run_dir / "execution_provenance.json").is_file()
    assert called == ["phase-1-5-audit", "train-mil"]

    # 4. Existing RUN_DIR without --resume is rejected.
    with pytest.raises(ValueError, match="new output directory"):
        runner.execute(tmp_path / "rel", run_dir, sha)

    # 5. Preflight targeting an existing RUN_DIR is rejected.
    with pytest.raises(ValueError, match="separate from a training run directory"):
        runner.preflight_only(tmp_path / "rel", run_dir, sha)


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

    with pytest.raises(ValueError, match="source_git_commit"):
        runner.validate_resume_state(run_dir, revision="d" * 40, policies={"exposure_policy": "e_sha"}, cv=FakeCV())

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


def test_overlay_grouping_takes_precedence_in_bootstrap_metrics():
    import pandas as pd
    from biocase_training.evaluation.metrics import cluster_bootstrap_macro_ap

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


def test_kaggle_notebook_ordering_versions_and_distinct_dirs():
    pointer = json.loads(Path("notebooks/kaggle/08_v2_1_0_phase4_execution.ipynb").read_text(encoding="utf8"))
    pointer_src = "\n".join("".join(c["source"]) for c in pointer["cells"] if c["cell_type"] == "code")
    compile(pointer_src, "phase4_pointer_notebook", "exec")
    assert "RUN = False" in pointer_src and "SOURCE_COMMIT = ''" in pointer_src

    nb = json.loads(Path("notebooks/biocase_phase4_kaggle.ipynb").read_text(encoding="utf8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    md_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    full_code = "\n".join(code_cells)
    compile(full_code, "biocase_phase4_kaggle", "exec")

    assert "RUN_TRAINING = False" in full_code
    assert "SOURCE_COMMIT = ''" in full_code
    assert "biocase_v210_phase4_preflight" in full_code
    assert "biocase_v210_phase4_run" in full_code
    assert "SpecifierSet" in full_code
    assert "pip check" in full_code or "'pip', 'check'" in full_code

    # Verify dependency installation cell runs strictly before project module import cell.
    install_idx = next(i for i, s in enumerate(code_cells) if "pip', 'install'" in s)
    import_idx = next(i for i, s in enumerate(code_cells) if "from run_v210_phase4 import" in s)
    discover_idx = next(i for i, s in enumerate(code_cells) if "discover_kaggle_release(" in s)
    auth_idx = next(i for i, s in enumerate(code_cells) if "runtime_auth = check_runtime_authorization()" in s)
    preflight_idx = next(i for i, s in enumerate(code_cells) if "'--preflight-only'" in s)
    execute_idx = next(i for i, s in enumerate(code_cells) if "'--execute'" in s)
    assert install_idx < import_idx < discover_idx < auth_idx < preflight_idx < execute_idx

    for heading in (
        "## 1. Basic runtime and hardware inspection",
        "## 2. Repository checkout at the exact approved commit",
        "## 3. Dependency installation and version validation",
        "## 4. Project module imports",
        "## 5. Dataset discovery",
        "## 6. Authorization and configuration validation",
        "## 7. Full resource validation",
        "## 8. Non-training preflight validation",
        "## 9. Training execution (disabled by default)",
        "## 10. Output and checkpoint preservation instructions",
    ):
        assert heading in md_src
