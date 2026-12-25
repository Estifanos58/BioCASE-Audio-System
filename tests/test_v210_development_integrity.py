"""Synthetic-only regression tests for the local Phase 4 execution boundary."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow.parquet as pq
import pytest

from training.test_release_and_manifests import _make_synthetic_release


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import audit_v210_phase4_readiness as audit
    import run_v210_phase4 as runner
    import v210_development_integrity as integrity
    return audit, runner, integrity


@pytest.fixture
def release(tmp_path):
    root = _make_synthetic_release(tmp_path / "release")
    manifest_path = root / "release/release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    table_path = root / "facts/canonical_audio_manifest.parquet"
    table = pq.read_table(table_path).to_pandas()
    entries = manifest["artifacts_sha256"]
    for i, row in table.iterrows():
        rel = row.relative_path
        payload = ("synthetic:" + rel).encode()
        table.loc[i, "file_sha256"] = sha(payload)
        entries[rel] = sha(payload)
        # Only the two planned development files exist. Locked audio is absent.
        if row.instance_id in {"inst_p1", "inst_n1"} and row.target_sample_rate_hz == 32000:
            (root / rel).write_bytes(payload)
    pq.write_table(__import__("pyarrow").Table.from_pandas(table, preserve_index=False), table_path)
    entries["facts/canonical_audio_manifest.parquet"] = sha(table_path.read_bytes())
    manifest_path.write_text(json.dumps(manifest))
    (root / "release/checksums.sha256").write_text(
        "".join(f"{v}  {k}\n" for k, v in sorted(entries.items())))
    plan = [{"instance_id": i, "relative_path": f"canonical_audio/32k/{i}.wav",
             "sha256": entries[f"canonical_audio/32k/{i}.wav"], "window_count": 2}
            for i in ("inst_p1", "inst_n1")]
    return root, entries, plan


def test_scoped_preflight_and_audio_checks(modules, release, monkeypatch):
    _, _, integrity = modules
    root, entries, plan = release
    real_open = Path.open
    opened = []
    def guarded(path, *a, **kw):
        if path.suffix == ".wav":
            opened.append(path.relative_to(root).as_posix())
            assert opened[-1] in {r["relative_path"] for r in plan}
        return real_open(path, *a, **kw)
    monkeypatch.setattr(Path, "open", guarded)
    read = pd.read_parquet
    def scoped_read(path, *a, **kw):
        if Path(path).name == "target_labels.parquet":
            assert kw.get("filters"), "Unfiltered label decoding"
        result = read(path, *a, **kw)
        if Path(path).name == "target_labels.parquet":
            assert "inst_lt" not in set(result.entity_id)
        return result
    monkeypatch.setattr(pd, "read_parquet", scoped_read)
    reader = integrity.VerifiedDevelopmentReader(root)
    info = reader.preflight(verify_all_audio_checksums=False, metadata_only=False)
    assert not opened
    assert info.verified_non_audio_checksums == sum(not k.startswith("canonical_audio/") for k in entries)
    assert info.verified_audio_checksums == 0 and not info.all_checksums_verified
    assert info.verified_table_checksums == {k: v for k, v in entries.items() if k.endswith(".parquet")}
    assert "inst_lt" not in set(reader.read_table("policy/target_labels.parquet").entity_id)
    verified = integrity.verify_audio_plan(root, plan, entries)
    assert verified == {r["relative_path"]: r["sha256"] for r in plan}
    assert set(opened) == set(verified)
    with pytest.raises(ValueError, match="Only non-audio"):
        reader.preflight(verify_all_audio_checksums=True)


def test_non_audio_tamper_and_development_audio_tamper(modules, release):
    _, _, integrity = modules
    root, entries, plan = release
    (root / plan[0]["relative_path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="audio checksum mismatch"):
        integrity.verify_audio_plan(root, plan, entries)
    (root / "facts/signal_health.parquet").write_bytes(b"changed")
    with pytest.raises(AssertionError, match="Checksum mismatch"):
        integrity.VerifiedDevelopmentReader(root).preflight()


def test_shared_path_fails_before_any_audio_open(modules, release, monkeypatch):
    _, _, integrity = modules
    root, entries, plan = release
    path = root / "facts/canonical_audio_manifest.parquet"
    frame = pq.read_table(path).to_pandas()
    frame.loc[(frame.instance_id == "inst_lt") & (frame.target_sample_rate_hz == 32000),
              "relative_path"] = plan[0]["relative_path"]
    pq.write_table(__import__("pyarrow").Table.from_pandas(frame, preserve_index=False), path)
    def no_audio(_):
        pytest.fail("Audio opened before shared-path check")
    monkeypatch.setattr(integrity, "digest", no_audio)
    with pytest.raises(integrity.SharedAudioError) as error:
        integrity.verify_audio_plan(root, plan, entries)
    assert error.value.conflicts[0]["non_development_ids"] == ["inst_lt"]


@pytest.mark.parametrize("tamper", [False, True])
def test_execution_gate_sequence_with_synthetic_release(modules, release, tmp_path, monkeypatch, tamper):
    audit, runner, integrity = modules
    root, entries, plan = release
    manifest_sha = sha((root / "release/release_manifest.json").read_bytes())
    for module in (audit, runner):
        monkeypatch.setattr(module, "MANIFEST", manifest_sha)
        monkeypatch.setattr(module, "RELEASE", "syn_run")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(runner, "check_source", lambda _: None)
    from biocase_training.labels.policy import DEFAULT_TARGETS
    from biocase_training.shortcuts import suite
    from biocase_training import cli
    from biocase_training.training import trainer
    from biocase_training.training.trainer import verify_phase_1_5_readiness
    cv = SimpleNamespace(overlay_manifest_sha256="overlay", protocol="synthetic",
        uses_grouping_overlay=lambda: True,
        minimum_within_xc_positive_groups_per_target_fold=4,
        minimum_within_xc_negative_groups_per_target_fold=4,
        minimum_positive_groups_per_target_fold=4, minimum_negative_groups_per_target_fold=4,
        minimum_positive_hours_per_target_fold=0.2, minimum_negative_hours_per_target_fold=1.)
    monkeypatch.setattr(runner, "check_package", lambda: ({"policy": "hash"}, cv))
    monkeypatch.setattr(suite, "load_suite", lambda *a, **kw: {})
    monkeypatch.setattr(runner, "subprocess", SimpleNamespace(run=lambda *a, **kw: None))
    monkeypatch.setattr(runner, "get_training_code_fingerprint", lambda: "fingerprint")
    monkeypatch.setattr(audit, "environment", lambda _: dict(local_only=True, cuda_available=False, gpu=[],
        ram_total_bytes=16 * 1024**3, ram_available_bytes=10**15, output_disk_free_bytes=10**15))
    policy = SimpleNamespace(target_ids=list(audit.DEFAULT_TARGETS), allowed_development_roles=["train", "validation"],
        positives=SimpleNamespace(allowed_label_origins=["folder"], allowed_label_strengths=["weak"]),
        negatives=SimpleNamespace(allowed_negative_strata=["environment_clean"]))
    monkeypatch.setattr(audit, "load_training_label_policy", lambda _: (policy, "hash"))
    frame = pd.DataFrame([
        dict(instance_id=r["instance_id"], canonical_32k_path=r["relative_path"], canonical_32k_sha256=r["sha256"],
             source_cohort="xeno-canto", split_role="train", formal_use_status="permitted",
             decoded_duration_s=10., release_loss_mask=1,
             training_loss_mask=1, training_mask_reason="permitted", training_y=int(i == 0), target_state="1" if i == 0 else "0",
             label_origin="folder", label_strength="weak", provenance_conflict_flag=False,
             has_cross_class_conflict=False, bag_state="1" if i == 0 else "0",
             clean_negative_eligible=True, contamination_screen_complete=True,
             negative_stratum="environment_clean", target_id=audit.DEFAULT_TARGETS[0])
        for i, r in enumerate(plan)])
    monkeypatch.setattr(audit, "build_recording_target_manifest", lambda *a, **kw: frame.copy())
    monkeypatch.setattr(audit, "derive_training_masks", lambda f, *a, **kw: f.copy())
    monkeypatch.setattr(audit, "build_recording_bags", lambda *a, **kw:
        ([SimpleNamespace(instance_id=r["instance_id"], selected_window_count=2) for r in plan], {}))
    # Exercise the real Phase 1.5 CLI, reader, report writer and training gate.
    # Replace statistical fitting and overlay construction with synthetic outputs.
    policy.incomplete_screen_policy = "retain_disclose"
    policy.unknown_provenance_policy = "retain_disclose"
    policy.cross_split_overlap_policy = "flag_and_sensitivity"
    monkeypatch.setattr(cli, "load_development_cv_policy", lambda *a, **kw: (cv, "hash"))
    monkeypatch.setattr(cli, "load_selection_policy", lambda *a, **kw: (None, "hash"))
    monkeypatch.setattr(cli, "load_shortcut_policy", lambda *a, **kw: (None, "hash"))
    monkeypatch.setattr(cli, "validate_policy_features", lambda _: None)
    monkeypatch.setattr(cli, "resolve_effective_overlay_dir", lambda *a, **kw: Path("synthetic-overlay"))
    monkeypatch.setattr(cli, "load_training_label_policy", lambda *a, **kw: (policy, "hash"))
    monkeypatch.setattr(cli, "build_recording_target_manifest", lambda *a, **kw:
        frame.assign(grouping_overlay_version="2.1.0", overlay_manifest_sha256="overlay",
                     xc_country="test", source_site="xeno-canto", source_dataset="xeno-canto"))
    monkeypatch.setattr(cli, "derive_training_masks", lambda f, *a, **kw: f.copy())
    monkeypatch.setattr(cli, "build_policy_decision_report", lambda *a, **kw:
        ({"all_required_approved": True, "policies": {"policy": {"sha256": "hash"}}}, None))
    monkeypatch.setattr(cli, "xc_fold_support", lambda *a, **kw: [])
    monkeypatch.setattr(cli, "run_shortcut_ablation_suite", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(cli, "XC_SUITE_SPECS", {cli.SUITE_ID: ([], [])})
    monkeypatch.setattr(cli, "run_task_matched_shortcut_baseline", lambda *a, **kw: (pd.DataFrame(), {}))
    original_read = integrity.VerifiedDevelopmentReader.read_table
    def read_table(self, path, *a, **kw):
        extra = {
            "facts/activity_summary.parquet": ["active_fraction", "low_fraction", "medium_fraction", "high_fraction", "peak_tier"],
            "facts/source_metadata.parquet": ["recordist"],
            "facts/audio_measurements.parquet": ["bit_rate_bps"],
        }
        if path in extra:
            return frame[["instance_id"]].assign(**{c: "test" for c in extra[path]})
        return original_read(self, path, *a, **kw)
    monkeypatch.setattr(integrity.VerifiedDevelopmentReader, "read_table", read_table)
    def write_suite(directory, provenance, **kw):
        path = directory / "within_xc_shortcut_suite.json"
        path.write_text("{}")
        return path
    monkeypatch.setattr(cli, "write_suite", write_suite)
    monkeypatch.setattr(cli, "load_suite", lambda *a, **kw: {})
    monkeypatch.setattr(trainer, "training_authorization_granted", lambda *a, **kw: True)
    revision = cli.get_git_commit()
    monkeypatch.setattr(cli, "get_git_commit", lambda: revision)
    monkeypatch.setattr(cli, "is_git_dirty", lambda: False)
    monkeypatch.setattr(cli, "inspect_runtime", lambda _: {"synthetic": True})
    def build_report(*a, **kw):
        cells = [dict(target_id=t, development_fold=f, pos_groups=4, clean_neg_groups=4,
                      pos_hours=1., clean_neg_hours=1.) for t in DEFAULT_TARGETS for f in range(5)]
        xc = [dict(**c, partition=p, pos_instances=4, clean_neg_instances=4)
              for c in cells for p in ("training", "validation")]
        return dict(gate_status="ready_for_supervised_phase_4", phase_4_ready=True,
            training_authorized=True, phase_4_policies_approved=True, phase_4_policy_unresolved_count=0,
            all_target_folds_have_both_classes=True, dataset_manifest_sha256=manifest_sha,
            policy_hashes={"policy": "hash"}, overlay_manifest_sha256="overlay",
            grouping_overlay_version="2.1.0", group_col="overlay_group_id", fold_col="overlay_development_fold",
            shortcut_suite_verified=True, per_target_fold_support=cells, within_xc_fold_support=xc), "synthetic"
    monkeypatch.setattr(cli, "build_phase_1_5_data_adequacy_report", build_report)
    real_invoke = runner.invoke_cli
    calls = []
    def fake_cli(args, **kw):
        calls.append(args[0])
        assert kw["evidence"]["source_table_sha256"]["facts/signal_health.parquet"] == entries["facts/signal_health.parquet"]
        if args[0] == "phase-1-5-audit":
            report = Path(args[args.index("--output-dir") + 1]) / "phase_1_5_data_adequacy.json"
            real_invoke(args, **kw)
            assert json.loads(report.read_text())["source_table_sha256"]["facts/signal_health.parquet"] == entries["facts/signal_health.parquet"]
            if tamper:
                (root / plan[0]["relative_path"]).write_bytes(b"tampered")
        else:
            assert kw["verified_audio"] == {p["relative_path"]: p["sha256"] for p in plan}
            assert (tmp_path / "out/pretraining_audio_recheck.json").is_file()
    monkeypatch.setattr(runner, "invoke_cli", fake_cli)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(runner, "verify_phase_1_5_readiness", verify_phase_1_5_readiness)
    if tamper:
        with pytest.raises(ValueError, match="audio checksum mismatch"):
            runner.execute(root, tmp_path / "out", "a" * 40)
    else:
        runner.execute(root, tmp_path / "out", "a" * 40)
    assert calls == (["phase-1-5-audit"] if tamper else ["phase-1-5-audit", "train-mil"])
    readiness = json.loads((tmp_path / "out/readiness/readiness_audit.json").read_text())
    assert readiness["development_audio_verified"] == readiness["planned_audio_files"] == 2
    assert readiness["source_table_sha256"]["facts/signal_health.parquet"] == entries["facts/signal_health.parquet"]
    assert not readiness["locked_test_audio_opened"]


@pytest.mark.parametrize("failure", ["unverified", "incomplete", "phase15"])
def test_runner_stops_before_training(modules, release, tmp_path, monkeypatch, failure):
    audit, runner, _ = modules
    root, entries, plan = release
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(runner, "check_source", lambda _: None)
    monkeypatch.setattr(runner, "check_package", lambda: ({}, SimpleNamespace(overlay_manifest_sha256="overlay")))
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "get_training_code_fingerprint", lambda: "fp")
    def fake_audit(root, output, verify):
        assert verify is True
        output.mkdir(parents=True)
        (output / "readiness_audit.json").write_text("{}")
        return dict(environment=dict(local_only=True), audio_plan_verified=failure != "unverified",
                    planned_audio_files=2, development_audio_verified=1 if failure == "incomplete" else 2,
                    source_table_sha256={"table": "hash"}, development_audio_failures=[],
                    shared_non_development_audio_count=0, audio_plan_sha256="a", audio_evidence_sha256="b")
    monkeypatch.setattr(audit, "audit", fake_audit)
    monkeypatch.setattr(runner, "check_resources", lambda _: None)
    calls = []
    monkeypatch.setattr(runner, "invoke_cli", lambda args, **kw: calls.append(args[0]))
    monkeypatch.setattr(runner, "verify_phase_1_5_readiness", lambda *a, **kw:
        {"phase_4_ready": False, "training_authorized": False})
    with pytest.raises(ValueError, match="Readiness audit failed|Fresh Phase 1.5"):
        runner.execute(root, tmp_path / "out", "a" * 40)
    assert calls == (["phase-1-5-audit"] if failure == "phase15" else [])


def test_resource_estimate_includes_all_components(modules):
    audit, runner, _ = modules
    import yaml
    baseline = yaml.safe_load(Path("configs/training/baseline_mil.yaml").read_text())
    estimate = audit.estimate_resources(baseline, [{"window_count": 2}], 10)
    assert all(estimate[k] > 0 for k in ("feature_array_bytes", "waveform_array_bytes",
        "model_optimizer_bytes", "activation_bytes_estimate", "temporary_bytes_estimate",
        "loader_overhead_bytes_estimate", "safety_reserve_bytes"))
    assert estimate["peak_ram_bytes_estimate"] > estimate["feature_array_bytes"] + estimate["waveform_array_bytes"]
    assert estimate["safety_reserve_bytes"] >= 512 * 1024**2
