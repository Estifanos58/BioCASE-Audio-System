import json
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner

import biocase_training.cli as cli
from biocase_training.registry import historical_evidence as history
from biocase_training.registry.run_registry import get_training_code_fingerprint, sha256_file
from biocase_training.shortcuts.suite import SPECS, load_suite

REPORT = Path("reports/model_training/v2_1_0")
CONFIG = Path("configs/training/v2_1_0_xc_primary")
OLD_CONFIG = Path("configs/training/v2_xc_primary")
SUITE = REPORT / "shortcut_baselines/within_xc_shortcut_suite.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def test_historical_generation_and_validation_are_distinct():
    manifest = read(SUITE)
    assert manifest["code_fingerprint"] == history.GENERATION_FINGERPRINT
    assert manifest["validation_code_fingerprint"] == get_training_code_fingerprint()
    assert manifest["generation_provenance"]["source_git_commit"] == history.GENERATION_REVISION
    for name, (frame, audit) in load_suite(SUITE, {}).items():
        original = history.historical_audit(name)
        assert audit["code_fingerprint"] == original["code_fingerprint"] == history.GENERATION_FINGERPRINT
        assert audit["validation_code_fingerprint"] == manifest["validation_code_fingerprint"]
        assert audit["generation_provenance"] == manifest["generation_provenance"]
        assert audit["baseline_identity_sha256"] == original["baseline_identity_sha256"]
        assert sha256_file(SUITE.parent / manifest["components"][name]["oof"]) == original["oof_predictions_sha256"]


@pytest.mark.parametrize("key,value", [
    ("code_fingerprint", "altered"), ("validation_code_fingerprint", "altered"),
    ("generation_provenance", {"code_fingerprint": "altered"}),
])
def test_suite_rejects_altered_fingerprints(tmp_path, key, value):
    manifest = read(SUITE)
    manifest[key] = value
    path = tmp_path / SUITE.name
    path.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_suite(path, {})


def test_component_rejects_rebound_generation_identity(tmp_path):
    manifest = read(SUITE)
    name, entry = next(iter(manifest["components"].items()))
    shutil.copyfile(SUITE.parent / entry["oof"], tmp_path / entry["oof"])
    audit = read(SUITE.parent / entry["audit"])
    audit["code_fingerprint"] = get_training_code_fingerprint()
    ap = tmp_path / entry["audit"]
    ap.write_text(json.dumps(audit), encoding="utf8")
    entry["audit_sha256"] = sha256_file(ap)
    path = tmp_path / SUITE.name
    path.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(ValueError, match="Historical OOF evidence mismatch"):
        load_suite(path, {})


def test_phase_retains_historical_provenance():
    phase = read(REPORT / "data_adequacy/phase_1_5_data_adequacy.json")
    history.validate_historical_phase(phase)
    assert phase["training_code_fingerprint"] == history.GENERATION_FINGERPRINT
    assert phase["source_git_commit"] == history.GENERATION_REVISION
    assert phase["validation_code_fingerprint"] == get_training_code_fingerprint()
    assert phase["gate_status"] == "blocked_training_not_authorized"
    phase["training_code_fingerprint"] = phase["validation_code_fingerprint"]
    with pytest.raises(ValueError, match="provenance"):
        history.validate_historical_phase(phase)


def test_rebinding_does_not_fit_or_generate_predictions(monkeypatch):
    from sklearn.ensemble import RandomForestClassifier
    def forbidden(*args, **kwargs):
        pytest.fail("Historical rebinding must not fit or predict")
    monkeypatch.setattr(RandomForestClassifier, "fit", forbidden)
    monkeypatch.setattr(RandomForestClassifier, "predict", forbidden)
    monkeypatch.setattr(RandomForestClassifier, "predict_proba", forbidden)
    for name in SPECS:
        audit = history.rebind_historical_audit(name, policy_hashes={"test": "hash"},
                                                overlay_sha="hash", overlay_version="2.1.0")
        assert audit["code_fingerprint"] == history.GENERATION_FINGERPRINT
        assert audit["oof_predictions_sha256"] == history.historical_audit(name)["oof_predictions_sha256"]


@pytest.mark.parametrize("command,extra", [
    ("train-mil", []),
    ("benchmark-encoders", ["--model-type", "perch_v2", "--model-config", "config",
                            "--checkpoint-path", "checkpoint", "--labels-path", "labels"]),
    ("train-student", ["--teacher-oof", "oof"]),
])
@pytest.mark.parametrize("policy,explicit,expected", [
    (CONFIG, None, REPORT / "data_adequacy/phase_1_5_data_adequacy.json"),
    (OLD_CONFIG, None, Path("reports/model_training/data_adequacy/phase_1_5_data_adequacy.json")),
    (OLD_CONFIG, Path("historical/report.json"), Path("historical/report.json")),
])
def test_cli_phase_report_defaults(monkeypatch, command, extra, policy, explicit, expected):
    captured = []
    class Stop(Exception):
        pass
    resolve = cli._phase15_report
    def capture(policy_dir, value):
        captured.append(resolve(policy_dir, value))
        raise Stop()
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(cli, "require_gate_or_raise", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "_phase15_report", capture)
    args = [command, "--release-root", "unused", "--policy-dir", str(policy), *extra]
    if explicit is not None:
        args += ["--phase-1-5-report", str(explicit)]
    result = CliRunner().invoke(cli.main, args)
    assert isinstance(result.exception, Stop), result.output
    assert captured == [expected]


@pytest.mark.parametrize("policy,expected", [
    (CONFIG, REPORT / "data_adequacy"),
    (OLD_CONFIG, Path("reports/model_training/data_adequacy")),
])
def test_cli_audit_output_default(monkeypatch, policy, expected):
    captured = []
    class Stop(Exception):
        pass
    def capture(output, release):
        captured.append(output)
        raise Stop()
    monkeypatch.setattr(cli, "assert_output_outside_release", capture)
    result = CliRunner().invoke(cli.main, ["phase-1-5-audit", "--release-root", "unused", "--policy-dir", str(policy)])
    assert isinstance(result.exception, Stop), result.output
    assert captured == [expected]


def test_explicit_report_with_wrong_policy_is_rejected(tmp_path):
    from biocase_training.labels.policy import PolicyBlockedError
    from biocase_training.training.trainer import verify_phase_1_5_readiness
    report = tmp_path / "historical.json"
    report.write_text(json.dumps({"gate_status": "ready_for_supervised_phase_4",
        "phase_4_policies_approved": True, "phase_4_policy_unresolved_count": 0,
        "all_target_folds_have_both_classes": True, "support_failures": [],
        "dataset_manifest_sha256": "release", "policy_hashes": {"development_cv_policy": "v2"}}))
    with pytest.raises(PolicyBlockedError, match="stale for policy"):
        verify_phase_1_5_readiness(report, "release", {"development_cv_policy": "v2.1"}, object())
