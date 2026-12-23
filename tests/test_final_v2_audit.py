import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from biocase_training.data.fold_reallocation import propose_folds
from biocase_training.evaluation.final_v2 import verify_v2_checkpoint, within_xc_primary
from biocase_training.evaluation.confounding_eval import select_xc_oof_thresholds
from biocase_training.evaluation.metrics import LockedTestGuardError
from biocase_training.labels.policy import DEFAULT_TARGETS, PolicyBlockedError, load_shortcut_policy
from biocase_training.shortcuts.baselines import check_xc_fold_support
from biocase_training.shortcuts.suite import load_suite, validate_policy_features, validate_complete_identity
from biocase_training.registry.run_registry import sha256_file
from biocase_training.training.teacher_pipeline import compute_oof_fold_rows_sha256
from biocase_training.training.trainer import verify_phase_1_5_readiness


def test_complete_policy_hash_set_is_required_before_artifact_access():
    with pytest.raises(LockedTestGuardError, match="policy_versions_and_hashes"):
        verify_v2_checkpoint({"policy_versions_and_hashes": {"a": "old"}}, {"a": "new"}, {},
                             None, overlay_sha="s", overlay_version="v")
    with pytest.raises(LockedTestGuardError, match="policy_versions_and_hashes"):
        verify_v2_checkpoint({"policy_versions_and_hashes": {"a": "new", "extra": "x"}},
                             {"a": "new"}, None, None, overlay_sha="s", overlay_version="v")


def test_union_matches_approved_policy_and_rejects_missing_components(tmp_path):
    policy, _ = load_shortcut_policy(Path("configs/training/v2_xc_primary/shortcut_policy.yaml"))
    validate_policy_features(policy)
    policy.metadata_duration_categorical_cols.remove("recordist")
    with pytest.raises(ValueError, match="union"):
        validate_policy_features(policy)
    p = tmp_path / "suite.json"
    p.write_text(json.dumps({"suite_id": "within_xc_all_non_species_shortcuts", "status": "complete",
                             "code_fingerprint": "stale", "components": {}}))
    with pytest.raises(ValueError):
        load_suite(p, {})


def test_within_xc_never_falls_back_to_pooled_or_partial_targets():
    rows = [{"target_id": t, "source_cohort": c, "y": y, "prob": .8 if y else .2,
             "overlay_group_id": f"{t}-{c}-{y}-{i}"}
            for t in DEFAULT_TARGETS for c in ("xeno-canto", "rwtrain")
            for y in (0, 1) for i in range(2)]
    df = pd.DataFrame(rows)
    thresholds = {t: .5 for t in DEFAULT_TARGETS}
    assert within_xc_primary(df, thresholds, 2, "overlay_group_id")["status"] == "ok"
    df = df[~((df.target_id == DEFAULT_TARGETS[0]) & (df.source_cohort == "xeno-canto") & (df.y == 1))]
    result = within_xc_primary(df, thresholds, 2, "overlay_group_id")
    assert result["status"] == "not_estimable"
    assert result["within_xc_macro_average_precision"] is None
    assert result["per_target"][DEFAULT_TARGETS[0]]["status"] == "not_estimable"


def test_incomplete_fold_support_fails_closed():
    assert check_xc_fold_support([], 4, 20, DEFAULT_TARGETS)
    with pytest.raises(ValueError, match="15 target/fold"):
        validate_complete_identity(pd.DataFrame([{"target_id": DEFAULT_TARGETS[0], "development_fold": 0, "y": 1}]))


def test_ready_report_without_verified_suite_is_rejected(tmp_path):
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "gate_status": "ready_for_supervised_phase_4", "phase_4_policies_approved": True,
        "phase_4_policy_unresolved_count": 0, "all_target_folds_have_both_classes": True,
        "dataset_manifest_sha256": "m", "policy_hashes": {"p": "h"},
        "overlay_manifest_sha256": "s", "grouping_overlay_version": "v",
        "group_col": "overlay_group_id", "fold_col": "overlay_development_fold",
    }))
    cv = SimpleNamespace(overlay_manifest_sha256="s", grouping_overlay_version="v")
    with pytest.raises(PolicyBlockedError, match="verified shortcut suite"):
        verify_phase_1_5_readiness(report, "m", {"p": "h"}, cv)


def test_allocation_is_deterministic_and_preserves_groups():
    df = pd.DataFrame([{"instance_id": str(i), "overlay_group_id": str(i // 2),
                        "source_cohort": "xeno-canto", "overlay_development_fold": (i // 2) % 5}
                       for i in range(30)])
    a = propose_folds(df)
    pd.testing.assert_frame_equal(a, propose_folds(df.sample(frac=1, random_state=1)))
    assert a.overlay_group_id.is_unique
    broken = df.copy()
    broken.loc[0, "overlay_development_fold"] = 4
    with pytest.raises(ValueError, match="crosses folds"):
        propose_folds(broken)


def test_checkpoint_bound_thresholds_use_only_xc_oof(tmp_path):
    rows = []
    for fold in range(5):
        for target in DEFAULT_TARGETS:
            for cohort in ("xeno-canto", "rwtrain"):
                for y in (0, 1):
                    gid = f"{fold}-{target}-{cohort}-{y}"
                    rows.append(dict(instance_id=gid, target_id=target, source_cohort=cohort,
                                     split_role="train", split_group_id=gid, overlay_group_id=gid,
                                     development_fold=fold, overlay_development_fold=fold, y=y,
                                     prob=(.8 if y else .2) if cohort == "xeno-canto" else (.1 if y else .9)))
    df = pd.DataFrame(rows)
    path = tmp_path / "oof.parquet"
    df.to_parquet(path)
    hashes = {f"fold_{f}": str(f) * 64 for f in range(5)}
    bindings = {f"fold_{f}": {"checkpoint_sha256": hashes[f"fold_{f}"], "fold": f,
                "row_count": len(df[df.development_fold == f]),
                "oof_rows_sha256": compute_oof_fold_rows_sha256(df[df.development_fold == f])} for f in range(5)}
    thresholds = select_xc_oof_thresholds(df, fold_col="overlay_development_fold",
                                         cluster_col="overlay_group_id")["deployment_thresholds"]
    summary = {"policy_versions_and_hashes": {"p": "a"}, "overlay_manifest_sha256": "s",
               "grouping_overlay_version": "v", "threshold_source": "xeno-canto_oof_only",
               "oof_predictions_sha256": sha256_file(path), "checkpoint_hashes": hashes,
               "fold_oof_bindings": bindings, "deployment_thresholds_oof": thresholds}
    sp = tmp_path / "summary.json"
    sp.write_text(json.dumps(summary))
    meta = {"policy_versions_and_hashes": {"p": "a"}, "overlay_manifest_sha256": "s",
            "grouping_overlay_version": "v", "held_out_fold": 0}
    verify_v2_checkpoint(meta, {"p": "a"}, thresholds, path, overlay_sha="s", overlay_version="v",
                         threshold_summary=sp, checkpoint_sha=hashes["fold_0"])
    with pytest.raises(LockedTestGuardError, match="thresholds"):
        verify_v2_checkpoint(meta, {"p": "a"}, {t: .99 for t in DEFAULT_TARGETS}, path,
                             overlay_sha="s", overlay_version="v", threshold_summary=sp,
                             checkpoint_sha=hashes["fold_0"])
