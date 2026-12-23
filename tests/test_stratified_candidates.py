import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from biocase_training.data.stratified_candidates import allocate_stratified, development_groups
from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.registry.run_registry import sha256_file
from biocase_training.shortcuts.baselines import check_xc_fold_support, xc_fold_support
from scripts.generate_stratified_candidates import phase15_global_support


def fixture():
    groups = pd.DataFrame({"overlay_group_id": [f"g{i:03}" for i in range(130)],
                           "overlay_development_fold": [i % 5 for i in range(130)]})
    rows = []
    for i, g in enumerate(groups.overlay_group_id):
        for t in DEFAULT_TARGETS:
            # A group can carry both classes and multiple targets.
            for y in ([0, 1] if i < 25 else [0]):
                rows.append(dict(instance_id=f"{g}-{y}", overlay_group_id=g, target_id=t,
                                 training_y=y, source_cohort="xeno-canto", decoded_duration_s=120.0))
    return groups, pd.DataFrame(rows)


@pytest.mark.parametrize("k", [4, 5])
def test_stratification_is_deterministic_and_checks_both_partitions(k):
    groups, rows = fixture()
    kwargs = dict(n_folds=k, min_positive=4, min_negative=20)
    a = allocate_stratified(groups, rows, **kwargs)
    b = allocate_stratified(groups.sample(frac=1, random_state=5), rows.sample(frac=1, random_state=8), **kwargs)
    pd.testing.assert_frame_equal(a, b)
    assert a.overlay_group_id.is_unique and set(a.candidate_fold) == set(range(k))
    joined = rows.merge(a, on="overlay_group_id", validate="many_to_one")
    support = xc_fold_support(joined, "overlay_group_id", "candidate_fold", DEFAULT_TARGETS, n_folds=k)
    assert len(support) == 3 * k * 2
    assert not check_xc_fold_support(support, 4, 20, DEFAULT_TARGETS, n_folds=k)
    assert joined.groupby("instance_id").candidate_fold.nunique().max() == 1


def test_invalid_duplicate_missing_and_inconsistent_groups_fail():
    groups, rows = fixture()
    kw = dict(n_folds=5, min_positive=4, min_negative=20)
    with pytest.raises(ValueError, match="duplicate groups"):
        allocate_stratified(pd.concat([groups, groups.iloc[:1]]), rows, **kw)
    with pytest.raises(ValueError, match="duplicate eligible"):
        allocate_stratified(groups, pd.concat([rows, rows.iloc[:1]]), **kw)
    with pytest.raises(ValueError, match="Missing eligible"):
        allocate_stratified(groups, rows.assign(overlay_group_id=None), **kw)
    with pytest.raises(ValueError, match="Insufficient"):
        allocate_stratified(groups, rows[rows.training_y == 0], **kw)
    m = pd.DataFrame([dict(instance_id="i", overlay_group_id="g", overlay_development_fold=f,
                           split_role="train") for f in (0, 1)])
    with pytest.raises(ValueError, match="inconsistent"):
        development_groups(m)
    m.loc[1, "instance_id"] = "j"
    with pytest.raises(ValueError, match="crosses"):
        development_groups(m)
    m.loc[1, "split_role"] = "locked_test"
    with pytest.raises(ValueError, match="development roles"):
        development_groups(m)


def test_approved_policy_and_overlay_hashes_remain_pinned():
    inventory = json.loads(Path("reports/model_training/data_adequacy/artifact_inventory_v2.json").read_text())
    for name, digest in inventory["policy_versions_and_hashes"].items():
        assert sha256_file(Path("configs/training/v2_xc_primary") / f"{name}.yaml") == digest
    assert sha256_file(Path("releases/grouping_overlay_v2_0_0/overlay_manifest.json")) == inventory["overlay_manifest_sha256"]


def test_global_support_uses_phase15_screen_and_duration_rules():
    rows = []
    for target in DEFAULT_TARGETS:
        for fold in range(5):
            for y in (0, 1):
                rows.append(dict(target_id=target, candidate_fold=fold, overlay_group_id=f"{fold}-{y}",
                                 split_role="train", formal_use_status="permitted",
                                 contamination_screen_complete=True, target_state=str(y), bag_state=str(y),
                                 clean_negative_eligible=not y, decoded_duration_s=3600,
                                 hard_group_rep_duration_s=1))
    lp = SimpleNamespace(incomplete_screen_policy="exclude", unknown_provenance_policy="retain_disclose",
                         cross_split_overlap_policy="flag_and_sensitivity")
    cv = SimpleNamespace(minimum_positive_groups_per_target_fold=1, minimum_negative_groups_per_target_fold=1,
                         minimum_positive_hours_per_target_fold=.01, minimum_negative_hours_per_target_fold=.1)
    support, failures = phase15_global_support(pd.DataFrame(rows), "candidate_fold", 5, lp, cv)
    assert len(support) == 30 and len(failures) == 30
    assert any("validation" in failure for failure in failures)
    assert any("training" in failure for failure in failures)
