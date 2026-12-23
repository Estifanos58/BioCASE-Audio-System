import pandas as pd
import pytest

from biocase_training.shortcuts.baselines import xc_fold_support, check_xc_fold_support
from biocase_training.distillation.oof_align import audit_oof_teacher_predictions, OOFLeakageError
from biocase_training.shortcuts.suite import row_identity


def test_xc_support_counts_complements_and_rejects_missing():
    data = pd.DataFrame([
        dict(instance_id=f"{c}-{f}", target_id="t", source_cohort=c,
             overlay_group_id=f"g-{c}-{f}", overlay_development_fold=f,
             training_y=y, decoded_duration_s=3600.)
        for c in ["xeno-canto", "esc50"] for f in range(5) for y in [f % 2]
    ])
    rows = xc_fold_support(data, "overlay_group_id", "overlay_development_fold", ("t",))
    assert len(rows) == 10
    assert rows[0]["pos_groups"] == 0
    assert rows[0]["clean_neg_groups"] == 1
    assert rows[1]["pos_groups"] == 2
    assert rows[1]["clean_neg_groups"] == 2
    assert rows[1]["pos_hours"] == 2
    assert check_xc_fold_support(rows, 1, 1, ("t",))
    assert any("Missing" in x for x in check_xc_fold_support(rows[:-1], 0, 0, ("t",)))
    assert any("duplicate" in x for x in check_xc_fold_support(rows + rows[:1], 0, 0, ("t",)))


def provenance():
    assignments = pd.DataFrame([dict(instance_id="i", split_role="train", split_group_id="v1",
                                      development_fold=2, overlay_group_id="ov", overlay_development_fold=1)])
    predictions = pd.DataFrame([dict(instance_id="i", window_id="w", development_fold=1,
                                      overlay_group_id="ov", overlay_development_fold=1,
                                      v1_split_group_id="v1", v1_development_fold=2,
                                      start_s=0., end_s=1., teacher_checkpoint_sha256="sha",
                                      fitted_head_sha256="head")])
    return assignments, predictions


def audit(a, p):
    return audit_oof_teacher_predictions(p, a, {1: {"other"}}, group_key="overlay_group_id")


def test_valid_oof_and_duplicate_rejected():
    a, p = provenance()
    assert audit(a, p)["status"] == "passed"
    with pytest.raises(OOFLeakageError):
        audit(a, pd.concat([p, p], ignore_index=True))


@pytest.mark.parametrize("column,value", [
    ("development_fold", 2), ("overlay_development_fold", 2),
    ("overlay_group_id", "wrong"), ("v1_split_group_id", "wrong"),
    ("v1_development_fold", 0), ("v1_split_group_id", None),
])
def test_oof_mismatch_rejected(column, value):
    a, p = provenance()
    p.loc[0, column] = value
    with pytest.raises(OOFLeakageError):
        audit(a, p)


def test_oof_fit_group_leakage_rejected():
    a, p = provenance()
    with pytest.raises(OOFLeakageError):
        audit_oof_teacher_predictions(p, a, {1: {"ov"}}, group_key="overlay_group_id")


def test_suite_identity_rejects_alias_and_duplicates():
    p = pd.DataFrame([dict(instance_id="i", target_id="t", split_group_id="ov", development_fold=1,
                           split_role="train", overlay_group_id="ov", overlay_development_fold=1,
                           v1_split_group_id="v1", v1_development_fold=2, y=1, source_cohort="xeno-canto")])
    assert len(row_identity(p)) == 1
    with pytest.raises(ValueError):
        row_identity(pd.concat([p, p]))
    p.loc[0, "development_fold"] = 2
    with pytest.raises(ValueError):
        row_identity(p)



def nested_provenance():
    a = pd.DataFrame([dict(instance_id=f"i{f}", split_role="train", split_group_id=f"v{f}",
                           development_fold=f, overlay_group_id=f"g{f}", overlay_development_fold=f)
                      for f in range(3)])
    p = pd.DataFrame([dict(instance_id=f"i{f}", window_id=f"w{f}", outer_fold=0, inner_fold=f,
                           development_fold=f, overlay_group_id=f"g{f}", overlay_development_fold=f,
                           v1_split_group_id=f"v{f}", v1_development_fold=f, start_s=0., end_s=1.,
                           teacher_checkpoint_sha256="a"*64, fitted_head_sha256="b"*64, prob_t=0.5)
                      for f in (1, 2)])
    return a, p


def test_nested_valid_and_fold_mismatches():
    from biocase_training.distillation.oof_align import audit_nested_oof_teacher_predictions
    a, p = nested_provenance()
    def run(frame):
        return audit_nested_oof_teacher_predictions(frame, a, 0, {1: {"g2"}, 2: {"g1"}},
            group_key="overlay_group_id", fold_col="overlay_development_fold")
    assert run(p)["status"] == "passed"
    for col, value in [("development_fold", 2), ("inner_fold", 2), ("overlay_development_fold", 2),
                       ("overlay_group_id", "wrong"), ("v1_split_group_id", "wrong"),
                       ("v1_development_fold", 0), ("outer_fold", 1)]:
        bad = p.copy()
        bad.loc[0, col] = value
        with pytest.raises(OOFLeakageError):
            run(bad)
    with pytest.raises(OOFLeakageError):
        run(pd.concat([p, p.iloc[:1]], ignore_index=True))
