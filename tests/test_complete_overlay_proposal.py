import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from sklearn.metrics import average_precision_score

from biocase_training.data.candidate_materialization import materialize_fixed_overlay
from biocase_training.evaluation.group_sensitivity import _weighted_ap, group_balanced_sensitivity
from biocase_training.labels.policy import DEFAULT_TARGETS


def test_materialization_preserves_all_metadata_and_nondev():
    parent = pd.DataFrame({"instance_id": list("abcdefg"), "split_role": ["train"] * 5 + ["locked_test", "excluded"],
        "overlay_group_id": list("ABCDEFG"), "overlay_development_fold": [0, 1, 2, 3, 4, -1, -1],
        "opaque_metadata": ["x", None, "a", "b", "c", "untouched", "also untouched"]})
    mapping = pd.DataFrame({"overlay_group_id": list("ABCDE"), "overlay_development_fold": range(5),
                            "candidate_fold": [1, 2, 3, 4, 0]})
    result, audit = materialize_fixed_overlay(pa.Table.from_pandas(parent), mapping)
    out = result.to_pandas()
    assert out.drop(columns="overlay_development_fold").equals(parent.drop(columns="overlay_development_fold"))
    assert out.iloc[5:].equals(parent.iloc[5:])
    assert audit["changed_development_recording_folds"] == 5
    assert audit["nondevelopment_metadata_differences"] == 0
    for bad in (mapping.iloc[:-1], pd.concat([mapping, mapping.iloc[:1]])):
        with pytest.raises(ValueError):
            materialize_fixed_overlay(pa.Table.from_pandas(parent), bad)


def test_weighted_ap_matches_sklearn_with_ties_and_unequal_weights():
    y, s = np.array([1., 0., 1., 0.]), np.array([.9, .9, .6, .1])
    w = np.array([[1., .25, .5, 1.], [2., 1., 0., 1.]])
    assert np.allclose(_weighted_ap(y, s, w), [average_precision_score(y, s, sample_weight=x) for x in w])


def test_sensitivity_reproducible_and_rejects_locked_rows():
    rows = []
    for fold in range(5):
        for group, count in ((0, 4), (1, 1)):
            for i in range(count):
                for target in DEFAULT_TARGETS:
                    rows.append(dict(instance_id=f"{fold}-{group}-{i}", target_id=target,
                        overlay_group_id=f"{fold}-{group}", overlay_development_fold=fold,
                        split_role="train", source_cohort="xeno-canto", y=group, prob=.8 if group else .5))
    df = pd.DataFrame(rows)
    a = group_balanced_sensitivity(df, replicates=100)
    assert a == group_balanced_sensitivity(df, replicates=100)
    assert a["results"][0]["targets"][0]["group_balanced_ap"] != a["results"][0]["targets"][0]["recording_ap"]
    df.loc[0, "split_role"] = "locked_test"
    with pytest.raises(ValueError):
        group_balanced_sensitivity(df, replicates=100)
