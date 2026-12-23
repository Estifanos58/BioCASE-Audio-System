import numpy as np
import pandas as pd
import pytest

from biocase_training.audio.features import FeatureConfig, extract_features
from biocase_training.evaluation.metrics import cross_target_diagnostics
from biocase_training.training.mil_runner import BagTensorSample, sample_training_windows, resolve_training_device


def test_epoch_sampling_keeps_alignment_and_is_reproducible():
    b = BagTensorSample("i", "g", "h", "s", "train", 0, "xeno-canto",
                        np.arange(20)[:, None], np.array([1.]), np.array([1.]), np.array([1.]),
                        window_ids=tuple(map(str, range(20))))
    a = sample_training_windows(b, 4, 42, 0)
    c = sample_training_windows(b, 4, 42, 0)
    assert a.window_ids == c.window_ids
    assert list(a.features[:, 0]) == [int(i) for i in a.window_ids]
    assert a.window_ids != sample_training_windows(b, 4, 42, 1).window_ids
    assert len(sample_training_windows(b, None, 42, 0).features) == 20


def test_bandwidth_ablation_and_device():
    x = np.sin(np.arange(32000) * 0.2).astype("float32")
    cfg = FeatureConfig(common_bandwidth_hz=4000)
    assert np.isfinite(extract_features(x, cfg)).all()
    with pytest.raises(ValueError):
        extract_features(x, FeatureConfig(common_bandwidth_hz=18000))
    assert resolve_training_device("cpu").type == "cpu"


def test_cross_target_diagnostics_do_not_fill_unknown_labels():
    df = pd.DataFrame([dict(instance_id="i", target_id="a", y=1, prob=.8, source_cohort="xc"),
                       dict(instance_id="j", target_id="b", y=0, prob=.3, source_cohort="xc")])
    rows = cross_target_diagnostics(df)
    assert rows[0]["jointly_observed"] == 0
    assert rows[0]["mean_other_score"] is None
