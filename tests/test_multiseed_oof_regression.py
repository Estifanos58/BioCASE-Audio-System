"""Regression and integration tests for multi-seed OOF aggregation, XC coverage, and mmap safety."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.training.mil_runner import (
    BagTensorSample,
    MILTrainConfig,
    _predict_bags_chunked_mean,
    aggregate_multi_seed_oof,
    build_baseline_oof_audit,
    run_multi_seed_mil_cv,
    validate_baseline_before_training,
    validate_baseline_oof_against_eval,
)


def _policy_hashes() -> dict[str, str]:
    return {
        "training_label_policy": "t_hash",
        "development_cv_policy": "cv_hash",
        "selection_policy": "sel_hash",
        "shortcut_policy": "sc_hash",
        "exposure_policy": "exp_hash",
    }


def _make_cfg(tmp_path: Path, **overrides) -> MILTrainConfig:
    defaults = dict(
        experiment_id="reg_test",
        model_family="crnn_mil",
        pooling_mode="mean",
        epochs=1,
        batch_size_bags=4,
        learning_rate=1e-3,
        weight_decay=1e-4,
        seed=202604,
        spec_augment_train_only=False,
        dataset_release_id="rel_test",
        dataset_manifest_sha256="man_sha",
        dataset_schema_version="1.4",
        split_fold_protocol="option_a_five_fold_combined_train_validation",
        policy_versions_and_hashes=_policy_hashes(),
        grouping_overlay_version="2.1.0",
        overlay_manifest_sha256="ov_sha",
        group_key="overlay_group_id",
        fold_col="overlay_development_fold",
        primary_metric="within_xc_macro_average_precision",
        threshold_source="xeno-canto_oof_only",
        bootstrap_replicates=100,
    )
    defaults.update(overrides)
    return MILTrainConfig(**defaults)


def _make_seed_oof_df(probs_offset: float = 0.0) -> pd.DataFrame:
    """Create a realistic single-seed OOF containing XC (rw_stream_key=NaN), ESC-50 (NaN), and RW (non-null)."""
    rows = []
    for fld in range(5):
        for label in (0, 1):
            iid = f"xc_f{fld}_y{label}"
            for t_idx, tid in enumerate(DEFAULT_TARGETS):
                y = label if t_idx % 2 == 0 else (1 - label)
                rows.append(
                    {
                        "instance_id": iid,
                        "split_group_id": f"grp_{iid}",
                        "development_fold": fld,
                        "v1_split_group_id": f"v1_{iid}",
                        "v1_development_fold": fld,
                        "overlay_group_id": f"grp_{iid}",
                        "overlay_development_fold": fld,
                        "split_role": "train" if fld < 4 else "validation",
                        "source_cohort": "xeno-canto",
                        "target_id": tid,
                        "y": y,
                        "prob": min(1.0, max(0.0, (0.2 + 0.6 * y) + probs_offset)),
                        "in_training_scope": True,
                        "decoded_duration_s": 3.0,
                        "possible_overlap_cross_split": False,
                        "n_windows": 2,
                    }
                )
    # Cross-source ESC-50 row (rw_stream_key omitted -> NaN)
    rows.append(
        {
            "instance_id": "esc_0",
            "split_group_id": "grp_esc_0",
            "development_fold": 0,
            "v1_split_group_id": "v1_esc_0",
            "v1_development_fold": 0,
            "overlay_group_id": "grp_esc_0",
            "overlay_development_fold": 0,
            "split_role": "train",
            "source_cohort": "esc50",
            "target_id": DEFAULT_TARGETS[0],
            "y": 0,
            "prob": min(1.0, max(0.0, 0.1 + probs_offset)),
            "in_training_scope": False,
            "decoded_duration_s": 5.0,
            "possible_overlap_cross_split": False,
            "n_windows": 3,
        }
    )
    # Cross-source RW row (rw_stream_key non-null!)
    rows.append(
        {
            "instance_id": "rw_0",
            "split_group_id": "grp_rw_0",
            "development_fold": 1,
            "v1_split_group_id": "v1_rw_0",
            "v1_development_fold": 1,
            "overlay_group_id": "grp_rw_0",
            "overlay_development_fold": 1,
            "rw_stream_key": "rw_stream_alpha",
            "split_role": "validation",
            "source_cohort": "rwtrain",
            "target_id": DEFAULT_TARGETS[0],
            "y": 1,
            "prob": min(1.0, max(0.0, 0.9 + probs_offset)),
            "in_training_scope": False,
            "decoded_duration_s": 3.0,
            "possible_overlap_cross_split": False,
            "n_windows": 2,
        }
    )
    return pd.DataFrame(rows)


def _make_baseline_and_audit(xc_oof: pd.DataFrame, cfg: MILTrainConfig) -> tuple[pd.DataFrame, dict]:
    bdf = xc_oof[xc_oof["source_cohort"] == "xeno-canto"].copy()
    bdf["prob"] = 0.5
    audit = build_baseline_oof_audit(
        bdf,
        baseline_id="within_xc_duration_only",
        baseline_config={"features_used": {"categorical": [], "numeric": ["decoded_duration_s"]}},
        dataset_release_id=cfg.dataset_release_id,
        dataset_manifest_sha256=cfg.dataset_manifest_sha256,
        dataset_schema_version=cfg.dataset_schema_version,
        policy_versions_and_hashes=dict(cfg.policy_versions_and_hashes),
        grouping_overlay_version=cfg.grouping_overlay_version,
        overlay_manifest_sha256=cfg.overlay_manifest_sha256,
        group_key=cfg.group_key,
        fold_col=cfg.fold_col,
    )
    return bdf, audit


def test_multiseed_aggregation_preserves_xc_and_esc50_when_rw_stream_key_present():
    """Exact regression test for the Kaggle Phase 4 bug where groupby dropped NaN rw_stream_key rows."""
    s1 = _make_seed_oof_df(-0.05)
    s2 = _make_seed_oof_df(0.0)
    s3 = _make_seed_oof_df(0.05)

    # Confirm the fixture reproduces the exact pandas dropna trap.
    assert s1["rw_stream_key"].isna().sum() > 0
    assert s1["rw_stream_key"].notna().sum() == 1

    agg = aggregate_multi_seed_oof([s1, s2, s3], seeds=[202604, 202605, 202606])
    assert len(agg) == len(s1)
    assert agg["source_cohort"].value_counts().to_dict() == s1["source_cohort"].value_counts().to_dict()
    assert (agg["source_cohort"] == "xeno-canto").sum() == 30
    assert (agg["source_cohort"] == "esc50").sum() == 1
    assert (agg["source_cohort"] == "rwtrain").sum() == 1
    assert agg.loc[agg["instance_id"] == "rw_0", "rw_stream_key"].iloc[0] == "rw_stream_alpha"
    assert agg.loc[agg["source_cohort"] == "xeno-canto", "rw_stream_key"].isna().all()
    # Mean probability matches exact average of the three seeds.
    merged = s2[["instance_id", "target_id", "prob"]].merge(
        agg[["instance_id", "target_id", "prob"]], on=["instance_id", "target_id"], suffixes=("_s2", "_agg")
    )
    assert np.allclose(merged["prob_s2"], merged["prob_agg"], atol=1e-12)


def test_multiseed_aggregation_rejects_missing_duplicate_and_conflicting_rows():
    s1 = _make_seed_oof_df(0.0)
    s2 = _make_seed_oof_df(0.01)

    with pytest.raises(ValueError, match="keys do not match"):
        aggregate_multi_seed_oof([s1, s2.iloc[:-1]], seeds=[1, 2])

    dup = pd.concat([s2, s2.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_multi_seed_oof([s1, dup], seeds=[1, 2])

    bad_cohort = s2.copy()
    bad_cohort.loc[bad_cohort["instance_id"] == "xc_f0_y0", "source_cohort"] = "esc50"
    with pytest.raises(ValueError, match="metadata column 'source_cohort' conflicts"):
        aggregate_multi_seed_oof([s1, bad_cohort], seeds=[1, 2])

    bad_fold = s2.copy()
    bad_fold.loc[0, "development_fold"] = 4
    with pytest.raises(ValueError, match="metadata column 'development_fold' conflicts"):
        aggregate_multi_seed_oof([s1, bad_fold], seeds=[1, 2])

    bad_prob = s2.copy()
    bad_prob.loc[0, "prob"] = 1.5
    with pytest.raises(ValueError, match="invalid"):
        aggregate_multi_seed_oof([s1, bad_prob], seeds=[1, 2])


def test_multiseed_aggregation_strict_schema_validation():
    """Verify schema consistency: missing column, unexpected column, dtype mismatch, nullable, and valid."""
    s1 = _make_seed_oof_df(-0.02)
    s2 = _make_seed_oof_df(0.02)

    # 1. Missing metadata column in one seed MUST fail closed (never silently dropped by intersection).
    missing_col = s2.drop(columns=["rw_stream_key"])
    with pytest.raises(ValueError, match="schema does not match.*missing=\\['rw_stream_key'\\]"):
        aggregate_multi_seed_oof([s1, missing_col], seeds=[1, 2])

    # 2. Additional unexpected column in one seed (or all seeds) MUST fail closed.
    extra_one = s2.copy()
    extra_one["unexpected_debug_col"] = "x"
    with pytest.raises(ValueError, match="unexpected column"):
        aggregate_multi_seed_oof([s1, extra_one], seeds=[1, 2])

    extra_both_a = s1.copy()
    extra_both_b = s2.copy()
    extra_both_a["unexpected_debug_col"] = 1
    extra_both_b["unexpected_debug_col"] = 1
    with pytest.raises(ValueError, match="unexpected column"):
        aggregate_multi_seed_oof([extra_both_a, extra_both_b], seeds=[1, 2])

    # 3. Different dtype families for the same column MUST fail closed.
    bad_dtype = s2.copy()
    bad_dtype["development_fold"] = bad_dtype["development_fold"].astype(str)
    with pytest.raises(ValueError, match="dtype family"):
        aggregate_multi_seed_oof([s1, bad_dtype], seeds=[1, 2])

    bad_bool_dtype = s2.copy()
    bad_bool_dtype["in_training_scope"] = bad_bool_dtype["in_training_scope"].astype(int)
    with pytest.raises(ValueError, match="dtype family"):
        aggregate_multi_seed_oof([s1, bad_bool_dtype], seeds=[1, 2])

    # 4. All-null nullable metadata values are preserved consistently across seeds.
    null_a = s1.copy()
    null_b = s2.copy()
    null_a["rw_stream_key"] = None
    null_b["rw_stream_key"] = None
    agg_null = aggregate_multi_seed_oof([null_a, null_b], seeds=[1, 2])
    assert "rw_stream_key" in agg_null.columns
    assert agg_null["rw_stream_key"].isna().all()
    assert len(agg_null) == len(s1)

    # 5. Consistent valid schemas pass cleanly and retain every metadata column.
    agg_ok = aggregate_multi_seed_oof([s1, s2], seeds=[1, 2])
    assert set(agg_ok.columns) == set(s1.columns)
    assert len(agg_ok) == len(s1)


def test_validate_baseline_oof_reports_observed_cohorts_when_xc_missing(tmp_path):
    cfg = _make_cfg(tmp_path)
    full = _make_seed_oof_df(0.0)
    bdf, audit = _make_baseline_and_audit(full, cfg)

    # Valid aggregated OOF passes cleanly even with non-XC rows present.
    merged = validate_baseline_oof_against_eval(
        full,
        bdf,
        audit,
        cfg.dataset_manifest_sha256,
        cfg.dataset_release_id,
        cfg.dataset_schema_version,
        dict(cfg.policy_versions_and_hashes),
        expected_overlay_manifest_sha256=cfg.overlay_manifest_sha256,
        expected_grouping_overlay_version=cfg.grouping_overlay_version,
    )
    assert set(merged["source_cohort"].astype(str)) == {"xeno-canto"}

    # Zero XC rows fails with informative observed_source_cohorts diagnostic.
    rw_only = full[full["source_cohort"] != "xeno-canto"].copy()
    with pytest.raises(ValueError, match="observed_source_cohorts"):
        validate_baseline_oof_against_eval(
            rw_only,
            bdf,
            audit,
            cfg.dataset_manifest_sha256,
            cfg.dataset_release_id,
            cfg.dataset_schema_version,
            dict(cfg.policy_versions_and_hashes),
            expected_overlay_manifest_sha256=cfg.overlay_manifest_sha256,
            expected_grouping_overlay_version=cfg.grouping_overlay_version,
        )

    # Partial XC coverage fails with extra/missing key diagnostics.
    partial = full[full["instance_id"] != "xc_f0_y0"].copy()
    with pytest.raises(ValueError, match="coverage mismatch: missing=0, extra=3"):
        validate_baseline_oof_against_eval(
            partial,
            bdf,
            audit,
            cfg.dataset_manifest_sha256,
            cfg.dataset_release_id,
            cfg.dataset_schema_version,
            dict(cfg.policy_versions_and_hashes),
            expected_overlay_manifest_sha256=cfg.overlay_manifest_sha256,
            expected_grouping_overlay_version=cfg.grouping_overlay_version,
        )

    # Non-XC contamination in baseline is rejected even when its own audit matches.
    bad_base = full.copy()
    bad_base["prob"] = 0.5
    bad_audit = build_baseline_oof_audit(
        bad_base,
        baseline_id="within_xc_duration_only",
        baseline_config={"features_used": {"categorical": [], "numeric": ["decoded_duration_s"]}},
        dataset_release_id=cfg.dataset_release_id,
        dataset_manifest_sha256=cfg.dataset_manifest_sha256,
        dataset_schema_version=cfg.dataset_schema_version,
        policy_versions_and_hashes=dict(cfg.policy_versions_and_hashes),
        grouping_overlay_version=cfg.grouping_overlay_version,
        overlay_manifest_sha256=cfg.overlay_manifest_sha256,
        group_key=cfg.group_key,
        fold_col=cfg.fold_col,
    )
    with pytest.raises(ValueError, match="non-xeno-canto"):
        validate_baseline_oof_against_eval(
            full,
            bad_base,
            bad_audit,
            cfg.dataset_manifest_sha256,
            cfg.dataset_release_id,
            cfg.dataset_schema_version,
            dict(cfg.policy_versions_and_hashes),
            expected_overlay_manifest_sha256=cfg.overlay_manifest_sha256,
            expected_grouping_overlay_version=cfg.grouping_overlay_version,
        )


def _make_sample(
    iid: str,
    fold: int,
    cohort: str,
    y_vec: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    *,
    features: np.ndarray | None = None,
    rw_stream_key: str | None = None,
) -> BagTensorSample:
    feats = features if features is not None else np.zeros((2, 8, 10), dtype=np.float32)
    return BagTensorSample(
        instance_id=iid,
        split_group_id=f"grp_{iid}",
        hard_group_id=f"hgrp_{iid}",
        session_cluster_id=f"ses_{iid}",
        split_role="train" if fold % 2 == 0 else "validation",
        development_fold=fold,
        source_cohort=cohort,
        features=feats,
        y=y_vec.astype(np.float32),
        mask=train_mask.astype(np.float32),
        weights=np.ones(len(DEFAULT_TARGETS), dtype=np.float32),
        decoded_duration_s=3.0,
        possible_overlap_cross_split=False,
        window_ids=(f"{iid}_w0", f"{iid}_w1"),
        window_starts_s=(0.0, 1.5),
        window_ends_s=(1.5, 3.0),
        overlay_group_id=f"grp_{iid}",
        overlay_development_fold=fold,
        rw_stream_key=rw_stream_key,
        v1_split_group_id=f"v1_{iid}",
        v1_development_fold=fold,
        eval_y=y_vec.astype(np.float32),
        eval_mask=eval_mask.astype(np.float32),
    )


def test_pretraining_validation_blocks_zero_xc_eval_mask_before_training(tmp_path):
    cfg = _make_cfg(tmp_path)
    full = _make_seed_oof_df(0.0)
    bdf, audit = _make_baseline_and_audit(full, cfg)
    zero_xc = [
        _make_sample(
            "xc_0",
            0,
            "xeno-canto",
            np.array([1.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([0.0, 0.0, 0.0]),
        ),
        _make_sample(
            "rw_0",
            1,
            "rwtrain",
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            rw_stream_key="rw_s1",
        ),
    ]
    with pytest.raises(ValueError, match="zero xeno-canto evaluation rows"):
        validate_baseline_before_training(zero_xc, cfg, bdf, audit)


def test_predict_bags_chunked_mean_handles_readonly_memmap_without_warning(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TinyMeanMIL(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8 * 10, len(DEFAULT_TARGETS))

        def forward_window_logits(self, x, valid_mask=None):
            b, n, f, t = x.shape
            return self.fc(x.reshape(b, n, f * t))

    arr_path = tmp_path / "feats.npy"
    data = np.linspace(-0.5, 0.5, num=5 * 8 * 10, dtype=np.float32).reshape(5, 8, 10)
    np.save(arr_path, data)
    mm = np.load(arr_path, mmap_mode="r")
    assert not mm.flags.writeable

    sample = _make_sample(
        "xc_mm",
        0,
        "xeno-canto",
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        features=mm,
    )
    model = TinyMeanMIL().eval()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        probs, weights, win_probs = _predict_bags_chunked_mean(model, [sample], window_chunk_size=2, device=torch.device("cpu"))
    non_writable_warnings = [w for w in caught if "not writable" in str(w.message)]
    assert non_writable_warnings == []
    assert probs.shape == (1, len(DEFAULT_TARGETS))
    assert np.all(np.isfinite(probs))
    assert weights[0].shape == (5,)
    assert win_probs[0] is not None and win_probs[0].shape == (5, len(DEFAULT_TARGETS))


def test_end_to_end_multi_seed_cv_preserves_xc_and_passes_baseline_validation(tmp_path):
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TinyCRNNStub(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8 * 10, len(DEFAULT_TARGETS))

        def forward(self, x, valid_mask=None):
            b, n, f, t = x.shape
            wl = self.fc(x.reshape(b, n, f * t))
            if valid_mask is not None:
                m = valid_mask.unsqueeze(-1).float()
                bag_logit = (wl * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            else:
                bag_logit = wl.mean(dim=1)
            return bag_logit, wl

        def forward_window_logits(self, x, valid_mask=None):
            b, n, f, t = x.shape
            return self.fc(x.reshape(b, n, f * t))

    rng = np.random.default_rng(7)
    samples: list[BagTensorSample] = []
    for fld in range(5):
        for label in (0, 1):
            y_vec = np.array([label, 1 - label, label], dtype=np.float32)
            feats = (rng.normal(0.0, 0.2, size=(2, 8, 10)) + (0.5 if label else -0.5)).astype(np.float32)
            samples.append(
                _make_sample(
                    f"xc_f{fld}_y{label}",
                    fld,
                    "xeno-canto",
                    y_vec,
                    np.ones(3, dtype=np.float32),
                    np.ones(3, dtype=np.float32),
                    features=feats,
                )
            )
    # Cross-source eval-only cohorts: ESC-50 (rw_stream_key=None) and RW (rw_stream_key set).
    samples.append(
        _make_sample(
            "esc_eval",
            0,
            "esc50",
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.ones(3, dtype=np.float32),
            features=rng.normal(-0.5, 0.1, size=(2, 8, 10)).astype(np.float32),
        )
    )
    samples.append(
        _make_sample(
            "rw_eval",
            1,
            "rwtrain",
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.array([1.0, 0.0, 0.0], dtype=np.float32),
            features=rng.normal(0.5, 0.1, size=(2, 8, 10)).astype(np.float32),
            rw_stream_key="rw_stream_1",
        )
    )

    cfg = _make_cfg(tmp_path)
    xc_oof_rows = []
    for b in samples:
        if b.source_cohort != "xeno-canto":
            continue
        for c, tid in enumerate(DEFAULT_TARGETS):
            xc_oof_rows.append(
                {
                    "instance_id": b.instance_id,
                    "target_id": tid,
                    "split_group_id": b.overlay_group_id,
                    "development_fold": b.overlay_development_fold,
                    "split_role": b.split_role,
                    "source_cohort": b.source_cohort,
                    "y": int(b.eval_y[c]),
                    "prob": 0.5,
                }
            )
    bdf, audit = _make_baseline_and_audit(pd.DataFrame(xc_oof_rows), cfg)

    out_dir = tmp_path / "ms_run"
    summary = run_multi_seed_mil_cv(
        samples,
        TinyCRNNStub,
        cfg,
        [202604, 202605],
        out_dir,
        resume=False,
        baseline_oof_df=bdf,
        baseline_audit=audit,
        practical_delta_macro_ap=0.02,
    )
    agg_oof = pd.read_parquet(summary["oof_predictions_path"])
    assert (agg_oof["source_cohort"] == "xeno-canto").sum() == 30
    assert (agg_oof["source_cohort"] == "esc50").sum() == 3
    assert (agg_oof["source_cohort"] == "rwtrain").sum() == 1
    assert summary["within_xc_macro_average_precision"] is not None
    assert summary["headline_evaluation_protocol"] == "within_xc_primary_separate_cross_source_v2"
    assert summary["within_cohort_shortcut_comparison"]["cohort"] == "xeno-canto"
    assert summary["within_cohort_shortcut_comparison"]["baseline_id"] == "within_xc_duration_only"
    assert (out_dir / "cv_summary.json").is_file()
    assert (out_dir / "multi_seed_summary.json").is_file()
