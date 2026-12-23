"""Regression tests for BioCASE dataset-confounding fixes, grouping overlay v2.0.0, and XC-primary eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biocase_training.data.grouping_overlay import (
    GROUPING_OVERLAY_VERSION,
    build_grouping_overlay_from_frames,
    load_grouping_overlay,
)
from biocase_training.evaluation.confounding_eval import (
    assess_rwandan_cohort_adequacy,
    assign_rw_stream_key,
    evaluate_xc_primary_and_cross_source,
    select_xc_oof_thresholds,
    verify_rwandan_filename_tokens,
)
from biocase_training.evaluation.metrics import LockedTestGuardError


def _synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sm_rows = []
    sa_rows = []
    am_rows = []
    sh_rows = []

    def _add(
        iid: str,
        cat: str,
        site: str,
        ds: str,
        tag: str | None,
        role: str,
        fold: int,
        *,
        d_tok: str | None = None,
        t_tok: str | None = None,
        tail: str | None = None,
        sel: str | None = None,
        rec: str | None = None,
        rdate: str | None = None,
        loc: str | None = None,
        dur: float = 3.0,
        sr: int = 32000,
    ) -> None:
        sm_rows.append(
            {
                "instance_id": iid,
                "folder_category": cat,
                "source_site": site,
                "source_dataset": ds,
                "raw_source_tag": tag,
                "raw_date_token": d_tok,
                "raw_time_token": t_tok,
                "raw_tail_token": tail,
                "raw_selection_token": sel,
                "recordist": rec,
                "recording_date": rdate,
                "locality": loc,
                "has_embedded_tags": False,
                "has_sidecar_metadata": False,
                "formal_use_status": "permitted",
            }
        )
        sa_rows.append(
            {
                "instance_id": iid,
                "hard_group_id": f"hg_{iid}",
                "session_cluster_id": f"sc_{iid}",
                "split_group_id": f"sg_{iid}",
                "split_role": role,
                "development_fold": fold,
                "formal_use_status": "permitted",
                "possible_overlap_cross_split": tag in {"rwtrain", "rwtest"},
            }
        )
        am_rows.append(
            {
                "instance_id": iid,
                "native_sample_rate_hz": sr,
                "channels": 1,
                "codec_name": "pcm_s16le",
                "decoded_duration_s": dur,
            }
        )
        sh_rows.append({"instance_id": iid, "noise_floor_dbfs": -30.0})

    # RW Weaver: 12 clips all on ONE stream (240625 tail=56) + 1 44.1k anomaly
    for i in range(12):
        _add(
            f"wv_{i}",
            "village_weaver",
            "unknown",
            "unknown",
            "rwtest" if i < 2 else "rwtrain",
            "locked_test" if i == 0 else ("validation" if i == 1 else "train"),
            -1 if i == 0 else (i % 5),
            d_tok="240625",
            t_tok=f"0110{i:02d}",
            tail="56",
            sel=f"{i+1:02d}",
        )
    _add("wv_anom", "village_weaver", "unknown", "unknown", "rwtrain", "train", 0, d_tok="240502", t_tok="121514", tail="75", sel="130", sr=44100)

    # RW Quelea: cross-midnight tail=52 (240629 -> 240630) + tail=82 collision with bulbul
    _add("q_m1", "red_billed_quelea", "unknown", "unknown", "rwtrain", "train", 0, d_tok="240629", t_tok="235957", tail="52", sel="101")
    _add("q_m2", "red_billed_quelea", "unknown", "unknown", "rwtest", "validation", 1, d_tok="240630", t_tok="000003", tail="52", sel="102")
    _add("q_82", "red_billed_quelea", "unknown", "unknown", "rwtrain", "train", 2, d_tok="240719", t_tok="224515", tail="82", sel="15_01")

    # RW Bulbul: tail=82 (must NOT merge with q_82!) + 5 non-3s burst clips at 240629 20:58 with 5 distinct tails!
    _add("b_82", "common_bulbul", "unknown", "unknown", "rwtrain", "train", 3, d_tok="240629", t_tok="121304", tail="82", sel="01")
    for idx, (sec, tail, dur) in enumerate([(31, "32", 3.57), (35, "35", 1.96), (48, "19", 1.78), (50, "55", 2.07), (52, "91", 2.19)]):
        _add(
            f"b_burst_{idx}",
            "common_bulbul",
            "unknown",
            "unknown",
            "rwtest" if idx == 4 else "rwtrain",
            "locked_test" if idx == 0 else "train",
            -1 if idx == 0 else idx % 4,
            d_tok="240629",
            t_tok=f"2058{sec:02d}",
            tail=tail,
            sel=f"{193+idx}",
            dur=dur,
        )

    # XC: same recordist across ISO-8601 timestamp + year-only date + different dates
    _add("xc_1", "others", "xeno-canto", "xeno-canto", None, "train", 0, rec="Dries Van de Loock", rdate="2020", loc="Kasanka, Zambia", dur=25.0)
    _add("xc_2", "others", "xeno-canto", "xeno-canto", None, "validation", 2, rec="Dries Van de Loock", rdate="2020", loc="Kasanka, Zambia", dur=30.0)
    _add("xc_3", "common_bulbul", "xeno-canto", "xeno-canto", None, "train", 1, rec="Alice Smith", rdate="2026-06-07T13:03:03Z", loc="Park A, Ethiopia", dur=20.0)
    _add("xc_4", "common_bulbul", "xeno-canto", "xeno-canto", None, "train", 4, rec="Alice Smith", rdate="2026-06-07T14:00:00Z", loc="Park B, Ethiopia", dur=22.0)
    _add("xc_5", "red_billed_quelea", "xeno-canto", "xeno-canto", None, "train", 3, rec="Alice Smith", rdate="2025-01-01", loc="Park C, Kenya", dur=18.0)

    # ESC-50: clean negatives
    _add("esc_1", "background", "github_karolpiczak_esc50", "ESC-50", None, "train", 0, dur=5.0, sr=44100)

    return pd.DataFrame(sm_rows), pd.DataFrame(sa_rows), pd.DataFrame(am_rows), pd.DataFrame(sh_rows)


def test_rw_token_verification_and_burst_and_collision_rules() -> None:
    sm, sa, am, sh = _synthetic_frames()
    meta = sm.merge(sa, on="instance_id").merge(am, on="instance_id").merge(sh, on="instance_id")
    ver = verify_rwandan_filename_tokens(meta)
    assert ver["node_meaning_confirmed_by_source_metadata"] is False
    assert ver["status"] == "unverified_filename_tokens_only"
    assert "82" in ver["cross_species_tail_collisions"]
    assert "rw_stream:red_billed_quelea:tail=52" in ver["cross_midnight_streams"]
    assert len(ver["non_3s_burst_anomalies"]) == 5

    # Burst clips with distinct tails collapse into one burst key
    k1, b1 = assign_rw_stream_key("common_bulbul", "240629", "205831", "32", 3.57)
    k2, b2 = assign_rw_stream_key("common_bulbul", "240629", "205852", "91", 2.19)
    assert k1 == k2 == "rw_burst:common_bulbul:240629:2058"
    assert b1 == b2 == "unverified_non3s_burst_same_date_minute"

    # Cross-species same tail=82 must NOT merge
    kb, _ = assign_rw_stream_key("common_bulbul", "240629", "121304", "82", 3.0)
    kq, _ = assign_rw_stream_key("red_billed_quelea", "240719", "224515", "82", 3.0)
    assert kb != kq

    # Single-stream Weaver cohort MUST NOT claim leave-node-out support
    adeq = assess_rwandan_cohort_adequacy(meta)
    assert adeq["any_species_supports_verified_leave_node_out"] is False
    wv = adeq["per_species"]["village_weaver"]
    assert wv["leave_node_out_supported"] is False
    assert wv["adequacy_tier"] == "single_bulk_stream_insufficient_for_lno"
    assert wv["n_bulk_streams_ge_10"] == 1
    assert wv["n_non_32khz_anomalies"] == 1


def test_grouping_overlay_fixes_leakage_and_verifies_checksums(tmp_path: Path) -> None:
    sm, sa, am, sh = _synthetic_frames()
    ov_df, man = build_grouping_overlay_from_frames(
        sm,
        sa,
        am,
        sh,
        parent_release_id="syn_rel",
        parent_manifest_sha256="a" * 64,
        xc_grouping_mode="recordist_and_session",
        n_folds=3,
        seed=202604,
    )
    assert man["grouping_overlay_version"] == GROUPING_OVERLAY_VERSION
    assert man["locked_test_labels_accessed"] is False
    assert man["rw_tail_token_verification_status"] == "unverified_filename_token_no_source_metadata"

    g_by_id = dict(zip(ov_df["instance_id"], ov_df["overlay_group_id"]))
    gs_by_id = dict(zip(ov_df["instance_id"], ov_df["overlay_xc_session_group_id"]))

    # Cross-midnight quelea tail=52 grouped together
    assert g_by_id["q_m1"] == g_by_id["q_m2"]
    # Species-scoped tail=82 collision NOT merged
    assert g_by_id["q_82"] != g_by_id["b_82"]
    # Bulbul non-3s burst grouped together despite 5 distinct tail tokens
    assert len({g_by_id[f"b_burst_{i}"] for i in range(5)}) == 1
    # All 12 Weaver stream clips grouped together (separate from 44.1k tail=75 anomaly)
    assert len({g_by_id[f"wv_{i}"] for i in range(12)}) == 1
    assert g_by_id["wv_0"] != g_by_id["wv_anom"]
    # XC ISO-8601 + year-only session grouping fixed
    assert gs_by_id["xc_1"] == gs_by_id["xc_2"]
    assert gs_by_id["xc_3"] == gs_by_id["xc_4"]
    assert gs_by_id["xc_3"] != gs_by_id["xc_5"]  # session_only does NOT merge different dates
    # Recordist-aware primary overlay merges xc_3, xc_4, xc_5
    assert g_by_id["xc_3"] == g_by_id["xc_4"] == g_by_id["xc_5"]

    # Zero leakage in overlay dev folds and proposed_v2 split
    assert man["leakage_comparison"]["after_dev_overlay_folds_measured_on_overlay_group"]["groups_crossing_dev_fold"] == 0
    assert man["leakage_comparison"]["after_proposed_v2_split_measured_on_overlay_group"]["groups_crossing_split_role"] == 0
    assert man["leakage_comparison"]["before_v1_split_measured_on_overlay_group"]["groups_crossing_split_role"] > 0

    # Shares rwtrain/rwtest & v1 locked_test flagged accurately
    wv_row = ov_df[ov_df["instance_id"] == "wv_2"].iloc[0]
    assert bool(wv_row["shares_rwtrain_and_rwtest"]) is True
    assert bool(wv_row["shares_overlay_group_with_v1_locked_test"]) is True

    # Test load_grouping_overlay integrity check & parent release mismatch rejection
    ov_dir = tmp_path / "ov"
    ov_dir.mkdir()
    pq_p = ov_dir / "overlay_group_assignments.parquet"
    ov_df.to_parquet(pq_p, index=False)
    from biocase_training.registry.run_registry import sha256_file

    man_disk = {
        "grouping_overlay_version": GROUPING_OVERLAY_VERSION,
        "parent_dataset_manifest_sha256": "a" * 64,
        "artifacts_sha256": {"overlay_group_assignments.parquet": sha256_file(pq_p)},
    }
    (ov_dir / "overlay_manifest.json").write_text(json.dumps(man_disk), encoding="utf-8")
    loaded_df, _ = load_grouping_overlay(ov_dir, expected_parent_manifest_sha256="a" * 64)
    assert len(loaded_df) == len(ov_df)
    with pytest.raises(ValueError, match="parent_dataset_manifest_sha256 mismatch"):
        load_grouping_overlay(ov_dir, expected_parent_manifest_sha256="b" * 64)


def test_xc_primary_thresholds_independent_of_rw_and_esc50_and_blocks_locked_test() -> None:
    rows = []
    # XC: 2 folds, clear signal for 3 targets
    for fold in (0, 1):
        for i in range(10):
            y = 1 if i < 5 else 0
            p = 0.85 if y == 1 else 0.15
            for tid in ("common_bulbul", "red_billed_quelea", "village_weaver"):
                rows.append(
                    {
                        "instance_id": f"xc_f{fold}_{i}",
                        "split_group_id": f"sg_xc_f{fold}_{i}",
                        "development_fold": fold,
                        "split_role": "train" if fold == 0 else "validation",
                        "source_cohort": "xeno-canto",
                        "target_id": tid,
                        "y": y,
                        "prob": p + (0.01 if i % 2 == 0 else -0.01),
                        "decoded_duration_s": 20.0,
                    }
                )
    # RW positives & ESC-50 negatives
    for i in range(10):
        rows.append(
            {
                "instance_id": f"rw_{i}",
                "split_group_id": "sg_rw_stream",
                "development_fold": 0,
                "split_role": "train",
                "source_cohort": "rwtrain" if i < 7 else "rwtest",
                "target_id": "village_weaver",
                "y": 1,
                "prob": 0.90 if i < 8 else 0.10,
                "decoded_duration_s": 3.0,
                "rw_stream_key": "rw_stream:village_weaver:tail=56",
            }
        )
        rows.append(
            {
                "instance_id": f"esc_{i}",
                "split_group_id": f"sg_esc_{i}",
                "development_fold": 0,
                "split_role": "train",
                "source_cohort": "esc50",
                "target_id": "village_weaver",
                "y": 0,
                "prob": 0.95 if i == 0 else 0.05,
                "decoded_duration_s": 5.0,
                "esc50_class_id": 42 if i == 0 else 10,
            }
        )

    df_a = pd.DataFrame(rows)
    df_b = df_a.copy()
    # Flip EVERY RW and ESC-50 score to extreme adversarial values — XC thresholds MUST remain identical!
    df_b.loc[df_b["source_cohort"].isin(["rwtrain", "rwtest", "esc50"]), "prob"] = 0.99

    th_a = select_xc_oof_thresholds(df_a, method="max_f1")
    th_b = select_xc_oof_thresholds(df_b, method="max_f1")
    assert th_a["deployment_thresholds"] == th_b["deployment_thresholds"]
    assert th_a["nested_oof_thresholds_by_target_fold"] == th_b["nested_oof_thresholds_by_target_fold"]

    ev = evaluate_xc_primary_and_cross_source(
        df_a,
        threshold_method="max_f1",
        rw_stream_col="rw_stream_key",
        esc50_class_col="esc50_class_id",
        bootstrap_replicates=20,
    )
    assert ev["primary_within_xc"]["is_headline_metric"] is True
    assert ev["cross_source_rwandan_recall"]["is_headline_metric"] is False
    assert ev["cross_source_esc50_false_positives"]["is_headline_metric"] is False
    assert ev["secondary_pooled_diagnostic"]["is_headline_metric"] is False

    rw_wv = ev["cross_source_rwandan_recall"]["per_target"]["village_weaver"]
    assert rw_wv["recall"] == pytest.approx(0.8)
    assert rw_wv["leave_node_out_supported"] is False
    assert rw_wv["stream_breakdown"]["n_streams"] == 1

    esc_wv = ev["cross_source_esc50_false_positives"]["per_target"]["village_weaver"]
    assert esc_wv["fp"] == 1
    assert esc_wv["false_positive_rate"] == pytest.approx(0.1)
    assert esc_wv["top_fp_esc50_classes"] == {"42": 1}

    # locked_test MUST fail closed
    bad = df_a.copy()
    bad.loc[0, "split_role"] = "locked_test"
    with pytest.raises(LockedTestGuardError):
        select_xc_oof_thresholds(bad)
    with pytest.raises(LockedTestGuardError):
        evaluate_xc_primary_and_cross_source(bad)
