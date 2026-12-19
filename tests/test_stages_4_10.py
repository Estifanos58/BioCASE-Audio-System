"""Comprehensive tests for BioCASE Pipeline Stages 4, 5a, 6, 7, 5b, 8, 9, and 10."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from click.testing import CliRunner

from biocase_pipeline.cli import main as cli_main
from biocase_pipeline.config import compute_config_hash, load_config
from biocase_pipeline.stages.stage0 import run_stage0
from biocase_pipeline.stages.stage1 import run_stage1
from biocase_pipeline.stages.stage2 import run_stage2
from biocase_pipeline.stages.stage3 import run_stage3
from biocase_pipeline.stages.stage4 import run_stage4
from biocase_pipeline.stages.stage5a import run_stage5a
from biocase_pipeline.stages.stage5b import BIRDNET_TARGET_LABELS, _BirdNETRunner, run_stage5b
from biocase_pipeline.stages.stage6 import run_stage6
from biocase_pipeline.stages.stage7 import run_stage7
from biocase_pipeline.stages.stage8 import run_stage8
from biocase_pipeline.stages.stage9 import run_stage9
from biocase_pipeline.stages.stage10 import run_stage10


def _write_chirp_wav(
    path: Path,
    sr: int = 32000,
    dur_s: float = 3.5,
    f0: float = 2200.0,
    f1: float = 4800.0,
    amp: float = 0.35,
    channels: int = 1,
    antiphase: bool = False,
    quiet_prefix_s: float = 0.0,
    rich_sweep: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / sr
    if rich_sweep:
        # Distinct time-varying syllables across the full duration for reliable offset constellation landmarks
        inst_f = f0 + 1800.0 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.45 * t)) + 350.0 * np.sin(2.0 * math.pi * 4.2 * t)
        phase = 2.0 * math.pi * np.cumsum(inst_f) / sr
        env = 0.25 + 0.75 * np.maximum(0.0, np.sin(2.0 * math.pi * 1.7 * t))
        sig = amp * env * (0.65 * np.sin(phase) + 0.35 * np.sin(1.6 * phase))
    else:
        sig = amp * (
            0.65 * np.sin(2.0 * math.pi * f0 * t)
            + 0.25 * np.sin(2.0 * math.pi * (f1 + 250.0 * np.sin(2.0 * math.pi * 3.0 * t)) * t)
            + 0.10 * np.sin(2.0 * math.pi * (f1 * 1.45) * t)
        )
    if quiet_prefix_s > 0.0:
        nq = min(n, int(round(sr * quiet_prefix_s)))
        sig[:nq] *= 0.02
    if channels == 1:
        data = sig.astype(np.float32)
    else:
        right = -sig if antiphase else 0.85 * sig
        data = np.stack([sig, right], axis=1).astype(np.float32)
    sf.write(str(path), data, sr, subtype="PCM_16")


def _write_approved_config(
    tmp_path: Path,
    ds_root: Path,
    out_root: Path,
    provenance_csv: Path | None = None,
    localized_csv: Path | None = None,
    config_status: str = "owner_approved",
    auto_near_dup: bool = False,
    rwandan_enabled: bool = False,
    rwandan_csv: Path | None = None,
    max_comp_frac: float = 0.50,
    max_comp_overall: int = 50,
    train_frac: float | None = 0.6,
    val_frac: float | None = 0.2,
    test_frac: float | None = 0.2,
    dev_folds: int | None = 3,
    seed: int | None = 42,
) -> tuple[Any, dict[str, Any], str, Path]:
    import yaml

    raw: dict[str, Any] = {
        "schema_version": "1.4",
        "dataset_version": "1.0.0",
        "config_status": config_status,
        "paths": {
            "primary_root": ds_root.as_posix(),
            "output_root": out_root.as_posix(),
            "external_provenance_manifest": provenance_csv.as_posix() if provenance_csv else None,
            "localized_annotations_manifest": localized_csv.as_posix() if localized_csv else None,
        },
        "corpus": {
            "structure": "single_unified_root_with_source_provided_category_folders",
        },
        "formal_use": {
            "status_enum": ["permitted", "pending", "not_permitted", "unknown"],
            "allowed_statuses_for_formal_splits": ["permitted"],
            "default_status_without_manifest": "unknown",
        },
        "identity": {"relative_path_format": "posix"},
        "processing": {
            "duplicate_analysis": {
                "fingerprint_min_score": 0.25,
                "confirmation_min_corr": 0.70,
                "minimum_clip_duration_s": 0.5,
                "auto_near_duplicate_hard_links": auto_near_dup,
            }
        },
        "rwandan_model": {
            "enabled": rwandan_enabled,
            "external_predictions_path": rwandan_csv.as_posix() if rwandan_csv else None,
        },
        "splits": {
            "train_fraction": train_frac,
            "validation_fraction": val_frac,
            "locked_test_fraction": test_frac,
            "development_fold_count": dev_folds,
            "random_seed": seed,
            "component_guard": {
                "max_fraction_of_any_target_class": max_comp_frac,
                "max_instances_overall": max_comp_overall,
            },
        },
        "evaluation": {
            "candidate_window_lengths_s": [1.0, 1.5, 2.0, 3.0],
            "teacher_context_window_s": 5.0,
        },
    }
    cfg_path = tmp_path / "dataset_v1_test.yaml"
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg, loaded_raw = load_config(cfg_path)
    return cfg, loaded_raw, compute_config_hash(loaded_raw), cfg_path


class _MockModelRunner:
    """Deterministic window-level model mock keyed by instance_id/window_index or substring."""

    def __init__(self, target_map: dict[str, str], scores_by_file_sub: dict[str, dict[str, float]], non_target: dict[str, tuple[str, float]] | None = None) -> None:
        self.target_map = target_map
        self.scores_by_file_sub = scores_by_file_sub
        self.non_target = non_target or {}
        self.current_tag = ""

    def set_tag(self, tag: str) -> None:
        self.current_tag = tag

    def predict_batch(self, chunks: list[np.ndarray]) -> list[dict[str, Any]]:
        # NOTE: Tests use predict_batch via patched runner or per-file subclass
        return [
            {
                "target_scores": {t: 0.0 for t in self.target_map},
                "top_raw_class": "none",
                "top_raw_confidence": 0.01,
            }
            for _ in chunks
        ]


def test_stage4_duplicates_offset_near_dup_policy_and_session_evidence(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # Exact duplicate pair + cross-class copy + offset excerpt + shared session vs weak shared date only
    q1 = ds_root / "red_billed_quelea/quelea__xc__XC1001.wav"
    q2 = ds_root / "red_billed_quelea/quelea__xc__XC1001_copy.wav"
    w_conflict = ds_root / "village_weaver/weaver__xc__XC1001_wrongfolder.wav"
    q_crop = ds_root / "red_billed_quelea/quelea__xc__XC1002_crop.wav"
    b1 = ds_root / "common_bulbul/bulbul__xc__XC2001.wav"
    b2 = ds_root / "common_bulbul/bulbul__xc__XC2002.wav"
    bg_date_only = ds_root / "background/background__esc50__1-100210-B-36.wav"

    _write_chirp_wav(q1, sr=32000, dur_s=3.5, f0=2100.0, f1=4200.0, rich_sweep=True)
    q2.parent.mkdir(parents=True, exist_ok=True)
    q2.write_bytes(q1.read_bytes())  # Exact byte copy
    w_conflict.parent.mkdir(parents=True, exist_ok=True)
    w_conflict.write_bytes(q1.read_bytes())  # Exact byte copy under DIFFERENT species folder!

    # Create a 2.0s offset crop starting at +0.75s from q1
    data_q1, sr_q1 = sf.read(str(q1), dtype="float32")
    crop_data = data_q1[int(0.75 * sr_q1) : int(2.75 * sr_q1)]
    q_crop.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(q_crop), crop_data, sr_q1, subtype="PCM_16")

    _write_chirp_wav(b1, sr=32000, dur_s=2.5, f0=1700.0, f1=3100.0)
    _write_chirp_wav(b2, sr=32000, dur_s=2.5, f0=1900.0, f1=3600.0)
    _write_chirp_wav(bg_date_only, sr=44100, dur_s=2.5, f0=400.0, f1=700.0)

    prov_csv = tmp_path / "provenance.csv"
    pd.DataFrame(
        [
            {"relative_path": "red_billed_quelea/quelea__xc__XC1001.wav", "formal_use_status": "permitted", "source_recording_id": "XC1001", "recordist": "Alice", "recording_date": "2024-05-01", "locality": "Kigali Farm"},
            {"relative_path": "red_billed_quelea/quelea__xc__XC1001_copy.wav", "formal_use_status": "permitted", "source_recording_id": "XC1001", "recordist": "Alice", "recording_date": "2024-05-01", "locality": "Kigali Farm"},
            {"relative_path": "village_weaver/weaver__xc__XC1001_wrongfolder.wav", "formal_use_status": "permitted", "source_recording_id": "XC1001"},
            {"relative_path": "red_billed_quelea/quelea__xc__XC1002_crop.wav", "formal_use_status": "permitted", "source_recording_id": "XC1002"},
            # Same recordist + same full date + same normalized locality -> verified session cluster
            {"relative_path": "common_bulbul/bulbul__xc__XC2001.wav", "formal_use_status": "permitted", "source_recording_id": "XC2001", "recordist": "Bob", "recording_date": "2024-06-15", "locality": "Bugesera North"},
            {"relative_path": "common_bulbul/bulbul__xc__XC2002.wav", "formal_use_status": "permitted", "source_recording_id": "XC2002", "recordist": "Bob", "recording_date": "2024-06-15", "locality": "bugesera north"},
            # Shared date ONLY (different recordist/locality) -> weak candidate only, NOT merged!
            {"relative_path": "background/background__esc50__1-100210-B-36.wav", "formal_use_status": "permitted", "recording_date": "2024-06-15", "locality": "Elsewhere"},
        ]
    ).to_csv(prov_csv, index=False)

    cfg, raw, ch, _ = _write_approved_config(tmp_path, ds_root, out_root, provenance_csv=prov_csv, auto_near_dup=False)
    run_stage0(cfg, raw, run_id="r4")
    run_stage1(cfg, run_id="r4", config_hash=ch)
    run_stage2(cfg, run_id="r4", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="r4", config_hash=ch)
    s4 = run_stage4(cfg, run_id="r4", config_hash=ch)
    assert s4["status"] == "completed"

    files_df = pd.read_parquet(out_root / "facts/files.parquet")
    hg_df = pd.read_parquet(out_root / "facts/hard_groups.parquet")
    sc_df = pd.read_parquet(out_root / "facts/session_clusters.parquet")
    gl_df = pd.read_parquet(out_root / "facts/group_links.parquet")
    soft_df = pd.read_parquet(out_root / "facts/soft_group_attributes.parquet")

    iid_by_name = {Path(r.relative_path).name: r.instance_id for r in files_df.itertuples(index=False)}
    hg_by_iid = dict(zip(hg_df["instance_id"], hg_df["hard_group_id"]))
    sc_by_iid = dict(zip(sc_df["instance_id"], sc_df["session_cluster_id"]))

    # Exact byte duplicates share hard_group_id AND cross-class conflict flagged
    assert hg_by_iid[iid_by_name["quelea__xc__XC1001.wav"]] == hg_by_iid[iid_by_name["quelea__xc__XC1001_copy.wav"]]
    assert hg_by_iid[iid_by_name["quelea__xc__XC1001.wav"]] == hg_by_iid[iid_by_name["weaver__xc__XC1001_wrongfolder.wav"]]
    assert bool(hg_df.loc[hg_df["instance_id"] == iid_by_name["quelea__xc__XC1001.wav"], "cross_class_conflict"].iloc[0])

    # Offset crop stays separate hard group when auto_near_duplicate_hard_links=False, but recorded as soft/candidate link
    assert hg_by_iid[iid_by_name["quelea__xc__XC1002_crop.wav"]] != hg_by_iid[iid_by_name["quelea__xc__XC1001.wav"]]
    assert len(soft_df) >= 1
    assert any(gl_df["relation_type"] == "soft")

    # Verified session merges b1 & b2, while shared-date-only stays separate!
    assert sc_by_iid[iid_by_name["bulbul__xc__XC2001.wav"]] == sc_by_iid[iid_by_name["bulbul__xc__XC2002.wav"]]
    assert sc_by_iid[iid_by_name["background__esc50__1-100210-B-36.wav"]] != sc_by_iid[iid_by_name["bulbul__xc__XC2001.wav"]]

    # Now enable auto_near_duplicate_hard_links=True and verify offset crop merges into q1's hard_group!
    out_root2 = tmp_path / "out2"
    cfg2, raw2, ch2, _ = _write_approved_config(tmp_path, ds_root, out_root2, provenance_csv=prov_csv, auto_near_dup=True)
    run_stage0(cfg2, raw2, run_id="r4b")
    run_stage1(cfg2, run_id="r4b", config_hash=ch2)
    run_stage2(cfg2, run_id="r4b", config_hash=ch2, max_workers=1)
    run_stage3(cfg2, run_id="r4b", config_hash=ch2)
    run_stage4(cfg2, run_id="r4b", config_hash=ch2)
    hg2_df = pd.read_parquet(out_root2 / "facts/hard_groups.parquet")
    f2_df = pd.read_parquet(out_root2 / "facts/files.parquet")
    i2_by_name = {Path(r.relative_path).name: r.instance_id for r in f2_df.itertuples(index=False)}
    hg2_by_iid = dict(zip(hg2_df["instance_id"], hg2_df["hard_group_id"]))
    assert hg2_by_iid[i2_by_name["quelea__xc__XC1002_crop.wav"]] == hg2_by_iid[i2_by_name["quelea__xc__XC1001.wav"]]


def test_stage5a_multilabel_conflicts_unknowns_and_esc50_supergroups(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__xc__XC100.wav", dur_s=2.0, f0=2200.0)
    _write_chirp_wav(ds_root / "common_bulbul/bulbul__xc__XC101.wav", dur_s=2.0, f0=2600.0)
    _write_chirp_wav(ds_root / "background/background__esc50__1-100210-B-36.wav", dur_s=2.0, f0=450.0)  # vacuum cleaner (env)
    _write_chirp_wav(ds_root / "background/background__esc50__1-101296-A-9.wav", dur_s=2.0, f0=1400.0)  # crow (specific non-target bird)
    _write_chirp_wav(ds_root / "background/background__esc50__1-100038-A-1.wav", dur_s=2.0, f0=1550.0)  # rooster (specific non-target bird)
    _write_chirp_wav(ds_root / "background/background__esc50__1-100039-A-14.wav", dur_s=2.0, f0=1750.0)  # chirping_birds (GENERIC mixed avian -> MUST stay unknown!)
    _write_chirp_wav(ds_root / "other_birds/other__xc__XC102.wav", dur_s=2.0, f0=3100.0)

    prov_csv = tmp_path / "prov5a.csv"
    pd.DataFrame(
        [
            # Co-occurrence via also_species promotes common_bulbul to 1
            {"relative_path": "red_billed_quelea/quelea__xc__XC100.wav", "formal_use_status": "permitted", "source_label": "Quelea quelea", "also_species": "Pycnonotus barbatus"},
            # Direct folder-vs-provenance conflict (bulbul folder, provenance says Quelea quelea) -> BOTH marked unknown + review item!
            {"relative_path": "common_bulbul/bulbul__xc__XC101.wav", "formal_use_status": "permitted", "source_label": "Quelea quelea"},
            {"relative_path": "background/background__esc50__1-100210-B-36.wav", "formal_use_status": "permitted"},
            {"relative_path": "background/background__esc50__1-101296-A-9.wav", "formal_use_status": "permitted"},
            {"relative_path": "background/background__esc50__1-100038-A-1.wav", "formal_use_status": "permitted"},
            {"relative_path": "background/background__esc50__1-100039-A-14.wav", "formal_use_status": "permitted"},
            {"relative_path": "other_birds/other__xc__XC102.wav", "formal_use_status": "permitted", "source_label": "Passer domesticus"},
        ]
    ).to_csv(prov_csv, index=False)

    cfg, raw, ch, _ = _write_approved_config(tmp_path, ds_root, out_root, provenance_csv=prov_csv)
    run_stage0(cfg, raw, run_id="r5a")
    run_stage1(cfg, run_id="r5a", config_hash=ch)
    run_stage2(cfg, run_id="r5a", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="r5a", config_hash=ch)
    run_stage4(cfg, run_id="r5a", config_hash=ch)
    s5a = run_stage5a(cfg, run_id="r5a", config_hash=ch)
    assert s5a["review_items"] >= 1

    files_df = pd.read_parquet(out_root / "facts/files.parquet")
    cmap_df = pd.read_parquet(out_root / "facts/canonical_label_map.parquet").set_index("instance_id")
    lbl_df = pd.read_parquet(out_root / "policy/target_labels.parquet")
    rev_df = pd.read_parquet(out_root / "policy/review_items.parquet")

    iid = {Path(r.relative_path).name: r.instance_id for r in files_df.itertuples(index=False)}
    state_map = {(r.entity_id, r.target_id): r for r in lbl_df.itertuples(index=False)}

    # Check co-occurrence multi-label (unmentioned target stays unknown, never converted to 0)
    assert state_map[(iid["quelea__xc__XC100.wav"], "red_billed_quelea")].state == "1"
    assert state_map[(iid["quelea__xc__XC100.wav"], "common_bulbul")].state == "1"
    assert state_map[(iid["quelea__xc__XC100.wav"], "village_weaver")].state == "unknown"
    # Exclusive verified non-target gets weak negative '0' with loss_mask=0 and label_weight=None
    other_row = state_map[(iid["other__xc__XC102.wav"], "village_weaver")]
    assert other_row.state == "0"
    assert other_row.weak_negative_eligible == True  # noqa: E712
    assert other_row.loss_mask == 0
    assert pd.isna(other_row.label_weight)

    # Check folder vs source conflict -> unknown & review queue
    assert state_map[(iid["bulbul__xc__XC101.wav"], "common_bulbul")].state == "unknown"
    assert state_map[(iid["bulbul__xc__XC101.wav"], "red_billed_quelea")].state == "unknown"
    assert iid["bulbul__xc__XC101.wav"] in set(rev_df["entity_id"])

    # Check ESC-50 specific bird classes (crow=9, rooster=1) vs non-bird (36) vs generic chirping_birds (14)
    assert cmap_df.loc[iid["background__esc50__1-100210-B-36.wav"], "auxiliary_nature"] == "known_non_bird_environmental"
    assert cmap_df.loc[iid["background__esc50__1-101296-A-9.wav"], "auxiliary_nature"] == "known_non_target_bird_or_avian"
    assert cmap_df.loc[iid["background__esc50__1-100038-A-1.wav"], "auxiliary_nature"] == "known_non_target_bird_or_avian"
    assert state_map[(iid["background__esc50__1-100038-A-1.wav"], "red_billed_quelea")].state == "0"
    assert state_map[(iid["background__esc50__1-100038-A-1.wav"], "red_billed_quelea")].weak_negative_eligible == True  # noqa: E712
    assert cmap_df.loc[iid["background__esc50__1-100039-A-14.wav"], "auxiliary_nature"] == "generic_mixed_avian_uncertain"
    for tid in ("red_billed_quelea", "village_weaver", "common_bulbul"):
        cb_row = state_map[(iid["background__esc50__1-100039-A-14.wav"], tid)]
        assert cb_row.state == "unknown"
        assert cb_row.weak_negative_eligible == False  # noqa: E712


def test_stage6_freeze_gate_component_guard_and_indivisible_splits(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    # Build 6 independent groups per target so all splits can receive examples
    rows = []
    for k in range(6):
        p_q = ds_root / f"red_billed_quelea/quelea__xc__XC30{k}.wav"
        _write_chirp_wav(p_q, dur_s=1.5, f0=1800.0 + k * 120.0)
        rows.append({"relative_path": f"red_billed_quelea/quelea__xc__XC30{k}.wav", "formal_use_status": "permitted", "source_recording_id": f"XC30{k}"})
        p_w = ds_root / f"village_weaver/weaver__xc__XC40{k}.wav"
        _write_chirp_wav(p_w, dur_s=1.5, f0=3100.0 + k * 120.0)
        rows.append({"relative_path": f"village_weaver/weaver__xc__XC40{k}.wav", "formal_use_status": "permitted", "source_recording_id": f"XC40{k}"})
    # Plus an unresolved non-permitted file
    _write_chirp_wav(ds_root / "background/bg_unknown.wav", dur_s=1.5, f0=500.0)

    prov_csv = tmp_path / "prov6.csv"
    pd.DataFrame(rows).to_csv(prov_csv, index=False)

    # 1. Unapproved config MUST block Stage 6
    cfg_bad, raw_bad, ch_bad, _ = _write_approved_config(
        tmp_path, ds_root, out_root, provenance_csv=prov_csv, config_status="proposed_pending_owner_approval"
    )
    run_stage0(cfg_bad, raw_bad, run_id="r6")
    run_stage1(cfg_bad, run_id="r6", config_hash=ch_bad)
    run_stage2(cfg_bad, run_id="r6", config_hash=ch_bad, max_workers=1)
    run_stage3(cfg_bad, run_id="r6", config_hash=ch_bad)
    run_stage4(cfg_bad, run_id="r6", config_hash=ch_bad)
    run_stage5a(cfg_bad, run_id="r6", config_hash=ch_bad)
    with pytest.raises(RuntimeError, match="expected 'owner_approved'"):
        run_stage6(cfg_bad, run_id="r6", config_hash=ch_bad)

    # 1b. Missing development_fold_count MUST also block Stage 6 freeze
    out_nofold = tmp_path / "out_nofold"
    cfg_nf, raw_nf, ch_nf, _ = _write_approved_config(
        tmp_path, ds_root, out_nofold, provenance_csv=prov_csv, config_status="owner_approved", dev_folds=None
    )
    run_stage0(cfg_nf, raw_nf, run_id="r6nf")
    run_stage1(cfg_nf, run_id="r6nf", config_hash=ch_nf)
    run_stage2(cfg_nf, run_id="r6nf", config_hash=ch_nf, max_workers=1)
    run_stage3(cfg_nf, run_id="r6nf", config_hash=ch_nf)
    run_stage4(cfg_nf, run_id="r6nf", config_hash=ch_nf)
    run_stage5a(cfg_nf, run_id="r6nf", config_hash=ch_nf)
    with pytest.raises(RuntimeError, match="development_fold_count"):
        run_stage6(cfg_nf, run_id="r6nf", config_hash=ch_nf)

    # 2. Approved config passes Stage 6 and excludes formal_use_status != 'permitted'
    out_ok = tmp_path / "out_ok"
    cfg_ok, raw_ok, ch_ok, _ = _write_approved_config(tmp_path, ds_root, out_ok, provenance_csv=prov_csv)
    run_stage0(cfg_ok, raw_ok, run_id="r6ok")
    run_stage1(cfg_ok, run_id="r6ok", config_hash=ch_ok)
    run_stage2(cfg_ok, run_id="r6ok", config_hash=ch_ok, max_workers=1)
    run_stage3(cfg_ok, run_id="r6ok", config_hash=ch_ok)
    run_stage4(cfg_ok, run_id="r6ok", config_hash=ch_ok)
    run_stage5a(cfg_ok, run_id="r6ok", config_hash=ch_ok)
    s6 = run_stage6(cfg_ok, run_id="r6ok", config_hash=ch_ok)
    assert s6["train_instances"] >= 1
    assert s6["validation_instances"] >= 1
    assert s6["locked_test_instances"] >= 1
    assert s6["excluded_instances"] == 1

    sa_df = pd.read_parquet(out_ok / "policy/split_assignments.parquet")
    # Every split_group_id maps to strictly ONE split_role
    assert (sa_df.groupby("split_group_id")["split_role"].nunique() == 1).all()
    assert sa_df.loc[sa_df["formal_use_status"] != "permitted", "split_role"].iloc[0] == "excluded"


def test_stages_7_to_10_multi_layer_consistency_concordance_and_real_birdnet(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # Build rich set covering:
    # - short 1.2s clip (eligible ONLY for 1.0s student window; padded for BirdNET!)
    # - 3.6s quelea clip (localized human annotation on 1.0..2.5s only; unlocalized windows stay unknown!)
    # - 3.6s weaver clip (unlocalized recording positive -> ALL windows stay unknown even if BirdNET scores high!)
    # - 3.6s clean ESC-50 non-bird env clip + duplicate copy (Stage 9 deduplication + contamination screening!)
    # - 3.6s contaminated ESC-50 env clip (BirdNET detects bulbul -> quarantined in Stage 9!)
    # - 3.6s RW train clip (__rwtrain__ -> Rwandan exposure blocked!)
    # - 3.6s antiphase stereo clip (Stage 7 safely skips!)
    p_short = ds_root / "common_bulbul/bulbul__xc__XC701_short.wav"
    p_q_loc = ds_root / "red_billed_quelea/quelea__xc__XC702_loc.wav"
    p_w_unloc = ds_root / "village_weaver/weaver__xc__XC703_unloc.wav"
    p_env_a = ds_root / "background/background__esc50__1-200001-A-36.wav"
    p_env_dup = ds_root / "background/background__esc50__1-200001-A-36_dup.wav"
    p_env_contam = ds_root / "background/background__esc50__1-200002-A-38.wav"
    p_rw_train = ds_root / "red_billed_quelea/quelea__rwtrain__sel01_240701_080000_01.wav"
    p_antiphase = ds_root / "other_birds/other__xc__XC704_antiphase.wav"

    _write_chirp_wav(p_short, sr=32000, dur_s=1.2, f0=2100.0)
    _write_chirp_wav(p_q_loc, sr=44100, dur_s=3.6, f0=2500.0, quiet_prefix_s=1.0)
    _write_chirp_wav(p_w_unloc, sr=48000, dur_s=3.6, f0=3100.0)
    _write_chirp_wav(p_env_a, sr=44100, dur_s=3.6, f0=300.0, amp=0.05)
    p_env_dup.parent.mkdir(parents=True, exist_ok=True)
    p_env_dup.write_bytes(p_env_a.read_bytes())
    _write_chirp_wav(p_env_contam, sr=44100, dur_s=3.6, f0=2200.0)
    _write_chirp_wav(p_rw_train, sr=32000, dur_s=3.6, f0=2800.0)
    _write_chirp_wav(p_antiphase, sr=44100, dur_s=3.6, f0=2000.0, channels=2, antiphase=True)

    prov_csv = tmp_path / "prov_full.csv"
    pd.DataFrame(
        [
            {"relative_path": "common_bulbul/bulbul__xc__XC701_short.wav", "formal_use_status": "permitted", "source_site": "xeno-canto", "source_recording_id": "XC701"},
            {"relative_path": "red_billed_quelea/quelea__xc__XC702_loc.wav", "formal_use_status": "permitted", "source_site": "xeno-canto", "source_recording_id": "XC702"},
            {"relative_path": "village_weaver/weaver__xc__XC703_unloc.wav", "formal_use_status": "permitted", "source_site": "xeno-canto", "source_recording_id": "XC703"},
            {"relative_path": "background/background__esc50__1-200001-A-36.wav", "formal_use_status": "permitted"},
            {"relative_path": "background/background__esc50__1-200001-A-36_dup.wav", "formal_use_status": "permitted"},
            {"relative_path": "background/background__esc50__1-200002-A-38.wav", "formal_use_status": "permitted"},
            {"relative_path": "red_billed_quelea/quelea__rwtrain__sel01_240701_080000_01.wav", "formal_use_status": "permitted"},
            {"relative_path": "other_birds/other__xc__XC704_antiphase.wav", "formal_use_status": "permitted", "source_site": "xeno-canto", "source_recording_id": "XC704"},
        ]
    ).to_csv(prov_csv, index=False)

    # Human localization only on 1.0..2.5s of quelea__xc__XC702_loc.wav
    loc_csv = tmp_path / "localized.csv"
    pd.DataFrame(
        [
            {
                "relative_path": "red_billed_quelea/quelea__xc__XC702_loc.wav",
                "target_id": "red_billed_quelea",
                "start_s": 1.0,
                "end_s": 2.5,
                "state": "1",
                "annotation_basis": "expert_spectrogram_audit",
            }
        ]
    ).to_csv(loc_csv, index=False)

    # External Rwandan predictions exercising agreement, disagreement, unsupported & blocked rwtrain
    rw_csv = tmp_path / "rwandan_preds.csv"
    pd.DataFrame(
        columns=["instance_id", "target_id", "window_index", "start_s", "end_s", "confidence", "is_padded"]
    ).to_csv(rw_csv, index=False)
    cfg, raw, ch, cfg_path = _write_approved_config(
        tmp_path,
        ds_root,
        out_root,
        provenance_csv=prov_csv,
        localized_csv=loc_csv,
        rwandan_enabled=True,
        rwandan_csv=rw_csv,
    )
    run_stage0(cfg, raw, run_id="rfull")
    run_stage1(cfg, run_id="rfull", config_hash=ch)
    f_df = pd.read_parquet(out_root / "facts/files.parquet")
    iid_by_name = {Path(r.relative_path).name: r.instance_id for r in f_df.itertuples(index=False)}

    pd.DataFrame(
        [
            # Agreement on q_loc
            {"instance_id": iid_by_name["quelea__xc__XC702_loc.wav"], "target_id": "red_billed_quelea", "window_index": 0, "start_s": 0.0, "end_s": 1.5, "confidence": 0.85, "is_padded": False},
            # Rwandan-only prediction on weaver
            {"instance_id": iid_by_name["weaver__xc__XC703_unloc.wav"], "target_id": "village_weaver", "window_index": 0, "start_s": 0.0, "end_s": 1.5, "confidence": 0.88, "is_padded": False},
            # Rwandan OOD false-positive on clean ESC-50 env clip (must NOT quarantine when allow_contamination_exclusion=False)
            {"instance_id": iid_by_name["background__esc50__1-200001-A-36.wav"], "target_id": "common_bulbul", "window_index": 0, "start_s": 0.0, "end_s": 1.5, "confidence": 0.54, "is_padded": False},
            # Blocked training exposure on __rwtrain__
            {"instance_id": iid_by_name["quelea__rwtrain__sel01_240701_080000_01.wav"], "target_id": "red_billed_quelea", "window_index": 0, "start_s": 0.0, "end_s": 1.5, "confidence": 0.99, "is_padded": False},
        ]
    ).to_csv(rw_csv, index=False)

    run_stage2(cfg, run_id="rfull", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="rfull", config_hash=ch)
    run_stage4(cfg, run_id="rfull", config_hash=ch)
    run_stage5a(cfg, run_id="rfull", config_hash=ch)
    run_stage6(cfg, run_id="rfull", config_hash=ch)
    s7 = run_stage7(cfg, run_id="rfull", config_hash=ch, max_workers=1)
    assert s7["validation_passed"] is True

    # Deterministic hybrid BirdNET runner: invokes real BirdNET TFLite once on real data for contract verification
    # AND emits controlled predictions for scenario testing (agreement, contamination, short padded)
    real_bn = _BirdNETRunner(BIRDNET_TARGET_LABELS)

    class _ControlledBirdNET:
        def __init__(self) -> None:
            self._contract_checked = False

        def predict_batch(self, chunks: list[np.ndarray]) -> list[dict[str, Any]]:
            if not self._contract_checked and chunks:
                res0 = real_bn.predict_batch([chunks[0]])[0]
                assert set(res0["target_scores"].keys()) == set(BIRDNET_TARGET_LABELS.keys())
                self._contract_checked = True
            out = []
            for c in chunks:
                # Identify signal signature by spectral peak frequency to test deterministic concordance + contamination
                fft = np.abs(np.fft.rfft(c[:48000]))
                freqs = np.fft.rfftfreq(min(48000, len(c[:48000])), 1.0 / 48000.0)
                dom_f = float(freqs[int(np.argmax(fft))]) if fft.size else 0.0
                t_scores = {t: 0.001 for t in BIRDNET_TARGET_LABELS}
                if 2400.0 <= dom_f <= 2650.0:
                    t_scores["red_billed_quelea"] = 0.91
                elif 2050.0 <= dom_f <= 2300.0:
                    # Fires common_bulbul on both short_bulbul AND contaminated env clip!
                    t_scores["common_bulbul"] = 0.72
                out.append(
                    {
                        "target_scores": t_scores,
                        "top_raw_class": "synthetic",
                        "top_raw_confidence": max(t_scores.values()),
                    }
                )
            return out

    s5b = run_stage5b(cfg, run_id="rfull", config_hash=ch, birdnet_runner=_ControlledBirdNET())
    assert s5b["status"] == "completed"

    s8 = run_stage8(cfg, run_id="rfull", config_hash=ch)
    assert s8["status"] == "completed"

    s9 = run_stage9(cfg, run_id="rfull", config_hash=ch)
    assert s9["quarantined_rows"] >= 1

    s10 = run_stage10(cfg, run_id="rfull", config_hash=ch)
    assert s10["status"] == "completed"

    # ---- Verify Stage 7 ----
    can_df = pd.read_parquet(out_root / "facts/canonical_audio_manifest.parquet")
    anti_can = can_df[can_df["instance_id"] == iid_by_name["other__xc__XC704_antiphase.wav"]]
    assert (anti_can["status"].str.startswith("skipped_")).all()
    q_can = can_df[(can_df["instance_id"] == iid_by_name["quelea__xc__XC702_loc.wav"]) & (can_df["status"] == "ok")]
    assert set(q_can["target_sample_rate_hz"]) == {16000, 32000}
    assert (q_can["derived_from"] == "original_decode").all()

    # ---- Verify Stage 5b Concordance, Short Padded & Exposure ----
    mev_df = pd.read_parquet(out_root / "facts/model_evidence.parquet")
    conc_df = pd.read_parquet(out_root / "facts/model_concordance.parquet").set_index(["instance_id", "target_id"])
    cont_df = pd.read_parquet(out_root / "facts/target_contamination_candidates.parquet")

    short_ev = mev_df[mev_df["instance_id"] == iid_by_name["bulbul__xc__XC701_short.wav"]]
    assert len(short_ev) >= 1
    assert short_ev["is_padded"].all() and short_ev["teacher_padded_evidence_only"].all()

    assert conc_df.loc[(iid_by_name["quelea__xc__XC702_loc.wav"], "red_billed_quelea"), "concordance_state"] == "both_models_support_target"
    assert conc_df.loc[(iid_by_name["weaver__xc__XC703_unloc.wav"], "village_weaver"), "concordance_state"] == "disagreement_rwandan_only"
    assert conc_df.loc[(iid_by_name["quelea__rwtrain__sel01_240701_080000_01.wav"], "red_billed_quelea"), "concordance_state"] == "rwandan_exposure_blocked_rwtrain"
    assert iid_by_name["background__esc50__1-200002-A-38.wav"] in set(cont_df["instance_id"])

    # ---- Verify Stage 9 Deduplication & Quarantine ----
    neg_df = pd.read_parquet(out_root / "policy/negative_strata.parquet").set_index(["instance_id", "target_id"])
    assert neg_df.loc[(iid_by_name["background__esc50__1-200002-A-38.wav"], "red_billed_quelea"), "negative_stratum"] == "quarantined_contaminated"
    assert neg_df.loc[(iid_by_name["background__esc50__1-200002-A-38.wav"], "common_bulbul"), "clean_negative_eligible"] == False  # noqa: E712
    # Clean ESC-50 env clip with Rwandan OOD prediction stays clean_negative_eligible while preserving concordance disagreement
    assert neg_df.loc[(iid_by_name["background__esc50__1-200001-A-36.wav"], "common_bulbul"), "negative_stratum"] == "environment_clean"
    assert conc_df.loc[(iid_by_name["background__esc50__1-200001-A-36.wav"], "common_bulbul"), "concordance_state"] == "disagreement_rwandan_only"
    # Clean duplicate pair yields exactly 1 unique hard_group_id for deduplicated budget
    clean_env = neg_df.loc[(neg_df["negative_stratum"] == "environment_clean")]
    assert clean_env["hard_group_id"].nunique() == 1

    # ---- Verify Stage 10 No-Padding & Never Propagating Bag Positives ----
    el_df = pd.read_parquet(out_root / "policy/window_eligibility.parquet")
    idx_df = pd.read_parquet(out_root / "policy/evaluation_window_index.parquet")
    wtl_df = pd.read_parquet(out_root / "policy/window_target_labels.parquet")

    short_el = el_df[el_df["instance_id"] == iid_by_name["bulbul__xc__XC701_short.wav"]]
    assert bool(short_el.loc[short_el["window_length_s"] == 1.0, "is_eligible"].iloc[0]) is True
    assert bool(short_el.loc[short_el["window_length_s"] == 1.5, "is_eligible"].iloc[0]) is False
    assert (short_el["common_eligible_all_student_lengths"] == False).all()  # noqa: E712

    # Unlocalized recording positive on weaver NEVER sets window_state_village_weaver == '1' despite Rwandan 0.88 confidence!
    w_wins = idx_df[idx_df["instance_id"] == iid_by_name["weaver__xc__XC703_unloc.wav"]]
    assert len(w_wins) > 0
    assert (w_wins["bag_state_village_weaver"] == "1").all()
    assert (w_wins["window_state_village_weaver"] == "unknown").all()

    # Localized quelea windows: 1.0..2.5s overlapping windows -> window_state == '1', outside -> 'unknown'
    q_wins = idx_df[(idx_df["instance_id"] == iid_by_name["quelea__xc__XC702_loc.wav"]) & (idx_df["window_length_s"] == 1.0)]
    w0 = q_wins[q_wins["window_index"] == 0].iloc[0]  # [0.0, 1.0]
    w2 = q_wins[q_wins["window_index"] == 2].iloc[0]  # [1.0, 2.0]
    assert w0["window_state_red_billed_quelea"] == "unknown"
    assert w2["window_state_red_billed_quelea"] == "1"

    # Zero padded student/teacher evaluation windows in index
    assert (idx_df["is_padded"] == False).all()  # noqa: E712
    assert pd.isna(wtl_df["label_weight"]).all()

    # ---- Verify Stage 10 Layer 4 Silver Pseudo-Window Labels ----
    swl_df = pd.read_parquet(out_root / "policy/silver_window_labels.parquet")
    assert not swl_df.empty
    assert (swl_df["is_verified_ground_truth"] == False).all()  # noqa: E712
    assert (swl_df["may_use_for_natural_window_eval"] == False).all()  # noqa: E712
    assert (swl_df.loc[swl_df["split_role"] == "locked_test", "silver_loss_mask"] == 0).all()
    # Padded short clip (XC701_short) must NOT promote to silver_state == '1' under require_unpadded_model_evidence=True
    short_swl = swl_df[(swl_df["instance_id"] == iid_by_name["bulbul__xc__XC701_short.wav"]) & (swl_df["target_id"] == "common_bulbul")]
    assert (short_swl["silver_state"] == "unknown").all()
    # Weaver bag=1 with BirdNET non-detection + Rwandan disagreement stays 'unknown', NEVER '0' or '1'
    weaver_swl = swl_df[(swl_df["instance_id"] == iid_by_name["weaver__xc__XC703_unloc.wav"]) & (swl_df["target_id"] == "village_weaver")]
    assert (weaver_swl["silver_state"] == "unknown").all()
    # Clean quelea windows with unpadded BirdNET 0.91 support promote to silver_state == '1' without mutating window_state
    q_swl = swl_df[(swl_df["instance_id"] == iid_by_name["quelea__xc__XC702_loc.wav"]) & (swl_df["target_id"] == "red_billed_quelea")]
    assert (q_swl["silver_state"] == "1").any()

    # Run --verify-only via CLI for Stages 6..10
    # Unlocalized clean weak negative MUST preserve clean_weak_neg_eligible=True while keeping silver_state=='unknown'
    env_swl = swl_df[
        (swl_df["instance_id"] == iid_by_name["background__esc50__1-200001-A-36.wav"])
        & (swl_df["target_id"] == "common_bulbul")
    ]
    assert not env_swl.empty
    assert (env_swl["bag_state"] == "0").all()
    assert (env_swl["clean_weak_neg_eligible"] == True).all()  # noqa: E712
    assert (env_swl["silver_state"] == "unknown").all()
    assert (env_swl["silver_loss_mask"] == 0).all()

    runner = CliRunner()
    for st in ("6", "7", "5b", "8", "9", "10"):
        res_v = runner.invoke(cli_main, ["run", "--config", str(cfg_path), "--stage", st, "--verify-only"])
        assert res_v.exit_code == 0, f"Stage {st} verify-only failed: {res_v.output}"


def test_cli_full_owner_approved_end_to_end(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    rows = []
    for k in range(3):
        p = ds_root / f"common_bulbul/bulbul__xc__XC80{k}.wav"
        _write_chirp_wav(p, dur_s=3.2, f0=2200.0 + 300.0 * k, quiet_prefix_s=0.4)
        rows.append({"relative_path": f"common_bulbul/bulbul__xc__XC80{k}.wav", "formal_use_status": "permitted", "source_recording_id": f"XC80{k}"})
    prov_csv = tmp_path / "prov_cli.csv"
    pd.DataFrame(rows).to_csv(prov_csv, index=False)

    _, _, _, cfg_path = _write_approved_config(tmp_path, ds_root, out_root, provenance_csv=prov_csv)
    runner = CliRunner()
    res_run = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path)])
    assert res_run.exit_code == 0, res_run.output
    res_ver = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path), "--verify-only"])
    assert res_ver.exit_code == 0, res_ver.output
    assert (out_root / "policy/evaluation_window_index.parquet").exists()
    assert (out_root / "release/release_validation.json").exists()
    assert (out_root / "release/checksums.sha256").exists()


def test_stage6_component_guard_blocks_oversized_group(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    rows = []
    # Create a session cluster containing 3 of 4 total bulbul files (75% > 0.25 component guard)
    for k in range(3):
        p = ds_root / f"common_bulbul/bulbul__xc__XC90{k}.wav"
        _write_chirp_wav(p, dur_s=1.5, f0=2000.0 + 200.0 * k)
        rows.append(
            {
                "relative_path": f"common_bulbul/bulbul__xc__XC90{k}.wav",
                "formal_use_status": "permitted",
                "source_recording_id": f"XC90{k}",
                "recordist": "SessionRec",
                "recording_date": "2024-08-10",
                "locality": "Nyagatare",
            }
        )
    p_solo = ds_root / "common_bulbul/bulbul__xc__XC909.wav"
    _write_chirp_wav(p_solo, dur_s=1.5, f0=2900.0)
    rows.append({"relative_path": "common_bulbul/bulbul__xc__XC909.wav", "formal_use_status": "permitted", "source_recording_id": "XC909"})

    prov_csv = tmp_path / "prov_guard.csv"
    pd.DataFrame(rows).to_csv(prov_csv, index=False)

    cfg, raw, ch, _ = _write_approved_config(
        tmp_path, ds_root, out_root, provenance_csv=prov_csv, max_comp_frac=0.25, max_comp_overall=50
    )
    run_stage0(cfg, raw, run_id="rg")
    run_stage1(cfg, run_id="rg", config_hash=ch)
    run_stage2(cfg, run_id="rg", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="rg", config_hash=ch)
    run_stage4(cfg, run_id="rg", config_hash=ch)
    run_stage5a(cfg, run_id="rg", config_hash=ch)
    with pytest.raises(RuntimeError, match="grouping_infeasible"):
        run_stage6(cfg, run_id="rg", config_hash=ch)


def test_birdnet_exposure_tiers_and_silver_label_gating(tmp_path: Path) -> None:
    """Verify BirdNET exposure tiers (disjoint / possible / unknown) & weak-neg silver gating."""
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # 3 train-eligible clips with distinct non-duplicate waveforms across 3 exposure tiers,
    # plus 2 validation/test clips to ensure disjoint train splits get silver_loss_mask=1 strictly on student windows.
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__disjoint__Q1.wav", dur_s=3.5, f0=2350.0)
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__disjoint__Q2.wav", dur_s=3.5, f0=2470.0)
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__disjoint__Q3.wav", dur_s=3.5, f0=2590.0)
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__xc__XC950.wav", dur_s=3.5, f0=2710.0)
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea_unestablished_src.wav", dur_s=3.5, f0=2830.0)
    _write_chirp_wav(ds_root / "background/background__esc50__1-400001-A-36.wav", dur_s=3.5, f0=300.0)

    prov_csv = tmp_path / "prov_exp.csv"
    pd.DataFrame(
        [
            {"relative_path": "red_billed_quelea/quelea__disjoint__Q1.wav", "formal_use_status": "permitted", "source_site": "verified_field_lab", "source_recording_id": "FL1"},
            {"relative_path": "red_billed_quelea/quelea__disjoint__Q2.wav", "formal_use_status": "permitted", "source_site": "verified_field_lab", "source_recording_id": "FL2"},
            {"relative_path": "red_billed_quelea/quelea__disjoint__Q3.wav", "formal_use_status": "permitted", "source_site": "verified_field_lab", "source_recording_id": "FL3"},
            {"relative_path": "red_billed_quelea/quelea__xc__XC950.wav", "formal_use_status": "permitted", "source_site": "xeno-canto", "source_recording_id": "XC950"},
            {"relative_path": "red_billed_quelea/quelea_unestablished_src.wav", "formal_use_status": "permitted", "source_site": "private_unverified"},
            {"relative_path": "background/background__esc50__1-400001-A-36.wav", "formal_use_status": "permitted"},
        ]
    ).to_csv(prov_csv, index=False)

    cfg, raw, ch, cfg_path = _write_approved_config(
        tmp_path, ds_root, out_root, provenance_csv=prov_csv, train_frac=0.95, val_frac=0.05, test_frac=0.0
    )
    raw["birdnet"] = {
        "enabled_only_if_model_contract_verified": True,
        "known_disjoint_sources": ["verified_field_lab"],
    }
    raw["evaluation"] = {"candidate_window_lengths_s": [1.5], "teacher_context_window_s": 3.0}
    import yaml
    from biocase_pipeline.config import compute_config_hash, load_config

    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg, raw = load_config(cfg_path)
    ch = compute_config_hash(raw)

    run_stage0(cfg, raw, run_id="rexp")
    run_stage1(cfg, run_id="rexp", config_hash=ch)
    run_stage2(cfg, run_id="rexp", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="rexp", config_hash=ch)
    run_stage4(cfg, run_id="rexp", config_hash=ch)
    run_stage5a(cfg, run_id="rexp", config_hash=ch)
    run_stage6(cfg, run_id="rexp", config_hash=ch)
    run_stage7(cfg, run_id="rexp", config_hash=ch, max_workers=1)

    class _AlwaysHighQuelea:
        def predict_batch(self, chunks: list[np.ndarray]) -> list[dict[str, Any]]:
            out = []
            for c in chunks:
                fft = np.abs(np.fft.rfft(c[:48000]))
                freqs = np.fft.rfftfreq(min(48000, len(c[:48000])), 1.0 / 48000.0)
                dom_f = float(freqs[int(np.argmax(fft))]) if fft.size else 0.0
                q_score = 0.92 if dom_f >= 1000.0 else 0.001
                out.append(
                    {
                        "target_scores": {"red_billed_quelea": q_score, "village_weaver": 0.001, "common_bulbul": 0.001},
                        "top_raw_class": "Quelea quelea_Red-billed Quelea" if q_score > 0.5 else "environmental",
                        "top_raw_confidence": q_score,
                    }
                )
            return out

    run_stage5b(cfg, run_id="rexp", config_hash=ch, birdnet_runner=_AlwaysHighQuelea())
    run_stage8(cfg, run_id="rexp", config_hash=ch)
    run_stage9(cfg, run_id="rexp", config_hash=ch)
    run_stage10(cfg, run_id="rexp", config_hash=ch)

    files_df = pd.read_parquet(out_root / "facts/files.parquet")
    iid = {Path(r.relative_path).name: r.instance_id for r in files_df.itertuples(index=False)}
    scr_df = pd.read_parquet(out_root / "facts/model_screen_summary.parquet").set_index("instance_id")
    swl_df = pd.read_parquet(out_root / "policy/silver_window_labels.parquet")

    assert (scr_df["model_exposure"] != "external_pretrained").all()
    assert scr_df.loc[iid["quelea__disjoint__Q1.wav"], "model_exposure"] == "verified_external_disjoint"
    assert scr_df.loc[iid["quelea__xc__XC950.wav"], "model_exposure"] == "possible_public_training_archive_overlap"
    assert scr_df.loc[iid["quelea_unestablished_src.wav"], "model_exposure"] == "unknown_exposure"

    # Unknown exposure -> restricted to silver_state='unknown' and loss_mask=0
    unk_swl = swl_df[(swl_df["instance_id"] == iid["quelea_unestablished_src.wav"]) & (swl_df["target_id"] == "red_billed_quelea")]
    assert (unk_swl["silver_state"] == "unknown").all()
    assert (unk_swl["silver_loss_mask"] == 0).all()

    # Possible public archive overlap -> caution label allowed, silver_loss_mask MUST stay 0 by default
    poss_swl = swl_df[(swl_df["instance_id"] == iid["quelea__xc__XC950.wav"]) & (swl_df["target_id"] == "red_billed_quelea")]
    assert (poss_swl["silver_state"] == "1").all()
    assert (poss_swl["silver_loss_mask"] == 0).all()

    # Disjoint source on train student windows -> silver_loss_mask=1; teacher view stays 0
    disj_swl = swl_df[(swl_df["instance_id"] == iid["quelea__disjoint__Q1.wav"]) & (swl_df["target_id"] == "red_billed_quelea")]
    assert (disj_swl["silver_state"] == "1").all()
    assert (disj_swl.loc[disj_swl["is_teacher_only_view"], "silver_loss_mask"] == 0).all()
    if (disj_swl["split_role"] == "train").any():
        assert (disj_swl.loc[(disj_swl["split_role"] == "train") & (~disj_swl["is_teacher_only_view"]), "silver_loss_mask"] == 1).all()

    # ESC-50 unlocalized weak negative stays silver_state='unknown' even when clean_weak_neg_eligible=True
    bg_swl = swl_df[(swl_df["instance_id"] == iid["background__esc50__1-400001-A-36.wav"]) & (swl_df["target_id"] == "common_bulbul")]
    assert (bg_swl["bag_state"] == "0").all()
    assert (bg_swl["clean_weak_neg_eligible"] == True).all()  # noqa: E712
    assert (bg_swl["silver_state"] == "unknown").all()
    assert (bg_swl["silver_loss_mask"] == 0).all()


def test_stage4_planted_controls_and_auto_hard_link_guard(tmp_path: Path) -> None:
    from unittest import mock

    from biocase_pipeline.stages.stage4 import _run_planted_duplicate_controls

    ctrl = _run_planted_duplicate_controls(dup_sr=16000, min_fp_score=0.25, min_corr=0.70)
    assert ctrl["pipeline_end_to_end"] is True
    assert ctrl["exact_control_recall"] == 1.0
    assert ctrl["exact_byte_control_recovered"] is True
    assert ctrl["exact_pcm_control_recovered"] is True
    assert ctrl["core_positive_total_count"] >= 4
    assert ctrl["negative_total_count"] >= 6
    assert ctrl["false_hard_merges"] == 0
    assert ctrl["core_positive_recall"] >= 0.80
    assert ctrl["acceptance_criteria"]["auto_near_duplicate_hard_links_justified"] is True
    assert ctrl["positive_controls"]["offset_excerpt_0p4s"]["shortlisted"] is True
    assert ctrl["positive_controls"]["offset_excerpt_0p4s"]["confirmed_at_thresholds"] is True
    assert ctrl["negative_controls"]["time_reversed_same_spectrum"]["confirmed_at_thresholds"] is False
    assert ctrl["negative_controls"]["same_syllable_rate_pitch_shifted"]["confirmed_at_thresholds"] is False
    if ctrl["mp3_reencode_control_available"]:
        assert ctrl["positive_controls"]["mp3_reencode_128k"]["aligned_corr"] >= 0.70

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__xc__XC10.wav", dur_s=2.0, f0=2200.0, rich_sweep=True)
    cfg, raw, ch, _ = _write_approved_config(tmp_path, ds_root, out_root, auto_near_dup=True)
    run_stage0(cfg, raw, run_id="rctrl")
    run_stage1(cfg, run_id="rctrl", config_hash=ch)
    run_stage2(cfg, run_id="rctrl", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="rctrl", config_hash=ch)
    bad_ctrl = {
        **ctrl,
        "false_hard_merges": 1,
        "acceptance_criteria": {
            **ctrl["acceptance_criteria"],
            "zero_false_hard_merges_passed": False,
            "auto_near_duplicate_hard_links_justified": False,
        },
    }
    with mock.patch("biocase_pipeline.stages.stage4._run_planted_duplicate_controls", return_value=bad_ctrl):
        with pytest.raises(RuntimeError, match="auto_near_duplicate_hard_links=True blocked"):
            run_stage4(cfg, run_id="rctrl", config_hash=ch)


def test_stage4_shortlist_bounded_memory_matches_offsets_and_bounds_score() -> None:
    from biocase_pipeline.stages.stage4 import _shortlist_landmark_pairs

    rep_ids = ["inst_a", "inst_b", "inst_c"]
    rep_hash_counts = {"inst_a": 5, "inst_b": 5, "inst_c": 5}
    # inst_a and inst_b share 4 unique hashes at offset dt = +10; inst_c shares only 1 hash.
    # Hash 999 repeats twice inside inst_a & inst_b at the same dt=10 and must count only once per hash.
    inverted = {
        101: [(0, 20), (1, 10)],
        102: [(0, 25), (1, 15)],
        103: [(0, 30), (1, 20)],
        104: [(0, 35), (1, 25), (2, 1)],
        999: [(0, 40), (0, 41), (1, 30), (1, 31)],
    }
    res = _shortlist_landmark_pairs(
        rep_ids=rep_ids,
        rep_hash_counts=rep_hash_counts,
        inverted=inverted,
        hard_pairs=set(),
        max_df_hits=10,
        min_fp_score=0.5,
        min_shared_landmarks=4,
    )
    assert len(res) == 1
    a, b, off, shared, score = res[0]
    assert (a, b) == ("inst_a", "inst_b")
    assert off == 10
    assert shared == 5  # 101, 102, 103, 104, 999 (deduped at dt=10)
    assert 0.0 <= score <= 1.0
    assert score == 1.0


def test_stage6_per_stratum_source_class_balance_and_zero_role_guard(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    rows = []
    # Two distinct sources x two target classes, 6 distinct waveforms each
    for i in range(6):
        rel_q_xc = f"red_billed_quelea/quelea__xc__XC1{i:03d}.wav"
        _write_chirp_wav(ds_root / rel_q_xc, dur_s=1.5, f0=1800.0 + i * 110.0)
        rows.append({"relative_path": rel_q_xc, "source_site": "xeno-canto", "source_recording_id": f"XC1{i:03d}", "formal_use_status": "permitted"})

        rel_q_ml = f"red_billed_quelea/quelea_ml_{i}.wav"
        _write_chirp_wav(ds_root / rel_q_ml, dur_s=1.5, f0=2600.0 + i * 110.0)
        rows.append({"relative_path": rel_q_ml, "source_site": "macaulay_library", "source_recording_id": f"ML1{i:03d}", "formal_use_status": "permitted"})

        rel_b_xc = f"common_bulbul/bulbul__xc__XC2{i:03d}.wav"
        _write_chirp_wav(ds_root / rel_b_xc, dur_s=1.5, f0=3400.0 + i * 110.0)
        rows.append({"relative_path": rel_b_xc, "source_site": "xeno-canto", "source_recording_id": f"XC2{i:03d}", "formal_use_status": "permitted"})

    prov_csv = tmp_path / "prov_strat.csv"
    pd.DataFrame(rows).to_csv(prov_csv, index=False)

    cfg, raw, ch, _ = _write_approved_config(
        tmp_path, ds_root, out_root, provenance_csv=prov_csv, train_frac=0.67, val_frac=0.165, test_frac=0.165, dev_folds=3, seed=123
    )
    run_stage0(cfg, raw, run_id="rs6")
    run_stage1(cfg, run_id="rs6", config_hash=ch)
    run_stage2(cfg, run_id="rs6", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="rs6", config_hash=ch)
    run_stage4(cfg, run_id="rs6", config_hash=ch)
    run_stage5a(cfg, run_id="rs6", config_hash=ch)
    run_stage6(cfg, run_id="rs6", config_hash=ch)
    assert run_stage6(cfg, run_id="rs6", config_hash=ch, verify_only=True)["status"] == "verified"

    sa_df = pd.read_parquet(out_root / "policy/split_assignments.parquet")
    sm_df = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    joined = sa_df.merge(sm_df[["instance_id", "folder_category", "source_site"]], on="instance_id")
    # Every (folder_category, source_site) stratum must appear in ALL three roles
    for (fcat, ssite), grp in joined.groupby(["folder_category", "source_site"]):
        roles = set(grp["split_role"])
        assert roles == {"train", "validation", "locked_test"}, f"Stratum ({fcat}, {ssite}) missing roles: {roles}"
    # Zero test_frac assigns zero locked_test
    out_zero = tmp_path / "out_zero"
    cfg_z, raw_z, ch_z, _ = _write_approved_config(
        tmp_path, ds_root, out_zero, provenance_csv=prov_csv, train_frac=0.8, val_frac=0.2, test_frac=0.0, dev_folds=2, seed=123
    )
    run_stage0(cfg_z, raw_z, run_id="rz")
    run_stage1(cfg_z, run_id="rz", config_hash=ch_z)
    run_stage2(cfg_z, run_id="rz", config_hash=ch_z, max_workers=1)
    run_stage3(cfg_z, run_id="rz", config_hash=ch_z)
    run_stage4(cfg_z, run_id="rz", config_hash=ch_z)
    run_stage5a(cfg_z, run_id="rz", config_hash=ch_z)
    s6_z = run_stage6(cfg_z, run_id="rz", config_hash=ch_z)
    assert s6_z["locked_test_instances"] == 0


def test_stage10_excludes_non_permitted_and_excluded_from_window_index(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__xc__XC801.wav", dur_s=2.5, f0=2100.0)
    _write_chirp_wav(ds_root / "red_billed_quelea/quelea__xc__XC802.wav", dur_s=2.5, f0=2500.0)
    _write_chirp_wav(ds_root / "background/background__esc50__1-900001-A-36.wav", dur_s=2.5, f0=400.0)  # pending (no manifest)
    _write_chirp_wav(ds_root / "others/other_birds_001.wav", dur_s=2.5, f0=900.0)  # unknown

    prov_csv = tmp_path / "prov10.csv"
    pd.DataFrame(
        [
            {"relative_path": "red_billed_quelea/quelea__xc__XC801.wav", "formal_use_status": "permitted", "source_recording_id": "XC801"},
            {"relative_path": "red_billed_quelea/quelea__xc__XC802.wav", "formal_use_status": "permitted", "source_recording_id": "XC802"},
        ]
    ).to_csv(prov_csv, index=False)

    cfg, raw, ch, cfg_path = _write_approved_config(tmp_path, ds_root, out_root, provenance_csv=prov_csv)
    import yaml

    raw["birdnet"] = {"enabled_only_if_model_contract_verified": False}
    cfg_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg, raw = load_config(cfg_path)
    ch = compute_config_hash(raw)

    run_stage0(cfg, raw, run_id="r10e")
    run_stage1(cfg, run_id="r10e", config_hash=ch)
    run_stage2(cfg, run_id="r10e", config_hash=ch, max_workers=1)
    run_stage3(cfg, run_id="r10e", config_hash=ch)
    run_stage4(cfg, run_id="r10e", config_hash=ch)
    run_stage5a(cfg, run_id="r10e", config_hash=ch)
    run_stage6(cfg, run_id="r10e", config_hash=ch)
    run_stage7(cfg, run_id="r10e", config_hash=ch, max_workers=1)
    run_stage5b(cfg, run_id="r10e", config_hash=ch)
    run_stage8(cfg, run_id="r10e", config_hash=ch)
    run_stage9(cfg, run_id="r10e", config_hash=ch)
    run_stage10(cfg, run_id="r10e", config_hash=ch)
    assert run_stage10(cfg, run_id="r10e", config_hash=ch, verify_only=True)["status"] == "verified"

    el_df = pd.read_parquet(out_root / "policy/window_eligibility.parquet")
    idx_df = pd.read_parquet(out_root / "policy/evaluation_window_index.parquet")
    wtl_df = pd.read_parquet(out_root / "policy/window_target_labels.parquet")
    swl_df = pd.read_parquet(out_root / "policy/silver_window_labels.parquet")
    sa_df = pd.read_parquet(out_root / "policy/split_assignments.parquet")
    excluded_ids = set(sa_df.loc[sa_df["split_role"] == "excluded", "instance_id"])
    assert len(excluded_ids) == 2

    assert (idx_df["formal_use_status"] == "permitted").all()
    assert (idx_df["split_role"].isin(["train", "validation", "locked_test"])).all()
    assert not (set(idx_df["instance_id"]) & excluded_ids)
    assert not (set(wtl_df["instance_id"]) & excluded_ids)
    assert not (set(swl_df["instance_id"]) & excluded_ids)
    excl_el = el_df[el_df["instance_id"].isin(excluded_ids)]
    assert (excl_el["is_eligible"] == False).all()  # noqa: E712
    assert (excl_el["common_eligible_all_student_lengths"] == False).all()  # noqa: E712
    assert (excl_el["student_window_count"] == 0).all()
    assert excl_el["ineligible_reason"].str.startswith("non_permitted_formal_use:").all()
