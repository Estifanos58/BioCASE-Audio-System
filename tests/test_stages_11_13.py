"""Regression and acceptance tests for Stages 11-13, non-audio sidecar isolation, and kaggle-evidence CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from click.testing import CliRunner

from biocase_pipeline.cli import main as cli_main
from biocase_pipeline.config import compute_config_hash, load_config
from biocase_pipeline.stages.stage11 import run_stage11
from biocase_pipeline.stages.stage12 import run_stage12
from biocase_pipeline.stages.stage13 import run_stage13


def _write_tone_with_quiet(path: Path, sr: int = 32000, dur_s: float = 2.4, f0: float = 2200.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(round(sr * dur_s))
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.015 * np.sin(2.0 * math.pi * 350.0 * t)
    # Loud middle burst (0.8s..1.6s) leaving >1.5s of Stage 8 inactive low-activity floor
    i0, i1 = int(0.8 * sr), int(1.6 * sr)
    sig[i0:i1] += 0.45 * np.sin(2.0 * math.pi * f0 * t[i0:i1])
    sf.write(str(path), sig.astype(np.float32), sr, subtype="PCM_16")


def test_stages_11_to_13_nonaudio_isolation_shortcut_augmentation_and_release_gates(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    prov_rows = []
    # 5 quelea + 5 bulbul + 4 ESC-50 clean env negatives + non-audio sidecars inside dataset/
    for k in range(5):
        rel = f"red_billed_quelea/quelea__xc__XC50{k}.wav"
        _write_tone_with_quiet(ds_root / rel, sr=32000, dur_s=2.2, f0=2100.0 + k * 90.0)
        prov_rows.append({"relative_path": rel, "formal_use_status": "permitted", "source_recording_id": f"XC50{k}"})
    # Non-audio JSON sidecar + TXT note next to audio (must be inventoried in Stage 1, excluded from Stages 4-13 audio tables!)
    (ds_root / "red_billed_quelea/quelea__xc__XC500.wav.json").write_text(
        json.dumps({"source_site": "xeno-canto", "source_recording_id": "XC500", "species": "Quelea quelea"}),
        encoding="utf-8",
    )
    (ds_root / "notes_ignore.txt").write_text("do not index as audio\n", encoding="utf-8")

    for k in range(5):
        rel = f"common_bulbul/bulbul__xc__XC60{k}.wav"
        _write_tone_with_quiet(ds_root / rel, sr=44100, dur_s=2.2, f0=3100.0 + k * 90.0)
        prov_rows.append({"relative_path": rel, "formal_use_status": "permitted", "source_recording_id": f"XC60{k}"})

    for k in range(4):
        rel = f"background/background__esc50__1-3000{k}-A-36.wav"
        _write_tone_with_quiet(ds_root / rel, sr=44100, dur_s=2.2, f0=420.0 + k * 35.0)
        prov_rows.append({"relative_path": rel, "formal_use_status": "permitted"})

    prov_csv = tmp_path / "prov_rel.csv"
    pd.DataFrame(prov_rows).to_csv(prov_csv, index=False)

    cfg_data: dict[str, Any] = {
        "schema_version": "1.4",
        "dataset_version": "1.0.0",
        "config_status": "owner_approved",
        "paths": {
            "primary_root": ds_root.as_posix(),
            "output_root": out_root.as_posix(),
            "external_provenance_manifest": prov_csv.as_posix(),
        },
        "corpus": {"structure": "single_unified_root_with_source_provided_category_folders"},
        "formal_use": {
            "status_enum": ["permitted", "pending", "not_permitted", "unknown"],
            "allowed_statuses_for_formal_splits": ["permitted"],
            "default_status_without_manifest": "unknown",
        },
        "identity": {"relative_path_format": "posix"},
        # Disable BirdNET weights loading here to keep unit test fast while testing Stage 11-13 + incomplete screen disclosure
        "birdnet": {"enabled_only_if_model_contract_verified": False},
        "splits": {
            "train_fraction": 0.6,
            "validation_fraction": 0.2,
            "locked_test_fraction": 0.2,
            "development_fold_count": 3,
            "random_seed": 7,
            "component_guard": {"max_fraction_of_any_target_class": 0.5, "max_instances_overall": 50},
        },
        "evaluation": {"candidate_window_lengths_s": [1.0, 1.5, 2.0], "teacher_context_window_s": None},
    }
    cfg_path = tmp_path / "cfg_rel.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    runner = CliRunner()
    res_run = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path), "--workers", "1"])
    assert res_run.exit_code == 0, res_run.output

    # Verify non-audio files in files.parquet did NOT enter Stages 4-13 audio-only tables
    files_df = pd.read_parquet(out_root / "facts/files.parquet")
    assert len(files_df) == 16  # 14 audio + .json + .txt
    assert int(files_df["is_audio"].sum()) == 14

    sa_df = pd.read_parquet(out_root / "policy/split_assignments.parquet")
    neg_df = pd.read_parquet(out_root / "policy/negative_strata.parquet")
    idx_df = pd.read_parquet(out_root / "policy/evaluation_window_index.parquet")
    shrt_df = pd.read_parquet(out_root / "facts/shortcut_features.parquet")
    probe_df = pd.read_parquet(out_root / "facts/shortcut_probe_results.parquet")
    pool_df = pd.read_parquet(out_root / "derived/augmentation_pool_manifest.parquet")

    assert len(sa_df) == 14
    assert len(shrt_df) == 14
    assert len(neg_df) == 14 * 3
    assert int(shrt_df["low_activity_probe_available"].sum()) >= 10
    assert (probe_df["probe_name"] == "tech_metadata_logistic").any()
    assert (probe_df["probe_name"] == "low_activity_ltas_logistic").any()
    assert (probe_df["status"] == "ok").any()

    # Stage 12 strict train-only safety
    assert len(pool_df) > 0
    assert (pool_df["split_role"] == "train").all()
    assert (pool_df["formal_use_status"] == "permitted").all()
    assert (pool_df["materialized_audio_copy"] == False).all()  # noqa: E712

    # Stage 13 release validation & bundle artifacts
    val_json = json.loads((out_root / "release/release_validation.json").read_text(encoding="utf-8"))
    assert val_json["overall_passed"] is True
    assert all(g["passed"] for g in val_json["gates"].values())
    assert (out_root / "release/dataset_card.md").exists()
    assert "INCOMPLETE" in (out_root / "release/limitations_and_claims.md").read_text(encoding="utf-8")
    assert (out_root / "release/checksums.sha256").exists()
    assert (out_root / "release/release_manifest.json").exists()
    assert (out_root / "release/dataset_v1_schema.md").exists()

    # CLI verify-only across ALL 0..13 stages must pass
    res_ver = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path), "--verify-only"])
    assert res_ver.exit_code == 0, res_ver.output

    # CLI --profile kaggle-evidence allows only 5b
    res_kag_bad = runner.invoke(cli_main, ["run", "--profile", "kaggle-evidence", "--config", str(cfg_path), "--stage", "1"])
    assert res_kag_bad.exit_code != 0
    res_kag_dry = runner.invoke(cli_main, ["run", "--profile", "kaggle-evidence", "--config", str(cfg_path), "--dry-run"])
    assert res_kag_dry.exit_code == 0, res_kag_dry.output

    # Stage 13 must FAIL loudly if canonical audio is tampered or stage gate integrity breaks
    first_wav = out_root / Path(pool_df["canonical_32k_path"].iloc[0])
    first_wav.write_bytes(b"corrupted")
    cfg, raw_cfg = load_config(cfg_path)
    ch = compute_config_hash(raw_cfg)
    with pytest.raises(RuntimeError, match="window_no_padding_and_audio_hashes"):
        run_stage13(cfg, run_id="rtamper", config_hash=ch)
