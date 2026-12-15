"""Automated unit and integration tests for BioCASE Stages 0-3."""

from __future__ import annotations

import math
import shutil
import struct
import wave
from pathlib import Path

import pandas as pd
import pytest

from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.stages.stage0 import run_stage0
from biocase_pipeline.stages.stage1 import run_stage1
from biocase_pipeline.stages.stage2 import run_stage2
from biocase_pipeline.stages.stage3 import run_stage3


def _write_sine_wav(path: Path, sr: int = 16000, dur_s: float = 0.5, channels: int = 1, amp: float = 0.4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(sr * dur_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(amp * 32767.0 * math.sin(2.0 * math.pi * 1000.0 * i / sr))
            for _ in range(channels):
                frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


def _make_config(primary_root: Path, output_root: Path) -> tuple[DatasetConfig, dict]:
    raw = {
        "schema_version": "1.4",
        "dataset_version": "1.0.0",
        "config_status": "proposed_pending_owner_approval",
        "paths": {
            "primary_root": str(primary_root),
            "output_root": str(output_root),
            "source_roots_read_only": True,
            "allowed_additional_roots": [],
            "traverse_external_symlinks": False,
        },
        "corpus": {
            "structure": "single_unified_root_with_source_provided_category_folders",
            "folder_category_is_recording_level_evidence": True,
            "folder_category_equals_download_site": False,
            "infer_source_from_technical_metadata": False,
            "unknown_source_policy": "preserve_unknown_and_record_evidence",
        },
        "formal_use": {
            "status_enum": ["permitted", "pending", "not_permitted", "unknown"],
            "allowed_statuses_for_formal_splits": ["permitted"],
            "default_unverified_source_status": "unknown",
        },
        "identity": {
            "primary_file_key": "instance_id",
            "content_identity": "content_id",
            "decoded_audio_identity": "audio_content_id",
            "relative_path_format": "posix",
        },
    }
    return DatasetConfig.model_validate(raw), raw


def test_stage0_rejects_missing_root_and_nested_output(tmp_path: Path) -> None:
    missing_root = tmp_path / "does_not_exist"
    out_root = tmp_path / "out"
    cfg, raw = _make_config(missing_root, out_root)
    with pytest.raises(FileNotFoundError):
        run_stage0(cfg, raw, run_id="test_run")

    real_root = tmp_path / "dataset"
    _write_sine_wav(real_root / "background/a.wav")
    nested_out = real_root / "nested_out"
    cfg2, raw2 = _make_config(real_root, nested_out)
    with pytest.raises(ValueError, match="outside primary_root"):
        run_stage0(cfg2, raw2, run_id="test_run")


def test_stages_0_to_3_end_to_end_and_reproducibility(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"

    # Build synthetic unified corpus covering multiple sources and edge cases
    f_esc = ds_root / "background/background__esc50__1-100210-B-36.wav"
    f_xc = ds_root / "common_bulbul/bulbul__xc__XC1009597.wav"
    f_rw = ds_root / "red_billed_quelea/quelea__rwtrain__sel12_01.wav"
    f_unk = ds_root / "others/other_birds_001.wav"
    f_dup = ds_root / "others/other_birds_001_copy.wav"
    f_bad = ds_root / "village_weaver/corrupt.wav"

    _write_sine_wav(f_esc, sr=44100, channels=1)
    _write_sine_wav(f_xc, sr=32000, channels=2)
    _write_sine_wav(f_rw, sr=16000, channels=1)
    _write_sine_wav(f_unk, sr=22050, channels=1)
    shutil.copy2(f_unk, f_dup)
    f_bad.parent.mkdir(parents=True, exist_ok=True)
    f_bad.write_bytes(b"NOT_A_VALID_WAV")

    # Run 1: Stages 0 -> 1 -> 2 -> 3
    cfg1, raw1 = _make_config(ds_root, out1)
    assert run_stage0(cfg1, raw1, run_id="r1", dry_run=True)["status"] == "dry_run_ok"
    assert run_stage0(cfg1, raw1, run_id="r1")["status"] == "completed"
    assert run_stage1(cfg1, run_id="r1")["total_files"] == 6
    s2 = run_stage2(cfg1, run_id="r1", batch_size=2, max_workers=2)
    assert s2["audio_files"] == 6
    assert s2["decode_ok"] == 5
    s3 = run_stage3(cfg1, run_id="r1")
    assert s3["total_audio_instances"] == 6

    # Verify-only passes
    assert run_stage0(cfg1, raw1, run_id="r1", verify_only=True)["status"] == "verified"
    assert run_stage1(cfg1, run_id="r1", verify_only=True)["status"] == "verified"
    assert run_stage2(cfg1, run_id="r1", verify_only=True)["status"] == "verified"
    assert run_stage3(cfg1, run_id="r1", verify_only=True)["status"] == "verified"

    # Resume skips completed stages
    assert run_stage1(cfg1, run_id="r1_res", resume=True)["status"] == "skipped_completed"
    assert run_stage2(cfg1, run_id="r1_res", resume=True)["status"] == "skipped_completed"
    assert run_stage3(cfg1, run_id="r1_res", resume=True)["status"] == "skipped_completed"

    # Check exact byte duplicate fact in Stage 1
    hashes_df = pd.read_parquet(out1 / "facts/file_hashes.parquet")
    assert int(hashes_df["is_exact_byte_duplicate"].sum()) == 2

    # Check Stage 3 provenance separation & no guessing
    sm_df = pd.read_parquet(out1 / "facts/source_metadata.parquet").set_index("source_dataset")
    assert sm_df.loc["ESC-50", "source_site"] == "github_karolpiczak_esc50"
    assert sm_df.loc["ESC-50", "formal_use_status"] == "pending"
    assert sm_df.loc["xeno-canto", "source_site"] == "xeno-canto"
    assert sm_df.loc["xeno-canto", "source_recording_id"] == "XC1009597"
    assert sm_df.loc["rwtrain", "source_site"] == "unknown"
    assert (sm_df.loc["unknown", "source_site"] == "unknown").all()

    # Run 2: Reproducibility check
    cfg2, raw2 = _make_config(ds_root, out2)
    run_stage0(cfg2, raw2, run_id="r2")
    run_stage1(cfg2, run_id="r2")
    run_stage2(cfg2, run_id="r2", batch_size=3, max_workers=1)
    run_stage3(cfg2, run_id="r2")

    f1 = pd.read_parquet(out1 / "facts/files.parquet")
    f2 = pd.read_parquet(out2 / "facts/files.parquet")
    assert f1["instance_id"].tolist() == f2["instance_id"].tolist()
    assert f1["content_id"].tolist() == f2["content_id"].tolist()

    d1 = pd.read_parquet(out1 / "facts/duplicate_analysis_manifest.parquet")
    d2 = pd.read_parquet(out2 / "facts/duplicate_analysis_manifest.parquet")
    assert d1["dup_pcm_sha256"].tolist() == d2["dup_pcm_sha256"].tolist()
