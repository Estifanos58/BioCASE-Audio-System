"""Automated unit and regression tests for BioCASE Stages 0-3."""

from __future__ import annotations

import json
import math
import shutil
import struct
import time
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from biocase_pipeline.cli import main as cli_main
from biocase_pipeline.config import DatasetConfig, compute_config_hash
from biocase_pipeline.stages.stage0 import run_stage0
from biocase_pipeline.stages.stage1 import run_stage1
from biocase_pipeline.stages.stage2 import _classify_ffmpeg_stderr, _decode_and_measure_one, run_stage2
from biocase_pipeline.stages.stage3 import _extract_wav_info_tags, run_stage3


def _write_sine_wav(
    path: Path, sr: int = 16000, dur_s: float = 0.5, channels: int = 1, amp: float = 0.4, antiphase: bool = False
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(sr * dur_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(max(-32767, min(32767, amp * 32767.0 * math.sin(2.0 * math.pi * 1000.0 * i / sr))))
            for c in range(channels):
                sample = -val if (antiphase and c == 1) else val
                frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))


def _write_wav_with_riff_info(path: Path, info_fields: dict[bytes, str]) -> None:
    """Write a minimal valid PCM WAV containing a RIFF LIST/INFO chunk."""
    _write_sine_wav(path, sr=16000, dur_s=0.25, channels=1, amp=0.3)
    raw = path.read_bytes()
    info_payload = bytearray(b"INFO")
    for k, v in info_fields.items():
        v_bytes = v.encode("utf-8") + b"\x00"
        info_payload.extend(k[:4])
        info_payload.extend(struct.pack("<I", len(v_bytes)))
        info_payload.extend(v_bytes)
        if len(v_bytes) & 1:
            info_payload.extend(b"\x00")
    list_chunk = b"LIST" + struct.pack("<I", len(info_payload)) + bytes(info_payload)
    new_raw = bytearray(raw) + list_chunk
    struct.pack_into("<I", new_raw, 4, len(new_raw) - 8)
    path.write_bytes(bytes(new_raw))


def _make_config(primary_root: Path, output_root: Path, dup_sr: int = 16000) -> tuple[DatasetConfig, dict, str]:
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
        "processing": {
            "decoder": {"engine": "ffmpeg", "version": None},
            "resampler": {"engine": "soxr", "quality": "VHQ"},
            "duplicate_analysis": {"sample_rate_hz": dup_sr, "channels": 1},
        },
    }
    return DatasetConfig.model_validate(raw), raw, compute_config_hash(raw)


def test_stage0_rejects_missing_root_and_nested_output(tmp_path: Path) -> None:
    missing_root = tmp_path / "does_not_exist"
    out_root = tmp_path / "out"
    cfg, raw, _ = _make_config(missing_root, out_root)
    with pytest.raises(FileNotFoundError):
        run_stage0(cfg, raw, run_id="test_run")

    real_root = tmp_path / "dataset"
    _write_sine_wav(real_root / "background/a.wav")
    nested_out = real_root / "nested_out"
    cfg2, raw2, _ = _make_config(real_root, nested_out)
    with pytest.raises(ValueError, match="outside primary_root"):
        run_stage0(cfg2, raw2, run_id="test_run")


def test_cli_validates_paths_before_creating_logs(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    _write_sine_wav(ds_root / "background/a.wav")
    nested_out = ds_root / "bad_output"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f'schema_version: "1.4"\ndataset_version: "1.0.0"\nconfig_status: "test"\n'
        f'paths:\n  primary_root: "{ds_root.as_posix()}"\n  output_root: "{nested_out.as_posix()}"\n'
        f'corpus:\n  structure: "s"\nformal_use:\n  status_enum: ["unknown"]\n  allowed_statuses_for_formal_splits: ["permitted"]\n'
        f'identity:\n  relative_path_format: "posix"\n',
        encoding="utf-8",
    )
    runner = CliRunner()
    res = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path), "--stage", "0"])
    assert res.exit_code != 0
    assert not nested_out.exists()


def test_stage_dependencies_enforced(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav")
    cfg, raw, ch = _make_config(ds_root, out_root)

    with pytest.raises(RuntimeError, match="Stage 0 dependency"):
        run_stage1(cfg, run_id="r1", config_hash=ch)

    run_stage0(cfg, raw, run_id="r1")
    with pytest.raises(FileNotFoundError, match="Stage 1 output"):
        run_stage2(cfg, run_id="r1", config_hash=ch)

    run_stage1(cfg, run_id="r1", config_hash=ch)
    with pytest.raises(RuntimeError, match="Stage 2 is not marked completed"):
        run_stage3(cfg, run_id="r1", config_hash=ch)


def test_stage1_broken_and_external_symlinks_safe(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav")
    broken = ds_root / "background/broken_link.wav"
    try:
        broken.symlink_to(tmp_path / "nonexistent_target.wav")
    except OSError:
        # Windows without Developer Mode may disallow symlink creation; test via mock
        broken.write_bytes(b"placeholder")
        with mock.patch("biocase_pipeline.stages.stage1._is_reparse_or_symlink", side_effect=lambda p: p.name == "broken_link.wav"):
            with mock.patch(
                "biocase_pipeline.stages.stage1._safe_is_external_or_broken_link",
                return_value=(True, "broken_or_unresolvable_symlink_or_junction"),
            ):
                cfg, raw, ch = _make_config(ds_root, out_root)
                run_stage0(cfg, raw, run_id="r_sym")
                res = run_stage1(cfg, run_id="r_sym", config_hash=ch)
                assert res["total_files"] == 2
                fdf = pd.read_parquet(out_root / "facts/files.parquet").set_index("filename")
                assert fdf.loc["broken_link.wav", "inventory_status"] == "skipped_symlink_or_junction"
        return

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r_sym")
    res = run_stage1(cfg, run_id="r_sym", config_hash=ch)
    assert res["total_files"] == 2
    fdf = pd.read_parquet(out_root / "facts/files.parquet").set_index("filename")
    assert fdf.loc["broken_link.wav", "inventory_status"] == "skipped_symlink_or_junction"


def test_resume_invalidates_on_changed_input_and_config_and_verify_catches_tamper(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    f1 = ds_root / "background/background__esc50__1-100210-B-36.wav"
    _write_sine_wav(f1, sr=16000)

    cfg, raw, ch = _make_config(ds_root, out_root, dup_sr=16000)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=1, max_workers=1)
    run_stage3(cfg, run_id="r1", config_hash=ch)

    # Normal resume skips
    assert run_stage1(cfg, run_id="r2", config_hash=ch, resume=True)["status"] == "skipped_completed"
    assert run_stage2(cfg, run_id="r2", config_hash=ch, resume=True, batch_size=1)["status"] == "skipped_completed"

    # Config change invalidates resume
    cfg_new, raw_new, ch_new = _make_config(ds_root, out_root, dup_sr=8000)
    assert run_stage0(cfg_new, raw_new, run_id="r3", resume=True)["status"] == "completed"
    assert run_stage1(cfg_new, run_id="r3", config_hash=ch_new, resume=True)["status"] == "completed"
    s2_new = run_stage2(cfg_new, run_id="r3", config_hash=ch_new, resume=True, batch_size=1, max_workers=1)
    assert s2_new["status"] == "completed"
    dup_df = pd.read_parquet(out_root / "facts/duplicate_analysis_manifest.parquet")
    assert int(dup_df.iloc[0]["dup_sample_rate_hz"]) == 8000

    # Tampering with output fails verify-only checksum check
    run_stage3(cfg_new, run_id="r3", config_hash=ch_new)
    report_path = out_root / "reports/provenance_coverage_report.md"
    orig_report = report_path.read_text(encoding="utf-8")
    report_path.write_text(orig_report + "\nTAMPERED\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Checksum mismatch"):
        run_stage3(cfg_new, run_id="r3", config_hash=ch_new, verify_only=True)
    report_path.write_text(orig_report, encoding="utf-8")

    # Tampering with source file fails Stage 1 verify-only source integrity check
    _write_sine_wav(f1, sr=16000, amp=0.9)
    with pytest.raises(AssertionError, match="Source file"):
        run_stage1(cfg_new, run_id="r3", config_hash=ch_new, verify_only=True)


def test_stage2_antiphase_per_channel_clipping_and_audio_content_id(tmp_path: Path) -> None:
    f_anti = tmp_path / "antiphase_clip.wav"
    _write_sine_wav(f_anti, sr=16000, dur_s=0.4, channels=2, amp=1.0, antiphase=True)
    rec_anti = _decode_and_measure_one("inst_anti", f_anti, "ffmpeg-test")
    assert rec_anti["decode_status"] == "ok"
    assert rec_anti["antiphase_risk_flag"] is True
    assert rec_anti["channel_correlation"] < -0.9
    # Per-channel metrics must detect clipping & full RMS even though L+R == 0
    assert rec_anti["rms"] > 0.5
    assert rec_anti["clipping_samples"] > 0
    assert rec_anti["channel_clipping_left"] > 0
    assert rec_anti["channel_clipping_right"] > 0

    # audio_content_id must differ across sample rates and channel counts
    f_16k = tmp_path / "s16.wav"
    f_32k = tmp_path / "s32.wav"
    _write_sine_wav(f_16k, sr=16000, dur_s=0.2, channels=1)
    _write_sine_wav(f_32k, sr=32000, dur_s=0.2, channels=1)
    r16 = _decode_and_measure_one("i16", f_16k, "ffmpeg-test")
    r32 = _decode_and_measure_one("i32", f_32k, "ffmpeg-test")
    assert r16["audio_content_id"] != r32["audio_content_id"]


def test_stage2_stderr_classification_and_timeout(tmp_path: Path) -> None:
    fatal, warn = _classify_ffmpeg_stderr(
        "Estimating duration from bitrate, this may be inaccurate\nInvalid data found when processing input"
    )
    assert "Invalid data found" in fatal
    assert "Estimating duration" in warn

    # Timeout protection test using a short subprocess sleep wrapper or tiny timeout
    f_wav = tmp_path / "t.wav"
    _write_sine_wav(f_wav, sr=16000, dur_s=0.5)
    fake_probe = {
        "container_format": "wav",
        "codec_name": "pcm_s16le",
        "codec_long_name": "PCM",
        "native_sample_rate_hz": 16000,
        "channels": 1,
        "channel_layout": "mono",
        "bit_depth": 16,
        "sample_fmt": "s16",
        "bit_rate_bps": 256000,
        "header_duration_s": 0.5,
    }
    with mock.patch("biocase_pipeline.stages.stage2._probe_audio", return_value=fake_probe):
        with mock.patch("biocase_pipeline.stages.stage2.subprocess.Popen") as mock_popen:
            class _HangingProc:
                def __init__(self) -> None:
                    self.killed = False
                    self.stdout = mock.MagicMock()
                    self.stderr = mock.MagicMock()
                    self.stderr.read = mock.MagicMock(return_value=b"")

                    def _slow_read(_n: int) -> bytes:
                        while not self.killed:
                            time.sleep(0.02)
                        return b""

                    self.stdout.read = _slow_read

                def kill(self) -> None:
                    self.killed = True

                def wait(self, timeout: float | None = None) -> int:
                    return -9

            mock_popen.return_value = _HangingProc()
            rec = _decode_and_measure_one("inst_to", f_wav, "ffmpeg-test", decode_timeout_s=0.05)
            assert rec["decode_status"] == "decode_timeout"
            assert rec["truncation_suspected"] is True
            assert rec["model_eligible"] is False


def test_stage3_provenance_esc50_grouping_wav_info_sidecar_and_rw_raw(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    f_esc_a = ds_root / "background/background__esc50__1-115545-A-48.wav"
    f_esc_b = ds_root / "background/background__esc50__1-115545-B-48.wav"
    f_rw = ds_root / "red_billed_quelea/quelea__rwtrain__sel12_01.wav"
    f_info = ds_root / "others/other_birds_001.wav"
    f_side = ds_root / "others/other_birds_002.wav"
    f_side_json = ds_root / "others/other_birds_002.wav.json"

    _write_sine_wav(f_esc_a, sr=44100)
    _write_sine_wav(f_esc_b, sr=44100)
    _write_sine_wav(f_rw, sr=16000)
    _write_wav_with_riff_info(
        f_info,
        {b"INAM": "Tropical Boubou", b"IART": "Jane Doe", b"ICOP": "CC BY 4.0 https://example.org/rec/99"},
    )
    _write_sine_wav(f_side, sr=22050)
    f_side_json.write_text(
        json.dumps(
            {
                "relative_path": "others/other_birds_002.wav",
                "source_site": "macaulay_library",
                "source_dataset": "ML",
                "source_recording_id": "ML12345",
                "license": "Academic Use",
            }
        ),
        encoding="utf-8",
    )

    assert _extract_wav_info_tags(f_info)["RIFF_INFO:INAM"] == "Tropical Boubou"

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=10, max_workers=2)
    run_stage3(cfg, run_id="r1", config_hash=ch)
    assert run_stage3(cfg, run_id="r1", config_hash=ch, verify_only=True)["status"] == "verified"

    sm = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    by_fn = sm.assign(fn=sm["instance_id"].map(
        pd.read_parquet(out_root / "facts/files.parquet").set_index("instance_id")["filename"]
    )).set_index("fn")

    # ESC-50 parent Freesound ID grouping & metadata
    assert by_fn.loc["background__esc50__1-115545-A-48.wav", "parent_recording_id"] == "freesound:115545"
    assert by_fn.loc["background__esc50__1-115545-B-48.wav", "parent_recording_id"] == "freesound:115545"
    assert int(by_fn.loc["background__esc50__1-115545-A-48.wav", "esc50_fold"]) == 1
    assert by_fn.loc["background__esc50__1-115545-A-48.wav", "esc50_take"] == "A"
    assert int(by_fn.loc["background__esc50__1-115545-A-48.wav", "esc50_class_id"]) == 48

    # rwtrain must NOT be promoted to source_dataset
    assert by_fn.loc["quelea__rwtrain__sel12_01.wav", "source_site"] == "unknown"
    assert by_fn.loc["quelea__rwtrain__sel12_01.wav", "source_dataset"] == "unknown"
    assert by_fn.loc["quelea__rwtrain__sel12_01.wav", "raw_source_tag"] == "rwtrain"

    # WAV RIFF INFO extraction
    assert by_fn.loc["other_birds_001.wav", "source_label"] == "Tropical Boubou"
    assert by_fn.loc["other_birds_001.wav", "recordist"] == "Jane Doe"
    assert "CC BY 4.0" in by_fn.loc["other_birds_001.wav", "license"]

    # Sidecar extraction
    assert by_fn.loc["other_birds_002.wav", "source_site"] == "macaulay_library"
    assert by_fn.loc["other_birds_002.wav", "has_sidecar_metadata"] == True  # noqa: E712


def _encode_mp3_with_ffmpeg(wav_path: Path, mp3_path: Path) -> None:
    import subprocess

    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(wav_path), "-codec:a", "libmp3lame", "-b:a", "128k", str(mp3_path)],
        check=True,
        timeout=30,
    )


def test_stage1_resume_detects_changed_content_with_restored_mtime(tmp_path: Path) -> None:
    import os

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    f1 = ds_root / "background/a.wav"
    _write_sine_wav(f1, sr=16000, dur_s=0.3, amp=0.2)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    orig_cid = pd.read_parquet(out_root / "facts/files.parquet").iloc[0]["content_id"]
    st_before = os.lstat(f1)

    # Overwrite with identical byte length and restore exact mtime/atime
    _write_sine_wav(f1, sr=16000, dur_s=0.3, amp=0.8)
    os.utime(f1, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    assert os.lstat(f1).st_size == st_before.st_size
    assert os.lstat(f1).st_mtime_ns == st_before.st_mtime_ns

    res = run_stage1(cfg, run_id="r2", config_hash=ch, resume=True)
    assert res["status"] == "completed"
    new_cid = pd.read_parquet(out_root / "facts/files.parquet").iloc[0]["content_id"]
    assert new_cid != orig_cid


def test_code_fingerprint_invalidates_resume_and_verify(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav")
    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)

    with mock.patch("biocase_pipeline.checkpoint.get_code_fingerprint", return_value="deadbeef:0000"):
        with pytest.raises(AssertionError, match="code_fingerprint mismatch"):
            run_stage1(cfg, run_id="r1", config_hash=ch, verify_only=True)
        res = run_stage0(cfg, raw, run_id="r2", resume=True)
        assert res["status"] == "completed"


def test_stage2_corrupted_batch_checkpoint_redecoded(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav", sr=16000)
    _write_sine_wav(ds_root / "background/b.wav", sr=16000)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=1, max_workers=1)

    # Corrupt batch 0 parquet without updating its .sha256
    b0 = out_root / "derived/_checkpoints/stage2/batch_0000.parquet"
    b0.write_bytes(b"CORRUPTED_PARQUET_BYTES")
    # Also mark stage 2 in_progress so resume enters batch loop
    from biocase_pipeline.checkpoint import mark_stage_started

    mark_stage_started(out_root, "2", "r_interrupted")
    res = run_stage2(cfg, run_id="r2", config_hash=ch, resume=True, batch_size=1, max_workers=1)
    assert res["status"] == "completed"
    assert res["decode_ok"] == 2


def test_stage2_truncation_wav_mp3_trailing_junk_and_large_stderr(tmp_path: Path) -> None:
    # 1. WAV truncated to 50% and 95%
    wav_full = tmp_path / "full.wav"
    _write_sine_wav(wav_full, sr=16000, dur_s=2.0, channels=1)
    wav_bytes = wav_full.read_bytes()

    wav_50 = tmp_path / "wav_50.wav"
    wav_50.write_bytes(wav_bytes[: len(wav_bytes) // 2])
    r_w50 = _decode_and_measure_one("w50", wav_50, "ffmpeg-test")
    assert r_w50["container_integrity"] == "wav_chunk_truncated"
    assert r_w50["truncation_status"] == "truncated"
    assert r_w50["truncation_suspected"] is True

    wav_95 = tmp_path / "wav_95.wav"
    wav_95.write_bytes(wav_bytes[: int(len(wav_bytes) * 0.95)])
    r_w95 = _decode_and_measure_one("w95", wav_95, "ffmpeg-test")
    assert r_w95["container_integrity"] == "wav_chunk_truncated"
    assert r_w95["truncation_status"] == "truncated"
    assert r_w95["truncation_suspected"] is True

    # 2. MP3 truncated to 50% and 90%, plus complete MP3 with trailing junk
    mp3_full = tmp_path / "full.mp3"
    _encode_mp3_with_ffmpeg(wav_full, mp3_full)
    mp3_bytes = mp3_full.read_bytes()

    mp3_50 = tmp_path / "mp3_50.mp3"
    mp3_50.write_bytes(mp3_bytes[: len(mp3_bytes) // 2])
    r_m50 = _decode_and_measure_one("m50", mp3_50, "ffmpeg-test")
    assert r_m50["truncation_suspected"] is True

    mp3_90 = tmp_path / "mp3_90.mp3"
    mp3_90.write_bytes(mp3_bytes[: int(len(mp3_bytes) * 0.90)])
    r_m90 = _decode_and_measure_one("m90", mp3_90, "ffmpeg-test")
    assert r_m90["truncation_suspected"] is True

    mp3_junk = tmp_path / "mp3_junk.mp3"
    mp3_junk.write_bytes(mp3_bytes + (b"\x00\xAB" * 1000))
    r_junk = _decode_and_measure_one("mjunk", mp3_junk, "ffmpeg-test")
    assert r_junk["truncation_suspected"] is False
    assert r_junk["truncation_status"] in {"ok", "uncertain"}
    assert r_junk["integrity_disposition"] in {"eligible", "hold_uncertain_integrity"}
    assert r_junk["model_eligible"] is (r_junk["integrity_disposition"] == "eligible")

    # 3. Large stderr (>64 KB) must not deadlock
    fake_probe = {
        "container_format": "wav",
        "codec_name": "pcm_s16le",
        "codec_long_name": "PCM",
        "native_sample_rate_hz": 16000,
        "channels": 1,
        "channel_layout": "mono",
        "bit_depth": 16,
        "sample_fmt": "s16",
        "bit_rate_bps": 256000,
        "header_duration_s": 0.1,
    }
    pcm_payload = np.zeros(1600, dtype="<f4").tobytes()
    big_stderr = b"Estimating duration from bitrate, this may be inaccurate\n" * 2500  # >140 KB

    with mock.patch("biocase_pipeline.stages.stage2._probe_audio", return_value=fake_probe):
        with mock.patch("biocase_pipeline.stages.stage2.subprocess.Popen") as mock_popen:
            class _BigStderrProc:
                def __init__(self) -> None:
                    self._out_done = False
                    self._err_pos = 0
                    self.stdout = mock.MagicMock()
                    self.stderr = mock.MagicMock()

                    def _read_out(_n: int) -> bytes:
                        if self._out_done:
                            return b""
                        self._out_done = True
                        return pcm_payload

                    def _read_err(n: int) -> bytes:
                        if self._err_pos >= len(big_stderr):
                            return b""
                        chunk = big_stderr[self._err_pos : self._err_pos + n]
                        self._err_pos += len(chunk)
                        return chunk

                    self.stdout.read = _read_out
                    self.stderr.read = _read_err

                def poll(self) -> int:
                    return 0

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            mock_popen.return_value = _BigStderrProc()
            r_big = _decode_and_measure_one("big_err", wav_full, "ffmpeg-test", decode_timeout_s=5.0)
            assert r_big["decode_status"] == "ok"
            assert r_big["truncation_suspected"] is False


def test_stage3_esc50_cc_by_nc_3_wcop_tcop_rw_tags_and_conflicts(tmp_path: Path) -> None:
    from mutagen.id3 import ID3, TCOP, TIT2, TPE1, WCOP

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # ESC-50
    f_esc = ds_root / "background/background__esc50__2-101296-A-19.wav"
    _write_sine_wav(f_esc, sr=44100)

    # MP3 with WCOP URL + TCOP CC BY 4.0
    f_wav_tmp = tmp_path / "tmp_xc.wav"
    _write_sine_wav(f_wav_tmp, sr=32000)
    f_xc_mp3 = ds_root / "common_bulbul/bulbul__xc__XC777777.mp3"
    f_xc_mp3.parent.mkdir(parents=True, exist_ok=True)
    _encode_mp3_with_ffmpeg(f_wav_tmp, f_xc_mp3)
    id3 = ID3()
    id3.add(TIT2(encoding=3, text=["Common Bulbul"]))
    id3.add(TPE1(encoding=3, text=["Alice"]))
    id3.add(WCOP(url="https://creativecommons.org/licenses/by/4.0/"))
    id3.add(TCOP(encoding=3, text=["2025 Alice (CC BY 4.0)"]))
    id3.save(f_xc_mp3)

    # rwtrain WAV that actually HAS embedded RIFF INFO tags + conflicting sidecar
    f_rw = ds_root / "red_billed_quelea/quelea__rwtrain__clip_99.wav"
    _write_wav_with_riff_info(f_rw, {b"INAM": "Red-billed Quelea", b"IART": "Bob"})
    (ds_root / "red_billed_quelea/quelea__rwtrain__clip_99.wav.json").write_text(
        json.dumps({"relative_path": "red_billed_quelea/quelea__rwtrain__clip_99.wav", "recordist": "Mallory"}),
        encoding="utf-8",
    )

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=10, max_workers=2)
    run_stage3(cfg, run_id="r1", config_hash=ch)
    assert run_stage3(cfg, run_id="r1", config_hash=ch, verify_only=True)["status"] == "verified"

    sm = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    by_fn = sm.assign(fn=sm["instance_id"].map(
        pd.read_parquet(out_root / "facts/files.parquet").set_index("instance_id")["filename"]
    )).set_index("fn")

    # ESC-50 compilation license separate from individual clip license
    assert "CC BY-NC 3.0" in by_fn.loc["background__esc50__2-101296-A-19.wav", "compilation_license"]
    assert by_fn.loc["background__esc50__2-101296-A-19.wav", "license"] == "unresolved_individual_freesound_clip_license"

    # WCOP URL + TCOP
    xc_row = by_fn.loc["bulbul__xc__XC777777.mp3"]
    assert xc_row["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
    assert "CC BY 4.0" in xc_row["license"]
    assert "2025 Alice" in xc_row["attribution"]

    # rwtrain with embedded tags & conflict
    rw_row = by_fn.loc["quelea__rwtrain__clip_99.wav"]
    assert "no_embedded_tags_detected" not in rw_row["evidence_detail"]
    assert "embedded_tags_present_without_verified_site" in rw_row["evidence_detail"]
    assert rw_row["provenance_conflict_flag"] == True  # noqa: E712
    assert "conflict:recordist" in rw_row["evidence_detail"]


def test_esc50_preserves_individual_license_separately_from_compilation(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    f_emb = ds_root / "background/background__esc50__1-200001-A-1.wav"
    f_side = ds_root / "background/background__esc50__1-200002-A-1.wav"
    f_none = ds_root / "background/background__esc50__1-200003-A-1.wav"

    _write_wav_with_riff_info(f_emb, {b"ICOP": "CC0 1.0"})
    _write_sine_wav(f_side, sr=44100)
    (ds_root / "background/background__esc50__1-200002-A-1.wav.json").write_text(
        json.dumps({"relative_path": "background/background__esc50__1-200002-A-1.wav", "license": "CC BY 4.0"}),
        encoding="utf-8",
    )
    _write_sine_wav(f_none, sr=44100)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=10, max_workers=2)
    run_stage3(cfg, run_id="r1", config_hash=ch)

    sm = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    by_fn = sm.assign(fn=sm["instance_id"].map(
        pd.read_parquet(out_root / "facts/files.parquet").set_index("instance_id")["filename"]
    )).set_index("fn")

    assert by_fn.loc["background__esc50__1-200001-A-1.wav", "license"] == "CC0 1.0"
    assert "CC BY-NC 3.0" in by_fn.loc["background__esc50__1-200001-A-1.wav", "compilation_license"]
    assert by_fn.loc["background__esc50__1-200002-A-1.wav", "license"] == "CC BY 4.0"
    assert "CC BY-NC 3.0" in by_fn.loc["background__esc50__1-200002-A-1.wav", "compilation_license"]
    assert by_fn.loc["background__esc50__1-200003-A-1.wav", "license"] == "unresolved_individual_freesound_clip_license"


def test_stage2_uncertain_integrity_held_not_model_eligible(tmp_path: Path) -> None:
    wav_full = tmp_path / "full.wav"
    _write_sine_wav(wav_full, sr=16000, dur_s=1.0)
    mp3_full = tmp_path / "full.mp3"
    _encode_mp3_with_ffmpeg(wav_full, mp3_full)
    mp3_junk = tmp_path / "junk.mp3"
    mp3_junk.write_bytes(mp3_full.read_bytes() + b"\x00\xAB" * 500)

    # Simulate a warning classified as fatal_err on a complete-length MP3 -> uncertain disposition
    with mock.patch(
        "biocase_pipeline.stages.stage2._classify_ffmpeg_stderr",
        return_value=("Invalid data found at EOF", ""),
    ):
        rec = _decode_and_measure_one("inst_unc", mp3_junk, "ffmpeg-test")
        assert rec["decode_status"] == "ok"
        assert rec["truncation_status"] == "uncertain"
        assert rec["integrity_disposition"] == "hold_uncertain_integrity"
        assert rec["model_eligible"] is False


def test_stage3_detects_tampered_files_parquet_and_stale_stage2(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav", sr=16000)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=5, max_workers=1)
    run_stage3(cfg, run_id="r1", config_hash=ch)

    # 1. Add a new file and re-run ONLY Stage 1 -> Stage 2 is now stale even though config_hash matches!
    _write_sine_wav(ds_root / "background/b.wav", sr=16000)
    run_stage1(cfg, run_id="r2", config_hash=ch)
    with pytest.raises(AssertionError, match="files_signature"):
        run_stage3(cfg, run_id="r2", config_hash=ch)

    # 2. Tamper directly with facts/files.parquet -> Stage 2 and Stage 3 must detect checksum mismatch!
    files_pq = out_root / "facts/files.parquet"
    df_tamper = pd.read_parquet(files_pq)
    df_tamper.loc[0, "filename"] = "tampered.wav"
    df_tamper.to_parquet(files_pq, index=False)
    with pytest.raises(AssertionError, match="Checksum mismatch"):
        run_stage2(cfg, run_id="r3", config_hash=ch)


def test_stage2_detects_changed_source_audio(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    f1 = ds_root / "background/a.wav"
    _write_sine_wav(f1, sr=16000, amp=0.2)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=5, max_workers=1)

    # Modify source audio bytes after Stage 2
    _write_sine_wav(f1, sr=16000, amp=0.9)
    with pytest.raises(AssertionError, match="Source audio file"):
        run_stage2(cfg, run_id="r1", config_hash=ch, verify_only=True)


def test_mp3_streaming_integrity_bounded_memory(tmp_path: Path) -> None:
    from biocase_pipeline.stages.stage2 import _inspect_mp3_integrity

    wav_full = tmp_path / "s.wav"
    _write_sine_wav(wav_full, sr=16000, dur_s=2.0)
    mp3_full = tmp_path / "s.mp3"
    _encode_mp3_with_ffmpeg(wav_full, mp3_full)
    raw = mp3_full.read_bytes()

    # Force very small streaming chunks (128 bytes) to exercise cross-chunk frame parsing
    assert _inspect_mp3_integrity(mp3_full, chunk_size=128)["status"] == "ok"

    mp3_cut = tmp_path / "cut.mp3"
    mp3_cut.write_bytes(raw[: len(raw) // 2])
    assert _inspect_mp3_integrity(mp3_cut, chunk_size=128)["status"] == "mp3_frame_truncated"

    mp3_junk = tmp_path / "junk.mp3"
    mp3_junk.write_bytes(raw + b"\x11\x22\x33" * 200)
    assert _inspect_mp3_integrity(mp3_junk, chunk_size=128)["status"] == "mp3_trailing_junk"


def test_ffprobe_non_ascii_utf8_and_exception_isolation(tmp_path: Path) -> None:
    from mutagen.id3 import ID3, TIT2, TPE1

    wav_tmp = tmp_path / "u.wav"
    _write_sine_wav(wav_tmp, sr=16000, dur_s=0.3)
    mp3_utf8 = tmp_path / "utf8_tags.mp3"
    _encode_mp3_with_ffmpeg(wav_tmp, mp3_utf8)
    id3 = ID3()
    id3.add(TIT2(encoding=3, text=["São Tomé — Pycnonotus barbatus © 2025"]))
    id3.add(TPE1(encoding=3, text=["José Álvarez"]))
    id3.save(mp3_utf8)

    rec = _decode_and_measure_one("inst_utf8", mp3_utf8, "ffmpeg-test")
    assert rec["decode_status"] == "ok"

    # Exception isolation: missing file inside _decode_and_measure_one returns decode_error instead of crashing
    rec_missing = _decode_and_measure_one("inst_missing", tmp_path / "missing.wav", "ffmpeg-test")
    assert rec_missing["decode_status"] == "decode_error"


def test_instance_id_independent_of_absolute_root_location(tmp_path: Path) -> None:
    root_a = tmp_path / "loc_a/dataset"
    root_b = tmp_path / "deep/nested/loc_b/dataset"
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    _write_sine_wav(root_a / "common_bulbul/bulbul__xc__XC1001.wav", sr=16000)
    _write_sine_wav(root_b / "common_bulbul/bulbul__xc__XC1001.wav", sr=16000)

    cfg_a, raw_a, ch_a = _make_config(root_a, out_a)
    cfg_b, raw_b, ch_b = _make_config(root_b, out_b)
    run_stage0(cfg_a, raw_a, run_id="ra")
    run_stage1(cfg_a, run_id="ra", config_hash=ch_a)
    run_stage0(cfg_b, raw_b, run_id="rb")
    run_stage1(cfg_b, run_id="rb", config_hash=ch_b)

    fa = pd.read_parquet(out_a / "facts/files.parquet")
    fb = pd.read_parquet(out_b / "facts/files.parquet")
    assert fa["root_id"].tolist() == fb["root_id"].tolist()
    assert fa["instance_id"].tolist() == fb["instance_id"].tolist()


def test_stage3_rw_shared_date_tokens_flagged_without_merging(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    _write_sine_wav(ds_root / "common_bulbul/bulbul__rwtrain__ei1_sel_03240629_033821_72.wav")
    _write_sine_wav(ds_root / "common_bulbul/bulbul__rwtest__ei2_sel_15240629_033936_72.wav")
    _write_sine_wav(ds_root / "village_weaver/weaver__rwtrain__ei3_sel_1_ch01_240502_010101_56.wav")

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=5, max_workers=1)
    run_stage3(cfg, run_id="r1", config_hash=ch)

    sm = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    by_fn = sm.assign(fn=sm["instance_id"].map(
        pd.read_parquet(out_root / "facts/files.parquet").set_index("instance_id")["filename"]
    )).set_index("fn")

    assert by_fn.loc["bulbul__rwtrain__ei1_sel_03240629_033821_72.wav", "raw_date_token"] == "240629"
    assert by_fn.loc["bulbul__rwtrain__ei1_sel_03240629_033821_72.wav", "cross_split_token_candidate"] == True  # noqa: E712
    assert by_fn.loc["bulbul__rwtest__ei2_sel_15240629_033936_72.wav", "cross_split_token_candidate"] == True  # noqa: E712
    assert by_fn.loc["bulbul__rwtrain__ei1_sel_03240629_033821_72.wav", "raw_source_tag"] == "rwtrain"
    assert by_fn.loc["bulbul__rwtest__ei2_sel_15240629_033936_72.wav", "raw_source_tag"] == "rwtest"
    assert by_fn.loc["weaver__rwtrain__ei3_sel_1_ch01_240502_010101_56.wav", "cross_split_token_candidate"] == False  # noqa: E712


def test_cli_end_to_end_stages_0_to_3_and_verify_only(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/background__esc50__1-100210-B-36.wav", sr=44100)
    _write_sine_wav(ds_root / "common_bulbul/bulbul__xc__XC1009597.wav", sr=32000)

    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "dataset_v1.yaml"
    cfg_path.write_text(
        'schema_version: "1.4"\ndataset_version: "1.0.0"\nconfig_status: "test"\n'
        'paths:\n  primary_root: "./dataset"\n  output_root: "./out"\n'
        'corpus:\n  structure: "single_unified_root_with_source_provided_category_folders"\n'
        'formal_use:\n  status_enum: ["permitted", "pending", "not_permitted", "unknown"]\n'
        '  allowed_statuses_for_formal_splits: ["permitted"]\n'
        'identity:\n  relative_path_format: "posix"\n',
        encoding="utf-8",
    )
    runner = CliRunner()
    res_run = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path)])
    assert res_run.exit_code == 0, res_run.output
    res_ver = runner.invoke(cli_main, ["run", "--profile", "local", "--config", str(cfg_path), "--verify-only"])
    assert res_ver.exit_code == 0, res_ver.output


def test_stage2_resume_verifies_source_audio_sha256_before_skip_and_batch_reuse(tmp_path: Path) -> None:
    import os
    from biocase_pipeline.checkpoint import mark_stage_started

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    f1 = ds_root / "background/a.wav"
    f2 = ds_root / "background/b.wav"
    _write_sine_wav(f1, sr=16000, dur_s=0.3, amp=0.2)
    _write_sine_wav(f2, sr=16000, dur_s=0.3, amp=0.2)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=1, max_workers=1)

    orig_bytes = f1.read_bytes()
    st_before = os.lstat(f1)

    # Overwrite f1 with identical byte size and restored mtime
    _write_sine_wav(f1, sr=16000, dur_s=0.3, amp=0.8)
    os.utime(f1, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    assert os.lstat(f1).st_size == st_before.st_size
    assert os.lstat(f1).st_mtime_ns == st_before.st_mtime_ns

    # Completed Stage 2 --resume must verify source audio hashes instead of trusting output checksums alone
    with pytest.raises(AssertionError, match="Source audio file SHA-256 changed"):
        run_stage2(cfg, run_id="r2", config_hash=ch, resume=True, batch_size=1, max_workers=1)

    # Interrupted Stage 2 --resume must also verify source audio hashes before reusing batch checkpoints
    mark_stage_started(out_root, "2", "r_interrupted")
    with pytest.raises(AssertionError, match="Source audio file SHA-256 changed"):
        run_stage2(cfg, run_id="r3", config_hash=ch, resume=True, batch_size=1, max_workers=1)

    # Restoring original bytes allows --resume to complete cleanly
    f1.write_bytes(orig_bytes)
    os.utime(f1, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    res = run_stage2(cfg, run_id="r4", config_hash=ch, resume=True, batch_size=1, max_workers=1)
    assert res["status"] == "completed"
    assert res["decode_ok"] == 2


def test_stage3_verifies_audio_and_sidecar_integrity_against_stage1(tmp_path: Path) -> None:
    import os

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    f_audio = ds_root / "others/other_birds_001.wav"
    f_sidecar = ds_root / "others/other_birds_001.wav.json"

    _write_wav_with_riff_info(f_audio, {b"INAM": "Common Bulbul", b"IART": "Alice"})
    sidecar_a = json.dumps(
        {"relative_path": "others/other_birds_001.wav", "source_site": "macaulay_library"}
    )
    sidecar_b = json.dumps(
        {"relative_path": "others/other_birds_001.wav", "source_site": "xenocanto_mirror"}
    )
    assert len(sidecar_a.encode("utf-8")) == len(sidecar_b.encode("utf-8"))
    f_sidecar.write_text(sidecar_a, encoding="utf-8")

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=5, max_workers=1)

    orig_audio = f_audio.read_bytes()
    st_audio = os.lstat(f_audio)
    st_sidecar = os.lstat(f_sidecar)

    # 1. Modify audio file after Stage 1 -> Stage 3 must detect before extracting provenance
    _write_wav_with_riff_info(f_audio, {b"INAM": "VillageWeaver", b"IART": "Alice"})
    os.utime(f_audio, ns=(st_audio.st_atime_ns, st_audio.st_mtime_ns))
    with pytest.raises(AssertionError, match="Source audio file SHA-256 changed"):
        run_stage3(cfg, run_id="r1", config_hash=ch)
    assert not (out_root / "facts/source_metadata.parquet").exists()

    # Restore audio, then modify sidecar with identical length & restored mtime -> Stage 3 must detect
    f_audio.write_bytes(orig_audio)
    os.utime(f_audio, ns=(st_audio.st_atime_ns, st_audio.st_mtime_ns))
    f_sidecar.write_text(sidecar_b, encoding="utf-8")
    os.utime(f_sidecar, ns=(st_sidecar.st_atime_ns, st_sidecar.st_mtime_ns))
    with pytest.raises(AssertionError, match="Source sidecar file SHA-256 changed"):
        run_stage3(cfg, run_id="r1", config_hash=ch)
    assert not (out_root / "facts/source_metadata.parquet").exists()

    # Restore sidecar -> Stage 3 succeeds; subsequent sidecar tamper breaks both --resume and --verify-only
    f_sidecar.write_text(sidecar_a, encoding="utf-8")
    os.utime(f_sidecar, ns=(st_sidecar.st_atime_ns, st_sidecar.st_mtime_ns))
    assert run_stage3(cfg, run_id="r1", config_hash=ch)["status"] == "completed"

    f_sidecar.write_text(sidecar_b, encoding="utf-8")
    os.utime(f_sidecar, ns=(st_sidecar.st_atime_ns, st_sidecar.st_mtime_ns))
    with pytest.raises(AssertionError, match="Source sidecar file SHA-256 changed"):
        run_stage3(cfg, run_id="r2", config_hash=ch, resume=True)
    with pytest.raises(AssertionError, match="Source sidecar file SHA-256 changed"):
        run_stage3(cfg, run_id="r2", config_hash=ch, verify_only=True)


def test_stage2_soxr_version_in_fingerprint_invalidates_stale_results(tmp_path: Path) -> None:
    import soxr

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav", sr=44100, dur_s=0.3)

    cfg, raw, ch = _make_config(ds_root, out_root, dup_sr=16000)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=5, max_workers=1)

    status_data = json.loads((out_root / "stage_status.json").read_text(encoding="utf-8"))
    assert status_data["stages"]["2"]["fingerprints"]["resampler_version"] == f"soxr_{soxr.__version__}"

    ckpt_meta = json.loads((out_root / "derived/_checkpoints/stage2/checkpoint_meta.json").read_text(encoding="utf-8"))
    assert ckpt_meta["resampler_version"] == f"soxr_{soxr.__version__}"

    with mock.patch("biocase_pipeline.stages.stage2.soxr.__version__", "9.9.9"):
        with pytest.raises(AssertionError, match="resampler_version"):
            run_stage2(cfg, run_id="r1", config_hash=ch, verify_only=True)

        res_resume = run_stage2(cfg, run_id="r2", config_hash=ch, resume=True, batch_size=5, max_workers=1)
        assert res_resume["status"] == "completed"

        status_updated = json.loads((out_root / "stage_status.json").read_text(encoding="utf-8"))
        assert status_updated["stages"]["2"]["fingerprints"]["resampler_version"] == "soxr_9.9.9"
        dup_df = pd.read_parquet(out_root / "facts/duplicate_analysis_manifest.parquet")
        assert dup_df.iloc[0]["dup_resampler"] == "soxr_9.9.9_VHQ"


def test_code_fingerprint_unaffected_by_git_doc_commit_and_tracks_code(tmp_path: Path) -> None:
    from biocase_pipeline.checkpoint import get_code_fingerprint

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav", sr=16000, dur_s=0.3)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=5, max_workers=1)
    run_stage3(cfg, run_id="r1", config_hash=ch)

    fp_before = get_code_fingerprint()
    status_data = json.loads((out_root / "stage_status.json").read_text(encoding="utf-8"))
    assert status_data["stages"]["3"]["code_fingerprint"] == fp_before
    assert "git_commit" in status_data["stages"]["3"]
    assert status_data["stages"]["3"]["git_commit"] not in fp_before

    # Simulate a documentation-only commit changing Git HEAD without modifying src/biocase_pipeline/**/*.py
    with mock.patch("biocase_pipeline.checkpoint.get_git_commit", return_value="9999deadbeef"):
        assert get_code_fingerprint() == fp_before
        assert run_stage0(cfg, raw, run_id="r2", resume=True)["status"] == "skipped_completed"
        assert run_stage1(cfg, run_id="r2", config_hash=ch, resume=True)["status"] == "skipped_completed"
        assert run_stage2(cfg, run_id="r2", config_hash=ch, resume=True)["status"] == "skipped_completed"
        assert run_stage3(cfg, run_id="r2", config_hash=ch, resume=True)["status"] == "skipped_completed"
        assert run_stage3(cfg, run_id="r2", config_hash=ch, verify_only=True)["status"] == "verified"


def test_stage3_actual_rw_patterns_and_cross_split_evidence_separation(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # All 6 real RW shapes observed in report/_dataset_audit/All_Files.csv + weak-date vs session overlap cases
    files = [
        "common_bulbul/bulbul__rwtest__ei3224123340_sel_01_ch01_240629_121304_82.wav",
        "red_billed_quelea/quelea__rwtest__sel12_05_ch01_240719_215937_40.wav",
        "red_billed_quelea/quelea__rwtest__sel_04_ch01_240719_215340_17.wav",
        "red_billed_quelea/quelea__rwtest__sel1804_ch01_240719_235712_87.wav",
        "common_bulbul/bulbul__rwtest__ei3224123325_sel_15240629_033936_72.wav",
        "village_weaver/weaver__rwtrain__ei3224119429_sel_130_ch01-02_240502_121514_75.wav",
        # Weak date-only overlap with 240719 in red_billed_quelea (different ch/tail/sel/time)
        "red_billed_quelea/quelea__rwtrain__sel_99_ch02_240719_100000_99.wav",
        # Stronger session-key overlap with quelea__rwtest__sel12_05_ch01_240719_215937_40.wav (same date+ch01+tail=40)
        "red_billed_quelea/quelea__rwtrain__sel12_01_ch01_240719_215800_40.wav",
    ]
    for rel in files:
        _write_sine_wav(ds_root / rel, sr=16000, dur_s=0.15)

    cfg, raw, ch = _make_config(ds_root, out_root)
    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=10, max_workers=2)
    run_stage3(cfg, run_id="r1", config_hash=ch)
    assert run_stage3(cfg, run_id="r1", config_hash=ch, verify_only=True)["status"] == "verified"

    sm = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    by_fn = sm.assign(
        fn=sm["instance_id"].map(pd.read_parquet(out_root / "facts/files.parquet").set_index("instance_id")["filename"])
    ).set_index("fn")

    # 1. Exact prompt example: quelea__rwtest__sel12_05_ch01_240719_215937_40.wav
    r_sel12 = by_fn.loc["quelea__rwtest__sel12_05_ch01_240719_215937_40.wav"]
    assert r_sel12["raw_selection_token"] == "12_05"
    assert r_sel12["raw_channel_token"] == "ch01"
    assert r_sel12["raw_date_token"] == "240719"
    assert r_sel12["raw_time_token"] == "215937"
    assert r_sel12["raw_tail_token"] == "40"
    assert pd.isna(r_sel12["raw_ei_token"])
    assert r_sel12["cross_split_session_candidate"] == True  # noqa: E712
    assert r_sel12["cross_split_evidence_tier"] == "session_token_candidate"

    # 2. Concatenated sel+date without channel: MUST NOT invent a channel token
    r_noch = by_fn.loc["bulbul__rwtest__ei3224123325_sel_15240629_033936_72.wav"]
    assert r_noch["raw_ei_token"] == "ei3224123325"
    assert r_noch["raw_selection_token"] == "15"
    assert r_noch["raw_date_token"] == "240629"
    assert r_noch["raw_time_token"] == "033936"
    assert r_noch["raw_tail_token"] == "72"
    assert pd.isna(r_noch["raw_channel_token"])

    # 3. Dual channel ch01-02
    r_ch12 = by_fn.loc["weaver__rwtrain__ei3224119429_sel_130_ch01-02_240502_121514_75.wav"]
    assert r_ch12["raw_channel_token"] == "ch01-02"
    assert r_ch12["raw_selection_token"] == "130"

    # 4. Weak date-only overlap MUST NOT imply session/leakage candidate
    r_weak = by_fn.loc["quelea__rwtrain__sel_99_ch02_240719_100000_99.wav"]
    assert r_weak["cross_split_weak_date_overlap"] == True  # noqa: E712
    assert r_weak["cross_split_session_candidate"] == False  # noqa: E712
    assert r_weak["cross_split_token_candidate"] == False  # noqa: E712
    assert r_weak["cross_split_evidence_tier"] == "weak_date_overlap"

    # 5. Another pattern without session match on 240719 also stays weak_date_overlap
    r_17 = by_fn.loc["quelea__rwtest__sel_04_ch01_240719_215340_17.wav"]
    assert r_17["raw_selection_token"] == "04"
    assert r_17["cross_split_weak_date_overlap"] == True  # noqa: E712
    assert r_17["cross_split_session_candidate"] == False  # noqa: E712


def test_stage2_stereo_antiphase_dead_channel_imbalance_and_recovery_status(tmp_path: Path) -> None:
    def _write_custom_stereo(path: Path, left: np.ndarray, right: np.ndarray, sr: int = 16000) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.stack([left, right], axis=1)
        pcm_i16 = np.clip(pcm * 32767.0, -32767, 32767).astype("<i2")
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_i16.tobytes())

    t = np.arange(int(16000 * 0.4), dtype=np.float64) / 16000.0
    sig = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)

    # 1. Symmetric anti-phase (L = -R): must NOT hash silence; must mark unavailable
    f_anti = tmp_path / "anti_sym.wav"
    _write_custom_stereo(f_anti, sig, -sig)
    rec_anti = _decode_and_measure_one("i_anti", f_anti, "ffmpeg-test")
    assert rec_anti["antiphase_risk_flag"] is True
    assert rec_anti["dup_status"] == "unavailable_ambiguous_antiphase"
    assert rec_anti["dup_pcm_sha256"] == ""
    assert rec_anti["dup_samples"] == 0
    assert rec_anti["dup_channel_policy"] == "unavailable_ambiguous_antiphase"

    # 2. Dead right channel (R = 0): imbalance must be None (not ~232 dB), select left matching mono
    f_dead_r = tmp_path / "dead_right.wav"
    _write_custom_stereo(f_dead_r, sig, np.zeros_like(sig))
    f_mono = tmp_path / "mono_left.wav"
    _write_sine_wav(f_mono, sr=16000, dur_s=0.4, channels=1, amp=0.5)
    rec_dead = _decode_and_measure_one("i_dead", f_dead_r, "ffmpeg-test")
    rec_mono = _decode_and_measure_one("i_mono", f_mono, "ffmpeg-test")
    assert rec_dead["dead_channel_flag"] is True
    assert rec_dead["dead_channel_side"] == "right"
    assert rec_dead["channel_imbalance_db"] is None
    assert rec_dead["dup_status"] == "ok"
    assert rec_dead["dup_channel_policy"] == "select_left_dead_right"
    assert rec_dead["dup_pcm_sha256"] == rec_mono["dup_pcm_sha256"]

    # 3. Asymmetric anti-phase (L dominant by > 12 dB): selects safe dominant channel
    f_anti_asym = tmp_path / "anti_asym.wav"
    _write_custom_stereo(f_anti_asym, sig, -0.05 * sig)
    rec_asym = _decode_and_measure_one("i_asym", f_anti_asym, "ffmpeg-test")
    assert rec_asym["antiphase_risk_flag"] is True
    assert rec_asym["dup_status"] == "ok"
    assert rec_asym["dup_channel_policy"] == "select_left_antiphase_dominant"
    assert rec_asym["dup_pcm_sha256"] == rec_mono["dup_pcm_sha256"]

    # 4. Both channels silent -> unavailable_unusable_audio
    f_sil = tmp_path / "both_silent.wav"
    _write_custom_stereo(f_sil, np.zeros_like(sig), np.zeros_like(sig))
    rec_sil = _decode_and_measure_one("i_sil", f_sil, "ffmpeg-test")
    assert rec_sil["dead_channel_flag"] is True
    assert rec_sil["dead_channel_side"] == "both"
    assert rec_sil["dup_status"] == "unavailable_unusable_audio"
    assert rec_sil["dup_pcm_sha256"] == ""

    # 5. Truncated file recovery_status must be 'not_attempted', NOT 'not_needed'
    raw_mono = f_mono.read_bytes()
    f_trunc = tmp_path / "trunc.wav"
    f_trunc.write_bytes(raw_mono[: len(raw_mono) // 2])
    rec_trunc = _decode_and_measure_one("i_trunc", f_trunc, "ffmpeg-test")
    assert rec_trunc["truncation_status"] == "truncated"
    assert rec_trunc["integrity_disposition"] == "ineligible_truncated_or_corrupt"
    assert rec_trunc["recovery_attempted"] is False
    assert rec_trunc["recovery_status"] == "not_attempted"


def test_stage0_preserves_previous_config_snapshot_on_change(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"
    _write_sine_wav(ds_root / "background/a.wav", sr=16000)

    cfg_a, raw_a, ch_a = _make_config(ds_root, out_root, dup_sr=16000)
    run_stage0(cfg_a, raw_a, run_id="run_a")
    snap_a_text = (out_root / "config_snapshot.yaml").read_text(encoding="utf-8")

    cfg_b, raw_b, ch_b = _make_config(ds_root, out_root, dup_sr=8000)
    assert ch_a != ch_b
    run_stage0(cfg_b, raw_b, run_id="run_b")

    meta = json.loads((out_root / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["config_hash"] == ch_b
    assert meta["previous_config_hash"] == ch_a
    archived_rel = meta["archived_config_snapshot"]
    assert archived_rel and archived_rel.startswith("config_history/")
    assert (out_root / archived_rel).read_text(encoding="utf-8") == snap_a_text


def test_stage3_formal_use_enum_encoder_tags_xc_urls_and_external_manifest(tmp_path: Path) -> None:
    from mutagen.id3 import COMM, ID3, TALB, TCOP, TIT2, TPE1, TSSE, WCOP, WOAF

    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # 1. File with ONLY encoder tag RIFF_INFO:ISFT -> must NOT be treated as provenance
    f_enc = ds_root / "others/other_birds_001.wav"
    _write_wav_with_riff_info(f_enc, {b"ISFT": "Lavf58.20.100"})

    # 2. File with invalid formal_use_status in sidecar -> must coerce to 'unknown'
    f_bad_fu = ds_root / "others/other_birds_002.wav"
    _write_sine_wav(f_bad_fu, sr=16000)
    (ds_root / "others/other_birds_002.wav.json").write_text(
        json.dumps(
            {
                "relative_path": "others/other_birds_002.wav",
                "source_site": "macaulay_library",
                "source_recording_id": "ML999",
                "formal_use_status": "approved",
            }
        ),
        encoding="utf-8",
    )

    # 3. XC MP3 with CC URL in WCOP, mojibake, protocol-relative WOAF, and TSSE encoder tag
    f_tmp = tmp_path / "tmp_xc.wav"
    _write_sine_wav(f_tmp, sr=32000)
    f_xc_mp3 = ds_root / "common_bulbul/bulbul__xc__XC103710.mp3"
    f_xc_mp3.parent.mkdir(parents=True, exist_ok=True)
    _encode_mp3_with_ffmpeg(f_tmp, f_xc_mp3)
    id3 = ID3()
    id3.add(TIT2(encoding=3, text=["Common Bulbul"]))
    id3.add(TPE1(encoding=0, text=["AndrÃ¡s Schmidt".encode("utf-8").decode("latin-1")]))
    id3.add(TALB(encoding=3, text=["xeno-canto"]))
    id3.add(TSSE(encoding=3, text=["Lavf60.16.100"]))
    id3.add(WCOP(url="http://creativecommons.org/licenses/by-nc-nd/2.5/"))
    id3.add(TCOP(encoding=3, text=["2012 Andras Schmidt"]))
    id3.add(WOAF(url="//xeno-canto.org/103710"))
    id3.add(
        COMM(
            encoding=3,
            lang="eng",
            desc="",
            text=["XC103710 © Andras // Ghana // 200m // 06:30h, 2012-05-19 // adult, sex uncertain, song"],
        )
    )
    id3.save(f_xc_mp3)

    # 4. Filename-only XC WAV (no embedded tags, no manifest) -> filename_derived_only
    f_xc_wav = ds_root / "common_bulbul/bulbul__xc__XC1009597.wav"
    _write_sine_wav(f_xc_wav, sr=32000)

    # 5. ESC-50 WAV -> compilation license separate, no 'non-commercial thesis compatible' claim
    f_esc = ds_root / "background/background__esc50__1-100210-B-36.wav"
    _write_sine_wav(f_esc, sr=44100)

    # 6. External provenance manifest for other_birds_003.wav (verified) + mismatch test file other_birds_004.wav
    f_ext_ok = ds_root / "others/other_birds_003.wav"
    f_ext_bad = ds_root / "others/other_birds_004.wav"
    _write_sine_wav(f_ext_ok, sr=16000)
    _write_sine_wav(f_ext_bad, sr=16000)

    ext_manifest_path = tmp_path / "external_provenance.csv"
    ext_manifest_path.write_text(
        "relative_path,content_id,source_site,source_dataset,source_recording_id,license,formal_use_status\n"
        "others/other_birds_003.wav,,xeno-canto,xeno-canto,XC555555,CC BY 4.0,permitted\n"
        "others/other_birds_004.wav,deadbeef_wrong_hash,macaulay_library,ML,ML888,CC BY 4.0,permitted\n",
        encoding="utf-8",
    )

    cfg, raw, ch = _make_config(ds_root, out_root)
    raw["paths"]["external_provenance_manifest"] = str(ext_manifest_path)
    cfg = DatasetConfig.model_validate(raw)
    ch = compute_config_hash(raw)

    run_stage0(cfg, raw, run_id="r1")
    run_stage1(cfg, run_id="r1", config_hash=ch)
    run_stage2(cfg, run_id="r1", config_hash=ch, batch_size=10, max_workers=2)
    run_stage3(cfg, run_id="r1", config_hash=ch)
    assert run_stage3(cfg, run_id="r1", config_hash=ch, verify_only=True)["status"] == "verified"

    sm = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    by_fn = sm.assign(
        fn=sm["instance_id"].map(pd.read_parquet(out_root / "facts/files.parquet").set_index("instance_id")["filename"])
    ).set_index("fn")

    # Encoder-only tags ignored
    r_enc = by_fn.loc["other_birds_001.wav"]
    assert r_enc["has_embedded_tags"] == False  # noqa: E712
    assert r_enc["provenance_method"] == "unresolved"
    assert float(r_enc["provenance_confidence"]) == 0.0
    assert "ignored_encoder_tags_only" in r_enc["evidence_detail"]

    # Invalid formal_use_status coerced to 'unknown'
    r_bad_fu = by_fn.loc["other_birds_002.wav"]
    assert r_bad_fu["formal_use_status"] == "unknown"
    assert "invalid_formal_use_status" in r_bad_fu["evidence_detail"]

    # Real XC MP3 parsing: CC URL, mojibake repair, protocol-relative WOAF, vocalization_type
    r_xc = by_fn.loc["bulbul__xc__XC103710.mp3"]
    assert r_xc["license"] == "CC BY-NC-ND 2.5"
    assert r_xc["license_url"] == "http://creativecommons.org/licenses/by-nc-nd/2.5/"
    assert r_xc["source_page_url"] == "https://xeno-canto.org/103710"
    assert r_xc["vocalization_type"] == "adult, sex uncertain, song"
    assert r_xc["source_id_verification_status"] == "independently_verified"
    assert r_xc["recording_id_basis"] == "verified_source_recording_id"

    # Filename-only XC WAV distinguished from verified
    r_xc_fn = by_fn.loc["bulbul__xc__XC1009597.wav"]
    assert r_xc_fn["source_id_verification_status"] == "filename_derived_only"
    assert r_xc_fn["recording_id_basis"] == "filename_derived_source_recording_id"

    # ESC-50 unsupported claim removed
    r_esc = by_fn.loc["background__esc50__1-100210-B-36.wav"]
    assert "thesis compatible" not in r_esc["formal_use_evidence"].lower()
    assert r_esc["formal_use_status"] == "pending"

    # External manifest: valid match vs content_id conflict
    r_ext_ok = by_fn.loc["other_birds_003.wav"]
    assert r_ext_ok["has_external_manifest"] == True  # noqa: E712
    assert r_ext_ok["source_site"] == "xeno-canto"
    assert r_ext_ok["source_recording_id"] == "XC555555"
    assert r_ext_ok["formal_use_status"] == "permitted"
    assert r_ext_ok["source_id_verification_status"] == "independently_verified"

    r_ext_bad = by_fn.loc["other_birds_004.wav"]
    assert r_ext_bad["provenance_conflict_flag"] == True  # noqa: E712
    assert "conflict:manifest_content_id" in r_ext_bad["evidence_detail"]
    assert r_ext_bad["formal_use_status"] == "unknown"

    # Updating external manifest invalidates Stage 3 --verify-only and --resume
    ext_manifest_path.write_text(
        ext_manifest_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="external_provenance_manifest_hash"):
        run_stage3(cfg, run_id="r2", config_hash=ch, verify_only=True)
    assert run_stage3(cfg, run_id="r2", config_hash=ch, resume=True)["status"] == "completed"


def test_cli_rejects_non_positive_batch_size_and_workers(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("schema_version: '1.4'\n", encoding="utf-8")
    runner = CliRunner()
    res_b = runner.invoke(cli_main, ["run", "--config", str(cfg_path), "--batch-size", "0"])
    assert res_b.exit_code != 0
    res_w = runner.invoke(cli_main, ["run", "--config", str(cfg_path), "--workers", "-2"])
    assert res_w.exit_code != 0


def test_stage3_source_recordings_unique_with_duplicates_and_shared_source_id(tmp_path: Path) -> None:
    ds_root = tmp_path / "dataset"
    out_root = tmp_path / "out"

    # Two exact byte duplicates (same content_id -> same fallback recording_id)
    f_a = ds_root / "others/other_birds_001.wav"
    f_b = ds_root / "others/other_birds_002.wav"
    _write_sine_wav(f_a, sr=16000, dur_s=0.3, amp=0.3)
    f_b.write_bytes(f_a.read_bytes())

    # Two XC files sharing the same source_recording_id (same recording_id), one verified via external manifest
    f_xc1 = ds_root / "common_bulbul/bulbul__xc__XC5001.wav"
    f_xc2 = ds_root / "common_bulbul/bulbul__xc__XC5001_copy.wav"
    _write_sine_wav(f_xc1, sr=32000, dur_s=0.3, amp=0.25)
    _write_sine_wav(f_xc2, sr=32000, dur_s=0.3, amp=0.45)

    ext_manifest = tmp_path / "ext.csv"
    ext_manifest.write_text(
        "relative_path,source_site,source_dataset,source_recording_id,formal_use_status\n"
        "common_bulbul/bulbul__xc__XC5001.wav,xeno-canto,xeno-canto,XC5001,permitted\n"
        "common_bulbul/bulbul__xc__XC5001_copy.wav,xeno-canto,xeno-canto,XC5001,permitted\n",
        encoding="utf-8",
    )

    cfg, raw, ch = _make_config(ds_root, out_root)
    raw["paths"]["external_provenance_manifest"] = str(ext_manifest)
    cfg = DatasetConfig.model_validate(raw)
    ch = compute_config_hash(raw)

    run_stage0(cfg, raw, run_id="rdup")
    run_stage1(cfg, run_id="rdup", config_hash=ch)
    run_stage2(cfg, run_id="rdup", config_hash=ch, batch_size=10, max_workers=1)
    s3 = run_stage3(cfg, run_id="rdup", config_hash=ch)
    assert s3["total_audio_instances"] == 4
    assert s3["unique_source_recordings"] == 2
    assert run_stage3(cfg, run_id="rdup", config_hash=ch, verify_only=True)["status"] == "verified"

    sm_df = pd.read_parquet(out_root / "facts/source_metadata.parquet")
    sr_df = pd.read_parquet(out_root / "facts/source_recordings.parquet")
    assert len(sm_df) == 4
    assert len(sr_df) == 2
    assert sr_df["recording_id"].is_unique
    assert set(sm_df["recording_id"]) == set(sr_df["recording_id"])
