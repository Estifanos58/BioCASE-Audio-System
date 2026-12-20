"""Stage 7: Canonical 32 kHz and 16 kHz mono signed int16 audio generation and resampler validation."""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import soundfile as sf

from biocase_pipeline.audio_utils import decode_audio_mono_float32, resample_with_consistent_passband
from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_inventoried_files_integrity,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_derivative_id, sha256_file
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, get_free_disk_bytes, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage7")

STAGE7_OUTPUTS = [
    "facts/canonical_audio_manifest.parquet",
    "reports/resampler_validation.md",
]

CANONICAL_AUDIO_MANIFEST_SCHEMA = pa.schema(
    [
        ("derivative_id", pa.string()),
        ("instance_id", pa.string()),
        ("target_sample_rate_hz", pa.int64()),
        ("channels", pa.int64()),
        ("pcm_format", pa.string()),
        ("channel_policy", pa.string()),
        ("resampler", pa.string()),
        ("consistent_filter_applied", pa.bool_()),
        ("passband_fraction_of_nyquist", pa.float64()),
        ("derived_from", pa.string()),
        ("relative_path", pa.string()),
        ("sample_count", pa.int64()),
        ("duration_s", pa.float64()),
        ("peak_abs", pa.float64()),
        ("rms_dbfs", pa.float64()),
        ("file_sha256", pa.string()),
        ("status", pa.string()),
    ]
)


def _rate_dir_name(sr_hz: int) -> str:
    if sr_hz % 1000 == 0:
        return f"{sr_hz // 1000}k"
    return f"{sr_hz}hz"


def _run_resampler_validation(config: DatasetConfig) -> tuple[bool, list[dict[str, Any]]]:
    """Verify resampler passband retention and stopband alias attenuation on synthetic tones."""
    res_cfg = config.processing.resampler
    orig_sr = 48000
    dur_s = 1.0
    t = np.arange(int(orig_sr * dur_s), dtype=np.float64) / orig_sr
    results: list[dict[str, Any]] = []
    all_passed = True

    for target_sr in res_cfg.target_rates_hz:
        nyquist = target_sr / 2.0
        pass_freq = min(1000.0, 0.25 * nyquist)
        upper_pass_freq = 0.70 * nyquist
        stop_freq = min(orig_sr * 0.45, 1.25 * nyquist)

        pass_sig = 0.4 * np.sin(2.0 * math.pi * pass_freq * t) + 0.4 * np.sin(2.0 * math.pi * upper_pass_freq * t)
        stop_sig = 0.4 * np.sin(2.0 * math.pi * stop_freq * t)

        y_pass = resample_with_consistent_passband(
            pass_sig.astype(np.float32),
            orig_sr=orig_sr,
            target_sr=target_sr,
            quality=res_cfg.quality,
            passband_fraction=res_cfg.passband_fraction_of_nyquist,
            apply_consistent_filter=res_cfg.apply_consistent_filter_path_to_all_sources,
        )
        y_stop = resample_with_consistent_passband(
            stop_sig.astype(np.float32),
            orig_sr=orig_sr,
            target_sr=target_sr,
            quality=res_cfg.quality,
            passband_fraction=res_cfg.passband_fraction_of_nyquist,
            apply_consistent_filter=res_cfg.apply_consistent_filter_path_to_all_sources,
        )

        # Trim edge transients (first/last 5%) when measuring steady-state RMS
        n0 = max(1, int(len(y_pass) * 0.05))
        n1 = max(n0 + 1, int(len(y_pass) * 0.95))
        in_pass_rms = float(np.sqrt(np.mean(pass_sig[int(orig_sr * 0.05) : int(orig_sr * 0.95)] ** 2)))
        out_pass_rms = float(np.sqrt(np.mean(y_pass[n0:n1].astype(np.float64) ** 2)))
        pass_gain_db = 20.0 * math.log10(max(1e-12, out_pass_rms) / max(1e-12, in_pass_rms))

        in_stop_rms = float(np.sqrt(np.mean(stop_sig[int(orig_sr * 0.05) : int(orig_sr * 0.95)] ** 2)))
        out_stop_rms = float(np.sqrt(np.mean(y_stop[n0:n1].astype(np.float64) ** 2)))
        stop_attenuation_db = -20.0 * math.log10(max(1e-12, out_stop_rms) / max(1e-12, in_stop_rms))

        passed = (-1.0 <= pass_gain_db <= 1.0) and (stop_attenuation_db >= 45.0)
        if not passed:
            all_passed = False
        results.append(
            {
                "orig_sr_hz": orig_sr,
                "target_sr_hz": int(target_sr),
                "passband_hz": f"{pass_freq:.0f}+{upper_pass_freq:.0f}",
                "stopband_hz": f"{stop_freq:.0f}",
                "pass_gain_db": round(pass_gain_db, 3),
                "stop_attenuation_db": round(stop_attenuation_db, 2),
                "passed": passed,
            }
        )
    return all_passed, results


def _process_one_instance(
    rec: dict[str, Any],
    dataset_root: Path,
    output_root: Path,
    config: DatasetConfig,
    resampler_label: str,
) -> list[dict[str, Any]]:
    iid = str(rec["instance_id"])
    rel_path = str(rec["relative_path"])
    decode_status = str(rec["decode_status"])
    channel_policy = str(rec["dup_channel_policy"])
    native_sr = int(rec["sample_rate_hz"])
    native_ch = int(rec["channels"])

    res_cfg = config.processing.resampler
    target_rates = [int(x) for x in res_cfg.target_rates_hz]
    direct_mode = bool(res_cfg.derive_each_rate_directly_from_original_decode)
    consistent_filter = bool(res_cfg.apply_consistent_filter_path_to_all_sources)
    passband_frac = float(res_cfg.passband_fraction_of_nyquist)
    dec_cfg = config.processing.decoder
    timeout_s = float(dec_cfg.timeout_s) if dec_cfg.timeout_s is not None else 120.0

    rows: list[dict[str, Any]] = []
    if decode_status != "ok" or channel_policy.startswith("unavailable_"):
        skip_status = (
            f"skipped_{channel_policy}" if channel_policy.startswith("unavailable_") else f"skipped_decode_{decode_status}"
        )
        for sr_hz in target_rates:
            rows.append(
                {
                    "derivative_id": make_derivative_id(iid, sr_hz, 1),
                    "instance_id": iid,
                    "target_sample_rate_hz": sr_hz,
                    "channels": 1,
                    "pcm_format": "signed_int16",
                    "channel_policy": channel_policy,
                    "resampler": resampler_label,
                    "consistent_filter_applied": consistent_filter,
                    "passband_fraction_of_nyquist": passband_frac,
                    "derived_from": "skipped",
                    "relative_path": "",
                    "sample_count": 0,
                    "duration_s": 0.0,
                    "peak_abs": 0.0,
                    "rms_dbfs": float("-inf"),
                    "file_sha256": "",
                    "status": skip_status,
                }
            )
        return rows

    src_path = dataset_root / Path(rel_path)
    mono = decode_audio_mono_float32(
        path=src_path,
        native_sr=native_sr,
        native_channels=native_ch,
        channel_policy=channel_policy,
        decoder_engine=dec_cfg.engine,
        timeout_s=timeout_s,
    )

    prev_wave = mono
    prev_sr = native_sr
    for sr_hz in sorted(target_rates, reverse=True):
        if direct_mode:
            base_wave, base_sr = mono, native_sr
            derived_from = "original_decode"
        else:
            base_wave, base_sr = prev_wave, prev_sr
            derived_from = "original_decode" if prev_sr == native_sr else f"chained_{prev_sr}hz"

        resampled = resample_with_consistent_passband(
            base_wave,
            orig_sr=base_sr,
            target_sr=sr_hz,
            quality=res_cfg.quality,
            passband_fraction=passband_frac,
            apply_consistent_filter=consistent_filter,
        )
        if not direct_mode:
            prev_wave, prev_sr = resampled, sr_hz

        clipped = np.clip(resampled, -1.0, 1.0)
        pcm16 = np.rint(clipped * 32767.0).astype("<i2")

        rel_out = f"canonical_audio/{_rate_dir_name(sr_hz)}/{iid}.wav"
        abs_out = output_root / rel_out
        abs_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = abs_out.with_suffix(".wav.tmp")
        sf.write(str(tmp_out), pcm16, sr_hz, subtype="PCM_16", format="WAV")
        tmp_out.replace(abs_out)

        float_norm = pcm16.astype(np.float64) / 32767.0
        peak_abs = float(np.max(np.abs(float_norm))) if float_norm.size > 0 else 0.0
        rms = float(np.sqrt(np.mean(float_norm**2))) if float_norm.size > 0 else 0.0
        rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-12 else float("-inf")

        rows.append(
            {
                "derivative_id": make_derivative_id(iid, sr_hz, 1),
                "instance_id": iid,
                "target_sample_rate_hz": sr_hz,
                "channels": 1,
                "pcm_format": "signed_int16",
                "channel_policy": channel_policy,
                "resampler": resampler_label,
                "consistent_filter_applied": consistent_filter,
                "passband_fraction_of_nyquist": passband_frac,
                "derived_from": derived_from,
                "relative_path": rel_out,
                "sample_count": int(pcm16.size),
                "duration_s": float(pcm16.size / sr_hz) if sr_hz > 0 else 0.0,
                "peak_abs": peak_abs,
                "rms_dbfs": rms_dbfs,
                "file_sha256": sha256_file(abs_out),
                "status": "ok" if pcm16.size > 0 else "empty_output",
            }
        )
    return rows


def run_stage7(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    max_workers: int = 2,
) -> dict[str, Any]:
    """Execute Stage 7: generate canonical 32 kHz / 16 kHz mono signed int16 WAVs."""
    dataset_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 7 verify-only.")
        verify_stage_checksums(output_resolved, "6", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "7", expected_fingerprints=expected_fp)
        manifest_df = verify_parquet_schema(
            output_resolved / "facts/canonical_audio_manifest.parquet", CANONICAL_AUDIO_MANIFEST_SCHEMA
        )
        ok_rows = manifest_df[manifest_df["status"] == "ok"]
        for row in ok_rows.itertuples(index=False):
            wav_p = output_resolved / Path(row.relative_path)
            if not wav_p.exists() or sha256_file(wav_p) != row.file_sha256:
                raise AssertionError(f"Canonical audio checksum mismatch for {row.relative_path}")
        return {"status": "verified", "rows": len(manifest_df)}

    if not is_stage_completed(output_resolved, "6"):
        raise RuntimeError("Stage 7 requires Stage 6 (owner-approved split freeze) to be completed first.")
    verify_stage_checksums(output_resolved, "6", expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    verify_inventoried_files_integrity(files_df, dataset_resolved)
    files_sig = compute_files_signature(files_df)
    res_cfg = config.processing.resampler
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
        "target_rates_hz": [int(x) for x in res_cfg.target_rates_hz],
        "resampler_quality": res_cfg.quality,
        "passband_fraction": float(res_cfg.passband_fraction_of_nyquist),
        "direct_decode": bool(res_cfg.derive_each_rate_directly_from_original_decode),
        "consistent_filter": bool(res_cfg.apply_consistent_filter_path_to_all_sources),
    }

    if resume and is_stage_completed(output_resolved, "7", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "7", expected_fingerprints=expected_fp)
        manifest_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
        LOGGER.info("Stage 7 already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "rows": len(manifest_df)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    dup_df = pd.read_parquet(output_resolved / "facts/duplicate_analysis_manifest.parquet")

    merged = (
        audio_df[["instance_id", "relative_path"]]
        .merge(dec_df[["instance_id", "decode_status"]], on="instance_id", how="left")
        .merge(
            meas_df[["instance_id", "native_sample_rate_hz", "channels", "decoded_duration_s"]],
            on="instance_id",
            how="left",
        )
        .merge(dup_df[["instance_id", "dup_channel_policy"]], on="instance_id", how="left")
    )
    merged["decode_status"] = merged["decode_status"].fillna("missing")
    merged["dup_channel_policy"] = merged["dup_channel_policy"].fillna("unavailable_decode_failed")
    merged["sample_rate_hz"] = merged["native_sample_rate_hz"].fillna(0).astype(int)
    merged["channels"] = merged["channels"].fillna(0).astype(int)
    merged["decoded_duration_s"] = merged["decoded_duration_s"].fillna(0.0).astype(float)

    total_est_bytes = int(
        sum(merged["decoded_duration_s"].clip(lower=0.0)) * sum(int(r) * 2 for r in res_cfg.target_rates_hz)
    )
    free_bytes = get_free_disk_bytes(output_resolved)
    min_required = int(total_est_bytes * 1.15) + (10 * 1024 * 1024)
    if dry_run:
        return {
            "status": "dry_run",
            "instances": len(merged),
            "target_rates_hz": [int(x) for x in res_cfg.target_rates_hz],
            "estimated_bytes": total_est_bytes,
            "free_bytes": free_bytes,
        }
    if free_bytes < min_required:
        raise RuntimeError(
            f"Insufficient free disk space for Stage 7 canonical audio: free={free_bytes}, required>={min_required}"
        )

    mark_stage_started(output_resolved, "7", run_id)
    LOGGER.info("Stage 7 [validate] running synthetic resampler passband/stopband validation...")

    val_passed, val_rows = _run_resampler_validation(config)
    if not val_passed:
        raise RuntimeError(f"Stage 7 resampler synthetic validation failed: {val_rows}")
    LOGGER.info("Stage 7 [validate] passed (%d target rates).", len(val_rows))

    import soxr

    resampler_label = f"{res_cfg.engine}_{getattr(soxr, '__version__', 'unknown')}_{res_cfg.quality}"
    records = merged.to_dict(orient="records")
    out_rows: list[dict[str, Any]] = []

    workers = max(1, int(max_workers))
    progress = ProgressReporter(LOGGER, "7", "canonical_audio", len(records), every=250, min_interval_s=20.0, unit="files")
    if workers == 1 or len(records) <= 2:
        for rec in records:
            out_rows.extend(_process_one_instance(rec, dataset_resolved, output_resolved, config, resampler_label))
            progress.update(1)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_process_one_instance, rec, dataset_resolved, output_resolved, config, resampler_label)
                for rec in records
            ]
            for fut in as_completed(futs):
                out_rows.extend(fut.result())
                progress.update(1)

    manifest_df = (
        pd.DataFrame(out_rows, columns=[f.name for f in CANONICAL_AUDIO_MANIFEST_SCHEMA])
        .sort_values(["instance_id", "target_sample_rate_hz"])
        .reset_index(drop=True)
    )
    write_parquet(
        manifest_df,
        output_resolved / "facts/canonical_audio_manifest.parquet",
        schema=CANONICAL_AUDIO_MANIFEST_SCHEMA,
    )

    val_lines = [
        "# BioCASE Stage 7 Resampler Validation Report",
        "",
        f"- **Resampler:** `{resampler_label}`",
        f"- **Direct Original Decode Mode:** `{res_cfg.derive_each_rate_directly_from_original_decode}`",
        f"- **Consistent Passband Filter Enabled:** `{res_cfg.apply_consistent_filter_path_to_all_sources}` (`{res_cfg.passband_fraction_of_nyquist} * Nyquist`)",
        f"- **Generated Ok Rows:** {int((manifest_df['status'] == 'ok').sum())} / {len(manifest_df)}",
        f"- **Estimated Bytes / Free Bytes:** {total_est_bytes} / {free_bytes}",
        "",
        "| Orig SR (Hz) | Target SR (Hz) | Passband Test (Hz) | Stopband Test (Hz) | Passband Gain (dB) | Stopband Attenuation (dB) | Passed |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]
    for vr in val_rows:
        val_lines.append(
            f"| {vr['orig_sr_hz']} | {vr['target_sr_hz']} | {vr['passband_hz']} | {vr['stopband_hz']} | {vr['pass_gain_db']} | {vr['stop_attenuation_db']} | `{vr['passed']}` |"
        )
    atomic_write_text(output_resolved / "reports/resampler_validation.md", "\n".join(val_lines) + "\n")

    ok_cnt = int((manifest_df["status"] == "ok").sum())
    skip_cnt = int((manifest_df["status"] != "ok").sum())
    metrics = {
        "rows": len(manifest_df),
        "ok_rows": ok_cnt,
        "skipped_rows": skip_cnt,
        "validation_passed": val_passed,
    }
    mark_stage_completed(
        output_resolved, "7", run_id, outputs=STAGE7_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 7 completed: %s", metrics)
    return {"status": "completed", **metrics}
