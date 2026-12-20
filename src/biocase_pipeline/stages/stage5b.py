"""Stage 5b: Post-freeze learned-model evidence (BirdNET v2.4.0 + optional Rwandan model & concordance)."""

from __future__ import annotations

import json
import logging
import math
import os
import struct
import subprocess
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from biocase_pipeline.audio_utils import decode_and_resample_mono
from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_model_evidence_id
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage5b")

BIRDNET_TARGET_LABELS: dict[str, str] = {
    "red_billed_quelea": "Quelea quelea_Red-billed Quelea",
    "village_weaver": "Ploceus cucullatus_Village Weaver",
    "common_bulbul": "Pycnonotus barbatus_Common Bulbul",
}

RWANDAN_TARGET_LABELS: dict[str, str] = {
    "red_billed_quelea": "RedBilledQuelea",
    "village_weaver": "VillageWeaver",
    "common_bulbul": "Bulbul",
}

STAGE5B_OUTPUTS = [
    "facts/model_evidence.parquet",
    "facts/model_screen_summary.parquet",
    "facts/model_concordance.parquet",
    "facts/target_contamination_candidates.parquet",
    "reports/post_evidence_exclusion_impact.md",
]

MODEL_EVIDENCE_SCHEMA = pa.schema(
    [
        ("model_evidence_id", pa.string()),
        ("instance_id", pa.string()),
        ("recording_id", pa.string()),
        ("model_name", pa.string()),
        ("model_version", pa.string()),
        ("source_representation", pa.string()),
        ("model_exposure", pa.string()),
        ("target_id", pa.string()),
        ("raw_class_label", pa.string()),
        ("window_index", pa.int64()),
        ("start_s", pa.float64()),
        ("end_s", pa.float64()),
        ("is_padded", pa.bool_()),
        ("teacher_padded_evidence_only", pa.bool_()),
        ("confidence", pa.float64()),
        ("contamination_flag", pa.bool_()),
        ("evidence_note", pa.string()),
    ]
)

MODEL_SCREEN_SUMMARY_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("model_name", pa.string()),
        ("model_version", pa.string()),
        ("model_exposure", pa.string()),
        ("screen_status", pa.string()),
        ("windows_evaluated", pa.int64()),
        ("unpadded_windows_evaluated", pa.int64()),
        ("padded_windows_evaluated", pa.int64()),
        ("top_target_id", pa.string()),
        ("top_target_confidence", pa.float64()),
        ("top_raw_class", pa.string()),
        ("top_raw_confidence", pa.float64()),
        ("contamination_flagged", pa.bool_()),
    ]
)

MODEL_CONCORDANCE_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("target_id", pa.string()),
        ("weak_bag_state", pa.string()),
        ("weak_negative_eligible", pa.bool_()),
        ("birdnet_screen_status", pa.string()),
        ("birdnet_exposure", pa.string()),
        ("birdnet_max_confidence", pa.float64()),
        ("birdnet_unpadded_max_confidence", pa.float64()),
        ("birdnet_hit_windows", pa.int64()),
        ("rwandan_screen_status", pa.string()),
        ("rwandan_exposure", pa.string()),
        ("rwandan_max_confidence", pa.float64()),
        ("rwandan_unpadded_max_confidence", pa.float64()),
        ("rwandan_hit_windows", pa.int64()),
        ("rwandan_top_non_target_class", pa.string()),
        ("rwandan_top_non_target_confidence", pa.float64()),
        ("concordance_state", pa.string()),
        ("contamination_candidate", pa.bool_()),
        ("evidence_only_disclaimer", pa.string()),
    ]
)

TARGET_CONTAMINATION_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("target_id", pa.string()),
        ("weak_bag_state", pa.string()),
        ("detected_by_models", pa.string()),
        ("birdnet_exposure", pa.string()),
        ("birdnet_max_confidence", pa.float64()),
        ("rwandan_external_max_confidence", pa.float64()),
        ("max_external_confidence", pa.float64()),
        ("min_start_s", pa.float64()),
        ("max_end_s", pa.float64()),
        ("padded_evidence_only", pa.bool_()),
        ("exclusion_reason", pa.string()),
    ]
)


def _flat_sigmoid(x: np.ndarray, sensitivity: float = -1.0, bias: float = 1.0) -> np.ndarray:
    transformed_bias = (bias - 1.0) * 10.0
    return 1.0 / (1.0 + np.exp(sensitivity * np.clip(x + transformed_bias, -20.0, 20.0)))


def _determine_birdnet_exposure(source_site: str, source_dataset: str, bn_cfg: Any) -> str:
    """Classify BirdNET training-data exposure honestly without assuming disjointness."""
    ss = (source_site or "").strip().lower()
    sd = (source_dataset or "").strip().lower()
    disjoint = {s.strip().lower() for s in getattr(bn_cfg, "known_disjoint_sources", []) if str(s).strip()}
    potential = {
        s.strip().lower()
        for s in getattr(bn_cfg, "potential_training_archive_sources", [])
        if str(s).strip()
    }
    if (ss and ss in disjoint) or (sd and sd in disjoint):
        return "verified_external_disjoint"
    if (ss and ss in potential) or (sd and sd in potential):
        return "possible_public_training_archive_overlap"
    return "unknown_exposure"


def _determine_rwandan_exposure(rel_path: str, source_dataset: str) -> str:
    low = rel_path.lower()
    if "__rwtrain__" in low or "rwanda_train" in low or source_dataset == "rwandan_train":
        return "in_training_source_rwtrain"
    if "__rwtest__" in low or "rwanda_test" in low or source_dataset == "rwandan_test":
        return "same_project_source_rwtest"
    return "external_to_rwandan_training"


def _slice_windows(
    wave: np.ndarray,
    sr_hz: int,
    window_s: float,
    overlap_s: float,
    min_segment_s: float,
) -> list[tuple[int, float, float, np.ndarray, bool]]:
    """Slice mono waveform into fixed windows; zero-pad short clips/tails >= min_segment_s."""
    win_samples = int(round(sr_hz * window_s))
    step_s = max(0.1, window_s - overlap_s)
    step_samples = max(1, int(round(sr_hz * step_s)))
    min_samples = max(1, int(round(sr_hz * min_segment_s)))
    n = int(wave.size)
    if n < min_samples:
        return []

    windows: list[tuple[int, float, float, np.ndarray, bool]] = []
    if n < win_samples:
        buf = np.zeros(win_samples, dtype=np.float32)
        buf[:n] = wave
        windows.append((0, 0.0, round(n / sr_hz, 4), buf, True))
        return windows

    idx = 0
    pos = 0
    while pos + win_samples <= n:
        end_pos = pos + win_samples
        windows.append((idx, round(pos / sr_hz, 4), round(end_pos / sr_hz, 4), wave[pos:end_pos], False))
        idx += 1
        pos += step_samples

    rem = n - pos
    if rem >= min_samples and (not windows or pos > int(round(windows[-1][1] * sr_hz))):
        buf = np.zeros(win_samples, dtype=np.float32)
        buf[:rem] = wave[pos:n]
        windows.append((idx, round(pos / sr_hz, 4), round(n / sr_hz, 4), buf, True))
    return windows


class _BirdNETRunner:
    """Lazy BirdNET v2.4.0 TFLite runner verifying model contract and exact target labels."""

    def __init__(
        self,
        expected_targets: dict[str, str],
        threads: int | None = None,
        fixed_batch_size: int = 16,
    ) -> None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from birdnet_analyzer import config as b_cfg

        try:
            import tflite_runtime.interpreter as tflite  # type: ignore
        except ModuleNotFoundError:
            from tensorflow import lite as tflite

        model_path = Path(b_cfg.BIRDNET_MODEL_PATH)
        labels_path = Path(b_cfg.BIRDNET_LABELS_FILE)
        if not model_path.exists() or not labels_path.exists():
            raise FileNotFoundError(
                f"BirdNET v2.4.0 model contract verification failed: missing {model_path} or {labels_path}"
            )

        self.labels = [line.strip() for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        label_to_idx = {lbl: i for i, lbl in enumerate(self.labels)}
        self.target_indices: dict[str, tuple[int, str]] = {}
        for tid, raw_lbl in expected_targets.items():
            if raw_lbl not in label_to_idx:
                raise ValueError(f"BirdNET label contract missing expected target '{raw_lbl}' for '{tid}'")
            self.target_indices[tid] = (label_to_idx[raw_lbl], raw_lbl)

        self.threads = max(1, int(threads)) if threads is not None else max(1, min(4, os.cpu_count() or 2))
        self.fixed_batch_size = max(1, int(fixed_batch_size))
        self.interpreter = tflite.Interpreter(
            model_path=str(model_path),
            num_threads=self.threads,
            experimental_op_resolver_type=tflite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_index = int(self.input_details[0]["index"])
        self.output_index = int(self.output_details[0]["index"])
        self.expected_samples = int(self.input_details[0]["shape"][-1])
        if self.expected_samples != 144000:
            raise ValueError(f"Unexpected BirdNET input shape {self.input_details[0]['shape']}")
        # Allocate once for fixed_batch_size to avoid repeated resize/allocate overhead per recording.
        self._batch_buf = np.zeros((self.fixed_batch_size, self.expected_samples), dtype=np.float32)
        self.interpreter.resize_tensor_input(self.input_index, [self.fixed_batch_size, self.expected_samples])
        self.interpreter.allocate_tensors()

    def predict_batch(self, chunks: list[np.ndarray]) -> list[dict[str, Any]]:
        if not chunks:
            return []
        out: list[dict[str, Any]] = []
        bs = self.fixed_batch_size
        for start in range(0, len(chunks), bs):
            sub = chunks[start : start + bs]
            n_real = len(sub)
            for i, c in enumerate(sub):
                self._batch_buf[i] = np.asarray(c, dtype=np.float32)
            if n_real < bs:
                self._batch_buf[n_real:] = 0.0
            self.interpreter.set_tensor(self.input_index, self._batch_buf)
            self.interpreter.invoke()
            logits = self.interpreter.get_tensor(self.output_index)
            probs = _flat_sigmoid(np.asarray(logits[:n_real], dtype=np.float64), sensitivity=-1.0, bias=1.0)

            for row in probs:
                target_scores = {
                    tid: float(row[idx]) for tid, (idx, _) in self.target_indices.items()
                }
                top_idx = int(np.argmax(row))
                out.append(
                    {
                        "target_scores": target_scores,
                        "top_raw_class": self.labels[top_idx],
                        "top_raw_confidence": float(row[top_idx]),
                    }
                )
        return out


class _RwandanRunner:
    """Streaming subprocess wrapper for the Rwandan Edge Impulse C++ runner (--stream)."""

    def __init__(self, runner_path: Path) -> None:
        if not runner_path.exists():
            raise FileNotFoundError(f"Rwandan model runner not found: {runner_path}")
        self.runner_path = runner_path
        info_res = subprocess.run(
            [str(runner_path), "--info"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        self.info = json.loads(info_res.stdout.strip())
        if int(self.info.get("frequency_hz", 0)) != 32000 or int(self.info.get("dsp_input_frame_size", 0)) != 48000:
            raise ValueError(f"Unexpected Rwandan model metadata: {self.info}")
        self.proc = subprocess.Popen(
            [str(runner_path), "--stream"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._next_wid = 1

    def predict_batch(self, chunks: list[np.ndarray]) -> list[dict[str, Any]]:
        if not chunks:
            return []
        assert self.proc.stdin is not None and self.proc.stdout is not None
        out: list[dict[str, Any]] = []
        for chunk in chunks:
            wid = self._next_wid
            self._next_wid += 1
            scaled = np.clip(np.asarray(chunk, dtype=np.float32), -1.0, 1.0) * 32768.0
            header = struct.pack("<iI", wid, 48000)
            self.proc.stdin.write(header)
            self.proc.stdin.write(scaled.astype("<f4", copy=False).tobytes())
            self.proc.stdin.flush()

            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Rwandan model streaming runner terminated unexpectedly.")
            parsed = json.loads(line.decode("utf-8", errors="replace"))
            if parsed.get("status") != "ok":
                raise RuntimeError(f"Rwandan model inference error: {parsed}")
            scores: dict[str, float] = {str(k): float(v) for k, v in parsed.get("scores", {}).items()}
            target_scores = {
                tid: float(scores.get(raw_cls, 0.0)) for tid, raw_cls in RWANDAN_TARGET_LABELS.items()
            }
            out.append(
                {
                    "target_scores": target_scores,
                    "top_raw_class": str(parsed.get("winning_class", "")),
                    "top_raw_confidence": float(parsed.get("winning_score", 0.0)),
                }
            )
        return out

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(struct.pack("<i", -1))
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def run_stage5b(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
    birdnet_runner: Any | None = None,
    rwandan_runner: Any | None = None,
) -> dict[str, Any]:
    """Execute Stage 5b: BirdNET v2.4.0 (+ optional Rwandan model) evidence and concordance."""
    dataset_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 5b verify-only.")
        verify_stage_checksums(output_resolved, "6", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "5b", expected_fingerprints=expected_fp)
        ev_df = verify_parquet_schema(output_resolved / "facts/model_evidence.parquet", MODEL_EVIDENCE_SCHEMA)
        sum_df = verify_parquet_schema(
            output_resolved / "facts/model_screen_summary.parquet", MODEL_SCREEN_SUMMARY_SCHEMA
        )
        conc_df = verify_parquet_schema(output_resolved / "facts/model_concordance.parquet", MODEL_CONCORDANCE_SCHEMA)
        cont_df = verify_parquet_schema(
            output_resolved / "facts/target_contamination_candidates.parquet", TARGET_CONTAMINATION_SCHEMA
        )
        return {
            "status": "verified",
            "evidence_rows": len(ev_df),
            "summaries": len(sum_df),
            "concordance_rows": len(conc_df),
            "contamination_candidates": len(cont_df),
        }

    if not is_stage_completed(output_resolved, "6"):
        raise RuntimeError("Stage 5b requires Stage 6 (owner-approved split freeze) to be completed first.")
    verify_stage_checksums(output_resolved, "6", expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    bn_cfg = config.birdnet
    rw_cfg = config.rwandan_model
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
        "birdnet_version": bn_cfg.version,
        "birdnet_threshold": float(bn_cfg.min_confidence_flag_threshold),
        "rwandan_enabled": bool(rw_cfg.enabled),
        "rwandan_version": rw_cfg.version,
        "rwandan_threshold": float(rw_cfg.min_confidence_flag_threshold),
    }

    if resume and is_stage_completed(output_resolved, "5b", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "5b", expected_fingerprints=expected_fp)
        ev_df = pd.read_parquet(output_resolved / "facts/model_evidence.parquet")
        cont_df = pd.read_parquet(output_resolved / "facts/target_contamination_candidates.parquet")
        LOGGER.info("Stage 5b already completed with matching fingerprint; skipping (--resume).")
        return {
            "status": "skipped_resume",
            "evidence_rows": len(ev_df),
            "contamination_candidates": len(cont_df),
        }

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {
            "status": "dry_run",
            "instances": len(audio_df),
            "birdnet_enabled": bool(bn_cfg.enabled_only_if_model_contract_verified),
            "rwandan_enabled": bool(rw_cfg.enabled),
        }

    mark_stage_started(output_resolved, "5b", run_id)

    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    dup_df = pd.read_parquet(output_resolved / "facts/duplicate_analysis_manifest.parquet")
    lbl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")

    merged = (
        audio_df[["instance_id", "relative_path"]]
        .merge(sm_df[["instance_id", "recording_id", "source_dataset", "source_site"]], on="instance_id", how="left")
        .merge(dec_df[["instance_id", "decode_status"]], on="instance_id", how="left")
        .merge(meas_df[["instance_id", "native_sample_rate_hz", "channels"]], on="instance_id", how="left")
        .merge(dup_df[["instance_id", "dup_channel_policy"]], on="instance_id", how="left")
    )

    weak_map: dict[tuple[str, str], tuple[str, bool]] = {}
    for row in lbl_df[lbl_df["label_scope"] == "recording"].itertuples(index=False):
        weak_map[(str(row.entity_id), str(row.target_id))] = (str(row.state), bool(row.weak_negative_eligible))

    own_bn = False
    if bn_cfg.enabled_only_if_model_contract_verified and birdnet_runner is None:
        t_bn = time.perf_counter()
        LOGGER.info("Stage 5b [init] loading BirdNET v%s TFLite model...", bn_cfg.version)
        birdnet_runner = _BirdNETRunner(BIRDNET_TARGET_LABELS)
        own_bn = True
        LOGGER.info(
            "Stage 5b [init] BirdNET model loaded in %.1fs (threads=%d, fixed_batch_size=%d).",
            time.perf_counter() - t_bn,
            birdnet_runner.threads,
            birdnet_runner.fixed_batch_size,
        )

    own_rw = False
    rw_ext_df: pd.DataFrame | None = None
    if rw_cfg.enabled:
        if rwandan_runner is not None:
            pass
        elif rw_cfg.external_predictions_path:
            ext_p = config.resolve_configured_path(rw_cfg.external_predictions_path)
            if not ext_p.exists():
                raise FileNotFoundError(f"Rwandan external_predictions_path not found: {ext_p}")
            rw_ext_df = pd.read_csv(ext_p)
        elif rw_cfg.runner_path:
            rwandan_runner = _RwandanRunner(config.resolve_configured_path(rw_cfg.runner_path))
            own_rw = True
        else:
            raise ValueError(
                "rwandan_model.enabled=True requires runner_path, external_predictions_path, or injected runner."
            )

    res_quality = config.processing.resampler.quality
    dec_cfg = config.processing.decoder
    timeout_s = float(dec_cfg.timeout_s) if dec_cfg.timeout_s is not None else 120.0
    bn_thresh = float(bn_cfg.min_confidence_flag_threshold)
    rw_thresh = float(rw_cfg.min_confidence_flag_threshold)
    target_ids = list(config.labels.target_ids)

    ev_rows: list[dict[str, Any]] = []
    sum_rows: list[dict[str, Any]] = []

    # Per-(iid, target_id) tracking for concordance & contamination
    bn_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "status": "not_run",
            "exposure": "not_run",
            "max": 0.0,
            "unpad_max": 0.0,
            "hits": 0,
            "min_s": math.inf,
            "max_e": -1.0,
        }
    )
    rw_stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
        lambda: {
            "status": "not_run",
            "exposure": "not_run",
            "max": 0.0,
            "unpad_max": 0.0,
            "hits": 0,
            "min_s": math.inf,
            "max_e": -1.0,
            "top_non_target_cls": "",
            "top_non_target_conf": 0.0,
        }
    )

    def _record_bn_results(
        rec_info: dict[str, Any],
        bn_windows: list[tuple[int, float, float, np.ndarray, bool]],
        preds: list[dict[str, Any]],
    ) -> None:
        nonlocal total_bn_windows, total_bn_hits
        iid_r = rec_info["iid"]
        rid_r = rec_info["rid"]
        bn_exp_r = rec_info["bn_exposure"]
        top_tid, top_t_conf = "", 0.0
        top_raw_c, top_raw_conf = "", 0.0
        pad_cnt, unpad_cnt = 0, 0
        any_contam = False

        for t in target_ids:
            bn_stats[(iid_r, t)]["status"] = "ok"

        for (w_idx, s_s, e_s, _, is_pad), pred in zip(bn_windows, preds):
            total_bn_windows += 1
            if is_pad:
                pad_cnt += 1
            else:
                unpad_cnt += 1
            if float(pred["top_raw_confidence"]) > top_raw_conf:
                top_raw_conf = float(pred["top_raw_confidence"])
                top_raw_c = str(pred["top_raw_class"])

            t_scores = pred["target_scores"]
            for t in target_ids:
                conf = float(t_scores.get(t, 0.0))
                if conf > top_t_conf:
                    top_t_conf = conf
                    top_tid = t
                st = bn_stats[(iid_r, t)]
                if conf > st["max"]:
                    st["max"] = conf
                if not is_pad and conf > st["unpad_max"]:
                    st["unpad_max"] = conf
                if conf >= bn_thresh:
                    total_bn_hits += 1
                    st["hits"] += 1
                    st["min_s"] = min(st["min_s"], s_s)
                    st["max_e"] = max(st["max_e"], e_s)
                    bag_state, _ = weak_map.get((iid_r, t), ("unknown", False))
                    is_contam = bag_state != "1"
                    if is_contam:
                        any_contam = True
                    ev_rows.append(
                        {
                            "model_evidence_id": make_model_evidence_id(
                                iid_r,
                                bn_cfg.model,
                                int(round(s_s * bn_cfg.input_sample_rate_hz)),
                                int(round(e_s * bn_cfg.input_sample_rate_hz)),
                                t,
                            ),
                            "instance_id": iid_r,
                            "recording_id": rid_r,
                            "model_name": bn_cfg.model,
                            "model_version": bn_cfg.version,
                            "source_representation": bn_cfg.source_representation,
                            "model_exposure": bn_exp_r,
                            "target_id": t,
                            "raw_class_label": BIRDNET_TARGET_LABELS.get(t, t),
                            "window_index": int(w_idx),
                            "start_s": float(s_s),
                            "end_s": float(e_s),
                            "is_padded": bool(is_pad),
                            "teacher_padded_evidence_only": bool(is_pad),
                            "confidence": conf,
                            "contamination_flag": bool(is_contam),
                            "evidence_note": (
                                "padded_short_clip_teacher_evidence_only" if is_pad else "unpadded_3s_window"
                            ),
                        }
                    )

        sum_rows.append(
            {
                "instance_id": iid_r,
                "model_name": bn_cfg.model,
                "model_version": bn_cfg.version,
                "model_exposure": bn_exp_r,
                "screen_status": "ok",
                "windows_evaluated": len(bn_windows),
                "unpadded_windows_evaluated": unpad_cnt,
                "padded_windows_evaluated": pad_cnt,
                "top_target_id": top_tid,
                "top_target_confidence": top_t_conf,
                "top_raw_class": top_raw_c,
                "top_raw_confidence": top_raw_conf,
                "contamination_flagged": any_contam,
            }
        )

    records = merged.sort_values("instance_id").to_dict(orient="records")
    total_bn_windows = 0
    total_bn_hits = 0
    bn_progress = ProgressReporter(LOGGER, "5b", "model_evidence", len(records), every=100, min_interval_s=20.0, unit="files")

    bn_fixed_bs = int(getattr(birdnet_runner, "fixed_batch_size", 0)) if own_bn else 0
    bn_use_cross_batch = own_bn and bn_fixed_bs > 1
    bn_pending_chunks: list[np.ndarray] = []
    bn_pending_meta: list[tuple[int, int]] = []  # (slot_id, win_pos_in_rec)
    bn_pending_recs: dict[int, dict[str, Any]] = {}
    bn_next_slot = 0

    def _flush_bn_queue(force: bool = False) -> None:
        nonlocal bn_pending_chunks, bn_pending_meta
        if birdnet_runner is None:
            return
        while len(bn_pending_chunks) >= bn_fixed_bs or (force and bn_pending_chunks):
            take = bn_fixed_bs if len(bn_pending_chunks) >= bn_fixed_bs else len(bn_pending_chunks)
            chunk_batch = bn_pending_chunks[:take]
            meta_batch = bn_pending_meta[:take]
            bn_pending_chunks = bn_pending_chunks[take:]
            bn_pending_meta = bn_pending_meta[take:]
            preds = birdnet_runner.predict_batch(chunk_batch)
            for (slot_id, w_pos), pred in zip(meta_batch, preds):
                slot = bn_pending_recs[slot_id]
                slot["preds"][w_pos] = pred
                slot["remaining"] -= 1
                if slot["remaining"] == 0:
                    _record_bn_results(slot["rec_info"], slot["windows"], slot["preds"])
                    del bn_pending_recs[slot_id]

    def _decode_bn_windows(rec: dict[str, Any]) -> list[tuple[int, float, float, np.ndarray, bool]]:
        y48 = decode_and_resample_mono(
            path=dataset_resolved / Path(str(rec["relative_path"])),
            native_sr=int(rec.get("native_sample_rate_hz") or 0),
            native_channels=int(rec.get("channels") or 0),
            target_sr=int(bn_cfg.input_sample_rate_hz),
            channel_policy=str(rec.get("dup_channel_policy") or "unavailable_decode_failed"),
            quality=res_quality,
            apply_consistent_filter=False,
            decoder_engine=dec_cfg.engine,
            timeout_s=timeout_s,
        )
        return _slice_windows(
            y48,
            sr_hz=int(bn_cfg.input_sample_rate_hz),
            window_s=float(bn_cfg.window_length_s),
            overlap_s=float(bn_cfg.overlap_s),
            min_segment_s=float(bn_cfg.min_segment_s),
        )

    def _is_unusable(rec: dict[str, Any]) -> tuple[bool, str]:
        dec_status = str(rec.get("decode_status") or "missing")
        ch_policy = str(rec.get("dup_channel_policy") or "unavailable_decode_failed")
        native_sr = int(rec.get("native_sample_rate_hz") or 0)
        native_ch = int(rec.get("channels") or 0)
        unusable = dec_status != "ok" or ch_policy.startswith("unavailable_") or native_sr <= 0 or native_ch <= 0
        skip_reason = f"skipped_{ch_policy}" if ch_policy.startswith("unavailable_") else f"skipped_decode_{dec_status}"
        return unusable, skip_reason

    decode_pool: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=2) if (own_bn and birdnet_runner is not None and len(records) > 2) else None
    )
    prefetch_q: deque[tuple[int, Any]] = deque()
    next_submit = 0
    max_prefetch = 4

    def _fill_prefetch() -> None:
        nonlocal next_submit
        if decode_pool is None:
            return
        while len(prefetch_q) < max_prefetch and next_submit < len(records):
            idx_sub = next_submit
            next_submit += 1
            rec_sub = records[idx_sub]
            unusable_sub, _ = _is_unusable(rec_sub)
            if unusable_sub:
                prefetch_q.append((idx_sub, None))
            else:
                prefetch_q.append((idx_sub, decode_pool.submit(_decode_bn_windows, rec_sub)))

    try:
        _fill_prefetch()
        for rec_idx, rec in enumerate(records):
            iid = str(rec["instance_id"])
            rid = str(rec["recording_id"])
            rel_path = str(rec["relative_path"])
            src_ds = str(rec["source_dataset"])
            src_site = str(rec.get("source_site") or "unknown")
            ch_policy = str(rec.get("dup_channel_policy") or "unavailable_decode_failed")
            native_sr = int(rec.get("native_sample_rate_hz") or 0)
            native_ch = int(rec.get("channels") or 0)
            src_abs = dataset_resolved / Path(rel_path)
            bn_exposure = _determine_birdnet_exposure(src_site, src_ds, bn_cfg)
            rw_exposure = _determine_rwandan_exposure(rel_path, src_ds)

            unusable, skip_reason = _is_unusable(rec)

            # ---- BirdNET v2.4.0 ----
            if birdnet_runner is not None:
                for t in target_ids:
                    bn_stats[(iid, t)]["exposure"] = bn_exposure
                bn_fut = None
                if decode_pool is not None:
                    q_idx, bn_fut = prefetch_q.popleft()
                    assert q_idx == rec_idx
                    _fill_prefetch()
                if unusable:
                    for t in target_ids:
                        bn_stats[(iid, t)]["status"] = skip_reason
                    sum_rows.append(
                        {
                            "instance_id": iid,
                            "model_name": bn_cfg.model,
                            "model_version": bn_cfg.version,
                            "model_exposure": bn_exposure,
                            "screen_status": skip_reason,
                            "windows_evaluated": 0,
                            "unpadded_windows_evaluated": 0,
                            "padded_windows_evaluated": 0,
                            "top_target_id": "",
                            "top_target_confidence": 0.0,
                            "top_raw_class": "",
                            "top_raw_confidence": 0.0,
                            "contamination_flagged": False,
                        }
                    )
                else:
                    bn_windows = bn_fut.result() if bn_fut is not None else _decode_bn_windows(rec)
                    if not bn_windows:
                        for t in target_ids:
                            bn_stats[(iid, t)]["status"] = "skipped_below_min_segment"
                        sum_rows.append(
                            {
                                "instance_id": iid,
                                "model_name": bn_cfg.model,
                                "model_version": bn_cfg.version,
                                "model_exposure": bn_exposure,
                                "screen_status": "skipped_below_min_segment",
                                "windows_evaluated": 0,
                                "unpadded_windows_evaluated": 0,
                                "padded_windows_evaluated": 0,
                                "top_target_id": "",
                                "top_target_confidence": 0.0,
                                "top_raw_class": "",
                                "top_raw_confidence": 0.0,
                                "contamination_flagged": False,
                            }
                        )
                    elif bn_use_cross_batch:
                        slot_id = bn_next_slot
                        bn_next_slot += 1
                        bn_pending_recs[slot_id] = {
                            "rec_info": {"iid": iid, "rid": rid, "bn_exposure": bn_exposure},
                            "windows": bn_windows,
                            "preds": [None] * len(bn_windows),
                            "remaining": len(bn_windows),
                        }
                        for w_pos, w_tup in enumerate(bn_windows):
                            bn_pending_chunks.append(w_tup[3])
                            bn_pending_meta.append((slot_id, w_pos))
                        _flush_bn_queue(force=False)
                    else:
                        preds = birdnet_runner.predict_batch([w[3] for w in bn_windows])
                        _record_bn_results(
                            {"iid": iid, "rid": rid, "bn_exposure": bn_exposure},
                            bn_windows,
                            preds,
                        )

            # ---- Optional Rwandan Model ----
            if rw_cfg.enabled:
                for t in target_ids:
                    rw_stats[(iid, t)]["exposure"] = rw_exposure

                if rwandan_runner is not None:
                    if unusable:
                        for t in target_ids:
                            rw_stats[(iid, t)]["status"] = skip_reason
                        sum_rows.append(
                            {
                                "instance_id": iid,
                                "model_name": rw_cfg.model,
                                "model_version": rw_cfg.version,
                                "model_exposure": rw_exposure,
                                "screen_status": skip_reason,
                                "windows_evaluated": 0,
                                "unpadded_windows_evaluated": 0,
                                "padded_windows_evaluated": 0,
                                "top_target_id": "",
                                "top_target_confidence": 0.0,
                                "top_raw_class": "",
                                "top_raw_confidence": 0.0,
                                "contamination_flagged": False,
                            }
                        )
                    else:
                        y32 = decode_and_resample_mono(
                            path=src_abs,
                            native_sr=native_sr,
                            native_channels=native_ch,
                            target_sr=int(rw_cfg.input_sample_rate_hz),
                            channel_policy=ch_policy,
                            quality=res_quality,
                            apply_consistent_filter=False,
                            decoder_engine=dec_cfg.engine,
                            timeout_s=timeout_s,
                        )
                        rw_windows = _slice_windows(
                            y32,
                            sr_hz=int(rw_cfg.input_sample_rate_hz),
                            window_s=float(rw_cfg.window_length_s),
                            overlap_s=0.0,
                            min_segment_s=0.5,
                        )
                        if not rw_windows:
                            for t in target_ids:
                                rw_stats[(iid, t)]["status"] = "skipped_below_min_segment"
                            sum_rows.append(
                                {
                                    "instance_id": iid,
                                    "model_name": rw_cfg.model,
                                    "model_version": rw_cfg.version,
                                    "model_exposure": rw_exposure,
                                    "screen_status": "skipped_below_min_segment",
                                    "windows_evaluated": 0,
                                    "unpadded_windows_evaluated": 0,
                                    "padded_windows_evaluated": 0,
                                    "top_target_id": "",
                                    "top_target_confidence": 0.0,
                                    "top_raw_class": "",
                                    "top_raw_confidence": 0.0,
                                    "contamination_flagged": False,
                                }
                            )
                        else:
                            rw_preds = rwandan_runner.predict_batch([w[3] for w in rw_windows])
                            top_tid, top_t_conf = "", 0.0
                            top_raw_c, top_raw_conf = "", 0.0
                            top_nt_cls, top_nt_conf = "", 0.0
                            pad_cnt, unpad_cnt = 0, 0
                            any_contam = False
                            non_target_raw_names = set(RWANDAN_TARGET_LABELS.values())

                            for t in target_ids:
                                rw_stats[(iid, t)]["status"] = "ok"

                            for (w_idx, s_s, e_s, _, is_pad), pred in zip(rw_windows, rw_preds):
                                if is_pad:
                                    pad_cnt += 1
                                else:
                                    unpad_cnt += 1
                                raw_c = str(pred["top_raw_class"])
                                raw_conf = float(pred["top_raw_confidence"])
                                if raw_conf > top_raw_conf:
                                    top_raw_conf = raw_conf
                                    top_raw_c = raw_c
                                if raw_c not in non_target_raw_names and raw_conf > top_nt_conf:
                                    top_nt_conf = raw_conf
                                    top_nt_cls = raw_c

                                t_scores = pred["target_scores"]
                                for t in target_ids:
                                    conf = float(t_scores.get(t, 0.0))
                                    if conf > top_t_conf:
                                        top_t_conf = conf
                                        top_tid = t
                                    st = rw_stats[(iid, t)]
                                    if conf > st["max"]:
                                        st["max"] = conf
                                    if not is_pad and conf > st["unpad_max"]:
                                        st["unpad_max"] = conf
                                    if conf >= rw_thresh:
                                        st["hits"] += 1
                                        st["min_s"] = min(st["min_s"], s_s)
                                        st["max_e"] = max(st["max_e"], e_s)
                                        bag_state, _ = weak_map.get((iid, t), ("unknown", False))
                                        is_contam = (
                                            bool(rw_cfg.allow_contamination_exclusion)
                                            and bag_state != "1"
                                            and rw_exposure == "external_to_rwandan_training"
                                        )
                                        if is_contam:
                                            any_contam = True
                                        ev_rows.append(
                                            {
                                                "model_evidence_id": make_model_evidence_id(
                                                    iid,
                                                    rw_cfg.model,
                                                    int(round(s_s * rw_cfg.input_sample_rate_hz)),
                                                    int(round(e_s * rw_cfg.input_sample_rate_hz)),
                                                    t,
                                                ),
                                                "instance_id": iid,
                                                "recording_id": rid,
                                                "model_name": rw_cfg.model,
                                                "model_version": rw_cfg.version,
                                                "source_representation": "direct_original_decode_32k_mono",
                                                "model_exposure": rw_exposure,
                                                "target_id": t,
                                                "raw_class_label": RWANDAN_TARGET_LABELS.get(t, t),
                                                "window_index": int(w_idx),
                                                "start_s": float(s_s),
                                                "end_s": float(e_s),
                                                "is_padded": bool(is_pad),
                                                "teacher_padded_evidence_only": bool(is_pad),
                                                "confidence": conf,
                                                "contamination_flag": bool(is_contam),
                                                "evidence_note": (
                                                    f"rwandan_{rw_exposure};padded={is_pad};non_independent_if_rw"
                                                ),
                                            }
                                        )

                            for t in target_ids:
                                rw_stats[(iid, t)]["top_non_target_cls"] = top_nt_cls
                                rw_stats[(iid, t)]["top_non_target_conf"] = top_nt_conf

                            sum_rows.append(
                                {
                                    "instance_id": iid,
                                    "model_name": rw_cfg.model,
                                    "model_version": rw_cfg.version,
                                    "model_exposure": rw_exposure,
                                    "screen_status": "ok",
                                    "windows_evaluated": len(rw_windows),
                                    "unpadded_windows_evaluated": unpad_cnt,
                                    "padded_windows_evaluated": pad_cnt,
                                    "top_target_id": top_tid,
                                    "top_target_confidence": top_t_conf,
                                    "top_raw_class": top_raw_c,
                                    "top_raw_confidence": top_raw_conf,
                                    "contamination_flagged": any_contam,
                                }
                            )
                elif rw_ext_df is not None:
                    sub = rw_ext_df[rw_ext_df["instance_id"].astype(str) == iid]
                    for t in target_ids:
                        rw_stats[(iid, t)]["status"] = "ok_external_csv"
                    if len(sub) > 0:
                        for idx_r, r in enumerate(sub.to_dict(orient="records")):
                            t = str(r["target_id"])
                            if t not in rw_stats or (iid, t) not in rw_stats:
                                _ = rw_stats[(iid, t)]
                            conf = float(r["confidence"])
                            is_pad = bool(r.get("is_padded", False))
                            s_s = float(r.get("start_s", 0.0))
                            e_s = float(r.get("end_s", float(rw_cfg.window_length_s)))
                            st = rw_stats[(iid, t)]
                            st["max"] = max(st["max"], conf)
                            if not is_pad:
                                st["unpad_max"] = max(st["unpad_max"], conf)
                            if conf >= rw_thresh:
                                st["hits"] += 1
                                st["min_s"] = min(st["min_s"], s_s)
                                st["max_e"] = max(st["max_e"], e_s)
                                bag_state, _ = weak_map.get((iid, t), ("unknown", False))
                                is_contam = (
                                    bool(rw_cfg.allow_contamination_exclusion)
                                    and bag_state != "1"
                                    and rw_exposure == "external_to_rwandan_training"
                                )
                                ev_rows.append(
                                    {
                                        "model_evidence_id": make_model_evidence_id(
                                            iid,
                                            rw_cfg.model,
                                            int(round(s_s * rw_cfg.input_sample_rate_hz)),
                                            int(round(e_s * rw_cfg.input_sample_rate_hz)),
                                            t,
                                        ),
                                        "instance_id": iid,
                                        "recording_id": rid,
                                        "model_name": rw_cfg.model,
                                        "model_version": rw_cfg.version,
                                        "source_representation": "external_csv_import",
                                        "model_exposure": rw_exposure,
                                        "target_id": t,
                                        "raw_class_label": str(r.get("raw_class_label", t)),
                                        "window_index": int(r.get("window_index", idx_r)),
                                        "start_s": s_s,
                                        "end_s": e_s,
                                        "is_padded": is_pad,
                                        "teacher_padded_evidence_only": is_pad,
                                        "confidence": conf,
                                        "contamination_flag": bool(is_contam),
                                        "evidence_note": f"external_csv;exposure={rw_exposure}",
                                    }
                                )
            bn_progress.update(1, extra=f"bn_windows={total_bn_windows} bn_hits={total_bn_hits}")
        if bn_use_cross_batch:
            _flush_bn_queue(force=True)
            assert not bn_pending_recs, f"Unflushed BirdNET recording slots remain: {len(bn_pending_recs)}"
            LOGGER.info(
                "Stage 5b [model_evidence] flushed all BirdNET windows (total_windows=%d, total_hits=%d).",
                total_bn_windows,
                total_bn_hits,
            )
    finally:
        if decode_pool is not None:
            decode_pool.shutdown(wait=True, cancel_futures=True)
        if own_rw and rwandan_runner is not None:
            rwandan_runner.close()

    # Build cross-model concordance and target contamination tables
    conc_rows: list[dict[str, Any]] = []
    cont_rows: list[dict[str, Any]] = []
    for iid in sorted(audio_df["instance_id"].astype(str).tolist()):
        for t in target_ids:
            bag_state, weak_neg_elig = weak_map.get((iid, t), ("unknown", False))
            bn = bn_stats[(iid, t)]
            rw = rw_stats[(iid, t)]

            bn_hit = bn["hits"] > 0
            rw_external = rw["exposure"] == "external_to_rwandan_training"
            rw_hit = rw["hits"] > 0

            if rw["status"] == "not_run":
                if bag_state == "1" and bn["status"] == "ok" and not bn_hit:
                    conc_state = "unsupported_weak_positive_birdnet"
                elif bag_state == "0" and bn_hit:
                    conc_state = "contamination_candidate_birdnet"
                else:
                    conc_state = "single_model_birdnet_only"
            elif rw["exposure"] == "in_training_source_rwtrain":
                conc_state = "rwandan_exposure_blocked_rwtrain"
            elif rw["exposure"] == "same_project_source_rwtest":
                conc_state = "rwandan_exposure_caution_rwtest"
            else:
                if bn_hit and rw_hit:
                    conc_state = "both_models_support_target"
                elif bn_hit and not rw_hit:
                    conc_state = "disagreement_birdnet_only"
                elif not bn_hit and rw_hit:
                    conc_state = "disagreement_rwandan_only"
                elif bag_state == "1":
                    conc_state = "unsupported_weak_positive_both_models"
                else:
                    conc_state = "both_models_absent"

            # Contamination candidate: bag is NOT positive for this target, and external model evidence >= threshold
            det_models: list[str] = []
            max_ext_conf = 0.0
            min_s, max_e = math.inf, -1.0
            pad_only_list: list[bool] = []
            if bag_state != "1":
                if bn_hit:
                    det_models.append(bn_cfg.model)
                    max_ext_conf = max(max_ext_conf, bn["max"])
                    min_s = min(min_s, bn["min_s"])
                    max_e = max(max_e, bn["max_e"])
                    pad_only_list.append(bn["unpad_max"] < bn_thresh)
                if rw_hit and rw_external and rw_cfg.allow_contamination_exclusion:
                    det_models.append(rw_cfg.model)
                    max_ext_conf = max(max_ext_conf, rw["max"])
                    min_s = min(min_s, rw["min_s"])
                    max_e = max(max_e, rw["max_e"])
                    pad_only_list.append(rw["unpad_max"] < rw_thresh)

            is_contam_cand = len(det_models) > 0
            if is_contam_cand:
                cont_rows.append(
                    {
                        "instance_id": iid,
                        "target_id": t,
                        "weak_bag_state": bag_state,
                        "detected_by_models": "|".join(det_models),
                        "birdnet_exposure": str(bn["exposure"]),
                        "birdnet_max_confidence": float(bn["max"]),
                        "rwandan_external_max_confidence": float(rw["max"]) if rw_external else 0.0,
                        "max_external_confidence": float(max_ext_conf),
                        "min_start_s": float(min_s) if math.isfinite(min_s) else 0.0,
                        "max_end_s": float(max_e) if max_e >= 0 else 0.0,
                        "padded_evidence_only": all(pad_only_list) if pad_only_list else False,
                        "exclusion_reason": (
                            f"non_positive_weak_label_with_external_detection({'|'.join(det_models)})"
                        ),
                    }
                )

            conc_rows.append(
                {
                    "instance_id": iid,
                    "target_id": t,
                    "weak_bag_state": bag_state,
                    "weak_negative_eligible": weak_neg_elig,
                    "birdnet_screen_status": str(bn["status"]),
                    "birdnet_exposure": str(bn["exposure"]),
                    "birdnet_max_confidence": float(bn["max"]),
                    "birdnet_unpadded_max_confidence": float(bn["unpad_max"]),
                    "birdnet_hit_windows": int(bn["hits"]),
                    "rwandan_screen_status": str(rw["status"]),
                    "rwandan_exposure": str(rw["exposure"]),
                    "rwandan_max_confidence": float(rw["max"]),
                    "rwandan_unpadded_max_confidence": float(rw["unpad_max"]),
                    "rwandan_hit_windows": int(rw["hits"]),
                    "rwandan_top_non_target_class": str(rw["top_non_target_cls"]),
                    "rwandan_top_non_target_confidence": float(rw["top_non_target_conf"]),
                    "concordance_state": conc_state,
                    "contamination_candidate": is_contam_cand,
                    "evidence_only_disclaimer": "silver_evidence_only_never_ground_truth",
                }
            )

    ev_df = pd.DataFrame(ev_rows, columns=[f.name for f in MODEL_EVIDENCE_SCHEMA])
    if len(ev_df) > 0:
        ev_df = ev_df.sort_values(["instance_id", "model_name", "window_index", "target_id"]).reset_index(drop=True)
    sum_df = (
        pd.DataFrame(sum_rows, columns=[f.name for f in MODEL_SCREEN_SUMMARY_SCHEMA])
        .sort_values(["instance_id", "model_name"])
        .reset_index(drop=True)
    )
    conc_df = (
        pd.DataFrame(conc_rows, columns=[f.name for f in MODEL_CONCORDANCE_SCHEMA])
        .sort_values(["instance_id", "target_id"])
        .reset_index(drop=True)
    )
    cont_df = pd.DataFrame(cont_rows, columns=[f.name for f in TARGET_CONTAMINATION_SCHEMA])
    if len(cont_df) > 0:
        cont_df = cont_df.sort_values(["instance_id", "target_id"]).reset_index(drop=True)

    write_parquet(ev_df, output_resolved / "facts/model_evidence.parquet", schema=MODEL_EVIDENCE_SCHEMA)
    write_parquet(sum_df, output_resolved / "facts/model_screen_summary.parquet", schema=MODEL_SCREEN_SUMMARY_SCHEMA)
    write_parquet(conc_df, output_resolved / "facts/model_concordance.parquet", schema=MODEL_CONCORDANCE_SCHEMA)
    write_parquet(
        cont_df, output_resolved / "facts/target_contamination_candidates.parquet", schema=TARGET_CONTAMINATION_SCHEMA
    )

    conc_counts = conc_df["concordance_state"].value_counts().to_dict()
    rep_lines = [
        "# BioCASE Stage 5b Post-Evidence Contamination & Concordance Report",
        "",
        f"- **BirdNET Model:** `{bn_cfg.model}` v`{bn_cfg.version}` (threshold={bn_thresh}, sr={bn_cfg.input_sample_rate_hz} Hz, win={bn_cfg.window_length_s}s)",
        f"- **Rwandan Model Enabled:** `{rw_cfg.enabled}` (`{rw_cfg.model}` v`{rw_cfg.version}`; exposure-gated for `__rwtrain__`/`__rwtest__`)",
        f"- **Total Evidence Hits Emitted:** {len(ev_df)}",
        f"- **Target Contamination Candidates Flagged:** {len(cont_df)} (across {cont_df['instance_id'].nunique() if len(cont_df) else 0} instances)",
        f"- **Split Assignments Altered:** `0` (`may_change_split_assignments={bn_cfg.may_change_split_assignments}`)",
        "",
        "| Concordance State | Instance x Target Count |",
        "|---|---:|",
    ]
    for st_name, cnt in sorted(conc_counts.items()):
        rep_lines.append(f"| `{st_name}` | {int(cnt)} |")
    atomic_write_text(output_resolved / "reports/post_evidence_exclusion_impact.md", "\n".join(rep_lines) + "\n")

    metrics = {
        "evidence_rows": len(ev_df),
        "summaries": len(sum_df),
        "concordance_rows": len(conc_df),
        "contamination_candidates": len(cont_df),
    }
    mark_stage_completed(
        output_resolved, "5b", run_id, outputs=STAGE5B_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 5b completed: %s", metrics)
    return {"status": "completed", **metrics}
