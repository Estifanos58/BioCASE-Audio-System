"""Reusable full-INT8 TFLite export, strict operator audit, and C-array emitter for DS-CNN.

Uses direct exact BatchNorm-folded PyTorch -> NHWC Keras/TF -> tf.lite.TFLiteConverter
with `TFLITE_BUILTINS_INT8` and INT8 input/output tensors. Fails closed if any float
tensor, QUANTIZE/DEQUANTIZE boundary op, or non-TFLM/ESP-NN op remains in the graph.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from biocase_training.audio.features import FeatureConfig, extract_features
from biocase_training.registry.run_registry import atomic_write_json, sha256_bytes, sha256_file

_C_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
CALIBRATION_MANIFEST_SCHEMA_VERSION = "biocase_calibration_manifest_v2"

# Strictly allowed TFLite Micro / ESP-NN full-INT8 operators for DS-CNN.
ALLOWED_TFLM_INT8_OPS = frozenset({
    "CONV_2D",
    "DEPTHWISE_CONV_2D",
    "MEAN",
    "FULLY_CONNECTED",
    "RESHAPE",
    "PAD",
    "ADD",
    "QUANTIZE",
    "DEQUANTIZE",
})
FORBIDDEN_OPS_SUBSTRINGS = ("FLEX", "SELECT_TF", "CUSTOM", "FLOAT")

DEFAULT_PARITY_TOLERANCES: dict[str, float] = {
    "pytorch_fp32_vs_tflite_fp32_max_abs_diff": 1.0e-4,
    "pytorch_fp32_vs_tflite_fp32_min_corr": 0.99999,
    "tflite_fp32_vs_tflite_int8_max_abs_diff": 0.15,
    "tflite_fp32_vs_tflite_int8_mean_abs_diff": 0.05,
    "tflite_fp32_vs_tflite_int8_min_corr": 0.99,
}


def validate_preprocessing_frequency_bounds(
    sample_rate_hz: int,
    f_min_hz: float,
    f_max_hz: float,
) -> None:
    """Reject frequency limits that violate Nyquist (sample_rate_hz / 2) or invert bounds."""
    nyquist = float(sample_rate_hz) / 2.0
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}.")
    if f_min_hz < 0.0 or f_max_hz <= 0.0 or f_min_hz >= f_max_hz:
        raise ValueError(
            f"Invalid frequency bounds: f_min_hz={f_min_hz}, f_max_hz={f_max_hz} (must satisfy 0 <= f_min < f_max)."
        )
    if f_max_hz > nyquist:
        raise ValueError(
            f"f_max_hz={f_max_hz} exceeds Nyquist limit {nyquist} Hz for sample_rate_hz={sample_rate_hz}. "
            "For 16 kHz ei_mfe student configs, use f_max_hz=7500.0 (matching cli.py/interfaces.py)."
        )


def build_validated_feature_config(pp_cfg: dict[str, Any]) -> tuple[FeatureConfig, float]:
    """Construct and validate a FeatureConfig + window_length_s from a preprocessing mapping."""
    sr = int(pp_cfg["sample_rate_hz"])
    win_s = float(pp_cfg["window_length_s"])
    if win_s <= 0.0:
        raise ValueError(f"window_length_s must be positive, got {win_s}.")
    ftype = str(pp_cfg.get("feature_type", "ei_mfe"))
    default_f_max = min(7500.0, sr / 2.0 - 200.0) if ftype == "ei_mfe" else min(14000.0, sr / 2.0 - 500.0)
    f_min = float(pp_cfg.get("f_min_hz", 100.0))
    f_max = float(pp_cfg.get("f_max_hz", default_f_max))
    validate_preprocessing_frequency_bounds(sr, f_min, f_max)
    pre_default = 0.97 if ftype == "ei_mfe" else 0.0
    fcfg = FeatureConfig(
        feature_type=ftype,
        sample_rate_hz=sr,
        channels=int(pp_cfg.get("channels", 1)),
        n_fft=int(pp_cfg.get("n_fft", 1024)),
        win_length=int(pp_cfg.get("win_length", 1024)),
        hop_length=int(pp_cfg.get("hop_length", 320)),
        n_mels=int(pp_cfg.get("n_mels", 40)),
        f_min_hz=f_min,
        f_max_hz=f_max,
        eps=float(pp_cfg.get("eps", 1e-6)),
        pre_emphasis=float(pp_cfg.get("pre_emphasis", pre_default)),
        ei_noise_floor_db=float(pp_cfg.get("ei_noise_floor_db", -52.0)),
    )
    return fcfg, win_s


def derive_single_window_shape(pp_cfg: dict[str, Any]) -> tuple[int, int]:
    """Derive exact [n_mels, n_frames] by RUNNING extract_features() on synthetic silence."""
    fcfg, win_s = build_validated_feature_config(pp_cfg)
    wave = np.zeros(int(round(fcfg.sample_rate_hz * win_s)), dtype=np.float32)
    feat = extract_features(wave, fcfg)
    if feat.ndim != 2:
        raise ValueError(f"Expected 2D spectrogram from extract_features, got {feat.shape}.")
    return int(feat.shape[0]), int(feat.shape[1])


def _fold_conv_bn_to_nhwc(conv: Any, bn: Any) -> tuple[np.ndarray, np.ndarray]:
    """Fold Conv2d(bias=False) + BatchNorm2d into equivalent NHWC/HWIO weights + bias."""
    import torch

    w = conv.weight.detach().cpu().to(torch.float64).numpy()  # [O, I, kH, kW]
    gamma = bn.weight.detach().cpu().to(torch.float64).numpy()
    beta = bn.bias.detach().cpu().to(torch.float64).numpy()
    mean = bn.running_mean.detach().cpu().to(torch.float64).numpy()
    var = bn.running_var.detach().cpu().to(torch.float64).numpy()
    eps = float(bn.eps)
    scale = gamma / np.sqrt(var + eps)
    bias = beta - mean * scale

    if conv.groups == 1:
        w_folded = w * scale[:, None, None, None]
        w_keras = np.transpose(w_folded, (2, 3, 1, 0)).astype(np.float32)
    elif conv.groups == conv.in_channels == conv.out_channels:
        w_folded = w * scale[:, None, None, None]
        w_keras = np.transpose(w_folded, (2, 3, 0, 1)).astype(np.float32)
    else:
        raise ValueError(
            f"Unsupported conv groups={conv.groups} (in={conv.in_channels}, out={conv.out_channels})."
        )
    return w_keras, bias.astype(np.float32)


def build_equivalent_keras_dscnn(pt_model: Any, n_mels: int, n_frames: int, num_targets: int = 3) -> Any:
    """Build exact BatchNorm-folded NHWC Keras/TF model matching DS-CNN single-window logits."""
    import tensorflow as tf

    pt_model.eval()
    inputs = tf.keras.Input(shape=(n_mels, n_frames, 1), batch_size=1, name="spec_nhwc")
    x = inputs

    stem_conv, stem_bn = pt_model.backbone[0], pt_model.backbone[1]
    w_k, b_k = _fold_conv_bn_to_nhwc(stem_conv, stem_bn)
    x = tf.keras.layers.ZeroPadding2D(padding=(1, 1), name="stem_pad")(x)
    x = tf.keras.layers.Conv2D(
        filters=w_k.shape[-1],
        kernel_size=(3, 3),
        strides=(2, 2),
        padding="valid",
        use_bias=True,
        activation="relu",
        name="stem_conv",
    )(x)

    weights_map: dict[str, list[np.ndarray]] = {"stem_conv": [w_k, b_k]}
    # backbone[0..2] is Conv2d + BatchNorm2d + ReLU stem; _DSBlocks start at index 3.
    for ds_idx, bi in enumerate(range(3, len(pt_model.backbone)), start=1):
        blk = pt_model.backbone[bi].net
        dw_conv, dw_bn = blk[0], blk[1]
        pw_conv, pw_bn = blk[3], blk[4]
        stride = int(dw_conv.stride[0])
        dw_w, dw_b = _fold_conv_bn_to_nhwc(dw_conv, dw_bn)
        pw_w, pw_b = _fold_conv_bn_to_nhwc(pw_conv, pw_bn)

        dw_name = f"ds{ds_idx}_dw"
        pw_name = f"ds{ds_idx}_pw"
        x = tf.keras.layers.ZeroPadding2D(padding=(1, 1), name=f"ds{ds_idx}_pad")(x)
        x = tf.keras.layers.DepthwiseConv2D(
            kernel_size=(3, 3),
            strides=(stride, stride),
            padding="valid",
            use_bias=True,
            activation="relu",
            name=dw_name,
        )(x)
        x = tf.keras.layers.Conv2D(
            filters=pw_w.shape[-1],
            kernel_size=(1, 1),
            strides=(1, 1),
            padding="valid",
            use_bias=True,
            activation="relu",
            name=pw_name,
        )(x)
        weights_map[dw_name] = [dw_w, dw_b]
        weights_map[pw_name] = [pw_w, pw_b]

    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    cls_w = pt_model.mil_head.classifier.weight.detach().cpu().numpy().T.astype(np.float32)  # [C, num_targets]
    cls_b = pt_model.mil_head.classifier.bias.detach().cpu().numpy().astype(np.float32)
    if cls_w.shape[1] != num_targets:
        raise ValueError(f"Expected classifier output dim {num_targets}, got {cls_w.shape[1]}.")
    outputs = tf.keras.layers.Dense(num_targets, use_bias=True, name="classifier")(x)
    weights_map["classifier"] = [cls_w, cls_b]

    k_model = tf.keras.Model(inputs=inputs, outputs=outputs, name="dscnn_student_single_window")
    for lname, wlist in weights_map.items():
        k_model.get_layer(lname).set_weights(wlist)
    return k_model


def audit_tflite_model(tflite_path: Path, *, require_full_int8: bool) -> dict[str, Any]:
    """Inspect operators and tensor dtypes in a TFLite flatbuffer; fail closed on float fallback."""
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_det = interp.get_input_details()
    out_det = interp.get_output_details()
    ops_det = interp._get_ops_details()
    ten_det = interp.get_tensor_details()

    op_names = sorted({str(op["op_name"]) for op in ops_det})
    op_counts: dict[str, int] = {}
    for op in ops_det:
        n = str(op["op_name"])
        op_counts[n] = op_counts.get(n, 0) + 1
    tensor_dtypes = sorted({np.dtype(t["dtype"]).name for t in ten_det})
    in_dtype = np.dtype(in_det[0]["dtype"]).name
    out_dtype = np.dtype(out_det[0]["dtype"]).name
    in_scale, in_zp = float(in_det[0]["quantization"][0]), int(in_det[0]["quantization"][1])
    out_scale, out_zp = float(out_det[0]["quantization"][0]), int(out_det[0]["quantization"][1])

    if require_full_int8:
        if in_dtype != "int8" or out_dtype != "int8":
            raise ValueError(f"Expected INT8 input/output, got input={in_dtype}, output={out_dtype}.")
        if in_scale <= 0.0 or out_scale <= 0.0:
            raise ValueError(
                f"Invalid INT8 quantization scales: input_scale={in_scale}, output_scale={out_scale}."
            )
        float_tensors = [
            t["name"] for t in ten_det if np.dtype(t["dtype"]) in (np.float32, np.float16, np.float64)
        ]
        if float_tensors:
            raise ValueError(f"Float fallback tensor(s) detected in INT8 model: {float_tensors[:5]}")
        bad_ops = [
            n
            for n in op_names
            if n not in ALLOWED_TFLM_INT8_OPS or any(s in n.upper() for s in FORBIDDEN_OPS_SUBSTRINGS)
        ]
        if bad_ops:
            raise ValueError(f"Unsupported/non-ESP-NN operator(s) in INT8 model: {bad_ops}")
        if "QUANTIZE" in op_names or "DEQUANTIZE" in op_names:
            raise ValueError(f"Unexpected QUANTIZE/DEQUANTIZE boundary op(s) in INT8 model: {op_names}")

    return {
        "path": str(tflite_path),
        "size_bytes": int(tflite_path.stat().st_size),
        "sha256": sha256_file(tflite_path),
        "input_shape": [int(x) for x in in_det[0]["shape"]],
        "input_dtype": in_dtype,
        "output_shape": [int(x) for x in out_det[0]["shape"]],
        "output_dtype": out_dtype,
        "input_quant": {"scale": in_scale, "zero_point": in_zp},
        "output_quant": {"scale": out_scale, "zero_point": out_zp},
        "op_names": op_names,
        "op_counts": op_counts,
        "tensor_dtypes": tensor_dtypes,
    }


def run_tflite(tflite_path: Path, x_nhwc_batch: np.ndarray) -> np.ndarray:
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(tflite_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]
    is_int8_in = np.dtype(in_det["dtype"]) == np.int8
    is_int8_out = np.dtype(out_det["dtype"]) == np.int8
    outs = []
    for i in range(x_nhwc_batch.shape[0]):
        xi = x_nhwc_batch[i : i + 1]
        if is_int8_in:
            q = np.clip(np.round(xi / in_scale + in_zp), -128, 127).astype(np.int8)
            interp.set_tensor(in_det["index"], q)
        else:
            interp.set_tensor(in_det["index"], xi.astype(np.float32))
        interp.invoke()
        yi = interp.get_tensor(out_det["index"])
        if is_int8_out:
            yi = (yi.astype(np.float32) - out_zp) * out_scale
        outs.append(yi[0])
    return np.stack(outs, axis=0)


def parity_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    corr = float(np.corrcoef(fa, fb)[0, 1]) if np.std(fa) > 1e-12 and np.std(fb) > 1e-12 else 1.0
    return {
        "max_abs_diff": round(float(diff.max()), 7),
        "mean_abs_diff": round(float(diff.mean()), 7),
        "p95_abs_diff": round(float(np.quantile(diff, 0.95)), 7),
        "corr": round(corr, 7),
    }


def _normalize_optional_fold(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Invalid boolean fold value: {val!r}.")
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return None
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid development_fold value: {val!r}.") from exc


def build_calibration_artifact_from_release(
    release_root: Path,
    pp_cfg: dict[str, Any],
    output_dir: Path,
    *,
    max_samples: int = 128,
    seed: int = 20261227,
    held_out_fold: int | None = None,
    fold_col: str | None = None,
    overlay_df: Any | None = None,
    grouping_overlay_version: str | None = None,
    overlay_manifest_sha256: str | None = None,
    allowed_roles: frozenset[str] = frozenset({"train"}),
) -> dict[str, Any]:
    """Build a row-provenance INT8 calibration artifact strictly from authorized Dataset v1 audio.

    Defaults to `allowed_roles=frozenset({"train"})` and requires `formal_use_status == "permitted"`.
    Never permits `locked_test` or `excluded`, and refuses to write inside `release_root`.
    Loads canonical audio read-only with SHA-256 verification and runs `extract_features()`.
    """
    from biocase_training.audio.canonical import load_canonical_audio
    from biocase_training.release.reader import DatasetV1Reader, assert_output_outside_release

    assert_output_outside_release(output_dir, release_root)
    forbidden_roles = {"locked_test", "excluded"}
    if set(allowed_roles) & forbidden_roles or not allowed_roles:
        raise ValueError(
            f"allowed_roles must be non-empty and never include locked_test/excluded: {sorted(allowed_roles)}"
        )
    if max_samples < 1:
        raise ValueError(f"max_samples must be >= 1, got {max_samples}.")

    fcfg, win_s = build_validated_feature_config(pp_cfg)
    reader = DatasetV1Reader(release_root)
    info = reader.preflight(verify_all_audio_checksums=False)
    sa_full = reader.read_table("policy/split_assignments.parquet")
    if "formal_use_status" not in sa_full.columns:
        raise ValueError("policy/split_assignments.parquet missing required column 'formal_use_status'.")
    sa_cols = ["instance_id", "split_role", "development_fold", "formal_use_status"]
    if "overlay_development_fold" in sa_full.columns:
        sa_cols.append("overlay_development_fold")
    sa_df = sa_full[sa_cols].copy()
    if not sa_df["instance_id"].is_unique:
        raise ValueError("split_assignments.parquet contains duplicate instance_id values.")
    if overlay_df is not None:
        if "instance_id" not in overlay_df.columns or "overlay_development_fold" not in overlay_df.columns:
            raise ValueError("overlay_df must contain 'instance_id' and 'overlay_development_fold'.")
        if not overlay_df["instance_id"].is_unique:
            raise ValueError("overlay_df contains duplicate/conflicting instance_id mappings.")
        if bool(grouping_overlay_version) != bool(overlay_manifest_sha256):
            raise ValueError(
                "Both grouping_overlay_version and overlay_manifest_sha256 must be provided together."
            )
        sa_df = sa_df.drop(columns=["overlay_development_fold"], errors="ignore").merge(
            overlay_df[["instance_id", "overlay_development_fold"]],
            on="instance_id",
            how="left",
        )
        # Fail closed if any authorized dev row lacks an overlay fold assignment.
        dev_mask = sa_df["split_role"].isin(allowed_roles) & (sa_df["formal_use_status"] == "permitted")
        missing_ov = sa_df.loc[dev_mask & sa_df["overlay_development_fold"].isna(), "instance_id"].tolist()
        if missing_ov:
            raise ValueError(
                f"Grouping overlay missing fold assignment for {len(missing_ov)} eligible row(s): {missing_ov[:5]}"
            )
    eff_fold_col = fold_col or ("overlay_development_fold" if "overlay_development_fold" in sa_df.columns else "development_fold")
    if eff_fold_col not in sa_df.columns:
        raise ValueError(f"Requested fold_col={eff_fold_col!r} not present in split_assignments.")

    can_df = reader.read_table(
        "facts/canonical_audio_manifest.parquet",
        columns=["instance_id", "target_sample_rate_hz", "relative_path", "duration_s", "file_sha256", "status"],
    )
    can_df = can_df[can_df["target_sample_rate_hz"] == fcfg.sample_rate_hz].copy()
    merged = sa_df.merge(can_df, on="instance_id", how="inner")

    eligible: list[dict[str, Any]] = []
    for row in merged.itertuples(index=False):
        role = str(row.split_role)
        if role in forbidden_roles or role not in allowed_roles:
            continue
        if str(row.formal_use_status) != "permitted":
            continue
        fold_val = _normalize_optional_fold(getattr(row, eff_fold_col))
        if (held_out_fold is not None or eff_fold_col == "overlay_development_fold") and fold_val is None:
            raise ValueError(
                f"Calibration row {row.instance_id!r} has null {eff_fold_col!r}; "
                "cannot verify held-out-fold exclusion or overlay coverage."
            )
        if held_out_fold is not None and fold_val is not None and int(fold_val) == int(held_out_fold):
            continue
        rel_path = str(row.relative_path or "").strip()
        file_sha = str(row.file_sha256 or "").strip()
        dur_s = float(row.duration_s) if row.duration_s is not None else 0.0
        status = str(row.status or "").strip().lower()
        if not rel_path or not file_sha or dur_s < win_s or status != "ok":
            continue
        eligible.append({
            "instance_id": str(row.instance_id),
            "split_role": role,
            "formal_use_status": "permitted",
            "fold_value": fold_val,
            "relative_path": rel_path,
            "file_sha256": file_sha,
            "duration_s": dur_s,
        })

    if not eligible:
        raise ValueError(
            f"No eligible calibration recordings found for allowed_roles={sorted(allowed_roles)}, "
            f"formal_use_status='permitted', sample_rate_hz={fcfg.sample_rate_hz}, "
            f"window_length_s={win_s}, fold_col={eff_fold_col!r}, held_out_fold={held_out_fold}."
        )

    eligible.sort(key=lambda r: r["instance_id"])
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(eligible))
    win_samples = int(round(fcfg.sample_rate_hz * win_s))

    feats: list[np.ndarray] = []
    manifest_rows: list[dict[str, Any]] = []
    seen_feat_hashes: set[str] = set()
    for idx in order:
        if len(feats) >= max_samples:
            break
        rec = eligible[int(idx)]
        wave, _ = load_canonical_audio(
            release_root,
            rec["relative_path"],
            expected_sr_hz=fcfg.sample_rate_hz,
            expected_sha256=rec["file_sha256"],
        )
        if wave.size < win_samples:
            continue
        start_sample = max(0, (wave.size - win_samples) // 2)
        end_sample = start_sample + win_samples
        spec = extract_features(wave[start_sample:end_sample], fcfg).astype(np.float32, copy=False)
        if spec.ndim != 2 or spec.shape[0] != fcfg.n_mels or not np.isfinite(spec).all():
            continue
        spec_nhwc = spec[:, :, None]
        feat_sha = sha256_bytes(spec_nhwc.tobytes())
        if feat_sha in seen_feat_hashes:
            continue
        seen_feat_hashes.add(feat_sha)
        manifest_rows.append({
            "row_index": len(feats),
            "instance_id": rec["instance_id"],
            "split_role": rec["split_role"],
            "formal_use_status": rec["formal_use_status"],
            "development_fold": rec["fold_value"],
            "source_audio_sha256": rec["file_sha256"],
            "window_start_s": round(start_sample / float(fcfg.sample_rate_hz), 6),
            "window_end_s": round(end_sample / float(fcfg.sample_rate_hz), 6),
            "row_feature_sha256": feat_sha,
        })
        feats.append(spec_nhwc)

    if not feats:
        raise ValueError("Failed to extract any finite, unique calibration feature windows.")

    cal_arr = np.stack(feats, axis=0).astype(np.float32, copy=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    npy_path = output_dir / "calibration.npy"
    tmp_npy = npy_path.with_suffix(".tmp.npy")
    np.save(tmp_npy, cal_arr, allow_pickle=False)
    tmp_npy.replace(npy_path)
    npy_sha = sha256_file(npy_path)

    manifest = {
        "schema_version": CALIBRATION_MANIFEST_SCHEMA_VERSION,
        "dataset_release_id": info.run_id,
        "dataset_manifest_sha256": info.manifest_sha256,
        "dataset_schema_version": info.schema_version,
        "preprocessing_fingerprint": fcfg.fingerprint(),
        "preprocessing_config": {
            "feature_type": fcfg.feature_type,
            "sample_rate_hz": fcfg.sample_rate_hz,
            "channels": fcfg.channels,
            "n_fft": fcfg.n_fft,
            "win_length": fcfg.win_length,
            "hop_length": fcfg.hop_length,
            "n_mels": fcfg.n_mels,
            "f_min_hz": fcfg.f_min_hz,
            "f_max_hz": fcfg.f_max_hz,
            "eps": fcfg.eps,
            "pre_emphasis": fcfg.pre_emphasis,
            "ei_noise_floor_db": fcfg.ei_noise_floor_db,
            "window_length_s": win_s,
            "fingerprint": fcfg.fingerprint(),
        },
        "calibration_npy_sha256": npy_sha,
        "dtype": str(cal_arr.dtype),
        "shape": [int(x) for x in cal_arr.shape],
        "n_rows": int(cal_arr.shape[0]),
        "allowed_roles": sorted(allowed_roles),
        "fold_col": eff_fold_col,
        "grouping_overlay_version": grouping_overlay_version,
        "overlay_manifest_sha256": overlay_manifest_sha256,
        "held_out_fold_excluded": held_out_fold,
        "locked_test_instances": 0,
        "seed": int(seed),
        "provenance_mode": "built_from_verified_dataset_v1_canonical_audio",
        "rows": manifest_rows,
    }
    manifest_path = output_dir / "calibration_manifest.json"
    atomic_write_json(manifest_path, manifest)
    return {
        "calibration_npy": str(npy_path),
        "calibration_manifest": str(manifest_path),
        "n_rows": int(cal_arr.shape[0]),
        "shape": [int(x) for x in cal_arr.shape],
        "calibration_npy_sha256": npy_sha,
        "preprocessing_fingerprint": fcfg.fingerprint(),
        "fold_col": eff_fold_col,
        "grouping_overlay_version": grouping_overlay_version,
        "overlay_manifest_sha256": overlay_manifest_sha256,
    }


def reverify_calibration_features_from_release(
    release_root: Path,
    cal_arr: np.ndarray,
    manifest: dict[str, Any],
    pp_cfg: dict[str, Any],
    *,
    canonical_audio_df: Any,
) -> dict[str, Any]:
    """Re-decode every calibration row's canonical WAV and assert exact feature-hash reproduction."""
    from biocase_training.audio.canonical import load_canonical_audio

    fcfg, win_s = build_validated_feature_config(pp_cfg)
    win_samples = int(round(fcfg.sample_rate_hz * win_s))
    path_lookup: dict[tuple[str, str], str] = {}
    for arow in canonical_audio_df[
        ["instance_id", "target_sample_rate_hz", "relative_path", "file_sha256", "status"]
    ].itertuples(index=False):
        if int(arow.target_sample_rate_hz) != fcfg.sample_rate_hz:
            continue
        if str(arow.status or "").strip().lower() != "ok":
            continue
        path_lookup[(str(arow.instance_id), str(arow.file_sha256 or "").strip())] = str(arow.relative_path or "").strip()

    rows = manifest["rows"]
    for i, entry in enumerate(rows):
        iid = str(entry["instance_id"])
        src_sha = str(entry["source_audio_sha256"])
        rel_path = path_lookup.get((iid, src_sha))
        if not rel_path:
            raise ValueError(f"Canonical audio path missing for ({iid!r}, {src_sha!r}) at sr={fcfg.sample_rate_hz}.")
        wave, _ = load_canonical_audio(
            release_root, rel_path, expected_sr_hz=fcfg.sample_rate_hz, expected_sha256=src_sha
        )
        start_sample = int(round(float(entry["window_start_s"]) * fcfg.sample_rate_hz))
        end_sample = start_sample + win_samples
        if start_sample < 0 or end_sample > wave.size:
            raise ValueError(f"Window [{start_sample}, {end_sample}] out of bounds for {iid!r} (size={wave.size}).")
        re_spec = extract_features(wave[start_sample:end_sample], fcfg).astype(np.float32, copy=False)[:, :, None]
        re_sha = sha256_bytes(re_spec.tobytes())
        if re_sha != str(entry["row_feature_sha256"]):
            raise ValueError(
                f"Source-audio-to-feature mismatch at row[{i}] ({iid!r}): "
                f"re-extracted={re_sha!r} vs manifest={entry['row_feature_sha256']!r}."
            )
        if not np.array_equal(re_spec, cal_arr[i]):
            raise ValueError(
                f"In-memory calibration array row[{i}] ({iid!r}) differs from re-extracted features."
            )
    return {"source_audio_redecoded_at_export": True, "rows_reverified": len(rows)}


def verify_calibration_provenance(
    calibration_npy: Path,
    calibration_manifest_path: Path,
    *,
    split_assignments_df: Any,
    canonical_audio_df: Any,
    expected_dataset_release_id: str,
    expected_dataset_manifest_sha256: str,
    expected_dataset_schema_version: str,
    expected_preprocessing_fingerprint: str | None = None,
    expected_sample_rate_hz: int | None = None,
    expected_shape_hw: tuple[int, int] | None = None,
    held_out_fold: int | None = None,
    fold_col: str | None = None,
    expected_grouping_overlay_version: str | None = None,
    expected_overlay_manifest_sha256: str | None = None,
    allowed_roles: frozenset[str] = frozenset({"train"}),
    reverify_from_release_root: Path | None = None,
    reverify_pp_cfg: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fail-closed provenance, row-alignment, and anti-leakage verification for INT8 calibration artifacts.

    Defaults strictly to `allowed_roles=frozenset({"train"})` and requires `formal_use_status == "permitted"`.
    Never allows `locked_test` or `excluded`. Reads the `.npy` bytes ONCE into memory to eliminate TOCTOU
    races between SHA-256 checking and loading, and verifies per-row feature SHA-256 hashes, ordering,
    duplicate-row absence, authoritative split roles/folds (`fold_col`), and authoritative canonical audio
    sample rate, status (`"ok"`), and SHA-256.
    """
    forbidden_roles = {"locked_test", "excluded"}
    if not allowed_roles or (set(allowed_roles) & forbidden_roles):
        raise ValueError(
            f"allowed_roles must be non-empty and never include locked_test/excluded: {sorted(allowed_roles)}"
        )

    manifest = json.loads(calibration_manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Calibration manifest must be a JSON object.")
    if str(manifest.get("schema_version") or "") != CALIBRATION_MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported calibration manifest schema_version={manifest.get('schema_version')!r}; "
            f"expected {CALIBRATION_MANIFEST_SCHEMA_VERSION!r}."
        )

    # Single-read TOCTOU-safe load & SHA-256 verification.
    raw_bytes = calibration_npy.read_bytes()
    actual_npy_sha = sha256_bytes(raw_bytes)
    rec_npy_sha = str(manifest.get("calibration_npy_sha256") or "").strip()
    if rec_npy_sha != actual_npy_sha:
        raise ValueError(
            f"Calibration .npy SHA-256 mismatch: manifest={rec_npy_sha!r} vs actual={actual_npy_sha!r}."
        )
    try:
        cal_arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Malformed calibration .npy file '{calibration_npy}': {exc}") from exc

    if not isinstance(cal_arr, np.ndarray) or cal_arr.dtype != np.float32:
        raise ValueError(f"Calibration .npy must have dtype float32, got {getattr(cal_arr, 'dtype', None)}.")
    if cal_arr.ndim != 4 or cal_arr.shape[0] < 1 or cal_arr.shape[3] != 1:
        raise ValueError(f"Calibration .npy must have NHWC shape [N>=1, H, W, 1], got {cal_arr.shape}.")
    if expected_shape_hw is not None and (int(cal_arr.shape[1]), int(cal_arr.shape[2])) != (
        int(expected_shape_hw[0]),
        int(expected_shape_hw[1]),
    ):
        raise ValueError(
            f"Calibration .npy spatial shape {(cal_arr.shape[1], cal_arr.shape[2])} != expected {expected_shape_hw}."
        )
    if not np.isfinite(cal_arr).all():
        raise ValueError("Calibration .npy contains NaN or Inf values.")

    if manifest.get("shape") != [int(x) for x in cal_arr.shape]:
        raise ValueError(
            f"Calibration manifest shape={manifest.get('shape')!r} != actual {list(cal_arr.shape)}."
        )
    if int(manifest.get("n_rows", -1)) != int(cal_arr.shape[0]):
        raise ValueError(
            f"Calibration manifest n_rows={manifest.get('n_rows')!r} != actual {cal_arr.shape[0]}."
        )

    for key, expected in (
        ("dataset_release_id", expected_dataset_release_id),
        ("dataset_manifest_sha256", expected_dataset_manifest_sha256),
        ("dataset_schema_version", expected_dataset_schema_version),
    ):
        actual = str(manifest.get(key) or "").strip()
        if actual != str(expected):
            raise ValueError(
                f"Calibration manifest {key} mismatch: manifest={actual!r} vs expected={expected!r}."
            )

    if expected_preprocessing_fingerprint:
        rec_fp = str(manifest.get("preprocessing_fingerprint") or "").strip()
        if rec_fp != str(expected_preprocessing_fingerprint):
            raise ValueError(
                f"Calibration manifest preprocessing_fingerprint mismatch: "
                f"manifest={rec_fp!r} vs checkpoint={expected_preprocessing_fingerprint!r}."
            )

    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != int(cal_arr.shape[0]):
        raise ValueError(
            f"Calibration manifest 'rows' must be a list of length {cal_arr.shape[0]}, "
            f"got {type(rows).__name__} len={len(rows) if isinstance(rows, list) else 'N/A'}."
        )

    if "formal_use_status" not in split_assignments_df.columns:
        raise ValueError("split_assignments_df missing required column 'formal_use_status'.")
    eff_fold_col = fold_col or (
        "overlay_development_fold"
        if "overlay_development_fold" in split_assignments_df.columns
        else "development_fold"
    )
    if eff_fold_col not in split_assignments_df.columns:
        raise ValueError(f"Requested fold_col={eff_fold_col!r} not in split_assignments_df.")
    decl_fold_col = manifest.get("fold_col")
    if expected_grouping_overlay_version is not None and decl_fold_col is None:
        raise ValueError(
            f"Calibration manifest missing required fold_col={eff_fold_col!r} for grouping overlay."
        )
    if decl_fold_col is not None and str(decl_fold_col) != eff_fold_col:
        raise ValueError(
            f"Calibration manifest fold_col={decl_fold_col!r} != expected {eff_fold_col!r}."
        )

    decl_ov_ver = manifest.get("grouping_overlay_version")
    decl_ov_sha = manifest.get("overlay_manifest_sha256")
    if expected_grouping_overlay_version is not None:
        if str(decl_ov_ver or "") != str(expected_grouping_overlay_version):
            raise ValueError(
                f"Calibration manifest grouping_overlay_version={decl_ov_ver!r} "
                f"!= expected {expected_grouping_overlay_version!r}."
            )
    elif decl_ov_ver is not None:
        raise ValueError(
            f"Unexpected grouping_overlay_version={decl_ov_ver!r} in calibration manifest "
            "when no grouping overlay is expected."
        )
    if expected_overlay_manifest_sha256 is not None:
        if str(decl_ov_sha or "") != str(expected_overlay_manifest_sha256):
            raise ValueError(
                f"Calibration manifest overlay_manifest_sha256={decl_ov_sha!r} "
                f"!= expected {expected_overlay_manifest_sha256!r}."
            )
    elif decl_ov_sha is not None:
        raise ValueError(
            f"Unexpected overlay_manifest_sha256={decl_ov_sha!r} in calibration manifest "
            "when no grouping overlay is expected."
        )

    req_can_cols = {"instance_id", "target_sample_rate_hz", "file_sha256", "status"}
    missing_can_cols = sorted(req_can_cols - set(canonical_audio_df.columns))
    if missing_can_cols:
        raise ValueError(f"canonical_audio_df missing required column(s): {missing_can_cols}.")

    # Authoritative split_assignments lookup (never trust manifest roles/status alone).
    sa_lookup: dict[str, tuple[str, int | None, str]] = {}
    for row in split_assignments_df[
        ["instance_id", "split_role", eff_fold_col, "formal_use_status"]
    ].itertuples(index=False):
        iid = str(row.instance_id)
        if iid in sa_lookup:
            raise ValueError(
                f"split_assignments_df contains duplicate/conflicting instance_id={iid!r}."
            )
        role = str(row.split_role)
        fold_val = _normalize_optional_fold(getattr(row, eff_fold_col))
        fstat = str(row.formal_use_status)
        sa_lookup[iid] = (role, fold_val, fstat)

    audio_sha_lookup: dict[str, set[str]] = {}
    for arow in canonical_audio_df[
        ["instance_id", "target_sample_rate_hz", "file_sha256", "status"]
    ].itertuples(index=False):
        if expected_sample_rate_hz is not None and int(arow.target_sample_rate_hz) != int(expected_sample_rate_hz):
            continue
        if str(arow.status or "").strip().lower() != "ok":
            continue
        iid = str(arow.instance_id)
        fsha = str(arow.file_sha256 or "").strip()
        if fsha:
            audio_sha_lookup.setdefault(iid, set()).add(fsha)

    seen_ids: set[str] = set()
    seen_feat_hashes: set[str] = set()
    seen_roles: set[str] = set()
    seen_folds: set[int] = set()
    for i, entry in enumerate(rows):
        if not isinstance(entry, dict):
            raise ValueError(f"Calibration manifest rows[{i}] must be a dict.")
        raw_ridx = entry.get("row_index")
        if isinstance(raw_ridx, bool) or not isinstance(raw_ridx, int) or raw_ridx != i:
            raise ValueError(
                f"Calibration row ordering mismatch at index {i}: row_index={raw_ridx!r}."
            )
        iid = str(entry.get("instance_id") or "").strip()
        if not iid:
            raise ValueError(f"Calibration manifest rows[{i}] has empty instance_id.")
        if iid in seen_ids:
            raise ValueError(f"Calibration manifest contains duplicate instance_id={iid!r}.")
        seen_ids.add(iid)

        if iid not in sa_lookup:
            raise ValueError(f"Calibration instance_id={iid!r} not found in split_assignments.parquet.")
        auth_role, auth_fold, auth_fstat = sa_lookup[iid]
        if auth_role in forbidden_roles:
            raise ValueError(
                f"Calibration contamination BLOCKED: instance_id={iid!r} has forbidden split_role={auth_role!r}."
            )
        if auth_role not in allowed_roles:
            raise ValueError(
                f"Calibration instance_id={iid!r} has disallowed split_role={auth_role!r} "
                f"(allowed={sorted(allowed_roles)})."
            )
        if auth_fstat != "permitted":
            raise ValueError(
                f"Calibration instance_id={iid!r} has disallowed formal_use_status={auth_fstat!r} "
                "(expected 'permitted')."
            )
        decl_role = str(entry.get("split_role") or "").strip()
        if decl_role != auth_role:
            raise ValueError(
                f"Calibration manifest role forgery/mismatch for {iid!r}: "
                f"manifest={decl_role!r} vs split_assignments={auth_role!r}."
            )
        decl_fold = _normalize_optional_fold(entry.get("development_fold"))
        if decl_fold != auth_fold:
            raise ValueError(
                f"Calibration manifest fold mismatch for {iid!r}: "
                f"manifest={decl_fold!r} vs split_assignments={auth_fold!r}."
            )
        if (held_out_fold is not None or eff_fold_col == "overlay_development_fold") and auth_fold is None:
            raise ValueError(
                f"Calibration instance_id={iid!r} has null {eff_fold_col!r}; "
                "cannot verify held-out-fold exclusion or overlay coverage."
            )
        if held_out_fold is not None and auth_fold is not None and int(auth_fold) == int(held_out_fold):
            raise ValueError(
                f"Calibration leakage BLOCKED: instance_id={iid!r} belongs to held_out_fold={held_out_fold}."
            )

        actual_row_sha = sha256_bytes(cal_arr[i].tobytes())
        rec_row_sha = str(entry.get("row_feature_sha256") or "").strip()
        if rec_row_sha != actual_row_sha:
            raise ValueError(
                f"Calibration row[{i}] feature hash mismatch for {iid!r}: "
                f"manifest={rec_row_sha!r} vs actual={actual_row_sha!r}."
            )
        if actual_row_sha in seen_feat_hashes:
            raise ValueError(f"Calibration .npy contains duplicate feature row at index {i} ({iid!r}).")
        seen_feat_hashes.add(actual_row_sha)

        src_sha = str(entry.get("source_audio_sha256") or "").strip()
        if not src_sha:
            raise ValueError(f"Calibration manifest rows[{i}] ({iid!r}) missing source_audio_sha256.")
        valid_shas = audio_sha_lookup.get(iid, set())
        if src_sha not in valid_shas:
            raise ValueError(
                f"Calibration source_audio_sha256 mismatch for {iid!r}: "
                f"manifest={src_sha!r} not in valid status='ok' canonical_audio_manifest entries."
            )

        seen_roles.add(auth_role)
        if auth_fold is not None:
            seen_folds.add(auth_fold)

    redecoded = False
    if reverify_from_release_root is not None:
        if reverify_pp_cfg is None:
            raise ValueError("reverify_pp_cfg is required when reverify_from_release_root is set.")
        reverify_calibration_features_from_release(
            reverify_from_release_root,
            cal_arr,
            manifest,
            reverify_pp_cfg,
            canonical_audio_df=canonical_audio_df,
        )
        redecoded = True

    prov = {
        "verified": True,
        "schema_version": CALIBRATION_MANIFEST_SCHEMA_VERSION,
        "calibration_npy_sha256": actual_npy_sha,
        "calibration_manifest_sha256": sha256_file(calibration_manifest_path),
        "n_rows": int(cal_arr.shape[0]),
        "n_instance_ids": len(seen_ids),
        "row_hashes_verified": True,
        "formal_use_status_verified": "permitted",
        "fold_col": eff_fold_col,
        "grouping_overlay_version": expected_grouping_overlay_version,
        "overlay_manifest_sha256": expected_overlay_manifest_sha256,
        "source_audio_manifest_checked": True,
        "source_audio_redecoded_at_export": redecoded,
        "roles_verified": sorted(seen_roles),
        "folds_verified": sorted(seen_folds),
        "held_out_fold_excluded": held_out_fold,
        "locked_test_instances": 0,
    }
    return cal_arr, prov


def emit_c_model_files(
    tflite_path: Path,
    fw_main_dir: Path,
    symbol_prefix: str = "g_dscnn_int8_model",
    header_comment: str = "Auto-generated full-INT8 DS-CNN flatbuffer for TFLite Micro.",
) -> dict[str, Any]:
    if not _C_IDENT_RE.match(symbol_prefix):
        raise ValueError(f"Invalid C symbol_prefix={symbol_prefix!r}; must match {_C_IDENT_RE.pattern}.")
    fw_main_dir.mkdir(parents=True, exist_ok=True)
    data = tflite_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    hdr = f"""#pragma once
#include <cstddef>
#include <cstdint>

// Auto-generated from {tflite_path.name} (SHA-256: {digest})
// {header_comment}
extern const unsigned char {symbol_prefix}_data[];
extern const std::size_t {symbol_prefix}_data_len;
"""
    hex_lines = []
    for i in range(0, len(data), 12):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 12])
        hex_lines.append(f"    {chunk},")
    src = f"""#include "model_data.h"

alignas(16) const unsigned char {symbol_prefix}_data[] = {{
{chr(10).join(hex_lines)}
}};
const std::size_t {symbol_prefix}_data_len = {len(data)};
"""
    hdr_path = fw_main_dir / "model_data.h"
    src_path = fw_main_dir / "model_data.cc"
    hdr_path.write_text(hdr, encoding="utf8")
    src_path.write_text(src, encoding="utf8")
    return {
        "dir": str(fw_main_dir),
        "header_path": str(hdr_path),
        "header_sha256": sha256_file(hdr_path),
        "source_path": str(src_path),
        "source_sha256": sha256_file(src_path),
        "symbol_prefix": symbol_prefix,
        "byte_len": len(data),
    }


def export_dscnn_full_int8_tflite(
    pt_model: Any,
    *,
    n_mels: int,
    n_frames: int,
    calibration_data_nhwc: np.ndarray,
    eval_data_nhwc: np.ndarray,
    output_dir: Path,
    num_targets: int = 3,
    tolerances: dict[str, float] | None = None,
    fp32_filename: str = "dscnn_single_window_fp32.tflite",
    int8_filename: str = "dscnn_single_window_full_int8.tflite",
    emit_c_dir: Path | None = None,
    c_header_comment: str = "Auto-generated full-INT8 DS-CNN flatbuffer for TFLite Micro.",
) -> dict[str, Any]:
    """Export a single-window DS-CNN to FP32 + audited full-INT8 TFLite with parity verification."""
    import tensorflow as tf
    import torch

    cal = np.asarray(calibration_data_nhwc, dtype=np.float32)
    ev = np.asarray(eval_data_nhwc, dtype=np.float32)
    expected_tail = (int(n_mels), int(n_frames), 1)
    if cal.ndim != 4 or cal.shape[0] < 1 or tuple(cal.shape[1:]) != expected_tail:
        raise ValueError(
            f"calibration_data_nhwc must have shape [N>=1, {n_mels}, {n_frames}, 1], got {cal.shape}."
        )
    if ev.ndim != 4 or ev.shape[0] < 1 or tuple(ev.shape[1:]) != expected_tail:
        raise ValueError(
            f"eval_data_nhwc must have shape [N>=1, {n_mels}, {n_frames}, 1], got {ev.shape}."
        )
    if not np.isfinite(cal).all() or not np.isfinite(ev).all():
        raise ValueError("calibration_data_nhwc and eval_data_nhwc must contain only finite values.")

    tol = dict(DEFAULT_PARITY_TOLERANCES if tolerances is None else tolerances)
    pt_model.eval()
    x_nchw = np.transpose(ev, (0, 3, 1, 2))
    with torch.no_grad():
        pt_logits = pt_model.forward_window_logits(torch.from_numpy(x_nchw)).squeeze(1).numpy()

    k_model = build_equivalent_keras_dscnn(pt_model, n_mels, n_frames, num_targets=num_targets)
    output_dir.mkdir(parents=True, exist_ok=True)

    conv_fp32 = tf.lite.TFLiteConverter.from_keras_model(k_model)
    fp32_path = output_dir / fp32_filename
    fp32_path.write_bytes(conv_fp32.convert())
    fp32_audit = audit_tflite_model(fp32_path, require_full_int8=False)

    def rep_dataset():
        for i in range(cal.shape[0]):
            yield [cal[i : i + 1]]

    conv_int8 = tf.lite.TFLiteConverter.from_keras_model(k_model)
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = rep_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.int8
    conv_int8.inference_output_type = tf.int8
    int8_path = output_dir / int8_filename
    int8_path.write_bytes(conv_int8.convert())
    int8_audit = audit_tflite_model(int8_path, require_full_int8=True)

    tf_fp32_logits = run_tflite(fp32_path, ev)
    tf_int8_logits = run_tflite(int8_path, ev)
    p_pt_vs_fp32 = parity_metrics(pt_logits, tf_fp32_logits)
    p_fp32_vs_int8 = parity_metrics(tf_fp32_logits, tf_int8_logits)

    if p_pt_vs_fp32["max_abs_diff"] > float(tol["pytorch_fp32_vs_tflite_fp32_max_abs_diff"]):
        raise ValueError(f"PyTorch FP32 vs TFLite FP32 max_abs_diff failed: {p_pt_vs_fp32}")
    if p_pt_vs_fp32["corr"] < float(tol["pytorch_fp32_vs_tflite_fp32_min_corr"]):
        raise ValueError(f"PyTorch FP32 vs TFLite FP32 corr failed: {p_pt_vs_fp32}")
    if p_fp32_vs_int8["max_abs_diff"] > float(tol["tflite_fp32_vs_tflite_int8_max_abs_diff"]):
        raise ValueError(f"TFLite FP32 vs TFLite INT8 max_abs_diff failed: {p_fp32_vs_int8}")
    if p_fp32_vs_int8["mean_abs_diff"] > float(tol["tflite_fp32_vs_tflite_int8_mean_abs_diff"]):
        raise ValueError(f"TFLite FP32 vs TFLite INT8 mean_abs_diff failed: {p_fp32_vs_int8}")
    if p_fp32_vs_int8["corr"] < float(tol["tflite_fp32_vs_tflite_int8_min_corr"]):
        raise ValueError(f"TFLite FP32 vs TFLite INT8 corr failed: {p_fp32_vs_int8}")

    c_files: dict[str, Any] | None = None
    if emit_c_dir is not None:
        c_files = emit_c_model_files(int8_path, emit_c_dir, header_comment=c_header_comment)

    return {
        "fp32_tflite": fp32_audit,
        "int8_tflite": int8_audit,
        "c_model_files": c_files,
        "parity": {
            "tolerances": tol,
            "pytorch_fp32_vs_tflite_fp32": p_pt_vs_fp32,
            "tflite_fp32_vs_tflite_int8": p_fp32_vs_int8,
        },
    }
