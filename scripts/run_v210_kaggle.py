"""BioCASE v2.10 Staged Kaggle Runner: Ablations (A), Pretrained MobileNetV2 Screening (B), 3-Seed QAT + TFLM (C).

Strict governance & protocol invariants:
  - Overlay v2.1.0 SHA-256 verified against add8588d1142503e429c7b22db07e481b9da0a711c5596b10eaede42e7f0c7d8.
  - Zero locked_test access; zero ESC-50 eval folds [4, 5] used in training, augmentation, calibration, or selection.
  - Zero KD, zero frozen teacher, zero BirdNET/Perch/BirdSet checkpoints (ImageNet weights only for MobileNetV2).
  - Multi-label masking strictly preserved: unknown targets (mask == 0) never become negatives.
  - Genuine n_mels (64 or 128) mel filterbanks extracted directly via librosa.
  - Inner recordist-group-disjoint validation split used for checkpoint/config selection; never the scored outer fold.
  - Canonical INT8 runtime in Stage C: pinned TFLite Micro 0afb6241. Strict 1-LSB parity gate preserved.
  - hardware_decision.owner_approved remains false.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from biocase_v210.mobilenetv2_keras import (
    build_mobilenetv2_keras,
    copy_fp32_weights_to_qat_mobilenetv2,
    estimate_mobilenetv2_macs_and_params,
    export_mobilenetv2_qat_to_int8_tflite,
    load_imagenet_weights_into_mobilenetv2_fp32,
)
from biocase_v210.training_v210 import (
    augment_waveform_v210,
    build_mel_windows_v210,
    compute_group_bootstrap_with_quelea,
    extract_mel_3ch_genuine,
    make_grouped_inner_val_split,
    pool_window_logits_numpy_v210,
    pool_window_logits_tf_v210,
)
from biocase_v290 import (
    compute_lsb_parity_stats,
    compute_v290_masked_nested_metrics,
    evaluate_parity_gate,
    paired_group_bootstrap,
)
from biocase_v290.biocasenet_keras import (
    build_biocasenet_keras,
    copy_fp32_weights_to_qat_biocasenet,
    estimate_biocasenet_macs_and_params,
    export_biocasenet_qat_to_int8_tflite,
)
from biocase_v290.core import EXPECTED_OVERLAY_V210_SHA256, TARGETS_V290

AUTH_PATH = REPO_ROOT / "configs/training/v2_9_0/authorization.yaml"
TFLM_BUILD_DIR = Path("/tmp/biocase_tflm_build_v210")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_authorization(auth_path: Path = AUTH_PATH) -> dict[str, Any]:
    auth = yaml.safe_load(auth_path.read_text(encoding="utf8"))
    if auth.get("hard_rules", {}).get("locked_test_access_authorized") is not False:
        raise PermissionError("locked_test access must remain false.")
    if auth.get("hardware_decision", {}).get("owner_approved") is not False:
        raise ValueError("hardware_decision.owner_approved must remain false.")
    if auth.get("hard_rules", {}).get("grouping_overlay_v210_sha256") != EXPECTED_OVERLAY_V210_SHA256:
        raise ValueError("Unexpected overlay v2.1.0 SHA-256.")
    return auth


def _load_waves_32k(rel_root: Path, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    import soundfile as sf

    t0 = time.perf_counter()
    waves: dict[str, np.ndarray] = {}
    for rec in records:
        p = rel_root / rec["canonical_32k_path"]
        wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if sr != 32000:
            raise ValueError(f"Expected 32 kHz for {rec['instance_id']}, got {sr}")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        waves[str(rec["instance_id"])] = wav.astype(np.float32)
    print(f"Loaded {len(waves)} 32 kHz waveforms in {time.perf_counter() - t0:.1f}s.", flush=True)
    return waves


def _cache_specs_genuine(
    waves: dict[str, np.ndarray],
    records: list[dict[str, Any]],
    *,
    n_mels: int,
    max_windows: int,
    strategy: str = "uniform",
) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    cache: dict[str, np.ndarray] = {}
    for rec in records:
        iid = str(rec["instance_id"])
        cache[iid] = build_mel_windows_v210(
            waves[iid], sr=32000, n_mels=n_mels, win_s=3.0, max_windows=max_windows, strategy=strategy
        )
    print(f"Cached genuine {n_mels}-mel NHWC spectrograms ({len(cache)} recs, max_w={max_windows}, {strategy}) in {time.perf_counter()-t0:.1f}s.", flush=True)
    return cache


def _spec_augment_nhwc(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = x.copy()
    _, h, w, _ = out.shape
    for i in range(out.shape[0]):
        if rng.random() < 0.5:
            fh = int(rng.integers(1, max(2, h // 8)))
            f0 = int(rng.integers(0, max(1, h - fh)))
            out[i, f0 : f0 + fh, :, :] = 0.0
        if rng.random() < 0.5:
            tw = int(rng.integers(1, max(2, w // 8)))
            t0 = int(rng.integers(0, max(1, w - tw)))
            out[i, :, t0 : t0 + tw, :] = 0.0
    return out


def _mixup_nhwc_masked(
    x: np.ndarray,
    y: np.ndarray,
    m: np.ndarray,
    rng: np.random.Generator,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    perm = rng.permutation(x.shape[0])
    x_mix = (lam * x + (1.0 - lam) * x[perm]).astype(np.float32)
    m_a = m > 0.0
    m_b = m[perm] > 0.0
    pos_a = m_a & (y >= 0.5)
    pos_b = m_b & (y[perm] >= 0.5)
    neg_a = m_a & (y < 0.5)
    neg_b = m_b & (y[perm] < 0.5)
    is_pos = pos_a | pos_b
    is_neg = neg_a & neg_b
    return x_mix, is_pos.astype(np.float32), (is_pos | is_neg).astype(np.float32)


def _masked_focal_bce_tf(tf: Any, logits: Any, y_true: Any, mask: Any, pos_weight: Any, gamma: float = 1.5) -> Any:
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=logits)
    probs = tf.sigmoid(logits)
    pt = y_true * probs + (1.0 - y_true) * (1.0 - probs)
    focal = tf.pow(tf.clip_by_value(1.0 - pt, 0.0, 1.0), gamma)
    w = y_true * pos_weight + (1.0 - y_true)
    el = bce * focal * w * mask
    return tf.reduce_sum(el) / tf.maximum(tf.reduce_sum(mask), 1.0)


def _select_stratified_cal_nhwc(
    tr_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    max_samples: int = 240,
    seed: int = 202604,
) -> list[np.ndarray]:
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(tr_recs))
    samples: list[np.ndarray] = []
    for idx in order:
        rec = tr_recs[int(idx)]
        arr = specs[str(rec["instance_id"])]
        wi = int(rng.integers(0, arr.shape[0]))
        samples.append(arr[wi : wi + 1].astype(np.float32))
        if len(samples) >= max_samples:
            break
    return samples


def _eval_records_fp32(
    model: Any,
    recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    pooling_mode: str = "mean",
) -> np.ndarray:
    probs = np.zeros((len(recs), len(TARGETS_V290)), dtype=np.float32)
    for i, r in enumerate(recs):
        arr = specs[str(r["instance_id"])]
        wl = model(arr, training=False).numpy()
        pooled = pool_window_logits_numpy_v210(wl, mode=pooling_mode)
        probs[i] = 1.0 / (1.0 + np.exp(-np.clip(pooled, -30, 30)))
    return probs


class _KerasEMA:
    def __init__(self, model: Any, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow = [w.numpy().copy() for w in model.weights]

    def update(self, model: Any) -> None:
        d = self.decay
        for i, w in enumerate(model.weights):
            arr = w.numpy()
            if np.issubdtype(arr.dtype, np.floating):
                self.shadow[i] = d * self.shadow[i] + (1.0 - d) * arr
            else:
                self.shadow[i] = arr.copy()

    def apply_to(self, model: Any) -> None:
        for w, s in zip(model.weights, self.shadow):
            w.assign(s)

    def snapshot(self) -> list[np.ndarray]:
        return [s.copy() for s in self.shadow]

    def restore(self, model: Any, snap: list[np.ndarray]) -> None:
        for w, s in zip(model.weights, snap):
            w.assign(s)


def _train_model_v210(
    model: Any,
    tr_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    *,
    input_shape: tuple[int, int, int],
    n_mels: int,
    waves: dict[str, np.ndarray] | None = None,
    esc_train_bg_waves: list[np.ndarray] | None = None,
    inner_val_recs: list[dict[str, Any]] | None = None,
    epochs: int = 40,
    lr: float = 9e-4,
    batch_size: int = 20,
    seed: int = 202604,
    ema_decay: float = 0.995,
    mixup_prob: float = 0.4,
    pos_weight_cap: float = 2.0,
    quelea_oversample: int = 1,
    focal_gamma: float = 1.5,
    windows_per_rec: int = 1,
    mil_bag_k: int = 0,
    mil_pooling: str = "mean_max",
    use_waveform_aug: bool = False,
    waveform_aug_prob: float = 0.5,
    eval_pooling: str = "mean",
    eval_every: int = 10,
) -> dict[str, Any]:
    import tensorflow as tf
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(int(seed))
    tf.keras.utils.set_random_seed(int(seed))

    # Build epoch sampling pool (optional Quelea positive oversampling strictly inside train fold)
    qi = TARGETS_V290.index("red_billed_quelea")
    base_indices = list(range(len(tr_recs)))
    if quelea_oversample > 1:
        q_pos_idx = [
            i for i, r in enumerate(tr_recs)
            if r["eval_mask"][qi] > 0.0 and r["y"][qi] >= 0.5
        ]
        for _ in range(int(quelea_oversample) - 1):
            base_indices.extend(q_pos_idx)
    base_indices_arr = np.array(base_indices, dtype=int)

    ys_tr = np.stack([tr_recs[i]["y"] for i in base_indices], axis=0)
    ms_tr = np.stack([tr_recs[i]["eval_mask"] for i in base_indices], axis=0)
    pw_vals = [
        min(
            float(pos_weight_cap),
            max(
                1.0,
                float(((1.0 - ys_tr[:, c]) * ms_tr[:, c]).sum())
                / max(1.0, float((ys_tr[:, c] * ms_tr[:, c]).sum())),
            ),
        )
        for c in range(len(TARGETS_V290))
    ]
    pw_t = tf.constant(pw_vals, dtype=tf.float32)

    steps_per_ep = max(1, (len(base_indices_arr) + batch_size - 1) // batch_size)
    total_steps = max(1, epochs * steps_per_ep)
    sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=float(lr), decay_steps=total_steps, alpha=0.05
    )
    opt = tf.keras.optimizers.AdamW(learning_rate=sched, weight_decay=1e-4)

    _ = model(tf.zeros((1, *input_shape), dtype=tf.float32), training=False)
    ema = _KerasEMA(model, decay=ema_decay)

    @tf.function
    def _step_single(xb: tf.Tensor, yb: tf.Tensor, mb: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            logits = model(xb, training=True)
            loss = _masked_focal_bce_tf(tf, logits, yb, mb, pw_t, gamma=focal_gamma)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 2.0)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def _step_mil(xb_flat: tf.Tensor, b_size: tf.Tensor, k_win: tf.Tensor, yb: tf.Tensor, mb: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            w_logits = model(xb_flat, training=True)
            w_logits = tf.reshape(w_logits, [b_size, k_win, len(TARGETS_V290)])
            bag_logits = pool_window_logits_tf_v210(tf, w_logits, mode=mil_pooling)
            loss = _masked_focal_bce_tf(tf, bag_logits, yb, mb, pw_t, gamma=focal_gamma)
        grads = tape.gradient(loss, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 2.0)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    def _sample_window_nhwc(rec: dict[str, Any]) -> np.ndarray:
        iid = str(rec["instance_id"])
        if use_waveform_aug and waves is not None and rng.random() < waveform_aug_prob:
            w = waves[iid]
            win_len = 32000 * 3
            if len(w) > win_len:
                s0 = int(rng.integers(0, len(w) - win_len + 1))
                seg = w[s0 : s0 + win_len]
            else:
                seg = w
            seg_aug = augment_waveform_v210(
                seg, rng, bg_waves=esc_train_bg_waves, bg_prob=0.6, noise_prob=0.35, shift_prob=0.5
            )
            return extract_mel_3ch_genuine(seg_aug, sr=32000, n_mels=n_mels, win_s=3.0)[None, ...]
        arr = specs[iid]
        wi = int(rng.integers(0, arr.shape[0]))
        return arr[wi : wi + 1]

    t0 = time.perf_counter()
    best_inner_ap = -1.0
    best_inner_ep = epochs
    best_snap: list[np.ndarray] | None = None
    inner_history: list[dict[str, Any]] = []

    use_mil = mil_bag_k >= 2
    for ep in range(1, int(epochs) + 1):
        order = rng.permutation(base_indices_arr)
        for start in range(0, len(order), batch_size):
            bi = order[start : start + batch_size]
            if use_mil:
                xs_all, yb, mb = [], [], []
                for idx in bi:
                    rec = tr_recs[int(idx)]
                    for _ in range(int(mil_bag_k)):
                        xs_all.append(_sample_window_nhwc(rec))
                    yb.append(rec["y"])
                    mb.append(rec["eval_mask"])
                x_np = _spec_augment_nhwc(np.concatenate(xs_all, axis=0), rng)
                y_np = np.stack(yb, axis=0).astype(np.float32)
                m_np = np.stack(mb, axis=0).astype(np.float32)
                _ = _step_mil(
                    tf.constant(x_np, dtype=tf.float32),
                    tf.constant(len(bi), dtype=tf.int32),
                    tf.constant(int(mil_bag_k), dtype=tf.int32),
                    tf.constant(y_np, dtype=tf.float32),
                    tf.constant(m_np, dtype=tf.float32),
                )
            else:
                xs, yb, mb = [], [], []
                for idx in bi:
                    rec = tr_recs[int(idx)]
                    for _ in range(max(1, int(windows_per_rec))):
                        xs.append(_sample_window_nhwc(rec))
                        yb.append(rec["y"])
                        mb.append(rec["eval_mask"])
                x_np = _spec_augment_nhwc(np.concatenate(xs, axis=0), rng)
                y_np = np.stack(yb, axis=0).astype(np.float32)
                m_np = np.stack(mb, axis=0).astype(np.float32)
                if x_np.shape[0] >= 2 and rng.random() < mixup_prob:
                    lam = float(rng.beta(0.4, 0.4))
                    x_np, y_np, m_np = _mixup_nhwc_masked(x_np, y_np, m_np, rng, lam)
                _ = _step_single(
                    tf.constant(x_np, dtype=tf.float32),
                    tf.constant(y_np, dtype=tf.float32),
                    tf.constant(m_np, dtype=tf.float32),
                )
            ema.update(model)

        if inner_val_recs and (ep % max(1, eval_every) == 0 or ep == epochs):
            cur_w = [w.numpy().copy() for w in model.weights]
            ema.apply_to(model)
            p_iv = _eval_records_fp32(model, inner_val_recs, specs, pooling_mode=eval_pooling)
            y_iv = np.stack([r["y"] for r in inner_val_recs], axis=0)
            m_iv = np.stack([r["eval_mask"] for r in inner_val_recs], axis=0)
            aps = []
            for ci in range(len(TARGETS_V290)):
                v = m_iv[:, ci] > 0.0
                if len(np.unique(y_iv[v, ci])) > 1:
                    aps.append(float(average_precision_score(y_iv[v, ci], p_iv[v, ci])))
            iv_ap = float(np.mean(aps)) if aps else 0.0
            inner_history.append({"epoch": ep, "inner_val_macro_ap": round(iv_ap, 5)})
            if iv_ap > best_inner_ap:
                best_inner_ap = iv_ap
                best_inner_ep = ep
                best_snap = ema.snapshot()
            for w, c in zip(model.weights, cur_w):
                w.assign(c)

    if best_snap is not None:
        ema.restore(model, best_snap)
    else:
        ema.apply_to(model)

    return {
        "train_seconds": round(time.perf_counter() - t0, 1),
        "pos_weights_used": [round(float(v), 3) for v in pw_vals],
        "selected_epoch_inner_val": int(best_inner_ep),
        "best_inner_val_macro_ap": round(float(best_inner_ap), 5) if best_snap is not None else None,
        "inner_val_history": inner_history,
    }


def _ensure_tflm_validator(probe_model: Path, arena_bytes: int = 8 * 1024 * 1024) -> Path:
    validator = TFLM_BUILD_DIR / "tflm_host_validator"
    if validator.is_file():
        return validator
    for tool in ("git", "make", "g++"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"Required tool {tool!r} missing to build pinned TFLite Micro 0afb6241.")
    env = dict(**os.environ, TFLM_BUILD_DIR=str(TFLM_BUILD_DIR))
    proc = subprocess.run(
        ["bash", str(REPO_ROOT / "tools/tflm_host_validator/build_and_run.sh"), str(probe_model), str(arena_bytes)],
        capture_output=True, text=True, check=False, env=env,
    )
    if not validator.is_file():
        raise RuntimeError(
            f"Failed to build pinned TFLM 0afb6241 (rc={proc.returncode}): "
            f"{proc.stderr[-600:] if proc.stderr else proc.stdout[-600:]}"
        )
    return validator


def _eval_fold_canonical_tflm_and_parity(
    validator: Path,
    tfl_path: Path,
    va_recs: list[dict[str, Any]],
    specs: dict[str, np.ndarray],
    *,
    pooling_mode: str = "mean",
    arena_bytes: int = 8 * 1024 * 1024,
    max_workers: int = 4,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    import tensorflow as tf

    it = tf.lite.Interpreter(
        model_path=str(tfl_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    it.allocate_tensors()
    in_d, out_d = it.get_input_details()[0], it.get_output_details()[0]
    in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
    out_s, out_zp = float(out_d["quantization"][0]), int(out_d["quantization"][1])

    jobs: list[tuple[str, int, Path]] = []
    tfl_win_map: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for rec in va_recs:
            iid = str(rec["instance_id"])
            arr = specs[iid]
            for wi in range(arr.shape[0]):
                x_nhwc = arr[wi : wi + 1].astype(np.float32)
                x_q = np.clip(np.round(x_nhwc / in_s) + in_zp, -128, 127).astype(np.int8)
                it.set_tensor(in_d["index"], x_q)
                it.invoke()
                yq_tfl = it.get_tensor(out_d["index"])[0].astype(np.int32)
                yf_tfl = (yq_tfl - out_zp) * out_s
                tfl_win_map[(iid, wi)] = (yq_tfl, yf_tfl)
                bin_p = td_p / f"{iid}_{wi}.bin"
                bin_p.write_bytes(x_q.tobytes())
                jobs.append((iid, wi, bin_p))

        def _invoke_one(job: tuple[str, int, Path]) -> tuple[str, int, dict[str, Any]]:
            iid_, wi_, bin_p_ = job
            proc = subprocess.run(
                [
                    str(validator), "--mode", "mobilenetv3", "--model", str(tfl_path),
                    "--input-bin", str(bin_p_), "--arena-bytes", str(arena_bytes), "--benchmark-runs", "1",
                ],
                capture_output=True, text=True, check=False,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            res = json.loads(lines[-1]) if lines else {"status": "no_json"}
            if proc.returncode != 0 or res.get("status") != "ok":
                raise RuntimeError(f"TFLM invoke failed on {iid_}[{wi_}] (rc={proc.returncode}): {res}")
            return iid_, wi_, res

        tflm_results: dict[tuple[str, int], dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            for iid_, wi_, res_ in ex.map(_invoke_one, jobs):
                tflm_results[(iid_, wi_)] = res_

    tfl_q_all, tflm_q_all = [], []
    host_latencies: list[float] = []
    arena_used = 0
    input_mutated = False
    flips_05 = total_dec = 0
    tflm_bag_probs: dict[str, np.ndarray] = {}
    tflite_bag_probs: dict[str, np.ndarray] = {}

    for rec in va_recs:
        iid = str(rec["instance_id"])
        n_w = int(specs[iid].shape[0])
        tflm_wl, tfl_wl = [], []
        for wi in range(n_w):
            yq_tfl, yf_tfl = tfl_win_map[(iid, wi)]
            res = tflm_results[(iid, wi)]
            yq_tflm = np.asarray(res["outputs_int8"], dtype=np.int32)
            os_m = float(res["output_quant"]["scale"])
            oz_m = int(res["output_quant"]["zero_point"])
            yf_tflm = (yq_tflm - oz_m) * os_m
            tflm_wl.append(yf_tflm)
            tfl_wl.append(yf_tfl)
            tfl_q_all.append(yq_tfl)
            tflm_q_all.append(yq_tflm)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(yf_tfl, -30, 30)))
            p2 = 1.0 / (1.0 + np.exp(-np.clip(yf_tflm, -30, 30)))
            for ci in range(len(TARGETS_V290)):
                total_dec += 1
                if (p1[ci] >= 0.5) != (p2[ci] >= 0.5):
                    flips_05 += 1
            arena_used = int(res["arena_used_bytes"])
            input_mutated = input_mutated or bool(res.get("input_mutated_by_invoke", False))
            host_latencies.append(float(res["host_mean_latency_ms"]))
        pooled_m = pool_window_logits_numpy_v210(np.stack(tflm_wl, axis=0), mode=pooling_mode)
        pooled_t = pool_window_logits_numpy_v210(np.stack(tfl_wl, axis=0), mode=pooling_mode)
        tflm_bag_probs[iid] = (1.0 / (1.0 + np.exp(-np.clip(pooled_m, -30, 30)))).astype(np.float32)
        tflite_bag_probs[iid] = (1.0 / (1.0 + np.exp(-np.clip(pooled_t, -30, 30)))).astype(np.float32)

    stats = compute_lsb_parity_stats(tfl_q_all, tflm_q_all, tolerance_lsb=1)
    gate = evaluate_parity_gate(stats, raise_on_fail=False)
    gate.update({
        "model_file": tfl_path.name,
        "canonical_int8_runtime": "host_linux_x86_64_tflite_micro_0afb6241",
        "physical_esp32_measured": False,
        "arena_used_bytes": arena_used,
        "host_mean_latency_ms": round(float(np.mean(host_latencies)), 2) if host_latencies else None,
        "input_mutated_by_invoke": input_mutated,
        "threshold_05_decision_flips": flips_05,
        "total_species_decisions_checked": total_dec,
    })
    return tflm_bag_probs, tflite_bag_probs, gate


def _run_stage_a(args: argparse.Namespace, records: list[dict[str, Any]], waves: dict[str, np.ndarray], xc_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage A: Controlled single-change training-recipe ablations on BioCASENet 2x2."""
    import tensorflow as tf

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    xc_g = np.array([str(r["overlay_group_id"]) for r in xc_recs])

    specs_6 = _cache_specs_genuine(waves, records, n_mels=128, max_windows=6, strategy="uniform")
    specs_12 = _cache_specs_genuine(waves, records, n_mels=128, max_windows=12, strategy="activity_plus_uniform")
    esc_train_bg_waves = [waves[str(r["instance_id"])] for r in records if bool(r.get("is_esc_train"))]

    arms = [
        {"name": "A0_baseline_40ep_1win_mean", "specs": specs_6, "epochs": 40, "windows_per_rec": 1, "mil_bag_k": 0, "use_waveform_aug": False, "pos_weight_cap": 2.0, "quelea_oversample": 1, "eval_pooling": "mean"},
        {"name": "A1_longer_80ep", "specs": specs_6, "epochs": 80, "windows_per_rec": 1, "mil_bag_k": 0, "use_waveform_aug": False, "pos_weight_cap": 2.0, "quelea_oversample": 1, "eval_pooling": "mean"},
        {"name": "A2_multi_window_12cache_2win", "specs": specs_12, "epochs": 40, "windows_per_rec": 2, "mil_bag_k": 0, "use_waveform_aug": False, "pos_weight_cap": 2.0, "quelea_oversample": 1, "eval_pooling": "mean"},
        {"name": "A3_mil_bag_4win_mean_max", "specs": specs_12, "epochs": 40, "windows_per_rec": 1, "mil_bag_k": 4, "mil_pooling": "mean_max", "use_waveform_aug": False, "pos_weight_cap": 2.0, "quelea_oversample": 1, "eval_pooling": "mean_max"},
        {"name": "A4_waveform_aug_esc_train", "specs": specs_6, "epochs": 40, "windows_per_rec": 1, "mil_bag_k": 0, "use_waveform_aug": True, "pos_weight_cap": 2.0, "quelea_oversample": 1, "eval_pooling": "mean"},
        {"name": "A5_quelea_pw8_os2", "specs": specs_6, "epochs": 40, "windows_per_rec": 1, "mil_bag_k": 0, "use_waveform_aug": False, "pos_weight_cap": 8.0, "quelea_oversample": 2, "eval_pooling": "mean"},
        {"name": "A6_pooling_mean_max_eval", "specs": specs_12, "epochs": 40, "windows_per_rec": 1, "mil_bag_k": 0, "use_waveform_aug": False, "pos_weight_cap": 2.0, "quelea_oversample": 1, "eval_pooling": "mean_max"},
    ]

    seed = int(args.seeds.split(",")[0])
    out: dict[str, Any] = {"stage": "A_biocasenet_2x2_ablations", "seed": seed, "exploratory_model_development": True, "arms": {}}
    shape = (128, 301, 3)

    for arm in arms:
        aname = arm["name"]
        oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
        fold_info: dict[str, Any] = {}
        t_arm = time.perf_counter()
        for fold in range(5):
            full_tr = [
                r for r in records
                if str(r.get("split_role")) not in {"locked_test", "excluded", "unknown", "validation"}
                and ((r["source_cohort"] == "xeno-canto" and int(r["development_fold"]) != fold) or bool(r.get("is_esc_train")))
            ]
            # Use grouped inner val strictly inside training folds (never scored outer fold)
            in_tr, in_va = make_grouped_inner_val_split(full_tr, val_fraction=0.2, seed=seed + fold)
            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            va_recs = [xc_recs[i] for i in va_idx]

            model = build_biocasenet_keras(input_shape=shape, stem_stride=(2, 2), qat_mode=False, name_prefix="bcn2x2")
            t_info = _train_model_v210(
                model, in_tr, arm["specs"],
                input_shape=shape, n_mels=128,
                waves=waves if arm["use_waveform_aug"] else None,
                esc_train_bg_waves=esc_train_bg_waves if arm["use_waveform_aug"] else None,
                inner_val_recs=in_va,
                epochs=arm["epochs"], lr=args.lr, batch_size=args.batch_size,
                seed=seed + fold * 10,
                pos_weight_cap=arm["pos_weight_cap"],
                quelea_oversample=arm["quelea_oversample"],
                windows_per_rec=arm["windows_per_rec"],
                mil_bag_k=arm["mil_bag_k"],
                mil_pooling=arm.get("mil_pooling", "mean_max"),
                use_waveform_aug=arm["use_waveform_aug"],
                eval_pooling=arm["eval_pooling"],
                eval_every=10,
            )
            p_va = _eval_records_fp32(model, va_recs, arm["specs"], pooling_mode=arm["eval_pooling"])
            for k, i in enumerate(va_idx):
                oof[i] = p_va[k]
            fold_info[f"f{fold}"] = t_info
            tf.keras.backend.clear_session()

        metrics = compute_v290_masked_nested_metrics(xc_y, xc_m, oof, xc_f)
        boot = compute_group_bootstrap_with_quelea(xc_y, xc_m, oof, xc_g, n_resamples=1000, seed=seed)
        inner_aps = [v["best_inner_val_macro_ap"] for v in fold_info.values() if v["best_inner_val_macro_ap"] is not None]
        out["arms"][aname] = {
            "elapsed_seconds": round(time.perf_counter() - t_arm, 1),
            "inner_val_macro_ap_mean": round(float(np.mean(inner_aps)), 5) if inner_aps else None,
            "fp32_metrics": metrics,
            "bootstrap": boot,
            "fold_info": fold_info,
        }
        print(
            f"[Stage A | {aname}] inner_AP={out['arms'][aname]['inner_val_macro_ap_mean']} | "
            f"OOF AP={metrics['within_xc_macro_ap']:.5f} F1_n={metrics['within_xc_macro_f1_nested']:.5f} | "
            f"Quelea AP={metrics['per_species']['red_billed_quelea']['ap']:.5f} "
            f"({out['arms'][aname]['elapsed_seconds']}s)",
            flush=True,
        )
        (args.output_dir / "stage_a_summary_partial.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")

    (args.output_dir / "stage_a_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    return out


def _run_stage_b(args: argparse.Namespace, records: list[dict[str, Any]], waves: dict[str, np.ndarray], xc_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage B: Screen all 4 ImageNet-pretrained compact MobileNetV2 configurations."""
    import tensorflow as tf

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    xc_g = np.array([str(r["overlay_group_id"]) for r in xc_recs])

    specs_by_mel: dict[int, dict[str, np.ndarray]] = {
        128: _cache_specs_genuine(waves, records, n_mels=128, max_windows=args.max_windows, strategy="activity_plus_uniform"),
        64: _cache_specs_genuine(waves, records, n_mels=64, max_windows=args.max_windows, strategy="activity_plus_uniform"),
    }
    esc_train_bg_waves = [waves[str(r["instance_id"])] for r in records if bool(r.get("is_esc_train"))]

    configs = [
        {"name": "mnv2_a050_mel128", "alpha": 0.5, "n_mels": 128},
        {"name": "mnv2_a075_mel128", "alpha": 0.75, "n_mels": 128},
        {"name": "mnv2_a050_mel64", "alpha": 0.5, "n_mels": 64},
        {"name": "mnv2_a075_mel64", "alpha": 0.75, "n_mels": 64},
    ]
    seed = int(args.seeds.split(",")[0])
    out: dict[str, Any] = {
        "stage": "B_mobilenetv2_pretrained_screening",
        "seed": seed,
        "exploratory_model_development": True,
        "pretrained_source": "ImageNet_keras_applications_MobileNetV2",
        "bird_audio_pretrained_used": False,
        "emb_dim": args.emb_dim,
        "use_original_1280_head": False,
        "recipe": {
            "epochs": args.fp32_epochs,
            "lr": args.lr,
            "max_windows": args.max_windows,
            "windows_per_rec": args.windows_per_rec,
            "mil_bag_k": args.mil_bag_k,
            "use_waveform_aug": args.use_waveform_aug,
            "pos_weight_cap": args.pos_weight_cap,
            "quelea_oversample": args.quelea_oversample,
            "pooling_mode": args.pooling_mode,
        },
        "models": {},
    }

    for cfg in configs:
        name = cfg["name"]
        alpha = cfg["alpha"]
        n_mels = cfg["n_mels"]
        shape = (n_mels, 301, 3)
        specs = specs_by_mel[n_mels]
        complexity = estimate_mobilenetv2_macs_and_params(
            input_shape=shape, alpha=alpha, emb_dim=args.emb_dim, use_original_1280_head=False
        )
        oof_mean = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
        oof_mm = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
        fold_info: dict[str, Any] = {}
        transfer_info: dict[str, Any] | None = None
        t_m = time.perf_counter()

        for fold in range(5):
            full_tr = [
                r for r in records
                if str(r.get("split_role")) not in {"locked_test", "excluded", "unknown", "validation"}
                and ((r["source_cohort"] == "xeno-canto" and int(r["development_fold"]) != fold) or bool(r.get("is_esc_train")))
            ]
            in_tr, in_va = make_grouped_inner_val_split(full_tr, val_fraction=0.2, seed=seed + fold)
            va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
            va_recs = [xc_recs[i] for i in va_idx]

            model = build_mobilenetv2_keras(
                input_shape=shape, alpha=alpha, emb_dim=args.emb_dim,
                use_original_1280_head=False, qat_mode=False, name_prefix="mnv2",
            )
            tr_chk = load_imagenet_weights_into_mobilenetv2_fp32(
                model, alpha=alpha, input_shape=shape, name_prefix="mnv2", weights="imagenet"
            )
            if not tr_chk["transfer_ok"]:
                raise RuntimeError(f"ImageNet weight transfer failed for {name}: {tr_chk}")
            transfer_info = tr_chk

            t_info = _train_model_v210(
                model, in_tr, specs,
                input_shape=shape, n_mels=n_mels,
                waves=waves if args.use_waveform_aug else None,
                esc_train_bg_waves=esc_train_bg_waves if args.use_waveform_aug else None,
                inner_val_recs=in_va,
                epochs=args.fp32_epochs, lr=args.lr, batch_size=args.batch_size,
                seed=seed + fold * 10,
                pos_weight_cap=args.pos_weight_cap,
                quelea_oversample=args.quelea_oversample,
                windows_per_rec=args.windows_per_rec,
                mil_bag_k=args.mil_bag_k,
                mil_pooling=args.pooling_mode,
                use_waveform_aug=args.use_waveform_aug,
                eval_pooling=args.pooling_mode,
                eval_every=5,
            )
            p_mean = _eval_records_fp32(model, va_recs, specs, pooling_mode="mean")
            p_mm = _eval_records_fp32(model, va_recs, specs, pooling_mode="mean_max")
            for k, i in enumerate(va_idx):
                oof_mean[i] = p_mean[k]
                oof_mm[i] = p_mm[k]
            fold_info[f"f{fold}"] = t_info
            tf.keras.backend.clear_session()

        m_mean = compute_v290_masked_nested_metrics(xc_y, xc_m, oof_mean, xc_f)
        m_mm = compute_v290_masked_nested_metrics(xc_y, xc_m, oof_mm, xc_f)
        boot_mean = compute_group_bootstrap_with_quelea(xc_y, xc_m, oof_mean, xc_g, n_resamples=1000, seed=seed)
        boot_mm = compute_group_bootstrap_with_quelea(xc_y, xc_m, oof_mm, xc_g, n_resamples=1000, seed=seed)
        inner_aps = [v["best_inner_val_macro_ap"] for v in fold_info.values() if v["best_inner_val_macro_ap"] is not None]

        out["models"][name] = {
            "alpha": alpha,
            "n_mels": n_mels,
            "complexity": complexity,
            "imagenet_transfer": transfer_info,
            "elapsed_seconds": round(time.perf_counter() - t_m, 1),
            "inner_val_macro_ap_mean": round(float(np.mean(inner_aps)), 5) if inner_aps else None,
            "fp32_metrics_mean_pool": m_mean,
            "fp32_metrics_mean_max_pool": m_mm,
            "bootstrap_mean_pool": boot_mean,
            "bootstrap_mean_max_pool": boot_mm,
            "fold_info": fold_info,
        }
        print(
            f"[Stage B | {name}] est_wt={complexity['estimated_int8_weights_mb']:.3f}MB "
            f"MMACs={complexity['total_mmacs']} | inner_AP={out['models'][name]['inner_val_macro_ap_mean']} | "
            f"mean AP/F1={m_mean['within_xc_macro_ap']:.5f}/{m_mean['within_xc_macro_f1_nested']:.5f} | "
            f"mean_max AP/F1={m_mm['within_xc_macro_ap']:.5f}/{m_mm['within_xc_macro_f1_nested']:.5f} | "
            f"Quelea(mm)={m_mm['per_species']['red_billed_quelea']['ap']:.5f}",
            flush=True,
        )
        (args.output_dir / "stage_b_summary_partial.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")

    (args.output_dir / "stage_b_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    return out


def _run_stage_c(args: argparse.Namespace, records: list[dict[str, Any]], waves: dict[str, np.ndarray], xc_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Stage C: Full 3-seed, 5-fold native Keras QAT + canonical pinned TFLM 0afb6241 evaluation."""
    import tensorflow as tf

    xc_y = np.stack([r["y"] for r in xc_recs], axis=0)
    xc_m = np.stack([r["eval_mask"] for r in xc_recs], axis=0)
    xc_f = np.array([int(r["development_fold"]) for r in xc_recs], dtype=int)
    xc_g = np.array([str(r["overlay_group_id"]) for r in xc_recs])

    specs_by_mel: dict[int, dict[str, np.ndarray]] = {}
    esc_train_bg_waves = [waves[str(r["instance_id"])] for r in records if bool(r.get("is_esc_train"))]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    cand_names = [c.strip() for c in args.candidates.split(",") if c.strip()]

    cand_map = {
        "mnv2_a050_mel128": (0.5, 128),
        "mnv2_a075_mel128": (0.75, 128),
        "mnv2_a050_mel64": (0.5, 64),
        "mnv2_a075_mel64": (0.75, 64),
    }

    out: dict[str, Any] = {
        "stage": "C_mobilenetv2_3seed_qat_canonical_tflm",
        "canonical_int8_runtime": "pinned_tflite_micro_0afb6241",
        "kd_used": False,
        "frozen_teacher_used": False,
        "locked_test_used": False,
        "hardware_owner_approved": False,
        "overlay_v210_sha256": EXPECTED_OVERLAY_V210_SHA256,
        "seeds": seeds,
        "pooling_mode": args.pooling_mode,
        "emb_dim": args.emb_dim,
        "parity_gate_tolerance_lsb": 1,
        "candidates": {},
    }

    validator: Path | None = None
    for cname in cand_names:
        alpha, n_mels = cand_map[cname]
        if n_mels not in specs_by_mel:
            specs_by_mel[n_mels] = _cache_specs_genuine(waves, records, n_mels=n_mels, max_windows=args.max_windows, strategy="activity_plus_uniform")
        specs = specs_by_mel[n_mels]
        shape = (n_mels, 301, 3)
        complexity = estimate_mobilenetv2_macs_and_params(
            input_shape=shape, alpha=alpha, emb_dim=args.emb_dim, use_original_1280_head=False
        )
        c_dir = args.output_dir / cname
        c_dir.mkdir(parents=True, exist_ok=True)
        c_out: dict[str, Any] = {"alpha": alpha, "n_mels": n_mels, "complexity": complexity, "seeds": {}}

        for seed in seeds:
            s_dir = c_dir / f"s{seed}"
            s_dir.mkdir(parents=True, exist_ok=True)
            fp32_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
            tflm_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
            tflite_oof = np.zeros((len(xc_recs), len(TARGETS_V290)), dtype=np.float32)
            fold_exports: dict[str, Any] = {}
            fold_parity: dict[str, Any] = {}

            for fold in range(5):
                t_fold = time.perf_counter()
                full_tr = [
                    r for r in records
                    if str(r.get("split_role")) not in {"locked_test", "excluded", "unknown", "validation"}
                    and ((r["source_cohort"] == "xeno-canto" and int(r["development_fold"]) != fold) or bool(r.get("is_esc_train")))
                ]
                in_tr, in_va = make_grouped_inner_val_split(full_tr, val_fraction=0.2, seed=seed + fold)
                va_idx = [i for i, r in enumerate(xc_recs) if int(r["development_fold"]) == fold]
                va_recs = [xc_recs[i] for i in va_idx]

                print(f"[{cname} s{seed} f{fold}] Training FP32 ({args.fp32_epochs} ep)...", flush=True)
                fp32 = build_mobilenetv2_keras(
                    input_shape=shape, alpha=alpha, emb_dim=args.emb_dim,
                    use_original_1280_head=False, qat_mode=False, name_prefix="mnv2",
                )
                tr_chk = load_imagenet_weights_into_mobilenetv2_fp32(
                    fp32, alpha=alpha, input_shape=shape, name_prefix="mnv2", weights="imagenet"
                )
                if not tr_chk["transfer_ok"]:
                    raise RuntimeError(f"ImageNet transfer failed: {tr_chk}")
                t_fp = _train_model_v210(
                    fp32, in_tr, specs,
                    input_shape=shape, n_mels=n_mels,
                    waves=waves if args.use_waveform_aug else None,
                    esc_train_bg_waves=esc_train_bg_waves if args.use_waveform_aug else None,
                    inner_val_recs=in_va,
                    epochs=args.fp32_epochs, lr=args.lr, batch_size=args.batch_size,
                    seed=seed + fold * 10,
                    pos_weight_cap=args.pos_weight_cap,
                    quelea_oversample=args.quelea_oversample,
                    windows_per_rec=args.windows_per_rec,
                    mil_bag_k=args.mil_bag_k,
                    mil_pooling=args.pooling_mode,
                    use_waveform_aug=args.use_waveform_aug,
                    eval_pooling=args.pooling_mode,
                    eval_every=5,
                )
                p_fp = _eval_records_fp32(fp32, va_recs, specs, pooling_mode=args.pooling_mode)
                for k, i in enumerate(va_idx):
                    fp32_oof[i] = p_fp[k]

                print(f"[{cname} s{seed} f{fold}] Training native Keras QAT ({args.qat_epochs} ep)...", flush=True)
                qat = build_mobilenetv2_keras(
                    input_shape=shape, alpha=alpha, emb_dim=args.emb_dim,
                    use_original_1280_head=False, qat_mode=True, name_prefix="mnv2",
                )
                _ = qat(tf.zeros((1, *shape), dtype=tf.float32), training=False)
                copy_fp32_weights_to_qat_mobilenetv2(fp32, qat)

                cal_samples = _select_stratified_cal_nhwc(full_tr, specs, max_samples=args.max_cal_samples, seed=seed + fold)
                for cs in cal_samples:
                    _ = qat(cs, training=True)

                t_qat = _train_model_v210(
                    qat, in_tr, specs,
                    input_shape=shape, n_mels=n_mels,
                    waves=waves if args.use_waveform_aug else None,
                    esc_train_bg_waves=esc_train_bg_waves if args.use_waveform_aug else None,
                    inner_val_recs=in_va,
                    epochs=args.qat_epochs, lr=args.qat_lr, batch_size=args.batch_size,
                    seed=seed + fold * 10 + 1000,
                    pos_weight_cap=args.pos_weight_cap,
                    quelea_oversample=args.quelea_oversample,
                    windows_per_rec=args.windows_per_rec,
                    mil_bag_k=args.mil_bag_k,
                    mil_pooling=args.pooling_mode,
                    use_waveform_aug=args.use_waveform_aug,
                    eval_pooling=args.pooling_mode,
                    eval_every=5,
                )

                tfl_bytes, exp_audit = export_mobilenetv2_qat_to_int8_tflite(
                    qat, input_shape=shape, alpha=alpha, emb_dim=args.emb_dim,
                    use_original_1280_head=False, name_prefix="mnv2", representative_samples=cal_samples,
                )
                tfl_path = s_dir / f"model_f{fold}_int8.tflite"
                tfl_path.write_bytes(tfl_bytes)
                exp_audit["train_info_fp32"] = t_fp
                exp_audit["train_info_qat"] = t_qat
                fold_exports[f"f{fold}"] = exp_audit

                if validator is None:
                    print("[TFLM] Building pinned tflite-micro 0afb6241 validator...", flush=True)
                    validator = _ensure_tflm_validator(tfl_path)

                tflm_p, tflite_p, p_res = _eval_fold_canonical_tflm_and_parity(
                    validator, tfl_path, va_recs, specs, pooling_mode=args.pooling_mode, max_workers=args.tflm_workers
                )
                for i in va_idx:
                    iid = str(xc_recs[i]["instance_id"])
                    tflm_oof[i] = tflm_p[iid]
                    tflite_oof[i] = tflite_p[iid]
                fold_parity[f"f{fold}"] = p_res
                print(
                    f"[{cname} s{seed} f{fold}] {time.perf_counter()-t_fold:.1f}s | size={exp_audit['tflite_bytes']}B | "
                    f"arena={p_res['arena_used_bytes']}B | max_lsb={p_res['max_abs_lsb']} | "
                    f"inter={exp_audit['intermediate_scale_audit']['n_survived']}/{exp_audit['intermediate_scale_audit']['n_expected_layers']}",
                    flush=True,
                )
                tf.keras.backend.clear_session()

            fp_m = compute_v290_masked_nested_metrics(xc_y, xc_m, fp32_oof, xc_f)
            tflm_m = compute_v290_masked_nested_metrics(xc_y, xc_m, tflm_oof, xc_f)
            tflite_m = compute_v290_masked_nested_metrics(xc_y, xc_m, tflite_oof, xc_f)
            boot_tflm_vs_fp = paired_group_bootstrap(xc_y, xc_m, fp32_oof, tflm_oof, xc_g, n_resamples=1000, seed=seed)
            boot_q = compute_group_bootstrap_with_quelea(xc_y, xc_m, tflm_oof, xc_g, n_resamples=1000, seed=seed)

            c_out["seeds"][f"s{seed}"] = {
                "fp32_metrics": fp_m,
                "int8_metrics_tflm_canonical": tflm_m,
                "int8_metrics_tflite_diag": tflite_m,
                "bootstrap_tflm_minus_fp32": boot_tflm_vs_fp,
                "bootstrap_with_quelea_tflm": boot_q,
                "fold_exports": fold_exports,
                "fold_tflm_parity": fold_parity,
                "all_folds_parity_passed": all(v.get("gate_passed", False) for v in fold_parity.values()),
                "deployment_blocked_by_parity": not all(v.get("gate_passed", False) for v in fold_parity.values()),
            }
            (args.output_dir / "stage_c_summary_partial.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")

        fp_aps = [c_out["seeds"][f"s{s}"]["fp32_metrics"]["within_xc_macro_ap"] for s in seeds]
        fp_f1s = [c_out["seeds"][f"s{s}"]["fp32_metrics"]["within_xc_macro_f1_nested"] for s in seeds]
        i8_aps = [c_out["seeds"][f"s{s}"]["int8_metrics_tflm_canonical"]["within_xc_macro_ap"] for s in seeds]
        i8_f1s = [c_out["seeds"][f"s{s}"]["int8_metrics_tflm_canonical"]["within_xc_macro_f1_nested"] for s in seeds]
        c_out["aggregate_3seed"] = {
            "fp32_macro_ap_mean": round(float(np.mean(fp_aps)), 5),
            "fp32_macro_ap_std": round(float(np.std(fp_aps)), 5),
            "fp32_macro_f1_nested_mean": round(float(np.mean(fp_f1s)), 5),
            "fp32_macro_f1_nested_std": round(float(np.std(fp_f1s)), 5),
            "int8_macro_ap_mean": round(float(np.mean(i8_aps)), 5),
            "int8_macro_ap_std": round(float(np.std(i8_aps)), 5),
            "int8_macro_f1_nested_mean": round(float(np.mean(i8_f1s)), 5),
            "int8_macro_f1_nested_std": round(float(np.std(i8_f1s)), 5),
            "formal_target_met": (float(np.mean(i8_aps)) >= 0.90 and float(np.mean(i8_f1s)) >= 0.90),
            "all_exports_parity_passed": all(c_out["seeds"][f"s{s}"]["all_folds_parity_passed"] for s in seeds),
            "deployment_blocked_by_parity": not all(c_out["seeds"][f"s{s}"]["all_folds_parity_passed"] for s in seeds),
        }
        out["candidates"][cname] = c_out

    (args.output_dir / "stage_c_summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    return out


def main() -> None:
    from run_v240_student_experiments_kaggle import build_dev_records, discover_release

    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["A", "B", "C"], required=True)
    p.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    p.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/biocase_v210"))
    p.add_argument("--seeds", type=str, default="202604")
    p.add_argument("--candidates", type=str, default="mnv2_a050_mel128,mnv2_a075_mel128")
    p.add_argument("--fp32-epochs", type=int, default=30)
    p.add_argument("--qat-epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--qat-lr", type=float, default=1e-4)
    p.add_argument("--emb-dim", type=int, default=256)
    p.add_argument("--max-windows", type=int, default=12)
    p.add_argument("--windows-per-rec", type=int, default=1)
    p.add_argument("--mil-bag-k", type=int, default=0)
    p.add_argument("--use-waveform-aug", action="store_true")
    p.add_argument("--pos-weight-cap", type=float, default=2.0)
    p.add_argument("--quelea-oversample", type=int, default=1)
    p.add_argument("--pooling-mode", type=str, default="mean_max")
    p.add_argument("--max-cal-samples", type=int, default=240)
    p.add_argument("--tflm-workers", type=int, default=4)
    args = p.parse_args()

    auth = verify_authorization()
    manifest_sha = str(auth["hard_rules"]["dataset_manifest_sha256"])
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rel_root = discover_release(args.input_root, manifest_sha)
    records, _, _ = build_dev_records(rel_root, manifest_sha)
    xc_recs = [r for r in records if r["source_cohort"] == "xeno-canto"]
    waves = _load_waves_32k(rel_root, records)

    if args.stage == "A":
        _run_stage_a(args, records, waves, xc_recs)
    elif args.stage == "B":
        _run_stage_b(args, records, waves, xc_recs)
    else:
        _run_stage_c(args, records, waves, xc_recs)


if __name__ == "__main__":
    main()
