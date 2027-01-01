"""BioCASE v2.10 training-recipe utilities, genuine mel extraction, MIL pooling, and augmentations.

Strict guarantees:
  - Preserves multi-label masking: unknown labels (mask == 0) NEVER become negatives.
  - Genuine `n_mels` mel filterbanks (`n_mels=64` or `128`) — never bin-averaging/reshaping.
  - Deterministic pooling (`mean`, `max`, `mean_max`, `log_mean_exp`) over REAL windows only.
  - Waveform augmentations strictly use training-side ESC-50 folds [1, 2, 3]; eval folds excluded.
  - Grouped recordist-level inner validation split strictly inside training folds (never scored fold).
  - Separate Quelea uncertainty reporting in group-level bootstrap CIs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

VALID_POOLING_MODES_V210: tuple[str, ...] = ("mean", "max", "mean_max", "log_mean_exp")


def pool_window_logits_numpy_v210(
    window_logits: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    mode: str = "mean",
    lme_temperature: float = 1.0,
) -> np.ndarray:
    """Pool [N_w, C] window logits into [C] bag logits over REAL (unpadded) windows only."""
    if mode not in VALID_POOLING_MODES_V210:
        raise ValueError(f"Unsupported pooling mode {mode!r}; allowed={VALID_POOLING_MODES_V210}")
    x = np.asarray(window_logits, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D [N_w, C] array, got shape {x.shape}.")
    if valid_mask is not None:
        m = np.asarray(valid_mask, dtype=bool).reshape(-1)
        if m.shape[0] != x.shape[0]:
            raise ValueError(f"valid_mask length {m.shape[0]} != N_w {x.shape[0]}.")
        if not bool(m.any()):
            raise ValueError("valid_mask must contain at least one real window.")
        x = x[m]
    if mode == "mean":
        return x.mean(axis=0)
    if mode == "max":
        return x.max(axis=0)
    if mode == "mean_max":
        return 0.5 * x.mean(axis=0) + 0.5 * x.max(axis=0)
    tau = max(1e-4, float(lme_temperature))
    scaled = x / tau
    m_max = scaled.max(axis=0, keepdims=True)
    return tau * (m_max.squeeze(0) + np.log(np.mean(np.exp(scaled - m_max), axis=0)))


def pool_window_logits_tf_v210(
    tf: Any,
    window_logits: Any,
    *,
    mode: str = "mean",
    lme_temperature: float = 1.0,
) -> Any:
    """Pool [B, K, C] window logits in TensorFlow into [B, C] bag logits."""
    if mode not in VALID_POOLING_MODES_V210:
        raise ValueError(f"Unsupported pooling mode {mode!r}; allowed={VALID_POOLING_MODES_V210}")
    if mode == "mean":
        return tf.reduce_mean(window_logits, axis=1)
    if mode == "max":
        return tf.reduce_max(window_logits, axis=1)
    if mode == "mean_max":
        return 0.5 * tf.reduce_mean(window_logits, axis=1) + 0.5 * tf.reduce_max(window_logits, axis=1)
    tau = max(1e-4, float(lme_temperature))
    k = tf.cast(tf.shape(window_logits)[1], tf.float32)
    return tau * (tf.reduce_logsumexp(window_logits / tau, axis=1) - tf.math.log(tf.maximum(k, 1.0)))


def extract_mel_3ch_genuine(
    wave: np.ndarray,
    *,
    sr: int = 32000,
    n_mels: int = 128,
    win_s: float = 3.0,
    n_fft: int = 1024,
    hop_length: int = 320,
    fmin: float = 100.0,
    fmax: float = 14000.0,
) -> np.ndarray:
    """Extract a genuine `n_mels`-filter 3-channel log-mel + delta + delta2 spectrogram [n_mels, T, 3] (NHWC).

    NOTE: For `n_mels=64`, this builds a true 64-band mel filterbank directly via librosa —
    never averages or reshapes 128-mel bins.
    """
    import librosa

    target_len = int(round(sr * win_s))
    w = np.asarray(wave, dtype=np.float32)
    if len(w) < target_len:
        reps = int(math.ceil(target_len / max(1, len(w))))
        w = np.tile(w, reps)[:target_len]
    elif len(w) > target_len:
        w = w[:target_len]
    mel = librosa.feature.melspectrogram(
        y=w, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=int(n_mels), fmin=fmin, fmax=fmax
    )
    log_m = librosa.power_to_db(mel + 1e-10, ref=np.max).astype(np.float32)
    log_m = (log_m - log_m.mean()) / (log_m.std() + 1e-6)
    d1 = librosa.feature.delta(log_m, order=1).astype(np.float32)
    d2 = librosa.feature.delta(log_m, order=2).astype(np.float32)
    return np.stack([log_m, d1, d2], axis=-1).astype(np.float32)


def build_mel_windows_v210(
    wave: np.ndarray,
    *,
    sr: int = 32000,
    n_mels: int = 128,
    win_s: float = 3.0,
    max_windows: int = 12,
    strategy: str = "uniform",
) -> np.ndarray:
    """Slice waveform into up to `max_windows` real 3s windows and extract genuine NHWC spectrograms.

    Returns shape `[N_w, n_mels, T, 3]`.
    """
    win_len = int(round(sr * win_s))
    w = np.asarray(wave, dtype=np.float32)
    if len(w) <= win_len:
        return np.expand_dims(extract_mel_3ch_genuine(w, sr=sr, n_mels=n_mels, win_s=win_s), axis=0)
    num_w = min(int(max_windows), max(2, int(math.ceil(len(w) / win_len))))
    if strategy == "uniform":
        starts = np.linspace(0, len(w) - win_len, num=num_w, dtype=int)
    elif strategy == "activity_plus_uniform":
        # Cover uniform grid plus peak-energy non-overlapping candidates
        cand_step = max(win_len // 2, (len(w) - win_len) // max(1, num_w * 3))
        cands = np.arange(0, max(1, len(w) - win_len + 1), cand_step, dtype=int)
        rms = np.array([float(np.sqrt(np.mean(w[s : s + win_len] ** 2) + 1e-12)) for s in cands])
        top_n = max(1, num_w // 2)
        picked: list[int] = []
        for idx in np.argsort(-rms):
            s = int(cands[idx])
            if all(abs(s - p) >= win_len // 2 for p in picked):
                picked.append(s)
            if len(picked) >= top_n:
                break
        uni = list(np.linspace(0, len(w) - win_len, num=num_w, dtype=int))
        for s in uni:
            if len(picked) >= num_w:
                break
            if all(abs(int(s) - p) >= win_len // 3 for p in picked):
                picked.append(int(s))
        starts = np.array(sorted(picked[:num_w]), dtype=int)
    else:
        raise ValueError(f"Unknown window strategy: {strategy!r}")
    return np.stack(
        [extract_mel_3ch_genuine(w[int(s) : int(s) + win_len], sr=sr, n_mels=n_mels, win_s=win_s) for s in starts],
        axis=0,
    ).astype(np.float32)


def augment_waveform_v210(
    wave: np.ndarray,
    rng: np.random.Generator,
    *,
    bg_waves: list[np.ndarray] | None = None,
    bg_prob: float = 0.5,
    snr_db_range: tuple[float, float] = (5.0, 20.0),
    gain_db_range: tuple[float, float] = (-6.0, 6.0),
    noise_prob: float = 0.35,
    shift_prob: float = 0.5,
) -> np.ndarray:
    """Apply training-only waveform augmentations (ESC-50 train background mixing, gain, noise, shift).

    Caller MUST ensure `bg_waves` contains ONLY ESC-50 training folds [1, 2, 3] — never eval folds [4, 5].
    """
    w = np.asarray(wave, dtype=np.float32).copy()
    if w.size == 0:
        return w

    if shift_prob > 0.0 and rng.random() < shift_prob:
        shift = int(rng.integers(0, w.shape[0]))
        w = np.roll(w, shift)

    if bg_waves and bg_prob > 0.0 and rng.random() < bg_prob:
        bg = bg_waves[int(rng.integers(0, len(bg_waves)))]
        if bg.shape[0] < w.shape[0]:
            reps = int(math.ceil(w.shape[0] / max(1, bg.shape[0])))
            bg = np.tile(bg, reps)
        start = int(rng.integers(0, max(1, bg.shape[0] - w.shape[0] + 1)))
        bg_seg = bg[start : start + w.shape[0]].astype(np.float32)
        sig_rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))
        bg_rms = float(np.sqrt(np.mean(bg_seg ** 2) + 1e-12))
        if sig_rms > 1e-6 and bg_rms > 1e-6:
            snr_db = float(rng.uniform(snr_db_range[0], snr_db_range[1]))
            target_bg_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            w = w + bg_seg * (target_bg_rms / bg_rms)

    if noise_prob > 0.0 and rng.random() < noise_prob:
        sig_rms = float(np.sqrt(np.mean(w ** 2) + 1e-12))
        noise_scale = max(1e-4, sig_rms * float(rng.uniform(0.005, 0.04)))
        w = w + rng.normal(0.0, noise_scale, size=w.shape).astype(np.float32)

    if gain_db_range[1] > gain_db_range[0]:
        gain_db = float(rng.uniform(gain_db_range[0], gain_db_range[1]))
        w = w * (10.0 ** (gain_db / 20.0))

    peak = float(np.max(np.abs(w)))
    if peak > 1.0:
        w = w / peak
    return w.astype(np.float32)


def make_grouped_inner_val_split(
    train_records: list[dict[str, Any]],
    *,
    val_fraction: float = 0.2,
    seed: int = 202604,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split training-fold records into recordist-group-disjoint (inner_train, inner_val).

    NEVER uses the outer scored evaluation fold. Ensures zero `overlay_group_id` overlap
    between `inner_train` and `inner_val`.
    """
    rng = np.random.default_rng(int(seed))
    xc_groups = sorted({
        str(r["overlay_group_id"]) for r in train_records if r.get("source_cohort") == "xeno-canto"
    })
    if len(xc_groups) < 2:
        raise ValueError("Need at least 2 XC overlay groups for grouped inner validation.")
    perm = list(xc_groups)
    rng.shuffle(perm)
    n_val = max(1, int(round(len(perm) * float(val_fraction))))
    val_groups = set(perm[:n_val])
    inner_train = [r for r in train_records if str(r["overlay_group_id"]) not in val_groups]
    inner_val = [
        r for r in train_records
        if r.get("source_cohort") == "xeno-canto" and str(r["overlay_group_id"]) in val_groups
    ]
    tr_g = {str(r["overlay_group_id"]) for r in inner_train}
    va_g = {str(r["overlay_group_id"]) for r in inner_val}
    assert not (tr_g & va_g), "Inner train/val overlay_group_id overlap!"
    return inner_train, inner_val


def compute_group_bootstrap_with_quelea(
    y_all: np.ndarray,
    m_all: np.ndarray,
    p_all: np.ndarray,
    groups: np.ndarray,
    targets: tuple[str, ...] = ("red_billed_quelea", "village_weaver", "common_bulbul"),
    *,
    n_resamples: int = 1000,
    seed: int = 202604,
) -> dict[str, Any]:
    """Group-level bootstrap CIs for Macro AP and every species, highlighting Quelea separately."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(int(seed))
    uniq_g = np.array(sorted(set(str(g) for g in groups)))
    g_to_idx: dict[str, np.ndarray] = {}
    g_str = np.array([str(g) for g in groups])
    for g in uniq_g:
        g_to_idx[str(g)] = np.where(g_str == g)[0]

    macro_boots: list[float] = []
    sp_boots: dict[str, list[float]] = {t: [] for t in targets}

    for _ in range(int(n_resamples)):
        sampled_g = rng.choice(uniq_g, size=len(uniq_g), replace=True)
        idx = np.concatenate([g_to_idx[str(g)] for g in sampled_g])
        aps_r: list[float] = []
        for ci, t in enumerate(targets):
            valid = m_all[idx, ci] > 0.0
            yt = y_all[idx, ci][valid]
            yp = p_all[idx, ci][valid]
            if len(np.unique(yt)) < 2:
                continue
            ap = float(average_precision_score(yt, yp))
            sp_boots[t].append(ap)
            aps_r.append(ap)
        if len(aps_r) == len(targets):
            macro_boots.append(float(np.mean(aps_r)))

    def _ci(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"mean": None, "ci95_low": None, "ci95_high": None, "std": None, "n_valid": 0}
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(a.mean()), 5),
            "std": round(float(a.std()), 5),
            "ci95_low": round(float(np.quantile(a, 0.025)), 5),
            "ci95_high": round(float(np.quantile(a, 0.975)), 5),
            "n_valid": int(a.size),
        }

    out = {
        "n_groups": int(len(uniq_g)),
        "n_resamples": int(n_resamples),
        "macro_ap_bootstrap": _ci(macro_boots),
        "per_species_ap_bootstrap": {t: _ci(sp_boots[t]) for t in targets},
    }
    if "red_billed_quelea" in targets:
        qi = targets.index("red_billed_quelea")
        qv = m_all[:, qi] > 0.0
        q_pos = qv & (y_all[:, qi] >= 0.5)
        out["quelea_uncertainty_summary"] = {
            "n_eval": int(qv.sum()),
            "n_pos": int(q_pos.sum()),
            "n_pos_groups": int(len(set(g_str[q_pos]))),
            "ap_bootstrap": _ci(sp_boots["red_billed_quelea"]),
        }
    return out
