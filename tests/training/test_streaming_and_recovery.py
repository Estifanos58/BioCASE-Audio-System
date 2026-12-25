from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

torch = pytest.importorskip("torch")

from biocase_training.audio.features import FeatureConfig, FingerprintedFeatureCache, extract_features
from biocase_training.models.task_trained.models import build_task_trained_crnn_mil
from biocase_training.training.mil_runner import (
    AugmentationConfig,
    BagTensorSample,
    MILTrainConfig,
    TrainingPausedForTimeBudget,
    _collate_bags,
    _load_lazy_waveform_windows,
    _predict_bags,
    train_single_fold_mil,
)


def _make_sample(
    instance_id: str,
    features: np.ndarray,
    *,
    fold: int = 0,
    group_id: str | None = None,
    y: tuple[float, float, float] = (1.0, 0.0, 0.0),
    raw_windows: np.ndarray | None = None,
    sr: int | None = None,
    fcfg: FeatureConfig | None = None,
    release_root: Path | None = None,
    audio_rel: str | None = None,
    starts: tuple[float, ...] = (),
    ends: tuple[float, ...] = (),
    lazy: bool = False,
) -> BagTensorSample:
    n = features.shape[0]
    return BagTensorSample(
        instance_id=instance_id,
        split_group_id=group_id or f"grp_{instance_id}",
        hard_group_id=group_id or f"grp_{instance_id}",
        session_cluster_id=group_id or f"grp_{instance_id}",
        split_role="train",
        development_fold=fold,
        source_cohort="xeno-canto",
        features=features,
        y=np.array(y, dtype=np.float32),
        mask=np.ones(3, dtype=np.float32),
        weights=np.ones(3, dtype=np.float32),
        decoded_duration_s=float(n * 1.5),
        window_ids=tuple(f"{instance_id}_w{i}" for i in range(n)),
        window_starts_s=starts or tuple(float(i * 1.5) for i in range(n)),
        window_ends_s=ends or tuple(float((i + 1) * 1.5) for i in range(n)),
        raw_windows=raw_windows,
        sample_rate_hz=sr,
        feature_cfg_for_aug=fcfg,
        release_root=release_root,
        audio_relative_path=audio_rel,
        lazy_raw_waveforms=lazy,
    )


def test_feature_cache_reopens_as_readonly_memmap(tmp_path: Path):
    cache = FingerprintedFeatureCache(tmp_path / "cache")
    arr = np.arange(2 * 64 * 10, dtype=np.float32).reshape(2, 64, 10)
    cache.put("inst_1", "a" * 64, "raw_wave", "fp_1", arr, window_signature="sig_1")
    reopened = cache.get("inst_1", "a" * 64, "raw_wave", "fp_1", window_signature="sig_1", mmap_mode="r")
    assert isinstance(reopened, np.memmap)
    assert reopened.flags.writeable is False
    np.testing.assert_array_equal(np.asarray(reopened), arr)


def test_lazy_waveform_loading_matches_eager_augmentation_exactly(tmp_path: Path):
    sr = 32000
    fcfg = FeatureConfig(sample_rate_hz=sr, n_fft=1024, win_length=1024, hop_length=320, n_mels=64)
    rng = np.random.default_rng(123)
    wave = (rng.standard_normal(sr * 5) * 0.1).astype(np.float32)
    rel = "canonical_audio/32k/inst_lazy.wav"
    audio_p = tmp_path / rel
    audio_p.parent.mkdir(parents=True)
    sf.write(str(audio_p), wave, sr, subtype="PCM_16")
    # Reload quantized PCM_16 reference so comparison matches canonical WAV bytes exactly.
    ref_wave, _ = sf.read(str(audio_p), dtype="float32")
    starts = (0.0, 1.5)
    ends = (1.5, 3.0)
    eager_wins = np.stack([ref_wave[int(round(s * sr)) : int(round(e * sr))] for s, e in zip(starts, ends)], axis=0)
    feats = np.stack([extract_features(w, fcfg) for w in eager_wins], axis=0)

    eager = _make_sample("inst_lazy", feats, raw_windows=eager_wins, sr=sr, fcfg=fcfg, starts=starts, ends=ends)
    lazy = _make_sample(
        "inst_lazy", feats, raw_windows=None, sr=sr, fcfg=fcfg,
        release_root=tmp_path, audio_rel=rel, starts=starts, ends=ends, lazy=True,
    )
    loaded = _load_lazy_waveform_windows(lazy)
    assert loaded is not None
    np.testing.assert_array_equal(loaded, eager_wins)

    aug = AugmentationConfig(
        training_only=True,
        gain_db_range=(-6.0, 6.0),
        max_time_shift_ms=250.0,
        spec_augment_enabled=True,
        max_freq_mask=8,
        max_time_mask=16,
        num_freq_masks=1,
        num_time_masks=1,
    )
    col_eager = _collate_bags([eager], apply_spec_aug=True, rng_seed=202604, aug_cfg=aug)
    col_lazy = _collate_bags([lazy], apply_spec_aug=True, rng_seed=202604, aug_cfg=aug)
    np.testing.assert_array_equal(col_lazy["x"].numpy(), col_eager["x"].numpy())


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 64])
def test_chunked_mean_mil_eval_matches_unchunked_logits_exactly(chunk_size: int):
    torch.manual_seed(7)
    model = build_task_trained_crnn_mil(n_mels=64, num_targets=3, base_channels=8, rnn_hidden=16, pooling_mode="mean")
    with torch.no_grad():
        # Amplify classifier scale so per-window logits have wide spread and mean-logit != mean-prob clearly.
        model.mil_head.classifier.weight.mul_(15.0)
        model.mil_head.classifier.bias.copy_(torch.tensor([1.0, -1.0, 0.5]))
    model.eval()
    rng = np.random.default_rng(99)
    feat_a = rng.standard_normal((5, 64, 148)).astype(np.float32)
    feat_a[0] += 5.0  # Make one window strongly distinct so logit-mean != prob-mean.
    samples = [
        _make_sample("a", feat_a),
        _make_sample("b", rng.standard_normal((2, 64, 148)).astype(np.float32)),
        _make_sample("c", rng.standard_normal((7, 64, 148)).astype(np.float32)),
    ]

    # Reference unchunked full-bag forward (window_chunk_size=0 bypasses chunking)
    ref_probs, ref_weights, ref_win_probs = _predict_bags(model, samples, batch_size=2, window_chunk_size=0)
    chk_probs, chk_weights, chk_win_probs = _predict_bags(model, samples, batch_size=2, window_chunk_size=chunk_size)

    np.testing.assert_allclose(chk_probs, ref_probs, rtol=1e-5, atol=1e-5)
    assert len(chk_weights) == len(ref_weights)
    for rw, cw in zip(ref_weights, chk_weights):
        np.testing.assert_allclose(cw, rw, rtol=1e-6, atol=1e-6)
    for rwp, cwp in zip(ref_win_probs, chk_win_probs):
        assert rwp is not None and cwp is not None
        assert cwp.shape == rwp.shape
        np.testing.assert_allclose(cwp, rwp, rtol=1e-5, atol=1e-5)

    # Confirm mean pooling averages LOGITS, not probabilities.
    with torch.no_grad():
        x_a = torch.from_numpy(samples[0].features).unsqueeze(0)
        wl = model.forward_window_logits(x_a).squeeze(0).numpy()
        mean_logit_prob = 1.0 / (1.0 + np.exp(-wl.mean(axis=0)))
        mean_prob = (1.0 / (1.0 + np.exp(-wl))).mean(axis=0)
        np.testing.assert_allclose(chk_probs[0], mean_logit_prob, rtol=1e-5, atol=1e-5)
        assert not np.allclose(chk_probs[0], mean_prob, atol=1e-4)


def test_time_budget_pause_saves_checkpoint_and_resumes_cleanly(tmp_path: Path):
    rng = np.random.default_rng(11)
    tr = [
        _make_sample("p1", rng.standard_normal((2, 64, 148)).astype(np.float32), fold=1, y=(1, 1, 1)),
        _make_sample("n1", rng.standard_normal((2, 64, 148)).astype(np.float32), fold=1, y=(0, 0, 0)),
    ]
    va = [
        _make_sample("p2", rng.standard_normal((2, 64, 148)).astype(np.float32), fold=0, y=(1, 1, 1)),
        _make_sample("n2", rng.standard_normal((2, 64, 148)).astype(np.float32), fold=0, y=(0, 0, 0)),
    ]
    factory = lambda: build_task_trained_crnn_mil(n_mels=64, num_targets=3, base_channels=4, rnn_hidden=8, pooling_mode="mean")
    cfg_pause = MILTrainConfig(
        experiment_id="pause_test",
        model_family="crnn_mil",
        pooling_mode="mean",
        epochs=3,
        batch_size_bags=2,
        seed=202604,
        device="cpu",
        checkpoint_selection_mode="fixed_epoch",
        time_budget_deadline=time.monotonic() - 1.0,  # Trigger pause right after epoch 0 checkpoint!
    )
    out_dir = tmp_path / "run"
    with pytest.raises(TrainingPausedForTimeBudget) as exc_info:
        train_single_fold_mil(tr, va, factory, cfg_pause, out_dir, held_out_fold=0, resume=False)
    assert exc_info.value.epoch == 0
    latest_p = out_dir / "fold_0/checkpoints/latest.json"
    assert latest_p.is_file()
    assert json.loads(latest_p.read_text(encoding="utf8"))["epoch"] == 0

    # Resume with no deadline: finishes epochs 1 and 2 cleanly.
    cfg_resume = MILTrainConfig(
        experiment_id="pause_test",
        model_family="crnn_mil",
        pooling_mode="mean",
        epochs=3,
        batch_size_bags=2,
        seed=202604,
        device="cpu",
        checkpoint_selection_mode="fixed_epoch",
        time_budget_deadline=None,
    )
    res = train_single_fold_mil(tr, va, factory, cfg_resume, out_dir, held_out_fold=0, resume=True)
    assert len(res["history"]) == 3
    assert res["best_epoch"] == 2


def test_streaming_resource_estimator_and_single_gpu_check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import audit_v210_phase4_readiness as audit_mod
    import run_v210_phase4 as runner
    import yaml

    baseline = yaml.safe_load(Path("configs/training/baseline_mil.yaml").read_text(encoding="utf8"))
    plan = [{"instance_id": f"i{k}", "window_count": 16} for k in range(4360)]
    est = audit_mod.estimate_resources(baseline, plan, max_recording_seconds=60.0, eval_window_chunk_size=64)
    assert est["estimation_mode"] == "streaming_mmap_lazy_wave_chunked_mean_eval"
    assert est["peak_ram_bytes_estimate"] < 6 * 1024**3  # Well below 10-30 GiB Kaggle RAM!
    assert est["device_bytes_estimate"] < 2 * 1024**3    # Well below a single 14.56 GiB T4 GPU!
    assert est["train_peak_ram_bytes_estimate"] > 0
    assert est["eval_peak_ram_bytes_estimate"] > 0

    # Must check ONLY gpu[0], never sum two separate T4 GPUs!
    readiness = {
        "environment": {
            "ram_total_bytes": 30 * 1024**3,
            "ram_available_bytes": 28 * 1024**3,
            "output_disk_free_bytes": 19 * 1024**3,
            "cuda_available": True,
            "gpu": [
                {"available_bytes": est["device_bytes_estimate"] - 1},
                {"available_bytes": 14 * 1024**3},
            ],
        },
        "resource_estimate": est,
    }
    with pytest.raises(ValueError, match="CUDA"):
        runner.check_resources(readiness)
    readiness["environment"]["gpu"][0]["available_bytes"] = est["device_bytes_estimate"]
    runner.check_resources(readiness)
