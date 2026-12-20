"""Tests for Phase 3 audio/bags/cache, MIL pooling, masked BCE, fold aug pools, models, and checkpoint resume."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from biocase_training.audio.bags import build_recording_bags
from biocase_training.audio.canonical import load_canonical_audio
from biocase_training.audio.features import FeatureConfig, FingerprintedFeatureCache, extract_features
from biocase_training.augmentation.fold_pool import (
    apply_conservative_gain,
    apply_small_time_shift,
    apply_spec_augment,
    build_fold_augmentation_pool,
    mix_with_provenance,
)
from biocase_training.losses.masked_bce import (
    SingleClassFoldError,
    masked_bce_with_logits_numpy,
    masked_bce_with_logits_torch,
    validate_supervised_fold_support,
)
from biocase_training.mil.pooling import (
    VALID_POOLING_MODES,
    attention_concentration_entropy,
    build_torch_mil_head,
    compute_pooling_diagnostics,
    pool_bag_numpy,
)
from biocase_training.models.birdnet.adapter import BirdNETV3Adapter
from biocase_training.models.interfaces import ModelContractError
from biocase_training.models.perch.adapter import PerchV2Adapter
from biocase_training.models.student.models import build_dscnn_student
from biocase_training.models.task_trained.models import build_linear_mean_pool_baseline, build_task_trained_crnn_mil
from biocase_training.registry.run_registry import sha256_file
from biocase_training.training.trainer import deterministic_group_epoch_order, load_torch_checkpoint, save_torch_checkpoint


def test_canonical_audio_bags_and_feature_cache(tmp_path: Path) -> None:
    wav_p = tmp_path / "a.wav"
    sig = (0.1 * np.sin(2 * np.pi * 1000 * np.arange(48000) / 16000)).astype(np.float32)
    sf.write(str(wav_p), sig, 16000, subtype="PCM_16")
    digest = sha256_file(wav_p)
    loaded, sr = load_canonical_audio(tmp_path, "a.wav", expected_sr_hz=16000, expected_sha256=digest)
    assert sr == 16000 and loaded.size == 48000
    with pytest.raises(AssertionError):
        load_canonical_audio(tmp_path, "a.wav", expected_sr_hz=16000, expected_sha256="badhash")

    # Bags: no padding, deterministic fixed-count, short clip skipped
    ewi = pd.DataFrame(
        [
            ("w1", "r1", "g1", "h1", "s1", "train", 0, 1.5, 0.0, 1.5, False, False),
            ("w2", "r1", "g1", "h1", "s1", "train", 0, 1.5, 0.75, 2.25, False, False),
            ("w3", "r1", "g1", "h1", "s1", "train", 0, 1.5, 1.5, 3.0, False, False),
            ("w4", "r2", "g2", "h2", "s2", "train", 0, 1.5, 0.0, 1.5, False, False),  # only 1 window
        ],
        columns=["window_id", "instance_id", "split_group_id", "hard_group_id", "session_cluster_id", "split_role", "development_fold", "window_length_s", "start_s", "end_s", "is_padded", "is_teacher_only_view"],
    )
    bags1, st1 = build_recording_bags(ewi, window_length_s=1.5, fixed_window_count=2, seed=42)
    bags2, _ = build_recording_bags(ewi, window_length_s=1.5, fixed_window_count=2, seed=42)
    assert len(bags1) == 1 and st1["skipped_below_fixed_window_count"] == 1
    assert bags1[0].window_ids == bags2[0].window_ids
    assert bags1[0].is_padded is False

    # Feature cache invalidation on audio/checkpoint/preprocess hash change + distinct log_mel / log_mel_db / ei_mfe
    fcfg = FeatureConfig(feature_type="log_mel", sample_rate_hz=16000, n_fft=512, win_length=512, hop_length=160, n_mels=40, f_max_hz=7500.0)
    spec = extract_features(loaded[:16000], fcfg)
    spec_db = extract_features(loaded[:16000], FeatureConfig(feature_type="log_mel_db", sample_rate_hz=16000, n_fft=512, win_length=512, hop_length=160, n_mels=40, f_max_hz=7500.0))
    spec_ei = extract_features(loaded[:16000], FeatureConfig(feature_type="ei_mfe", sample_rate_hz=16000, n_fft=512, win_length=512, hop_length=160, n_mels=40, f_max_hz=7500.0))
    assert spec.shape[0] == 40
    assert not np.allclose(spec, spec_db)
    assert float(spec_ei.min()) >= 0.0 and float(spec_ei.max()) <= 1.0
    with pytest.raises(ValueError, match="ambiguous 'mfe' alias"):
        extract_features(loaded[:16000], FeatureConfig(feature_type="mfe", sample_rate_hz=16000, n_fft=512, win_length=512, hop_length=160, n_mels=40, f_max_hz=7500.0))
    cache = FingerprintedFeatureCache(tmp_path / "cache")
    cache.put("r1", "ah1", "ch1", fcfg.fingerprint(), spec)
    assert cache.get("r1", "ah1", "ch1", fcfg.fingerprint()) is not None
    assert cache.get("r1", "ah2", "ch1", fcfg.fingerprint()) is None
    assert cache.get("r1", "ah1", "ch2", fcfg.fingerprint()) is None
    assert cache.get("r1", "ah1", "ch1", "other_fp") is None


def test_mil_pooling_and_masked_bce() -> None:
    x = np.array([[0.1, 2.0, -1.0], [1.5, -0.5, 0.2], [0.4, 0.1, 0.8]], dtype=np.float64)
    for mode in VALID_POOLING_MODES:
        out, w = pool_bag_numpy(x, mode=mode, top_k=2, lse_temperature=0.5, attention_weights=np.array([0.0, 2.0, 0.0]))
        assert out.shape == (3,)
        assert w.shape == (3,)
        assert abs(w.sum() - 1.0) < 1e-6

    assert attention_concentration_entropy(np.array([1.0, 0.0, 0.0])) < 0.05
    assert attention_concentration_entropy(np.array([1 / 3, 1 / 3, 1 / 3])) == pytest.approx(1.0, abs=1e-4)
    diag = compute_pooling_diagnostics(np.array([[0.1, 0.2, 0.3], [0.5, 0.6, 0.7], [0.9, 0.8, 0.7]]), np.array([2, 4, 8]), np.array([3.0, 6.0, 12.0]))
    assert diag["corr_score_vs_window_count"] is not None

    # Masked BCE ignores NaN/unknown completely & supports multi-positive bags
    logits = np.array([[2.0, -1.0, 0.5], [-2.0, 1.0, -0.5]])
    y = np.array([[1.0, 1.0, np.nan], [0.0, np.nan, 0.0]])
    m = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    loss_np, info = masked_bce_with_logits_numpy(logits, y, m)
    assert np.isfinite(loss_np) and info["active_entries"] == 4
    torch = pytest.importorskip("torch")
    loss_t = masked_bce_with_logits_torch(
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
        torch.tensor(m, dtype=torch.float32),
    )
    assert float(loss_t.item()) == pytest.approx(loss_np, rel=1e-4)

    with pytest.raises(SingleClassFoldError):
        validate_supervised_fold_support(np.array([[1.0], [1.0]]), np.array([[1.0], [1.0]]), ["q"])


def test_fold_specific_augmentation_and_adapters() -> None:
    sa = pd.DataFrame(
        [
            ("i1", 0, "train", "permitted", "sg1", "hg1", "sc1"),
            ("i2", 1, "train", "permitted", "sg2", "hg2", "sc2"),
            ("i3", 1, "validation", "permitted", "sg3", "hg3", "sc3"),
            ("i4", -1, "locked_test", "permitted", "sg4", "hg4", "sc4"),
        ],
        columns=["instance_id", "development_fold", "split_role", "formal_use_status", "split_group_id", "hard_group_id", "session_cluster_id"],
    )
    pool = pd.DataFrame(
        [
            ("i1", "hg1", "sg1", "train", "permitted", "foreground_target", "red_billed_quelea"),
            ("i2", "hg2", "sg2", "train", "permitted", "background_environment_clean", "non_target"),
            ("i3", "hg3", "sg3", "validation", "permitted", "foreground_target", "red_billed_quelea"),
        ],
        columns=["instance_id", "hard_group_id", "split_group_id", "split_role", "formal_use_status", "pool_role", "target_id"],
    )
    out_df, meta = build_fold_augmentation_pool(pool, sa, held_out_fold=0, allow_validation_role_sources=False)
    assert out_df["instance_id"].tolist() == ["i2"]
    assert meta["foreground_entries"] == 0 and meta["background_entries"] == 1

    # Conservative deterministic transforms + mix provenance
    w = np.sin(np.linspace(0, 20, 16000)).astype(np.float32) * 0.2
    g1, _ = apply_conservative_gain(w, seed=7)
    g2, _ = apply_conservative_gain(w, seed=7)
    assert np.allclose(g1, g2)
    ts, _ = apply_small_time_shift(w, 16000, seed=7)
    assert ts.shape == w.shape
    sp, _ = apply_spec_augment(np.ones((40, 50), dtype=np.float32), seed=7)
    assert sp.shape == (40, 50)
    mixed, prov = mix_with_provenance(w, w * 0.5, {"instance_id": "f1", "sha256": "s1"}, {"instance_id": "b1", "sha256": "s2"}, "red_billed_quelea", (0.0, 1.0), snr_db=6.0, seed=7)
    assert mixed.shape == w.shape and prov.eval_label_basis == "synthetic_constructed"

    # Pretrained adapters enforce exact segment length and pinning
    bn = BirdNETV3Adapter()
    perch = PerchV2Adapter()
    with pytest.raises(ModelContractError, match="checkpoint_sha256"):
        bn.extract_embeddings(np.zeros((1, 96000), dtype=np.float32), 32000)
    with pytest.raises(ModelContractError, match="160000 samples"):
        perch.validate_input(np.zeros((1, 96000), dtype=np.float32), 32000)


def test_torch_models_and_checkpoint_resume(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    # Linear mean-pool baseline
    lin = build_linear_mean_pool_baseline(input_dim=16, num_targets=3)
    out_l, w_l = lin(torch.randn(2, 4, 16))
    assert out_l.shape == (2, 3) and w_l.shape == (2, 4)

    # All PyTorch MIL heads
    for mode in VALID_POOLING_MODES:
        head = build_torch_mil_head(input_dim=16, num_targets=3, mode=mode)
        logits, weights = head(torch.randn(2, 4, 16))
        assert logits.shape == (2, 3) and weights.shape == (2, 4)

    # Task-trained CRNN + MIL forward/backward
    crnn = build_task_trained_crnn_mil(n_mels=32, base_channels=8, rnn_hidden=16, pooling_mode="attention")
    specs = torch.randn(2, 3, 32, 24)
    logits, _ = crnn(specs)
    loss = masked_bce_with_logits_torch(logits, torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]))
    loss.backward()
    assert torch.isfinite(loss)

    # DS-CNN student forward/backward + atomic checkpoint/resume
    student = build_dscnn_student(n_mels=32, width=16, num_blocks=2)
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    s_logits, _ = student(specs)
    s_loss = masked_bce_with_logits_torch(s_logits, torch.ones((2, 3)), torch.ones((2, 3)))
    s_loss.backward()
    opt.step()

    ckpt_dir = tmp_path / "ckpt"
    meta = {"training_code_fingerprint": "fp1", "data_manifest_hash": "dh1"}
    save_torch_checkpoint(ckpt_dir, "run1", 1, student, opt, meta, sampler_state={"epoch_order": deterministic_group_epoch_order(["g1", "g2", "g3"], 42, 1)})
    student2 = build_dscnn_student(n_mels=32, width=16, num_blocks=2)
    opt2 = torch.optim.Adam(student2.parameters(), lr=1e-3)
    loaded = load_torch_checkpoint(ckpt_dir, student2, opt2, expected_code_fingerprint="fp1", expected_data_hash="dh1")
    assert loaded["epoch"] == 1
    with pytest.raises(AssertionError, match="training_code_fingerprint"):
        load_torch_checkpoint(ckpt_dir, student2, opt2, expected_code_fingerprint="wrong")
