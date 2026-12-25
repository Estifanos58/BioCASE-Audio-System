"""Read-only v2.1 development label and audio-plan audit. Never opens locked audio."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import pandas as pd
import psutil
import yaml

from biocase_training.audio.bags import build_recording_bags
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.labels.policy import DEFAULT_TARGETS, derive_training_masks, load_training_label_policy
from v210_development_integrity import (
    SharedAudioError, VerifiedDevelopmentReader, digest, verify_audio_plan,
)

RELEASE = "run_20261220T071549Z"
MANIFEST = "bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f"
CONFIG = Path("configs/training/v2_1_0_xc_primary")
OVERLAY = Path("releases/grouping_overlay_v2_1_0")


def is_kaggle_runtime() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir())


def environment(output):
    import torch
    packages = {}
    for name in (
        "torch", "numpy", "pandas", "scikit-learn", "librosa", "pyarrow",
        "soundfile", "soxr", "PyYAML", "psutil", "pydantic", "scipy",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    kaggle = is_kaggle_runtime()
    return {
        "runtime": "kaggle" if kaggle else "local",
        "is_kaggle": kaggle,
        "local_only": not kaggle,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": [{"name": torch.cuda.get_device_name(i),
                 "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
                 "available_bytes": torch.cuda.mem_get_info(i)[0]}
                for i in range(torch.cuda.device_count())],
        "ram_total_bytes": psutil.virtual_memory().total,
        "ram_available_bytes": psutil.virtual_memory().available,
        "output_disk_free_bytes": shutil.disk_usage(output).free,
        "packages": packages,
    }


def estimate_resources(baseline, plan, max_recording_seconds, *, eval_window_chunk_size: int = 64):
    """Conservative planning estimate for mmap features, lazy 2-window waveforms, and chunked mean-MIL eval."""
    import torch
    from biocase_training.models.task_trained.models import build_task_trained_crnn_mil

    fc = baseline["feature_config"]
    samples = round(baseline["window_length_s"] * fc["sample_rate_hz"])
    frames = 1 + (samples - fc["win_length"]) // fc["hop_length"]
    windows = sum(p["window_count"] for p in plan)
    features_on_disk = windows * fc["n_mels"] * frames * 4
    single_window_feature = fc["n_mels"] * frames * 4
    single_window_wave = samples * 4

    with torch.device("meta"):
        model = build_task_trained_crnn_mil(
            n_mels=fc["n_mels"],
            num_targets=3,
            base_channels=baseline["base_channels"],
            rnn_hidden=baseline["rnn_hidden"],
            pooling_mode=baseline["pooling_mode"],
            dropout=baseline["dropout"],
            top_k=baseline["top_k"],
            lse_temperature=baseline["lse_temperature"],
        )
    weights = sum(p.numel() * p.element_size() for p in model.parameters())
    buffers = sum(p.numel() * p.element_size() for p in model.buffers())
    # AdamW holds weights, gradients and two moment arrays.
    model_optimizer = 4 * weights + buffers

    # Active training batch: batch_size_bags * fixed_window_count windows only (lazy waveforms + mmap features).
    train_batch_windows = int(baseline["batch_size_bags"]) * int(baseline["fixed_window_count"])
    train_feature_bytes = train_batch_windows * single_window_feature
    train_waveform_bytes = train_batch_windows * single_window_wave
    per_window_activation = (
        fc["n_mels"] * frames * baseline["base_channels"] * 4
        + frames * baseline["rnn_hidden"] * 2 * 4 * 8
    )
    train_activations = train_batch_windows * per_window_activation
    train_temporaries = 2 * train_feature_bytes + int(max_recording_seconds * fc["sample_rate_hz"] * 4)
    train_temporaries += (fc["n_fft"] // 2 + 1) * frames * 16

    # Bounded chunked mean-MIL evaluation: at most eval_window_chunk_size windows on device at once.
    eval_chunk = max(1, int(eval_window_chunk_size))
    eval_feature_bytes = eval_chunk * single_window_feature
    eval_activations = eval_chunk * per_window_activation
    # No backward graph in torch.no_grad(); allow generous forward workspace.
    eval_temporaries = 2 * eval_feature_bytes + (fc["n_fft"] // 2 + 1) * frames * 16

    loader = len(plan) * 4096 + windows * 512
    # Report worst-case active RAM across training and evaluation separately.
    feature_active_bytes = max(train_feature_bytes, eval_feature_bytes)
    waveform_active_bytes = train_waveform_bytes
    activation_active_bytes = max(train_activations, eval_activations)
    temporary_active_bytes = max(train_temporaries, eval_temporaries)

    train_subtotal = (
        train_feature_bytes + train_waveform_bytes + model_optimizer
        + train_activations + train_temporaries + loader
    )
    eval_subtotal = (
        eval_feature_bytes + model_optimizer + eval_activations + eval_temporaries + loader
    )
    subtotal = (
        feature_active_bytes + waveform_active_bytes + model_optimizer
        + activation_active_bytes + temporary_active_bytes + loader
    )
    reserve = max(512 * 1024**2, (subtotal + 3) // 4)
    train_reserve = max(512 * 1024**2, (train_subtotal + 3) // 4)
    eval_reserve = max(512 * 1024**2, (eval_subtotal + 3) // 4)
    device_train_bytes = model_optimizer + train_activations + train_feature_bytes
    device_eval_bytes = model_optimizer + eval_activations + eval_feature_bytes
    return {
        "estimation_mode": "streaming_mmap_lazy_wave_chunked_mean_eval",
        "eval_window_chunk_size": eval_chunk,
        "audio_plan_windows": windows,
        "feature_array_bytes": features_on_disk,
        "active_feature_bytes": feature_active_bytes,
        "waveform_array_bytes": waveform_active_bytes,
        "model_optimizer_bytes": model_optimizer,
        "activation_bytes_estimate": activation_active_bytes,
        "temporary_bytes_estimate": temporary_active_bytes,
        "loader_overhead_bytes_estimate": loader,
        "safety_reserve_bytes": reserve,
        "train_peak_ram_bytes_estimate": train_subtotal + train_reserve,
        "eval_peak_ram_bytes_estimate": eval_subtotal + eval_reserve,
        "peak_ram_bytes_estimate": subtotal + reserve,
        "device_train_bytes_estimate": device_train_bytes,
        "device_eval_bytes_estimate": device_eval_bytes,
        "device_bytes_estimate": max(device_train_bytes, device_eval_bytes),
    }


def audit(root: Path, output: Path, verify_audio: bool) -> dict:
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Audit output must be outside the release.")
    output.mkdir(parents=True, exist_ok=True)
    if digest(root / "release/release_manifest.json") != MANIFEST:
        raise ValueError("Release manifest mismatch.")
    reader = VerifiedDevelopmentReader(root)
    info = reader.preflight()
    if (info.run_id, info.schema_version, info.manifest_sha256) != (RELEASE, "1.4", MANIFEST):
        raise ValueError("Release identity mismatch.")
    policy, _ = load_training_label_policy(CONFIG / "training_label_policy.yaml")
    if policy.target_ids != list(DEFAULT_TARGETS):
        raise ValueError("Unexpected target order.")
    manifest = build_recording_target_manifest(reader, overlay_dir=OVERLAY,
                                              expected_parent_manifest_sha256=MANIFEST)
    training = derive_training_masks(manifest, policy, role_filter="development_all",
                                     apply_training_cohort_scope=True, fold_col="overlay_development_fold")
    evaluation = derive_training_masks(manifest, policy, role_filter="eval_only",
                                       apply_training_cohort_scope=False, fold_col="overlay_development_fold")
    if not training["split_role"].isin(["train", "validation"]).all():
        raise ValueError("Non-development rows in label audit.")
    active = training[training.training_loss_mask.gt(0)]
    if not active.source_cohort.eq("xeno-canto").all():
        raise ValueError("Non-XC training supervision.")
    if (not active.formal_use_status.eq("permitted").all()
            or not active.split_role.isin(policy.allowed_development_roles).all()
            or not training.release_loss_mask.equals(manifest.release_loss_mask)
            or training.loc[~training.target_state.isin(["1", "0"]), "training_loss_mask"].gt(0).any()):
        raise ValueError("Role, formal-use, release-mask or unknown-label violation.")
    pos = active[active.training_y.eq(1)]
    neg = active[active.training_y.eq(0)]
    if (not pos.target_state.eq("1").all() or not pos.release_loss_mask.eq(1).all()
            or not pos.label_origin.isin(policy.positives.allowed_label_origins).all()
            or not pos.label_strength.isin(policy.positives.allowed_label_strengths).all()
            or pos["provenance_conflict_flag"].fillna(False).any()
            or pos["has_cross_class_conflict"].fillna(False).any()
            or not neg.bag_state.eq("0").all() or not neg.clean_negative_eligible.all()
            or not neg.contamination_screen_complete.all()
            or not neg.negative_stratum.isin(policy.negatives.allowed_negative_strata).all()
            or training.loc[training.training_loss_mask.eq(0), "training_y"].notna().any()):
        raise ValueError("Label contract violation.")
    counts = (training.groupby(["target_id", "target_state", "source_cohort", "training_mask_reason"],
                                dropna=False).size().reset_index(name="count"))
    counts.to_csv(output / "label_eligibility_counts.csv", index=False)
    windows = reader.read_table("policy/evaluation_window_index.parquet")
    bags, _ = build_recording_bags(windows, 1.5, fixed_window_count=None, seed=202604,
                                   teacher_view=False, allowed_roles={"train", "validation"},
                                   sampling_strategy="uniform_stratified")
    by_id = evaluation.groupby("instance_id").training_loss_mask.max()
    meta = manifest.drop_duplicates("instance_id").set_index("instance_id")
    plan = []
    for bag in bags:
        if bag.selected_window_count < 2 or bag.instance_id not in by_id or by_id.loc[bag.instance_id] <= 0:
            continue
        r = meta.loc[bag.instance_id]
        rel = r["canonical_32k_path"]
        if pd.isna(rel) or not str(rel):
            raise ValueError(f"Missing planned canonical audio: {bag.instance_id}")
        plan.append({"instance_id": bag.instance_id, "source_cohort": r["source_cohort"],
                     "relative_path": str(rel), "sha256": str(r["canonical_32k_sha256"]),
                     "window_count": bag.selected_window_count})
    pd.DataFrame(plan).to_csv(output / "phase4_development_audio_plan.csv", index=False)
    entries = json.loads((root / "release/release_manifest.json").read_text(encoding="utf8"))["artifacts_sha256"]
    all_audio = {p for p in entries if p.startswith("canonical_audio/")}
    try:
        verified = verify_audio_plan(root, plan, entries, verify=verify_audio)
    except SharedAudioError as exc:
        (output / "shared_audio_conflicts.json").write_text(json.dumps(exc.conflicts, indent=2), encoding="utf8")
        raise
    evidence = output / "development_audio_sha256.json"
    evidence.write_text(json.dumps(verified, sort_keys=True, indent=2), encoding="utf8")
    baseline = yaml.safe_load(Path("configs/training/baseline_mil.yaml").read_text(encoding="utf8"))
    resources = estimate_resources(baseline, plan, float(meta.loc[[p["instance_id"] for p in plan],
                                                               "decoded_duration_s"].max()))
    report = {
        "release_id": info.run_id, "schema": info.schema_version, "manifest_sha256": info.manifest_sha256,
        "scope": "non_audio_bytes_and_planned_development_audio",
        "non_audio_verified_count": info.verified_non_audio_checksums,
        "source_table_sha256": info.verified_table_checksums,
        "non_audio_sha256": {k: v for k, v in entries.items() if k not in all_audio},
        "manifest_audio_count": len(all_audio),
        "planned_audio_files": len({p["relative_path"] for p in plan}),
        "shared_non_development_audio_count": 0,
        "development_audio_verified": len(verified), "development_audio_failures": [],
        "audio_plan_verified": verify_audio,
        "audio_plan_sha256": digest(output / "phase4_development_audio_plan.csv"),
        "audio_evidence_sha256": digest(evidence),
        "training_mask_rows": int(len(active)), "positive_rows": int(len(pos)), "negative_rows": int(len(neg)),
        "audio_plan_recordings": len(plan),
        "resource_estimate": resources,
        "audio_plan_by_cohort": pd.Series([r["source_cohort"] for r in plan], dtype="object").value_counts().to_dict(),
        "locked_test_audio_opened": False, "locked_test_label_rows_requested": False,
        "source_audio_transferred": is_kaggle_runtime(), "training_started": False,
        "environment": environment(output),
    }
    (output / "readiness_audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-development-audio", action="store_true")
    args = parser.parse_args()
    result = audit(args.release_root, args.output_dir, args.verify_development_audio)
    print(json.dumps(result, indent=2))
