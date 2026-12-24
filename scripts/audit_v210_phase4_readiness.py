"""Read-only v2.1 development label and audio-plan audit. Never opens locked audio."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path

import pandas as pd
import psutil
import yaml

from biocase_training.audio.bags import build_recording_bags
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.labels.policy import DEFAULT_TARGETS, derive_training_masks, load_training_label_policy
from biocase_training.release.development_reader import DevelopmentAuditReader

RELEASE = "run_20261220T071549Z"
MANIFEST = "bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f"
CONFIG = Path("configs/training/v2_1_0_xc_primary")
OVERLAY = Path("releases/grouping_overlay_v2_1_0")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def environment(output):
    import torch
    packages = {}
    for name in ("torch", "numpy", "pandas", "scikit-learn", "librosa", "pyarrow"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "local_only": True, "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": [{"name": torch.cuda.get_device_name(i),
                 "memory_bytes": torch.cuda.get_device_properties(i).total_memory}
                for i in range(torch.cuda.device_count())],
        "ram_total_bytes": psutil.virtual_memory().total,
        "ram_available_bytes": psutil.virtual_memory().available,
        "output_disk_free_bytes": shutil.disk_usage(output).free,
        "packages": packages,
    }


def audit(root: Path, output: Path, verify_audio: bool) -> dict:
    root, output = root.resolve(), output.resolve()
    if output == root or root in output.parents:
        raise ValueError("Audit output must be outside the release.")
    output.mkdir(parents=True, exist_ok=True)
    reader = DevelopmentAuditReader(root)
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
            continue
        plan.append({"instance_id": bag.instance_id, "source_cohort": r["source_cohort"],
                     "relative_path": str(rel), "sha256": str(r["canonical_32k_sha256"]),
                     "window_count": bag.selected_window_count})
    pd.DataFrame(plan).to_csv(output / "phase4_development_audio_plan.csv", index=False)
    canonical = reader.read_table("facts/canonical_audio_manifest.parquet")
    entries = json.loads((root / "release/release_manifest.json").read_text(encoding="utf8"))["artifacts_sha256"]
    # Parquet files can contain locked labels. Verify only manifest-listed
    # non-parquet documents here; the full preflight remains a separate gate.
    documents = {p: h for p, h in entries.items() if not p.startswith("canonical_audio/")
                 and Path(p).suffix.lower() in {".sha256", ".md", ".json", ".yaml", ".yml"}}
    for rel, expected in documents.items():
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file() or digest(path) != expected:
            raise ValueError(f"Release document checksum mismatch: {rel}")
    dev_paths = set(canonical["relative_path"].dropna().astype(str))
    all_audio = {p for p in entries if p.startswith("canonical_audio/")}
    # Only path and split metadata are projected here, never labels or audio.
    import pyarrow.parquet as pq
    assignments = pq.read_table(root / "policy/split_assignments.parquet",
                                columns=["instance_id", "split_role"]).to_pandas()
    nondev_ids = assignments.loc[~assignments.split_role.isin(["train", "validation"]), "instance_id"].tolist()
    other_paths = pq.read_table(root / "facts/canonical_audio_manifest.parquet", columns=["relative_path"],
                                filters=[("instance_id", "in", nondev_ids)])["relative_path"].to_pylist()
    unsafe_paths = {str(p) for p in other_paths if p}
    safe_paths = dev_paths - unsafe_paths
    verified = 0
    failures = []
    if verify_audio:
        for rel in sorted(safe_paths & all_audio):
            path = (root / rel).resolve()
            if root not in path.parents or not path.is_file() or digest(path) != entries[rel]:
                failures.append(rel)
            else:
                verified += 1
    baseline = yaml.safe_load(Path("configs/training/baseline_mil.yaml").read_text(encoding="utf8"))
    fc = baseline["feature_config"]
    samples = round(baseline["window_length_s"] * fc["sample_rate_hz"])
    frames = 1 + (samples - fc["win_length"]) // fc["hop_length"]
    window_count = sum(p["window_count"] for p in plan)
    feature_bytes = window_count * fc["n_mels"] * frames * 4
    # The approved augmentation uses waveform transforms, so the loader retains
    # float32 waveforms alongside the float32 log-mel features.
    waveform_bytes = window_count * samples * 4
    report = {
        "release_id": info.run_id, "schema": info.schema_version, "manifest_sha256": info.manifest_sha256,
        "scope": "development_projection_only", "full_preflight_complete": False,
        "non_audio_documents_verified": len(documents),
        "parquet_checksums_not_verified": sum(Path(p).suffix.lower() == ".parquet" for p in entries),
        "manifest_audio_count": len(all_audio), "development_audio_count": len(dev_paths & all_audio),
        "shared_non_development_audio_count": len(dev_paths & unsafe_paths & all_audio),
        "audio_outside_development": len(all_audio - dev_paths),
        "development_audio_verified": verified, "development_audio_failures": failures,
        "training_mask_rows": int(len(active)), "positive_rows": int(len(pos)), "negative_rows": int(len(neg)),
        "audio_plan_recordings": len(plan),
        "audio_plan_windows": window_count,
        "estimated_feature_array_bytes": feature_bytes,
        "estimated_waveform_array_bytes_with_augmentation": waveform_bytes,
        "estimated_minimum_loaded_array_bytes": feature_bytes + waveform_bytes,
        "audio_plan_by_cohort": pd.Series([r["source_cohort"] for r in plan], dtype="object").value_counts().to_dict(),
        "locked_test_audio_opened": False, "locked_test_label_rows_requested": False,
        "source_audio_transferred": False, "training_started": False,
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
    if result["development_audio_failures"]:
        raise SystemExit(1)
