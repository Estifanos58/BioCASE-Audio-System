"""Phase 0: Read-only Dataset v1 release discovery, checksum verification, and mutation guard."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from biocase_training.registry.run_registry import sha256_file

REQUIRED_RELEASE_FILES = (
    "release/release_validation.json",
    "release/release_manifest.json",
    "release/checksums.sha256",
    "release/dataset_card.md",
    "release/dataset_v1_schema.md",
    "release/limitations_and_claims.md",
    "release/final_audit_report.md",
)

REQUIRED_PARQUET_COLUMNS: dict[str, tuple[str, ...]] = {
    "policy/target_labels.parquet": (
        "target_label_id",
        "entity_id",
        "target_id",
        "state",
        "label_scope",
        "label_origin",
        "label_strength",
        "loss_mask",
        "weak_negative_eligible",
        "eval_label_basis",
        "evidence_ids",
    ),
    "policy/split_assignments.parquet": (
        "instance_id",
        "hard_group_id",
        "session_cluster_id",
        "split_group_id",
        "split_role",
        "development_fold",
        "formal_use_status",
        "possible_overlap_cross_split",
    ),
    "policy/split_groups.parquet": (
        "split_group_id",
        "member_count",
        "split_eligible",
        "all_members_permitted",
    ),
    "policy/negative_strata.parquet": (
        "negative_record_id",
        "instance_id",
        "target_id",
        "hard_group_id",
        "split_role",
        "formal_use_status",
        "taxonomy_supergroup",
        "bag_state",
        "weak_negative_eligible",
        "contamination_screen_complete",
        "contamination_flagged_for_target",
        "contamination_flagged_any_target",
        "negative_stratum",
        "clean_negative_eligible",
        "decoded_duration_s",
        "hard_group_rep_duration_s",
    ),
    "policy/window_eligibility.parquet": (
        "instance_id",
        "split_role",
        "formal_use_status",
        "window_length_s",
        "is_teacher_only_view",
        "canonical_32k_duration_s",
        "is_eligible",
        "student_window_count",
        "common_eligible_all_student_lengths",
    ),
    "policy/evaluation_window_index.parquet": (
        "window_id",
        "instance_id",
        "split_group_id",
        "hard_group_id",
        "session_cluster_id",
        "split_role",
        "development_fold",
        "formal_use_status",
        "possible_overlap_cross_split",
        "window_length_s",
        "start_s",
        "end_s",
        "is_padded",
        "is_teacher_only_view",
        "canonical_32k_path",
        "canonical_16k_path",
    ),
    "policy/window_target_labels.parquet": (
        "target_label_id",
        "entity_id",
        "instance_id",
        "label_scope",
        "target_id",
        "state",
        "bag_state",
        "loss_mask",
        "eval_label_basis",
    ),
    "policy/silver_window_labels.parquet": (
        "silver_label_id",
        "window_id",
        "instance_id",
        "target_id",
        "split_role",
        "formal_use_status",
        "silver_state",
        "silver_loss_mask",
        "birdnet_exposure",
        "is_verified_ground_truth",
        "may_use_for_natural_window_eval",
    ),
    "derived/augmentation_pool_manifest.parquet": (
        "instance_id",
        "hard_group_id",
        "split_group_id",
        "split_role",
        "formal_use_status",
        "pool_role",
        "target_id",
        "foreground_purity",
    ),
    "facts/canonical_audio_manifest.parquet": (
        "derivative_id",
        "instance_id",
        "target_sample_rate_hz",
        "relative_path",
        "duration_s",
        "file_sha256",
        "status",
    ),
    "facts/group_links.parquet": (
        "link_id",
        "left_instance_id",
        "right_instance_id",
        "relation_type",
        "method",
        "score",
    ),
    "facts/cross_split_candidates.parquet": (
        "link_id",
        "left_instance_id",
        "right_instance_id",
        "left_split_role",
        "right_split_role",
        "candidate_type",
        "score",
    ),
    "facts/source_metadata.parquet": (
        "instance_id",
        "recording_id",
        "folder_category",
        "source_site",
        "source_dataset",
        "raw_source_tag",
        "formal_use_status",
        "also_species",
        "provenance_conflict_flag",
    ),
    "facts/model_concordance.parquet": (
        "instance_id",
        "target_id",
        "weak_bag_state",
        "birdnet_screen_status",
        "birdnet_exposure",
        "concordance_state",
        "contamination_candidate",
    ),
    "facts/model_screen_summary.parquet": (
        "instance_id",
        "model_name",
        "model_exposure",
        "screen_status",
    ),
    "facts/shortcut_features.parquet": (
        "instance_id",
        "split_group_id",
        "split_role",
        "formal_use_status",
        "source_site",
        "source_dataset",
        "container_format",
        "codec_name",
        "native_sample_rate_hz",
        "channels",
        "decoded_duration_s",
        "low_activity_probe_available",
    ),
    "facts/audio_measurements.parquet": (
        "instance_id",
        "decoded_duration_s",
        "native_sample_rate_hz",
        "channels",
        "codec_name",
        "container_format",
    ),
    "facts/decode_results.parquet": (
        "instance_id",
        "decode_status",
        "model_eligible",
        "truncation_status",
        "truncation_suspected",
    ),
    "facts/signal_health.parquet": (
        "instance_id",
        "clipping_fraction",
        "near_silence_fraction",
        "effective_bandwidth_hz",
        "rms_dbfs",
        "noise_floor_dbfs",
        "dynamic_range_db",
    ),
}


def verified_all_audio_or_non(verify_audio: bool, artifacts_sha: dict[str, str], n_non_audio: int, n_audio: int) -> bool:
    if not verify_audio:
        return False
    return (n_non_audio + n_audio) == len(artifacts_sha)


def assert_output_outside_release(output_dir: Path, release_root: Path) -> None:
    """Block any training write targeting the immutable Dataset v1 release tree."""
    out_r = output_dir.resolve()
    rel_r = release_root.resolve()
    try:
        out_r.relative_to(rel_r)
    except ValueError:
        return
    raise PermissionError(
        f"Training output path '{out_r}' is inside immutable Dataset v1 release '{rel_r}'. "
        "Choose a separate output directory."
    )


@dataclass(frozen=True)
class ReleaseInfo:
    """Verified read-only snapshot of a frozen Dataset v1 release."""

    release_root: Path
    dataset_version: str
    schema_version: str
    run_id: str
    code_fingerprint: str
    config_hash: str
    files_signature: str
    manifest_sha256: str
    overall_passed: bool
    artifact_count: int
    gates: dict[str, dict[str, Any]]
    schema_checks: dict[str, list[str]]
    verified_table_checksums: dict[str, str] = field(default_factory=dict)
    verified_non_audio_checksums: int = 0
    verified_audio_checksums: int = 0
    all_checksums_verified: bool = False


class DatasetV1Reader:
    """Strict read-only interface to a validated Dataset v1 release."""

    def __init__(self, release_root: str | Path) -> None:
        self.release_root = Path(release_root).resolve()
        if not self.release_root.exists():
            raise FileNotFoundError(f"Dataset v1 release root not found: {self.release_root}")
        self._info: ReleaseInfo | None = None

    def preflight(self, verify_all_audio_checksums: bool = False, *, metadata_only: bool = False) -> ReleaseInfo:
        """Verify Stage 13 release validation, manifest, schemas, and checksums without modifying files."""
        missing = [rel for rel in REQUIRED_RELEASE_FILES if not (self.release_root / rel).exists()]
        if missing:
            raise FileNotFoundError(f"Dataset v1 release missing required files: {missing}")

        val_path = self.release_root / "release/release_validation.json"
        man_path = self.release_root / "release/release_manifest.json"
        val_data = json.loads(val_path.read_text(encoding="utf-8"))
        man_data = json.loads(man_path.read_text(encoding="utf-8"))

        if not bool(val_data.get("overall_passed", False)):
            raise RuntimeError(
                f"Dataset v1 release validation failed (overall_passed={val_data.get('overall_passed')})."
            )
        if not bool(man_data.get("overall_passed", False)):
            raise RuntimeError("Dataset v1 release_manifest.json does not report overall_passed=true.")

        # Verify manifest checksums for all required release docs & parquet tables (and optionally all WAVs)
        artifacts_sha: dict[str, str] = man_data.get("artifacts_sha256", {})
        if not artifacts_sha:
            raise RuntimeError("Dataset v1 release_manifest.json contains empty artifacts_sha256.")

        verified_tables: dict[str, str] = {}
        schema_checks: dict[str, list[str]] = {}
        for rel, required_cols in REQUIRED_PARQUET_COLUMNS.items():
            full_p = self.release_root / rel
            if not full_p.exists():
                raise FileNotFoundError(f"Required Dataset v1 table missing: {full_p}")
            expected_sha = artifacts_sha.get(rel)
            if not expected_sha:
                raise RuntimeError(f"Table '{rel}' missing from release_manifest.json artifacts_sha256.")
            if not metadata_only:
                actual_sha = sha256_file(full_p)
                if actual_sha != expected_sha:
                    raise AssertionError(
                        f"Checksum mismatch for '{rel}': expected={expected_sha}, actual={actual_sha}"
                    )
                verified_tables[rel] = actual_sha

            schema = pq.read_schema(full_p)
            present = {f.name for f in schema}
            missing_cols = [c for c in required_cols if c not in present]
            if missing_cols:
                raise AssertionError(f"Schema mismatch in '{rel}': missing required columns {missing_cols}")
            schema_checks[rel] = [f"{f.name}:{f.type}" for f in schema]

        # Confirm release_validation.json matches manifest checksum
        val_expected = artifacts_sha.get("release/release_validation.json")
        if val_expected and sha256_file(val_path) != val_expected:
            raise AssertionError("release/release_validation.json checksum mismatch against release_manifest.json.")

        # Verify checksums.sha256 parses cleanly, has no duplicate paths, and matches every digest in release_manifest.json
        sha_txt = (self.release_root / "release/checksums.sha256").read_text(encoding="utf-8")
        listed_paths: dict[str, str] = {}
        for line in sha_txt.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                raise AssertionError(f"Malformed line in release/checksums.sha256: {line!r}")
            digest_s, rel_s = parts[0].strip(), parts[1].strip()
            if rel_s in listed_paths:
                raise AssertionError(f"Duplicate entry in release/checksums.sha256: {rel_s!r}")
            listed_paths[rel_s] = digest_s
        if set(listed_paths) != set(artifacts_sha):
            raise AssertionError("release/checksums.sha256 entries do not match release_manifest.json.")
        digest_mismatches = [rel for rel, exp in artifacts_sha.items() if listed_paths[rel] != exp]
        if digest_mismatches:
            raise AssertionError(
                f"release/checksums.sha256 digest mismatch vs release_manifest.json for {len(digest_mismatches)} file(s): "
                f"{digest_mismatches[:5]}"
            )

        # Verify actual on-disk SHA-256 of EVERY non-audio listed artifact (tables, reports, configs, release docs)
        verified_non_audio = 0
        verified_audio = 0
        for rel, expected in artifacts_sha.items():
            if metadata_only:
                continue
            if rel.startswith("canonical_audio/"):
                if not verify_all_audio_checksums:
                    continue
                p = self.release_root / rel
                if not p.exists() or sha256_file(p) != expected:
                    raise AssertionError(f"Canonical audio checksum mismatch for '{rel}'.")
                verified_audio += 1
            else:
                if rel in verified_tables:
                    verified_non_audio += 1
                    continue
                p = self.release_root / rel
                if not p.exists():
                    raise FileNotFoundError(f"Listed release artifact missing: '{rel}'.")
                actual = sha256_file(p)
                if actual != expected:
                    raise AssertionError(f"Artifact checksum mismatch for '{rel}': expected={expected}, actual={actual}")
                verified_non_audio += 1

        info = ReleaseInfo(
            release_root=self.release_root,
            dataset_version=str(man_data.get("dataset_version", "")),
            schema_version=str(man_data.get("schema_version", "")),
            run_id=str(man_data.get("run_id", "")),
            code_fingerprint=str(man_data.get("code_fingerprint", "")),
            config_hash=str(man_data.get("config_hash", "")),
            files_signature=str(man_data.get("files_signature", "")),
            manifest_sha256=sha256_file(man_path),
            overall_passed=bool(val_data["overall_passed"]),
            artifact_count=len(artifacts_sha),
            gates=dict(val_data.get("gates", {})),
            schema_checks=schema_checks,
            verified_table_checksums=verified_tables,
            verified_non_audio_checksums=verified_non_audio,
            verified_audio_checksums=verified_audio,
            all_checksums_verified=bool(verified_all_audio_or_non(verify_all_audio_checksums, artifacts_sha, verified_non_audio, verified_audio)),
        )
        self._info = info
        return info

    @property
    def info(self) -> ReleaseInfo:
        if self._info is None:
            return self.preflight(verify_all_audio_checksums=False)
        return self._info

    def read_table(
        self,
        rel_path: str,
        columns: list[str] | None = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> pd.DataFrame:
        """Read a Parquet table strictly read-only after verifying required columns exist."""
        full_p = (self.release_root / rel_path).resolve()
        try:
            full_p.relative_to(self.release_root)
        except ValueError as exc:
            raise PermissionError(f"Attempted path escape outside release root: {rel_path}") from exc
        if not full_p.exists():
            raise FileNotFoundError(f"Release table not found: {full_p}")
        required = REQUIRED_PARQUET_COLUMNS.get(rel_path, ())
        if required and columns is None:
            present = {f.name for f in pq.read_schema(full_p)}
            missing = [c for c in required if c not in present]
            if missing:
                raise AssertionError(f"Table '{rel_path}' missing required columns: {missing}")
        return pd.read_parquet(full_p, columns=columns, filters=filters)

    def read_text(self, rel_path: str) -> str:
        full_p = (self.release_root / rel_path).resolve()
        try:
            full_p.relative_to(self.release_root)
        except ValueError as exc:
            raise PermissionError(f"Attempted path escape outside release root: {rel_path}") from exc
        return full_p.read_text(encoding="utf-8")

    def verify_artifact_checksum(self, rel_path: str) -> str:
        """Verify a single artifact's SHA-256 against release_manifest.json."""
        man_data = json.loads((self.release_root / "release/release_manifest.json").read_text(encoding="utf-8"))
        expected = man_data.get("artifacts_sha256", {}).get(rel_path)
        if not expected:
            raise KeyError(f"Artifact '{rel_path}' not listed in release_manifest.json.")
        actual = sha256_file(self.release_root / rel_path)
        if actual != expected:
            raise AssertionError(f"Checksum mismatch for '{rel_path}': expected={expected}, actual={actual}")
        return actual
