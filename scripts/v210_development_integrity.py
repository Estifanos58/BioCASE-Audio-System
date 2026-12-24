"""Verify release bytes and development audio without decoding locked labels."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq

from biocase_training.release.development_reader import DevelopmentAuditReader
from biocase_training.release.reader import DatasetV1Reader


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def confined_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f"Release path escapes root: {relative}")
    return path


class VerifiedDevelopmentReader(DevelopmentAuditReader):
    """Hash non-audio bytes; decode only development-projected rows."""

    def preflight(self, verify_all_audio_checksums=False, *, metadata_only=False):
        if verify_all_audio_checksums or metadata_only:
            raise ValueError("Only non-audio integrity verification is permitted here.")
        root = self.release_root.resolve()
        manifest = json.loads((root / "release/release_manifest.json").read_text(encoding="utf8"))
        entries = manifest["artifacts_sha256"]
        # The stock reader hashes every non-canonical entry. Reject aliases,
        # traversal and audio outside its canonical prefix before calling it.
        for name in entries:
            path = confined_path(root, name)
            if name.startswith("canonical_audio/"):
                continue
            if (Path(name).suffix.lower() not in {".parquet", ".json", ".yaml", ".yml", ".md", ".sha256",
                                                    ".csv", ".txt", ".jsonl"}
                    or path.suffix.lower() != Path(name).suffix.lower()
                    or root / "canonical_audio" in path.parents):
                raise ValueError(f"Unexpected non-audio artifact: {name}")
        # This checksums parquet bytes and reads schemas only. Row decoding
        # remains confined to DevelopmentAuditReader.read_table().
        info = DatasetV1Reader.preflight(self, verify_all_audio_checksums=False, metadata_only=False)
        # The base reader also hashes non-required parquet artifacts in its
        # non-audio loop. Expose those verified hashes to run manifests.
        tables = {name: sha for name, sha in entries.items() if name.endswith(".parquet")}
        self._info = replace(info, verified_table_checksums=tables)
        return self._info


def audio_references(root):
    """Read only identifiers, roles and paths; never label columns or audio."""
    root = Path(root).resolve()
    roles = pq.read_table(root / "policy/split_assignments.parquet",
                          columns=["instance_id", "split_role"]).to_pandas()
    if roles.instance_id.duplicated().any():
        raise ValueError("Duplicate split assignment.")
    role_map = dict(zip(roles.instance_id.astype(str), roles.split_role.astype(str)))
    paths = pq.read_table(root / "facts/canonical_audio_manifest.parquet",
                          columns=["instance_id", "relative_path"]).to_pandas()
    development, other = {}, {}
    for row in paths.itertuples(index=False):
        if not row.relative_path:
            continue
        key = confined_path(root, str(row.relative_path))
        group = development if role_map.get(str(row.instance_id)) in {"train", "validation"} else other
        group.setdefault(key, set()).add(str(row.instance_id))
    return development, other


def verify_audio_plan(root, plan, entries, *, verify=True):
    """Reject shared/unmapped paths before opening any planned audio."""
    root = Path(root).resolve()
    development, other = audio_references(root)
    resolved = {}
    shared = []
    for row in plan:
        rel = row["relative_path"]
        path = confined_path(root, rel)
        iid = str(row["instance_id"])
        if (not rel.startswith("canonical_audio/") or root / "canonical_audio" not in path.parents
                or iid not in development.get(path, set())):
            raise ValueError(f"Audio plan lacks development provenance: {iid}")
        if path in other:
            shared.append({"relative_path": rel, "development_ids": sorted(development[path]),
                           "non_development_ids": sorted(other[path])})
        if rel not in entries or not row.get("sha256") or row["sha256"] != entries[rel]:
            raise ValueError(f"Audio plan checksum binding mismatch: {iid}")
        if rel in resolved and resolved[rel] != row["sha256"]:
            raise ValueError(f"Conflicting audio hashes: {rel}")
        resolved[rel] = row["sha256"]
    if shared:
        raise SharedAudioError(shared)
    if not resolved:
        raise ValueError("Empty development audio plan.")
    if not verify:
        return {}
    actual = {}
    for rel, expected in sorted(resolved.items()):
        path = confined_path(root, rel)
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"Development audio checksum mismatch: {rel}")
        actual[rel] = expected
    return actual


class SharedAudioError(ValueError):
    def __init__(self, conflicts):
        self.conflicts = conflicts
        super().__init__(f"Shared development/non-development audio paths: {conflicts}")
