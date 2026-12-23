"""Development-only projection for audits that must not read locked-test rows."""
from pathlib import Path

import pyarrow.parquet as pq

from biocase_training.release.reader import DatasetV1Reader


class DevelopmentAuditReader(DatasetV1Reader):
    development_only = True

    def __init__(self, release_root: str | Path):
        super().__init__(release_root)
        assignments = super().read_table(
            "policy/split_assignments.parquet", columns=["instance_id", "split_group_id"],
            filters=[("split_role", "in", ["train", "validation"])])
        self._instances = assignments["instance_id"].unique().tolist()
        self._groups = assignments["split_group_id"].unique().tolist()
        if not self._instances or assignments["instance_id"].duplicated().any():
            raise ValueError("Invalid development split assignments.")

    def preflight(self, verify_all_audio_checksums: bool = False, *, metadata_only: bool = True):
        if verify_all_audio_checksums or not metadata_only:
            raise ValueError("Development audit cannot verify locked-test artifacts.")
        return super().preflight(metadata_only=True)

    def read_table(self, rel_path, columns=None, filters=None):
        names = {f.name for f in pq.read_schema(self.release_root / rel_path)}
        if rel_path == "policy/split_assignments.parquet":
            scope = ("split_role", "in", ["train", "validation"])
        elif "instance_id" in names:
            scope = ("instance_id", "in", self._instances)
        elif "entity_id" in names:
            scope = ("entity_id", "in", self._instances)
        elif rel_path == "policy/split_groups.parquet":
            scope = ("split_group_id", "in", self._groups)
        else:
            raise PermissionError(f"No development-only scope defined for {rel_path}.")
        if filters and not all(isinstance(x, tuple) for x in filters):
            raise ValueError("Only conjunctive filters are supported for development audits.")
        return super().read_table(rel_path, columns=columns, filters=[scope, *(filters or [])])
