"""Metadata-only materialization and verification of a fixed overlay proposal."""
from __future__ import annotations

import pandas as pd
import pyarrow as pa

from biocase_training.data.candidate_validation import validate_fixed_assignment


def materialize_fixed_overlay(parent: pa.Table, mapping: pd.DataFrame) -> tuple[pa.Table, dict]:
    """Copy opaque parent metadata, replacing only development fold values."""
    # Only inspect identity, role, group and fold columns. Other metadata is copied opaquely.
    fields = ["instance_id", "split_role", "overlay_group_id", "overlay_development_fold"]
    if not set(fields).issubset(parent.column_names):
        raise ValueError("Parent overlay lacks required fields.")
    ids = parent.select(fields).to_pandas()
    if ids[fields].isna().any().any() or ids.instance_id.duplicated().any():
        raise ValueError("Null or duplicate parent recording identity.")
    dev = ids.split_role.isin(["train", "validation"])
    groups = ids.loc[dev, fields[2:]].drop_duplicates()
    validate_fixed_assignment(groups, mapping)
    folds = ids.overlay_development_fold.copy()
    lookup = mapping.set_index("overlay_group_id").candidate_fold
    folds.loc[dev] = ids.loc[dev, "overlay_group_id"].map(lookup).to_numpy()
    if folds.isna().any():
        raise ValueError("Missing candidate fold.")
    col = parent.schema.get_field_index("overlay_development_fold")
    result = parent.set_column(col, parent.schema.field(col), pa.array(folds, type=parent.schema.field(col).type))
    for name in parent.column_names:
        if name != "overlay_development_fold" and not parent[name].equals(result[name]):
            raise ValueError(f"Unexpected metadata change: {name}")
    nondev = pa.array((~dev).tolist())
    if not parent.filter(nondev).equals(result.filter(nondev), check_metadata=True):
        raise ValueError("Non-development metadata changed.")
    after = result.select(fields).to_pandas()
    if after.loc[dev].groupby("overlay_group_id").overlay_development_fold.nunique().gt(1).any():
        raise ValueError("Development group crosses folds.")
    dev_groups = set(after.loc[dev, "overlay_group_id"])
    other_groups = set(after.loc[~dev, "overlay_group_id"])
    audit = {
        "parent_recordings": len(ids), "candidate_recordings": len(after),
        "development_recordings": int(dev.sum()), "nondevelopment_recordings": int((~dev).sum()),
        "parent_groups": int(ids.overlay_group_id.nunique()), "development_groups": len(dev_groups),
        "nondevelopment_groups": len(other_groups), "missing_recordings": 0, "duplicate_recordings": 0,
        "development_cross_fold_groups": 0, "development_nondev_shared_groups": len(dev_groups & other_groups),
        "changed_development_recording_folds": int((ids.loc[dev, "overlay_development_fold"] != folds.loc[dev]).sum()),
        "nondevelopment_metadata_differences": 0, "other_column_differences": 0,
        "split_role_differences": 0, "schema_equal": parent.schema.equals(result.schema, check_metadata=True),
        "schema_fields": parent.column_names,
        "scope": "Parent overlay metadata only; no dataset labels, audio or predictions read.",
    }
    return result, audit
