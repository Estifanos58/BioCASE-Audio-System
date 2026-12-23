"""Validation helpers for unapproved development-only overlay proposals."""
from __future__ import annotations

import pandas as pd


def validate_fixed_assignment(groups: pd.DataFrame, mapping: pd.DataFrame, n_folds: int = 5) -> None:
    """Require exact coverage and unchanged parent folds for the fixed proposal."""
    if n_folds != 5:
        raise ValueError("Only the fixed five-fold proposal is supported.")
    cols = ["overlay_group_id", "overlay_development_fold"]
    required = cols + ["candidate_fold"]
    if not set(cols).issubset(groups) or not set(required).issubset(mapping):
        raise ValueError("Missing assignment columns.")
    if groups[cols].isna().any().any() or mapping[required].isna().any().any():
        raise ValueError("Null group assignment.")
    if groups[cols[0]].duplicated().any() or mapping[cols[0]].duplicated().any():
        raise ValueError("Duplicate group assignment.")
    if set(groups[cols[0]]) != set(mapping[cols[0]]):
        raise ValueError("Candidate does not exactly cover development groups.")
    check = groups[cols].merge(mapping[cols], on=cols[0], suffixes=("_parent", "_candidate"), validate="one_to_one")
    if not check[cols[1] + "_parent"].eq(check[cols[1] + "_candidate"]).all():
        raise ValueError("Parent fold provenance mismatch.")
    if not mapping["candidate_fold"].isin(range(5)).all() or set(mapping["candidate_fold"]) != set(range(5)):
        raise ValueError("Invalid five-fold assignment.")


def verify_candidate_rows(oof: pd.DataFrame, eligible: pd.DataFrame) -> None:
    """Check baseline coverage and group, fold, role and label identity against policy rows."""
    keys = ["instance_id", "target_id"]
    expected = eligible[keys + ["overlay_group_id", "overlay_development_fold", "split_role", "training_y"]].copy()
    actual = oof[keys + ["overlay_group_id", "overlay_development_fold", "split_role", "y"]].copy()
    expected = expected.rename(columns={"training_y": "y"})
    if not expected["y"].isin([0, 1]).all() or not actual["y"].isin([0, 1]).all():
        raise ValueError("Candidate OOF contains nonbinary labels.")
    expected["y"] = expected["y"].astype("int64")
    actual["y"] = actual["y"].astype("int64")
    if expected.duplicated(keys).any() or actual.duplicated(keys).any():
        raise ValueError("Duplicate candidate OOF identity.")
    sort = keys
    expected = expected.sort_values(sort).reset_index(drop=True)
    actual = actual[expected.columns].sort_values(sort).reset_index(drop=True)
    if not expected.equals(actual):
        raise ValueError("Candidate OOF differs from eligible assignment or labels.")
    if actual.groupby("overlay_group_id")["overlay_development_fold"].nunique().gt(1).any():
        raise ValueError("Candidate group crosses folds.")
