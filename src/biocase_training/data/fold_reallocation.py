"""One pre-specified, label-blind sensitivity allocation of indivisible development groups."""
import hashlib

import numpy as np
import pandas as pd


def propose_folds(metadata: pd.DataFrame, n_folds: int = 5, seed: int = 202604) -> pd.DataFrame:
    """Balance recording counts by source cohort without using targets or labels."""
    cols = ["instance_id", "overlay_group_id", "source_cohort", "overlay_development_fold"]
    if not set(cols).issubset(metadata) or n_folds < 2:
        raise ValueError("Development group metadata is incomplete.")
    m = metadata[cols].drop_duplicates()
    if m.isna().any().any() or m["instance_id"].duplicated().any():
        raise ValueError("Conflicting recording group metadata.")
    if m.groupby("overlay_group_id")["overlay_development_fold"].nunique().gt(1).any():
        raise ValueError("An approved group crosses folds.")
    if not m["overlay_development_fold"].isin(range(n_folds)).all():
        raise ValueError("Invalid development fold.")
    counts = pd.crosstab(m["overlay_group_id"], m["source_cohort"])
    totals = counts.sum(axis=0).to_numpy(dtype=float)
    loads = np.zeros((n_folds, len(totals)), dtype=float)

    def digest(value):
        return hashlib.sha256(f"{seed}|{value}".encode()).hexdigest()

    groups = sorted(counts.index, key=lambda g: (-int(counts.loc[g].sum()), digest(g)))
    assignment = {}
    for group in groups:
        size = counts.loc[group].to_numpy(dtype=float)
        # Increment in squared proportional cohort loads; fixed hash resolves ties.
        fold = min(range(n_folds), key=lambda f: (
            float(np.sum(((loads[f] + size) / totals) ** 2 - (loads[f] / totals) ** 2)),
            digest(f"{group}|{f}")))
        loads[fold] += size
        assignment[group] = fold
    out = m[["overlay_group_id", "overlay_development_fold"]].drop_duplicates().copy()
    out["proposed_development_fold"] = out["overlay_group_id"].map(assignment).astype(int)
    return out.sort_values("overlay_group_id").reset_index(drop=True)
