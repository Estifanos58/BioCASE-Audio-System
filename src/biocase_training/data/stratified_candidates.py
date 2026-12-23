"""Unapproved, deterministic group-stratified development fold candidates."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from biocase_training.labels.policy import DEFAULT_TARGETS


def development_groups(manifest: pd.DataFrame) -> pd.DataFrame:
    cols = ["instance_id", "overlay_group_id", "overlay_development_fold", "split_role"]
    if not set(cols).issubset(manifest) or manifest[cols].isna().any().any():
        raise ValueError("Missing development group provenance.")
    if not manifest["split_role"].isin(["train", "validation"]).all():
        raise ValueError("Only development roles are allowed.")
    records = manifest[cols].drop_duplicates()
    if records["instance_id"].duplicated().any():
        raise ValueError("A recording has inconsistent group or fold assignments.")
    groups = records[["overlay_group_id", "overlay_development_fold"]].drop_duplicates()
    if groups["overlay_group_id"].duplicated().any():
        raise ValueError("An indivisible group crosses approved folds.")
    return groups.sort_values("overlay_group_id").reset_index(drop=True)


def allocate_stratified(groups: pd.DataFrame, eligible_xc: pd.DataFrame, *, n_folds: int,
                        min_positive: int, min_negative: int, seed: int = 202604,
                        targets: tuple[str, ...] = DEFAULT_TARGETS) -> pd.DataFrame:
    """Solve the pre-specified integer balance objective, then canonically assign groups."""
    if n_folds not in (4, 5) or min(min_positive, min_negative) < 1:
        raise ValueError("Expected four or five folds and positive support floors.")
    gcol = "overlay_group_id"
    required = {gcol, "overlay_development_fold"}
    if not required.issubset(groups) or groups[list(required)].isna().any().any() or groups[gcol].duplicated().any():
        raise ValueError("Missing or duplicate groups.")
    if not groups["overlay_development_fold"].isin(range(5)).all():
        raise ValueError("Invalid approved fold.")
    required_rows = {gcol, "instance_id", "target_id", "training_y", "source_cohort"}
    if not required_rows.issubset(eligible_xc) or eligible_xc[list(required_rows)].isna().any().any():
        raise ValueError("Missing eligible group labels.")
    if (not eligible_xc["source_cohort"].eq("xeno-canto").all()
            or not eligible_xc["target_id"].isin(targets).all()
            or not eligible_xc["training_y"].isin([0, 1]).all()
            or eligible_xc.duplicated(["instance_id", "target_id"]).any()
            or not eligible_xc[gcol].isin(groups[gcol]).all()
            or eligible_xc.groupby("instance_id")[gcol].nunique().gt(1).any()):
        raise ValueError("Invalid or duplicate eligible XC labels.")
    cols = [(t, y) for t in targets for y in (1, 0)]
    labels = eligible_xc[[gcol, "target_id", "training_y"]].drop_duplicates()
    observed = set(map(tuple, labels.to_numpy()))
    signatures = {}
    for group in groups[gcol]:
        signatures[group] = tuple(int((group, t, y) in observed) for t, y in cols)
    members = {}
    for group, signature in signatures.items():
        members.setdefault(signature, []).append(group)
    sigs = sorted(members)
    # The final indicator balances the total number of indivisible groups.
    vectors = np.asarray([(*s, 1) for s in sigs], dtype=int)
    counts = np.asarray([len(members[s]) for s in sigs], dtype=int)
    totals = counts @ vectors
    floors = np.asarray([min_positive if y else min_negative for _, y in cols])
    if np.any(totals[:-1] < n_folds * floors):
        raise ValueError("Insufficient total independent groups for the requested folds.")
    ns, nf, nd = len(sigs), n_folds, len(cols) + 1
    nx, nv = ns * nf, ns * nf + nd * nf
    rows, lower, upper = [], [], []

    def constraint(entries, lo, hi):
        row = np.zeros(nv)
        for index, value in entries:
            row[index] += value
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    for s in range(ns):
        constraint([(s * nf + f, 1) for f in range(nf)], counts[s], counts[s])
    for j in range(nd):
        for f in range(nf):
            terms = [(s * nf + f, vectors[s, j]) for s in range(ns)]
            if j < nd - 1:
                constraint(terms, floors[j], totals[j] - floors[j])
            d = nx + j * nf + f
            constraint([(i, nf * v) for i, v in terms] + [(d, -1)], -np.inf, totals[j])
            constraint([(i, -nf * v) for i, v in terms] + [(d, -1)], -np.inf, -totals[j])
    weights = np.asarray([max(1, round(1000 / t)) if t else 0 for t in totals])
    objective = np.r_[np.zeros(nx), np.repeat(weights, nf)]
    lo = np.zeros(nv)
    hi = np.r_[np.repeat(counts, nf), np.full(nd * nf, np.inf)]
    integrality = np.r_[np.ones(nx), np.zeros(nd * nf)]

    def solve(cost):
        result = milp(cost, integrality=integrality, bounds=Bounds(lo, hi),
                      constraints=LinearConstraint(np.asarray(rows), lower, upper),
                      options={"mip_rel_gap": 0.0})
        if not result.success or result.status != 0:
            raise ValueError(f"Stratification optimization failed: {result.message}")
        return result

    result = solve(objective)
    optimum = int(round(result.fun))
    rows.append(objective.copy())
    lower.append(optimum)
    upper.append(optimum)
    # Fix the lexicographically smallest count vector at the optimal objective.
    for s in range(ns):
        for f in range(nf - 1):
            i = s * nf + f
            if round(result.x[i]) != 0:
                cost = np.zeros(nv)
                cost[i] = 1
                result = solve(cost)
            value = int(round(result.x[i]))
            lo[i] = hi[i] = value
    allocation = np.rint(result.x[:nx]).astype(int).reshape(ns, nf)
    mapping = {}
    for s, signature in enumerate(sigs):
        ordered = sorted(members[signature], key=lambda x: hashlib.sha256(f"{seed}|{x}".encode()).hexdigest())
        start = 0
        for f, count in enumerate(allocation[s]):
            for group in ordered[start:start + count]:
                mapping[group] = f
            start += count
        if start != len(ordered):
            raise AssertionError("Incomplete signature allocation.")
    out = groups[["overlay_group_id", "overlay_development_fold"]].copy()
    out["candidate_fold"] = out[gcol].map(mapping).astype(int)
    return out.sort_values(gcol).reset_index(drop=True)
