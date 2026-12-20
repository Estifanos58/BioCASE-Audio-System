"""No-padding window filtering and deterministic duration-controlled recording bag construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RecordingBag:
    """Single-recording bag preserving complete Dataset v1 lineage (never mixes recordings)."""

    instance_id: str
    split_group_id: str
    hard_group_id: str
    session_cluster_id: str
    split_role: str
    development_fold: int
    window_length_s: float
    window_ids: tuple[str, ...]
    start_s: tuple[float, ...]
    end_s: tuple[float, ...]
    eligible_window_count: int
    selected_window_count: int
    represented_duration_s: float
    is_padded: bool = False
    sampling_mode: str = "fixed_count"
    bag_seed: int = 0
    temporal_coverage_fraction: float = 1.0


def _sample_window_indices(n_elig: int, k: int, strategy: str, rng: np.random.Generator) -> list[int]:
    """Sample k window indices deterministically.

    `uniform_stratified` spreads picks evenly across the recording timeline (with small random jitter
    per bin) to reduce sparse-call blind spots compared with purely random draws.
    """
    if k >= n_elig:
        return list(range(n_elig))
    if strategy == "uniform_stratified":
        edges = np.linspace(0, n_elig, k + 1)
        picked: list[int] = []
        used: set[int] = set()
        for i in range(k):
            lo = int(np.floor(edges[i]))
            hi = max(lo + 1, int(np.floor(edges[i + 1])))
            hi = min(hi, n_elig)
            cand = [j for j in range(lo, hi) if j not in used]
            if not cand:
                cand = [j for j in range(n_elig) if j not in used]
            choice = int(cand[int(rng.integers(0, len(cand)))])
            picked.append(choice)
            used.add(choice)
        return sorted(picked)
    if strategy == "random":
        return sorted(int(i) for i in rng.choice(n_elig, size=k, replace=False))
    raise ValueError(f"Unsupported bag sampling strategy: {strategy!r} (expected 'uniform_stratified' or 'random').")


def build_recording_bags(
    window_index_df: pd.DataFrame,
    window_length_s: float,
    max_windows_per_bag: int | None = None,
    fixed_window_count: int | None = None,
    seed: int = 202604,
    teacher_view: bool = False,
    allowed_roles: set[str] | None = None,
    sampling_strategy: str = "uniform_stratified",
) -> tuple[list[RecordingBag], dict[str, Any]]:
    """Build deterministic single-recording bags strictly honoring the no-padding contract.

    - Recordings with fewer than `fixed_window_count` unpadded windows are skipped (never padded!)
      when `fixed_window_count` is set.
    - Never combines windows across different `instance_id` values.
    """
    df = window_index_df.copy()
    df = df[(df["is_teacher_only_view"] == bool(teacher_view)) & (~df["is_padded"])]
    df = df[(df["window_length_s"] - float(window_length_s)).abs() < 1e-6]
    if allowed_roles is not None:
        df = df[df["split_role"].isin(allowed_roles)]

    rng = np.random.default_rng(int(seed))
    bags: list[RecordingBag] = []
    skipped_too_few = 0

    for iid, grp in df.groupby("instance_id", sort=True):
        grp_s = grp.sort_values(["start_s", "end_s", "window_id"]).reset_index(drop=True)
        n_elig = len(grp_s)
        if n_elig == 0:
            continue

        if fixed_window_count is not None:
            if n_elig < int(fixed_window_count):
                skipped_too_few += 1
                continue
            k = int(fixed_window_count)
            idx_sel = _sample_window_indices(n_elig, k, sampling_strategy, rng)
            mode = f"fixed_count_{k}_{sampling_strategy}"
        elif max_windows_per_bag is not None and n_elig > int(max_windows_per_bag):
            k = int(max_windows_per_bag)
            idx_sel = _sample_window_indices(n_elig, k, sampling_strategy, rng)
            mode = f"capped_max_{k}_{sampling_strategy}"
        else:
            idx_sel = list(range(n_elig))
            mode = "variable_all"

        sub = grp_s.iloc[idx_sel]
        starts = tuple(float(x) for x in sub["start_s"].tolist())
        ends = tuple(float(x) for x in sub["end_s"].tolist())
        wids = tuple(str(x) for x in sub["window_id"].tolist())
        first = grp_s.iloc[0]
        rep_dur = float(sum(e - s for s, e in zip(starts, ends)))
        total_span = max(1e-6, float(grp_s["end_s"].max() - grp_s["start_s"].min()))
        # Union covered duration across selected windows to measure sparse-call timeline coverage
        ivs = sorted(zip(starts, ends))
        cs, ce = ivs[0]
        union_s = 0.0
        for a, b in ivs[1:]:
            if a <= ce:
                ce = max(ce, b)
            else:
                union_s += ce - cs
                cs, ce = a, b
        union_s += ce - cs
        cov_frac = min(1.0, union_s / total_span)
        bags.append(
            RecordingBag(
                instance_id=str(iid),
                split_group_id=str(first["split_group_id"]),
                hard_group_id=str(first["hard_group_id"]),
                session_cluster_id=str(first["session_cluster_id"]),
                split_role=str(first["split_role"]),
                development_fold=int(first["development_fold"]),
                window_length_s=float(window_length_s),
                window_ids=wids,
                start_s=starts,
                end_s=ends,
                eligible_window_count=n_elig,
                selected_window_count=len(idx_sel),
                represented_duration_s=round(rep_dur, 6),
                is_padded=False,
                sampling_mode=mode,
                bag_seed=int(seed),
                temporal_coverage_fraction=round(float(cov_frac), 4),
            )
        )

    stats = {
        "window_length_s": float(window_length_s),
        "teacher_view": bool(teacher_view),
        "fixed_window_count": fixed_window_count,
        "max_windows_per_bag": max_windows_per_bag,
        "sampling_strategy": sampling_strategy,
        "bags_built": len(bags),
        "skipped_below_fixed_window_count": skipped_too_few,
        "mean_selected_windows": round(float(np.mean([b.selected_window_count for b in bags])), 3) if bags else 0.0,
        "mean_temporal_coverage_fraction": round(float(np.mean([b.temporal_coverage_fraction for b in bags])), 4) if bags else 0.0,
    }
    return bags, stats
