"""Versioned metadata-only grouping overlay fixing RW stream/burst and XC session/recordist leakage.

Does NOT modify original audio, Dataset v1 release artifacts, folder labels, or `target_labels`.
Never reads `target_labels` or locked-test outcomes. Every Rwandan filename-token grouping is
explicitly labeled as unverified filename evidence (zero embedded tags or sidecar metadata).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from biocase_training.cohorts.exposure import derive_source_cohort
from biocase_training.evaluation.confounding_eval import (
    assess_rwandan_cohort_adequacy,
    assign_rw_stream_key,
    verify_rwandan_filename_tokens,
)
from biocase_training.registry.run_registry import atomic_write_json, sha256_file
from biocase_training.release.reader import DatasetV1Reader

GROUPING_OVERLAY_VERSION = "2.0.0"
GROUPING_OVERLAY_SCHEMA_VERSION = "1.0"
ISO_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2}|\d{4})")


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _norm(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return re.sub(r"\s+", " ", str(val).strip().lower())


def _extract_iso_date(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    m = ISO_DATE_RE.search(str(val).strip())
    return m.group(1) if m else ""


def _make_group_id(prefix: str, members: list[str]) -> str:
    digest = hashlib.sha256("|".join(sorted(members)).encode("utf-8")).hexdigest()[:20]
    return f"{prefix}_{digest}"


def _build_union_groups(df: pd.DataFrame, key_sets: list[pd.Series], prefix: str) -> tuple[pd.Series, dict[str, list[str]]]:
    all_ids = df["instance_id"].astype(str).tolist()
    uf = _UnionFind(all_ids)
    for ser in key_sets:
        buckets: dict[str, list[str]] = defaultdict(list)
        for iid, key in zip(all_ids, ser.tolist()):
            if key:
                buckets[str(key)].append(iid)
        for members in buckets.values():
            anchor = members[0]
            for other in members[1:]:
                uf.union(anchor, other)
    comps: dict[str, list[str]] = defaultdict(list)
    for iid in all_ids:
        comps[uf.find(iid)].append(iid)
    id_to_gid: dict[str, str] = {}
    gid_to_members: dict[str, list[str]] = {}
    for members in sorted(comps.values()):
        ms = sorted(members)
        gid = _make_group_id(prefix, ms)
        gid_to_members[gid] = ms
        for m in ms:
            id_to_gid[m] = gid
    return pd.Series([id_to_gid[i] for i in all_ids], index=df.index), gid_to_members


def _compute_leakage_stats(df: pd.DataFrame, group_col: str, role_col: str, fold_col: str, label: str) -> dict[str, Any]:
    formal = df[df[role_col].isin(["train", "validation", "locked_test"])].copy()
    if formal.empty:
        return {"label": label, "group_col": group_col, "multi_member_groups": 0}
    sizes = formal.groupby(group_col).size()
    multi_groups = set(sizes[sizes > 1].index)
    role_nuniq = formal.groupby(group_col)[role_col].nunique()
    cross_role_g = set(role_nuniq[role_nuniq > 1].index)
    cross_role_inst = int(formal[formal[group_col].isin(cross_role_g)].shape[0])

    dev = formal[formal[role_col].isin(["train", "validation"]) & (formal[fold_col] >= 0)].copy()
    fold_nuniq = dev.groupby(group_col)[fold_col].nunique() if not dev.empty else pd.Series(dtype=int)
    cross_fold_g = set(fold_nuniq[fold_nuniq > 1].index)
    cross_fold_inst = int(dev[dev[group_col].isin(cross_fold_g)].shape[0]) if not dev.empty else 0

    by_cohort: dict[str, dict[str, int]] = {}
    for cohort, cgrp in formal.groupby("source_cohort", sort=True):
        c_rn = cgrp.groupby(group_col)[role_col].nunique()
        c_cr = set(c_rn[c_rn > 1].index)
        cdev = cgrp[cgrp[role_col].isin(["train", "validation"]) & (cgrp[fold_col] >= 0)]
        c_fn = cdev.groupby(group_col)[fold_col].nunique() if not cdev.empty else pd.Series(dtype=int)
        c_cf = set(c_fn[c_fn > 1].index)
        by_cohort[str(cohort)] = {
            "instances": int(len(cgrp)),
            "unique_groups": int(cgrp[group_col].nunique()),
            "groups_crossing_split_role": int(len(c_cr)),
            "instances_in_cross_role_groups": int(cgrp[cgrp[group_col].isin(c_cr)].shape[0]),
            "groups_crossing_dev_fold": int(len(c_cf)),
            "instances_in_cross_fold_groups": int(cdev[cdev[group_col].isin(c_cf)].shape[0]) if not cdev.empty else 0,
        }

    # Check train/val vs locked_test overlap strictly via group IDs (zero label access)
    lt_groups = set(formal.loc[formal[role_col] == "locked_test", group_col].astype(str))
    dev_lt_overlap_groups = set(dev[group_col].astype(str)) & lt_groups
    dev_lt_overlap_inst = int(dev[dev[group_col].isin(dev_lt_overlap_groups)].shape[0]) if not dev.empty else 0

    return {
        "label": label,
        "group_col": group_col,
        "formal_instances": int(len(formal)),
        "unique_groups": int(formal[group_col].nunique()),
        "multi_member_groups": int(len(multi_groups)),
        "max_group_size": int(sizes.max()),
        "groups_crossing_split_role": int(len(cross_role_g)),
        "instances_in_cross_role_groups": cross_role_inst,
        "groups_crossing_dev_fold": int(len(cross_fold_g)),
        "instances_in_cross_fold_groups": cross_fold_inst,
        "dev_groups_overlapping_locked_test": int(len(dev_lt_overlap_groups)),
        "dev_instances_overlapping_locked_test": dev_lt_overlap_inst,
        "by_cohort": by_cohort,
    }


def _assign_balanced_grouped_folds(
    df: pd.DataFrame,
    group_col: str,
    strata_cols: list[str],
    n_folds: int = 5,
    seed: int = 202604,
) -> dict[str, int]:
    """Deterministic greedy size-balanced grouped fold assignment (never inspects target labels)."""
    import random

    rng = random.Random(int(seed))
    gid_to_fold: dict[str, int] = {}
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    gid_size: dict[str, int] = {}
    for gid, grp in df.groupby(group_col, sort=True):
        # Dominant metadata stratum (source_cohort, folder_category)
        st_key = tuple(str(grp[c].mode().iloc[0]) for c in strata_cols)
        strata[st_key].append(str(gid))
        gid_size[str(gid)] = int(len(grp))

    global_counts = [0] * n_folds
    for st_key in sorted(strata.keys()):
        glist = list(strata[st_key])
        rng.shuffle(glist)
        glist.sort(key=lambda g: (-gid_size[g], g))
        local_counts = [0] * n_folds
        for gid in glist:
            best_f = min(range(n_folds), key=lambda f: (local_counts[f], global_counts[f], f))
            gid_to_fold[gid] = best_f
            local_counts[best_f] += gid_size[gid]
            global_counts[best_f] += gid_size[gid]
    return gid_to_fold


def _assign_proposed_split_roles(
    df: pd.DataFrame,
    group_col: str,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 202604,
) -> dict[str, str]:
    """Propose a zero-leakage metadata-only split allocation over overlay groups (never inspects labels)."""
    import random

    rng = random.Random(int(seed))
    fracs = {"train": float(train_frac), "validation": float(val_frac), "locked_test": float(test_frac)}
    eligible = df[df["split_role"] != "excluded"].copy()
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    gid_size: dict[str, int] = {}
    for gid, grp in eligible.groupby(group_col, sort=True):
        key = (str(grp["source_cohort"].mode().iloc[0]), str(grp["folder_category"].mode().iloc[0]))
        strata[key].append(str(gid))
        gid_size[str(gid)] = int(len(grp))

    total_n = max(1, len(eligible))
    global_cnt: Counter[str] = Counter()
    gid_role: dict[str, str] = {}
    for key in sorted(strata.keys()):
        glist = list(strata[key])
        rng.shuffle(glist)
        glist.sort(key=lambda g: (-gid_size[g], g))
        st_tot = max(1, sum(gid_size[g] for g in glist))
        st_cnt: Counter[str] = Counter()
        for gid in glist:
            sz = gid_size[gid]
            best_r = max(
                ("train", "validation", "locked_test"),
                key=lambda r: (
                    fracs[r] * st_tot - st_cnt[r],
                    fracs[r] * total_n - global_cnt[r],
                    r == "train",
                ),
            )
            gid_role[gid] = best_r
            st_cnt[best_r] += sz
            global_cnt[best_r] += sz
    return gid_role


def build_grouping_overlay_from_frames(
    sm_df: pd.DataFrame,
    sa_df: pd.DataFrame,
    am_df: pd.DataFrame,
    sh_df: pd.DataFrame | None = None,
    *,
    parent_release_id: str,
    parent_manifest_sha256: str,
    parent_schema_version: str = "1.4",
    xc_grouping_mode: str = "recordist_and_session",
    n_folds: int = 5,
    seed: int = 202604,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build versioned metadata-only grouping overlay DataFrame and audit metadata."""
    if xc_grouping_mode not in {"recordist_and_session", "session_iso_only"}:
        raise ValueError(f"Unsupported xc_grouping_mode: {xc_grouping_mode!r}")

    sm_cols = [c for c in sm_df.columns if c not in {"formal_use_status"}]
    df = (
        sa_df[["instance_id", "hard_group_id", "session_cluster_id", "split_group_id", "split_role", "development_fold", "formal_use_status", "possible_overlap_cross_split"]]
        .merge(sm_df[sm_cols], on="instance_id", how="inner", validate="one_to_one")
        .merge(am_df[["instance_id", "native_sample_rate_hz", "channels", "codec_name", "decoded_duration_s"]], on="instance_id", how="left", validate="one_to_one")
    )
    if sh_df is not None and "noise_floor_dbfs" in sh_df.columns:
        df = df.merge(sh_df[["instance_id", "noise_floor_dbfs"]], on="instance_id", how="left", validate="one_to_one")

    df = df.sort_values("instance_id").reset_index(drop=True)
    df["source_cohort"] = [
        derive_source_cohort(s, d, t)
        for s, d, t in zip(df["source_site"], df["source_dataset"], df["raw_source_tag"])
    ]

    # 1. Rwandan conservative species-scoped stream/burst keys (unverified filename tokens!)
    rw_stream_keys: list[str] = []
    rw_bases: list[str] = []
    rw_date_keys: list[str] = []
    xc_rec_keys: list[str] = []
    xc_sess_iso_keys: list[str] = []
    xc_country_vals: list[str] = []

    for r in df.itertuples(index=False):
        cohort = str(r.source_cohort)
        fcat = str(r.folder_category)
        if cohort in {"rwtrain", "rwtest"}:
            skey, basis = assign_rw_stream_key(
                fcat,
                getattr(r, "raw_date_token", None),
                getattr(r, "raw_time_token", None),
                getattr(r, "raw_tail_token", None),
                getattr(r, "decoded_duration_s", None),
                getattr(r, "raw_selection_token", None),
            )
            rw_stream_keys.append(skey)
            rw_bases.append(basis)
            d_tok = "" if pd.isna(getattr(r, "raw_date_token", None)) else str(getattr(r, "raw_date_token", "")).strip()
            rw_date_keys.append(f"rw_date:{fcat}:{d_tok}" if d_tok else "")
        else:
            rw_stream_keys.append("")
            rw_bases.append("")
            rw_date_keys.append("")

        if cohort == "xeno-canto":
            rec_n = _norm(getattr(r, "recordist", None))
            loc_n = _norm(getattr(r, "locality", None))
            date_iso = _extract_iso_date(getattr(r, "recording_date", None))
            country = loc_n.split(",")[-1].strip() if loc_n else ""
            xc_country_vals.append(country)
            xc_rec_keys.append(f"xc_rec:{rec_n}" if rec_n else "")
            if rec_n and date_iso:
                xc_sess_iso_keys.append(f"xc_rec_date:{rec_n}|{date_iso}")
            else:
                xc_sess_iso_keys.append("")
        else:
            xc_country_vals.append("")
            xc_rec_keys.append("")
            xc_sess_iso_keys.append("")

    df["rw_stream_key"] = rw_stream_keys
    df["rw_grouping_basis"] = rw_bases
    df["rw_date_key"] = rw_date_keys
    df["xc_country"] = xc_country_vals
    df["xc_rec_key"] = xc_rec_keys
    df["xc_sess_iso_key"] = xc_sess_iso_keys
    xc_rec_loc_keys = pd.Series(
        [
            f"xc_rec_loc:{_norm(getattr(r, 'recordist', None))}|{_norm(getattr(r, 'locality', None))}"
            if str(r.source_cohort) == "xeno-canto" and _norm(getattr(r, "recordist", None)) and _norm(getattr(r, "locality", None))
            else ""
            for r in df.itertuples(index=False)
        ],
        index=df.index,
    )

    # 2. Build three nested union groupings for complete sensitivity comparison:
    # (a) overlay_xc_session_group_id: hard + v1 session + RW stream/burst + XC ISO-date & rec+loc
    sess_group_ser, _ = _build_union_groups(
        df,
        [df["hard_group_id"], df["session_cluster_id"], df["rw_stream_key"], df["xc_sess_iso_key"], xc_rec_loc_keys],
        prefix="og2s",
    )
    df["overlay_xc_session_group_id"] = sess_group_ser

    # (b) overlay_group_id (PRIMARY): selected mode (default recordist_and_session!)
    primary_keys = [df["hard_group_id"], df["session_cluster_id"], df["rw_stream_key"], df["xc_sess_iso_key"], xc_rec_loc_keys]
    if xc_grouping_mode == "recordist_and_session":
        primary_keys.append(df["xc_rec_key"])
    ov_group_ser, ov_members = _build_union_groups(df, primary_keys, prefix="og2")
    df["overlay_group_id"] = ov_group_ser

    # (c) overlay_date_group_id (STRICTER RW date-level sensitivity): merges all RW clips from same (species, date)
    date_group_ser, _ = _build_union_groups(
        df,
        primary_keys + [df["rw_date_key"]],
        prefix="og2d",
    )
    df["overlay_date_group_id"] = date_group_ser

    # 3. Annotate rwtrain/rwtest sharing per overlay_group_id
    rw_tags_by_gid: dict[str, str] = {}
    shares_rw_by_gid: dict[str, bool] = {}
    for gid, grp in df.groupby("overlay_group_id", sort=False):
        tags = sorted(t for t in grp["raw_source_tag"].dropna().astype(str).unique() if t in {"rwtrain", "rwtest"})
        rw_tags_by_gid[str(gid)] = "+".join(tags) if tags else ""
        shares_rw_by_gid[str(gid)] = ("rwtrain" in tags and "rwtest" in tags)
    df["rw_tags_in_overlay_group"] = [rw_tags_by_gid[g] for g in df["overlay_group_id"]]
    df["shares_rwtrain_and_rwtest"] = [shares_rw_by_gid[g] for g in df["overlay_group_id"]]

    # 4. Flag dev instances that share an overlay group with v1.0.0 locked_test
    v1_lt_groups = set(df.loc[df["split_role"] == "locked_test", "overlay_group_id"].astype(str))
    df["shares_overlay_group_with_v1_locked_test"] = [
        bool(r.split_role in {"train", "validation"} and str(r.overlay_group_id) in v1_lt_groups)
        for r in df.itertuples(index=False)
    ]

    # 5. Assign new leak-free overlay_development_fold STRICTLY inside v1.0.0 dev pool (train+validation)
    dev_mask = df["split_role"].isin(["train", "validation"])
    dev_fold_map = _assign_balanced_grouped_folds(
        df[dev_mask],
        group_col="overlay_group_id",
        strata_cols=["source_cohort", "folder_category"],
        n_folds=n_folds,
        seed=seed,
    )
    df["overlay_development_fold"] = [
        int(dev_fold_map[str(r.overlay_group_id)]) if r.split_role in {"train", "validation"} else -1
        for r in df.itertuples(index=False)
    ]
    # Verify zero overlay_group_id overlap across overlay_development_fold
    dev_chk = df[dev_mask]
    if (dev_chk.groupby("overlay_group_id")["overlay_development_fold"].nunique() > 1).any():
        raise AssertionError("Overlay dev fold leakage detected on overlay_group_id!")

    # 6. Proposed metadata-only v2 split allocation (zero overlay_group_id crossing roles!)
    prop_role_map = _assign_proposed_split_roles(df, group_col="overlay_group_id", seed=seed)
    df["proposed_v2_split_role"] = [
        "excluded" if str(r.split_role) == "excluded" else prop_role_map[str(r.overlay_group_id)]
        for r in df.itertuples(index=False)
    ]
    prop_dev_map = _assign_balanced_grouped_folds(
        df[df["proposed_v2_split_role"].isin(["train", "validation"])],
        group_col="overlay_group_id",
        strata_cols=["source_cohort", "folder_category"],
        n_folds=n_folds,
        seed=seed,
    )
    df["proposed_v2_development_fold"] = [
        int(prop_dev_map[str(r.overlay_group_id)]) if r.proposed_v2_split_role in {"train", "validation"} else -1
        for r in df.itertuples(index=False)
    ]

    # Verify zero leakage in proposed_v2 split
    prop_formal = df[df["proposed_v2_split_role"].isin(["train", "validation", "locked_test"])]
    if (prop_formal.groupby("overlay_group_id")["proposed_v2_split_role"].nunique() > 1).any():
        raise AssertionError("Proposed v2 split leakage detected on overlay_group_id!")

    # 7. Before-and-after leakage comparisons (strictly metadata-only, zero test labels read)
    leakage_comparison = {
        "before_v1_split_measured_on_overlay_group": _compute_leakage_stats(
            df, "overlay_group_id", "split_role", "development_fold", "v1_frozen_split_vs_overlay_v2_groups"
        ),
        "before_v1_split_measured_on_xc_session_group": _compute_leakage_stats(
            df, "overlay_xc_session_group_id", "split_role", "development_fold", "v1_frozen_split_vs_xc_session_groups"
        ),
        "before_v1_split_measured_on_rw_date_group": _compute_leakage_stats(
            df, "overlay_date_group_id", "split_role", "development_fold", "v1_frozen_split_vs_date_groups"
        ),
        "after_dev_overlay_folds_measured_on_overlay_group": _compute_leakage_stats(
            df, "overlay_group_id", "split_role", "overlay_development_fold", "dev_overlay_v2_folds_vs_overlay_v2_groups"
        ),
        "after_proposed_v2_split_measured_on_overlay_group": _compute_leakage_stats(
            df, "overlay_group_id", "proposed_v2_split_role", "proposed_v2_development_fold", "proposed_v2_split_vs_overlay_v2_groups"
        ),
    }

    # Verify proposed v2 cohort role distribution (highlights why RW Weaver cannot span splits!)
    prop_cohort_roles: dict[str, dict[str, dict[str, int]]] = {}
    for (cohort, cat), grp in prop_formal.groupby(["source_cohort", "folder_category"], sort=True):
        prop_cohort_roles.setdefault(str(cohort), {})[str(cat)] = {
            str(r): int(c) for r, c in grp["proposed_v2_split_role"].value_counts().sort_index().items()
        }

    # 8. RW token verification & adequacy
    rw_verification = verify_rwandan_filename_tokens(df)
    rw_adequacy = assess_rwandan_cohort_adequacy(df)

    # Select clean, deterministic overlay columns
    out_cols = [
        "instance_id",
        "source_cohort",
        "folder_category",
        "raw_source_tag",
        "raw_date_token",
        "raw_tail_token",
        "rw_stream_key",
        "rw_grouping_basis",
        "xc_country",
        "hard_group_id",
        "session_cluster_id",
        "split_group_id",
        "split_role",
        "development_fold",
        "overlay_xc_session_group_id",
        "overlay_group_id",
        "overlay_date_group_id",
        "overlay_development_fold",
        "proposed_v2_split_role",
        "proposed_v2_development_fold",
        "rw_tags_in_overlay_group",
        "shares_rwtrain_and_rwtest",
        "shares_overlay_group_with_v1_locked_test",
        "formal_use_status",
    ]
    out_df = df[[c for c in out_cols if c in df.columns]].copy()

    manifest = {
        "grouping_overlay_version": GROUPING_OVERLAY_VERSION,
        "overlay_schema_version": GROUPING_OVERLAY_SCHEMA_VERSION,
        "parent_dataset_release_id": parent_release_id,
        "parent_dataset_manifest_sha256": parent_manifest_sha256,
        "parent_dataset_schema_version": parent_schema_version,
        "xc_grouping_mode": xc_grouping_mode,
        "n_folds": int(n_folds),
        "random_seed": int(seed),
        "total_instances": int(len(out_df)),
        "locked_test_labels_accessed": False,
        "original_audio_modified": False,
        "parent_release_modified": False,
        "folder_labels_modified": False,
        "rw_tail_token_verification_status": "unverified_filename_token_no_source_metadata",
        "unique_v1_split_groups": int(out_df["split_group_id"].nunique()),
        "unique_overlay_groups": int(out_df["overlay_group_id"].nunique()),
        "unique_overlay_xc_session_groups": int(out_df["overlay_xc_session_group_id"].nunique()),
        "unique_overlay_date_groups": int(out_df["overlay_date_group_id"].nunique()),
        "dev_instances_sharing_overlay_group_with_v1_locked_test": int(
            out_df["shares_overlay_group_with_v1_locked_test"].sum()
        ),
        "proposed_v2_cohort_role_counts": prop_cohort_roles,
        "leakage_comparison": leakage_comparison,
        "rw_token_verification": rw_verification,
        "rw_cohort_adequacy": rw_adequacy,
    }
    return out_df, manifest


def write_grouping_overlay_release(
    reader: DatasetV1Reader,
    output_dir: Path,
    *,
    xc_grouping_mode: str = "recordist_and_session",
    n_folds: int = 5,
    seed: int = 202604,
) -> dict[str, Any]:
    """Build and write a checksummed versioned grouping overlay strictly read-only from Dataset v1."""
    from biocase_training.release.reader import assert_output_outside_release

    assert_output_outside_release(output_dir, reader.release_root)
    info = reader.preflight(verify_all_audio_checksums=False)

    # Read metadata-only tables (NEVER target_labels or negative_strata!)
    sm_df = reader.read_table("facts/source_metadata.parquet")
    sa_df = reader.read_table("policy/split_assignments.parquet")
    am_df = reader.read_table("facts/audio_measurements.parquet")
    sh_df = reader.read_table("facts/signal_health.parquet")

    out_df, manifest = build_grouping_overlay_from_frames(
        sm_df,
        sa_df,
        am_df,
        sh_df,
        parent_release_id=info.run_id,
        parent_manifest_sha256=info.manifest_sha256,
        parent_schema_version=info.schema_version,
        xc_grouping_mode=xc_grouping_mode,
        n_folds=n_folds,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    assign_p = output_dir / "overlay_group_assignments.parquet"
    out_df.to_parquet(assign_p, index=False)

    rw_ver_p = output_dir / "rw_token_verification.json"
    atomic_write_json(rw_ver_p, manifest.pop("rw_token_verification"))

    rw_adeq_p = output_dir / "rw_cohort_adequacy.json"
    atomic_write_json(rw_adeq_p, manifest.pop("rw_cohort_adequacy"))

    leak_p = output_dir / "leakage_comparison.json"
    atomic_write_json(leak_p, manifest.pop("leakage_comparison"))

    manifest["artifacts_sha256"] = {
        "overlay_group_assignments.parquet": sha256_file(assign_p),
        "rw_token_verification.json": sha256_file(rw_ver_p),
        "rw_cohort_adequacy.json": sha256_file(rw_adeq_p),
        "leakage_comparison.json": sha256_file(leak_p),
    }
    manifest_p = output_dir / "overlay_manifest.json"
    atomic_write_json(manifest_p, manifest)
    manifest["overlay_manifest_sha256"] = sha256_file(manifest_p)
    return manifest


def load_grouping_overlay(
    overlay_dir: Path,
    *,
    expected_parent_manifest_sha256: str | None = None,
    require_parent_match: bool = False,
    development_only: bool = False,
    allow_unapproved_candidate: bool = False,
    full_candidate_metadata: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and SHA-256 verify a versioned grouping overlay release (fail-closed)."""
    overlay_dir = Path(overlay_dir)
    man_p = overlay_dir / "overlay_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"Grouping overlay manifest missing: {man_p}")
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    if manifest.get("active") is False or manifest.get("owner_approved") is False or manifest.get("status") == "UNAPPROVED":
        if not allow_unapproved_candidate:
            raise PermissionError("Unapproved grouping overlay is restricted to explicit candidate audits.")
        if not development_only and not full_candidate_metadata:
            raise PermissionError("Candidate overlay audits must load development rows only.")
    if require_parent_match and not expected_parent_manifest_sha256:
        raise ValueError("expected_parent_manifest_sha256 is required to verify grouping overlay provenance.")
    if expected_parent_manifest_sha256 and manifest.get("parent_dataset_manifest_sha256") != expected_parent_manifest_sha256:
        raise ValueError(
            "Grouping overlay parent_dataset_manifest_sha256 mismatch: "
            f"overlay={manifest.get('parent_dataset_manifest_sha256')!r}, expected={expected_parent_manifest_sha256!r}"
        )
    artifacts = manifest.get("artifacts_sha256") or {}
    if "overlay_group_assignments.parquet" not in artifacts:
        raise ValueError("Grouping overlay manifest missing checksum for 'overlay_group_assignments.parquet'.")
    for rel, exp_sha in artifacts.items():
        fp = overlay_dir / rel
        if not fp.exists():
            raise FileNotFoundError(f"Grouping overlay artifact missing: {fp}")
        act_sha = sha256_file(fp)
        if act_sha != exp_sha:
            raise AssertionError(f"Grouping overlay checksum mismatch for '{rel}': expected={exp_sha}, actual={act_sha}")
    assign_df = pd.read_parquet(
        overlay_dir / "overlay_group_assignments.parquet",
        filters=[("split_role", "in", ["train", "validation"])] if development_only else None,
    )
    required_cols = {"instance_id", "overlay_group_id", "overlay_development_fold"}
    missing_cols = sorted(required_cols - set(assign_df.columns))
    if missing_cols:
        raise ValueError(f"Grouping overlay assignments missing required column(s): {missing_cols}")
    if not assign_df["instance_id"].is_unique:
        raise AssertionError("Grouping overlay instance_id primary key is not unique.")
    if assign_df[["instance_id", "overlay_group_id", "overlay_development_fold"]].isna().any().any():
        raise AssertionError("Grouping overlay contains null values in required grouping/fold columns.")
    manifest_with_sha = dict(manifest)
    manifest_with_sha["overlay_manifest_sha256"] = sha256_file(man_p)
    return assign_df, manifest_with_sha


def apply_grouping_overlay_to_manifest(
    manifest_df: pd.DataFrame,
    overlay_df: pd.DataFrame,
    overlay_manifest: dict[str, Any],
    *,
    require_full_coverage: bool = True,
) -> pd.DataFrame:
    """Attach verified grouping overlay columns to a recording-target manifest and assert zero dev-fold leakage."""
    required_cols = {"instance_id", "overlay_group_id", "overlay_development_fold"}
    missing_cols = sorted(required_cols - set(overlay_df.columns))
    if missing_cols:
        raise ValueError(f"Grouping overlay DataFrame missing required column(s): {missing_cols}")
    if not overlay_df["instance_id"].is_unique:
        raise AssertionError("Grouping overlay instance_id primary key is not unique.")

    attach_cols = [
        c
        for c in (
            "instance_id",
            "overlay_group_id",
            "overlay_development_fold",
            "overlay_xc_session_group_id",
            "overlay_date_group_id",
            "rw_stream_key",
            "rw_grouping_basis",
            "xc_country",
            "rw_tags_in_overlay_group",
            "shares_rwtrain_and_rwtest",
            "shares_overlay_group_with_v1_locked_test",
            "proposed_v2_split_role",
            "proposed_v2_development_fold",
        )
        if c in overlay_df.columns
    ]
    out = manifest_df.copy()
    out["instance_id"] = out["instance_id"].astype(str)
    ov = overlay_df[attach_cols].copy()
    ov["instance_id"] = ov["instance_id"].astype(str)

    if "split_role" in out.columns and "split_role" in overlay_df.columns:
        role_chk = out[["instance_id", "split_role"]].drop_duplicates("instance_id").merge(
            overlay_df[["instance_id", "split_role"]].assign(instance_id=overlay_df["instance_id"].astype(str)),
            on="instance_id",
            how="left",
            suffixes=("_manifest", "_overlay"),
        )
        mismatch = role_chk[
            role_chk["split_role_overlay"].notna()
            & (role_chk["split_role_manifest"].astype(str) != role_chk["split_role_overlay"].astype(str))
        ]
        if not mismatch.empty:
            raise AssertionError(
                f"Grouping overlay split_role mismatch against Dataset v1 manifest: {len(mismatch)} instance(s)."
            )

    if require_full_coverage:
        missing_ids = set(out["instance_id"].unique()) - set(ov["instance_id"].unique())
        if missing_ids:
            raise AssertionError(
                f"Grouping overlay missing coverage for {len(missing_ids)} manifest instance_id(s): "
                f"{sorted(missing_ids)[:5]}"
            )

    # Drop any pre-existing overlay columns before clean merge
    drop_existing = [c for c in attach_cols if c != "instance_id" and c in out.columns]
    if drop_existing:
        out = out.drop(columns=drop_existing)
    if "v1_split_group_id" not in out.columns and "split_group_id" in out.columns:
        out["v1_split_group_id"] = out["split_group_id"]
    if "v1_development_fold" not in out.columns and "development_fold" in out.columns:
        out["v1_development_fold"] = out["development_fold"]

    out = out.merge(ov, on="instance_id", how="left", validate="many_to_one")
    out["overlay_development_fold"] = pd.to_numeric(out["overlay_development_fold"], errors="raise").astype(int)
    out["grouping_overlay_version"] = str(overlay_manifest.get("grouping_overlay_version") or GROUPING_OVERLAY_VERSION)
    out["overlay_manifest_sha256"] = str(overlay_manifest.get("overlay_manifest_sha256") or "")

    # Fail closed if any overlay_group_id crosses overlay_development_fold in dev pool
    if "split_role" in out.columns:
        dev = out[out["split_role"].isin(["train", "validation"]) & (out["overlay_development_fold"] >= 0)]
        if not dev.empty:
            dev_inst = dev.drop_duplicates("instance_id")
            cross = dev_inst.groupby("overlay_group_id")["overlay_development_fold"].nunique()
            n_cross = int((cross > 1).sum())
            if n_cross > 0:
                raise AssertionError(
                    f"Grouping overlay leakage detected: {n_cross} overlay_group_id(s) cross overlay_development_fold."
                )
    return out
