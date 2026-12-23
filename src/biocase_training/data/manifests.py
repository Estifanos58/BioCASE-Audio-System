"""Phase 1: Exact Dataset v1 join contracts, reconciliation, duration accounting, and fold manifests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from biocase_training.cohorts.exposure import annotate_cohorts
from biocase_training.registry.run_registry import sha256_json
from biocase_training.release.reader import DatasetV1Reader


@dataclass(frozen=True)
class NegativeDurationBudget:
    """Both Stage 9 target-summed AND union-deduplicated physical clean-negative hour budgets."""

    per_target_split_stratum: pd.DataFrame
    target_summed_hours_all: float
    target_summed_hours_formal: float
    union_unique_instances_all: int
    union_unique_hard_groups_all: int
    union_unique_hours_all: float
    union_unique_instances_formal: int
    union_unique_hard_groups_formal: int
    union_unique_hours_formal: float
    union_by_split_role: dict[str, dict[str, Any]]
    identity_rule: str = "one_row_per_unique_hard_group_id_using_max_decoded_duration_s"


def _assert_unique(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    if df[cols].isna().any().any():
        raise AssertionError(f"Null key(s) detected in {table_name} columns {cols}.")
    dups = int(df.duplicated(subset=cols).sum())
    if dups > 0:
        raise AssertionError(f"Duplicate logical/primary key {cols} in {table_name}: {dups} duplicate row(s).")


def build_recording_target_manifest(
    reader: DatasetV1Reader,
    allowed_roles: set[str] | None = None,
    overlay_dir: str | Path | None = None,
    expected_parent_manifest_sha256: str | None = None,
    allow_unapproved_candidate: bool = False,
) -> pd.DataFrame:
    """Build deterministic per-(instance_id, target_id) manifest obeying exact Dataset v1 joins.

    Exact join contract (Master Plan Section 4.3):
    - target_labels.entity_id -> split_assignments.instance_id (verified; no invented instance_id column)
    - negative_strata.(instance_id, target_id) -> split_assignments.instance_id & target_labels.(entity_id, target_id)
    - source_metadata.instance_id, audio_measurements.instance_id, decode_results.instance_id,
      signal_health.instance_id, model_concordance.(instance_id, target_id), model_screen_summary (BirdNET)
    """
    roles = set(allowed_roles) if allowed_roles is not None else {"train", "validation"}
    if "excluded" in roles:
        raise ValueError("Manifest construction must not include excluded rows.")
    sa = reader.read_table("policy/split_assignments.parquet")
    sa = sa[sa["split_role"].astype(str).isin(roles)].copy()
    instance_ids = sorted(sa["instance_id"].astype(str).unique().tolist())
    if not instance_ids:
        raise ValueError(f"No split assignments found for allowed roles {sorted(roles)}.")
    tl = reader.read_table(
        "policy/target_labels.parquet",
        filters=[("entity_id", "in", instance_ids)],
    )
    sg = reader.read_table("policy/split_groups.parquet")
    ns = reader.read_table(
        "policy/negative_strata.parquet",
        filters=[("instance_id", "in", instance_ids)],
    )
    # Read optional extra provenance columns when present in the release (never assume synthetic fixtures have all columns).
    import pyarrow.parquet as pq

    sm_schema_names = {f.name for f in pq.read_schema(reader.release_root / "facts/source_metadata.parquet")}
    sm_base_cols = [
        "instance_id",
        "recording_id",
        "folder_category",
        "source_site",
        "source_dataset",
        "raw_source_tag",
        "also_species",
        "provenance_conflict_flag",
        "formal_use_status",
    ]
    sm_optional_cols = [
        "source_recording_id",
        "source_id_verification_status",
        "provenance_method",
        "provenance_confidence",
        "license",
        "compilation_license",
        "cross_split_evidence_tier",
    ]
    sm_cols = sm_base_cols + [c for c in sm_optional_cols if c in sm_schema_names]
    sm = reader.read_table("facts/source_metadata.parquet", columns=sm_cols)
    am = reader.read_table(
        "facts/audio_measurements.parquet",
        columns=["instance_id", "decoded_duration_s", "native_sample_rate_hz", "channels", "codec_name", "container_format"],
    )
    dr = reader.read_table(
        "facts/decode_results.parquet",
        columns=["instance_id", "decode_status", "model_eligible", "truncation_status", "truncation_suspected"],
    )
    sh = reader.read_table(
        "facts/signal_health.parquet",
        columns=["instance_id", "clipping_fraction", "near_silence_fraction", "effective_bandwidth_hz", "rms_dbfs"],
    )
    mc = reader.read_table(
        "facts/model_concordance.parquet",
        columns=[
            "instance_id",
            "target_id",
            "birdnet_screen_status",
            "birdnet_exposure",
            "birdnet_max_confidence",
            "concordance_state",
            "contamination_candidate",
        ],
        filters=[("instance_id", "in", instance_ids)],
    )
    can = reader.read_table(
        "facts/canonical_audio_manifest.parquet",
        columns=["instance_id", "target_sample_rate_hz", "relative_path", "duration_s", "file_sha256", "status"],
    )

    # Verify primary & logical keys fail-closed
    _assert_unique(tl, ["target_label_id"], "target_labels")
    tl_rec = tl[tl["label_scope"] == "recording"].copy()
    _assert_unique(tl_rec, ["entity_id", "target_id", "label_scope"], "target_labels(recording)")
    _assert_unique(sa, ["instance_id"], "split_assignments")
    _assert_unique(sg, ["split_group_id"], "split_groups")
    _assert_unique(ns, ["negative_record_id"], "negative_strata")
    _assert_unique(ns, ["instance_id", "target_id"], "negative_strata")
    _assert_unique(sm, ["instance_id"], "source_metadata")
    _assert_unique(mc, ["instance_id", "target_id"], "model_concordance")

    # Verify exact entity_id == instance_id mapping (never invent target_labels.instance_id)
    sa_ids = set(sa["instance_id"].astype(str))
    tl_entity_ids = set(tl_rec["entity_id"].astype(str))
    if not tl_entity_ids.issubset(sa_ids):
        missing = len(tl_entity_ids - sa_ids)
        raise AssertionError(f"target_labels.entity_id has {missing} ID(s) absent from split_assignments.instance_id.")
    if tl_entity_ids != sa_ids:
        raise AssertionError(
            f"Cardinality mismatch: target_labels.entity_id={len(tl_entity_ids)} vs split_assignments.instance_id={len(sa_ids)}."
        )

    # Prepare explicit rename of target_labels columns before joining on entity_id -> instance_id
    tl_join = tl_rec.rename(
        columns={
            "entity_id": "_tl_entity_id",
            "state": "target_state",
            "loss_mask": "release_loss_mask",
            "weak_negative_eligible": "stage5a_weak_negative_eligible",
        }
    )

    df = tl_join.merge(sa, left_on="_tl_entity_id", right_on="instance_id", how="inner", validate="many_to_one")
    if len(df) != len(tl_join):
        raise AssertionError(f"Positive/split join dropped rows: expected={len(tl_join)}, actual={len(df)}.")
    if not (df["_tl_entity_id"].astype(str) == df["instance_id"].astype(str)).all():
        raise AssertionError("Joined _tl_entity_id != split_assignments.instance_id.")
    df = df.drop(columns=["_tl_entity_id"])

    # Join Stage 9 negative_strata on (instance_id, target_id) and check consistency
    ns_cols = [
        "negative_record_id",
        "instance_id",
        "target_id",
        "bag_state",
        "weak_negative_eligible",
        "contamination_screen_complete",
        "contamination_flagged_for_target",
        "contamination_flagged_any_target",
        "negative_stratum",
        "clean_negative_eligible",
        "decoded_duration_s",
        "hard_group_rep_duration_s",
        "exclusion_reason",
    ]
    ns_join = ns[ns_cols].rename(
        columns={
            "weak_negative_eligible": "stage9_weak_negative_eligible",
            "exclusion_reason": "negative_exclusion_reason",
            "decoded_duration_s": "neg_decoded_duration_s",
        }
    )
    df = df.merge(ns_join, on=["instance_id", "target_id"], how="inner", validate="one_to_one")
    if len(df) != len(tl_join):
        raise AssertionError(f"Negative strata join cardinality mismatch: expected={len(tl_join)}, actual={len(df)}.")

    # Consistency check: Stage 5a state must agree with Stage 9 bag_state
    mism = int((df["target_state"].astype(str) != df["bag_state"].astype(str)).sum())
    if mism > 0:
        raise AssertionError(f"State mismatch between target_labels.state and negative_strata.bag_state: {mism} rows.")

    # Join split_groups conflict flag
    sg_cols = [c for c in ("split_group_id", "has_cross_class_conflict", "oversized_component_flag") if c in sg.columns]
    df = df.merge(sg[sg_cols], on="split_group_id", how="left", validate="many_to_one")
    if "has_cross_class_conflict" not in df.columns:
        df["has_cross_class_conflict"] = False

    # Join provenance, measurements, decode, signal health, concordance
    sm_join = sm.drop(columns=["formal_use_status"])
    before_model_concordance = len(df)
    expected_mc_keys = set(zip(df["instance_id"].astype(str), df["target_id"].astype(str)))
    actual_mc_keys = set(zip(mc["instance_id"].astype(str), mc["target_id"].astype(str)))
    if expected_mc_keys != actual_mc_keys:
        missing_mc = expected_mc_keys - actual_mc_keys
        extra_mc = actual_mc_keys - expected_mc_keys
        raise AssertionError(
            "model_concordance key coverage mismatch: "
            f"missing={len(missing_mc)}, extra={len(extra_mc)}."
        )
    df = (
        df.merge(sm_join, on="instance_id", how="left", validate="many_to_one")
        .merge(am, on="instance_id", how="left", validate="many_to_one")
        .merge(dr, on="instance_id", how="left", validate="many_to_one")
        .merge(sh, on="instance_id", how="left", validate="many_to_one")
        .merge(mc, on=["instance_id", "target_id"], how="left", validate="one_to_one")
    )
    if len(df) != before_model_concordance:
        raise AssertionError(
            f"Required feature joins changed manifest cardinality: expected={before_model_concordance}, actual={len(df)}."
        )

    # Attach canonical 32k and 16k status/paths/checksums
    can32 = (
        can[can["target_sample_rate_hz"] == 32000][["instance_id", "relative_path", "duration_s", "file_sha256", "status"]]
        .rename(
            columns={
                "relative_path": "canonical_32k_path",
                "duration_s": "canonical_32k_duration_s",
                "file_sha256": "canonical_32k_sha256",
                "status": "canonical_32k_status",
            }
        )
    )
    can16 = (
        can[can["target_sample_rate_hz"] == 16000][["instance_id", "relative_path", "duration_s", "file_sha256", "status"]]
        .rename(
            columns={
                "relative_path": "canonical_16k_path",
                "duration_s": "canonical_16k_duration_s",
                "file_sha256": "canonical_16k_sha256",
                "status": "canonical_16k_status",
            }
        )
    )
    df = df.merge(can32, on="instance_id", how="left", validate="many_to_one").merge(
        can16, on="instance_id", how="left", validate="many_to_one"
    )

    df = annotate_cohorts(df)
    # Attach explicit recording-source provenance flag (NEVER derived from label_origin!).
    unknown_tokens = {"", "unknown", "none", "unresolved", "null", "nan"}
    prov_unknown: list[bool] = []
    for r in df.itertuples(index=False):
        site_v = getattr(r, "source_site", None)
        ds_v = getattr(r, "source_dataset", None)
        pm_v = getattr(r, "provenance_method", None)
        site_s = ("" if pd.isna(site_v) else str(site_v)).strip().lower()
        ds_s = ("" if pd.isna(ds_v) else str(ds_v)).strip().lower()
        pm_s = ("" if pm_v is None or pd.isna(pm_v) else str(pm_v)).strip().lower()
        prov_unknown.append(
            site_s in unknown_tokens or ds_s in unknown_tokens or pm_s in {"unresolved", "unknown"}
        )
    df["provenance_is_unknown"] = prov_unknown
    df = df.sort_values(["instance_id", "target_id"]).reset_index(drop=True)
    _assert_unique(df, ["instance_id", "target_id"], "recording_target_manifest")
    if overlay_dir is not None:
        from pathlib import Path

        from biocase_training.data.grouping_overlay import (
            apply_grouping_overlay_to_manifest,
            load_grouping_overlay,
        )

        exp_sha = expected_parent_manifest_sha256
        if exp_sha is None:
            exp_sha = reader.preflight(verify_all_audio_checksums=False).manifest_sha256
        ov_df, ov_manifest = load_grouping_overlay(
            Path(overlay_dir),
            expected_parent_manifest_sha256=exp_sha,
            require_parent_match=True,
            development_only=bool(getattr(reader, "development_only", False)),
            allow_unapproved_candidate=allow_unapproved_candidate,
        )
        df = apply_grouping_overlay_to_manifest(df, ov_df, ov_manifest, require_full_coverage=True)
    return df


def compute_negative_duration_budget(manifest_df: pd.DataFrame) -> NegativeDurationBudget:
    """Compute BOTH Stage 9 target-summed hours AND union-deduplicated physical negative hours."""
    clean = manifest_df[(manifest_df["bag_state"] == "0") & (manifest_df["clean_negative_eligible"])].copy()
    formal_roles = {"train", "validation", "locked_test"}

    # 1. Stage 9 contract: dedup per (target_id, split_role, negative_stratum, hard_group_id)
    grp_rows: list[dict[str, Any]] = []
    if not clean.empty:
        ded_t = clean.sort_values(
            ["target_id", "split_role", "negative_stratum", "hard_group_id", "hard_group_rep_duration_s"],
            ascending=[True, True, True, True, False],
        ).drop_duplicates(subset=["target_id", "split_role", "negative_stratum", "hard_group_id"])
        for (tid, role, strat), g in ded_t.groupby(["target_id", "split_role", "negative_stratum"], sort=True):
            raw_h = float(
                clean[
                    (clean["target_id"] == tid)
                    & (clean["split_role"] == role)
                    & (clean["negative_stratum"] == strat)
                ]["decoded_duration_s"].fillna(0.0).sum()
                / 3600.0
            )
            ded_h = float(g["hard_group_rep_duration_s"].fillna(0.0).sum() / 3600.0)
            grp_rows.append(
                {
                    "target_id": str(tid),
                    "split_role": str(role),
                    "negative_stratum": str(strat),
                    "unique_hard_groups": int(g["hard_group_id"].nunique()),
                    "raw_hours": round(raw_h, 4),
                    "dedup_hours": round(ded_h, 4),
                }
            )
    per_target_df = pd.DataFrame(grp_rows)
    t_sum_all = float(per_target_df["dedup_hours"].sum()) if not per_target_df.empty else 0.0
    t_sum_formal = (
        float(per_target_df[per_target_df["split_role"].isin(formal_roles)]["dedup_hours"].sum())
        if not per_target_df.empty
        else 0.0
    )

    # 2. Union-deduplicated physical audio budget across targets (counted ONCE per hard_group_id!)
    def _union_stats(sub: pd.DataFrame) -> tuple[int, int, float]:
        if sub.empty:
            return 0, 0, 0.0
        uniq_inst = int(sub["instance_id"].nunique())
        ded_u = sub.groupby("hard_group_id")["hard_group_rep_duration_s"].max().fillna(0.0)
        return uniq_inst, int(len(ded_u)), round(float(ded_u.sum() / 3600.0), 4)

    ui_all, ug_all, uh_all = _union_stats(clean)
    clean_formal = clean[clean["split_role"].isin(formal_roles)]
    ui_f, ug_f, uh_f = _union_stats(clean_formal)

    by_role: dict[str, dict[str, Any]] = {}
    for role, rgrp in clean.groupby("split_role", sort=True):
        ui, ug, uh = _union_stats(rgrp)
        by_role[str(role)] = {"unique_instances": ui, "unique_hard_groups": ug, "union_dedup_hours": uh}

    return NegativeDurationBudget(
        per_target_split_stratum=per_target_df,
        target_summed_hours_all=round(t_sum_all, 4),
        target_summed_hours_formal=round(t_sum_formal, 4),
        union_unique_instances_all=ui_all,
        union_unique_hard_groups_all=ug_all,
        union_unique_hours_all=uh_all,
        union_unique_instances_formal=ui_f,
        union_unique_hard_groups_formal=ug_f,
        union_unique_hours_formal=uh_f,
        union_by_split_role=by_role,
    )


def reconcile_manifest_counts(manifest_df: pd.DataFrame) -> dict[str, Any]:
    """Reconcile exact recording/target/role/label counts from the joined manifest."""
    rec_unique = manifest_df.drop_duplicates(subset=["instance_id"])
    return {
        "total_target_label_rows": int(len(manifest_df)),
        "unique_instances": int(len(rec_unique)),
        "unique_split_groups": int(rec_unique["split_group_id"].nunique()),
        "unique_hard_groups": int(rec_unique["hard_group_id"].nunique()),
        "unique_session_clusters": int(rec_unique["session_cluster_id"].nunique()),
        "total_decoded_hours": round(float(rec_unique["decoded_duration_s"].fillna(0.0).sum() / 3600.0), 4),
        "split_role_instances": rec_unique["split_role"].value_counts().sort_index().to_dict(),
        "formal_use_status_instances": rec_unique["formal_use_status"].value_counts().sort_index().to_dict(),
        "source_cohort_instances": rec_unique["source_cohort"].value_counts().sort_index().to_dict(),
        "target_state_rows": manifest_df["target_state"].value_counts().sort_index().to_dict(),
        "negative_stratum_rows": manifest_df["negative_stratum"].value_counts().sort_index().to_dict(),
        "clean_negative_eligible_rows": int(manifest_df["clean_negative_eligible"].sum()),
        "cross_target_clean_negative_rows": int(
            (
                (manifest_df["negative_stratum"] == "cross_target_weak_negative_clean")
                & manifest_df["clean_negative_eligible"]
            ).sum()
        ),
        "birdnet_screen_ok_instances": int((rec_unique["birdnet_screen_status"] == "ok").sum()),
        "birdnet_exposure_instances": rec_unique["birdnet_exposure"].value_counts().sort_index().to_dict(),
        "canonical_32k_ok_instances": int((rec_unique["canonical_32k_status"] == "ok").sum()),
        "canonical_16k_ok_instances": int((rec_unique["canonical_16k_status"] == "ok").sum()),
        "unknown_provenance_instances": int(rec_unique["provenance_is_unknown"].sum()) if "provenance_is_unknown" in rec_unique.columns else None,
        "known_provenance_instances": int((~rec_unique["provenance_is_unknown"]).sum()) if "provenance_is_unknown" in rec_unique.columns else None,
        "possible_overlap_cross_split_instances": int(rec_unique["possible_overlap_cross_split"].sum()),
    }


def extract_fold_soft_overlap_edges(
    reader: DatasetV1Reader,
    split_assignments: pd.DataFrame,
    held_out_fold: int,
    allowed_roles: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Derive fold-level candidate soft-overlap edges crossing train <-> held-out fold boundary.

    Uses facts/group_links.parquet (relation_type == 'soft') and facts/cross_split_candidates.parquet.
    Never treats missing soft edges as proven independence.
    """
    gl = reader.read_table("facts/group_links.parquet")
    cs = reader.read_table("facts/cross_split_candidates.parquet")

    sa_sub = split_assignments[split_assignments["split_role"].isin(allowed_roles)]
    fold_by_iid = {str(r.instance_id): int(r.development_fold) for r in sa_sub.itertuples(index=False)}
    role_by_iid = {str(r.instance_id): str(r.split_role) for r in sa_sub.itertuples(index=False)}

    soft_links = gl[gl["relation_type"] == "soft"]
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for src_name, src_df in (("group_links_soft", soft_links), ("cross_split_candidates", cs)):
        for r in src_df.itertuples(index=False):
            a = str(r.left_instance_id)
            b = str(r.right_instance_id)
            if a not in fold_by_iid or b not in fold_by_iid:
                continue
            fa, fb = fold_by_iid[a], fold_by_iid[b]
            if (fa == held_out_fold) != (fb == held_out_fold):
                key = (min(a, b), max(a, b), src_name)
                if key in seen:
                    continue
                seen.add(key)
                edges.append(
                    {
                        "left_instance_id": a,
                        "right_instance_id": b,
                        "left_fold": fa,
                        "right_fold": fb,
                        "left_role": role_by_iid[a],
                        "right_role": role_by_iid[b],
                        "held_out_instance_id": a if fa == held_out_fold else b,
                        "source": src_name,
                        "score": float(r.score) if pd.notna(r.score) else float("nan"),
                    }
                )

    edges_df = pd.DataFrame(edges)
    meta = {
        "held_out_fold": int(held_out_fold),
        "total_soft_links_in_release": int(len(soft_links)),
        "total_cross_split_candidates_in_release": int(len(cs)),
        "crossing_fold_edges": int(len(edges_df)),
        "held_out_instances_flagged": int(edges_df["held_out_instance_id"].nunique()) if not edges_df.empty else 0,
        "evidence_note": (
            "no_soft_links_present_in_release_candidate_exclusion_is_vacuous"
            if len(soft_links) == 0 and len(cs) == 0
            else "derived_from_release_soft_links_and_cross_split_candidates"
        ),
    }
    return edges_df, meta


def build_fold_manifest(
    reader: DatasetV1Reader,
    manifest_df: pd.DataFrame,
    held_out_fold: int,
    allowed_roles: set[str] | None = None,
    allowed_statuses: set[str] | None = None,
    group_key: str | None = None,
    fold_col: str | None = None,
) -> dict[str, Any]:
    """Construct an auditable per-fold manifest asserting zero group leakage."""
    roles = set(allowed_roles) if allowed_roles is not None else {"train", "validation"}
    statuses = set(allowed_statuses) if allowed_statuses is not None else {"permitted"}
    if "locked_test" in roles or "excluded" in roles:
        raise AssertionError("Development fold manifest MUST NOT include locked_test or excluded roles.")

    eff_group_key = group_key or ("overlay_group_id" if "overlay_group_id" in manifest_df.columns else "split_group_id")
    eff_fold_col = fold_col or ("overlay_development_fold" if "overlay_development_fold" in manifest_df.columns else "development_fold")
    if eff_group_key not in manifest_df.columns:
        raise AssertionError(f"Fold manifest missing requested group_key column '{eff_group_key}'.")
    if eff_fold_col not in manifest_df.columns:
        raise AssertionError(f"Fold manifest missing requested fold_col column '{eff_fold_col}'.")

    dev = manifest_df[
        manifest_df["split_role"].isin(roles) & manifest_df["formal_use_status"].isin(statuses)
    ].drop_duplicates(subset=["instance_id"])
    tr = dev[dev[eff_fold_col] != held_out_fold]
    va = dev[dev[eff_fold_col] == held_out_fold]

    # Assert strict zero group overlap on effective group_key, hard_group_id, session_cluster_id
    check_cols = [eff_group_key, "hard_group_id", "session_cluster_id"]
    if eff_group_key != "split_group_id" and "overlay_group_id" in dev.columns and "overlay_group_id" not in check_cols:
        check_cols.append("overlay_group_id")
    for gcol in check_cols:
        if gcol not in dev.columns:
            continue
        overlap = set(tr[gcol].astype(str)) & set(va[gcol].astype(str))
        if overlap:
            raise AssertionError(f"Fold {held_out_fold} group leakage detected on '{gcol}': {len(overlap)} shared group(s).")

    sa = reader.read_table("policy/split_assignments.parquet")
    if eff_fold_col == "overlay_development_fold":
        sa = sa.merge(
            dev[["instance_id", "overlay_development_fold"]].rename(columns={"overlay_development_fold": "_ov_fold"}),
            on="instance_id",
            how="left",
        )
        sa["development_fold"] = sa["_ov_fold"].fillna(-1).astype(int)
        sa = sa.drop(columns=["_ov_fold"])
    soft_df, soft_meta = extract_fold_soft_overlap_edges(reader, sa, held_out_fold, allowed_roles=roles)
    flagged_val_iids = sorted(soft_df["held_out_instance_id"].astype(str).unique().tolist()) if not soft_df.empty else []

    payload = {
        "held_out_fold": int(held_out_fold),
        "allowed_roles": sorted(roles),
        "group_key": eff_group_key,
        "fold_col": eff_fold_col,
        "train_instance_ids": sorted(tr["instance_id"].astype(str).tolist()),
        "val_instance_ids": sorted(va["instance_id"].astype(str).tolist()),
        "train_split_groups": sorted(tr[eff_group_key].astype(str).unique().tolist()),
        "val_split_groups": sorted(va[eff_group_key].astype(str).unique().tolist()),
        "candidate_overlap_excluded_val_ids": flagged_val_iids,
        "soft_overlap_audit": soft_meta,
    }
    if "overlay_manifest_sha256" in dev.columns:
        ov_shas = sorted({str(x) for x in dev["overlay_manifest_sha256"].dropna().unique() if str(x)})
        if len(ov_shas) == 1:
            payload["overlay_manifest_sha256"] = ov_shas[0]
    payload["manifest_sha256"] = sha256_json(payload)
    return payload


def summarize_cross_target_candidates(manifest_df: pd.DataFrame) -> dict[str, Any]:
    """Report (without enabling!) potential cross-target negative candidates for owner review."""
    pos_by_iid = manifest_df[manifest_df["target_state"] == "1"].groupby("instance_id")["target_id"].apply(set).to_dict()
    cand_rows = 0
    cand_clean = 0
    for r in manifest_df.itertuples(index=False):
        iid = str(r.instance_id)
        tid = str(r.target_id)
        other_pos = pos_by_iid.get(iid, set()) - {tid}
        if not other_pos or str(r.target_state) != "unknown":
            continue
        cand_rows += 1
        also_sp = str(getattr(r, "also_species", "") or "").strip()
        conflict = bool(getattr(r, "provenance_conflict_flag", False)) or bool(
            getattr(r, "has_cross_class_conflict", False)
        )
        screen_ok = bool(r.contamination_screen_complete)
        contam = bool(r.contamination_flagged_for_target)
        if not also_sp and not conflict and screen_ok and not contam and str(r.formal_use_status) == "permitted":
            cand_clean += 1
    return {
        "policy_default_enabled": False,
        "existing_stage9_cross_target_clean_rows": int(
            (
                (manifest_df["negative_stratum"] == "cross_target_weak_negative_clean")
                & manifest_df["clean_negative_eligible"]
            ).sum()
        ),
        "hypothetical_other_target_unknown_rows": cand_rows,
        "hypothetical_heuristic_candidates_without_exclusivity_proof": cand_clean,
        "note": "Disabled by default; absence of also_species is NOT proof of target absence.",
    }
