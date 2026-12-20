"""Stage 6: Indivisible hard/session split grouping, component guard, and split-freeze gate."""

from __future__ import annotations

import logging
import math
import random
from collections import Counter, defaultdict
from typing import Any

import pandas as pd
import pyarrow as pa

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_split_group_id
from biocase_pipeline.io_utils import atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots
from biocase_pipeline.stages.stage4 import _UnionFind

LOGGER = logging.getLogger("biocase_pipeline.stage6")

STAGE6_OUTPUTS = [
    "policy/split_groups.parquet",
    "policy/split_assignments.parquet",
    "facts/cross_split_candidates.parquet",
    "reports/pre_freeze_exclusion_impact.md",
    "reports/split_freeze_decision.md",
    "reports/grouping_feasibility_report.md",
]

SPLIT_GROUPS_SCHEMA = pa.schema(
    [
        ("split_group_id", pa.string()),
        ("member_count", pa.int64()),
        ("hard_group_ids", pa.string()),
        ("session_cluster_ids", pa.string()),
        ("dominant_targets", pa.string()),
        ("all_members_permitted", pa.bool_()),
        ("all_members_model_eligible", pa.bool_()),
        ("has_cross_class_conflict", pa.bool_()),
        ("oversized_component_flag", pa.bool_()),
        ("oversized_reason", pa.string()),
        ("split_eligible", pa.bool_()),
        ("exclusion_reason", pa.string()),
    ]
)

SPLIT_ASSIGNMENTS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("hard_group_id", pa.string()),
        ("session_cluster_id", pa.string()),
        ("split_group_id", pa.string()),
        ("split_role", pa.string()),
        ("development_fold", pa.int64()),
        ("formal_use_status", pa.string()),
        ("possible_overlap_cross_split", pa.bool_()),
        ("assignment_reason", pa.string()),
        ("frozen_version", pa.string()),
    ]
)

CROSS_SPLIT_CANDIDATES_SCHEMA = pa.schema(
    [
        ("link_id", pa.string()),
        ("left_instance_id", pa.string()),
        ("right_instance_id", pa.string()),
        ("left_split_role", pa.string()),
        ("right_split_role", pa.string()),
        ("candidate_type", pa.string()),
        ("score", pa.float64()),
        ("crosses_train_and_locked_test", pa.bool_()),
        ("evidence", pa.string()),
    ]
)


def run_stage6(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 6: hard/session split grouping, component guard, and owner-approved freeze."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 6 verify-only.")
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        for st in ("2", "3", "4", "5a"):
            verify_stage_checksums(
                output_resolved, st, expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
            )
        verify_stage_checksums(
            output_resolved, "6", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )

        sg_df = verify_parquet_schema(output_resolved / "policy/split_groups.parquet", SPLIT_GROUPS_SCHEMA)
        sa_df = verify_parquet_schema(output_resolved / "policy/split_assignments.parquet", SPLIT_ASSIGNMENTS_SCHEMA)
        verify_parquet_schema(output_resolved / "facts/cross_split_candidates.parquet", CROSS_SPLIT_CANDIDATES_SCHEMA)

        if not sg_df["split_group_id"].is_unique:
            raise AssertionError("split_groups.parquet PK is not unique!")
        if not sa_df["instance_id"].is_unique:
            raise AssertionError("split_assignments.parquet PK is not unique!")

        # Enforce zero split_group_id / hard_group_id / session_cluster_id leakage across formal split roles
        formal_roles = set(config.splits.roles)
        allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
        formal_sa = sa_df[sa_df["split_role"].isin(formal_roles)]
        if not formal_sa.empty:
            for col in ("split_group_id", "hard_group_id", "session_cluster_id"):
                if (formal_sa.groupby(col)["split_role"].nunique() > 1).any():
                    raise AssertionError(f"Leakage detected: a {col} crosses multiple split roles!")
            if not formal_sa["formal_use_status"].isin(allowed_statuses).all():
                raise AssertionError("Formal split violation: non-permitted instance entered formal splits!")
            if (sa_df.groupby("split_group_id")["split_role"].nunique() > 1).any():
                raise AssertionError("Leakage detected: a split_group_id mixes formal and excluded roles!")
            if not (sa_df.loc[sa_df["split_role"] == "locked_test", "development_fold"] == -1).all():
                raise AssertionError("locked_test rows must have development_fold == -1!")
            if not (sa_df.loc[sa_df["split_role"] == "excluded", "development_fold"] == -1).all():
                raise AssertionError("excluded rows must have development_fold == -1!")
            if not (sa_df.loc[sa_df["split_role"].isin(["train", "validation"]), "development_fold"] >= 0).all():
                raise AssertionError("train/validation rows must have development_fold >= 0!")
        if not sg_df.empty and (sg_df["split_eligible"] & sg_df["oversized_component_flag"]).any():
            raise AssertionError("grouping_infeasible: oversized split_eligible group present!")

        LOGGER.info("Stage 6 verify-only passed (%d assigned rows, %d split groups).", len(sa_df), len(sg_df))
        return {"status": "verified", "instances": len(sa_df), "split_groups": len(sg_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 6 dry-run: facts/files.parquet not yet generated.")
            return {"status": "dry_run_ok"}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stages 0-5a first.")

    if not dry_run:
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)

    if not dry_run:
        for st in ("2", "3", "4", "5a"):
            verify_stage_checksums(
                output_resolved, st, expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
            )

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        LOGGER.info("Stage 6 dry-run: %d audio instances ready for split grouping.", len(audio_df))
        return {"status": "dry_run_ok", "audio_files": len(audio_df)}

    expected_fp = {"files_signature": files_sig, "config_hash": config_hash}
    if resume and is_stage_completed(output_resolved, "6", expected_fingerprints=expected_fp, verify_checksums=True):
        sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
        LOGGER.info("Stage 6 already completed and frozen (%d rows); skipping.", len(sa_df))
        return {"status": "skipped_completed", "instances": len(sa_df)}

    mark_stage_started(output_resolved, "6", run_id)
    LOGGER.info("Stage 6 [grouping] building split groups across %d audio instances...", len(audio_df))

    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    hg_df = pd.read_parquet(output_resolved / "facts/hard_groups.parquet")
    sc_df = pd.read_parquet(output_resolved / "facts/session_clusters.parquet")
    links_df = pd.read_parquet(output_resolved / "facts/group_links.parquet")
    cmap_df = pd.read_parquet(output_resolved / "facts/canonical_label_map.parquet")

    merged = (
        audio_df[["instance_id", "top_level_category"]]
        .merge(dec_df[["instance_id", "model_eligible"]], on="instance_id", how="left")
        .merge(sm_df[["instance_id", "formal_use_status", "provenance_conflict_flag", "source_site", "raw_source_tag", "raw_session_candidate_key", "cross_split_session_candidate"]], on="instance_id", how="left")
        .merge(hg_df[["instance_id", "hard_group_id", "cross_class_conflict"]], on="instance_id", how="left")
        .merge(sc_df[["instance_id", "session_cluster_id"]], on="instance_id", how="left")
        .merge(cmap_df[["instance_id", "mapped_targets_positive", "has_label_conflict"]], on="instance_id", how="left")
        .sort_values("instance_id")
        .reset_index(drop=True)
    )
    all_ids = merged["instance_id"].tolist()
    by_id = merged.set_index("instance_id").to_dict(orient="index")

    # Build indivisible split_group_id union over hard_groups and session_clusters
    uf = _UnionFind(all_ids)
    by_hg: dict[str, list[str]] = defaultdict(list)
    by_sc: dict[str, list[str]] = defaultdict(list)
    for iid in all_ids:
        by_hg[str(by_id[iid]["hard_group_id"])].append(iid)
        by_sc[str(by_id[iid]["session_cluster_id"])].append(iid)
    for members in list(by_hg.values()) + list(by_sc.values()):
        for m in members[1:]:
            uf.union(members[0], m)

    comp_members: dict[str, list[str]] = defaultdict(list)
    for iid in all_ids:
        comp_members[uf.find(iid)].append(iid)

    # Target-class instance counts for 5% component guard
    target_counts: Counter[str] = Counter()
    for iid in all_ids:
        pos_str = str(by_id[iid].get("mapped_targets_positive") or "")
        for t in [x for x in pos_str.split(";") if x]:
            target_counts[t] += 1

    guard = config.splits.component_guard
    max_overall = int(guard.max_instances_overall)
    max_frac = float(guard.max_fraction_of_any_target_class)

    sg_rows: list[dict[str, Any]] = []
    iid_to_sg: dict[str, str] = {}
    sg_info: dict[str, dict[str, Any]] = {}
    infeasible_eligible_groups: list[str] = []

    for _, members in sorted(comp_members.items()):
        m_sorted = sorted(members)
        sg_id = make_split_group_id(m_sorted)
        for m in m_sorted:
            iid_to_sg[m] = sg_id

        hg_set = sorted({str(by_id[m]["hard_group_id"]) for m in m_sorted})
        sc_set = sorted({str(by_id[m]["session_cluster_id"]) for m in m_sorted})
        t_counts_grp: Counter[str] = Counter()
        for m in m_sorted:
            for t in [x for x in str(by_id[m].get("mapped_targets_positive") or "").split(";") if x]:
                t_counts_grp[t] += 1

        site_counts = Counter(str(by_id[m].get("source_site") or "unknown") for m in m_sorted)
        dom_site = sorted(site_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        all_perm = all(str(by_id[m]["formal_use_status"]) in set(config.formal_use.allowed_statuses_for_formal_splits) for m in m_sorted)
        all_elig = all(bool(by_id[m]["model_eligible"]) for m in m_sorted)
        has_conflict = any(
            bool(by_id[m].get("cross_class_conflict")) or bool(by_id[m].get("has_label_conflict")) for m in m_sorted
        )

        reasons_ov: list[str] = []
        if len(m_sorted) > max_overall:
            reasons_ov.append(f"size={len(m_sorted)}>{max_overall}")
        for t, cnt_g in t_counts_grp.items():
            tot_t = max(1, target_counts[t])
            if (cnt_g / tot_t) > max_frac and len(m_sorted) > 1:
                reasons_ov.append(f"target_{t}={cnt_g}/{tot_t}>{max_frac:.2%}")
        oversized = bool(reasons_ov)

        excl_reasons: list[str] = []
        if not all_perm:
            statuses = sorted({str(by_id[m]["formal_use_status"]) for m in m_sorted if str(by_id[m]["formal_use_status"]) != "permitted"})
            excl_reasons.append(f"non_permitted_formal_use:{','.join(statuses)}")
        if not all_elig:
            excl_reasons.append("ineligible_audio_integrity")
        if has_conflict:
            excl_reasons.append("cross_class_or_label_conflict")
        if oversized:
            excl_reasons.append(f"grouping_infeasible:{';'.join(reasons_ov)}")

        split_eligible = len(excl_reasons) == 0
        if all_perm and all_elig and not has_conflict and oversized:
            infeasible_eligible_groups.append(sg_id)

        row_dict = {
            "split_group_id": sg_id,
            "member_count": int(len(m_sorted)),
            "hard_group_ids": ";".join(hg_set),
            "session_cluster_ids": ";".join(sc_set),
            "dominant_targets": ";".join(sorted(t_counts_grp.keys())) if t_counts_grp else "none_or_unknown",
            "all_members_permitted": all_perm,
            "all_members_model_eligible": all_elig,
            "has_cross_class_conflict": has_conflict,
            "oversized_component_flag": oversized,
            "oversized_reason": ";".join(reasons_ov),
            "split_eligible": split_eligible,
            "exclusion_reason": ";".join(excl_reasons),
        }
        sg_rows.append(row_dict)
        sg_info[sg_id] = {**row_dict, "members": m_sorted, "targets": set(t_counts_grp.keys()), "dominant_source_site": dom_site}

    sg_df = pd.DataFrame(sg_rows, columns=[f.name for f in SPLIT_GROUPS_SCHEMA]).sort_values("split_group_id").reset_index(drop=True)
    write_parquet(sg_df, output_resolved / "policy/split_groups.parquet", schema=SPLIT_GROUPS_SCHEMA)

    # Check freeze gate preconditions
    sp = config.splits
    blockers: list[str] = []
    if config.config_status != "owner_approved":
        blockers.append(f"config_status is '{config.config_status}', expected 'owner_approved'")
    if sp.train_fraction is None or sp.validation_fraction is None or sp.locked_test_fraction is None:
        blockers.append("splits train_fraction/validation_fraction/locked_test_fraction must all be set (non-null)")
    else:
        frac_sum = float(sp.train_fraction) + float(sp.validation_fraction) + float(sp.locked_test_fraction)
        if not math.isclose(frac_sum, 1.0, abs_tol=1e-5):
            blockers.append(f"split fractions sum to {frac_sum:.6f}, expected 1.0")
    if sp.random_seed is None:
        blockers.append("splits.random_seed must be set (non-null)")
    if sp.development_fold_count is None or int(sp.development_fold_count) < 2:
        blockers.append("splits.development_fold_count must be set and >= 2 before freeze")
    if infeasible_eligible_groups:
        blockers.append(
            f"grouping_infeasible: {len(infeasible_eligible_groups)} oversized component(s) violate component_guard"
        )
    eligible_sgs = [sg_id for sg_id, info in sg_info.items() if info["split_eligible"]]
    if not eligible_sgs:
        blockers.append("zero split_eligible groups (no permitted, eligible, conflict-free instances)")

    # Write pre-freeze exclusion impact & feasibility reports before enforcing freeze gate
    excl_cnt = int((~sg_df["split_eligible"]).sum()) if not sg_df.empty else 0
    elig_cnt = int(sg_df["split_eligible"].sum()) if not sg_df.empty else 0
    excl_inst_cnt = sum(sg_info[s]["member_count"] for s, info in sg_info.items() if not info["split_eligible"])
    elig_inst_cnt = sum(sg_info[s]["member_count"] for s, info in sg_info.items() if info["split_eligible"])

    pre_freeze_md = "\n".join(
        [
            "# BioCASE Stage 6 Pre-Freeze Exclusion Impact Report",
            "",
            f"- **Total Audio Instances:** {len(all_ids)}",
            f"- **Total Split Groups:** {len(sg_df)}",
            f"- **Eligible Split Groups:** {elig_cnt} ({elig_inst_cnt} instances)",
            f"- **Excluded Split Groups:** {excl_cnt} ({excl_inst_cnt} instances)",
            f"- **Oversized Eligible Components (`grouping_infeasible`):** {len(infeasible_eligible_groups)}",
            "",
        ]
    )
    atomic_write_text(output_resolved / "reports/pre_freeze_exclusion_impact.md", pre_freeze_md)

    if blockers:
        freeze_md = "\n".join(
            [
                "# BioCASE Stage 6 Split-Freeze Decision (BLOCKED)",
                "",
                "Formal split freeze is **blocked** because the following requirements are unmet:",
                "",
                *[f"- {b}" for b in blockers],
                "",
            ]
        )
        atomic_write_text(output_resolved / "reports/split_freeze_decision.md", freeze_md)
        atomic_write_text(
            output_resolved / "reports/grouping_feasibility_report.md",
            "# BioCASE Stage 6 Grouping Feasibility Report\n\nFreeze blocked; see `split_freeze_decision.md`.\n",
        )
        raise RuntimeError("Stage 6 freeze gate blocked: " + "; ".join(blockers))

    # Deterministic per-stratum (target signature x source site) split allocation at split_group_id granularity.
    rng = random.Random(int(sp.random_seed))
    fracs = {
        "train": float(sp.train_fraction),
        "validation": float(sp.validation_fraction),
        "locked_test": float(sp.locked_test_fraction),
    }
    active_roles = tuple(r for r in ("train", "validation", "locked_test") if fracs[r] > 0.0)
    if not active_roles:
        raise RuntimeError("Stage 6 split fractions must assign positive share to at least one role.")

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sg_id in sorted(eligible_sgs):
        key = (str(sg_info[sg_id]["dominant_targets"]), str(sg_info[sg_id]["dominant_source_site"]))
        strata[key].append(sg_id)

    sg_role: dict[str, str] = {}
    role_counts: Counter[str] = Counter()
    total_elig_inst = max(1, elig_inst_cnt)

    for key in sorted(strata.keys()):
        grp_list = list(strata[key])
        rng.shuffle(grp_list)
        # Allocate larger components first (preserving shuffled tie-breaking) to reduce overshoot.
        grp_list.sort(key=lambda sg: sg_info[sg]["member_count"], reverse=True)
        stratum_total = max(1, sum(sg_info[sg]["member_count"] for sg in grp_list))
        stratum_role_counts: Counter[str] = Counter()
        for sg_id in grp_list:
            m_cnt = sg_info[sg_id]["member_count"]
            best_role = max(
                active_roles,
                key=lambda r: (
                    fracs[r] * stratum_total - stratum_role_counts[r],
                    fracs[r] * total_elig_inst - role_counts[r],
                    r == "train",
                ),
            )
            sg_role[sg_id] = best_role
            stratum_role_counts[best_role] += m_cnt
            role_counts[best_role] += m_cnt

    # Assign target/source-stratified grouped development folds for train + validation groups
    k_folds = int(sp.development_fold_count)
    sg_fold: dict[str, int] = {}
    fold_cursor = 0
    for key in sorted(strata.keys()):
        dev_in_stratum = [sg for sg in strata[key] if sg_role.get(sg) in {"train", "validation"}]
        rng.shuffle(dev_in_stratum)
        for sg in dev_in_stratum:
            sg_fold[sg] = fold_cursor % k_folds
            fold_cursor += 1

    # Detect soft / RW cross-split candidate edges crossing train/val and locked_test
    cross_cand_rows: list[dict[str, Any]] = []
    cross_overlap_iids: set[str] = set()
    if not links_df.empty:
        soft_links = links_df[links_df["relation_type"] == "soft"]
        for _, lr in soft_links.iterrows():
            a, b = str(lr["left_instance_id"]), str(lr["right_instance_id"])
            ra = sg_role.get(iid_to_sg.get(a, ""), "excluded")
            rb = sg_role.get(iid_to_sg.get(b, ""), "excluded")
            cross_tl = ({ra, rb} == {"train", "locked_test"}) or ({ra, rb} == {"validation", "locked_test"})
            if ra != rb and ra != "excluded" and rb != "excluded":
                cross_cand_rows.append(
                    {
                        "link_id": str(lr["link_id"]),
                        "left_instance_id": a,
                        "right_instance_id": b,
                        "left_split_role": ra,
                        "right_split_role": rb,
                        "candidate_type": str(lr["method"]),
                        "score": float(lr["score"]),
                        "crosses_train_and_locked_test": bool(cross_tl),
                        "evidence": str(lr["evidence"]),
                    }
                )
                if cross_tl:
                    cross_overlap_iids.update((a, b))

    # Also record RW session candidates crossing splits
    rw_sess = merged[merged["cross_split_session_candidate"] == True]  # noqa: E712
    if not rw_sess.empty:
        by_rw_key: dict[str, list[str]] = defaultdict(list)
        for _, rr in rw_sess.iterrows():
            skey = str(rr.get("raw_session_candidate_key") or "")
            if skey:
                by_rw_key[skey].append(str(rr["instance_id"]))
        for skey, iids in by_rw_key.items():
            roles_present = {sg_role.get(iid_to_sg.get(i, ""), "excluded") for i in iids}
            roles_formal = roles_present & {"train", "validation", "locked_test"}
            if len(roles_formal) > 1 and "locked_test" in roles_formal:
                for i in iids:
                    cross_overlap_iids.add(i)

    frozen_ver = f"frozen_{config.dataset_version}_{config_hash[:12]}"
    sa_rows: list[dict[str, Any]] = []
    for iid in all_ids:
        rec = by_id[iid]
        sg_id = iid_to_sg[iid]
        info = sg_info[sg_id]
        if info["split_eligible"]:
            role = sg_role[sg_id]
            fold = int(sg_fold.get(sg_id, -1))
            reason = f"assigned_by_split_group:{info['dominant_targets']}"
        else:
            role = "excluded"
            fold = -1
            reason = info["exclusion_reason"]

        sa_rows.append(
            {
                "instance_id": iid,
                "hard_group_id": str(rec["hard_group_id"]),
                "session_cluster_id": str(rec["session_cluster_id"]),
                "split_group_id": sg_id,
                "split_role": role,
                "development_fold": fold,
                "formal_use_status": str(rec["formal_use_status"]),
                "possible_overlap_cross_split": iid in cross_overlap_iids,
                "assignment_reason": reason,
                "frozen_version": frozen_ver,
            }
        )

    sa_df = pd.DataFrame(sa_rows, columns=[f.name for f in SPLIT_ASSIGNMENTS_SCHEMA]).sort_values("instance_id").reset_index(drop=True)
    cc_df = pd.DataFrame(cross_cand_rows, columns=[f.name for f in CROSS_SPLIT_CANDIDATES_SCHEMA])

    write_parquet(sa_df, output_resolved / "policy/split_assignments.parquet", schema=SPLIT_ASSIGNMENTS_SCHEMA)
    write_parquet(cc_df, output_resolved / "facts/cross_split_candidates.parquet", schema=CROSS_SPLIT_CANDIDATES_SCHEMA)

    # Check per-target and per-source support feasibility across split roles
    feas_lines = [
        "# BioCASE Stage 6 Grouping & Split Feasibility Report",
        "",
        "## Per-Target Role Balance",
        "",
        "| Target | Train Groups (Inst) | Val Groups (Inst) | Locked-Test Groups (Inst) | Feasible |",
        "|---|---:|---:|---:|---|",
    ]
    infeasible_targets: list[str] = []
    for t in config.labels.target_ids:
        rc_t: Counter[str] = Counter()
        ri_t: Counter[str] = Counter()
        for sg_id in eligible_sgs:
            if t in sg_info[sg_id]["targets"]:
                r_name = sg_role[sg_id]
                rc_t[r_name] += 1
                ri_t[r_name] += sg_info[sg_id]["member_count"]
        ok_t = all((rc_t[r] > 0) for r in active_roles)
        if not ok_t:
            infeasible_targets.append(t)
        feas_lines.append(
            f"| `{t}` | {rc_t['train']} ({ri_t['train']}) | {rc_t['validation']} ({ri_t['validation']}) | {rc_t['locked_test']} ({ri_t['locked_test']}) | `{ok_t}` |"
        )
    feas_lines.extend(
        [
            "",
            "## Per-Source Site Role Balance",
            "",
            "| Source Site | Train Groups (Inst) | Val Groups (Inst) | Locked-Test Groups (Inst) |",
            "|---|---:|---:|---:|",
        ]
    )
    all_sites = sorted({str(sg_info[sg_id]["dominant_source_site"]) for sg_id in eligible_sgs})
    for ssite in all_sites:
        sc_t: Counter[str] = Counter()
        si_t: Counter[str] = Counter()
        for sg_id in eligible_sgs:
            if sg_info[sg_id]["dominant_source_site"] == ssite:
                r_name = sg_role[sg_id]
                sc_t[r_name] += 1
                si_t[r_name] += sg_info[sg_id]["member_count"]
        feas_lines.append(
            f"| `{ssite}` | {sc_t['train']} ({si_t['train']}) | {sc_t['validation']} ({si_t['validation']}) | {sc_t['locked_test']} ({si_t['locked_test']}) |"
        )
    atomic_write_text(output_resolved / "reports/grouping_feasibility_report.md", "\n".join(feas_lines) + "\n")

    freeze_decision_md = "\n".join(
        [
            "# BioCASE Stage 6 Split-Freeze Decision (FROZEN)",
            "",
            f"- **Frozen Version:** `{frozen_ver}`",
            f"- **Config Status:** `{config.config_status}`",
            f"- **Seed:** `{sp.random_seed}`",
            f"- **Train / Validation / Locked-Test Instances:** {role_counts['train']} / {role_counts['validation']} / {role_counts['locked_test']}",
            f"- **Excluded Instances:** {excl_inst_cnt}",
            f"- **Cross-Split Soft Overlap Candidates:** {len(cc_df)}",
            f"- **Targets Missing Full Role Support:** {infeasible_targets or 'none'}",
            "",
        ]
    )
    atomic_write_text(output_resolved / "reports/split_freeze_decision.md", freeze_decision_md)

    metrics = {
        "instances": len(sa_df),
        "split_groups": len(sg_df),
        "eligible_split_groups": len(eligible_sgs),
        "train_instances": int(role_counts["train"]),
        "validation_instances": int(role_counts["validation"]),
        "locked_test_instances": int(role_counts["locked_test"]),
        "excluded_instances": int(excl_inst_cnt),
        "cross_split_candidates": int(len(cc_df)),
    }
    mark_stage_completed(
        output_resolved, "6", run_id, outputs=STAGE6_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 6 frozen and completed: %s", metrics)
    return {"status": "completed", **metrics}
