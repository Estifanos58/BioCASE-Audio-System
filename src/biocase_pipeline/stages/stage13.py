"""Stage 13: Final structural release validation, checksums manifest, dataset card, and limitations report."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from biocase_pipeline import __version__
from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    get_git_commit,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    utc_now_iso,
    verify_inventoried_files_integrity,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import sha256_file
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_json, atomic_write_text
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage13")

REQUIRED_UPSTREAM_STAGES = ("0", "1", "2", "3", "4", "5a", "6", "7", "5b", "8", "9", "10", "11", "12")

STAGE13_OUTPUTS = [
    "release/dataset_card.md",
    "release/limitations_and_claims.md",
    "release/final_audit_report.md",
    "release/dataset_v1_schema.md",
    "release/release_validation.json",
    "release/release_manifest.json",
    "release/checksums.sha256",
]


def _check_unique(df: pd.DataFrame, col: str, name: str) -> tuple[bool, str]:
    if col not in df.columns:
        return False, f"{name} missing column {col}"
    ok = bool(df[col].is_unique)
    return ok, f"{name}.{col} unique={ok} (rows={len(df)})"


def _check_unique_composite(df: pd.DataFrame, cols: list[str], name: str) -> tuple[bool, str]:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return False, f"{name} missing columns {missing}"
    ok = not bool(df.duplicated(subset=cols).any())
    return ok, f"{name}({','.join(cols)}) unique={ok} (rows={len(df)})"


def run_stage13(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 13: end-to-end structural validation gates and release bundle emission."""
    dataset_resolved, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 13 verify-only.")
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        for req in REQUIRED_UPSTREAM_STAGES:
            verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "13", expected_fingerprints=expected_fp)
        verify_inventoried_files_integrity(files_df, dataset_resolved)
        val_json_p = output_resolved / "release/release_validation.json"
        val_data = json.loads(val_json_p.read_text(encoding="utf-8"))
        if not val_data.get("overall_passed"):
            raise AssertionError(f"Release validation previously recorded failure: {val_data}")
        manifest_p = output_resolved / "release/release_manifest.json"
        manifest_data = json.loads(manifest_p.read_text(encoding="utf-8"))
        if not manifest_data.get("overall_passed"):
            raise AssertionError("release_manifest.json overall_passed is not True!")
        if manifest_data.get("config_hash") != config_hash:
            raise AssertionError("release_manifest.json config_hash mismatch!")
        if manifest_data.get("files_signature") != files_sig:
            raise AssertionError("release_manifest.json files_signature mismatch!")
        sha_p = output_resolved / "release/checksums.sha256"
        for line in sha_p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            digest, rel = s.split("  ", 1)
            target = output_resolved / rel
            if not target.exists():
                raise FileNotFoundError(f"Release checksum artifact missing: {rel}")
            if sha256_file(target) != digest:
                raise AssertionError(f"Release checksum mismatch for {rel}")
        return {
            "status": "verified",
            "overall_passed": True,
            "gates_checked": len(val_data.get("gates", {})),
            "artifacts_verified": len(manifest_data.get("artifacts_sha256", {})),
        }

    for req in REQUIRED_UPSTREAM_STAGES:
        if not is_stage_completed(output_resolved, req):
            raise RuntimeError(f"Stage 13 requires Stage {req} to be completed first.")
        verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
    }

    if resume and is_stage_completed(output_resolved, "13", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "13", expected_fingerprints=expected_fp)
        return {"status": "skipped_resume", "overall_passed": True}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {"status": "dry_run", "audio_instances": len(audio_df), "upstream_stages": list(REQUIRED_UPSTREAM_STAGES)}

    mark_stage_started(output_resolved, "13", run_id)

    # Load all generated Parquet tables across Stages 1-12
    fh_df = pd.read_parquet(output_resolved / "facts/file_hashes.parquet")
    ft_df = pd.read_parquet(output_resolved / "facts/folder_taxonomy.parquet")
    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    sh_df = pd.read_parquet(output_resolved / "facts/signal_health.parquet")
    st_df = pd.read_parquet(output_resolved / "facts/stereo_diagnostics.parquet")
    dup_df = pd.read_parquet(output_resolved / "facts/duplicate_analysis_manifest.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    sr_df = pd.read_parquet(output_resolved / "facts/source_recordings.parquet")
    la_df = pd.read_parquet(output_resolved / "facts/license_attribution.parquet")
    up_df = pd.read_parquet(output_resolved / "facts/unresolved_provenance.parquet")
    de_df = pd.read_parquet(output_resolved / "facts/duplicate_exact.parquet")
    dc_df = pd.read_parquet(output_resolved / "facts/duplicate_candidates.parquet")
    gl_df = pd.read_parquet(output_resolved / "facts/group_links.parquet")
    hg_df = pd.read_parquet(output_resolved / "facts/hard_groups.parquet")
    sc_df = pd.read_parquet(output_resolved / "facts/session_clusters.parquet")
    sga_df = pd.read_parquet(output_resolved / "facts/soft_group_attributes.parquet")
    ev_df = pd.read_parquet(output_resolved / "facts/label_evidence.parquet")
    cmap_df = pd.read_parquet(output_resolved / "facts/canonical_label_map.parquet")
    tl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")
    rev_df = pd.read_parquet(output_resolved / "policy/review_items.parquet")
    sg_df = pd.read_parquet(output_resolved / "policy/split_groups.parquet")
    sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
    cs_df = pd.read_parquet(output_resolved / "facts/cross_split_candidates.parquet")
    can_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
    mev_df = pd.read_parquet(output_resolved / "facts/model_evidence.parquet")
    scr_df = pd.read_parquet(output_resolved / "facts/model_screen_summary.parquet")
    conc_df = pd.read_parquet(output_resolved / "facts/model_concordance.parquet")
    cont_df = pd.read_parquet(output_resolved / "facts/target_contamination_candidates.parquet")
    act_int_df = pd.read_parquet(output_resolved / "facts/activity_intervals.parquet")
    act_sum_df = pd.read_parquet(output_resolved / "facts/activity_summary.parquet")
    neg_df = pd.read_parquet(output_resolved / "policy/negative_strata.parquet")
    el_df = pd.read_parquet(output_resolved / "policy/window_eligibility.parquet")
    idx_df = pd.read_parquet(output_resolved / "policy/evaluation_window_index.parquet")
    wtl_df = pd.read_parquet(output_resolved / "policy/window_target_labels.parquet")
    swl_df = pd.read_parquet(output_resolved / "policy/silver_window_labels.parquet")
    shrt_df = pd.read_parquet(output_resolved / "facts/shortcut_features.parquet")
    probe_df = pd.read_parquet(output_resolved / "facts/shortcut_probe_results.parquet")
    pool_df = pd.read_parquet(output_resolved / "derived/augmentation_pool_manifest.parquet")

    gates: dict[str, dict[str, Any]] = {}

    # Gate 1: Source files immutability
    LOGGER.info("Stage 13 [gate 1/8] verifying source immutability across %d files...", len(files_df))
    try:
        verify_inventoried_files_integrity(files_df, dataset_resolved)
        gates["source_immutability"] = {"passed": True, "detail": f"Verified {len(files_df)} source entries unchanged."}
    except Exception as exc:
        gates["source_immutability"] = {"passed": False, "detail": str(exc)}
    LOGGER.info("Stage 13 [gate 1/8] source_immutability passed=%s", gates["source_immutability"]["passed"])

    # Gate 2: Primary key uniqueness
    pk_checks = [
        _check_unique(files_df, "instance_id", "files"),
        _check_unique(fh_df, "instance_id", "file_hashes"),
        _check_unique(dec_df, "instance_id", "decode_results"),
        _check_unique(meas_df, "instance_id", "audio_measurements"),
        _check_unique(sh_df, "instance_id", "signal_health"),
        _check_unique(st_df, "instance_id", "stereo_diagnostics"),
        _check_unique(dup_df, "instance_id", "duplicate_analysis_manifest"),
        _check_unique(ft_df, "folder_path", "folder_taxonomy"),
        _check_unique(sm_df, "source_metadata_id", "source_metadata"),
        _check_unique(sm_df, "instance_id", "source_metadata"),
        _check_unique(sr_df, "recording_id", "source_recordings"),
        _check_unique(la_df, "instance_id", "license_attribution"),
        _check_unique(de_df, "link_id", "duplicate_exact"),
        _check_unique(dc_df, "link_id", "duplicate_candidates"),
        _check_unique(gl_df, "link_id", "group_links"),
        _check_unique(cs_df, "link_id", "cross_split_candidates"),
        _check_unique(hg_df, "instance_id", "hard_groups"),
        _check_unique(sc_df, "instance_id", "session_clusters"),
        _check_unique(sga_df, "instance_id", "soft_group_attributes"),
        _check_unique(ev_df, "evidence_id", "label_evidence"),
        _check_unique(cmap_df, "instance_id", "canonical_label_map"),
        _check_unique(tl_df, "target_label_id", "target_labels"),
        _check_unique(rev_df, "review_item_id", "review_items"),
        _check_unique(sg_df, "split_group_id", "split_groups"),
        _check_unique(sa_df, "instance_id", "split_assignments"),
        _check_unique(can_df, "derivative_id", "canonical_audio_manifest"),
        _check_unique(mev_df, "model_evidence_id", "model_evidence"),
        _check_unique_composite(scr_df, ["instance_id", "model_name"], "model_screen_summary"),
        _check_unique_composite(conc_df, ["instance_id", "target_id"], "model_concordance"),
        _check_unique_composite(cont_df, ["instance_id", "target_id"], "target_contamination_candidates"),
        _check_unique(act_int_df, "activity_id", "activity_intervals"),
        _check_unique(act_sum_df, "instance_id", "activity_summary"),
        _check_unique(neg_df, "negative_record_id", "negative_strata"),
        _check_unique_composite(el_df, ["instance_id", "window_length_s", "is_teacher_only_view"], "window_eligibility"),
        _check_unique(idx_df, "window_id", "evaluation_window_index"),
        _check_unique(wtl_df, "target_label_id", "window_target_labels"),
        _check_unique(swl_df, "silver_label_id", "silver_window_labels"),
        _check_unique(shrt_df, "instance_id", "shortcut_features"),
    ]
    pk_ok = all(ok for ok, _ in pk_checks)
    gates["primary_key_uniqueness"] = {
        "passed": pk_ok,
        "detail": "; ".join(msg for ok, msg in pk_checks if not ok) if not pk_ok else f"All {len(pk_checks)} PK checks passed.",
    }

    # Gate 3: Foreign keys & zero non-audio contamination across ALL Stage 1-12 tables
    all_iids = set(files_df["instance_id"].astype(str))
    audio_iids = set(audio_df["instance_id"].astype(str))
    non_audio_iids = set(files_df.loc[~files_df["is_audio"], "instance_id"].astype(str))
    fk_tables = [
        ("decode_results", dec_df),
        ("audio_measurements", meas_df),
        ("signal_health", sh_df),
        ("stereo_diagnostics", st_df),
        ("duplicate_analysis_manifest", dup_df),
        ("source_metadata", sm_df),
        ("license_attribution", la_df),
        ("hard_groups", hg_df),
        ("session_clusters", sc_df),
        ("soft_group_attributes", sga_df),
        ("label_evidence", ev_df),
        ("canonical_label_map", cmap_df),
        ("split_assignments", sa_df),
        ("canonical_audio_manifest", can_df),
        ("model_evidence", mev_df),
        ("model_screen_summary", scr_df),
        ("model_concordance", conc_df),
        ("target_contamination_candidates", cont_df),
        ("activity_intervals", act_int_df),
        ("activity_summary", act_sum_df),
        ("negative_strata", neg_df),
        ("window_eligibility", el_df),
        ("evaluation_window_index", idx_df),
        ("window_target_labels", wtl_df),
        ("silver_window_labels", swl_df),
        ("shortcut_features", shrt_df),
        ("augmentation_pool_manifest", pool_df),
    ]
    fk_errors: list[str] = []
    for tname, df_t in fk_tables:
        if df_t.empty:
            continue
        col_vals = set(df_t["instance_id"].astype(str))
        if not col_vals.issubset(audio_iids):
            fk_errors.append(f"{tname} has unknown instance_id")
        if col_vals & non_audio_iids:
            fk_errors.append(f"{tname} contains non-audio instance_id")

    if not ft_df.empty and not set(ft_df["folder_path"].astype(str)).issubset(set(files_df["folder_path"].astype(str))):
        fk_errors.append("folder_taxonomy.folder_path missing in files")

    for tname, df_all in [("file_hashes", fh_df), ("unresolved_provenance", up_df)]:
        if not df_all.empty and not set(df_all["instance_id"].astype(str)).issubset(all_iids):
            fk_errors.append(f"{tname}.instance_id missing in files")

    for tname, df_pair in [
        ("duplicate_exact", de_df),
        ("duplicate_candidates", dc_df),
        ("group_links", gl_df),
        ("cross_split_candidates", cs_df),
    ]:
        if not df_pair.empty:
            if not set(df_pair["left_instance_id"].astype(str)).issubset(audio_iids):
                fk_errors.append(f"{tname}.left_instance_id invalid")
            if not set(df_pair["right_instance_id"].astype(str)).issubset(audio_iids):
                fk_errors.append(f"{tname}.right_instance_id invalid")

    if not sm_df.empty and set(sm_df["recording_id"].astype(str)) != set(sr_df["recording_id"].astype(str)):
        fk_errors.append("source_metadata.recording_id set does not match source_recordings.recording_id")
    if not sr_df.empty and not set(sr_df["instance_id"].astype(str)).issubset(audio_iids):
        fk_errors.append("source_recordings.instance_id invalid")
    if not sa_df.empty and not set(sa_df["hard_group_id"].astype(str)).issubset(set(hg_df["hard_group_id"].astype(str))):
        fk_errors.append("split_assignments.hard_group_id missing in hard_groups")
    if not sa_df.empty and not set(sa_df["session_cluster_id"].astype(str)).issubset(set(sc_df["session_cluster_id"].astype(str))):
        fk_errors.append("split_assignments.session_cluster_id missing in session_clusters")
    if not tl_df.empty:
        rec_tl = tl_df[tl_df["label_scope"] == "recording"]
        if not set(rec_tl["entity_id"].astype(str)).issubset(audio_iids):
            fk_errors.append("target_labels(recording).entity_id invalid")
    if not rev_df.empty and not set(rev_df["entity_id"].astype(str)).issubset(all_iids | set(sg_df["split_group_id"].astype(str))):
        fk_errors.append("review_items.entity_id missing in files/split_groups")

    sg_ids = set(sg_df["split_group_id"].astype(str))
    win_ids = set(idx_df["window_id"].astype(str))
    if not set(sa_df["split_group_id"].astype(str)).issubset(sg_ids):
        fk_errors.append("split_assignments.split_group_id missing in split_groups")
    if not idx_df.empty and not set(idx_df["split_group_id"].astype(str)).issubset(sg_ids):
        fk_errors.append("evaluation_window_index.split_group_id missing in split_groups")
    if not pool_df.empty and not set(pool_df["split_group_id"].astype(str)).issubset(sg_ids):
        fk_errors.append("augmentation_pool_manifest.split_group_id missing in split_groups")
    if not wtl_df.empty and not set(wtl_df["entity_id"].astype(str)).issubset(win_ids):
        fk_errors.append("window_target_labels.entity_id missing in evaluation_window_index.window_id")
    if not swl_df.empty and not set(swl_df["window_id"].astype(str)).issubset(win_ids):
        fk_errors.append("silver_window_labels.window_id missing in evaluation_window_index.window_id")

    gates["foreign_keys_and_audio_only"] = {
        "passed": len(fk_errors) == 0,
        "detail": "; ".join(fk_errors) if fk_errors else f"All {len(fk_tables) + 10} FK/table checks passed cleanly.",
    }

    # Gate 4: Split exclusivity, formal_use_status, component guard, and Stage 11 locked_test isolation
    allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
    formal_roles = set(config.splits.roles)
    formal_sa = sa_df[sa_df["split_role"].isin(formal_roles)]
    split_errors: list[str] = []
    if config.config_status != "owner_approved":
        split_errors.append(f"config_status is '{config.config_status}', expected 'owner_approved'")
    if formal_sa.empty:
        split_errors.append("No permitted instances assigned to formal splits")
    else:
        if not formal_sa["formal_use_status"].isin(allowed_statuses).all():
            split_errors.append("Non-permitted instance found in formal splits")
        if (formal_sa.groupby("split_group_id")["split_role"].nunique() > 1).any():
            split_errors.append("split_group_id crosses formal split roles")
        if (sa_df.groupby("split_group_id")["split_role"].nunique() > 1).any():
            split_errors.append("split_group_id mixes formal and excluded split roles")
        if (formal_sa.groupby("hard_group_id")["split_role"].nunique() > 1).any():
            split_errors.append("hard_group_id crosses formal split roles")
        if (formal_sa.groupby("session_cluster_id")["split_role"].nunique() > 1).any():
            split_errors.append("session_cluster_id crosses formal split roles")
        if not (sa_df.loc[sa_df["split_role"] == "locked_test", "development_fold"] == -1).all():
            split_errors.append("locked_test row has development_fold != -1")
        if not (sa_df.loc[sa_df["split_role"] == "excluded", "development_fold"] == -1).all():
            split_errors.append("excluded row has development_fold != -1")
        dev_sa = sa_df[sa_df["split_role"].isin(["train", "validation"])]
        if not dev_sa.empty:
            if not (dev_sa["development_fold"] >= 0).all():
                split_errors.append("train/validation row has negative development_fold")
            if (dev_sa.groupby("split_group_id")["development_fold"].nunique() > 1).any():
                split_errors.append("split_group_id crosses development_fold values")
    if not sg_df.empty and (sg_df["split_eligible"] & sg_df["oversized_component_flag"]).any():
        split_errors.append("Oversized split_eligible component violates component_guard")
    n_locked_actual = int((sa_df["split_role"] == "locked_test").sum())
    n_dev_actual = int(sa_df["split_role"].isin(["train", "validation"]).sum())
    if probe_df.empty or "locked_test_excluded" not in probe_df.columns or not bool(probe_df["locked_test_excluded"].all()):
        split_errors.append("Stage 11 shortcut_probe_results missing locked_test_excluded=True verification")
    else:
        if "n_locked_test_excluded" in probe_df.columns and not (probe_df["n_locked_test_excluded"] == n_locked_actual).all():
            split_errors.append("Stage 11 n_locked_test_excluded does not match split_assignments locked_test count")
        if (probe_df["n_instances"] > n_dev_actual).any():
            split_errors.append("Stage 11 probe n_instances exceeds permitted train+validation count")
    gates["split_exclusivity_and_formal_use"] = {
        "passed": len(split_errors) == 0,
        "detail": "; ".join(split_errors) if split_errors else f"Zero leakage across {len(formal_sa)} permitted split assignments and Stage 11 locked_test excluded.",
    }

    # Gate 5: Three-state label contract, evidence lineage & silver non-fabrication contract
    lbl_errors: list[str] = []
    allowed_states = {"1", "0", "unknown"}
    if not set(tl_df["state"].astype(str)).issubset(allowed_states):
        lbl_errors.append("target_labels contains invalid state")
    if not wtl_df.empty and not set(wtl_df["state"].astype(str)).issubset(allowed_states):
        lbl_errors.append("window_target_labels contains invalid state")
    if not swl_df.empty and not set(swl_df["silver_state"].astype(str)).issubset(allowed_states):
        lbl_errors.append("silver_window_labels contains invalid silver_state")

    ev_id_set = set(ev_df["evidence_id"].astype(str))
    missing_ev_refs = 0
    for ev_str in tl_df["evidence_ids"].dropna().astype(str):
        for eid in [part.strip() for part in ev_str.split(";") if part.strip()]:
            if eid not in ev_id_set:
                missing_ev_refs += 1
    if missing_ev_refs:
        lbl_errors.append(f"target_labels references {missing_ev_refs} missing label_evidence IDs")

    if not scr_df.empty and (scr_df["model_exposure"].astype(str) == "external_pretrained").any():
        lbl_errors.append("model_screen_summary still uses placeholder external_pretrained exposure")
    if not mev_df.empty and (mev_df["model_exposure"].astype(str) == "external_pretrained").any():
        lbl_errors.append("model_evidence still uses placeholder external_pretrained exposure")

    if not tl_df["label_weight"].isna().all():
        lbl_errors.append("target_labels.label_weight must remain null")
    if not (tl_df["weight_policy"] == config.labels.weight_policy_default).all():
        lbl_errors.append("target_labels.weight_policy altered")
    wn_rows = tl_df[tl_df["weak_negative_eligible"]]
    if not wn_rows.empty and not (wn_rows["loss_mask"] == 0).all():
        lbl_errors.append("weak_negative_eligible row has non-zero loss_mask")
    if ((tl_df["eval_label_basis"] == "unresolved_no_negative_evidence") & (tl_df["state"] == "0")).any():
        lbl_errors.append("target_labels converted unresolved_no_negative_evidence row to state='0'")
    if not neg_df.empty:
        bad_clean_neg = neg_df[
            neg_df["clean_negative_eligible"]
            & (
                (neg_df["bag_state"] != "0")
                | (~neg_df["formal_use_status"].isin(allowed_statuses))
                | neg_df["contamination_flagged_for_target"]
            )
        ]
        if not bad_clean_neg.empty:
            lbl_errors.append("negative_strata marks ineligible/positive/contaminated row clean_negative_eligible=True")
        bad_unk_neg = neg_df[(neg_df["bag_state"] == "unknown") & (neg_df["negative_stratum"] != "unknown_not_negative")]
        if not bad_unk_neg.empty:
            lbl_errors.append("negative_strata converted unknown bag_state away from unknown_not_negative")
    if not config.paths.localized_annotations_manifest and not wtl_df.empty:
        if (wtl_df["state"] == "1").any():
            lbl_errors.append("window_target_labels fabricated positive state without localized_annotations_manifest")
    if not swl_df.empty:
        if swl_df["is_verified_ground_truth"].any() or swl_df["may_use_for_natural_window_eval"].any():
            lbl_errors.append("silver_window_labels claimed verified ground truth or natural window eval")
        # Unlocalized weak negatives MUST NOT become silver_state='0'
        unloc_zero = swl_df[(swl_df["silver_state"] == "0") & (swl_df["verified_window_state"] != "0")]
        if not unloc_zero.empty:
            lbl_errors.append("silver_window_labels turned unlocalized recording negative into silver_state='0'")
        # Silver loss mask strictly restricted to permitted train unpadded student windows
        bad_loss = swl_df[
            (swl_df["silver_loss_mask"] != 0)
            & (
                (swl_df["formal_use_status"] != "permitted")
                | (swl_df["split_role"] != "train")
                | (swl_df["is_teacher_only_view"])
            )
        ]
        if not bad_loss.empty:
            lbl_errors.append("silver_window_labels leaked non-zero silver_loss_mask outside permitted train student windows")

        # Enforce exposure restrictions on silver_loss_mask and silver_state
        silv_cfg = config.labels.silver_window_policy
        if not bool(getattr(silv_cfg, "allow_unknown_exposure_for_silver", False)):
            bad_unk = swl_df[
                (swl_df["silver_state"] == "1")
                & (swl_df["silver_evidence_source"] == config.birdnet.model)
                & (~swl_df["birdnet_exposure"].isin(["verified_external_disjoint", "possible_public_training_archive_overlap"]))
            ]
            if not bad_unk.empty:
                lbl_errors.append("silver_window_labels allowed BirdNET silver_state='1' under unknown exposure")
        if not bool(getattr(silv_cfg, "allow_possible_overlap_exposure_for_silver_loss", False)):
            bad_poss = swl_df[
                (swl_df["silver_loss_mask"] != 0)
                & (swl_df["silver_evidence_source"] == config.birdnet.model)
                & (swl_df["birdnet_exposure"] != "verified_external_disjoint")
            ]
            if not bad_poss.empty:
                lbl_errors.append("silver_window_labels allowed non-zero silver_loss_mask without disjoint model exposure")

        # Silver positive lineage check against model_evidence intervals
        silv_pos = swl_df[swl_df["silver_state"] == "1"]
        if not silv_pos.empty and not idx_df.empty:
            win_span = idx_df.set_index("window_id")[["start_s", "end_s"]].to_dict(orient="index")
            unpad_ev_by_pair: dict[tuple[str, str], list[tuple[float, float]]] = {}
            req_unpad = bool(silv_cfg.require_unpadded_model_evidence)
            min_silv_conf = float(silv_cfg.positive_min_confidence)
            for er in mev_df.itertuples(index=False):
                if float(er.confidence) < min_silv_conf:
                    continue
                if req_unpad and bool(er.teacher_padded_evidence_only):
                    continue
                unpad_ev_by_pair.setdefault((str(er.instance_id), str(er.target_id)), []).append(
                    (float(er.start_s), float(er.end_s))
                )
            ungrounded = 0
            for sr in silv_pos.itertuples(index=False):
                span = win_span.get(str(sr.window_id))
                if span is None:
                    ungrounded += 1
                    continue
                ws, we = float(span["start_s"]), float(span["end_s"])
                hits = unpad_ev_by_pair.get((str(sr.instance_id), str(sr.target_id)), [])
                if not any(min(we, he) - max(ws, hs) > 0.0 for hs, he in hits):
                    ungrounded += 1
            if ungrounded:
                lbl_errors.append(f"{ungrounded} silver_state='1' row(s) lack overlapping unpadded model_evidence")
    gates["label_and_silver_contract"] = {
        "passed": len(lbl_errors) == 0,
        "detail": "; ".join(lbl_errors) if lbl_errors else "Three-state, evidence lineage, exposure gating, unlocalized-unknown & silver boundaries verified.",
    }

    # Gate 6: Window no-padding, formal/permitted-only index & canonical WAV checksums
    win_errors: list[str] = []
    sa_role_by_iid = dict(zip(sa_df["instance_id"].astype(str), sa_df["split_role"].astype(str)))
    sa_fu_by_iid = dict(zip(sa_df["instance_id"].astype(str), sa_df["formal_use_status"].astype(str)))
    if not idx_df.empty:
        if idx_df["is_padded"].any():
            win_errors.append("evaluation_window_index contains padded windows")
        if not idx_df["formal_use_status"].isin(allowed_statuses).all():
            win_errors.append("evaluation_window_index contains non-permitted formal_use_status rows")
        if not idx_df["split_role"].isin(formal_roles).all():
            win_errors.append("evaluation_window_index contains excluded/non-formal split_role rows")
        bad_idx_sa = [
            i for i in idx_df["instance_id"].astype(str).unique()
            if sa_role_by_iid.get(i) not in formal_roles or sa_fu_by_iid.get(i) not in allowed_statuses
        ]
        if bad_idx_sa:
            win_errors.append(f"evaluation_window_index contains {len(bad_idx_sa)} excluded/non-permitted instance(s) per split_assignments")
        dur_err = (idx_df["end_s"] - idx_df["start_s"] - idx_df["window_length_s"]).abs()
        if (dur_err > 1e-4).any():
            win_errors.append("evaluation_window_index has window duration mismatch (possible padding/truncation)")
    if not wtl_df.empty:
        bad_wtl = [
            i for i in wtl_df["instance_id"].astype(str).unique()
            if sa_role_by_iid.get(i) not in formal_roles or sa_fu_by_iid.get(i) not in allowed_statuses
        ]
        if bad_wtl:
            win_errors.append(f"window_target_labels contains {len(bad_wtl)} excluded/non-permitted instance(s)")
    if not swl_df.empty:
        bad_swl = [
            i for i in swl_df["instance_id"].astype(str).unique()
            if sa_role_by_iid.get(i) not in formal_roles or sa_fu_by_iid.get(i) not in allowed_statuses
        ]
        if bad_swl:
            win_errors.append(f"silver_window_labels contains {len(bad_swl)} excluded/non-permitted instance(s)")
    if not el_df.empty:
        bad_el = el_df[
            el_df["is_eligible"]
            & (
                (~el_df["formal_use_status"].isin(allowed_statuses))
                | (~el_df["split_role"].isin(formal_roles))
                | (el_df["canonical_32k_duration_s"] + 1e-9 < el_df["window_length_s"])
            )
        ]
        if not bad_el.empty:
            win_errors.append("window_eligibility marks non-permitted, excluded, or under-length recording eligible")
        bad_common = el_df[
            el_df["common_eligible_all_student_lengths"]
            & ((~el_df["formal_use_status"].isin(allowed_statuses)) | (~el_df["split_role"].isin(formal_roles)))
        ]
        if not bad_common.empty:
            win_errors.append("window_eligibility marks non-permitted or excluded recording common_eligible")
    expected_can_rows = len(audio_iids) * len(config.processing.resampler.target_rates_hz)
    if len(can_df) != expected_can_rows:
        win_errors.append(f"canonical_audio_manifest has {len(can_df)} rows, expected {expected_can_rows}")
    bad_wavs = 0
    verified_wav_shas: dict[str, str] = {}
    ok_can_df = can_df[can_df["status"] == "ok"]
    wav_prog = ProgressReporter(LOGGER, "13", "verify_canonical_wavs", len(ok_can_df), every=1000, min_interval_s=15.0, unit="wavs")
    for r in ok_can_df.itertuples(index=False):
        wav_prog.update(1)
        rel_w = str(r.relative_path).replace("\\", "/")
        p = output_resolved / Path(rel_w)
        if not p.exists():
            bad_wavs += 1
            continue
        actual_sha = sha256_file(p)
        if actual_sha != str(r.file_sha256):
            bad_wavs += 1
        else:
            verified_wav_shas[rel_w] = actual_sha
    if bad_wavs:
        win_errors.append(f"{bad_wavs} canonical WAV(s) failed SHA-256 verification")
    gates["window_no_padding_and_audio_hashes"] = {
        "passed": len(win_errors) == 0,
        "detail": "; ".join(win_errors) if win_errors else f"Verified {len(idx_df)} unpadded permitted formal windows and all canonical WAV SHA-256 hashes.",
    }

    # Gate 7: Augmentation split safety (cross-checked against frozen split_assignments)
    aug_ok = True
    aug_detail = f"Verified {len(pool_df)} pool rows strictly confined to train & permitted."
    if not pool_df.empty:
        bad_pool_sa = [
            i for i in pool_df["instance_id"].astype(str).unique()
            if sa_role_by_iid.get(i) != "train" or sa_fu_by_iid.get(i) not in allowed_statuses
        ]
        if not (pool_df["split_role"] == "train").all() or not pool_df["formal_use_status"].isin(allowed_statuses).all() or bad_pool_sa:
            aug_ok = False
            aug_detail = "Non-train or non-permitted entry present in augmentation_pool_manifest"
    gates["augmentation_split_safety"] = {"passed": aug_ok, "detail": aug_detail}

    # Gate 8: Stage 4 planted duplicate controls & hard-link safety
    dup_ctrl_p = output_resolved / "facts/duplicate_control_validation.json"
    dup_ctrl_errors: list[str] = []
    if not dup_ctrl_p.exists():
        dup_ctrl_errors.append("facts/duplicate_control_validation.json missing")
    else:
        dup_ctrl = json.loads(dup_ctrl_p.read_text(encoding="utf-8"))
        if not bool(dup_ctrl.get("pipeline_end_to_end", False)):
            dup_ctrl_errors.append("duplicate_control_validation.json must exercise end-to-end pipeline")
        if float(dup_ctrl.get("exact_control_recall", 0.0)) < 1.0:
            dup_ctrl_errors.append(f"exact_control_recall={dup_ctrl.get('exact_control_recall')} < 1.0")
        if int(dup_ctrl.get("negative_total_count", 0)) < 4:
            dup_ctrl_errors.append("insufficient planted true-negative controls (<4)")
        if int(dup_ctrl.get("core_positive_total_count", dup_ctrl.get("positive_total_count", 0))) < 4:
            dup_ctrl_errors.append("insufficient core planted positive controls (<4)")
        ac = dup_ctrl.get("acceptance_criteria", {})
        if bool(config.processing.duplicate_analysis.auto_near_duplicate_hard_links):
            if int(dup_ctrl.get("false_hard_merges", 1)) > 0 or not bool(ac.get("auto_near_duplicate_hard_links_justified", False)):
                dup_ctrl_errors.append(
                    f"auto_near_duplicate_hard_links=True unjustified (false_hard_merges={dup_ctrl.get('false_hard_merges')}, core_positive_recall={dup_ctrl.get('core_positive_recall')})"
                )
    gates["duplicate_controls_and_hard_linking"] = {
        "passed": len(dup_ctrl_errors) == 0,
        "detail": "; ".join(dup_ctrl_errors) if dup_ctrl_errors else "Stage 4 exact & planted positive/negative duplicate controls verified.",
    }

    overall_passed = all(g["passed"] for g in gates.values())

    # Schema snapshot inside release/
    repo_schema_doc = Path(__file__).resolve().parents[3] / "docs/dataset_v1_schema.md"
    schema_text = (
        repo_schema_doc.read_text(encoding="utf-8")
        if repo_schema_doc.exists()
        else "# BioCASE Dataset v1 Schema\nGenerated by Stage 13.\n"
    )
    atomic_write_text(output_resolved / "release/dataset_v1_schema.md", schema_text)

    # Dataset card
    bn_ok_cnt = int(((scr_df["model_name"] == config.birdnet.model) & (scr_df["screen_status"] == "ok")).sum()) if len(scr_df) else 0
    screen_complete = bn_ok_cnt == len(audio_df)
    total_hours = float(meas_df["decoded_duration_s"].fillna(0.0).sum() / 3600.0) if len(meas_df) else 0.0
    role_tbl = sa_df["split_role"].value_counts().to_dict() if len(sa_df) else {}
    neg_strat_tbl = neg_df["negative_stratum"].value_counts().to_dict() if len(neg_df) else {}

    card_lines = [
        f"# BioCASE Dataset v1 Card (`{config.dataset_version}`)",
        "",
        f"- **Schema Version:** `{config.schema_version}` | **Frozen Split:** `{sa_df['frozen_version'].iloc[0] if len(sa_df) else 'none'}`",
        f"- **Audio Instances:** {len(audio_df)} (`{total_hours:.4f}` decoded hours); non-audio sidecars inventoried: {len(non_audio_iids)}",
        f"- **Split Counts:** `train={role_tbl.get('train', 0)}`, `validation={role_tbl.get('validation', 0)}`, `locked_test={role_tbl.get('locked_test', 0)}`, `excluded={role_tbl.get('excluded', 0)}`",
        f"- **Hard Groups / Session Clusters / Split Groups:** {hg_df['hard_group_id'].nunique()} / {sc_df['session_cluster_id'].nunique()} / {len(sg_df)}",
        f"- **Contamination Screen Coverage (BirdNET v{config.birdnet.version}):** {bn_ok_cnt}/{len(audio_df)} (`complete={screen_complete}`)",
        f"- **Rwandan FarmMonitoring v9 Enabled:** `{config.rwandan_model.enabled}` (exposure-gated advisory concordance only)",
        f"- **Evaluation Windows (No Padding):** {len(idx_df)} (`window_target_labels={len(wtl_df)}`, `silver_window_labels={len(swl_df)}`)",
        "",
        "## Negative Strata (`instance x target`)",
        "",
        "| Stratum | Count |",
        "|---|---:|",
    ]
    for st_k, cnt in sorted(neg_strat_tbl.items()):
        card_lines.append(f"| `{st_k}` | {int(cnt)} |")
    atomic_write_text(output_resolved / "release/dataset_card.md", "\n".join(card_lines) + "\n")

    # Limitations and Claims
    lim_lines = [
        f"# BioCASE Dataset v1 Limitations and Permitted Claims (`{config.dataset_version}`)",
        "",
        "## Explicit Methodological Boundaries",
        "1. **Recording vs Window Labels:** Source/folder labels describe entire recordings. Unless `paths.localized_annotations_manifest` provides independent human localization, `window_target_labels.parquet` retains `window_state = 'unknown'`.",
        "2. **Silver Pseudo-Window Layer:** `policy/silver_window_labels.parquet` holds model-localized candidates inside positive bags and clean weak-negative windows (`is_verified_ground_truth=false`, `may_use_for_natural_window_eval=false`). It must NEVER be used for natural locked-test window metrics or to turn model non-detections into confirmed negatives.",
        "3. **Negative Eligibility:** Generic `Others`, `Background`, and ESC-50 class `14` (`chirping_birds`) remain `'unknown'` unless exclusive source evidence and clean screening support `weak_negative_eligible=true`. Nominal negative hours are not verified field-absence hours.",
        "4. **Rwandan Model Exposure & Calibration:** `FarmMonitoring_2024_Cloned` is non-independent on `__rwtrain__`/`__rwtest__` and exhibits closed-set OOD probability spikes on out-of-domain audio.",
        "5. **Source Confounding:** Stage 11 (`reports/source_confounding_report.md`) measures metadata/low-activity predictability; canonical resampling does not remove microphone/codec/site differences.",
        "6. **Contamination Screen Status:** " + ("Complete across all audio instances." if screen_complete else f"INCOMPLETE ({bn_ok_cnt}/{len(audio_df)} instances ok; remaining instances marked `screen_incomplete`)."),
        "7. **Deployment Disclaimer:** Dataset v1 does not evaluate trained student models or ESP32 on-device acoustic/latency/false-alarm budgets.",
        "",
    ]
    atomic_write_text(output_resolved / "release/limitations_and_claims.md", "\n".join(lim_lines))

    # Final Audit Report
    audit_lines = [
        f"# BioCASE Dataset v1 Final Release Audit Report (`{config.dataset_version}`)",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Generated At UTC:** `{utc_now_iso()}`",
        f"- **Code Version / Fingerprint:** `{__version__}` / `{get_code_fingerprint()}`",
        f"- **Config Hash:** `{config_hash}`",
        f"- **Overall Release Gate Passed:** `{overall_passed}`",
        "",
        "| Structural Gate | Passed | Details |",
        "|---|---|---|",
    ]
    for gname, gres in gates.items():
        audit_lines.append(f"| `{gname}` | `{gres['passed']}` | {gres['detail']} |")
    atomic_write_text(output_resolved / "release/final_audit_report.md", "\n".join(audit_lines) + "\n")

    validation_payload = {
        "dataset_version": config.dataset_version,
        "schema_version": config.schema_version,
        "run_id": run_id,
        "validated_at_utc": utc_now_iso(),
        "config_hash": config_hash,
        "code_fingerprint": get_code_fingerprint(),
        "git_commit": get_git_commit(),
        "overall_passed": overall_passed,
        "gates": gates,
    }
    atomic_write_json(output_resolved / "release/release_validation.json", validation_payload)

    # Compute checksums across all canonical outputs & release docs (excluding checksums/manifest themselves until written)
    rel_checksums: dict[str, str] = {}
    files_to_hash: list[tuple[str, Path]] = []
    for sub in ("facts", "policy", "derived", "canonical_audio", "reports", "release"):
        base_d = output_resolved / sub
        if not base_d.exists():
            continue
        for p in sorted(base_d.rglob("*")):
            if p.is_file():
                rel = p.relative_to(output_resolved).as_posix()
                if rel in {"release/checksums.sha256", "release/release_manifest.json", "release/release_validation.json"}:
                    continue
                if rel.endswith(".tmp"):
                    continue
                files_to_hash.append((rel, p))
    for root_file in ("config_snapshot.yaml", "run_metadata.json"):
        rf = output_resolved / root_file
        if rf.exists():
            files_to_hash.append((root_file, rf))
    hash_prog = ProgressReporter(LOGGER, "13", "release_checksums", len(files_to_hash), every=1000, min_interval_s=15.0, unit="artifacts")
    for rel, p in files_to_hash:
        rel_checksums[rel] = verified_wav_shas.get(rel) or sha256_file(p)
        hash_prog.update(1)

    rel_checksums["release/release_validation.json"] = sha256_file(output_resolved / "release/release_validation.json")

    sha_lines = [f"{digest}  {rel}" for rel, digest in sorted(rel_checksums.items())]
    atomic_write_text(output_resolved / "release/checksums.sha256", "\n".join(sha_lines) + "\n")

    manifest_payload = {
        "dataset_version": config.dataset_version,
        "schema_version": config.schema_version,
        "run_id": run_id,
        "created_at_utc": utc_now_iso(),
        "code_version": __version__,
        "code_fingerprint": get_code_fingerprint(),
        "git_commit": get_git_commit(),
        "config_hash": config_hash,
        "files_signature": files_sig,
        "overall_passed": overall_passed,
        "artifact_count": len(rel_checksums),
        "artifacts_sha256": rel_checksums,
    }
    atomic_write_json(output_resolved / "release/release_manifest.json", manifest_payload)

    if not overall_passed:
        failed_names = [k for k, v in gates.items() if not v["passed"]]
        raise RuntimeError(f"Stage 13 release validation failed on gate(s): {failed_names}")

    metrics = {
        "overall_passed": overall_passed,
        "gates_passed": len(gates),
        "artifacts_checksummed": len(rel_checksums),
        "shortcut_probes_ok": int((probe_df["status"] == "ok").sum()) if len(probe_df) else 0,
    }
    mark_stage_completed(
        output_resolved, "13", run_id, outputs=STAGE13_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 13 completed and release validated: %s", metrics)
    return {"status": "completed", **metrics}
