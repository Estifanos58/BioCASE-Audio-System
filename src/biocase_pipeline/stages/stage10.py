"""Stage 10: No-padding window eligibility, fixed-hop window index, and multi-layer window labels."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.ids import make_target_label_id, make_window_id
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage10")

STAGE10_OUTPUTS = [
    "policy/window_eligibility.parquet",
    "policy/evaluation_window_index.parquet",
    "policy/window_target_labels.parquet",
    "policy/silver_window_labels.parquet",
    "reports/window_coverage_report.md",
]

WINDOW_ELIGIBILITY_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("split_role", pa.string()),
        ("formal_use_status", pa.string()),
        ("window_length_s", pa.float64()),
        ("is_teacher_only_view", pa.bool_()),
        ("canonical_32k_duration_s", pa.float64()),
        ("is_eligible", pa.bool_()),
        ("student_window_count", pa.int64()),
        ("common_eligible_all_student_lengths", pa.bool_()),
        ("ineligible_reason", pa.string()),
    ]
)

EVALUATION_WINDOW_INDEX_SCHEMA = pa.schema(
    [
        ("window_id", pa.string()),
        ("instance_id", pa.string()),
        ("recording_id", pa.string()),
        ("hard_group_id", pa.string()),
        ("session_cluster_id", pa.string()),
        ("split_group_id", pa.string()),
        ("split_role", pa.string()),
        ("development_fold", pa.int64()),
        ("formal_use_status", pa.string()),
        ("possible_overlap_cross_split", pa.bool_()),
        ("window_length_s", pa.float64()),
        ("hop_s", pa.float64()),
        ("window_index", pa.int64()),
        ("start_s", pa.float64()),
        ("end_s", pa.float64()),
        ("is_padded", pa.bool_()),
        ("is_teacher_only_view", pa.bool_()),
        ("common_eligible_all_student_lengths", pa.bool_()),
        ("canonical_32k_path", pa.string()),
        ("canonical_16k_path", pa.string()),
        ("bag_state_red_billed_quelea", pa.string()),
        ("bag_state_village_weaver", pa.string()),
        ("bag_state_common_bulbul", pa.string()),
        ("clean_weak_neg_red_billed_quelea", pa.bool_()),
        ("clean_weak_neg_village_weaver", pa.bool_()),
        ("clean_weak_neg_common_bulbul", pa.bool_()),
        ("window_state_red_billed_quelea", pa.string()),
        ("window_state_village_weaver", pa.string()),
        ("window_state_common_bulbul", pa.string()),
        ("window_truth_basis", pa.string()),
        ("silver_state_red_billed_quelea", pa.string()),
        ("silver_state_village_weaver", pa.string()),
        ("silver_state_common_bulbul", pa.string()),
        ("birdnet_max_conf_red_billed_quelea", pa.float64()),
        ("birdnet_max_conf_village_weaver", pa.float64()),
        ("birdnet_max_conf_common_bulbul", pa.float64()),
        ("birdnet_padded_evidence_only", pa.bool_()),
        ("birdnet_exposure", pa.string()),
        ("rwandan_max_conf_red_billed_quelea", pa.float64()),
        ("rwandan_max_conf_village_weaver", pa.float64()),
        ("rwandan_max_conf_common_bulbul", pa.float64()),
        ("rwandan_exposure", pa.string()),
        ("activity_peak_tier", pa.string()),
        ("activity_overlap_fraction", pa.float64()),
        ("tier_use", pa.string()),
    ]
)

WINDOW_TARGET_LABELS_SCHEMA = pa.schema(
    [
        ("target_label_id", pa.string()),
        ("entity_id", pa.string()),
        ("instance_id", pa.string()),
        ("label_scope", pa.string()),
        ("target_id", pa.string()),
        ("state", pa.string()),
        ("bag_state", pa.string()),
        ("label_origin", pa.string()),
        ("label_strength", pa.string()),
        ("label_weight", pa.float64()),
        ("weight_policy", pa.string()),
        ("weak_negative_eligible", pa.bool_()),
        ("loss_mask", pa.int64()),
        ("eval_label_basis", pa.string()),
        ("notes", pa.string()),
    ]
)

SILVER_WINDOW_LABELS_SCHEMA = pa.schema(
    [
        ("silver_label_id", pa.string()),
        ("window_id", pa.string()),
        ("instance_id", pa.string()),
        ("target_id", pa.string()),
        ("split_role", pa.string()),
        ("formal_use_status", pa.string()),
        ("is_teacher_only_view", pa.bool_()),
        ("bag_state", pa.string()),
        ("clean_weak_neg_eligible", pa.bool_()),
        ("verified_window_state", pa.string()),
        ("silver_state", pa.string()),
        ("silver_confidence", pa.float64()),
        ("silver_evidence_source", pa.string()),
        ("silver_label_basis", pa.string()),
        ("concordance_state", pa.string()),
        ("birdnet_exposure", pa.string()),
        ("rwandan_exposure", pa.string()),
        ("activity_peak_tier", pa.string()),
        ("silver_loss_mask", pa.int64()),
        ("is_verified_ground_truth", pa.bool_()),
        ("may_use_for_natural_window_eval", pa.bool_()),
    ]
)


def _load_localized_annotations(
    manifest_path: str | None,
    files_df: pd.DataFrame,
    config: DatasetConfig | None = None,
) -> dict[tuple[str, str], list[tuple[float, float, str, str]]]:
    """Load optional human-localized interval annotations indexed by (instance_id, target_id)."""
    out: dict[tuple[str, str], list[tuple[float, float, str, str]]] = defaultdict(list)
    if not manifest_path:
        return out
    p = config.resolve_configured_path(manifest_path) if config is not None else Path(manifest_path)
    if not p.exists():
        raise FileNotFoundError(f"paths.localized_annotations_manifest not found: {p}")

    ann_df = pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)
    rel_to_iid = {str(r.relative_path): str(r.instance_id) for r in files_df.itertuples(index=False)}

    for r in ann_df.to_dict(orient="records"):
        iid = str(r.get("instance_id") or "").strip()
        if not iid and r.get("relative_path"):
            iid = rel_to_iid.get(str(r["relative_path"]).strip(), "")
        if not iid:
            continue
        tid = str(r.get("target_id") or "").strip()
        raw_state = str(r.get("state") or "unknown").strip().lower()
        state = "1" if raw_state in ("1", "true", "pos", "positive") else ("0" if raw_state in ("0", "false", "neg", "negative") else "unknown")
        start_s = float(r.get("start_s", 0.0))
        end_s = float(r.get("end_s", 0.0))
        basis = str(r.get("annotation_basis") or r.get("annotator") or "localized_human_annotation")
        if end_s > start_s:
            out[(iid, tid)].append((start_s, end_s, state, basis))
    return out


def _resolve_localized_window_state(
    ann_list: list[tuple[float, float, str, str]],
    w_start: float,
    w_end: float,
) -> tuple[str, str]:
    """Return ('1'|'0'|'unknown', basis) from overlapping localized annotations without propagating bags."""
    if not ann_list:
        return "unknown", "unlocalized_window_unknown"
    states: set[str] = set()
    bases: list[str] = []
    for a_s, a_e, st, basis in ann_list:
        if min(w_end, a_e) - max(w_start, a_s) > 1e-6:
            states.add(st)
            if basis not in bases:
                bases.append(basis)
    if not states:
        return "unknown", "outside_localized_intervals_unknown"
    if len(states) > 1 or "unknown" in states:
        return "unknown", f"conflicting_or_uncertain_localized_annotations({'|'.join(bases)})"
    only_state = next(iter(states))
    return only_state, "|".join(bases)


def run_stage10(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 10: no-padding window eligibility, fixed-hop index, and multi-layer labels."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 10 verify-only.")
        for req in ("6", "7", "5b", "8", "9"):
            verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "10", expected_fingerprints=expected_fp)
        el_df = verify_parquet_schema(output_resolved / "policy/window_eligibility.parquet", WINDOW_ELIGIBILITY_SCHEMA)
        idx_df = verify_parquet_schema(
            output_resolved / "policy/evaluation_window_index.parquet", EVALUATION_WINDOW_INDEX_SCHEMA
        )
        wtl_df = verify_parquet_schema(
            output_resolved / "policy/window_target_labels.parquet", WINDOW_TARGET_LABELS_SCHEMA
        )
        swl_df = verify_parquet_schema(
            output_resolved / "policy/silver_window_labels.parquet", SILVER_WINDOW_LABELS_SCHEMA
        )
        allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
        formal_roles = set(config.splits.roles)
        if not idx_df.empty:
            if not idx_df["window_id"].is_unique:
                raise AssertionError("evaluation_window_index.parquet window_id PK is not unique!")
            if idx_df["is_padded"].any():
                raise AssertionError("evaluation_window_index.parquet contains padded windows!")
            if not idx_df["formal_use_status"].isin(allowed_statuses).all():
                raise AssertionError("evaluation_window_index.parquet contains non-permitted recordings!")
            if not idx_df["split_role"].isin(formal_roles).all():
                raise AssertionError("evaluation_window_index.parquet contains excluded/non-formal recordings!")
        if not wtl_df.empty and not wtl_df["target_label_id"].is_unique:
            raise AssertionError("window_target_labels.parquet target_label_id PK is not unique!")
        if not swl_df.empty and not swl_df["silver_label_id"].is_unique:
            raise AssertionError("silver_window_labels.parquet silver_label_id PK is not unique!")
        if not el_df.empty:
            bad_el = el_df[
                el_df["is_eligible"]
                & ((~el_df["formal_use_status"].isin(allowed_statuses)) | (~el_df["split_role"].isin(formal_roles)))
            ]
            if not bad_el.empty:
                raise AssertionError("window_eligibility.parquet marks non-permitted or excluded recordings eligible!")
        return {
            "status": "verified",
            "eligibility_rows": len(el_df),
            "windows": len(idx_df),
            "window_target_labels": len(wtl_df),
            "silver_window_labels": len(swl_df),
        }

    for req in ("6", "7", "5b", "8", "9"):
        if not is_stage_completed(output_resolved, req):
            raise RuntimeError(f"Stage 10 requires Stage {req} to be completed first.")
        verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    ev_cfg = config.evaluation
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
        "candidate_window_lengths_s": [float(x) for x in ev_cfg.candidate_window_lengths_s],
        "teacher_context_window_s": float(ev_cfg.teacher_context_window_s)
        if ev_cfg.teacher_context_window_s is not None
        else None,
        "hop_fraction": float(ev_cfg.proposed_hop_fraction_of_window),
    }

    if resume and is_stage_completed(output_resolved, "10", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "10", expected_fingerprints=expected_fp)
        idx_df = pd.read_parquet(output_resolved / "policy/evaluation_window_index.parquet")
        LOGGER.info("Stage 10 already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "windows": len(idx_df)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {
            "status": "dry_run",
            "instances": len(audio_df),
            "candidate_window_lengths_s": list(ev_cfg.candidate_window_lengths_s),
        }

    mark_stage_started(output_resolved, "10", run_id)

    sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    can_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
    lbl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")
    neg_df = pd.read_parquet(output_resolved / "policy/negative_strata.parquet")
    mev_df = pd.read_parquet(output_resolved / "facts/model_evidence.parquet")
    conc_df = pd.read_parquet(output_resolved / "facts/model_concordance.parquet")
    act_df = pd.read_parquet(output_resolved / "facts/activity_intervals.parquet")

    loc_anns = _load_localized_annotations(config.paths.localized_annotations_manifest, audio_df, config=config)

    rid_by_iid = {str(r.instance_id): str(r.recording_id) for r in sm_df.itertuples(index=False)}
    sa_by_iid = {str(r["instance_id"]): r for r in sa_df.to_dict(orient="records")}

    # Canonical audio paths and exact duration per instance
    can_32_by_iid: dict[str, tuple[float, str, str]] = {}
    can_16_by_iid: dict[str, str] = {}
    for r in can_df.itertuples(index=False):
        iid = str(r.instance_id)
        if int(r.target_sample_rate_hz) == 32000:
            can_32_by_iid[iid] = (float(r.duration_s), str(r.relative_path), str(r.status))
        elif int(r.target_sample_rate_hz) == 16000 and str(r.status) == "ok":
            can_16_by_iid[iid] = str(r.relative_path)

    bag_by_pair: dict[tuple[str, str], str] = {}
    for r in lbl_df[lbl_df["label_scope"] == "recording"].itertuples(index=False):
        bag_by_pair[(str(r.entity_id), str(r.target_id))] = str(r.state)

    clean_neg_by_pair: dict[tuple[str, str], bool] = {
        (str(r.instance_id), str(r.target_id)): bool(r.clean_negative_eligible)
        for r in neg_df.itertuples(index=False)
    }

    conc_by_pair: dict[tuple[str, str], str] = {}
    bn_exposure_by_iid: dict[str, str] = {}
    rw_exposure_by_iid: dict[str, str] = {}
    has_bn_exp_col = "birdnet_exposure" in conc_df.columns
    for r in conc_df.itertuples(index=False):
        iid_s = str(r.instance_id)
        if has_bn_exp_col:
            bn_exposure_by_iid[iid_s] = str(r.birdnet_exposure)
        rw_exposure_by_iid[iid_s] = str(r.rwandan_exposure)
        conc_by_pair[(iid_s, str(r.target_id))] = str(r.concordance_state)

    # Index model evidence by instance -> list of intervals
    bn_ev_by_iid: dict[str, list[tuple[float, float, str, float, bool]]] = defaultdict(list)
    rw_ev_by_iid: dict[str, list[tuple[float, float, str, float, bool]]] = defaultdict(list)
    bn_model_name = config.birdnet.model
    rw_model_name = config.rwandan_model.model
    for r in mev_df.itertuples(index=False):
        mname = str(r.model_name)
        if mname == bn_model_name:
            bn_ev_by_iid[str(r.instance_id)].append(
                (float(r.start_s), float(r.end_s), str(r.target_id), float(r.confidence), bool(r.teacher_padded_evidence_only))
            )
        elif mname == rw_model_name:
            rw_ev_by_iid[str(r.instance_id)].append(
                (float(r.start_s), float(r.end_s), str(r.target_id), float(r.confidence), bool(r.teacher_padded_evidence_only))
            )

    # Index Stage 8 activity intervals by instance
    act_by_iid: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
    for r in act_df.itertuples(index=False):
        act_by_iid[str(r.instance_id)].append((float(r.start_s), float(r.end_s), str(r.activity_tier)))

    student_lengths = sorted({float(x) for x in ev_cfg.candidate_window_lengths_s if float(x) > 0.0})
    teacher_len = (
        float(ev_cfg.teacher_context_window_s)
        if ev_cfg.teacher_context_window_s is not None and float(ev_cfg.teacher_context_window_s) > 0.0
        else None
    )
    all_view_lengths: list[tuple[float, bool]] = [(w, False) for w in student_lengths]
    if teacher_len is not None:
        all_view_lengths.append((teacher_len, True))

    hop_frac = float(ev_cfg.proposed_hop_fraction_of_window)
    tier_rank = {"inactive_or_uncertain": 0, "low": 1, "medium": 2, "high": 3}

    elig_rows: list[dict[str, Any]] = []
    win_rows: list[dict[str, Any]] = []
    wtl_rows: list[dict[str, Any]] = []
    swl_rows: list[dict[str, Any]] = []
    silv_cfg = config.labels.silver_window_policy

    allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
    formal_roles = set(config.splits.roles)
    audio_iids = sorted(audio_df["instance_id"].astype(str).tolist())
    progress = ProgressReporter(LOGGER, "10", "windows", len(audio_iids), every=500, min_interval_s=15.0, unit="files")
    for iid in audio_iids:
        progress.update(1)
        sa = sa_by_iid[iid]
        rid = rid_by_iid[iid]
        split_role = str(sa["split_role"])
        formal_status = str(sa["formal_use_status"])
        is_formal_permitted = (formal_status in allowed_statuses) and (split_role in formal_roles)
        dur_32, path_32, status_32 = can_32_by_iid.get(iid, (0.0, "", "missing_32k"))
        path_16 = can_16_by_iid.get(iid, "")

        common_elig_all_student = (
            is_formal_permitted
            and status_32 == "ok"
            and all((dur_32 + 1e-9) >= wl for wl in student_lengths)
        )

        bag_q = bag_by_pair.get((iid, "red_billed_quelea"), "unknown")
        bag_w = bag_by_pair.get((iid, "village_weaver"), "unknown")
        bag_b = bag_by_pair.get((iid, "common_bulbul"), "unknown")

        cneg_q = clean_neg_by_pair.get((iid, "red_billed_quelea"), False)
        cneg_w = clean_neg_by_pair.get((iid, "village_weaver"), False)
        cneg_b = clean_neg_by_pair.get((iid, "common_bulbul"), False)

        rw_exp = rw_exposure_by_iid.get(iid, "not_run")
        bn_list = bn_ev_by_iid.get(iid, [])
        rw_list = rw_ev_by_iid.get(iid, [])
        act_list = act_by_iid.get(iid, [])

        for wl, is_teacher in all_view_lengths:
            hop_s = round(wl * hop_frac, 6)
            if formal_status not in allowed_statuses:
                elig = False
                reason = f"non_permitted_formal_use:{formal_status}"
            elif split_role not in formal_roles:
                elig = False
                reason = f"split_role_{split_role}"
            elif status_32 != "ok":
                elig = False
                reason = f"canonical_audio_{status_32}"
            elif dur_32 + 1e-9 < wl:
                elig = False
                reason = "duration_shorter_than_window_no_padding"
            else:
                elig = True
                reason = "eligible"

            win_count = 0
            if elig:
                k = 0
                while True:
                    w_start = round(k * hop_s, 6)
                    w_end = round(w_start + wl, 6)
                    if w_end > dur_32 + 1e-9:
                        break

                    start_smp = int(round(w_start * 32000))
                    end_smp = int(round(w_end * 32000))
                    wid = make_window_id(iid, 32000, wl, start_smp, end_smp)
                    win_count += 1

                    # Resolve localized ground truth strictly per target without propagating weak bag=1
                    ws_q, wb_q = _resolve_localized_window_state(loc_anns.get((iid, "red_billed_quelea"), []), w_start, w_end)
                    ws_w, wb_w = _resolve_localized_window_state(loc_anns.get((iid, "village_weaver"), []), w_start, w_end)
                    ws_b, wb_b = _resolve_localized_window_state(loc_anns.get((iid, "common_bulbul"), []), w_start, w_end)

                    basis_parts = []
                    for t_code, bag_st, ws_st, wb in (
                        ("q", bag_q, ws_q, wb_q),
                        ("w", bag_w, ws_w, wb_w),
                        ("b", bag_b, ws_b, wb_b),
                    ):
                        if ws_st in ("1", "0"):
                            basis_parts.append(f"{t_code}:{wb}")
                        elif bag_st == "1":
                            basis_parts.append(f"{t_code}:unlocalized_bag_pos_kept_unknown")
                        elif bag_st == "0":
                            basis_parts.append(f"{t_code}:unlocalized_weak_neg_kept_unknown")
                        else:
                            basis_parts.append(f"{t_code}:unknown")
                    truth_basis = ";".join(basis_parts)

                    # Overlapping BirdNET silver evidence (kept strictly separate from truth)
                    bn_max = {"red_billed_quelea": 0.0, "village_weaver": 0.0, "common_bulbul": 0.0}
                    bn_unpad_max = {"red_billed_quelea": 0.0, "village_weaver": 0.0, "common_bulbul": 0.0}
                    bn_pad_flags: list[bool] = []
                    for ev_s, ev_e, tid, conf, pad_only in bn_list:
                        if min(w_end, ev_e) - max(w_start, ev_s) > 1e-6:
                            if tid in bn_max and conf > bn_max[tid]:
                                bn_max[tid] = conf
                            if tid in bn_unpad_max and (not pad_only) and conf > bn_unpad_max[tid]:
                                bn_unpad_max[tid] = conf
                            bn_pad_flags.append(pad_only)

                    rw_max = {"red_billed_quelea": 0.0, "village_weaver": 0.0, "common_bulbul": 0.0}
                    rw_unpad_max = {"red_billed_quelea": 0.0, "village_weaver": 0.0, "common_bulbul": 0.0}
                    for ev_s, ev_e, tid, conf, pad_only in rw_list:
                        if min(w_end, ev_e) - max(w_start, ev_s) > 1e-6:
                            if tid in rw_max and conf > rw_max[tid]:
                                rw_max[tid] = conf
                            if tid in rw_unpad_max and (not pad_only) and conf > rw_unpad_max[tid]:
                                rw_unpad_max[tid] = conf

                    # Overlapping Stage 8 secondary activity tier
                    overlap_sec = 0.0
                    best_tier = config.processing.activity.below_low_tier
                    best_rank = 0
                    for a_s, a_e, a_tier in act_list:
                        ov = max(0.0, min(w_end, a_e) - max(w_start, a_s))
                        if ov > 0.0:
                            overlap_sec += ov
                            rk = tier_rank.get(a_tier, 0)
                            if rk > best_rank:
                                best_rank = rk
                                best_tier = a_tier
                    act_frac = min(1.0, overlap_sec / max(1e-6, wl))

                    # Derive Layer 4 Silver Pseudo-Window Label per target strictly within Master Plan safety constraints
                    bn_exp = bn_exposure_by_iid.get(iid, "unknown_exposure")
                    silv_states: dict[str, str] = {}
                    for tid, ws_st, wb, bag_st, cneg in (
                        ("red_billed_quelea", ws_q, wb_q, bag_q, cneg_q),
                        ("village_weaver", ws_w, wb_w, bag_w, cneg_w),
                        ("common_bulbul", ws_b, wb_b, bag_b, cneg_b),
                    ):
                        conc_st = conc_by_pair.get((iid, tid), "unknown")
                        use_bn = bn_unpad_max[tid] if silv_cfg.require_unpadded_model_evidence else bn_max[tid]
                        bn_exp_disjoint = bn_exp == "verified_external_disjoint"
                        bn_exp_possible = bn_exp == "possible_public_training_archive_overlap"
                        bn_exp_allowed_for_silver = (
                            bn_exp_disjoint
                            or bn_exp_possible
                            or bool(getattr(silv_cfg, "allow_unknown_exposure_for_silver", False))
                        )
                        bn_exp_allowed_for_loss = bn_exp_disjoint or (
                            bn_exp_possible
                            and bool(getattr(silv_cfg, "allow_possible_overlap_exposure_for_silver_loss", False))
                        )
                        use_rw = (
                            (rw_unpad_max[tid] if silv_cfg.require_unpadded_model_evidence else rw_max[tid])
                            if (silv_cfg.allow_rwandan_external_support and rw_exp == "external_to_rwandan_training")
                            else 0.0
                        )
                        silv_conf = max(use_bn if bn_exp_allowed_for_silver else 0.0, use_rw)
                        silv_src = "none"
                        silv_mask = 0
                        train_loss_eligible = (
                            split_role == "train"
                            and formal_status == "permitted"
                            and not is_teacher
                        )
                        if not silv_cfg.enabled:
                            silv_st = "unknown"
                            silv_basis = "silver_layer_disabled"
                        elif bag_st == "1":
                            # Never promote if padded-only when require_unpadded_model_evidence=True, or if cross-model external disagreement
                            has_disagreement = conc_st.startswith("disagreement_")
                            bn_hits_thr = use_bn >= float(silv_cfg.positive_min_confidence)
                            rw_hits_thr = use_rw >= float(silv_cfg.positive_min_confidence)
                            if bn_hits_thr and not has_disagreement and bn_exp_allowed_for_silver:
                                silv_st = "1"
                                silv_src = bn_model_name if not rw_hits_thr else f"{bn_model_name}+{rw_model_name}"
                                if bn_exp_disjoint:
                                    silv_basis = "silver_unpadded_model_localized_in_bag_pos"
                                elif bn_exp_possible:
                                    silv_basis = "silver_unpadded_model_localized_possible_overlap_caution"
                                else:
                                    silv_basis = "silver_unpadded_model_localized_unknown_exposure_opt_in"
                                if train_loss_eligible and (bn_exp_allowed_for_loss or rw_hits_thr):
                                    silv_mask = 1
                            elif rw_hits_thr and not has_disagreement:
                                silv_st = "1"
                                silv_src = rw_model_name
                                silv_basis = "silver_unpadded_external_rwandan_in_bag_pos"
                                if train_loss_eligible:
                                    silv_mask = 1
                            elif bn_hits_thr and not bn_exp_allowed_for_silver:
                                silv_st = "unknown"
                                silv_basis = f"birdnet_exposure_restricted:{bn_exp}"
                            elif bn_max[tid] >= float(silv_cfg.positive_min_confidence) and bn_unpad_max[tid] < float(silv_cfg.positive_min_confidence):
                                silv_st = "unknown"
                                silv_basis = "padded_teacher_evidence_excluded_from_silver_window"
                            elif has_disagreement:
                                silv_st = "unknown"
                                silv_basis = f"cross_model_disagreement_kept_unknown:{conc_st}"
                            else:
                                # Non-detection inside bag=1 NEVER creates a confirmed negative '0'!
                                silv_st = "unknown"
                                silv_basis = "bag_pos_model_nondetection_kept_unknown"
                        elif bag_st == "0":
                            # Unlocalized weak-negative recording labels MUST remain window-level 'unknown'
                            # unless independent verified temporal localization confirms state='0'.
                            if ws_st == "0":
                                silv_st = "0"
                                silv_src = "verified_localized_annotation"
                                silv_basis = "verified_localized_negative"
                                if train_loss_eligible:
                                    silv_mask = 1
                            elif cneg:
                                silv_st = "unknown"
                                silv_src = "none"
                                silv_basis = "unlocalized_weak_neg_clean_preserved_window_unknown"
                            else:
                                silv_st = "unknown"
                                silv_src = "none"
                                silv_basis = "quarantined_or_incomplete_negative_kept_unknown"
                        else:
                            silv_st = "unknown"
                            silv_basis = "bag_unknown_never_pseudo_labeled"

                        silv_states[tid] = silv_st
                        swl_rows.append(
                            {
                                "silver_label_id": make_target_label_id(wid, tid, "silver_window"),
                                "window_id": wid,
                                "instance_id": iid,
                                "target_id": tid,
                                "split_role": split_role,
                                "formal_use_status": formal_status,
                                "is_teacher_only_view": bool(is_teacher),
                                "bag_state": bag_st,
                                "clean_weak_neg_eligible": bool(cneg),
                                "verified_window_state": ws_st,
                                "silver_state": silv_st,
                                "silver_confidence": float(silv_conf),
                                "silver_evidence_source": silv_src,
                                "silver_label_basis": silv_basis,
                                "concordance_state": conc_st,
                                "birdnet_exposure": bn_exp,
                                "rwandan_exposure": rw_exp,
                                "activity_peak_tier": best_tier,
                                "silver_loss_mask": int(silv_mask),
                                "is_verified_ground_truth": False,
                                "may_use_for_natural_window_eval": False,
                            }
                        )

                    win_rows.append(
                        {
                            "window_id": wid,
                            "instance_id": iid,
                            "recording_id": rid,
                            "hard_group_id": str(sa["hard_group_id"]),
                            "session_cluster_id": str(sa["session_cluster_id"]),
                            "split_group_id": str(sa["split_group_id"]),
                            "split_role": split_role,
                            "development_fold": int(sa["development_fold"]),
                            "formal_use_status": formal_status,
                            "possible_overlap_cross_split": bool(sa["possible_overlap_cross_split"]),
                            "window_length_s": float(wl),
                            "hop_s": float(hop_s),
                            "window_index": k,
                            "start_s": float(w_start),
                            "end_s": float(w_end),
                            "is_padded": False,
                            "is_teacher_only_view": bool(is_teacher),
                            "common_eligible_all_student_lengths": bool(common_elig_all_student),
                            "canonical_32k_path": path_32,
                            "canonical_16k_path": path_16,
                            "bag_state_red_billed_quelea": bag_q,
                            "bag_state_village_weaver": bag_w,
                            "bag_state_common_bulbul": bag_b,
                            "clean_weak_neg_red_billed_quelea": cneg_q,
                            "clean_weak_neg_village_weaver": cneg_w,
                            "clean_weak_neg_common_bulbul": cneg_b,
                            "window_state_red_billed_quelea": ws_q,
                            "window_state_village_weaver": ws_w,
                            "window_state_common_bulbul": ws_b,
                            "window_truth_basis": truth_basis,
                            "silver_state_red_billed_quelea": silv_states["red_billed_quelea"],
                            "silver_state_village_weaver": silv_states["village_weaver"],
                            "silver_state_common_bulbul": silv_states["common_bulbul"],
                            "birdnet_max_conf_red_billed_quelea": bn_max["red_billed_quelea"],
                            "birdnet_max_conf_village_weaver": bn_max["village_weaver"],
                            "birdnet_max_conf_common_bulbul": bn_max["common_bulbul"],
                            "birdnet_padded_evidence_only": all(bn_pad_flags) if bn_pad_flags else False,
                            "birdnet_exposure": bn_exp,
                            "rwandan_max_conf_red_billed_quelea": rw_max["red_billed_quelea"],
                            "rwandan_max_conf_village_weaver": rw_max["village_weaver"],
                            "rwandan_max_conf_common_bulbul": rw_max["common_bulbul"],
                            "rwandan_exposure": rw_exp,
                            "activity_peak_tier": best_tier,
                            "activity_overlap_fraction": float(act_frac),
                            "tier_use": config.processing.activity.tier_use,
                        }
                    )

                    for tid, ws_st, wb, bag_st, cneg in (
                        ("red_billed_quelea", ws_q, wb_q, bag_q, cneg_q),
                        ("village_weaver", ws_w, wb_w, bag_w, cneg_w),
                        ("common_bulbul", ws_b, wb_b, bag_b, cneg_b),
                    ):
                        has_loc = ws_st in ("1", "0")
                        wtl_rows.append(
                            {
                                "target_label_id": make_target_label_id(wid, tid, "window"),
                                "entity_id": wid,
                                "instance_id": iid,
                                "label_scope": "window",
                                "target_id": tid,
                                "state": ws_st,
                                "bag_state": bag_st,
                                "label_origin": "independent_localization" if has_loc else "unlocalized_inherited_bag_only",
                                "label_strength": "strong" if has_loc else "unresolved",
                                "label_weight": config.labels.label_weight_default,
                                "weight_policy": config.labels.weight_policy_default,
                                "weak_negative_eligible": cneg,
                                "loss_mask": 1 if (has_loc and formal_status == "permitted") else 0,
                                "eval_label_basis": wb if has_loc else f"unlocalized_{bag_st}_kept_unknown",
                                "notes": "never_propagate_recording_positive_to_window",
                            }
                        )

                    k += 1

            elig_rows.append(
                {
                    "instance_id": iid,
                    "split_role": split_role,
                    "formal_use_status": formal_status,
                    "window_length_s": float(wl),
                    "is_teacher_only_view": bool(is_teacher),
                    "canonical_32k_duration_s": float(dur_32),
                    "is_eligible": elig,
                    "student_window_count": int(win_count),
                    "common_eligible_all_student_lengths": bool(common_elig_all_student),
                    "ineligible_reason": reason,
                }
            )

    el_df = (
        pd.DataFrame(elig_rows, columns=[f.name for f in WINDOW_ELIGIBILITY_SCHEMA])
        .sort_values(["instance_id", "window_length_s", "is_teacher_only_view"])
        .reset_index(drop=True)
    )
    idx_df = pd.DataFrame(win_rows, columns=[f.name for f in EVALUATION_WINDOW_INDEX_SCHEMA])
    if len(idx_df) > 0:
        idx_df = idx_df.sort_values(["instance_id", "window_length_s", "window_index"]).reset_index(drop=True)
    wtl_df = pd.DataFrame(wtl_rows, columns=[f.name for f in WINDOW_TARGET_LABELS_SCHEMA])
    if len(wtl_df) > 0:
        wtl_df = wtl_df.sort_values(["entity_id", "target_id"]).reset_index(drop=True)
    swl_df = pd.DataFrame(swl_rows, columns=[f.name for f in SILVER_WINDOW_LABELS_SCHEMA])
    if len(swl_df) > 0:
        swl_df = swl_df.sort_values(["window_id", "target_id"]).reset_index(drop=True)

    write_parquet(el_df, output_resolved / "policy/window_eligibility.parquet", schema=WINDOW_ELIGIBILITY_SCHEMA)
    write_parquet(
        idx_df, output_resolved / "policy/evaluation_window_index.parquet", schema=EVALUATION_WINDOW_INDEX_SCHEMA
    )
    write_parquet(
        wtl_df, output_resolved / "policy/window_target_labels.parquet", schema=WINDOW_TARGET_LABELS_SCHEMA
    )
    write_parquet(
        swl_df, output_resolved / "policy/silver_window_labels.parquet", schema=SILVER_WINDOW_LABELS_SCHEMA
    )

    formal_permitted_iids = int(
        el_df.loc[
            el_df["formal_use_status"].isin(allowed_statuses) & el_df["split_role"].isin(formal_roles),
            "instance_id",
        ].nunique()
    ) if len(el_df) else 0
    rep_lines = [
        "# BioCASE Stage 10 Fixed-Hop Window Eligibility & Coverage Report",
        "",
        f"- **No-Padding Rule:** Student windows require `canonical_32k_duration_s >= window_length_s` (no zero-padding/tiling).",
        f"- **Formal-Split Permitted Rule:** Excluded and non-permitted recordings are ineligible (`evaluation_window_index` contains only `permitted` recordings in formal split roles: {formal_permitted_iids} / {len(audio_iids)} instances).",
        f"- **Common-Eligible Instances Across All Student Lengths ({student_lengths}):** {int(el_df[el_df['common_eligible_all_student_lengths']].groupby('instance_id').ngroups) if len(el_df) else 0} / {len(audio_iids)}",
        f"- **Total Generated Windows (Student + Teacher Views):** {len(idx_df)}",
        f"- **Localized Human Window Truths (`loss_mask=1`):** {int((wtl_df['loss_mask'] == 1).sum()) if len(wtl_df) else 0}",
        f"- **Unlocalized Recording Positives Kept `window_state='unknown'`:** {int(((wtl_df['bag_state'] == '1') & (wtl_df['state'] == 'unknown')).sum()) if len(wtl_df) else 0}",
        "",
        "| Window Length (s) | Teacher Only | Eligible Instances | Total Windows | Common-Eligible Instances |",
        "|---:|---|---:|---:|---:|",
    ]
    for (wl, is_t), grp in el_df.groupby(["window_length_s", "is_teacher_only_view"]):
        rep_lines.append(
            f"| {wl:.1f} | `{bool(is_t)}` | {int(grp['is_eligible'].sum())} | {int(grp['student_window_count'].sum())} | {int((grp['is_eligible'] & grp['common_eligible_all_student_lengths']).sum())} |"
        )
    atomic_write_text(output_resolved / "reports/window_coverage_report.md", "\n".join(rep_lines) + "\n")

    metrics = {
        "eligibility_rows": len(el_df),
        "windows": len(idx_df),
        "window_target_labels": len(wtl_df),
        "silver_window_labels": len(swl_df),
        "silver_positive_train_rows": int((swl_df["silver_loss_mask"] == 1).sum()) if len(swl_df) else 0,
        "common_eligible_instances": int(
            el_df[el_df["common_eligible_all_student_lengths"]].groupby("instance_id").ngroups
        )
        if len(el_df)
        else 0,
    }
    mark_stage_completed(
        output_resolved, "10", run_id, outputs=STAGE10_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 10 completed: %s", metrics)
    return {"status": "completed", **metrics}
