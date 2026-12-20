"""Stage 5a: Source/folder label mapping, multi-label bag evidence, and three-state label contract."""

from __future__ import annotations

import logging
import re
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
from biocase_pipeline.ids import make_evidence_id, make_review_item_id, make_target_label_id
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, atomic_write_yaml, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage5a")

STAGE5A_OUTPUTS = [
    "facts/label_evidence.parquet",
    "facts/canonical_label_map.parquet",
    "policy/target_labels.parquet",
    "policy/training_label_contract.yaml",
    "policy/review_items.parquet",
    "reports/label_contract_report.md",
]

# Official ESC-50 class IDs (0..49):
# Specific non-target bird taxa (1=rooster, 6=hen, 9=crow) qualify as exclusive non-target birds.
# Generic mixed wild birds (14=chirping_birds) remain uncertain (state='unknown', never negative).
ESC50_SPECIFIC_BIRD_CLASSES = {1, 6, 9}
ESC50_GENERIC_UNCERTAIN_BIRD_CLASSES = {14}
ESC50_BIRD_CLASSES = ESC50_SPECIFIC_BIRD_CLASSES | ESC50_GENERIC_UNCERTAIN_BIRD_CLASSES
ESC50_CLASS_NAMES = {
    0: "dog", 1: "rooster", 2: "pig", 3: "cow", 4: "frog",
    5: "cat", 6: "hen", 7: "insects", 8: "sheep", 9: "crow",
    10: "rain", 11: "sea_waves", 12: "crackling_fire", 13: "crickets", 14: "chirping_birds",
    15: "water_drops", 16: "wind", 17: "pouring_water", 18: "toilet_flush", 19: "thunderstorm",
    20: "crying_baby", 21: "sneezing", 22: "clapping", 23: "breathing", 24: "coughing",
    25: "footsteps", 26: "laughing", 27: "brushing_teeth", 28: "snoring", 29: "drinking_sipping",
    30: "door_wood_knock", 31: "mouse_click", 32: "keyboard_typing", 33: "door_wood_creaks", 34: "can_open",
    35: "washing_machine", 36: "vacuum_cleaner", 37: "clock_alarm", 38: "clock_tick", 39: "glass_breaking",
    40: "helicopter", 41: "chainsaw", 42: "siren", 43: "car_horn", 44: "engine",
    45: "train", 46: "church_bells", 47: "airplane", 48: "fireworks", 49: "hand_saw",
}

TARGET_ALIASES: dict[str, tuple[str, ...]] = {
    "red_billed_quelea": ("red_billed_quelea", "red-billed quelea", "red billed quelea", "quelea quelea"),
    "village_weaver": ("village_weaver", "village weaver", "ploceus cucullatus"),
    "common_bulbul": ("common_bulbul", "common bulbul", "pycnonotus barbatus"),
}

LABEL_EVIDENCE_SCHEMA = pa.schema(
    [
        ("evidence_id", pa.string()),
        ("instance_id", pa.string()),
        ("target_id", pa.string()),
        ("auxiliary_category", pa.string()),
        ("raw_label", pa.string()),
        ("evidence_source", pa.string()),
        ("proposed_state", pa.string()),
        ("label_scope", pa.string()),
        ("label_strength", pa.string()),
        ("confidence", pa.float64()),
        ("rule_version", pa.string()),
    ]
)

CANONICAL_LABEL_MAP_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("folder_category", pa.string()),
        ("source_site", pa.string()),
        ("source_label", pa.string()),
        ("also_species", pa.string()),
        ("mapped_targets_positive", pa.string()),
        ("auxiliary_nature", pa.string()),
        ("has_label_conflict", pa.bool_()),
        ("mapping_rule_version", pa.string()),
    ]
)

TARGET_LABELS_SCHEMA = pa.schema(
    [
        ("target_label_id", pa.string()),
        ("entity_id", pa.string()),
        ("target_id", pa.string()),
        ("state", pa.string()),
        ("label_scope", pa.string()),
        ("label_origin", pa.string()),
        ("label_strength", pa.string()),
        ("label_weight", pa.float64()),
        ("weight_policy", pa.string()),
        ("loss_mask", pa.int64()),
        ("weak_negative_eligible", pa.bool_()),
        ("eval_label_basis", pa.string()),
        ("evidence_ids", pa.string()),
    ]
)

REVIEW_ITEMS_SCHEMA = pa.schema(
    [
        ("review_item_id", pa.string()),
        ("entity_id", pa.string()),
        ("issue_type", pa.string()),
        ("severity", pa.string()),
        ("evidence", pa.string()),
        ("default_disposition", pa.string()),
        ("review_state", pa.string()),
    ]
)


def _match_targets_in_text(text: str | None) -> set[str]:
    if not text or (isinstance(text, float) and pd.isna(text)):
        return set()
    low = str(text).strip().lower()
    if not low:
        return set()
    hits: set[str] = set()
    for tid, aliases in TARGET_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", low):
                hits.add(tid)
                break
    return hits


def _is_meaningful_species_label(raw_label: str) -> bool:
    """Return True if raw_label appears to name a species/taxon rather than a filename/timestamp."""
    s = raw_label.strip()
    if not s:
        return False
    low = s.lower()
    if low.endswith((".wav", ".mp3", ".flac", ".ogg")) or re.fullmatch(r"[\d\W_]+", low):
        return False
    if low in {"unknown", "other", "others", "background", "mixed", "unidentified"}:
        return False
    return True


def run_stage5a(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 5a: source/folder recording-level label contract (without learned models)."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 5a verify-only.")
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        for st in ("2", "3", "4"):
            verify_stage_checksums(
                output_resolved, st, expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
            )
        verify_stage_checksums(
            output_resolved, "5a", expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
        )

        ev_df = verify_parquet_schema(output_resolved / "facts/label_evidence.parquet", LABEL_EVIDENCE_SCHEMA)
        cmap_df = verify_parquet_schema(output_resolved / "facts/canonical_label_map.parquet", CANONICAL_LABEL_MAP_SCHEMA)
        tl_df = verify_parquet_schema(output_resolved / "policy/target_labels.parquet", TARGET_LABELS_SCHEMA)
        verify_parquet_schema(output_resolved / "policy/review_items.parquet", REVIEW_ITEMS_SCHEMA)

        if not ev_df["evidence_id"].is_unique:
            raise AssertionError("label_evidence.parquet PK is not unique!")
        if not tl_df["target_label_id"].is_unique:
            raise AssertionError("target_labels.parquet PK is not unique!")
        if not set(tl_df["state"]).issubset({"1", "0", "unknown"}):
            raise AssertionError("target_labels.parquet state contains invalid values!")
        if not tl_df["label_weight"].isna().all():
            raise AssertionError("Dataset v1 requires label_weight to remain null!")
        if not (tl_df["weight_policy"] == "unset_downstream").all():
            raise AssertionError("Dataset v1 requires weight_policy == 'unset_downstream'!")
        # Weak negatives default loss_mask == 0
        neg_rows = tl_df[tl_df["state"] == "0"]
        if not neg_rows.empty and not (neg_rows["loss_mask"] == 0).all():
            raise AssertionError("Weak negative rows must default to loss_mask == 0!")

        expected_audio_ids = set(
            files_df.loc[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried"), "instance_id"]
        )
        if set(cmap_df["instance_id"]) != expected_audio_ids:
            raise AssertionError("canonical_label_map.parquet instance_id set mismatch!")

        LOGGER.info("Stage 5a verify-only passed (%d target_label rows).", len(tl_df))
        return {"status": "verified", "target_label_rows": len(tl_df)}

    if not files_path.exists():
        if dry_run:
            LOGGER.info("Stage 5a dry-run: facts/files.parquet not yet generated.")
            return {"status": "dry_run_ok"}
        raise FileNotFoundError("Stage 1 output facts/files.parquet not found. Run Stages 0-4 first.")

    if not dry_run:
        verify_stage_checksums(output_resolved, "1", expected_fingerprints={"config_hash": config_hash})
    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)

    if not dry_run:
        for st in ("2", "3", "4"):
            verify_stage_checksums(
                output_resolved, st, expected_fingerprints={"config_hash": config_hash, "files_signature": files_sig}
            )

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        LOGGER.info("Stage 5a dry-run: %d audio instances queued for source/folder label mapping.", len(audio_df))
        return {"status": "dry_run_ok", "audio_files": len(audio_df)}

    expected_fp = {"files_signature": files_sig, "config_hash": config_hash}
    if resume and is_stage_completed(output_resolved, "5a", expected_fingerprints=expected_fp, verify_checksums=True):
        tl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")
        LOGGER.info("Stage 5a already completed (%d target_label rows); skipping.", len(tl_df))
        return {"status": "skipped_completed", "target_label_rows": len(tl_df)}

    mark_stage_started(output_resolved, "5a", run_id)

    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    hg_df = pd.read_parquet(output_resolved / "facts/hard_groups.parquet")
    merged = (
        sm_df.merge(hg_df[["instance_id", "hard_group_id", "cross_class_conflict"]], on="instance_id", how="left")
        .sort_values("instance_id")
        .reset_index(drop=True)
    )

    targets = list(config.labels.target_ids)
    folder_map = dict(config.labels.folder_to_target_map)
    rule_ver = f"stage5a_v{config.schema_version}_{config.dataset_version}"

    ev_rows: list[dict[str, Any]] = []
    cmap_rows: list[dict[str, Any]] = []
    tl_rows: list[dict[str, Any]] = []
    rev_rows: list[dict[str, Any]] = []

    progress = ProgressReporter(LOGGER, "5a", "label_contract", len(merged), every=1000, min_interval_s=10.0, unit="files")
    for _, row in merged.iterrows():
        progress.update(1)
        iid = str(row["instance_id"])
        fcat = str(row["folder_category"])
        site = str(row["source_site"])
        s_label = str(row["source_label"]).strip() if pd.notna(row["source_label"]) else ""
        also_sp = str(row["also_species"]).strip() if pd.notna(row["also_species"]) else ""
        esc_cid = int(row["esc50_class_id"]) if pd.notna(row["esc50_class_id"]) else None
        hg_conflict = bool(row.get("cross_class_conflict") or False)
        prov_conflict = bool(row.get("provenance_conflict_flag") or False)

        # 1. Folder category evidence
        folder_target = folder_map.get(fcat)
        folder_ev_ids: dict[str, str] = {}
        if folder_target in targets:
            ev_id = make_evidence_id(iid, "folder_category", f"{fcat}->{folder_target}")
            folder_ev_ids[folder_target] = ev_id
            ev_rows.append(
                {
                    "evidence_id": ev_id,
                    "instance_id": iid,
                    "target_id": folder_target,
                    "auxiliary_category": "target_folder",
                    "raw_label": fcat,
                    "evidence_source": "folder_category",
                    "proposed_state": "1",
                    "label_scope": "recording",
                    "label_strength": "weak",
                    "confidence": 0.85,
                    "rule_version": rule_ver,
                }
            )
        else:
            ev_id = make_evidence_id(iid, "folder_category", f"{fcat}->unresolved")
            ev_rows.append(
                {
                    "evidence_id": ev_id,
                    "instance_id": iid,
                    "target_id": "all_targets",
                    "auxiliary_category": fcat,
                    "raw_label": fcat,
                    "evidence_source": "folder_category",
                    "proposed_state": "unknown",
                    "label_scope": "recording",
                    "label_strength": "unresolved",
                    "confidence": 0.0,
                    "rule_version": rule_ver,
                }
            )

        # 2. Source metadata label & co-occurrence (also_species) & ESC-50 class evidence
        src_targets_primary = _match_targets_in_text(s_label)
        src_targets_also = _match_targets_in_text(also_sp)
        src_all_targets = src_targets_primary | src_targets_also

        aux_nature = "unresolved"
        src_ev_ids: dict[str, list[str]] = {t: [] for t in targets}
        neg_ev_ids: list[str] = []

        for t_hit in sorted(src_targets_primary):
            ev_id = make_evidence_id(iid, "source_label", f"{s_label}->{t_hit}")
            src_ev_ids[t_hit].append(ev_id)
            ev_rows.append(
                {
                    "evidence_id": ev_id,
                    "instance_id": iid,
                    "target_id": t_hit,
                    "auxiliary_category": "target_source_label",
                    "raw_label": s_label,
                    "evidence_source": "source_metadata_primary",
                    "proposed_state": "1",
                    "label_scope": "recording",
                    "label_strength": "weak",
                    "confidence": 0.90,
                    "rule_version": rule_ver,
                }
            )

        for t_hit in sorted(src_targets_also):
            ev_id = make_evidence_id(iid, "also_species", f"{also_sp}->{t_hit}")
            src_ev_ids[t_hit].append(ev_id)
            ev_rows.append(
                {
                    "evidence_id": ev_id,
                    "instance_id": iid,
                    "target_id": t_hit,
                    "auxiliary_category": "target_also_species",
                    "raw_label": also_sp,
                    "evidence_source": "source_metadata_also_species",
                    "proposed_state": "1",
                    "label_scope": "recording",
                    "label_strength": "weak",
                    "confidence": 0.85,
                    "rule_version": rule_ver,
                }
            )

        # Determine exclusive non-target bird or non-bird environmental evidence
        has_meaningful_src = _is_meaningful_species_label(s_label)
        if esc_cid is not None:
            cls_name = ESC50_CLASS_NAMES.get(esc_cid, f"esc50_class_{esc_cid}")
            if esc_cid in ESC50_GENERIC_UNCERTAIN_BIRD_CLASSES:
                # Generic/mixed wild birds (14=chirping_birds) MUST stay unknown unless proven target-free
                aux_nature = "generic_mixed_avian_uncertain" if not src_all_targets else "target_present"
                if not src_all_targets:
                    ev_id = make_evidence_id(iid, "esc50_class", f"{esc_cid}:{cls_name}")
                    ev_rows.append(
                        {
                            "evidence_id": ev_id,
                            "instance_id": iid,
                            "target_id": "all_targets",
                            "auxiliary_category": f"esc50_generic_avian:{cls_name}",
                            "raw_label": cls_name,
                            "evidence_source": "esc50_taxonomy",
                            "proposed_state": "unknown",
                            "label_scope": "recording",
                            "label_strength": "unresolved",
                            "confidence": 0.0,
                            "rule_version": rule_ver,
                        }
                    )
            elif esc_cid in ESC50_SPECIFIC_BIRD_CLASSES:
                aux_nature = "known_non_target_bird_or_avian" if not src_all_targets else "target_present"
                if not src_all_targets:
                    ev_id = make_evidence_id(iid, "esc50_class", f"{esc_cid}:{cls_name}")
                    neg_ev_ids.append(ev_id)
                    ev_rows.append(
                        {
                            "evidence_id": ev_id,
                            "instance_id": iid,
                            "target_id": "all_targets",
                            "auxiliary_category": f"esc50_bird:{cls_name}",
                            "raw_label": cls_name,
                            "evidence_source": "esc50_taxonomy",
                            "proposed_state": "0",
                            "label_scope": "recording",
                            "label_strength": "weak",
                            "confidence": 0.85,
                            "rule_version": rule_ver,
                        }
                    )
            else:
                aux_nature = "known_non_bird_environmental" if not src_all_targets else "target_present"
                if not src_all_targets:
                    ev_id = make_evidence_id(iid, "esc50_class", f"{esc_cid}:{cls_name}")
                    neg_ev_ids.append(ev_id)
                    ev_rows.append(
                        {
                            "evidence_id": ev_id,
                            "instance_id": iid,
                            "target_id": "all_targets",
                            "auxiliary_category": f"esc50_env:{cls_name}",
                            "raw_label": cls_name,
                            "evidence_source": "esc50_taxonomy",
                            "proposed_state": "0",
                            "label_scope": "recording",
                            "label_strength": "weak",
                            "confidence": 0.90,
                            "rule_version": rule_ver,
                        }
                    )
        elif has_meaningful_src and not src_all_targets and site != "unknown":
            # Exclusive verified non-target species from a known download site (e.g., Xeno-canto / Macaulay)
            aux_nature = "known_non_target_bird"
            ev_id = make_evidence_id(iid, "source_non_target", s_label)
            neg_ev_ids.append(ev_id)
            ev_rows.append(
                {
                    "evidence_id": ev_id,
                    "instance_id": iid,
                    "target_id": "all_targets",
                    "auxiliary_category": s_label,
                    "raw_label": s_label,
                    "evidence_source": "source_metadata_non_target",
                    "proposed_state": "0",
                    "label_scope": "recording",
                    "label_strength": "weak",
                    "confidence": 0.85,
                    "rule_version": rule_ver,
                }
            )
        elif src_all_targets:
            aux_nature = "target_present"

        # 3. Check conflict between folder label and source label (or Stage 4 cross-class conflict)
        folder_vs_source_conflict = False
        if folder_target in targets:
            if has_meaningful_src and folder_target not in src_all_targets and (src_targets_primary or aux_nature in {"known_non_target_bird", "known_non_bird_environmental", "known_non_target_bird_or_avian"}):
                folder_vs_source_conflict = True
            if esc_cid is not None and folder_target not in src_all_targets:
                folder_vs_source_conflict = True

        has_conflict = folder_vs_source_conflict or hg_conflict or prov_conflict
        if folder_vs_source_conflict:
            rev_rows.append(
                {
                    "review_item_id": make_review_item_id(iid, "folder_vs_source_label_conflict"),
                    "entity_id": iid,
                    "issue_type": "folder_vs_source_label_conflict",
                    "severity": "high",
                    "evidence": f"folder={fcat};source_label={s_label!r};also_species={also_sp!r};esc50_class={esc_cid}",
                    "default_disposition": "preserve_both_mark_canonical_unknown",
                    "review_state": "open",
                }
            )
        if hg_conflict:
            rev_rows.append(
                {
                    "review_item_id": make_review_item_id(iid, "cross_class_hard_group_conflict"),
                    "entity_id": iid,
                    "issue_type": "cross_class_hard_group_conflict",
                    "severity": "high",
                    "evidence": f"hard_group_id={row.get('hard_group_id')};folder={fcat};source_label={s_label!r}",
                    "default_disposition": "hold_canonical_unknown_exclude_from_splits",
                    "review_state": "open",
                }
            )

        # 4. Build per-target {1, 0, unknown} states
        pos_targets_for_map: set[str] = set()
        for t in targets:
            t_ev_ids: list[str] = []
            if t in folder_ev_ids:
                t_ev_ids.append(folder_ev_ids[t])
            t_ev_ids.extend(src_ev_ids[t])
            t_ev_ids.extend(neg_ev_ids)

            in_folder = folder_target == t
            in_source = t in src_all_targets

            if has_conflict and (in_folder or in_source or bool(neg_ev_ids)):
                state = "unknown"
                origin = "conflict_unresolved"
                strength = "unresolved"
                loss_mask = 0
                weak_neg_elig = False
                eval_basis = "conflict_requires_review"
            elif in_folder and in_source:
                state = "1"
                origin = "folder_and_source_corroborated"
                strength = "weak"
                loss_mask = 1
                weak_neg_elig = False
                eval_basis = "recording_bag_source_folder"
                pos_targets_for_map.add(t)
            elif in_folder:
                state = "1"
                origin = "folder_category"
                strength = "weak"
                loss_mask = 1
                weak_neg_elig = False
                eval_basis = "recording_bag_folder_only"
                pos_targets_for_map.add(t)
            elif in_source:
                state = "1"
                origin = "source_metadata"
                strength = "weak"
                loss_mask = 1
                weak_neg_elig = False
                eval_basis = "recording_bag_source_metadata"
                pos_targets_for_map.add(t)
            elif neg_ev_ids and folder_target is None and not src_all_targets:
                # Exclusive verified non-target bird or non-bird environment with no target/folder conflict
                state = "0"
                origin = "source_metadata"
                strength = "weak"
                loss_mask = int(config.labels.weak_negative_default_loss_mask)
                weak_neg_elig = True
                eval_basis = "weak_negative_source_verified"
            else:
                # Unknown is NEVER converted to 0!
                state = "unknown"
                origin = "unresolved"
                strength = "unresolved"
                loss_mask = 0
                weak_neg_elig = False
                eval_basis = "unresolved_no_negative_evidence"

            tl_rows.append(
                {
                    "target_label_id": make_target_label_id(iid, t, "recording"),
                    "entity_id": iid,
                    "target_id": t,
                    "state": state,
                    "label_scope": "recording",
                    "label_origin": origin,
                    "label_strength": strength,
                    "label_weight": None,
                    "weight_policy": config.labels.weight_policy_default,
                    "loss_mask": int(loss_mask),
                    "weak_negative_eligible": bool(weak_neg_elig),
                    "eval_label_basis": eval_basis,
                    "evidence_ids": ";".join(t_ev_ids),
                }
            )

        cmap_rows.append(
            {
                "instance_id": iid,
                "folder_category": fcat,
                "source_site": site,
                "source_label": s_label or None,
                "also_species": also_sp or None,
                "mapped_targets_positive": ";".join(sorted(pos_targets_for_map)),
                "auxiliary_nature": aux_nature,
                "has_label_conflict": bool(has_conflict),
                "mapping_rule_version": rule_ver,
            }
        )

    ev_df = pd.DataFrame(ev_rows, columns=[f.name for f in LABEL_EVIDENCE_SCHEMA])
    cmap_df = pd.DataFrame(cmap_rows, columns=[f.name for f in CANONICAL_LABEL_MAP_SCHEMA])
    tl_df = pd.DataFrame(tl_rows, columns=[f.name for f in TARGET_LABELS_SCHEMA])
    rev_df = pd.DataFrame(rev_rows, columns=[f.name for f in REVIEW_ITEMS_SCHEMA])

    write_parquet(ev_df, output_resolved / "facts/label_evidence.parquet", schema=LABEL_EVIDENCE_SCHEMA)
    write_parquet(cmap_df, output_resolved / "facts/canonical_label_map.parquet", schema=CANONICAL_LABEL_MAP_SCHEMA)
    write_parquet(tl_df, output_resolved / "policy/target_labels.parquet", schema=TARGET_LABELS_SCHEMA)
    write_parquet(rev_df, output_resolved / "policy/review_items.parquet", schema=REVIEW_ITEMS_SCHEMA)

    contract_yaml = {
        "rule_version": rule_ver,
        "target_ids": targets,
        "state_enum": ["1", "0", "unknown"],
        "label_scope": "recording",
        "label_weight": None,
        "weight_policy": config.labels.weight_policy_default,
        "weak_negative_default_loss_mask": int(config.labels.weak_negative_default_loss_mask),
        "unknown_is_not_negative": True,
        "window_positive_from_recording_label_or_activity": False,
        "uses_learned_model_scores": False,
    }
    atomic_write_yaml(output_resolved / "policy/training_label_contract.yaml", contract_yaml)

    pos_cnt = int((tl_df["state"] == "1").sum()) if not tl_df.empty else 0
    neg_cnt = int((tl_df["state"] == "0").sum()) if not tl_df.empty else 0
    unk_cnt = int((tl_df["state"] == "unknown").sum()) if not tl_df.empty else 0
    wn_files = int(tl_df.loc[tl_df["weak_negative_eligible"], "entity_id"].nunique()) if not tl_df.empty else 0

    report_lines = [
        "# BioCASE Stage 5a Recording-Level Label Contract Report",
        "",
        f"- **Audio Instances Mapped:** {len(cmap_df)}",
        f"- **Target Label Rows (`instance x 3 targets`):** {len(tl_df)}",
        f"- **Weak Positives (`state=1`):** {pos_cnt}",
        f"- **Weak Negatives (`state=0`, `loss_mask=0`):** {neg_cnt} (across {wn_files} recordings)",
        f"- **Unknown (`state=unknown`):** {unk_cnt}",
        f"- **Review Items (Conflicts):** {len(rev_df)}",
        "",
        "Note: Stage 5a uses source metadata and folder/category labels only (zero learned-model inputs).",
        "Unknown states are preserved and never converted to zero.",
        "",
    ]
    atomic_write_text(output_resolved / "reports/label_contract_report.md", "\n".join(report_lines))

    metrics = {
        "audio_files": len(cmap_df),
        "target_label_rows": len(tl_df),
        "weak_positives": pos_cnt,
        "weak_negatives": neg_cnt,
        "weak_negative_recordings": wn_files,
        "unknown_states": unk_cnt,
        "review_items": len(rev_df),
    }
    mark_stage_completed(
        output_resolved, "5a", run_id, outputs=STAGE5A_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 5a completed: %s", metrics)
    return {"status": "completed", **metrics}
