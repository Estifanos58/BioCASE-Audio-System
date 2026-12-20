"""Stage 9: Clean negative stratification, contamination exclusion, and deduplicated duration budget."""

from __future__ import annotations

import logging
from collections import defaultdict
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
from biocase_pipeline.ids import make_negative_record_id
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage9")

STAGE9_OUTPUTS = [
    "policy/negative_strata.parquet",
    "reports/negative_duration_budget.md",
    "reports/negative_eligibility_report.md",
]

NEGATIVE_STRATA_SCHEMA = pa.schema(
    [
        ("negative_record_id", pa.string()),
        ("instance_id", pa.string()),
        ("target_id", pa.string()),
        ("hard_group_id", pa.string()),
        ("split_role", pa.string()),
        ("formal_use_status", pa.string()),
        ("source_class", pa.string()),
        ("taxonomy_supergroup", pa.string()),
        ("bag_state", pa.string()),
        ("weak_negative_eligible", pa.bool_()),
        ("contamination_screen_complete", pa.bool_()),
        ("contamination_flagged_for_target", pa.bool_()),
        ("contamination_flagged_any_target", pa.bool_()),
        ("negative_stratum", pa.string()),
        ("clean_negative_eligible", pa.bool_()),
        ("decoded_duration_s", pa.float64()),
        ("hard_group_rep_duration_s", pa.float64()),
        ("dedup_weight", pa.float64()),
        ("exclusion_reason", pa.string()),
    ]
)


def run_stage9(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 9: stratify clean negatives and compute hard-group deduplicated negative hours."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 9 verify-only.")
        verify_stage_checksums(output_resolved, "5b", expected_fingerprints={"config_hash": config_hash})
        verify_stage_checksums(output_resolved, "6", expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "9", expected_fingerprints=expected_fp)
        neg_df = verify_parquet_schema(output_resolved / "policy/negative_strata.parquet", NEGATIVE_STRATA_SCHEMA)
        return {"status": "verified", "rows": len(neg_df)}

    if not is_stage_completed(output_resolved, "6") or not is_stage_completed(output_resolved, "5b"):
        raise RuntimeError("Stage 9 requires Stages 6 and 5b to be completed first.")
    verify_stage_checksums(output_resolved, "6", expected_fingerprints={"config_hash": config_hash})
    verify_stage_checksums(output_resolved, "5b", expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
    }

    if resume and is_stage_completed(output_resolved, "9", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "9", expected_fingerprints=expected_fp)
        neg_df = pd.read_parquet(output_resolved / "policy/negative_strata.parquet")
        LOGGER.info("Stage 9 already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "rows": len(neg_df)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {"status": "dry_run", "instances": len(audio_df)}

    mark_stage_started(output_resolved, "9", run_id)

    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
    cmap_df = pd.read_parquet(output_resolved / "facts/canonical_label_map.parquet")
    lbl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")
    scr_df = pd.read_parquet(output_resolved / "facts/model_screen_summary.parquet")
    cont_df = pd.read_parquet(output_resolved / "facts/target_contamination_candidates.parquet")

    dur_by_iid = {
        str(r.instance_id): float(r.decoded_duration_s) if pd.notna(r.decoded_duration_s) else 0.0
        for r in meas_df.itertuples(index=False)
    }
    dec_by_iid = {str(r.instance_id): str(r.decode_status) for r in dec_df.itertuples(index=False)}
    sa_by_iid = {str(r["instance_id"]): r for r in sa_df.to_dict(orient="records")}
    cmap_by_iid = {str(r["instance_id"]): r for r in cmap_df.to_dict(orient="records")}

    # BirdNET completeness governs formal contamination screening completeness
    bn_model = config.birdnet.model
    bn_screen_ok: dict[str, bool] = {}
    for r in scr_df[scr_df["model_name"] == bn_model].itertuples(index=False):
        bn_screen_ok[str(r.instance_id)] = str(r.screen_status) == "ok"

    cont_pairs: set[tuple[str, str]] = set()
    cont_any_iid: set[str] = set()
    for r in cont_df.itertuples(index=False):
        cont_pairs.add((str(r.instance_id), str(r.target_id)))
        cont_any_iid.add(str(r.instance_id))

    lbl_rec = lbl_df[lbl_df["label_scope"] == "recording"]
    lbl_map: dict[tuple[str, str], tuple[str, bool]] = {
        (str(r.entity_id), str(r.target_id)): (str(r.state), bool(r.weak_negative_eligible))
        for r in lbl_rec.itertuples(index=False)
    }

    audio_iids = sorted(audio_df["instance_id"].astype(str).tolist())
    target_ids = list(config.labels.target_ids)
    # Compute hard_group representative duration and member count per (split_role, hard_group_id)
    hg_durs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for iid in audio_iids:
        sa = sa_by_iid[iid]
        hg_durs[(str(sa["split_role"]), str(sa["hard_group_id"]))].append(max(0.0, dur_by_iid.get(iid, 0.0)))

    hg_rep_dur = {k: max(v) if v else 0.0 for k, v in hg_durs.items()}
    hg_count = {k: max(1, len(v)) for k, v in hg_durs.items()}

    rows: list[dict[str, Any]] = []
    progress = ProgressReporter(LOGGER, "9", "neg_strata", len(audio_iids), every=1000, min_interval_s=10.0, unit="files")
    for iid in audio_iids:
        progress.update(1)
        sa = sa_by_iid[iid]
        cm = cmap_by_iid[iid]
        hg_id = str(sa["hard_group_id"])
        split_role = str(sa["split_role"])
        formal_status = str(sa["formal_use_status"])
        dec_ok = dec_by_iid.get(iid, "missing") == "ok"
        dur_s = max(0.0, dur_by_iid.get(iid, 0.0))
        rep_dur = hg_rep_dur[(split_role, hg_id)]
        cnt_hg = hg_count[(split_role, hg_id)]
        dedup_w = 1.0 / cnt_hg

        aux_nature = str(cm.get("auxiliary_nature") or "unresolved")
        if aux_nature == "known_non_bird_environmental":
            supergroup = "environment"
        elif aux_nature in {"known_non_target_bird", "known_non_target_bird_or_avian"}:
            supergroup = "other_bird"
        elif aux_nature == "target_present" or str(cm.get("folder_category") or "") in config.labels.folder_to_target_map:
            supergroup = "target_bird"
        else:
            supergroup = "unresolved"
        src_cls = str(cm.get("source_label") or cm.get("folder_category") or "")
        screen_ok = bool(bn_screen_ok.get(iid, False))
        flagged_any = iid in cont_any_iid

        for t in target_ids:
            bag_state, weak_neg_elig = lbl_map.get((iid, t), ("unknown", False))
            flagged_target = (iid, t) in cont_pairs

            excl_reasons: list[str] = []
            if not dec_ok:
                excl_reasons.append("decode_not_ok")
            if formal_status != "permitted":
                excl_reasons.append(f"formal_use_{formal_status}")

            if bag_state == "1":
                stratum = "target_positive"
                clean_elig = False
                excl_reasons.append("positive_for_target")
            elif bag_state == "unknown":
                # Strict rule: unknown is NEVER silently converted to negative
                stratum = "unknown_not_negative"
                clean_elig = False
                excl_reasons.append("unknown_label_excluded_from_negatives")
            else:
                # bag_state == "0"
                if flagged_target or (supergroup in ("other_bird", "environment") and flagged_any):
                    stratum = "quarantined_contaminated"
                    clean_elig = False
                    excl_reasons.append("stage5b_contamination_flagged")
                elif config.birdnet.skipped_stage_makes_contamination_screen_incomplete and not screen_ok:
                    stratum = "screen_incomplete"
                    clean_elig = False
                    excl_reasons.append("contamination_screen_incomplete")
                elif supergroup == "environment":
                    stratum = "environment_clean"
                    clean_elig = dec_ok and weak_neg_elig
                elif supergroup == "other_bird":
                    stratum = "other_bird_clean"
                    clean_elig = dec_ok and weak_neg_elig
                elif supergroup == "target_bird":
                    stratum = "cross_target_weak_negative_clean"
                    clean_elig = dec_ok and weak_neg_elig
                else:
                    stratum = "unknown_not_negative"
                    clean_elig = False
                    excl_reasons.append("unresolved_supergroup")

            rows.append(
                {
                    "negative_record_id": make_negative_record_id(f"{iid}|{t}|{stratum}"),
                    "instance_id": iid,
                    "target_id": t,
                    "hard_group_id": hg_id,
                    "split_role": split_role,
                    "formal_use_status": formal_status,
                    "source_class": src_cls,
                    "taxonomy_supergroup": supergroup,
                    "bag_state": bag_state,
                    "weak_negative_eligible": weak_neg_elig,
                    "contamination_screen_complete": screen_ok,
                    "contamination_flagged_for_target": flagged_target,
                    "contamination_flagged_any_target": flagged_any,
                    "negative_stratum": stratum,
                    "clean_negative_eligible": clean_elig and formal_status == "permitted",
                    "decoded_duration_s": dur_s,
                    "hard_group_rep_duration_s": rep_dur,
                    "dedup_weight": dedup_w,
                    "exclusion_reason": ";".join(excl_reasons) if excl_reasons else "eligible",
                }
            )

    neg_df = (
        pd.DataFrame(rows, columns=[f.name for f in NEGATIVE_STRATA_SCHEMA])
        .sort_values(["instance_id", "target_id"])
        .reset_index(drop=True)
    )
    write_parquet(neg_df, output_resolved / "policy/negative_strata.parquet", schema=NEGATIVE_STRATA_SCHEMA)

    # Compute deduplicated clean negative hours per (target_id, split_role, negative_stratum)
    clean_df = neg_df[neg_df["clean_negative_eligible"]].copy()
    dedup_df = (
        clean_df.sort_values(["target_id", "split_role", "negative_stratum", "hard_group_id", "decoded_duration_s"], ascending=[True, True, True, True, False])
        .drop_duplicates(subset=["target_id", "split_role", "negative_stratum", "hard_group_id"])
    )

    budget_lines = [
        "# BioCASE Stage 9 Deduplicated Negative Duration Budget",
        "",
        "- Duration budget deduplicates duplicate/near-duplicate members per `(target_id, split_role, stratum, hard_group_id)`.",
        "- Unknown labels (`state='unknown'`) are never converted to negatives (`unknown_not_negative`).",
        "",
        "| Target | Split Role | Clean Negative Stratum | Unique Hard Groups | Raw Hours | Deduplicated Hours |",
        "|---|---|---|---:|---:|---:|",
    ]
    if len(clean_df) > 0:
        raw_grp = clean_df.groupby(["target_id", "split_role", "negative_stratum"])["decoded_duration_s"].sum()
        dedup_grp = dedup_df.groupby(["target_id", "split_role", "negative_stratum"]).agg(
            groups=("hard_group_id", "nunique"),
            sec=("hard_group_rep_duration_s", "sum"),
        )
        for idx, row in dedup_grp.iterrows():
            raw_h = float(raw_grp.loc[idx]) / 3600.0
            ded_h = float(row["sec"]) / 3600.0
            budget_lines.append(
                f"| `{idx[0]}` | `{idx[1]}` | `{idx[2]}` | {int(row['groups'])} | {raw_h:.4f} | {ded_h:.4f} |"
            )
    else:
        budget_lines.append("| (none) | - | - | 0 | 0.0000 | 0.0000 |")
    atomic_write_text(output_resolved / "reports/negative_duration_budget.md", "\n".join(budget_lines) + "\n")

    strat_counts = neg_df.groupby(["target_id", "negative_stratum"]).size().to_dict()
    elig_lines = [
        "# BioCASE Stage 9 Negative Eligibility & Quarantine Report",
        "",
        f"- **Total Instance x Target Rows:** {len(neg_df)}",
        f"- **Clean Permitted Negative Rows:** {int(neg_df['clean_negative_eligible'].sum())}",
        f"- **Quarantined Contamination Rows:** {int((neg_df['negative_stratum'] == 'quarantined_contaminated').sum())}",
        f"- **Screen-Incomplete Rows:** {int((neg_df['negative_stratum'] == 'screen_incomplete').sum())}",
        f"- **Unknown Excluded from Negatives:** {int((neg_df['negative_stratum'] == 'unknown_not_negative').sum())}",
        "",
        "| Target | Negative Stratum | Rows |",
        "|---|---|---:|",
    ]
    for (t, s), cnt in sorted(strat_counts.items()):
        elig_lines.append(f"| `{t}` | `{s}` | {int(cnt)} |")
    atomic_write_text(output_resolved / "reports/negative_eligibility_report.md", "\n".join(elig_lines) + "\n")

    metrics = {
        "rows": len(neg_df),
        "clean_negative_rows": int(neg_df["clean_negative_eligible"].sum()),
        "quarantined_rows": int((neg_df["negative_stratum"] == "quarantined_contaminated").sum()),
        "screen_incomplete_rows": int((neg_df["negative_stratum"] == "screen_incomplete").sum()),
        "dedup_clean_hours_total": round(float(dedup_df["hard_group_rep_duration_s"].sum() / 3600.0), 4)
        if len(dedup_df)
        else 0.0,
    }
    mark_stage_completed(
        output_resolved, "9", run_id, outputs=STAGE9_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 9 completed: %s", metrics)
    return {"status": "completed", **metrics}
