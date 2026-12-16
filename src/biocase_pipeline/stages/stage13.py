"""Stage 13: Final structural release validation, checksums manifest, dataset card, and limitations report."""

from __future__ import annotations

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
from biocase_pipeline.io_utils import atomic_write_json, atomic_write_text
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
        import json

        val_data = json.loads(val_json_p.read_text(encoding="utf-8"))
        if not val_data.get("overall_passed"):
            raise AssertionError(f"Release validation previously recorded failure: {val_data}")
        return {"status": "verified", "overall_passed": True, "gates_checked": len(val_data.get("gates", {}))}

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

    # Load all core Parquet tables
    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    sh_df = pd.read_parquet(output_resolved / "facts/signal_health.parquet")
    st_df = pd.read_parquet(output_resolved / "facts/stereo_diagnostics.parquet")
    dup_df = pd.read_parquet(output_resolved / "facts/duplicate_analysis_manifest.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    gl_df = pd.read_parquet(output_resolved / "facts/group_links.parquet")
    hg_df = pd.read_parquet(output_resolved / "facts/hard_groups.parquet")
    sc_df = pd.read_parquet(output_resolved / "facts/session_clusters.parquet")
    ev_df = pd.read_parquet(output_resolved / "facts/label_evidence.parquet")
    cmap_df = pd.read_parquet(output_resolved / "facts/canonical_label_map.parquet")
    tl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")
    sg_df = pd.read_parquet(output_resolved / "policy/split_groups.parquet")
    sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
    can_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
    mev_df = pd.read_parquet(output_resolved / "facts/model_evidence.parquet")
    scr_df = pd.read_parquet(output_resolved / "facts/model_screen_summary.parquet")
    conc_df = pd.read_parquet(output_resolved / "facts/model_concordance.parquet")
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
    try:
        verify_inventoried_files_integrity(files_df, dataset_resolved)
        gates["source_immutability"] = {"passed": True, "detail": f"Verified {len(files_df)} source entries unchanged."}
    except Exception as exc:
        gates["source_immutability"] = {"passed": False, "detail": str(exc)}

    # Gate 2: Primary key uniqueness
    pk_checks = [
        _check_unique(files_df, "instance_id", "files"),
        _check_unique(dec_df, "instance_id", "decode_results"),
        _check_unique(meas_df, "instance_id", "audio_measurements"),
        _check_unique(sh_df, "instance_id", "signal_health"),
        _check_unique(st_df, "instance_id", "stereo_diagnostics"),
        _check_unique(dup_df, "instance_id", "duplicate_analysis_manifest"),
        _check_unique(sm_df, "source_metadata_id", "source_metadata"),
        _check_unique(sm_df, "instance_id", "source_metadata"),
        _check_unique(gl_df, "link_id", "group_links"),
        _check_unique(hg_df, "instance_id", "hard_groups"),
        _check_unique(sc_df, "instance_id", "session_clusters"),
        _check_unique(ev_df, "evidence_id", "label_evidence"),
        _check_unique(cmap_df, "instance_id", "canonical_label_map"),
        _check_unique(tl_df, "target_label_id", "target_labels"),
        _check_unique(sg_df, "split_group_id", "split_groups"),
        _check_unique(sa_df, "instance_id", "split_assignments"),
        _check_unique(can_df, "derivative_id", "canonical_audio_manifest"),
        _check_unique(mev_df, "model_evidence_id", "model_evidence"),
        _check_unique(act_int_df, "activity_id", "activity_intervals"),
        _check_unique(act_sum_df, "instance_id", "activity_summary"),
        _check_unique(neg_df, "negative_record_id", "negative_strata"),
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

    # Gate 3: Foreign keys & zero non-audio contamination in audio-only child tables
    audio_iids = set(audio_df["instance_id"].astype(str))
    non_audio_iids = set(files_df.loc[~files_df["is_audio"], "instance_id"].astype(str))
    fk_tables = [
        ("source_metadata", sm_df),
        ("hard_groups", hg_df),
        ("session_clusters", sc_df),
        ("canonical_label_map", cmap_df),
        ("split_assignments", sa_df),
        ("canonical_audio_manifest", can_df),
        ("activity_summary", act_sum_df),
        ("negative_strata", neg_df),
        ("window_eligibility", el_df),
        ("evaluation_window_index", idx_df),
        ("shortcut_features", shrt_df),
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
    if not set(sa_df["split_group_id"].astype(str)).issubset(set(sg_df["split_group_id"].astype(str))):
        fk_errors.append("split_assignments.split_group_id missing in split_groups")
    gates["foreign_keys_and_audio_only"] = {
        "passed": len(fk_errors) == 0,
        "detail": "; ".join(fk_errors) if fk_errors else f"All {len(fk_tables)} child tables match audio instance_ids cleanly.",
    }

    # Gate 4: Split exclusivity & formal_use_status enforcement
    formal_sa = sa_df[sa_df["split_role"].isin(config.splits.roles)]
    split_errors: list[str] = []
    if not formal_sa.empty:
        if not (formal_sa["formal_use_status"] == "permitted").all():
            split_errors.append("Non-permitted instance found in formal splits")
        if (formal_sa.groupby("split_group_id")["split_role"].nunique() > 1).any():
            split_errors.append("split_group_id crosses formal split roles")
        if (formal_sa.groupby("hard_group_id")["split_role"].nunique() > 1).any():
            split_errors.append("hard_group_id crosses formal split roles")
        if (formal_sa.groupby("session_cluster_id")["split_role"].nunique() > 1).any():
            split_errors.append("session_cluster_id crosses formal split roles")
    gates["split_exclusivity_and_formal_use"] = {
        "passed": len(split_errors) == 0,
        "detail": "; ".join(split_errors) if split_errors else f"Zero leakage across {len(formal_sa)} permitted split assignments.",
    }

    # Gate 5: Three-state label contract + silver non-fabrication contract
    lbl_errors: list[str] = []
    allowed_states = {"1", "0", "unknown"}
    if not set(tl_df["state"].astype(str)).issubset(allowed_states):
        lbl_errors.append("target_labels contains invalid state")
    if not tl_df["label_weight"].isna().all():
        lbl_errors.append("target_labels.label_weight must remain null")
    if not (tl_df["weight_policy"] == config.labels.weight_policy_default).all():
        lbl_errors.append("target_labels.weight_policy altered")
    wn_rows = tl_df[tl_df["weak_negative_eligible"]]
    if not wn_rows.empty and not (wn_rows["loss_mask"] == 0).all():
        lbl_errors.append("weak_negative_eligible row has non-zero loss_mask")
    if not config.paths.localized_annotations_manifest and not wtl_df.empty:
        if (wtl_df["state"] == "1").any():
            lbl_errors.append("window_target_labels fabricated positive state without localized_annotations_manifest")
    if not swl_df.empty:
        if swl_df["is_verified_ground_truth"].any() or swl_df["may_use_for_natural_window_eval"].any():
            lbl_errors.append("silver_window_labels claimed verified ground truth or natural window eval")
        if (swl_df.loc[swl_df["split_role"] == "locked_test", "silver_loss_mask"] != 0).any():
            lbl_errors.append("silver_window_labels leaked non-zero loss_mask into locked_test")
    gates["label_and_silver_contract"] = {
        "passed": len(lbl_errors) == 0,
        "detail": "; ".join(lbl_errors) if lbl_errors else "Three-state, null-weight, unlocalized-unknown & silver boundaries verified.",
    }

    # Gate 6: Window no-padding & canonical WAV checksums
    win_errors: list[str] = []
    if not idx_df.empty and idx_df["is_padded"].any():
        win_errors.append("evaluation_window_index contains padded windows")
    bad_wavs = 0
    for r in can_df[can_df["status"] == "ok"].itertuples(index=False):
        p = output_resolved / Path(str(r.relative_path))
        if not p.exists() or sha256_file(p) != str(r.file_sha256):
            bad_wavs += 1
    if bad_wavs:
        win_errors.append(f"{bad_wavs} canonical WAV(s) failed SHA-256 verification")
    gates["window_no_padding_and_audio_hashes"] = {
        "passed": len(win_errors) == 0,
        "detail": "; ".join(win_errors) if win_errors else f"Verified {len(idx_df)} unpadded windows and all canonical WAV SHA-256 hashes.",
    }

    # Gate 7: Augmentation split safety
    aug_ok = True
    aug_detail = f"Verified {len(pool_df)} pool rows strictly confined to train & permitted."
    if not pool_df.empty:
        if not (pool_df["split_role"] == "train").all() or not (pool_df["formal_use_status"] == "permitted").all():
            aug_ok = False
            aug_detail = "Non-train or non-permitted entry present in augmentation_pool_manifest"
    gates["augmentation_split_safety"] = {"passed": aug_ok, "detail": aug_detail}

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
                rel_checksums[rel] = sha256_file(p)
    for root_file in ("config_snapshot.yaml", "run_metadata.json"):
        rf = output_resolved / root_file
        if rf.exists():
            rel_checksums[root_file] = sha256_file(rf)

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
