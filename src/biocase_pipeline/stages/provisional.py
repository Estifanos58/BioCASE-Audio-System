"""Provisional research-only exploration workflow (post Stages 0-5a, strictly isolated from formal splits/release)."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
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
from biocase_pipeline.io_utils import atomic_write_json, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.provisional")

PROVISIONAL_OUTPUTS = [
    "provisional/provisional_split_groups.parquet",
    "provisional/provisional_split_assignments.parquet",
    "provisional/provisional_research_summary.json",
    "provisional/provisional_research_report.md",
]

PROVISIONAL_DISCLAIMER = (
    "PROVISIONAL_RESEARCH_ONLY_NOT_FORMAL_RELEASE_NOT_FROZEN_TEST_"
    "DOES_NOT_ALTER_FORMAL_USE_STATUS_OR_BYPASS_STAGE6_FREEZE_GATE"
)

PROVISIONAL_SPLIT_GROUPS_SCHEMA = pa.schema(
    [
        ("split_group_id", pa.string()),
        ("member_count", pa.int64()),
        ("primary_folder_category", pa.string()),
        ("formal_use_status_summary", pa.string()),
        ("has_cross_class_conflict", pa.bool_()),
        ("oversized_component_flag", pa.bool_()),
        ("provisional_role", pa.string()),
        ("provisional_fold", pa.int64()),
        ("provisional_research_only", pa.bool_()),
        ("formal_release_eligible", pa.bool_()),
    ]
)

PROVISIONAL_SPLIT_ASSIGNMENTS_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("hard_group_id", pa.string()),
        ("session_cluster_id", pa.string()),
        ("split_group_id", pa.string()),
        ("formal_use_status", pa.string()),
        ("source_site", pa.string()),
        ("source_dataset", pa.string()),
        ("folder_category", pa.string()),
        ("decoded_duration_s", pa.float64()),
        ("effective_bandwidth_hz", pa.float64()),
        ("provisional_role", pa.string()),
        ("provisional_fold", pa.int64()),
        ("provisional_research_only", pa.bool_()),
        ("formal_release_eligible", pa.bool_()),
        ("disclaimer", pa.string()),
    ]
)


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


def _deterministic_bucket(key: str, seed: int = 2026) -> float:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:8], "big")
    return val / float(1 << 64)


def run_provisional_research(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Explore the corpus under provisional group-safe splits without touching formal Stage 6-13 state."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during provisional verify-only.")
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        for st in ("1", "2", "3", "4", "5a"):
            fp_exp = {"config_hash": config_hash} if st == "1" else {"config_hash": config_hash, "files_signature": files_sig}
            verify_stage_checksums(output_resolved, st, expected_fingerprints=fp_exp)
        expected_fp = {"config_hash": config_hash, "files_signature": files_sig, "code_fingerprint": get_code_fingerprint()}
        verify_stage_checksums(output_resolved, "provisional", expected_fingerprints=expected_fp)
        psg = verify_parquet_schema(output_resolved / "provisional/provisional_split_groups.parquet", PROVISIONAL_SPLIT_GROUPS_SCHEMA)
        psa = verify_parquet_schema(output_resolved / "provisional/provisional_split_assignments.parquet", PROVISIONAL_SPLIT_ASSIGNMENTS_SCHEMA)
        if not psg["split_group_id"].is_unique or not psa["instance_id"].is_unique:
            raise AssertionError("Provisional tables failed PK uniqueness check.")
        if not psg["provisional_research_only"].all() or psg["formal_release_eligible"].any():
            raise AssertionError("Provisional split groups failed provisional_research_only/formal_release_eligible invariant.")
        if not psa["provisional_research_only"].all() or psa["formal_release_eligible"].any():
            raise AssertionError("Provisional split assignments failed provisional_research_only/formal_release_eligible invariant.")
        if (psa.groupby("split_group_id")["provisional_role"].nunique() > 1).any():
            raise AssertionError("Provisional split_group_id crossed provisional_role!")
        return {"status": "verified", "instances": len(psa), "split_groups": len(psg)}

    for req in ("0", "1", "2", "3", "4", "5a"):
        if not is_stage_completed(output_resolved, req):
            raise RuntimeError(f"Provisional workflow requires pre-freeze Stage {req} to be completed first.")
        verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
    }

    if resume and is_stage_completed(output_resolved, "provisional", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "provisional", expected_fingerprints=expected_fp)
        psa = pd.read_parquet(output_resolved / "provisional/provisional_split_assignments.parquet")
        LOGGER.info("Provisional research exploration already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "instances": len(psa)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {"status": "dry_run", "audio_instances": len(audio_df), "output_subdir": "provisional/"}

    mark_stage_started(output_resolved, "provisional", run_id)

    dec_df = pd.read_parquet(output_resolved / "facts/decode_results.parquet")
    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    sh_df = pd.read_parquet(output_resolved / "facts/signal_health.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    la_df = pd.read_parquet(output_resolved / "facts/license_attribution.parquet")
    hg_df = pd.read_parquet(output_resolved / "facts/hard_groups.parquet")
    sc_df = pd.read_parquet(output_resolved / "facts/session_clusters.parquet")
    cmap_df = pd.read_parquet(output_resolved / "facts/canonical_label_map.parquet")
    tl_df = pd.read_parquet(output_resolved / "policy/target_labels.parquet")

    merged = (
        audio_df[["instance_id", "top_level_category"]]
        .merge(dec_df[["instance_id", "decode_status", "model_eligible"]], on="instance_id", how="left")
        .merge(meas_df[["instance_id", "decoded_duration_s"]], on="instance_id", how="left")
        .merge(sh_df[["instance_id", "effective_bandwidth_hz"]], on="instance_id", how="left")
        .merge(sm_df[["instance_id", "source_site", "source_dataset"]], on="instance_id", how="left")
        .merge(la_df[["instance_id", "formal_use_status"]], on="instance_id", how="left")
        .merge(hg_df[["instance_id", "hard_group_id", "cross_class_conflict"]], on="instance_id", how="left")
        .merge(sc_df[["instance_id", "session_cluster_id"]], on="instance_id", how="left")
        .merge(cmap_df[["instance_id", "has_label_conflict"]], on="instance_id", how="left")
    ).sort_values("instance_id").reset_index(drop=True)

    # Transitive closure over hard_group_id and session_cluster_id -> indivisible provisional split_group_id
    all_iids = merged["instance_id"].astype(str).tolist()
    uf = _UnionFind(all_iids)
    for col in ("hard_group_id", "session_cluster_id"):
        for _, grp in merged.groupby(col):
            ids = grp["instance_id"].astype(str).tolist()
            if len(ids) > 1:
                head = ids[0]
                for x in ids[1:]:
                    uf.union(head, x)

    root_by_iid = {iid: uf.find(iid) for iid in all_iids}
    members_by_root: dict[str, list[dict[str, Any]]] = {}
    for row in merged.to_dict(orient="records"):
        root = root_by_iid[str(row["instance_id"])]
        members_by_root.setdefault(root, []).append(row)

    total_eligible_est = max(1, sum(1 for r in merged.itertuples(index=False) if bool(r.model_eligible)))
    max_comp_frac = float(config.splits.component_guard.max_fraction_of_any_target_class)
    max_comp_abs = int(config.splits.component_guard.max_instances_overall)

    seed = int(config.splits.random_seed) if config.splits.random_seed is not None else 202604
    t_frac = float(config.splits.train_fraction) if config.splits.train_fraction is not None else 0.70
    v_frac = float(config.splits.validation_fraction) if config.splits.validation_fraction is not None else 0.15
    n_folds = int(config.splits.development_fold_count) if config.splits.development_fold_count is not None else 5

    psg_rows: list[dict[str, Any]] = []
    psa_rows: list[dict[str, Any]] = []

    for root in sorted(members_by_root):
        mems = members_by_root[root]
        sg_id = "prov_sg_" + hashlib.sha256(root.encode("utf-8")).hexdigest()[:16]
        cats = Counter(str(m.get("top_level_category") or "unknown") for m in mems)
        prim_cat = cats.most_common(1)[0][0]
        fstat_cnt = Counter(str(m.get("formal_use_status") or "unresolved") for m in mems)
        fstat_summary = ",".join(f"{k}:{v}" for k, v in sorted(fstat_cnt.items()))
        has_conflict = any(bool(m.get("cross_class_conflict")) or bool(m.get("has_label_conflict")) for m in mems)
        all_usable = all(bool(m.get("model_eligible")) and str(m.get("decode_status")) == "ok" for m in mems)
        oversized = len(mems) > max_comp_abs or (len(mems) / float(total_eligible_est)) > max_comp_frac

        if not all_usable or has_conflict or oversized:
            prov_role = "provisional_excluded"
            prov_fold = -1
        else:
            u = _deterministic_bucket(sg_id, seed=seed)
            if u < t_frac:
                prov_role = "provisional_train"
                prov_fold = int(_deterministic_bucket(f"fold:{sg_id}", seed=seed) * max(1, n_folds)) % max(1, n_folds)
            elif u < (t_frac + v_frac):
                prov_role = "provisional_validation"
                prov_fold = -1
            else:
                prov_role = "provisional_holdout_dev"
                prov_fold = -1

        psg_rows.append(
            {
                "split_group_id": sg_id,
                "member_count": len(mems),
                "primary_folder_category": prim_cat,
                "formal_use_status_summary": fstat_summary,
                "has_cross_class_conflict": bool(has_conflict),
                "oversized_component_flag": bool(oversized),
                "provisional_role": prov_role,
                "provisional_fold": prov_fold,
                "provisional_research_only": True,
                "formal_release_eligible": False,
            }
        )
        for m in mems:
            psa_rows.append(
                {
                    "instance_id": str(m["instance_id"]),
                    "hard_group_id": str(m["hard_group_id"]),
                    "session_cluster_id": str(m["session_cluster_id"]),
                    "split_group_id": sg_id,
                    "formal_use_status": str(m.get("formal_use_status") or "unresolved"),
                    "source_site": str(m.get("source_site") or "unknown"),
                    "source_dataset": str(m.get("source_dataset") or "unknown"),
                    "folder_category": str(m.get("top_level_category") or "unknown"),
                    "decoded_duration_s": float(m["decoded_duration_s"]) if pd.notna(m.get("decoded_duration_s")) else 0.0,
                    "effective_bandwidth_hz": float(m["effective_bandwidth_hz"]) if pd.notna(m.get("effective_bandwidth_hz")) else 0.0,
                    "provisional_role": prov_role,
                    "provisional_fold": prov_fold,
                    "provisional_research_only": True,
                    "formal_release_eligible": False,
                    "disclaimer": PROVISIONAL_DISCLAIMER,
                }
            )

    psg_df = pd.DataFrame(psg_rows, columns=[f.name for f in PROVISIONAL_SPLIT_GROUPS_SCHEMA]).sort_values("split_group_id").reset_index(drop=True)
    psa_df = pd.DataFrame(psa_rows, columns=[f.name for f in PROVISIONAL_SPLIT_ASSIGNMENTS_SCHEMA]).sort_values("instance_id").reset_index(drop=True)

    write_parquet(psg_df, output_resolved / "provisional/provisional_split_groups.parquet", schema=PROVISIONAL_SPLIT_GROUPS_SCHEMA)
    write_parquet(psa_df, output_resolved / "provisional/provisional_split_assignments.parquet", schema=PROVISIONAL_SPLIT_ASSIGNMENTS_SCHEMA)

    formal_status_counts = {str(k): int(v) for k, v in psa_df["formal_use_status"].value_counts().to_dict().items()}
    prov_role_counts = {str(k): int(v) for k, v in psa_df["provisional_role"].value_counts().to_dict().items()}
    oversized_groups = int(psg_df["oversized_component_flag"].sum()) if len(psg_df) else 0
    rec_tl = tl_df[tl_df["label_scope"] == "recording"]
    tl_summary = {
        f"{r.target_id}:{r.state}": int(r.cnt)
        for r in rec_tl.groupby(["target_id", "state"]).size().reset_index(name="cnt").itertuples(index=False)
    }

    summary_payload = {
        "provisional_research_only": True,
        "formal_release_eligible": False,
        "formal_split_freeze_bypassed": False,
        "config_status": str(config.config_status),
        "audio_instances": len(psa_df),
        "provisional_split_groups": len(psg_df),
        "oversized_components": oversized_groups,
        "formal_use_status_preserved": formal_status_counts,
        "provisional_role_counts": prov_role_counts,
        "recording_label_counts": tl_summary,
    }
    atomic_write_json(output_resolved / "provisional/provisional_research_summary.json", summary_payload)

    cov_grp = psa_df.groupby(["folder_category", "source_site"]).agg(
        instances=("instance_id", "count"),
        split_groups=("split_group_id", "nunique"),
        hours=("decoded_duration_s", lambda s: float(s.sum() / 3600.0)),
        median_bw_hz=("effective_bandwidth_hz", "median"),
    )
    rep_lines = [
        "# BioCASE Provisional Research-Only Corpus Exploration Report",
        "",
        "> **DISCLAIMER:** Generated under `--profile provisional-research` strictly inside `provisional/`.",
        "> Formal `formal_use_status` values are preserved unchanged, Stage 6 owner approval is NOT bypassed, and NO formal release or locked test split exists.",
        "",
        f"- **Audio Instances:** {len(psa_df)} | **Provisional Indivisible Groups:** {len(psg_df)} | **Oversized Components Flagged:** {oversized_groups}",
        f"- **Preserved `formal_use_status` Counts:** `{formal_status_counts}`",
        f"- **Provisional Roles:** `{prov_role_counts}`",
        "",
        "## Class x Source Coverage (Provisional)",
        "",
        "| Folder Category | Source Site | Instances | Provisional Groups | Hours | Median Bandwidth (Hz) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (fcat, ssite), row in cov_grp.iterrows():
        rep_lines.append(
            f"| `{fcat}` | `{ssite}` | {int(row['instances'])} | {int(row['split_groups'])} | {float(row['hours']):.3f} | {float(row['median_bw_hz']):.0f} |"
        )
    atomic_write_text(output_resolved / "provisional/provisional_research_report.md", "\n".join(rep_lines) + "\n")

    metrics = {
        "instances": len(psa_df),
        "provisional_split_groups": len(psg_df),
        "oversized_components": oversized_groups,
        "provisional_research_only": True,
        "formal_release_eligible": False,
    }
    mark_stage_completed(output_resolved, "provisional", run_id, outputs=PROVISIONAL_OUTPUTS, metrics=metrics, fingerprints=expected_fp)
    LOGGER.info("Provisional research exploration completed cleanly under provisional/: %s", metrics)
    return {"status": "completed", **metrics}
