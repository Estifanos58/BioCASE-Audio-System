"""Source cohorts, model-exposure matrix, and cross-tab support reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

COHORT_ORDER = ("esc50", "xeno-canto", "rwtrain", "rwtest", "other_untagged")
VALID_EXPOSURE_LABELS = ("documented_overlap", "possible_overlap", "unknown", "documented_disjoint")


def derive_source_cohort(
    source_site: str | None,
    source_dataset: str | None,
    raw_source_tag: str | None,
) -> str:
    """Derive analytical cohort token WITHOUT upgrading unknown raw tags into verified source sites."""
    site = (str(source_site) if pd.notna(source_site) else "").strip().lower()
    ds = (str(source_dataset) if pd.notna(source_dataset) else "").strip().lower()
    tag = (str(raw_source_tag) if pd.notna(raw_source_tag) else "").strip().lower()

    if site == "github_karolpiczak_esc50" or ds == "esc-50" or "esc50" in tag:
        return "esc50"
    if site == "xeno-canto" or ds == "xeno-canto" or tag == "xc":
        return "xeno-canto"
    if "rwtrain" in tag or ds == "rwandan_train":
        return "rwtrain"
    if "rwtest" in tag or ds == "rwandan_test":
        return "rwtest"
    return "other_untagged"


def annotate_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["source_cohort"] = [
        derive_source_cohort(s, d, t)
        for s, d, t in zip(
            out.get("source_site", pd.Series([""] * len(out))),
            out.get("source_dataset", pd.Series([""] * len(out))),
            out.get("raw_source_tag", pd.Series([""] * len(out))),
        )
    ]
    return out


@dataclass(frozen=True)
class ExposureEntry:
    model_name: str
    cohort: str
    exposure_label: str
    citation: str
    rationale: str

    def validate(self, require_evidence_for_disjoint: bool = True) -> None:
        if self.exposure_label not in VALID_EXPOSURE_LABELS:
            raise ValueError(f"Invalid exposure_label '{self.exposure_label}'; allowed={VALID_EXPOSURE_LABELS}")
        if require_evidence_for_disjoint and self.exposure_label == "documented_disjoint" and not self.citation.strip():
            raise ValueError("documented_disjoint requires an explicit evidence citation.")


DEFAULT_MODEL_EXPOSURE_MATRIX: list[ExposureEntry] = [
    # BirdNET+ V3.0.1
    ExposureEntry("BirdNET+_V3.0.1", "esc50", "possible_overlap", "https://zenodo.org/records/24362980", "Broad public audio pretraining; Freesound-derived ESC-50 clips may overlap."),
    ExposureEntry("BirdNET+_V3.0.1", "xeno-canto", "possible_overlap", "https://github.com/birdnet-team/birdnet-V3.0-dev", "Public bird-recording archives including Xeno-canto are major BirdNET data sources."),
    ExposureEntry("BirdNET+_V3.0.1", "rwtrain", "unknown", "https://github.com/birdnet-team/birdnet-V3.0-dev", "Non-public/local source token; exact archive overlap cannot be verified."),
    ExposureEntry("BirdNET+_V3.0.1", "rwtest", "unknown", "https://github.com/birdnet-team/birdnet-V3.0-dev", "Same Rwandan project campaign token; exact archive overlap cannot be verified."),
    ExposureEntry("BirdNET+_V3.0.1", "other_untagged", "unknown", "https://github.com/birdnet-team/birdnet-V3.0-dev", "Unresolved provenance; exposure cannot be established."),
    # Google Perch v2
    ExposureEntry("Google_Perch_v2", "esc50", "possible_overlap", "https://www.kaggle.com/models/google/bird-vocalization-classifier", "Public environmental audio sources may overlap; exact clip exclusion unverified."),
    ExposureEntry("Google_Perch_v2", "xeno-canto", "documented_overlap", "https://www.kaggle.com/models/google/bird-vocalization-classifier", "Perch declares public bird-recording pretraining including Xeno-canto."),
    ExposureEntry("Google_Perch_v2", "rwtrain", "unknown", "https://www.kaggle.com/models/google/bird-vocalization-classifier", "Local project token; exact overlap unverified."),
    ExposureEntry("Google_Perch_v2", "rwtest", "unknown", "https://www.kaggle.com/models/google/bird-vocalization-classifier", "Local project token; exact overlap unverified."),
    ExposureEntry("Google_Perch_v2", "other_untagged", "unknown", "https://www.kaggle.com/models/google/bird-vocalization-classifier", "Unresolved provenance."),
    # BirdNET v2.4.0 (existing Stage 5b screen)
    ExposureEntry("BirdNET_v2.4.0", "esc50", "possible_overlap", "Stage 5b model_screen_summary", "Freesound/ESC-50 listed in potential_training_archive_sources."),
    ExposureEntry("BirdNET_v2.4.0", "xeno-canto", "possible_overlap", "Stage 5b model_screen_summary", "Xeno-canto listed in potential_training_archive_sources."),
    ExposureEntry("BirdNET_v2.4.0", "rwtrain", "unknown", "Stage 5b model_screen_summary", "Local project token; Stage 5b marks unknown_exposure."),
    ExposureEntry("BirdNET_v2.4.0", "rwtest", "unknown", "Stage 5b model_screen_summary", "Local project token; Stage 5b marks unknown_exposure."),
    ExposureEntry("BirdNET_v2.4.0", "other_untagged", "unknown", "Stage 5b model_screen_summary", "Unresolved provenance; Stage 5b marks unknown_exposure."),
    # Optional Bird-MAE / BEATs (BirdSet/XCL ties to Xeno-canto)
    ExposureEntry("Bird-MAE_optional", "esc50", "unknown", "https://github.com/DBD-research-group/Bird-MAE", "Optional deferred track; verify exact checkpoint license & data disclosure."),
    ExposureEntry("Bird-MAE_optional", "xeno-canto", "documented_overlap", "https://github.com/DBD-research-group/Bird-MAE", "Published BirdSet/XCL pretraining is closely tied to Xeno-canto."),
    ExposureEntry("Bird-MAE_optional", "rwtrain", "unknown", "https://github.com/DBD-research-group/Bird-MAE", "Local project token; unverified."),
    ExposureEntry("Bird-MAE_optional", "rwtest", "unknown", "https://github.com/DBD-research-group/Bird-MAE", "Local project token; unverified."),
    ExposureEntry("Bird-MAE_optional", "other_untagged", "unknown", "https://github.com/DBD-research-group/Bird-MAE", "Unresolved provenance."),
    # Rwandan FarmMonitoring v9 (disabled in Dataset v1; non-independent on rwtrain/rwtest)
    ExposureEntry("FarmMonitoring_2024_Cloned_v9", "esc50", "unknown", "docs/dataset_v1_schema.md", "Closed-set OOD spikes observed; not a primary teacher candidate."),
    ExposureEntry("FarmMonitoring_2024_Cloned_v9", "xeno-canto", "unknown", "docs/dataset_v1_schema.md", "Not a primary teacher candidate."),
    ExposureEntry("FarmMonitoring_2024_Cloned_v9", "rwtrain", "documented_overlap", "docs/dataset_v1_schema.md", "Direct training-source exposure (__rwtrain__)."),
    ExposureEntry("FarmMonitoring_2024_Cloned_v9", "rwtest", "possible_overlap", "docs/dataset_v1_schema.md", "Same Rwandan project capture campaign (__rwtest__)."),
    ExposureEntry("FarmMonitoring_2024_Cloned_v9", "other_untagged", "unknown", "docs/dataset_v1_schema.md", "Unresolved provenance."),
]


def exposure_matrix_as_records(
    entries: list[ExposureEntry] | None = None,
    required_cohorts: tuple[str, ...] | list[str] | None = None,
    allowed_exposure_labels: tuple[str, ...] | list[str] | None = None,
    require_evidence_for_disjoint: bool = True,
) -> list[dict[str, Any]]:
    mats = entries if entries is not None else DEFAULT_MODEL_EXPOSURE_MATRIX
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for e in mats:
        e.validate(require_evidence_for_disjoint=require_evidence_for_disjoint)
        key = (e.model_name, e.cohort)
        if key in seen:
            raise ValueError(f"Duplicate model/cohort exposure entry: {key!r}")
        seen.add(key)
        if allowed_exposure_labels is not None and e.exposure_label not in allowed_exposure_labels:
            raise ValueError(
                f"Exposure label {e.exposure_label!r} for {e.model_name}/{e.cohort} is not allowed by policy."
            )
        if required_cohorts is not None and e.cohort not in required_cohorts:
            continue
        out.append(
            {
                "model_name": e.model_name,
                "cohort": e.cohort,
                "exposure_label": e.exposure_label,
                "citation": e.citation,
                "rationale": e.rationale,
            }
        )
    if required_cohorts is not None:
        models = {e.model_name for e in mats}
        required_pairs = {(model, cohort) for model in models for cohort in required_cohorts}
        missing = sorted(required_pairs - seen)
        if missing:
            raise ValueError(f"Exposure matrix is missing required model/cohort entries: {missing[:10]}")
    return out


def compute_cohort_label_crosstab(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """Compute source_cohort x target_id label counts and whether both pos and clean-neg exist."""
    df = manifest_df.copy()
    if "source_cohort" not in df.columns:
        df = annotate_cohorts(df)
    rows: list[dict[str, Any]] = []
    for (cohort, tid), grp in df.groupby(["source_cohort", "target_id"], sort=True):
        pos = int((grp["target_state"] == "1").sum())
        cneg = int(((grp["bag_state"] == "0") & grp["clean_negative_eligible"]).sum())
        unk = int((grp["target_state"] == "unknown").sum())
        quar = int((grp["negative_stratum"] == "quarantined_contaminated").sum())
        rows.append(
            {
                "source_cohort": str(cohort),
                "target_id": str(tid),
                "total_rows": len(grp),
                "weak_positive_rows": pos,
                "clean_negative_rows": cneg,
                "unknown_rows": unk,
                "quarantined_rows": quar,
                "both_classes_present": bool(pos > 0 and cneg > 0),
            }
        )
    return pd.DataFrame(rows)
