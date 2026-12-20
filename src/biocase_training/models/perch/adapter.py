"""Track B: Google Perch v2 (32 kHz, fixed 5.0s, 1536-d embeddings) contract & adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from biocase_training.models.interfaces import ModelContractError, ModelRegistryEntry, validate_segment_wave

PERCH_V2_DEFAULT_ENTRY = ModelRegistryEntry(
    model_name="Google_Perch_v2",
    version="2.0",
    family="google_perch_v2",
    role="pretrained_reference",
    official_source_url="https://www.kaggle.com/models/google/bird-vocalization-classifier",
    license_name="verify_kaggle_model_license_before_use",
    declared_pretraining_corpora="Public bird vocalization recordings including Xeno-canto.",
    checkpoint_sha256=None,  # Pin exact checkpoint SHA-256 on Kaggle before benchmark.
    sample_rate_hz=32000,
    segment_length_s=5.0,
    variable_length_supported=False,
    channels=1,
    embedding_dim=1536,
    backend="unpinned_verify_kaggle_savedmodel",
    finetuning_supported=False,
    target_label_mapping={
        "red_billed_quelea": "Quelea quelea",
        "village_weaver": "Ploceus cucullatus",
        "common_bulbul": "Pycnonotus barbatus",
    },
    cohort_exposure={
        "esc50": "possible_overlap",
        "xeno-canto": "documented_overlap",
        "rwtrain": "unknown",
        "rwtest": "unknown",
        "other_untagged": "unknown",
    },
)


def summarize_perch_5s_coverage(window_eligibility_df: pd.DataFrame, manifest_df: pd.DataFrame) -> dict[str, Any]:
    """Quantify Perch v2 5.0s unpadded eligibility by target, fold, cohort, and split role (Section 5.3)."""
    el5 = window_eligibility_df[
        ((window_eligibility_df["window_length_s"] - 5.0).abs() < 1e-6)
        & (window_eligibility_df["is_teacher_only_view"])
    ][["instance_id", "is_eligible", "student_window_count"]].copy()
    joined = manifest_df.merge(el5, on="instance_id", how="left", validate="many_to_one")
    joined["is_eligible"] = joined["is_eligible"].fillna(False).astype(bool)
    rec = joined.drop_duplicates(subset=["instance_id"])

    by_cohort = (
        rec.groupby("source_cohort", sort=True)["is_eligible"]
        .agg(total="count", eligible_5s="sum")
        .reset_index()
        .to_dict(orient="records")
    )
    by_role = (
        rec.groupby("split_role", sort=True)["is_eligible"]
        .agg(total="count", eligible_5s="sum")
        .reset_index()
        .to_dict(orient="records")
    )
    by_target_fold = []
    for (tid, fold), g in joined[joined["split_role"].isin(["train", "validation"])].groupby(["target_id", "development_fold"], sort=True):
        by_target_fold.append(
            {
                "target_id": str(tid),
                "development_fold": int(fold),
                "pos_eligible_5s": int(((g["target_state"] == "1") & g["is_eligible"]).sum()),
                "clean_neg_eligible_5s": int(((g["bag_state"] == "0") & g["clean_negative_eligible"] & g["is_eligible"]).sum()),
            }
        )
    return {
        "total_instances": int(len(rec)),
        "eligible_5s_instances": int(rec["is_eligible"].sum()),
        "skipped_below_5s_or_excluded": int((~rec["is_eligible"]).sum()),
        "by_cohort": by_cohort,
        "by_split_role": by_role,
        "by_target_fold": by_target_fold,
        "note": "Do NOT zero-pad short recordings to qualify them for Perch v2.",
    }


class PerchV2Adapter:
    """Contract-enforcing frozen wrapper for Google Perch v2 (32 kHz, fixed 5.0s, 1536-d)."""

    def __init__(self, entry: ModelRegistryEntry = PERCH_V2_DEFAULT_ENTRY, backend_callable: object | None = None) -> None:
        self.entry = entry
        self._backend = backend_callable

    def validate_input(self, wave: np.ndarray, sr_hz: int) -> None:
        validate_segment_wave(
            wave,
            sr_hz=sr_hz,
            expected_sr_hz=self.entry.sample_rate_hz,
            expected_segment_s=self.entry.segment_length_s,
            variable_length_supported=False,
        )

    def _require_backend(self) -> object:
        self.entry.validate_pinned(require_checkpoint_sha256=True)
        if self._backend is None:
            raise ModelContractError(
                "Perch v2 backend is not loaded. Pin exact Kaggle SavedModel checkpoint_sha256, verify license, "
                "and pass a verified backend callable. Do not assume gradient fine-tuning support."
            )
        return self._backend

    def extract_embeddings(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
        self.validate_input(windows, sr_hz)
        backend = self._require_backend()
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        emb = np.asarray(backend.encode(arr), dtype=np.float32)  # type: ignore[attr-defined]
        if emb.ndim != 2 or emb.shape[0] != arr.shape[0] or emb.shape[1] != self.entry.embedding_dim:
            raise ModelContractError(
                f"Perch v2 embedding shape mismatch: expected [{arr.shape[0]}, {self.entry.embedding_dim}], got {emb.shape}."
            )
        return emb

    def predict_native_scores(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
        self.validate_input(windows, sr_hz)
        backend = self._require_backend()
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        scores = np.asarray(backend.predict_targets(arr), dtype=np.float32)  # type: ignore[attr-defined]
        if scores.ndim != 2 or scores.shape != (arr.shape[0], 3):
            raise ModelContractError(f"Expected native scores shape [{arr.shape[0]}, 3], got {scores.shape}.")
        return scores
