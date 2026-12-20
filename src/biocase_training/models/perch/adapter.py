"""Track B: Google Perch v2 (32 kHz, fixed 5.0s, 1536-d embeddings) contract & SavedModel loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.models.interfaces import (
    ModelContractError,
    ModelRegistryEntry,
    validate_segment_wave,
    verify_local_checkpoint_file,
)
from biocase_training.registry.run_registry import sha256_file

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


def _compute_savedmodel_digest(model_dir: Path) -> str:
    """Deterministic SHA-256 over a TensorFlow SavedModel's saved_model.pb + variables."""
    pb = model_dir / "saved_model.pb"
    if not pb.exists():
        raise FileNotFoundError(f"Perch SavedModel directory missing saved_model.pb: {model_dir}")
    import hashlib

    h = hashlib.sha256()
    for p in sorted(model_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(model_dir).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(sha256_file(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class _SavedModelPerchBackend:
    """Verified local TensorFlow SavedModel backend for Perch v2."""

    def __init__(
        self,
        model_dir: Path,
        labels_path: Path,
        target_mapping: dict[str, str],
        expected_embedding_dim: int,
    ) -> None:
        if not labels_path.exists():
            raise FileNotFoundError(f"Perch labels CSV/TXT missing: {labels_path}")
        raw_lines = [ln.strip() for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        # Support either CSV (single- or multi-column, header containing ebird2021 / label) or plain one-label-per-line TXT
        is_csv = labels_path.suffix.lower() == ".csv" or (
            bool(raw_lines) and ("," in raw_lines[0] or raw_lines[0].lower() in {"ebird2021", "label", "species", "scientific_name"})
        )
        if is_csv:
            df_l = pd.read_csv(labels_path)
            col = "ebird2021" if "ebird2021" in df_l.columns else df_l.columns[0]
            self.labels = df_l[col].astype(str).str.strip().tolist()
        else:
            self.labels = raw_lines

        label_to_idx = {lbl: i for i, lbl in enumerate(self.labels)}
        self.target_indices: list[int] = []
        for tid in DEFAULT_TARGETS:
            raw_lbl = target_mapping.get(tid)
            if not raw_lbl or raw_lbl not in label_to_idx:
                raise ModelContractError(
                    f"Perch label contract missing target '{tid}' mapped to {raw_lbl!r} in {labels_path}."
                )
            self.target_indices.append(label_to_idx[raw_lbl])

        import tensorflow as tf

        self.tf = tf
        self.loaded = tf.saved_model.load(str(model_dir))
        self.fn = self.loaded.signatures.get("serving_default")
        if self.fn is None:
            raise ModelContractError(f"Perch SavedModel '{model_dir}' missing 'serving_default' signature.")
        self.expected_embedding_dim = int(expected_embedding_dim)

    def _run(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        # Pass via first input arg name of serving_default
        inp_keys = list(self.fn.structured_input_signature[1].keys())
        if not inp_keys:
            raise ModelContractError("Perch SavedModel serving_default signature exposes no inputs.")
        out = self.fn(**{inp_keys[0]: self.tf.constant(x, dtype=self.tf.float32)})
        if "embedding" not in out:
            raise ModelContractError(f"Perch SavedModel outputs {list(out.keys())} missing 'embedding'.")
        emb = np.asarray(out["embedding"].numpy(), dtype=np.float32)
        if emb.shape[-1] != self.expected_embedding_dim:
            raise ModelContractError(
                f"Perch embedding dim mismatch: expected {self.expected_embedding_dim}, got {emb.shape[-1]}."
            )
        cls_key = "label" if "label" in out else ("logits" if "logits" in out else None)
        if cls_key is None:
            raise ModelContractError(f"Perch SavedModel outputs {list(out.keys())} missing 'label'/'logits'.")
        full_cls = np.asarray(out[cls_key].numpy(), dtype=np.float32)
        if full_cls.shape[-1] != len(self.labels):
            raise ModelContractError(
                f"Perch SavedModel '{cls_key}' output dim ({full_cls.shape[-1]}) != labels count ({len(self.labels)})."
            )
        raw_cls = full_cls[:, self.target_indices]
        probs = (1.0 / (1.0 + np.exp(-np.clip(raw_cls, -20.0, 20.0)))).astype(np.float32)
        return emb, probs

    def encode(self, arr: np.ndarray) -> np.ndarray:
        emb, _ = self._run(arr)
        return emb

    def predict_targets(self, arr: np.ndarray) -> np.ndarray:
        _, probs = self._run(arr)
        return probs


def load_local_perch_v2_adapter(
    checkpoint_path: Path,
    labels_path: Path,
    expected_sha256: str,
    license_name: str,
    embedding_dim: int = 1536,
    target_mapping: dict[str, str] | None = None,
) -> "PerchV2Adapter":
    """Verify SHA-256 (SavedModel tree or saved_model.pb) + license + taxonomy and load Perch v2."""
    p = Path(checkpoint_path)
    if p.is_dir():
        actual_sha = _compute_savedmodel_digest(p)
        if not expected_sha256 or actual_sha != str(expected_sha256).strip():
            raise ModelContractError(
                f"Perch SavedModel tree SHA-256 mismatch for '{p}': expected={expected_sha256}, actual={actual_sha}"
            )
    else:
        raise ModelContractError(
            f"Perch v2 checkpoint_path '{p}' must be a verified TensorFlow SavedModel directory containing saved_model.pb."
        )
    mapping = dict(target_mapping or PERCH_V2_DEFAULT_ENTRY.target_label_mapping)
    entry = ModelRegistryEntry(
        model_name="Google_Perch_v2",
        version="2.0",
        family="google_perch_v2",
        role="pretrained_reference",
        official_source_url=PERCH_V2_DEFAULT_ENTRY.official_source_url,
        license_name=license_name,
        declared_pretraining_corpora=PERCH_V2_DEFAULT_ENTRY.declared_pretraining_corpora,
        checkpoint_sha256=actual_sha,
        sample_rate_hz=32000,
        segment_length_s=5.0,
        variable_length_supported=False,
        channels=1,
        embedding_dim=int(embedding_dim),
        backend="tf_savedmodel_local_verified",
        finetuning_supported=False,
        target_label_mapping=mapping,
        cohort_exposure=dict(PERCH_V2_DEFAULT_ENTRY.cohort_exposure),
    )
    entry.validate_pinned(require_checkpoint_sha256=True)
    backend = _SavedModelPerchBackend(
        model_dir=p,
        labels_path=labels_path,
        target_mapping=mapping,
        expected_embedding_dim=int(embedding_dim),
    )
    return PerchV2Adapter(entry=entry, backend_callable=backend)


class PerchV2Adapter:
    """Contract-enforcing frozen wrapper for Google Perch v2 (32 kHz, fixed 5.0s, 1536-d)."""

    def __init__(self, entry: ModelRegistryEntry = PERCH_V2_DEFAULT_ENTRY, backend_callable: Any | None = None) -> None:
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

    def _require_backend(self) -> Any:
        self.entry.validate_pinned(require_checkpoint_sha256=True)
        if self._backend is None:
            raise ModelContractError(
                "Perch v2 backend is not loaded. Pin exact Kaggle SavedModel SHA-256, verify license, "
                "and load via `load_local_perch_v2_adapter`."
            )
        return self._backend

    def extract_embeddings(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
        self.validate_input(windows, sr_hz)
        backend = self._require_backend()
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        emb = np.asarray(backend.encode(arr), dtype=np.float32)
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
        scores = np.asarray(backend.predict_targets(arr), dtype=np.float32)
        if scores.ndim != 2 or scores.shape != (arr.shape[0], 3):
            raise ModelContractError(f"Expected native scores shape [{arr.shape[0]}, 3], got {scores.shape}.")
        return scores
