"""Track A: BirdNET+ V3.0.1 (32 kHz, 3s default / variable-length, 1280-d embeddings) contract & adapter."""

from __future__ import annotations

import numpy as np

from biocase_training.models.interfaces import ModelContractError, ModelRegistryEntry, validate_segment_wave

BIRDNET_V3_DEFAULT_ENTRY = ModelRegistryEntry(
    model_name="BirdNET+_V3.0.1",
    version="3.0.1",
    family="birdnet_plus_v3",
    role="pretrained_reference",
    official_source_url="https://zenodo.org/records/24362980",
    license_name="verify_zenodo_archive_license_before_use",
    declared_pretraining_corpora="Broad avian/environmental public audio archives including Xeno-canto and non-public collections.",
    checkpoint_sha256=None,  # Must be pinned once official archive is downloaded & verified.
    sample_rate_hz=32000,
    segment_length_s=3.0,
    variable_length_supported=True,
    channels=1,
    embedding_dim=1280,
    backend="unpinned_verify_official_export",
    finetuning_supported=False,
    target_label_mapping={
        "red_billed_quelea": "Quelea quelea_Red-billed Quelea",
        "village_weaver": "Ploceus cucullatus_Village Weaver",
        "common_bulbul": "Pycnonotus barbatus_Common Bulbul",
    },
    cohort_exposure={
        "esc50": "possible_overlap",
        "xeno-canto": "possible_overlap",
        "rwtrain": "unknown",
        "rwtest": "unknown",
        "other_untagged": "unknown",
    },
)


class BirdNETV3Adapter:
    """Contract-enforcing wrapper for BirdNET+ V3.0.1 (native zero-shot scores + frozen 1280-d embeddings).

    Never auto-downloads checkpoints; requires explicit pinned archive checksum & verified backend.
    """

    def __init__(self, entry: ModelRegistryEntry = BIRDNET_V3_DEFAULT_ENTRY, backend_callable: object | None = None) -> None:
        self.entry = entry
        self._backend = backend_callable

    def validate_input(self, wave: np.ndarray, sr_hz: int) -> None:
        validate_segment_wave(
            wave,
            sr_hz=sr_hz,
            expected_sr_hz=self.entry.sample_rate_hz,
            expected_segment_s=self.entry.segment_length_s,
            variable_length_supported=self.entry.variable_length_supported,
        )

    def _require_backend(self) -> object:
        self.entry.validate_pinned(require_checkpoint_sha256=True)
        if self._backend is None:
            raise ModelContractError(
                "BirdNET+ V3.0.1 backend is not loaded. Download the official Zenodo v3.0.1 archive on Kaggle, "
                "pin checkpoint_sha256 & license, and pass a verified backend callable."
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
                f"BirdNET+ V3.0.1 embedding shape mismatch: expected [{arr.shape[0]}, {self.entry.embedding_dim}], got {emb.shape}."
            )
        return emb

    def predict_native_scores(self, windows: np.ndarray, sr_hz: int) -> np.ndarray:
        """Return zero-shot native target probabilities [B, 3] (NOT Dataset-v1-fitted; never ground truth)."""
        self.validate_input(windows, sr_hz)
        backend = self._require_backend()
        arr = np.asarray(windows, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        scores = np.asarray(backend.predict_targets(arr), dtype=np.float32)  # type: ignore[attr-defined]
        if scores.ndim != 2 or scores.shape != (arr.shape[0], 3):
            raise ModelContractError(f"Expected native scores shape [{arr.shape[0]}, 3], got {scores.shape}.")
        return scores
