"""Track A: BirdNET+ V3.0.1 (32 kHz, 3s default / variable-length, 1280-d embeddings) contract & loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.models.interfaces import (
    ModelContractError,
    ModelRegistryEntry,
    validate_segment_wave,
    verify_local_checkpoint_file,
)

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


class _TFLiteBirdNETV3Backend:
    """Verified local TFLite / LiteRT inference backend returning (embeddings, target_probs)."""

    def __init__(
        self,
        model_path: Path,
        labels_path: Path,
        target_mapping: dict[str, str],
        expected_embedding_dim: int,
        num_threads: int = 2,
    ) -> None:
        if not labels_path.exists():
            raise FileNotFoundError(f"BirdNET+ labels file missing: {labels_path}")
        self.labels = [ln.strip() for ln in labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        label_to_idx = {lbl: i for i, lbl in enumerate(self.labels)}
        self.target_indices: list[int] = []
        for tid in DEFAULT_TARGETS:
            raw_lbl = target_mapping.get(tid)
            if not raw_lbl or raw_lbl not in label_to_idx:
                raise ModelContractError(
                    f"BirdNET+ label contract missing target '{tid}' mapped to {raw_lbl!r} in {labels_path}."
                )
            self.target_indices.append(label_to_idx[raw_lbl])

        try:
            import ai_edge_litert.interpreter as tflite  # type: ignore
        except ModuleNotFoundError:
            try:
                import tflite_runtime.interpreter as tflite  # type: ignore
            except ModuleNotFoundError:
                from tensorflow import lite as tflite

        self.interpreter = tflite.Interpreter(model_path=str(model_path), num_threads=max(1, int(num_threads)))
        self.interpreter.allocate_tensors()
        self.in_det = self.interpreter.get_input_details()
        self.out_det = self.interpreter.get_output_details()
        self.input_index = int(self.in_det[0]["index"])
        self.expected_embedding_dim = int(expected_embedding_dim)
        self.emb_out_index: int | None = None
        self.cls_out_index: int | None = None
        for d in self.out_det:
            shape = [int(x) for x in d["shape"]]
            last_dim = shape[-1] if shape else 0
            if last_dim == self.expected_embedding_dim and self.emb_out_index is None:
                self.emb_out_index = int(d["index"])
            elif last_dim == len(self.labels) and self.cls_out_index is None:
                self.cls_out_index = int(d["index"])
        if self.emb_out_index is None or self.cls_out_index is None:
            raise ModelContractError(
                f"BirdNET+ TFLite outputs {[d['shape'].tolist() for d in self.out_det]} do not expose both "
                f"embedding dim={self.expected_embedding_dim} and class dim={len(self.labels)}."
            )

    def _run_batch(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(arr, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        embs: list[np.ndarray] = []
        cls_list: list[np.ndarray] = []
        for i in range(x.shape[0]):
            inp = x[i : i + 1]
            self.interpreter.resize_tensor_input(self.input_index, list(inp.shape))
            self.interpreter.allocate_tensors()
            self.interpreter.set_tensor(self.input_index, inp)
            self.interpreter.invoke()
            embs.append(np.asarray(self.interpreter.get_tensor(self.emb_out_index), dtype=np.float32).reshape(1, -1))
            raw = np.asarray(self.interpreter.get_tensor(self.cls_out_index), dtype=np.float32).reshape(1, -1)
            cls_list.append(raw[:, self.target_indices])
        return np.concatenate(embs, axis=0), np.concatenate(cls_list, axis=0)

    def encode(self, arr: np.ndarray) -> np.ndarray:
        emb, _ = self._run_batch(arr)
        return emb

    def predict_targets(self, arr: np.ndarray) -> np.ndarray:
        _, raw_targets = self._run_batch(arr)
        # Convert logits to probabilities only if outside [0, 1]
        if float(raw_targets.min()) < 0.0 or float(raw_targets.max()) > 1.0:
            return (1.0 / (1.0 + np.exp(-np.clip(raw_targets, -20.0, 20.0)))).astype(np.float32)
        return np.clip(raw_targets, 0.0, 1.0).astype(np.float32)


def load_local_birdnet_v3_adapter(
    checkpoint_path: Path,
    labels_path: Path,
    expected_sha256: str,
    license_name: str,
    embedding_dim: int = 1280,
    target_mapping: dict[str, str] | None = None,
    num_threads: int = 2,
) -> "BirdNETV3Adapter":
    """Verify SHA-256 + license + taxonomy and construct a live BirdNET+ V3.0.1 TFLite adapter."""
    actual_sha = verify_local_checkpoint_file(checkpoint_path, expected_sha256)
    mapping = dict(target_mapping or BIRDNET_V3_DEFAULT_ENTRY.target_label_mapping)
    entry = ModelRegistryEntry(
        model_name="BirdNET+_V3.0.1",
        version="3.0.1",
        family="birdnet_plus_v3",
        role="pretrained_reference",
        official_source_url=BIRDNET_V3_DEFAULT_ENTRY.official_source_url,
        license_name=license_name,
        declared_pretraining_corpora=BIRDNET_V3_DEFAULT_ENTRY.declared_pretraining_corpora,
        checkpoint_sha256=actual_sha,
        sample_rate_hz=32000,
        segment_length_s=3.0,
        variable_length_supported=True,
        channels=1,
        embedding_dim=int(embedding_dim),
        backend="tflite_local_verified",
        finetuning_supported=False,
        target_label_mapping=mapping,
        cohort_exposure=dict(BIRDNET_V3_DEFAULT_ENTRY.cohort_exposure),
    )
    entry.validate_pinned(require_checkpoint_sha256=True)
    if checkpoint_path.suffix.lower() != ".tflite":
        raise ModelContractError(
            f"Unsupported BirdNET+ local checkpoint format '{checkpoint_path.suffix}'; expected '.tflite' export."
        )
    backend = _TFLiteBirdNETV3Backend(
        model_path=checkpoint_path,
        labels_path=labels_path,
        target_mapping=mapping,
        expected_embedding_dim=int(embedding_dim),
        num_threads=num_threads,
    )
    return BirdNETV3Adapter(entry=entry, backend_callable=backend)


class BirdNETV3Adapter:
    """Contract-enforcing wrapper for BirdNET+ V3.0.1 (native zero-shot scores + frozen 1280-d embeddings).

    Never auto-downloads checkpoints; requires explicit pinned archive checksum & verified backend.
    """

    def __init__(self, entry: ModelRegistryEntry = BIRDNET_V3_DEFAULT_ENTRY, backend_callable: Any | None = None) -> None:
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

    def _require_backend(self) -> Any:
        self.entry.validate_pinned(require_checkpoint_sha256=True)
        if self._backend is None:
            raise ModelContractError(
                "BirdNET+ V3.0.1 backend is not loaded. Download the official Zenodo v3.0.1 archive on Kaggle, "
                "pin checkpoint_sha256 & license, and load via `load_local_birdnet_v3_adapter`."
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
        scores = np.asarray(backend.predict_targets(arr), dtype=np.float32)
        if scores.ndim != 2 or scores.shape != (arr.shape[0], 3):
            raise ModelContractError(f"Expected native scores shape [{arr.shape[0]}, 3], got {scores.shape}.")
        return scores
