"""Phase 10: One-shot, pre-registered, report-only locked-test evaluation with release-level lock."""

from __future__ import annotations

import getpass
import json
import os
import socket
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import yaml

from biocase_training.evaluation.metrics import (
    FinalLockedTestPermit,
    LockedTestGuardError,
    cluster_bootstrap_macro_ap,
    compute_cohort_metrics,
    evaluate_full_and_candidate_clean,
)
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    PolicyBlockedError,
    derive_training_masks,
    load_selection_policy,
    load_training_label_policy,
)
from biocase_training.models.interfaces import (
    ModelContractError,
    SUPPORTED_TRAINING_ARCHITECTURES,
    validate_model_config_for_architecture,
)
from biocase_training.registry.run_registry import (
    atomic_write_json,
    atomic_write_text,
    get_training_code_fingerprint,
    sha256_file,
    sha256_json,
    utc_now_iso,
    validate_dataset_provenance,
)


LOCK_SCOPE = "local_host_user_home_only"
LOCK_LIMITATION_NOTE = (
    "Single-host, same-OS-user lock under ~/.biocase_locks only. It does NOT provide cross-machine, "
    "multi-user, or ephemeral-container (e.g., fresh Kaggle kernel) one-shot guarantees. "
    "Cross-machine enforcement requires external shared persistent immutable storage or registry backing."
)


def _fsync_dir_best_effort(dir_path: Path) -> None:
    """Fsync directory metadata where supported (POSIX) for crash durability."""
    try:
        fd = os.open(str(dir_path), getattr(os, "O_RDONLY", 0))
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _is_kaggle_runtime() -> bool:
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists())


def _resolve_shared_lock_spec(
    shared_lock_uri: str | None,
    dataset_manifest_sha256: str,
) -> tuple[str, str, str] | None:
    """Parse and validate a shared persistent lock URI BEFORE touching locked-test labels.

    Supported schemes:
    - `file:///abs/path/to/shared_lock_dir` (or plain absolute/existing local path on a shared mount)
    - `gs://bucket/optional/prefix` (atomic create via `if_generation_match=0`)
    - `s3://bucket/optional/prefix` (atomic create via `IfNoneMatch="*"`)

    Returns `(scheme, normalized_uri, object_or_file_key)` or `None` when no shared lock URI is configured.
    Raises `LockedTestGuardError` fail-closed on malformed URI or unavailable backend.
    """
    raw = str(shared_lock_uri or os.environ.get("BIOCASE_SHARED_LOCK_URI") or "").strip()
    if not raw:
        return None
    lock_name = f"locked_test_executed_{dataset_manifest_sha256[:24]}.json"
    parsed = urlparse(raw)
    if parsed.scheme in {"gs", "s3"}:
        bucket = parsed.netloc.strip()
        if not bucket:
            raise LockedTestGuardError(f"Invalid shared lock URI (missing bucket): {raw!r}.")
        prefix = parsed.path.strip("/")
        key = f"{prefix}/{lock_name}" if prefix else lock_name
        return parsed.scheme, f"{parsed.scheme}://{bucket}/{key}", key
    if parsed.scheme == "file":
        path_str = parsed.path
        if parsed.netloc:
            path_str = f"//{parsed.netloc}{path_str}"
        if os.name == "nt" and len(path_str) >= 3 and path_str[0] == "/" and path_str[2] == ":":
            path_str = path_str[1:]
        dir_p = Path(path_str)
    elif parsed.scheme == "":
        dir_p = Path(raw)
    elif len(parsed.scheme) == 1 and os.name == "nt":
        # Windows drive-letter path (e.g. D:\shared\locks)
        dir_p = Path(raw)
    else:
        raise LockedTestGuardError(
            f"Unsupported shared lock URI scheme '{parsed.scheme}' in {raw!r}. "
            "Supported schemes: 'file://', 'gs://', 's3://'."
        )
    if not dir_p.exists() or not dir_p.is_dir():
        raise LockedTestGuardError(
            f"Shared persistent lock directory does not exist or is not a directory: '{dir_p}'. "
            "Refusing to fall back silently to host-local locking."
        )
    target = (dir_p.resolve() / lock_name)
    return "file", str(target), str(target)


def _atomic_create_shared_lock(spec: tuple[str, str, str], payload: dict[str, Any]) -> None:
    """Atomically reserve a shared persistent lock across machines/sessions (fail closed)."""
    scheme, uri, key = spec
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if scheme == "file":
        _atomic_create_lockfile(Path(key), payload)
        return
    parsed = urlparse(uri)
    bucket_name = parsed.netloc
    if scheme == "gs":
        try:
            from google.cloud import storage  # type: ignore
            from google.api_core.exceptions import PreconditionFailed  # type: ignore
        except ImportError as exc:
            raise LockedTestGuardError(
                "Shared GCS lock requires 'google-cloud-storage' (install `.[cloud-lock]`). Fail-closed."
            ) from exc
        try:
            client = storage.Client()
            blob = client.bucket(bucket_name).blob(key)
            blob.upload_from_string(data, content_type="application/json", if_generation_match=0)
        except PreconditionFailed as exc:
            raise LockedTestGuardError(
                f"Shared one-shot locked-test lock already exists at {uri}. Re-execution is strictly forbidden."
            ) from exc
        except Exception as exc:
            raise LockedTestGuardError(
                f"Shared GCS lock unavailable at {uri}: {exc}. Refusing to fall back to local lock."
            ) from exc
        return
    if scheme == "s3":
        try:
            import boto3  # type: ignore
            from botocore.exceptions import ClientError  # type: ignore
        except ImportError as exc:
            raise LockedTestGuardError(
                "Shared S3 lock requires 'boto3' (install `.[cloud-lock]`). Fail-closed."
            ) from exc
        try:
            s3 = boto3.client("s3")
            s3.put_object(
                Bucket=bucket_name,
                Key=key,
                Body=data,
                ContentType="application/json",
                IfNoneMatch="*",
            )
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"PreconditionFailed", "412"}:
                raise LockedTestGuardError(
                    f"Shared one-shot locked-test lock already exists at {uri}. Re-execution is strictly forbidden."
                ) from exc
            raise LockedTestGuardError(
                f"Shared S3 lock unavailable at {uri}: {exc}. Refusing to fall back to local lock."
            ) from exc
        except Exception as exc:
            raise LockedTestGuardError(
                f"Shared S3 lock unavailable at {uri}: {exc}. Refusing to fall back to local lock."
            ) from exc
        return
    raise LockedTestGuardError(f"Unsupported shared lock scheme: {scheme!r}.")


def _update_shared_lock_status(spec: tuple[str, str, str], payload: dict[str, Any]) -> None:
    """Persist final status (`completed` / `failed_after_access`) to an already-acquired shared lock."""
    scheme, uri, key = spec
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if scheme == "file":
        p = Path(key)
        atomic_write_json(p, payload)
        _fsync_dir_best_effort(p.parent)
        return
    parsed = urlparse(uri)
    bucket_name = parsed.netloc
    if scheme == "gs":
        from google.cloud import storage  # type: ignore

        client = storage.Client()
        blob = client.bucket(bucket_name).blob(key)
        blob.upload_from_string(data, content_type="application/json")
        return
    if scheme == "s3":
        import boto3  # type: ignore

        s3 = boto3.client("s3")
        s3.put_object(Bucket=bucket_name, Key=key, Body=data, ContentType="application/json")
        return
    raise LockedTestGuardError(f"Unsupported shared lock scheme: {scheme!r}.")


def _default_release_lock_path(dataset_manifest_sha256: str) -> Path:
    """Canonical non-overridable LOCAL release-level one-shot lock path OUTSIDE Dataset v1.

    Scope limitation: guarantees one-shot enforcement only on the current host and OS user home directory;
    NOT a cross-machine lock unless backed by shared persistent storage.
    """
    base = Path.home() / ".biocase_locks"
    base.mkdir(parents=True, exist_ok=True)
    return base / f"locked_test_executed_{dataset_manifest_sha256[:24]}.json"


def _atomic_create_lockfile(path: Path, payload: dict[str, Any]) -> None:
    """Atomically reserve a one-shot lockfile using O_CREAT | O_EXCL so concurrent local runs cannot race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise LockedTestGuardError(
            f"One-shot locked-test lock already exists at {path}. Re-execution is strictly forbidden."
        ) from exc
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        # Lock file was already exclusively created; do not unlink it on write error (fail closed).
        raise
    _fsync_dir_best_effort(path.parent)


def _validate_prediction_schema_and_values(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Validate prediction structure, duplicates, numeric types, and [0, 1] range WITHOUT reading locked-test labels."""
    required = {"instance_id", "target_id", "prob"}
    missing_cols = sorted(required - set(predictions_df.columns))
    if missing_cols:
        raise ValueError(f"Locked-test predictions missing required columns: {missing_cols}")

    preds = predictions_df[["instance_id", "target_id", "prob"]].copy()
    preds["instance_id"] = preds["instance_id"].astype(str)
    preds["target_id"] = preds["target_id"].astype(str)
    if preds["instance_id"].str.strip().eq("").any():
        raise ValueError("Locked-test predictions contain empty instance_id values.")
    if not preds["target_id"].isin(DEFAULT_TARGETS).all():
        invalid_targets = sorted(set(preds.loc[~preds["target_id"].isin(DEFAULT_TARGETS), "target_id"]))
        raise ValueError(f"Locked-test predictions contain unsupported target_id values: {invalid_targets}.")

    # Reject non-numeric, NaN, infinite, or out-of-range probabilities across ALL supplied rows
    prob_num = pd.to_numeric(preds["prob"], errors="coerce")
    bad_nan_inf = prob_num.isna() | ~np.isfinite(prob_num.to_numpy(dtype=np.float64))
    if bool(bad_nan_inf.any()):
        raise ValueError(
            f"Locked-test predictions contain {int(bad_nan_inf.sum())} non-numeric/NaN/infinite prob value(s)."
        )
    prob_vals = prob_num.to_numpy(dtype=np.float64)
    out_of_range = (prob_vals < 0.0) | (prob_vals > 1.0)
    if bool(out_of_range.any()):
        raise ValueError(
            f"Locked-test predictions contain {int(out_of_range.sum())} probability value(s) outside [0.0, 1.0]."
        )
    preds["prob"] = prob_vals

    # Reject duplicate (instance_id, target_id) keys
    dup_mask = preds.duplicated(subset=["instance_id", "target_id"], keep=False)
    if bool(dup_mask.any()):
        sample_dups = (
            preds.loc[dup_mask, ["instance_id", "target_id"]]
            .drop_duplicates()
            .head(5)
            .to_records(index=False)
            .tolist()
        )
        raise ValueError(
            f"Locked-test predictions contain {int(dup_mask.sum())} duplicate (instance_id, target_id) row(s): {sample_dups}"
        )
    return preds


def _join_and_validate_locked_test_coverage(
    validated_preds: pd.DataFrame,
    sup_df: pd.DataFrame,
    all_locked_test_instance_ids: set[str],
) -> tuple[pd.DataFrame, int]:
    """Post-lock check: reject foreign IDs and require exact 1:1 coverage of every eligible locked-test pair."""
    if sup_df.empty:
        raise RuntimeError("No eligible permitted locked_test rows exist in the manifest.")

    # Reject any prediction rows belonging outside locked_test
    foreign_ids = set(validated_preds["instance_id"]) - all_locked_test_instance_ids
    if foreign_ids:
        raise LockedTestGuardError(
            f"Locked-test predictions contain {len(foreign_ids)} non-locked-test instance_id(s): "
            f"{sorted(foreign_ids)[:5]}"
        )

    expected_prediction_keys = {
        (iid, tid) for iid in all_locked_test_instance_ids for tid in DEFAULT_TARGETS
    }
    actual_keys = set(zip(validated_preds["instance_id"], validated_preds["target_id"]))
    missing_predictions = sorted(expected_prediction_keys - actual_keys)
    extra_predictions = sorted(actual_keys - expected_prediction_keys)
    if missing_predictions or extra_predictions:
        raise ValueError(
            "Locked-test predictions must contain exactly one row for every locked-test instance/target pair: "
            f"missing={len(missing_predictions)}, extra={len(extra_predictions)}, "
            f"missing_examples={missing_predictions[:5]}, extra_examples={extra_predictions[:5]}."
        )

    # Labels can make only a subset eligible, but prediction coverage remains the full locked-test target grid.
    sup = sup_df.copy()
    sup["instance_id"] = sup["instance_id"].astype(str)
    sup["target_id"] = sup["target_id"].astype(str)
    expected_keys = set(zip(sup["instance_id"], sup["target_id"]))
    missing_keys = sorted(expected_keys - actual_keys)
    if missing_keys:
        raise ValueError(
            f"Locked-test predictions missing {len(missing_keys)} eligible (instance_id, target_id) pair(s): "
            f"{missing_keys[:5]}"
        )
    ignored_non_eligible = len(actual_keys - expected_keys)

    joined = sup.merge(validated_preds, on=["instance_id", "target_id"], how="left", validate="one_to_one")
    if joined["prob"].isna().any():
        raise ValueError("Unexpected missing probability after strict locked-test coverage join.")
    return joined, int(ignored_non_eligible)


def compute_preprocessing_fingerprint_from_config(preprocessing_config_path: Path) -> str:
    """Compute canonical SHA-256 preprocessing fingerprint directly from an actual YAML/JSON config artifact."""
    p = Path(preprocessing_config_path)
    if not p.exists() or not p.is_file():
        raise LockedTestGuardError(f"Preprocessing config file missing: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        parsed = json.loads(text)
    elif p.suffix.lower() in {".yaml", ".yml"}:
        parsed = yaml.safe_load(text)
    else:
        raise LockedTestGuardError(
            f"Unsupported preprocessing config format '{p.suffix}' for {p}; expected .yaml, .yml, or .json."
        )
    if not isinstance(parsed, dict) or not parsed:
        raise LockedTestGuardError(f"Preprocessing config '{p}' must be a non-empty mapping.")
    return sha256_json(parsed)


def verify_permit_against_artifacts(
    permit: FinalLockedTestPermit,
    checkpoint_path: Path,
    label_policy_path: Path,
    selection_policy_path: Path,
    preprocessing_config_path: Path,
    expected_dataset_release_id: str,
    expected_dataset_manifest_sha256: str,
    expected_dataset_schema_version: str,
    check_live_code_fingerprint: bool = True,
) -> str:
    """Verify every hash and exact 3-target threshold inside FinalLockedTestPermit against actual artifacts.

    Returns the freshly computed preprocessing fingerprint from `preprocessing_config_path`.
    """
    permit.validate()

    rel_id, rel_sha, rel_schema = validate_dataset_provenance(
        permit.dataset_release_id,
        permit.dataset_manifest_sha256,
        permit.dataset_schema_version,
        context="FinalLockedTestPermit",
    )
    expected_id, expected_sha, expected_schema = validate_dataset_provenance(
        expected_dataset_release_id,
        expected_dataset_manifest_sha256,
        expected_dataset_schema_version,
        context="active Dataset v1 release",
    )
    if (rel_id, rel_sha, rel_schema) != (expected_id, expected_sha, expected_schema):
        raise LockedTestGuardError(
            "Permit Dataset v1 release provenance mismatch: "
            f"permit=({rel_id}, {rel_sha}, {rel_schema}) != active=({expected_id}, {expected_sha}, {expected_schema})."
        )

    # Exact three target thresholds strictly inside (0, 1)
    expected_targets = set(DEFAULT_TARGETS)
    actual_targets = set(permit.thresholds_by_target.keys())
    if actual_targets != expected_targets:
        raise LockedTestGuardError(
            f"Permit thresholds_by_target must contain EXACTLY {sorted(expected_targets)}; got {sorted(actual_targets)}."
        )
    for tid, th in permit.thresholds_by_target.items():
        fv = float(th)
        if not (0.0 < fv < 1.0):
            raise LockedTestGuardError(f"Permit threshold for '{tid}' must lie strictly in (0, 1); got {fv}.")

    # Verify live code fingerprint
    if check_live_code_fingerprint:
        live_fp = get_training_code_fingerprint()
        if permit.code_fingerprint != live_fp:
            raise LockedTestGuardError(
                f"Permit code_fingerprint mismatch: permit={permit.code_fingerprint}, live={live_fp}."
            )

    # Verify checkpoint & policy artifact SHA-256 hashes
    for label, p, exp in (
        ("model_checkpoint", checkpoint_path, permit.model_checkpoint_sha256),
        ("label_policy", label_policy_path, permit.label_policy_sha256),
        ("selection_policy", selection_policy_path, permit.selection_policy_sha256),
    ):
        if not Path(p).exists():
            raise LockedTestGuardError(f"Permit verification failed: {label} file missing at {p}.")
        actual = sha256_file(Path(p))
        if actual != str(exp):
            raise LockedTestGuardError(
                f"Permit {label} SHA-256 mismatch: permit={exp}, actual={actual} ({p})."
            )

    # Compute preprocessing fingerprint from the actual config artifact (never trust raw CLI strings!)
    computed_pp_fp = compute_preprocessing_fingerprint_from_config(preprocessing_config_path)
    if str(permit.preprocessing_fingerprint) != computed_pp_fp:
        raise LockedTestGuardError(
            f"Permit preprocessing_fingerprint mismatch: permit={permit.preprocessing_fingerprint}, "
            f"computed_from_config={computed_pp_fp} ({preprocessing_config_path})."
        )

    try:
        import torch
    except ImportError as exc:
        raise LockedTestGuardError("PyTorch is required to verify the locked-test checkpoint metadata.") from exc
    payload = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("metadata"), dict):
        raise LockedTestGuardError("Locked-test checkpoint must contain a metadata mapping.")
    metadata = payload["metadata"]
    ckpt_release = validate_dataset_provenance(
        metadata.get("dataset_release_id"),
        metadata.get("dataset_manifest_sha256"),
        metadata.get("dataset_schema_version"),
        context="locked-test checkpoint",
    )
    if ckpt_release != (expected_id, expected_sha, expected_schema):
        raise LockedTestGuardError(
            "Checkpoint Dataset v1 provenance mismatch: "
            f"checkpoint={ckpt_release} != active={(expected_id, expected_sha, expected_schema)}."
        )
    architecture = str(metadata.get("model_architecture") or metadata.get("model_family") or "")
    if architecture != str(permit.model_architecture):
        raise LockedTestGuardError(
            f"Checkpoint model architecture mismatch: checkpoint={architecture!r}, permit={permit.model_architecture!r}."
        )
    model_config = metadata.get("model_config")
    if not isinstance(model_config, dict) or sha256_json(model_config) != str(permit.model_config_sha256):
        raise LockedTestGuardError("Checkpoint model_config missing or SHA-256 does not match the permit.")
    if "architecture" in model_config and str(model_config.get("architecture") or "") != architecture:
        raise LockedTestGuardError(
            f"Checkpoint model_config.architecture={model_config.get('architecture')!r} "
            f"does not match checkpoint architecture={architecture!r}."
        )
    if architecture in SUPPORTED_TRAINING_ARCHITECTURES:
        try:
            validate_model_config_for_architecture(architecture, model_config)
        except ModelContractError as exc:
            raise LockedTestGuardError(f"Invalid locked-test checkpoint model_config: {exc}") from exc
    checkpoint_preprocessing = metadata.get("preprocessing_config")
    if not isinstance(checkpoint_preprocessing, dict) or sha256_json(checkpoint_preprocessing) != computed_pp_fp:
        raise LockedTestGuardError(
            "Checkpoint preprocessing_config does not match the actual preprocessing config artifact."
        )
    return computed_pp_fp


def _verify_predictions_binding_sidecar(
    predictions_df: pd.DataFrame,
    provenance_path: Path,
    permit: FinalLockedTestPermit,
    computed_pp_fp: str,
    dataset_manifest_sha256: str,
    predictions_file_path: Path | None = None,
) -> dict[str, Any]:
    """Verify precomputed locked-test predictions are bound to the checkpoint, preprocessing, code, and release."""
    p = Path(provenance_path)
    if not p.exists() or not p.is_file():
        raise LockedTestGuardError(
            f"Precomputed locked-test predictions require a binding provenance sidecar at '{p}' "
            "(or use checkpoint_inference_fn / --infer-from-checkpoint)."
        )
    prov = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(prov, dict):
        raise LockedTestGuardError(f"Predictions provenance sidecar '{p}' must be a JSON object.")
    checks = (
        ("model_checkpoint_sha256", permit.model_checkpoint_sha256),
        ("preprocessing_fingerprint", computed_pp_fp),
        ("code_fingerprint", permit.code_fingerprint),
        ("dataset_manifest_sha256", dataset_manifest_sha256),
        ("dataset_release_id", permit.dataset_release_id),
        ("dataset_schema_version", permit.dataset_schema_version),
        ("model_architecture", permit.model_architecture),
    )
    for key, expected in checks:
        actual = str(prov.get(key) or "")
        if actual != str(expected):
            raise LockedTestGuardError(
                f"Predictions provenance mismatch for '{key}': sidecar={actual!r}, expected={expected!r}."
            )
    if predictions_file_path is not None:
        exp_sha = str(prov.get("predictions_sha256") or "")
        act_sha = sha256_file(predictions_file_path)
        if not exp_sha or act_sha != exp_sha:
            raise LockedTestGuardError(
                f"Predictions file SHA-256 mismatch vs provenance sidecar: sidecar={exp_sha!r}, actual={act_sha!r}."
            )
    else:
        exp_rows_sha = str(prov.get("predictions_rows_sha256") or "")
        if exp_rows_sha:
            norm = predictions_df[["instance_id", "target_id", "prob"]].copy()
            norm["instance_id"] = norm["instance_id"].astype(str)
            norm["target_id"] = norm["target_id"].astype(str)
            norm["prob"] = pd.to_numeric(norm["prob"], errors="coerce").astype(float)
            act_rows_sha = sha256_json(
                norm.sort_values(["instance_id", "target_id"]).to_dict(orient="records")
            )
            if act_rows_sha != exp_rows_sha:
                raise LockedTestGuardError(
                    f"Predictions content hash mismatch vs provenance sidecar: sidecar={exp_rows_sha!r}, actual={act_rows_sha!r}."
                )
    return prov


def run_one_shot_locked_test_evaluation(
    permit: FinalLockedTestPermit,
    predictions_df: pd.DataFrame | None,
    manifest_df: pd.DataFrame | None,
    cross_split_candidates_df: pd.DataFrame | None,
    output_dir: Path,
    dataset_manifest_sha256: str,
    checkpoint_path: Path,
    label_policy_path: Path,
    selection_policy_path: Path,
    preprocessing_config_path: Path,
    bootstrap_replicates: int = 1000,
    seed: int = 202604,
    check_live_code_fingerprint: bool = True,
    manifest_loader: Callable[[], pd.DataFrame] | None = None,
    cross_split_candidates_loader: Callable[[], pd.DataFrame] | None = None,
    dataset_release_id: str | None = None,
    dataset_schema_version: str | None = None,
    policy_dir: Path | None = None,
    checkpoint_inference_fn: Callable[[], pd.DataFrame] | None = None,
    predictions_file_path: Path | None = None,
    predictions_provenance_path: Path | None = None,
    shared_lock_uri: str | None = None,
    require_shared_lock: bool | None = None,
    threshold_oof_path: Path | None = None,
    threshold_summary_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the single pre-registered report-only locked-test evaluation (Master Plan Section 9.9).

    Strict sequencing:
    1. Validate permit, approved policy gates, release match, checkpoint/preprocessing/code hashes,
       shared-lock configuration, and prediction binding (or inference hook) WITHOUT reading locked-test labels.
    2. Atomically acquire the shared persistent lock (when configured/required) and then local release-level
       lock (`O_CREAT | O_EXCL`). In ephemeral Kaggle runtimes, missing shared lock fails closed by default.
    3. ONLY AFTER lock acquisition, optionally run checkpoint inference, read locked-test labels
       and apply the exact approved TrainingLabelPolicy eligibility contract via `derive_training_masks`,
       reject foreign IDs, and enforce exact 1:1 coverage.
    4. Run evaluation and persist outputs; ANY failure after step 2 leaves locks occupied permanently.
    """
    computed_pp_fp = verify_permit_against_artifacts(
        permit=permit,
        checkpoint_path=checkpoint_path,
        label_policy_path=label_policy_path,
        selection_policy_path=selection_policy_path,
        preprocessing_config_path=preprocessing_config_path,
        expected_dataset_release_id=dataset_release_id or "",
        expected_dataset_manifest_sha256=dataset_manifest_sha256,
        expected_dataset_schema_version=dataset_schema_version or "",
        check_live_code_fingerprint=check_live_code_fingerprint,
    )

    if not str(dataset_manifest_sha256).strip():
        raise LockedTestGuardError("dataset_manifest_sha256 is required for release-level one-shot lock.")
    if permit.dataset_manifest_sha256 and str(permit.dataset_manifest_sha256) != str(dataset_manifest_sha256):
        raise LockedTestGuardError(
            f"Permit dataset_manifest_sha256 mismatch: permit={permit.dataset_manifest_sha256!r}, release={dataset_manifest_sha256!r}."
        )
    if dataset_release_id and permit.dataset_release_id and str(permit.dataset_release_id) != str(dataset_release_id):
        raise LockedTestGuardError(
            f"Permit dataset_release_id mismatch: permit={permit.dataset_release_id!r}, release={dataset_release_id!r}."
        )

    # Validate approved policy gates BEFORE acquiring lock or reading locked-test labels!
    if policy_dir is None:
        raise PolicyBlockedError("The complete approved policy directory is mandatory for locked-test evaluation.")
    approved_policy_hashes: dict[str, str] | None = None
    from biocase_training.training.trainer import verify_all_training_gates

    req_pt = str(permit.model_architecture or "").strip().lower() not in {"crnn_mil", "dscnn_student"}
    approved_policy_hashes = verify_all_training_gates(
        policy_dir,
        expected_release_id=dataset_release_id,
        expected_schema_version=dataset_schema_version,
        phase="phase_10_locked_test",
        require_pretrained_checkpoint=req_pt,
    )
    from biocase_training.labels.policy import load_development_cv_policy
    cvp, _ = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    if cvp.uses_grouping_overlay():
        from biocase_training.evaluation.final_v2 import verify_v2_checkpoint
        import torch
        metadata = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)["metadata"]
        verify_v2_checkpoint(metadata, approved_policy_hashes, permit.thresholds_by_target, threshold_oof_path,
                             overlay_sha=cvp.overlay_manifest_sha256, overlay_version=cvp.grouping_overlay_version,
                             threshold_summary=threshold_summary_path, checkpoint_sha=permit.model_checkpoint_sha256)
    if (
        approved_policy_hashes.get("training_label_policy") != sha256_file(label_policy_path)
        or approved_policy_hashes.get("selection_policy") != sha256_file(selection_policy_path)
    ):
        raise PolicyBlockedError(
            "Locked-test policy paths do not match the label/selection policies approved by the complete policy gate."
        )
    lp, _ = load_training_label_policy(label_policy_path, require_approved=True)
    selp, _ = load_selection_policy(selection_policy_path, require_approved=True)
    if dataset_release_id is not None:
        if str(lp.metadata.source_release_id) != str(dataset_release_id):
            raise PolicyBlockedError(
                f"label_policy source_release_id={lp.metadata.source_release_id!r} != release {dataset_release_id!r}."
            )
        if str(selp.metadata.source_release_id) != str(dataset_release_id):
            raise PolicyBlockedError(
                f"selection_policy source_release_id={selp.metadata.source_release_id!r} != release {dataset_release_id!r}."
            )
    if dataset_schema_version is not None:
        if lp.metadata.dataset_schema_version and str(lp.metadata.dataset_schema_version) != str(dataset_schema_version):
            raise PolicyBlockedError(
                f"label_policy dataset_schema_version={lp.metadata.dataset_schema_version!r} != schema {dataset_schema_version!r}."
            )
        if selp.metadata.dataset_schema_version and str(selp.metadata.dataset_schema_version) != str(dataset_schema_version):
            raise PolicyBlockedError(
                f"selection_policy dataset_schema_version={selp.metadata.dataset_schema_version!r} != schema {dataset_schema_version!r}."
            )

    release_lock_path = _default_release_lock_path(dataset_manifest_sha256)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_lock_path = output_dir / "locked_test_executed.json"

    # Step 1: Validate lock absence & prediction binding WITHOUT touching manifest_df or locked-test labels
    if local_lock_path.exists():
        raise LockedTestGuardError(
            f"One-shot locked-test local lock already exists at {local_lock_path}. Re-execution is strictly forbidden."
        )
    if manifest_df is not None:
        raise LockedTestGuardError(
            "Locked-test labels must be loaded lazily after lock acquisition; pass manifest_loader, not manifest_df."
        )
    if manifest_loader is None:
        raise ValueError("A lazy manifest_loader is required so locked-test labels are not accessed before lock acquisition.")
    if checkpoint_inference_fn is None and predictions_df is None and predictions_file_path is None:
        raise ValueError("Supply either checkpoint_inference_fn or predictions_df with binding provenance sidecar.")

    prediction_source = "checkpoint_direct_inference" if checkpoint_inference_fn is not None else "precomputed_verified_sidecar"
    pre_validated_preds: pd.DataFrame | None = None
    verified_pred_prov: dict[str, Any] = {}
    if checkpoint_inference_fn is None:
        if predictions_df is None and predictions_file_path is not None:
            predictions_df = pd.read_parquet(predictions_file_path)
        assert predictions_df is not None
        pre_validated_preds = _validate_prediction_schema_and_values(predictions_df)
        if predictions_provenance_path is None:
            raise LockedTestGuardError(
                "Precomputed locked-test predictions must be bound to the checkpoint via predictions_provenance_path "
                "(or use checkpoint_inference_fn)."
            )
        verified_pred_prov = _verify_predictions_binding_sidecar(
            pre_validated_preds,
            predictions_provenance_path,
            permit,
            computed_pp_fp,
            dataset_manifest_sha256,
            predictions_file_path=predictions_file_path,
        )

    # Step 1b: Resolve and validate shared persistent lock (fail closed if required/configured and unavailable).
    shared_spec = _resolve_shared_lock_spec(shared_lock_uri, dataset_manifest_sha256)
    eff_require_shared = _is_kaggle_runtime() if require_shared_lock is None else bool(require_shared_lock)
    if eff_require_shared and shared_spec is None:
        raise LockedTestGuardError(
            "Shared persistent lock is required (e.g. via --shared-lock-uri or BIOCASE_SHARED_LOCK_URI) "
            "to enforce one-shot locked-test protection across machines and ephemeral Kaggle sessions. Fail-closed."
        )
    if shared_spec is not None:
        eff_lock_scope = f"shared_{shared_spec[0]}"
        cross_machine_guaranteed = shared_spec[0] in {"gs", "s3"}
        eff_lock_limitation = (
            "Centrally enforced atomic object lock across machines and Kaggle sessions."
            if cross_machine_guaranteed
            else "Shared filesystem lock; cross-machine atomicity depends on underlying mount supporting O_CREAT|O_EXCL."
        )
    else:
        eff_lock_scope = LOCK_SCOPE
        cross_machine_guaranteed = False
        eff_lock_limitation = LOCK_LIMITATION_NOTE

    # Step 2: Atomically acquire shared persistent lock FIRST (if configured), then local release-level lock
    started_at = utc_now_iso()
    reserve_record = {
        "status": "in_progress",
        "executed_at_utc": started_at,
        "dataset_release_id": dataset_release_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "model_checkpoint_sha256": permit.model_checkpoint_sha256,
        "preprocessing_fingerprint": computed_pp_fp,
        "prediction_source": prediction_source,
        "output_dir": str(output_dir.resolve()),
        "lock_scope": eff_lock_scope,
        "shared_lock_uri": shared_spec[1] if shared_spec is not None else None,
        "cross_machine_guaranteed": cross_machine_guaranteed,
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "pid": os.getpid(),
        "limitation": eff_lock_limitation,
    }
    if shared_spec is not None:
        _atomic_create_shared_lock(shared_spec, reserve_record)
    release_lock_created = False
    local_lock_created = False
    try:
        _atomic_create_lockfile(release_lock_path, reserve_record)
        release_lock_created = True
        _atomic_create_lockfile(local_lock_path, reserve_record)
        local_lock_created = True

        # Step 3: Run direct checkpoint inference (if supplied), then read locked-test labels/eligibility
        if checkpoint_inference_fn is not None:
            validated_preds = _validate_prediction_schema_and_values(checkpoint_inference_fn())
        else:
            assert pre_validated_preds is not None
            validated_preds = pre_validated_preds

        mf = manifest_loader()
        assert mf is not None
        cs_df = (
            cross_split_candidates_loader()
            if cross_split_candidates_loader is not None
            else cross_split_candidates_df
        )
        all_lt_ids = set(mf.loc[mf["split_role"] == "locked_test", "instance_id"].astype(str))
        lt_mf = mf[mf["split_role"] == "locked_test"].copy()
        masked_lt = derive_training_masks(
            lt_mf,
            lp,
            held_out_fold=None,
            role_filter="eval_only",
            allow_locked_test_eval=True,
        )
        mask_reason_counts = {
            str(k): int(v) for k, v in masked_lt["training_mask_reason"].value_counts().sort_index().items()
        }
        sup = masked_lt[masked_lt["training_loss_mask"] > 0.0].copy()
        sup["y"] = sup["training_y"].astype(np.int64)
        joined, ignored_non_eligible_rows = _join_and_validate_locked_test_coverage(
            validated_preds, sup, all_lt_ids
        )

        # Step 4: Run evaluation and persist results
        cand_excl_ids = set(joined.loc[joined["possible_overlap_cross_split"].astype(bool), "instance_id"].astype(str))
        lt_all_ids = set(joined["instance_id"].astype(str))
        if cs_df is not None and not cs_df.empty:
            for r in cs_df.itertuples(index=False):
                a, b = str(r.left_instance_id), str(r.right_instance_id)
                if a in lt_all_ids:
                    cand_excl_ids.add(a)
                if b in lt_all_ids:
                    cand_excl_ids.add(b)

        sens = evaluate_full_and_candidate_clean(
            joined,
            prob_col="prob",
            candidate_excluded_ids=cand_excl_ids,
            thresholds=permit.thresholds_by_target,
        )
        ci = cluster_bootstrap_macro_ap(joined, prob_col="prob", replicates=bootstrap_replicates, seed=seed)
        cohort_res = compute_cohort_metrics(joined, prob_col="prob", thresholds=permit.thresholds_by_target)
        primary = None
        if cvp.uses_grouping_overlay():
            from biocase_training.evaluation.final_v2 import within_xc_primary
            primary = within_xc_primary(joined, permit.thresholds_by_target,
                                        int(selp.minimum_support.per_target_per_cohort_both_classes), "overlay_group_id")
            clean = joined[~joined["instance_id"].astype(str).isin(cand_excl_ids)]
            primary["candidate_overlap_excluded_sensitivity"] = within_xc_primary(
                clean, permit.thresholds_by_target, int(selp.minimum_support.per_target_per_cohort_both_classes), "overlay_group_id")

        out_pred_p = output_dir / "locked_test_predictions.parquet"
        joined[
            [
                "instance_id",
                "split_group_id",
                "source_cohort",
                "target_id",
                "y",
                "prob",
                "possible_overlap_cross_split",
                "decoded_duration_s",
            ]
        ].to_parquet(out_pred_p, index=False)

        payload = {
            "executed_at_utc": started_at,
            "dataset_manifest_sha256": dataset_manifest_sha256,
            "release_lock_path": str(release_lock_path),
            "lock_persistence": {
                "lock_scope": eff_lock_scope,
                "shared_lock_uri": shared_spec[1] if shared_spec is not None else None,
                "cross_machine_guaranteed": cross_machine_guaranteed,
                "limitation": eff_lock_limitation,
            },
            "coverage": {
                "eligible_pairs_evaluated": int(len(joined)),
                "ignored_non_eligible_locked_test_rows": int(ignored_non_eligible_rows),
                "total_locked_test_rows_in_manifest": int(len(masked_lt)),
                "dropped_or_masked_locked_test_rows": int(len(masked_lt) - len(sup)),
                "mask_reason_counts": mask_reason_counts,
            },
            "prediction_source": prediction_source,
            "predictions_provenance_verified": verified_pred_prov,
            "eligibility_contract": "approved_training_label_policy_derive_training_masks",
            "permit": {
                "code_fingerprint": permit.code_fingerprint,
                "model_checkpoint_sha256": permit.model_checkpoint_sha256,
                "preprocessing_fingerprint": computed_pp_fp,
                "label_policy_sha256": permit.label_policy_sha256,
                "selection_policy_sha256": permit.selection_policy_sha256,
                "thresholds_by_target": permit.thresholds_by_target,
                "preregistered_at_utc": permit.preregistered_at_utc,
            },
            "predictions_sha256": sha256_file(out_pred_p),
            "full_and_candidate_overlap_sensitivity": sens,
            "primary_evaluation": primary,
            "pooled_metrics_role": "diagnostic_only" if primary is not None else "legacy",
            "cluster_bootstrap": ci,
            "cohort_metrics": cohort_res,
            "claim_boundaries": [
                "Recording-level weak-label performance on the eligible Dataset v1 locked-test subset only.",
                "NOT verified window-level bird-call detection accuracy (0 human-localized window truths).",
                "NOT species-exclusive three-way discrimination (0 clean cross-target negatives).",
                "NOT field false-alarm performance (limited locked-test clean-negative hours).",
                "NOT independent-source generalization (held-out-source evaluation infeasible in Dataset v1).",
            ],
        }
        atomic_write_json(output_dir / "locked_test_evaluation.json", payload)
        final_lock_record = {
            **reserve_record,
            "status": "completed",
            "completed_at_utc": utc_now_iso(),
            "predictions_sha256": payload["predictions_sha256"],
        }
        if shared_spec is not None:
            _update_shared_lock_status(shared_spec, final_lock_record)
        atomic_write_json(release_lock_path, final_lock_record)
        atomic_write_json(local_lock_path, final_lock_record)
        _fsync_dir_best_effort(release_lock_path.parent)
        _fsync_dir_best_effort(local_lock_path.parent)
    except BaseException as exc:
        # Fail-closed: leave all acquired locks permanently occupied so locked_test cannot be retried/cherry-picked.
        failed_record = {
            **reserve_record,
            "status": "failed_after_access",
            "failed_at_utc": utc_now_iso(),
            "error": str(exc),
        }
        if shared_spec is not None:
            try:
                _update_shared_lock_status(shared_spec, failed_record)
            except Exception:
                pass
        if release_lock_created:
            atomic_write_json(release_lock_path, failed_record)
            _fsync_dir_best_effort(release_lock_path.parent)
        if local_lock_created:
            atomic_write_json(local_lock_path, failed_record)
            _fsync_dir_best_effort(local_lock_path.parent)
        raise

    md = [
        "# BioCASE Phase 10 — Final Locked-Test Evaluation (One-Shot Report-Only)",
        "",
        f"- **Executed At UTC:** `{payload['executed_at_utc']}`",
        f"- **Release Lock:** `{release_lock_path}` (`scope={eff_lock_scope}`, `cross_machine_guaranteed={cross_machine_guaranteed}`)",
        f"- **Eligible Pairs Evaluated:** `{payload['coverage']['eligible_pairs_evaluated']}` (ignored non-eligible locked-test rows: `{payload['coverage']['ignored_non_eligible_locked_test_rows']}`)",
        f"- **Model Checkpoint SHA-256:** `{permit.model_checkpoint_sha256}`",
        *([f"- **Within-XC macro AP:** `{primary['within_xc_macro_average_precision']}` (`{primary['status']}`)"] if primary is not None else []),
        f"- **Pooled diagnostic macro AP:** `{sens['full_set']['macro_average_precision']}`",
        f"- **Pooled overlap-excluded diagnostic macro AP:** `{sens['candidate_overlap_excluded_sensitivity']['macro_average_precision']}`",
        "",
        "## Lock Persistence Limitation",
        "",
        f"- {eff_lock_limitation}",
        "",
        "## Claim Boundaries",
        "",
        *[f"- {b}" for b in payload["claim_boundaries"]],
        "",
    ]
    atomic_write_text(output_dir / "locked_test_model_card.md", "\n".join(md))
    return payload
