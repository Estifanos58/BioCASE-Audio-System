"""Phase 4/6/8: Fail-closed training gate, group-aware sampler, and atomic checkpoint/resume."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from biocase_training.labels.policy import (
    PolicyBlockedError,
    load_cross_target_policy,
    load_development_cv_policy,
    load_exposure_policy,
    load_selection_policy,
    load_shortcut_policy,
    load_training_label_policy,
)
from biocase_training.registry.run_registry import atomic_write_json, sha256_file


def verify_all_training_gates(policy_dir: Path) -> dict[str, str]:
    """Fail-closed check before ANY real supervised training command executes.

    Validates all required owner decisions, cross-target policy whenever enabled, and cross-policy
    consistency. Returns dict of policy_name -> SHA-256 digest when approved.
    """
    lp, lp_sha = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, cv_sha = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    shp, sh_sha = load_shortcut_policy(policy_dir / "shortcut_policy.yaml", require_approved=True)
    exp, ex_sha = load_exposure_policy(policy_dir / "exposure_policy.yaml", require_approved=True)

    digests = {
        "training_label_policy": lp_sha,
        "development_cv_policy": cv_sha,
        "selection_policy": sel_sha,
        "shortcut_policy": sh_sha,
        "exposure_policy": ex_sha,
    }

    ct_path = policy_dir / "cross_target_experiment_policy.yaml"
    if lp.allow_cross_target_negatives:
        ct_target = Path(lp.cross_target_policy_path) if lp.cross_target_policy_path else ct_path
        if not ct_target.is_absolute():
            ct_target = policy_dir / ct_target.name if (policy_dir / ct_target.name).exists() else ct_target
        ctp, ct_sha = load_cross_target_policy(ct_target, require_approved_if_enabled=True)
        if not ctp.enabled:
            raise PolicyBlockedError(
                "training_label_policy.allow_cross_target_negatives=true requires an enabled & approved cross-target policy."
            )
        digests["cross_target_experiment_policy"] = ct_sha
    elif ct_path.exists():
        ctp, ct_sha = load_cross_target_policy(ct_path, require_approved_if_enabled=True)
        if ctp.enabled:
            digests["cross_target_experiment_policy"] = ct_sha

    # Cross-policy consistency checks
    rids = {
        "training_label_policy": lp.metadata.source_release_id,
        "development_cv_policy": cvp.metadata.source_release_id,
        "selection_policy": selp.metadata.source_release_id,
        "shortcut_policy": shp.metadata.source_release_id,
        "exposure_policy": exp.metadata.source_release_id,
    }
    if len(set(rids.values())) > 1:
        raise PolicyBlockedError(f"source_release_id mismatch across policies: {rids}")
    if (
        selp.shortcut_gate.practical_delta_macro_ap is not None
        and shp.practical_delta_macro_ap is not None
        and abs(float(selp.shortcut_gate.practical_delta_macro_ap) - float(shp.practical_delta_macro_ap)) > 1e-9
    ):
        raise PolicyBlockedError(
            f"practical_delta_macro_ap mismatch: selection_policy={selp.shortcut_gate.practical_delta_macro_ap} "
            f"vs shortcut_policy={shp.practical_delta_macro_ap}"
        )
    return digests


def deterministic_group_epoch_order(
    group_ids: list[str],
    seed: int,
    epoch: int,
) -> list[str]:
    """Deterministic recording/group-level shuffling per epoch (one contribution per group/epoch order)."""
    unique_sorted = sorted(set(str(g) for g in group_ids))
    rng = np.random.default_rng(int(seed) + 1009 * int(epoch))
    perm = rng.permutation(len(unique_sorted))
    return [unique_sorted[int(i)] for i in perm]


def save_torch_checkpoint(
    ckpt_dir: Path,
    run_id: str,
    epoch: int,
    model: Any,
    optimizer: Any,
    metadata: dict[str, Any],
    scheduler: Any | None = None,
    sampler_state: dict[str, Any] | None = None,
) -> tuple[Path, str]:
    """Atomically write a PyTorch training checkpoint + SHA-256 metadata sidecar for safe resume."""
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt"
    tmp_path = ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt.tmp"
    payload: dict[str, Any] = {
        "run_id": run_id,
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "sampler_state": sampler_state or {},
        "rng_torch": torch.get_rng_state(),
        "metadata": metadata,
    }
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, ckpt_path)
    digest = sha256_file(ckpt_path)
    atomic_write_json(
        ckpt_dir / "latest.json",
        {
            "run_id": run_id,
            "epoch": int(epoch),
            "checkpoint_file": ckpt_path.name,
            "checkpoint_sha256": digest,
            "metadata": metadata,
        },
    )
    return ckpt_path, digest


def load_torch_checkpoint(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    expected_code_fingerprint: str | None = None,
    expected_data_hash: str | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    """Verify integrity & provenance hashes before resuming a PyTorch training checkpoint."""
    import torch

    latest_p = ckpt_dir / "latest.json"
    if not latest_p.exists():
        raise FileNotFoundError(f"No checkpoint metadata found at {latest_p}")
    latest = json.loads(latest_p.read_text(encoding="utf-8"))
    ckpt_p = ckpt_dir / str(latest["checkpoint_file"])
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint file missing: {ckpt_p}")
    actual_sha = sha256_file(ckpt_p)
    if actual_sha != str(latest["checkpoint_sha256"]):
        raise AssertionError(
            f"Checkpoint integrity mismatch: expected={latest['checkpoint_sha256']}, actual={actual_sha}"
        )
    meta = latest.get("metadata", {})
    if expected_code_fingerprint and meta.get("training_code_fingerprint") != expected_code_fingerprint:
        raise AssertionError("Checkpoint training_code_fingerprint mismatch; refusing unsafe resume.")
    if expected_data_hash and meta.get("data_manifest_hash") != expected_data_hash:
        raise AssertionError("Checkpoint data_manifest_hash mismatch; refusing unsafe resume.")

    payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if payload.get("rng_torch") is not None:
        torch.set_rng_state(payload["rng_torch"])
    return {
        "run_id": payload["run_id"],
        "epoch": int(payload["epoch"]),
        "sampler_state": payload.get("sampler_state", {}),
        "metadata": payload.get("metadata", {}),
        "checkpoint_sha256": actual_sha,
    }


def require_gate_or_raise(policy_dir: Path, command_name: str) -> dict[str, str]:
    try:
        return verify_all_training_gates(policy_dir)
    except PolicyBlockedError as exc:
        raise PolicyBlockedError(f"Command '{command_name}' blocked by fail-closed policy gate: {exc}") from exc
