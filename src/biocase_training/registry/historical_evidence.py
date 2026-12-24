"""Pinned historical evidence for the approved v2.1.0 promotion.

The inventory is the reviewed anchor. Promotion may rebind policy and overlay
metadata but must preserve the original prediction identity and generation code.
"""
from __future__ import annotations

import json
from pathlib import Path

from biocase_training.registry.run_registry import (
    get_training_code_fingerprint, sha256_file, sha256_json,
)

ROOT = Path(__file__).resolve().parents[3]
CANDIDATE = ROOT / "proposals/biocase_v2_1_0_complete"
INVENTORY_SHA256 = "0ebc17b75a4f45a6d81909f26a1c2cc8f789dc3e16086c804c0a4c93d52c6bd8"
GENERATION_FINGERPRINT = "014561aa7ce06988"
GENERATION_REVISION = "677d459b9262993a99fa131b7bab5e8505b4d14c"


def _read_bound(relative: str, digest: str) -> dict:
    path = CANDIDATE / relative
    if sha256_file(path) != digest:
        raise ValueError(f"Historical evidence hash mismatch: {relative}")
    return json.loads(path.read_text(encoding="utf8"))


def historical_provenance() -> dict:
    inventory = _read_bound("package_inventory.json", INVENTORY_SHA256)
    if (inventory["source_git_commit"], inventory["code_fingerprint"]) != (
        GENERATION_REVISION, GENERATION_FINGERPRINT
    ):
        raise ValueError("Historical source identity mismatch.")
    artifacts = inventory["artifacts_sha256"]
    return {
        "source_git_commit": GENERATION_REVISION,
        "code_fingerprint": GENERATION_FINGERPRINT,
        "package_inventory_sha256": INVENTORY_SHA256,
        "suite_sha256": artifacts["shortcut_baselines/within_xc_shortcut_suite.json"],
        "phase_1_5_sha256": artifacts["phase_1_5_candidate_audit.json"],
    }


def historical_suite() -> dict:
    provenance = historical_provenance()
    suite = _read_bound("shortcut_baselines/within_xc_shortcut_suite.json", provenance["suite_sha256"])
    if suite.get("code_fingerprint") != provenance["code_fingerprint"] or suite.get("status") != "complete":
        raise ValueError("Historical suite generation fingerprint mismatch.")
    return suite


def historical_audit(name: str) -> dict:
    entry = historical_suite()["components"][name]
    if entry["audit"] != f"{name}_oof_audit.json" or entry["oof"] != f"{name}_oof.parquet":
        raise ValueError("Historical component path mismatch.")
    audit = _read_bound("shortcut_baselines/" + entry["audit"], entry["audit_sha256"])
    if (audit.get("baseline_id") != name or audit.get("code_fingerprint") != GENERATION_FINGERPRINT
            or audit.get("oof_predictions_sha256") != entry["oof_sha256"]):
        raise ValueError(f"Historical component generation mismatch: {name}")
    return audit


def rebind_historical_audit(name: str, *, policy_hashes: dict, overlay_sha: str, overlay_version: str) -> dict:
    audit = historical_audit(name)
    audit.update(
        policy_versions_and_hashes=policy_hashes,
        overlay_manifest_sha256=overlay_sha,
        grouping_overlay_version=overlay_version,
        generation_provenance=historical_provenance(),
        validation_code_fingerprint=get_training_code_fingerprint(),
    )
    return audit


def validate_historical_audit(audit: dict) -> None:
    if audit.get("generation_provenance") != historical_provenance():
        raise ValueError("Historical generation provenance mismatch.")
    if audit.get("validation_code_fingerprint") != get_training_code_fingerprint():
        raise ValueError("Stale historical evidence validation fingerprint.")
    original = historical_audit(audit["baseline_id"])
    rebound_keys = {"policy_versions_and_hashes", "overlay_manifest_sha256", "grouping_overlay_version"}
    for key, value in original.items():
        if key not in rebound_keys and audit.get(key) != value:
            raise ValueError(f"Historical OOF evidence mismatch: {audit['baseline_id']}/{key}")


def historical_phase_audit() -> dict:
    provenance = historical_provenance()
    audit = _read_bound("phase_1_5_candidate_audit.json", provenance["phase_1_5_sha256"])
    if (audit.get("source_git_commit"), audit.get("training_code_fingerprint")) != (
        GENERATION_REVISION, GENERATION_FINGERPRINT
    ):
        raise ValueError("Historical Phase 1.5 generation identity mismatch.")
    return audit


def validate_historical_phase(data: dict) -> None:
    original = historical_phase_audit()
    if (data.get("generation_provenance") != historical_provenance()
            or data.get("training_code_fingerprint") != original["training_code_fingerprint"]
            or data.get("source_git_commit") != original["source_git_commit"]
            or data.get("validation_code_fingerprint") != get_training_code_fingerprint()):
        raise ValueError("Historical Phase 1.5 provenance mismatch.")
