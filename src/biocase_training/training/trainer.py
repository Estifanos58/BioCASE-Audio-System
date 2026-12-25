"""Phase 4/6/8: Fail-closed training gate, group-aware sampler, and atomic checkpoint/resume."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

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


VALID_GATE_PHASES = frozenset(
    {
        "phase_4_task_trained",
        "phase_5_pretrained_benchmark",
        "phase_6_teacher_selection",
        "phase_7_oof_generation",
        "phase_8_distillation",
        "phase_10_locked_test",
        "all",
    }
)


def enforce_execution_environment(
    policy_dir: Path,
    *,
    phase: str = "phase_4_task_trained",
) -> dict[str, Any]:
    """Fail-closed check enforcing the owner-authorized execution environment."""
    is_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir())
    # Check Kaggle first: Kaggle's Linux container images can inherit COLAB_* env vars
    # from shared base layers; only reject as Colab when not running inside Kaggle.
    if not is_kaggle and any(k.startswith("COLAB_") for k in os.environ):
        raise PolicyBlockedError("Google Colab execution is not authorized for Phase 4.")
    auth_path = policy_dir / "training_authorization.yaml"
    if not auth_path.is_file():
        return {
            "runtime": "kaggle" if is_kaggle else "local",
            "is_kaggle": is_kaggle,
            "compute_platform": "unspecified",
            "source_audio_transferred": is_kaggle,
            "locked_test_access_authorized": False,
        }
    auth_raw = yaml.safe_load(auth_path.read_text(encoding="utf8")) or {}
    env_auth = auth_raw.get("execution_environment") or {}
    platform = str(env_auth.get("compute_platform") or "").strip()
    if platform == "kaggle_notebooks":
        if not is_kaggle:
            raise PolicyBlockedError(
                f"{phase} is authorized for Kaggle Notebooks only (compute_platform='kaggle_notebooks'); "
                "local execution is rejected."
            )
        exp_policy, _ = load_exposure_policy(
            policy_dir / "exposure_policy.yaml",
            require_approved=False,
            require_approved_checkpoints=False,
        )
        if not exp_policy.allow_kaggle_private_audio_upload:
            raise PolicyBlockedError(
                "Kaggle execution requires exposure_policy.allow_kaggle_private_audio_upload=true."
            )
        if env_auth.get("source_audio_transfer_authorized") is not True:
            raise PolicyBlockedError(
                "Kaggle execution requires source_audio_transfer_authorized=true in training_authorization.yaml."
            )
        if env_auth.get("source_audio_public_redistribution_authorized") is not False:
            raise PolicyBlockedError("Public redistribution of source audio is strictly prohibited.")
        if env_auth.get("locked_test_access_authorized") is not False:
            raise PolicyBlockedError("Locked-test access is strictly unauthorized for Phase 4.")
    elif platform and platform != "local":
        raise PolicyBlockedError(f"Unsupported authorized compute_platform={platform!r}.")
    return {
        "runtime": "kaggle" if is_kaggle else "local",
        "is_kaggle": is_kaggle,
        "compute_platform": platform or ("kaggle_notebooks" if is_kaggle else "local"),
        "source_audio_transferred": is_kaggle,
        "locked_test_access_authorized": False,
    }


def training_authorization_granted(policy_dir: Path, cv_policy: Any, policy_hashes: dict[str, str],
                                   *, phase: str = "phase_4_task_trained") -> bool:
    """Require a separate, hash-bound owner decision for the v2.1 protocol."""
    if getattr(cv_policy, "grouping_overlay_version", None) != "2.1.0":
        return True  # Preserve the historical v2.0 protocol.
    try:
        raw = yaml.safe_load((policy_dir / "training_authorization.yaml").read_text(encoding="utf8"))
        meta = raw["metadata"]
        phases = raw["authorized_phases"]
        return (
            raw.get("training_authorized") is True and meta.get("owner_approved") is True
            and bool(meta.get("approved_by")) and bool(meta.get("approval_date"))
            and raw.get("overlay_manifest_sha256") == cv_policy.overlay_manifest_sha256
            and raw.get("policy_versions_and_hashes") == policy_hashes
            and isinstance(phases, list)
            and (set(VALID_GATE_PHASES) - {"all"} <= set(phases) if phase == "all" else phase in phases)
        )
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        return False


def verify_all_training_gates(
    policy_dir: Path,
    expected_release_id: str | None = None,
    expected_schema_version: str | None = None,
    *,
    phase: str = "all",
    require_pretrained_checkpoint: bool | None = None,
) -> dict[str, str]:
    """Fail-closed policy check with phase-specific dependency requirements.

    - `phase_4_task_trained`: CRNN+MIL trained from scratch; does NOT require unrelated pretrained checkpoint SHA-256.
    - `phase_5_pretrained_benchmark`: Requires verified, approved pretrained checkpoint SHA-256 and a model-level
      `pretrained_exposure_policy` (cannot be `'not_applicable_task_trained'`).
    - `phase_6_teacher_selection` / `phase_7_oof_generation` / `phase_8_distillation` / `phase_10_locked_test`:
      Require all core label/CV/selection/shortcut/exposure safeguards; require pretrained checkpoint allowlist
      only when `require_pretrained_checkpoint=True` (determined from the selected candidate/teacher/checkpoint).
    - `all`: Strictest union (requires pretrained checkpoint allowlist).

    Never weakens label, cross-validation, shortcut, provenance, cross-split overlap, cloud-upload, or Phase 1.5 gates.
    Returns dict of policy_name -> SHA-256 digest when approved.
    """
    if phase not in VALID_GATE_PHASES:
        raise ValueError(f"Unsupported gate phase={phase!r}; expected one of {sorted(VALID_GATE_PHASES)}.")
    if require_pretrained_checkpoint is None:
        req_pt_ckpt = phase in {"phase_5_pretrained_benchmark", "all"}
    else:
        req_pt_ckpt = bool(require_pretrained_checkpoint)

    lp, lp_sha = load_training_label_policy(policy_dir / "training_label_policy.yaml", require_approved=True)
    cvp, cv_sha = load_development_cv_policy(policy_dir / "development_cv_policy.yaml", require_approved=True)
    selp, sel_sha = load_selection_policy(policy_dir / "selection_policy.yaml", require_approved=True)
    shp, sh_sha = load_shortcut_policy(policy_dir / "shortcut_policy.yaml", require_approved=True)
    if cvp.uses_grouping_overlay():
        from biocase_training.shortcuts.suite import validate_policy_features
        validate_policy_features(shp)
    exp, ex_sha = load_exposure_policy(
        policy_dir / "exposure_policy.yaml",
        require_approved=True,
        require_approved_checkpoints=req_pt_ckpt,
    )

    if phase == "phase_5_pretrained_benchmark" and lp.pretrained_exposure_policy == "not_applicable_task_trained":
        raise PolicyBlockedError(
            "Phase 5 pretrained encoder benchmarking cannot run with "
            "training_label_policy.pretrained_exposure_policy='not_applicable_task_trained'."
        )

    digests = {
        "training_label_policy": lp_sha,
        "development_cv_policy": cv_sha,
        "selection_policy": sel_sha,
        "shortcut_policy": sh_sha,
        "exposure_policy": ex_sha,
    }

    ct_path = policy_dir / "cross_target_experiment_policy.yaml"
    ctp_loaded = None
    if lp.allow_cross_target_negatives:
        ct_target = Path(lp.cross_target_policy_path) if lp.cross_target_policy_path else ct_path
        if not ct_target.is_absolute():
            ct_target = policy_dir / ct_target.name if (policy_dir / ct_target.name).exists() else ct_target
        ctp_loaded, ct_sha = load_cross_target_policy(ct_target, require_approved_if_enabled=True)
        if not ctp_loaded.enabled:
            raise PolicyBlockedError(
                "training_label_policy.allow_cross_target_negatives=true requires an enabled & approved cross-target policy."
            )
        digests["cross_target_experiment_policy"] = ct_sha
    elif ct_path.exists():
        ctp_loaded, ct_sha = load_cross_target_policy(ct_path, require_approved_if_enabled=True)
        if ctp_loaded.enabled:
            digests["cross_target_experiment_policy"] = ct_sha

    if not training_authorization_granted(policy_dir, cvp, digests, phase=phase):
        raise PolicyBlockedError("v2.1 training and execution remain blocked pending separate owner authorization.")

    # Cross-policy consistency checks
    rids = {
        "training_label_policy": lp.metadata.source_release_id,
        "development_cv_policy": cvp.metadata.source_release_id,
        "selection_policy": selp.metadata.source_release_id,
        "shortcut_policy": shp.metadata.source_release_id,
        "exposure_policy": exp.metadata.source_release_id,
    }
    if ctp_loaded is not None and ctp_loaded.enabled:
        rids["cross_target_experiment_policy"] = ctp_loaded.metadata.source_release_id
    if len(set(rids.values())) > 1:
        raise PolicyBlockedError(f"source_release_id mismatch across policies: {rids}")
    if expected_release_id is not None:
        bad_rids = {k: v for k, v in rids.items() if str(v) != str(expected_release_id)}
        if bad_rids:
            raise PolicyBlockedError(
                f"Policy source_release_id does not match current Dataset v1 release '{expected_release_id}': {bad_rids}"
            )
    if expected_schema_version is not None:
        pol_objs = [
            ("training_label_policy", lp),
            ("development_cv_policy", cvp),
            ("selection_policy", selp),
            ("shortcut_policy", shp),
            ("exposure_policy", exp),
        ]
        if ctp_loaded is not None and ctp_loaded.enabled:
            pol_objs.append(("cross_target_experiment_policy", ctp_loaded))
        bad_sv = {
            k: p.metadata.dataset_schema_version
            for k, p in pol_objs
            if p.metadata.dataset_schema_version and str(p.metadata.dataset_schema_version) != str(expected_schema_version)
        }
        if bad_sv:
            raise PolicyBlockedError(
                f"Policy dataset_schema_version does not match current Dataset v1 schema '{expected_schema_version}': {bad_sv}"
            )
    if selp.development_protocol != cvp.protocol:
        raise PolicyBlockedError(
            f"development_protocol mismatch: selection_policy={selp.development_protocol!r} "
            f"vs development_cv_policy={cvp.protocol!r}"
        )
    if selp.bootstrap.cluster_key != cvp.group_key:
        raise PolicyBlockedError(
            f"cluster_key/group_key mismatch: selection_policy.bootstrap.cluster_key={selp.bootstrap.cluster_key!r} "
            f"vs development_cv_policy.group_key={cvp.group_key!r}"
        )
    if selp.grouping_overlay_version and selp.grouping_overlay_version != cvp.grouping_overlay_version:
        raise PolicyBlockedError(
            f"grouping_overlay_version mismatch: selection_policy={selp.grouping_overlay_version!r} "
            f"vs development_cv_policy={cvp.grouping_overlay_version!r}"
        )
    if cvp.uses_grouping_overlay():
        if selp.grouping_overlay_version != cvp.grouping_overlay_version:
            raise PolicyBlockedError(
                f"grouping overlay active on development_cv_policy ({cvp.grouping_overlay_version!r}) "
                f"but selection_policy.grouping_overlay_version={selp.grouping_overlay_version!r}"
            )
        if selp.primary_metric != "within_xc_macro_average_precision":
            raise PolicyBlockedError(
                "grouping overlay v2 policy requires selection_policy.primary_metric='within_xc_macro_average_precision'"
            )
        if selp.threshold_source != "xeno-canto_oof_only":
            raise PolicyBlockedError(
                "grouping overlay v2 policy requires selection_policy.threshold_source='xeno-canto_oof_only'"
            )
        if selp.pooled_is_headline_metric is not False:
            raise PolicyBlockedError(
                "grouping overlay v2 policy requires selection_policy.pooled_is_headline_metric=false"
            )
        if selp.shortcut_gate.baseline != "within_xc_all_non_species_shortcuts":
            raise PolicyBlockedError(
                "grouping overlay v2 policy requires an XC-only selection_policy.shortcut_gate.baseline"
            )
        if not cvp.v1_locked_test_contaminated:
            raise PolicyBlockedError(
                "grouping overlay v2 policy requires development_cv_policy.v1_locked_test_contaminated=true"
            )
    elif selp.primary_metric == "within_xc_macro_average_precision":
        raise PolicyBlockedError(
            "within_xc_macro_average_precision requires development_cv_policy configured with grouping overlay v2"
        )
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


def resolve_effective_overlay_dir(
    cli_overlay_dir: Path | None,
    cv_policy: Any,
    *,
    selection_policy: Any | None = None,
    command_name: str = "",
    require_approved: bool = True,
    verify_manifest_on_disk: bool = True,
) -> Path | None:
    """Resolve grouping overlay directory strictly fail-closed without bypassing v2 policies.

    Rules:
    - Supplying `--overlay-dir` NEVER activates v2 on a legacy v1 policy; raises PolicyBlockedError.
    - When `cv_policy` uses a grouping overlay, requires complete v2 policy fields (`group_key`,
      `fold_col`, `grouping_overlay_version`, 64-hex `overlay_manifest_sha256`), matching
      `selection_policy` when provided, and explicit `owner_approved=true` when `require_approved=True`.
    - When `verify_manifest_on_disk=True` and the resolved directory has `overlay_manifest.json`,
      verifies `grouping_overlay_version` and SHA-256 immediately.
    - Returns `None` strictly for legacy v1 policies with no `--overlay-dir`.
    """
    ctx = f"Command '{command_name}' " if command_name else ""
    uses_overlay = bool(
        callable(getattr(cv_policy, "uses_grouping_overlay", None)) and cv_policy.uses_grouping_overlay()
    )
    if cli_overlay_dir is not None and not uses_overlay:
        raise PolicyBlockedError(
            f"{ctx}rejected: --overlay-dir was supplied, but development_cv_policy is a legacy v1 policy "
            "(does not configure grouping overlay v2). Refusing to activate v2 by CLI flag alone; "
            "pass a complete owner-approved v2 policy directory (e.g. configs/training/v2_xc_primary)."
        )
    if not uses_overlay:
        if selection_policy is not None and getattr(selection_policy, "primary_metric", None) == "within_xc_macro_average_precision":
            raise PolicyBlockedError(
                f"{ctx}rejected: selection_policy.primary_metric='within_xc_macro_average_precision' "
                "cannot run against a legacy v1 development_cv_policy."
            )
        return None

    # Validate complete v2 policy configuration
    if getattr(cv_policy, "group_key", None) != "overlay_group_id":
        raise PolicyBlockedError(f"{ctx}requires development_cv_policy.group_key='overlay_group_id'.")
    if getattr(cv_policy, "fold_col", None) != "overlay_development_fold":
        raise PolicyBlockedError(f"{ctx}requires development_cv_policy.fold_col='overlay_development_fold'.")
    ov_ver = getattr(cv_policy, "grouping_overlay_version", None)
    ov_sha = getattr(cv_policy, "overlay_manifest_sha256", None)
    if not ov_ver:
        raise PolicyBlockedError(f"{ctx}requires development_cv_policy.grouping_overlay_version to be set.")
    if (
        not ov_sha
        or len(str(ov_sha)) != 64
        or any(ch not in "0123456789abcdefABCDEF" for ch in str(ov_sha))
    ):
        raise PolicyBlockedError(
            f"{ctx}requires a valid 64-hex development_cv_policy.overlay_manifest_sha256."
        )
    if require_approved and not bool(getattr(getattr(cv_policy, "metadata", None), "owner_approved", False)):
        raise PolicyBlockedError(
            f"{ctx}blocked: v2 grouping overlay policy is not owner-approved (development_cv_policy.metadata.owner_approved=false)."
        )

    if selection_policy is not None:
        if require_approved and not bool(getattr(getattr(selection_policy, "metadata", None), "owner_approved", False)):
            raise PolicyBlockedError(
                f"{ctx}blocked: v2 selection_policy is not owner-approved (selection_policy.metadata.owner_approved=false)."
            )
        if getattr(selection_policy, "grouping_overlay_version", None) != ov_ver:
            raise PolicyBlockedError(
                f"{ctx}grouping_overlay_version mismatch: selection_policy="
                f"{getattr(selection_policy, 'grouping_overlay_version', None)!r} vs development_cv_policy={ov_ver!r}."
            )
        if getattr(selection_policy, "primary_metric", None) != "within_xc_macro_average_precision":
            raise PolicyBlockedError(
                f"{ctx}requires selection_policy.primary_metric='within_xc_macro_average_precision' under v2."
            )
        if getattr(selection_policy, "threshold_source", None) != "xeno-canto_oof_only":
            raise PolicyBlockedError(
                f"{ctx}requires selection_policy.threshold_source='xeno-canto_oof_only' under v2."
            )
        if getattr(selection_policy, "pooled_is_headline_metric", None) is not False:
            raise PolicyBlockedError(
                f"{ctx}requires selection_policy.pooled_is_headline_metric=false under v2."
            )
        bs = getattr(selection_policy, "bootstrap", None)
        if bs is None or getattr(bs, "cluster_key", None) != "overlay_group_id":
            raise PolicyBlockedError(
                f"{ctx}requires selection_policy.bootstrap.cluster_key='overlay_group_id' under v2."
            )
        sg = getattr(selection_policy, "shortcut_gate", None)
        if sg is None or getattr(sg, "baseline", None) != "within_xc_all_non_species_shortcuts":
            raise PolicyBlockedError(
                f"{ctx}requires an XC-only selection_policy.shortcut_gate.baseline under v2."
            )

    if cli_overlay_dir is not None:
        resolved = Path(cli_overlay_dir)
    elif getattr(cv_policy, "grouping_overlay_path", None):
        resolved = Path(str(cv_policy.grouping_overlay_path))
    else:
        raise PolicyBlockedError(
            f"{ctx}requires a grouping overlay directory (--overlay-dir or development_cv_policy.grouping_overlay_path); "
            "refusing to silently fall back to legacy Stage 6 grouping."
        )

    if verify_manifest_on_disk:
        man_p = resolved / "overlay_manifest.json"
        if not man_p.is_file():
            raise PolicyBlockedError(f"{ctx}grouping overlay manifest missing: {man_p}")
        actual_sha = sha256_file(man_p)
        if actual_sha != str(ov_sha):
            raise PolicyBlockedError(
                f"{ctx}grouping overlay manifest SHA-256 mismatch: "
                f"policy={ov_sha!r}, disk={actual_sha!r} ({man_p})."
            )
        disk_meta = json.loads(man_p.read_text(encoding="utf-8"))
        if disk_meta.get("active") is False or disk_meta.get("owner_approved") is False or disk_meta.get("status") == "UNAPPROVED":
            raise PolicyBlockedError(f"{ctx}unapproved grouping overlay cannot be used for training.")
        if str(disk_meta.get("grouping_overlay_version") or "") != str(ov_ver):
            raise PolicyBlockedError(
                f"{ctx}grouping overlay version mismatch: "
                f"policy={ov_ver!r}, disk={disk_meta.get('grouping_overlay_version')!r}."
            )
    return resolved


def verify_phase_1_5_readiness(
    report_path: Path,
    expected_manifest_sha256: str,
    policy_hashes: dict[str, str],
    cv_policy: Any,
    *,
    phase: str = "phase_4_task_trained",
    expected_overlay_manifest_sha256: str | None = None,
    expected_grouping_overlay_version: str | None = None,
) -> dict[str, Any]:
    """Fail-closed check ensuring Phase 1.5 report exists, passes for `phase`, matches release/policies, and meets support floors."""
    if not report_path.exists():
        raise PolicyBlockedError(
            f"Phase 1.5 readiness report missing: {report_path}. Run `phase-1-5-audit` before training."
        )
    data = json.loads(report_path.read_text(encoding="utf-8"))
    status = str(data.get("gate_status", ""))
    if status != "ready_for_supervised_phase_4":
        raise PolicyBlockedError(f"Phase 1.5 gate blocked (gate_status={status!r}, expected 'ready_for_supervised_phase_4').")
    if phase == "phase_5_pretrained_benchmark":
        if not bool(data.get("all_required_policies_approved", False)):
            raise PolicyBlockedError(
                "Phase 1.5 report indicates Phase 5 pretrained-benchmark policies/checkpoints were not all approved."
            )
        if int(data.get("policy_unresolved_count", 1)) != 0:
            raise PolicyBlockedError(
                f"Phase 1.5 report has unresolved policy items ({data.get('policy_unresolved_count')})."
            )
    else:
        p4_approved = data.get("phase_4_policies_approved", data.get("all_required_policies_approved", False))
        p4_unresolved = data.get("phase_4_policy_unresolved_count", data.get("policy_unresolved_count", 1))
        if not bool(p4_approved):
            raise PolicyBlockedError("Phase 1.5 report indicates required Phase 4 policies were not all approved.")
        if int(p4_unresolved) != 0:
            raise PolicyBlockedError(
                f"Phase 1.5 report has unresolved Phase 4 policy items ({p4_unresolved})."
            )
    if not bool(data.get("all_target_folds_have_both_classes", False)):
        raise PolicyBlockedError("Phase 1.5 report shows a target/fold is missing a supervised class.")
    if data.get("support_failures"):
        raise PolicyBlockedError(f"Phase 1.5 report has support failures: {data.get('support_failures')}")

    # Freshness checks: report must match exact current Dataset v1 manifest & policy hashes
    rep_manifest_sha = str(data.get("dataset_manifest_sha256") or "")
    if not rep_manifest_sha or rep_manifest_sha != str(expected_manifest_sha256):
        raise PolicyBlockedError(
            f"Phase 1.5 report is stale (dataset_manifest_sha256={rep_manifest_sha!r} != current {expected_manifest_sha256!r}). Re-run `phase-1-5-audit`."
        )
    rep_pol_hashes = data.get("policy_hashes") or {}
    if not isinstance(rep_pol_hashes, dict) or not rep_pol_hashes:
        raise PolicyBlockedError("Phase 1.5 report missing policy_hashes; re-run `phase-1-5-audit`.")
    for k, expected_sha in policy_hashes.items():
        if rep_pol_hashes.get(k) != expected_sha:
            raise PolicyBlockedError(
                f"Phase 1.5 report is stale for policy '{k}' (stored={rep_pol_hashes.get(k)!r} != current={expected_sha!r})."
            )

    # Binding to grouping overlay provenance (fail-closed whenever overlay is active or expected)
    req_ov_sha = expected_overlay_manifest_sha256 or getattr(cv_policy, "overlay_manifest_sha256", None)
    req_ov_ver = expected_grouping_overlay_version or getattr(cv_policy, "grouping_overlay_version", None)
    if req_ov_sha is not None:
        rep_ov_sha = str(data.get("overlay_manifest_sha256") or "")
        if not rep_ov_sha or rep_ov_sha != str(req_ov_sha):
            raise PolicyBlockedError(
                f"Phase 1.5 report overlay_manifest_sha256 mismatch (stored={rep_ov_sha!r} != expected={req_ov_sha!r}). "
                "Re-run `phase-1-5-audit --overlay-dir ...`."
            )
    if req_ov_ver is not None:
        rep_ov_ver = str(data.get("grouping_overlay_version") or "")
        if not rep_ov_ver or rep_ov_ver != str(req_ov_ver):
            raise PolicyBlockedError(
                f"Phase 1.5 report grouping_overlay_version mismatch (stored={rep_ov_ver!r} != expected={req_ov_ver!r}). "
                "Re-run `phase-1-5-audit --overlay-dir ...`."
            )
    if req_ov_sha is not None or req_ov_ver is not None:
        rep_gcol = str(data.get("group_col") or "")
        rep_fcol = str(data.get("fold_col") or "")
        if rep_gcol != "overlay_group_id" or rep_fcol != "overlay_development_fold":
            raise PolicyBlockedError(
                f"Phase 1.5 report was generated with legacy grouping (group_col={rep_gcol!r}, fold_col={rep_fcol!r}); "
                "overlay v2 requires ('overlay_group_id', 'overlay_development_fold')."
            )

    if req_ov_sha is not None or req_ov_ver is not None:
        if data.get("shortcut_suite_verified") is not True:
            raise PolicyBlockedError("Phase 1.5 requires a complete verified shortcut suite.")
        from biocase_training.shortcuts.baselines import check_xc_fold_support
        from biocase_training.labels.policy import DEFAULT_TARGETS
        from biocase_training.registry.run_registry import get_training_code_fingerprint
        historical = data.get("generation_provenance") is not None
        if historical:
            from biocase_training.registry.historical_evidence import validate_historical_phase
            try:
                validate_historical_phase(data)
            except (ValueError, OSError, KeyError) as exc:
                raise PolicyBlockedError(f"Phase 1.5 historical provenance invalid: {exc}") from exc
        elif data.get("training_code_fingerprint") != get_training_code_fingerprint():
            raise PolicyBlockedError("Phase 1.5 training code fingerprint missing or stale.")
        revision_key = "validation_source_git_commit" if historical else "source_git_commit"
        dirty_key = "validation_source_git_dirty" if historical else "source_git_dirty"
        if not data.get(revision_key) or data.get(revision_key) == "nogit" or data.get(dirty_key) is not False:
            raise PolicyBlockedError("Phase 1.5 requires a recorded clean source checkout.")
        import subprocess
        from pathlib import Path
        try:
            revision = str(data[revision_key])
            if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
                raise ValueError("Invalid source revision")
            subprocess.run(["git", "merge-base", "--is-ancestor", revision, "HEAD"],
                           cwd=Path(__file__).resolve().parents[3], check=True, capture_output=True)
        except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
            raise PolicyBlockedError("Phase 1.5 source revision is unavailable or unrelated.") from exc
        from biocase_training.shortcuts.suite import load_suite
        from biocase_training.registry.run_registry import sha256_file
        suite_path = report_path.parent.parent / "shortcut_baselines" / "within_xc_shortcut_suite.json"
        try:
            if sha256_file(suite_path) != data.get("shortcut_suite_manifest_sha256"):
                raise ValueError("Phase 1.5 shortcut suite manifest hash mismatch")
            load_suite(suite_path, {
                "dataset_release_id": data.get("dataset_release_id"),
                "dataset_manifest_sha256": expected_manifest_sha256,
                "dataset_schema_version": data.get("dataset_schema_version"),
                "policy_versions_and_hashes": policy_hashes,
                "grouping_overlay_version": req_ov_ver,
                "overlay_manifest_sha256": req_ov_sha,
            })
        except (ValueError, OSError, KeyError) as exc:
            raise PolicyBlockedError(f"Phase 1.5 shortcut suite invalid: {exc}") from exc
        p = getattr(cv_policy, "minimum_within_xc_positive_groups_per_target_fold", None)
        n = getattr(cv_policy, "minimum_within_xc_negative_groups_per_target_fold", None)
        if p is None or n is None:
            raise PolicyBlockedError("Missing approved XC support floors.")
        problems = check_xc_fold_support(data.get("within_xc_fold_support") or [], int(p), int(n), DEFAULT_TARGETS)
        if problems:
            raise PolicyBlockedError("XC support check failed: " + "; ".join(problems))

    # Re-enforce approved minimum group & hour thresholds across every target x fold cell
    fold_rows = data.get("per_target_fold_support") or []
    if not fold_rows:
        raise PolicyBlockedError("Phase 1.5 report missing per_target_fold_support rows.")
    min_pg = getattr(cv_policy, "minimum_positive_groups_per_target_fold", None)
    min_ng = getattr(cv_policy, "minimum_negative_groups_per_target_fold", None)
    min_ph = getattr(cv_policy, "minimum_positive_hours_per_target_fold", None)
    min_nh = getattr(cv_policy, "minimum_negative_hours_per_target_fold", None)
    fails: list[str] = []
    for r in fold_rows:
        lbl = f"{r.get('target_id')} fold {r.get('development_fold')}"
        if min_pg is not None and int(r.get("pos_groups", 0)) < int(min_pg):
            fails.append(f"{lbl}: pos_groups={r.get('pos_groups')}<{min_pg}")
        if min_ng is not None and int(r.get("clean_neg_groups", 0)) < int(min_ng):
            fails.append(f"{lbl}: clean_neg_groups={r.get('clean_neg_groups')}<{min_ng}")
        if min_ph is not None and float(r.get("pos_hours", 0.0)) < float(min_ph):
            fails.append(f"{lbl}: pos_hours={r.get('pos_hours')}<{min_ph}")
        if min_nh is not None and float(r.get("clean_neg_hours", 0.0)) < float(min_nh):
            fails.append(f"{lbl}: clean_neg_hours={r.get('clean_neg_hours')}<{min_nh}")
    if fails:
        raise PolicyBlockedError("Phase 1.5 minimum fold support check failed: " + "; ".join(fails))
    return data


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
    best_state_dict: dict[str, Any] | None = None,
    best_epoch: int | None = None,
) -> tuple[Path, str]:
    """Atomically write latest training checkpoint AND separate best_model.pt with SHA-256 sidecar."""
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
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "rng_numpy": np.random.get_state(),
        "rng_python": random.getstate(),
        "metadata": metadata,
    }
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, ckpt_path)
    digest = sha256_file(ckpt_path)

    best_file: str | None = None
    best_sha: str | None = None
    if best_state_dict is not None:
        best_p = ckpt_dir / "best_model.pt"
        best_tmp = ckpt_dir / "best_model.pt.tmp"
        torch.save(
            {
                "run_id": run_id,
                "best_epoch": int(best_epoch if best_epoch is not None else epoch),
                "model_state_dict": best_state_dict,
                "metadata": metadata,
            },
            str(best_tmp),
        )
        os.replace(best_tmp, best_p)
        best_file = best_p.name
        best_sha = sha256_file(best_p)

    sidecar: dict[str, Any] = {
        "run_id": run_id,
        "epoch": int(epoch),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": digest,
        "best_model_file": best_file,
        "best_model_sha256": best_sha,
        "best_epoch": int(best_epoch) if best_epoch is not None else None,
        "metadata": metadata,
    }
    atomic_write_json(ckpt_dir / "latest.json", sidecar)
    return ckpt_path, digest


def load_torch_checkpoint(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    expected_code_fingerprint: str | None = None,
    expected_data_hash: str | None = None,
    expected_resume_hash: str | None = None,
    expected_dataset_manifest_sha256: str | None = None,
    scheduler: Any | None = None,
) -> dict[str, Any]:
    """Verify integrity & provenance hashes before resuming latest checkpoint and restoring best_model.pt."""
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
    if expected_resume_hash and meta.get("resume_config_hash") != expected_resume_hash:
        raise AssertionError("Checkpoint resume_config_hash mismatch (preprocessing/policy/hyperparams changed); refusing unsafe resume.")
    if expected_dataset_manifest_sha256 and meta.get("dataset_manifest_sha256") != expected_dataset_manifest_sha256:
        raise AssertionError("Checkpoint dataset_manifest_sha256 mismatch; refusing unsafe resume.")

    payload = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if payload.get("rng_torch") is not None:
        torch.set_rng_state(payload["rng_torch"])
    if payload.get("rng_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["rng_cuda"])
    if payload.get("rng_numpy") is not None:
        np.random.set_state(payload["rng_numpy"])
    if payload.get("rng_python") is not None:
        random.setstate(payload["rng_python"])

    best_state_dict = None
    best_epoch = latest.get("best_epoch")
    best_file = latest.get("best_model_file")
    best_sha = latest.get("best_model_sha256")
    if best_file:
        best_p = ckpt_dir / str(best_file)
        if not best_p.exists():
            raise FileNotFoundError(f"Best model checkpoint missing: {best_p}")
        if best_sha and sha256_file(best_p) != str(best_sha):
            raise AssertionError(f"Best model checkpoint SHA-256 mismatch for {best_p}")
        best_payload = torch.load(str(best_p), map_location="cpu", weights_only=False)
        best_state_dict = best_payload["model_state_dict"]
        best_epoch = int(best_payload.get("best_epoch", best_epoch if best_epoch is not None else payload["epoch"]))

    return {
        "run_id": payload["run_id"],
        "epoch": int(payload["epoch"]),
        "sampler_state": payload.get("sampler_state", {}),
        "metadata": payload.get("metadata", {}),
        "checkpoint_sha256": actual_sha,
        "best_state_dict": best_state_dict,
        "best_epoch": best_epoch,
        "best_model_sha256": best_sha,
    }


def require_gate_or_raise(
    policy_dir: Path,
    command_name: str,
    expected_release_id: str | None = None,
    expected_schema_version: str | None = None,
    *,
    phase: str = "all",
    require_pretrained_checkpoint: bool | None = None,
) -> dict[str, str]:
    try:
        return verify_all_training_gates(
            policy_dir,
            expected_release_id=expected_release_id,
            expected_schema_version=expected_schema_version,
            phase=phase,
            require_pretrained_checkpoint=require_pretrained_checkpoint,
        )
    except PolicyBlockedError as exc:
        raise PolicyBlockedError(f"Command '{command_name}' blocked by fail-closed policy gate: {exc}") from exc
