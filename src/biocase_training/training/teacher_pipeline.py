"""Phases 6, 7 & 8: Research teacher selection, OOF prediction generation/audit, and direct vs distilled student."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from biocase_training.distillation.oof_align import (
    OOFLeakageError,
    _is_valid_sha256_hex,
    align_teacher_to_student_windows,
    audit_nested_oof_teacher_predictions,
    audit_oof_teacher_predictions,
    derive_expected_fit_groups_by_fold,
    derive_expected_nested_fold_sets,
)
from biocase_training.evaluation.metrics import (
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
)
from biocase_training.labels.policy import (
    DEFAULT_TARGETS,
    SelectionPolicy,
    ShortcutPolicy,
)
from biocase_training.registry.run_registry import (
    atomic_write_json,
    atomic_write_text,
    sha256_file,
    sha256_json,
    validate_dataset_provenance,
)
from biocase_training.training.mil_runner import (
    BagTensorSample,
    MILTrainConfig,
    run_mil_cross_validation,
    run_multi_seed_mil_cv,
    train_single_fold_mil,
)


def compute_oof_fold_rows_sha256(oof_df: pd.DataFrame) -> str:
    """Compute canonical content SHA-256 over OOF prediction rows for checkpoint-to-OOF binding."""
    required = ["instance_id", "target_id", "split_group_id", "development_fold", "split_role", "y", "prob"]
    missing = [c for c in required if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF rows missing required columns for canonical hash: {missing}")
    norm = oof_df[required].copy()
    extra = [c for c in ("source_cohort", "overlay_group_id", "overlay_development_fold") if c in oof_df]
    if extra:
        norm = pd.concat([norm, oof_df[extra]], axis=1)
    norm["instance_id"] = norm["instance_id"].astype(str)
    norm["target_id"] = norm["target_id"].astype(str)
    norm["split_group_id"] = norm["split_group_id"].astype(str)
    norm["development_fold"] = pd.to_numeric(norm["development_fold"], errors="raise").astype(int)
    norm["split_role"] = norm["split_role"].astype(str)
    norm["y"] = pd.to_numeric(norm["y"], errors="raise").astype(int)
    norm["prob"] = pd.to_numeric(norm["prob"], errors="raise").astype(float)
    records = [
        {
            "instance_id": str(r.instance_id),
            "target_id": str(r.target_id),
            "split_group_id": str(r.split_group_id),
            "development_fold": int(r.development_fold),
            "split_role": str(r.split_role),
            "y": int(r.y),
            "prob": round(float(r.prob), 8),
        }
        for r in norm.sort_values(["instance_id", "target_id"]).itertuples(index=False)
    ]
    if extra:
        for record, row in zip(records, norm.sort_values(["instance_id", "target_id"]).itertuples(index=False)):
            for col in extra:
                record[col] = str(getattr(row, col))
    return sha256_json(records)


def _verify_single_seed_fold_oof_bindings(
    oof_df: pd.DataFrame,
    fold_oof_bindings: Any,
    checkpoint_hashes: dict[str, str],
    expected_folds: list[int],
    *,
    context: str,
) -> list[str]:
    """Validate that every fold's OOF rows are cryptographically bound to a verified fold checkpoint."""
    reasons: list[str] = []
    if not isinstance(fold_oof_bindings, dict) or not fold_oof_bindings:
        return [f"{context}:missing_fold_oof_bindings"]
    expected_fold_keys = {f"fold_{int(f)}" for f in expected_folds}
    if set(fold_oof_bindings.keys()) != expected_fold_keys:
        return [f"{context}:incomplete_or_unexpected_fold_oof_bindings"]
    if set(checkpoint_hashes.keys()) != expected_fold_keys:
        return [f"{context}:checkpoint_keys_do_not_match_expected_folds"]
    for fold in expected_folds:
        fk = f"fold_{int(fold)}"
        binding = fold_oof_bindings.get(fk)
        if not isinstance(binding, dict):
            reasons.append(f"{context}:invalid_fold_oof_binding:{fk}")
            continue
        bound_ckpt_sha = str(binding.get("checkpoint_sha256") or "")
        expected_ckpt_sha = str(checkpoint_hashes.get(fk) or "")
        if not _is_valid_sha256_hex(bound_ckpt_sha) or bound_ckpt_sha != expected_ckpt_sha:
            reasons.append(f"{context}:fold_oof_checkpoint_sha_mismatch:{fk}")
            continue
        fold_df = oof_df[pd.to_numeric(oof_df["development_fold"], errors="coerce") == int(fold)]
        if fold_df.empty:
            reasons.append(f"{context}:fold_oof_empty:{fk}")
            continue
        try:
            actual_rows_sha = compute_oof_fold_rows_sha256(fold_df)
        except Exception:
            reasons.append(f"{context}:fold_oof_rows_unhashable:{fk}")
            continue
        if str(binding.get("oof_rows_sha256") or "") != actual_rows_sha:
            reasons.append(f"{context}:fold_oof_rows_sha_mismatch:{fk}")
        if int(binding.get("row_count", -1)) != len(fold_df):
            reasons.append(f"{context}:fold_oof_row_count_mismatch:{fk}")
        if binding.get("fold") is not None and int(binding["fold"]) != int(fold):
            reasons.append(f"{context}:fold_oof_fold_mismatch:{fk}")
    return reasons


def select_research_teacher(
    candidates: list[dict[str, Any]],
    selection_policy: SelectionPolicy,
    output_dir: Path,
    dataset_release_id: str | None = None,
    dataset_manifest_sha256: str | None = None,
    dataset_schema_version: str | None = None,
    selection_policy_sha256: str | None = None,
    candidate_sources: list[dict[str, str]] | None = None,
    shortcut_policy: ShortcutPolicy | None = None,
    expected_grouping_overlay_version: str | None = None,
    expected_overlay_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Select the research teacher using strictly pre-registered development-only rules (Phase 6).

    If no candidate passes the shortcut gate and support criteria, reports `no_qualified_teacher`
    rather than weakening criteria post-hoc.
    """
    if any(v is not None for v in (dataset_release_id, dataset_manifest_sha256, dataset_schema_version)):
        rel_id, rel_sha, rel_schema = validate_dataset_provenance(
            dataset_release_id,
            dataset_manifest_sha256,
            dataset_schema_version,
            context="select_research_teacher",
        )
        for c in candidates:
            c_name = str(c.get("experiment_id") or c.get("model_name") or "unknown")
            c_rel, c_sha, c_sch = validate_dataset_provenance(
                c.get("dataset_release_id"),
                c.get("dataset_manifest_sha256"),
                c.get("dataset_schema_version"),
                context=f"Candidate '{c_name}'",
            )
            if c_rel != rel_id or c_sha != rel_sha or c_sch != rel_schema:
                raise ValueError(
                    f"Candidate '{c_name}' Dataset v1 provenance mismatch: "
                    f"candidate=({c_rel}, {c_sha}, {c_sch}) != release=({rel_id}, {rel_sha}, {rel_schema})."
                )
        dataset_release_id, dataset_manifest_sha256, dataset_schema_version = rel_id, rel_sha, rel_schema

    output_dir.mkdir(parents=True, exist_ok=True)
    margin = selection_policy.shortcut_gate.practical_delta_macro_ap
    req_ci = bool(selection_policy.shortcut_gate.require_paired_ci_lower_bound_above_margin)
    min_seeds = int(selection_policy.finalist_seeds or 1)

    evaluations: list[dict[str, Any]] = []
    qualified: list[dict[str, Any]] = []

    use_xc_primary = str(selection_policy.primary_metric) == "within_xc_macro_average_precision"
    for c in candidates:
        name = str(c.get("experiment_id", "unknown"))
        pooled_macro_ap = c.get("macro_average_precision")
        xc_headline = c.get("primary_within_xc_headline") if isinstance(c.get("primary_within_xc_headline"), dict) else {}
        xc_macro_ap = c.get("within_xc_macro_average_precision")
        if xc_macro_ap is None and xc_headline.get("primary_xc_macro_ap") is not None:
            xc_macro_ap = xc_headline.get("primary_xc_macro_ap")
        macro_ap = xc_macro_ap if use_xc_primary else pooled_macro_ap
        n_seeds = int(c.get("n_seeds", 1))
        within_for_gate = c.get("within_cohort_shortcut_comparison")
        from biocase_training.shortcuts.suite import SUITE_ID, SPECS
        suite_required = selection_policy.shortcut_gate.baseline == SUITE_ID
        if suite_required:
            components = within_for_gate.get("components", {}) if isinstance(within_for_gate, dict) else {}
            valid = set(components) == set(SPECS) and within_for_gate.get("baseline_id") == SUITE_ID
            checks = [evaluate_shortcut_gate(v.get("paired_comparison", {}), margin, True)
                      for v in components.values()] if valid else []
            gate = {"passed": bool(checks) and all(v["passed"] for v in checks),
                    "status": "passed" if checks and all(v["passed"] for v in checks) else "blocked_or_inconclusive"}
        else:
            paired = (within_for_gate.get("paired_comparison", {})
                      if use_xc_primary and isinstance(within_for_gate, dict)
                      else c.get("shortcut_comparison", {}))
            gate = evaluate_shortcut_gate(paired, practical_delta_macro_ap=margin,
                                          require_ci_lower_above_margin=req_ci)
        reasons: list[str] = []
        if macro_ap is None:
            reasons.append(
                "missing_within_xc_macro_average_precision" if use_xc_primary else "missing_macro_average_precision"
            )
        if not gate.get("passed", False):
            reasons.append(f"shortcut_gate:{gate.get('status')}")
        if n_seeds < min_seeds:
            reasons.append(f"insufficient_seeds:{n_seeds}<{min_seeds}")
        elif n_seeds > 1:
            seed_sums = c.get("seed_summaries")
            if not isinstance(seed_sums, list) or len(seed_sums) != n_seeds:
                reasons.append("unverified_multi_seed_count_missing_seed_summaries")
        if bool(c.get("has_locked_test_leakage", False)):
            reasons.append("locked_test_leakage_detected")
        if expected_grouping_overlay_version is not None and str(c.get("grouping_overlay_version") or "") != str(expected_grouping_overlay_version):
            reasons.append("grouping_overlay_version_mismatch")
        if expected_overlay_manifest_sha256 is not None and str(c.get("overlay_manifest_sha256") or "") != str(expected_overlay_manifest_sha256):
            reasons.append("overlay_manifest_sha256_mismatch")
        architecture = str(c.get("architecture") or "")
        model_family = str(c.get("model_family") or "")
        model_config = c.get("model_config")
        checkpoint_hashes = c.get("checkpoint_hashes")
        if not architecture or not model_family or not isinstance(model_config, dict) or not model_config:
            reasons.append("missing_verifiable_model_architecture_or_config")
        checkpoint_artifacts = c.get("checkpoint_artifacts")
        if (
            not isinstance(checkpoint_hashes, dict)
            or not checkpoint_hashes
            or any(
                len(str(digest)) != 64 or any(ch not in "0123456789abcdef" for ch in str(digest).lower())
                for digest in checkpoint_hashes.values()
            )
        ):
            reasons.append("missing_verifiable_checkpoint_hashes")
        if not isinstance(checkpoint_artifacts, dict) or set(checkpoint_artifacts) != set(
            checkpoint_hashes if isinstance(checkpoint_hashes, dict) else {}
        ):
            reasons.append("missing_checkpoint_artifact_bindings")
        else:
            for artifact_key, artifact in checkpoint_artifacts.items():
                if not isinstance(artifact, dict) or not artifact.get("path"):
                    reasons.append(f"invalid_checkpoint_artifact_binding:{artifact_key}")
                    continue
                artifact_path = Path(str(artifact["path"]))
                expected_hash = str(checkpoint_hashes[artifact_key])
                if not artifact_path.is_file():
                    reasons.append(f"checkpoint_artifact_missing:{artifact_key}")
                elif sha256_file(artifact_path) != expected_hash or str(artifact.get("sha256")) != expected_hash:
                    reasons.append(f"checkpoint_artifact_hash_mismatch:{artifact_key}")
                elif dataset_release_id is not None:
                    try:
                        import torch

                        ck_payload = torch.load(str(artifact_path), map_location="cpu", weights_only=False)
                        ck_meta = ck_payload.get("metadata") if isinstance(ck_payload, dict) else None
                        if not isinstance(ck_meta, dict) or not isinstance(ck_payload.get("model_state_dict"), dict):
                            reasons.append(f"checkpoint_missing_metadata_or_state:{artifact_key}")
                        else:
                            if (
                                ck_meta.get("dataset_release_id") != dataset_release_id
                                or ck_meta.get("dataset_manifest_sha256") != dataset_manifest_sha256
                                or ck_meta.get("dataset_schema_version") != dataset_schema_version
                                or ck_meta.get("model_family") != model_family
                                or ck_meta.get("model_architecture", ck_meta.get("model_family")) != architecture
                                or ck_meta.get("model_config") != model_config
                                or ck_meta.get("preprocessing_config") != c.get("preprocessing_config")
                                or ck_meta.get("outer_val_used_for_selection") is not False
                                or (
                                    expected_overlay_manifest_sha256 is not None
                                    and ck_meta.get("overlay_manifest_sha256") != expected_overlay_manifest_sha256
                                )
                                or (
                                    expected_grouping_overlay_version is not None
                                    and ck_meta.get("grouping_overlay_version") != expected_grouping_overlay_version
                                )
                            ):
                                reasons.append(f"checkpoint_provenance_mismatch:{artifact_key}")
                    except Exception:
                        reasons.append(f"checkpoint_unreadable:{artifact_key}")

        # Verify candidate OOF predictions are bound to verified fold checkpoints when provenance/OOF is provided
        require_oof_binding = dataset_release_id is not None
        oof_path_raw = c.get("oof_predictions_path")
        oof_sha_raw = c.get("oof_predictions_sha256")
        fold_oof_bindings = c.get("fold_oof_bindings")
        if require_oof_binding or oof_path_raw is not None or oof_sha_raw is not None or fold_oof_bindings is not None:
            if not oof_path_raw or not _is_valid_sha256_hex(oof_sha_raw):
                reasons.append("missing_verifiable_oof_predictions_binding")
            else:
                oof_p = Path(str(oof_path_raw))
                if not oof_p.is_file() or sha256_file(oof_p) != str(oof_sha_raw):
                    reasons.append("oof_predictions_missing_or_hash_mismatch")
                elif isinstance(checkpoint_hashes, dict):
                    try:
                        c_oof_df = pd.read_parquet(oof_p)
                        c_folds = sorted(int(f) for f in c.get("folds", []))
                        if not c_folds:
                            reasons.append("missing_candidate_folds_for_oof_binding")
                        elif n_seeds == 1:
                            reasons.extend(
                                _verify_single_seed_fold_oof_bindings(
                                    c_oof_df,
                                    fold_oof_bindings,
                                    {str(k): str(v) for k, v in checkpoint_hashes.items()},
                                    c_folds,
                                    context="oof_binding",
                                )
                            )
                        else:
                            seed_sums = c.get("seed_summaries")
                            if not isinstance(seed_sums, list) or len(seed_sums) != n_seeds:
                                reasons.append("unverified_multi_seed_count_missing_seed_summaries")
                            else:
                                seen_ck_keys: set[str] = set()
                                for s_sum in seed_sums:
                                    if not isinstance(s_sum, dict) or s_sum.get("seed") is None:
                                        reasons.append("invalid_seed_summary_entry")
                                        continue
                                    s_val = int(s_sum["seed"])
                                    s_oof_p_raw = s_sum.get("oof_predictions_path")
                                    s_oof_sha = str(s_sum.get("oof_predictions_sha256") or "")
                                    if not s_oof_p_raw or not _is_valid_sha256_hex(s_oof_sha):
                                        reasons.append(f"seed_oof_binding_missing:{s_val}")
                                        continue
                                    s_oof_p = Path(str(s_oof_p_raw))
                                    if not s_oof_p.is_file() or sha256_file(s_oof_p) != s_oof_sha:
                                        reasons.append(f"seed_oof_hash_mismatch:{s_val}")
                                        continue
                                    s_ck_map: dict[str, str] = {}
                                    for fold in c_folds:
                                        cand_k = f"seed_{s_val}_fold_{fold}"
                                        if cand_k not in checkpoint_hashes:
                                            reasons.append(f"seed_checkpoint_missing:{cand_k}")
                                        else:
                                            s_ck_map[f"fold_{fold}"] = str(checkpoint_hashes[cand_k])
                                            seen_ck_keys.add(cand_k)
                                    if len(s_ck_map) == len(c_folds):
                                        reasons.extend(
                                            _verify_single_seed_fold_oof_bindings(
                                                pd.read_parquet(s_oof_p),
                                                s_sum.get("fold_oof_bindings"),
                                                s_ck_map,
                                                c_folds,
                                                context=f"seed_{s_val}",
                                            )
                                        )
                                if seen_ck_keys != set(checkpoint_hashes.keys()):
                                    reasons.append("unexpected_or_unbound_multi_seed_checkpoints")
                    except Exception:
                        reasons.append("oof_predictions_unreadable_for_binding")
        if bool(c.get("oof_checkpoint_inference_verified") is False):
            reasons.append("oof_checkpoint_inference_mismatch")

        support = c.get("support_summary")
        if not isinstance(support, dict):
            reasons.append("missing_candidate_support_summary")
        else:
            fold_rows = support.get("per_target_per_fold")
            cohort_rows = support.get("per_target_per_cohort")
            expected_targets = set(DEFAULT_TARGETS)
            folds = {int(f) for f in c.get("folds", [])}
            actual_fold_pairs: set[tuple[str, int]] = set()
            if isinstance(fold_rows, list):
                for row in fold_rows:
                    pair = (str(row.get("target_id")), int(row.get("development_fold", -1)))
                    actual_fold_pairs.add(pair)
                    if int(row.get("positive_groups", 0)) < int(selection_policy.minimum_support.per_target_per_fold_positive_groups or 0):
                        reasons.append(f"insufficient_positive_groups:{pair[0]}:fold_{pair[1]}")
                    if int(row.get("negative_groups", 0)) < int(selection_policy.minimum_support.per_target_per_fold_negative_groups or 0):
                        reasons.append(f"insufficient_negative_groups:{pair[0]}:fold_{pair[1]}")
            if not folds or actual_fold_pairs != {(t, f) for t in expected_targets for f in folds}:
                reasons.append("incomplete_target_fold_support_coverage")
            if isinstance(cohort_rows, list):
                cohort_min = int(selection_policy.minimum_support.per_target_per_cohort_both_classes or 0)
                seen_cohort_pairs: set[tuple[str, str]] = set()
                for row in cohort_rows:
                    tid, cohort = str(row.get("target_id")), str(row.get("source_cohort"))
                    seen_cohort_pairs.add((tid, cohort))
                    pg = int(row.get("positive_groups", 0))
                    ng = int(row.get("negative_groups", 0))
                    if min(pg, ng) < cohort_min:
                        reasons.append(f"insufficient_cohort_support:{tid}:{cohort}")
                if not seen_cohort_pairs or any(not any(t == target for t, _ in seen_cohort_pairs) for target in expected_targets):
                    reasons.append("incomplete_target_cohort_support_coverage")
            else:
                reasons.append("missing_target_cohort_support")

        within_passed = False
        within = c.get("within_cohort_shortcut_comparison")
        if suite_required:
            within_passed = bool(gate["passed"])
        elif isinstance(within, dict) and isinstance(within.get("paired_comparison"), dict):
            recomputed_within_gate = evaluate_shortcut_gate(
                within["paired_comparison"],
                practical_delta_macro_ap=margin,
                require_ci_lower_above_margin=req_ci,
            )
            within_passed = bool(recomputed_within_gate.get("passed", False))
            if within.get("passed") is not None and bool(within.get("passed")) != within_passed:
                reasons.append("within_cohort_shortcut_passed_flag_mismatch")
        elif isinstance(within, dict) and within.get("status") == "ok" and bool(within.get("passed", False)):
            if shortcut_policy is not None and shortcut_policy.require_within_cohort_check:
                reasons.append("within_cohort_shortcut_missing_verifiable_paired_comparison")
                within_passed = False
            else:
                within_passed = True

        if shortcut_policy is not None and shortcut_policy.require_within_cohort_check:
            if not isinstance(within, dict) or (not suite_required and within.get("status") != "ok") or not within_passed:
                reasons.append("within_cohort_shortcut_check_missing_or_failed")

        outcome_set = set()
        if not gate.get("passed", False):
            outcome_set.add("shortcut_gate_failed")
        if shortcut_policy is not None:
            if shortcut_policy.require_within_cohort_check and (
                not isinstance(within, dict) or (not suite_required and within.get("status") != "ok") or not within_passed
            ):
                outcome_set.add("within_cohort_shortcut_failed")
            if any(reason.startswith("insufficient_cohort_support:") for reason in reasons):
                outcome_set.add("insufficient_cohort_support")
        if outcome_set & set(shortcut_policy.disqualifying_outcomes if shortcut_policy else []):
            reasons.append("policy_disqualifying_outcome:" + ",".join(sorted(outcome_set & set(shortcut_policy.disqualifying_outcomes))))

        is_ok = len(reasons) == 0
        rec = {
            "experiment_id": name,
            "model_family": str(c.get("model_family", "")),
            "architecture": architecture,
            "model_config": model_config if isinstance(model_config, dict) else {},
            "model_config_sha256": sha256_json(model_config) if isinstance(model_config, dict) else None,
            "oof_predictions_path": c.get("oof_predictions_path"),
            "oof_predictions_sha256": c.get("oof_predictions_sha256"),
            "fold_oof_bindings": c.get("fold_oof_bindings"),
            "oof_checkpoint_inference_verified": c.get("oof_checkpoint_inference_verified"),
            "checkpoint_hashes": checkpoint_hashes if isinstance(checkpoint_hashes, dict) else {},
            "checkpoint_identity_sha256": sha256_json(checkpoint_hashes) if isinstance(checkpoint_hashes, dict) else None,
            "checkpoint_artifacts": checkpoint_artifacts if isinstance(checkpoint_artifacts, dict) else {},
            "preprocessing_config": c.get("preprocessing_config"),
            "training_hyperparameters": c.get("training_hyperparameters"),
            "policy_versions_and_hashes": c.get("policy_versions_and_hashes"),
            "split_fold_protocol": c.get("split_fold_protocol"),
            "augmentation_config": c.get("augmentation_config"),
            "support_summary": support if isinstance(support, dict) else {},
            "within_cohort_shortcut_comparison": c.get("within_cohort_shortcut_comparison"),
            "primary_metric_name": str(selection_policy.primary_metric),
            "macro_average_precision": macro_ap,
            "within_xc_macro_average_precision": xc_macro_ap,
            "pooled_macro_average_precision": pooled_macro_ap,
            "pooled_is_headline_metric": False,
            "cross_source_rwandan_recall": xc_headline.get("rw_recall_by_target"),
            "cross_source_esc50_fpr": xc_headline.get("esc50_fpr_by_target"),
            "cross_source_esc50_fp_per_hour": xc_headline.get("esc50_fp_per_hour_by_target"),
            "grouping_overlay_version": c.get("grouping_overlay_version"),
            "overlay_manifest_sha256": c.get("overlay_manifest_sha256"),
            "n_seeds": n_seeds,
            "model_size_params": int(c.get("model_size_params", 0)),
            "shortcut_gate": gate,
            "qualified": is_ok,
            "disqualification_reasons": reasons,
        }
        evaluations.append(rec)
        if is_ok:
            qualified.append(rec)

    def _tie_values(record: dict[str, Any]) -> tuple[Any, ...]:
        values: list[Any] = []
        for rule in selection_policy.tie_breaking_rules:
            if rule == "smaller_model":
                values.append(int(record["model_size_params"]))
            elif rule == "lexicographic_experiment_id":
                values.append(str(record["experiment_id"]))
        return tuple(values)

    qualified.sort(key=lambda r: (-(float(r["macro_average_precision"] or 0.0)), *_tie_values(r)))
    selected = qualified[0] if qualified else None

    result = {
        "status": "teacher_selected" if selected else "no_qualified_teacher",
        "selected_teacher": selected,
        "dataset_release_id": dataset_release_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_schema_version": dataset_schema_version,
        "grouping_overlay_version": expected_grouping_overlay_version or (selected.get("grouping_overlay_version") if selected else None),
        "overlay_manifest_sha256": expected_overlay_manifest_sha256 or (selected.get("overlay_manifest_sha256") if selected else None),
        "selection_policy_sha256": selection_policy_sha256,
        "candidate_sources": list(candidate_sources) if candidate_sources else [],
        "selection_criteria": {
            "primary_metric": selection_policy.primary_metric,
            "threshold_source": getattr(selection_policy, "threshold_source", None),
            "pooled_is_headline_metric": False,
            "practical_delta_macro_ap": margin,
            "require_paired_ci_lower_above_margin": req_ci,
            "finalist_seeds_required": min_seeds,
        },
        "candidates": evaluations,
        "locked_test_accessed": False,
    }
    atomic_write_json(output_dir / "teacher_freeze.json", result)

    lines = [
        "# BioCASE Phase 6 — Research Teacher Selection Report",
        "",
        f"- **Status:** `{result['status']}`",
        f"- **Selected Teacher:** `{selected['experiment_id'] if selected else 'NONE'}`",
        f"- **Dataset Release:** `{dataset_release_id or 'unspecified'}` (`schema={dataset_schema_version or 'unspecified'}`, `manifest_sha256={dataset_manifest_sha256 or 'unspecified'}`)",
        f"- **Shortcut Margin Required:** `{margin}` (`require_ci_lower_above_margin={req_ci}`)",
        f"- **Finalist Seeds Required:** `{min_seeds}`",
        f"- **Locked Test Accessed:** `False`",
        "",
        "| Candidate | Macro-AP | Seeds | Shortcut Gate | Qualified | Disqualification |",
        "|---|---:|---:|---|---|---|",
    ]
    for e in evaluations:
        lines.append(
            f"| `{e['experiment_id']}` | `{e['macro_average_precision']}` | {e['n_seeds']} | "
            f"`{e['shortcut_gate'].get('status')}` | `{e['qualified']}` | {', '.join(e['disqualification_reasons']) or '-'} |"
        )
    atomic_write_text(output_dir / "teacher_selection_report.md", "\n".join(lines) + "\n")
    return result


def package_and_audit_oof_teacher_predictions(
    oof_window_df: pd.DataFrame,
    split_assignments_df: pd.DataFrame,
    fit_groups_by_fold: dict[int, set[str]],
    teacher_checkpoint_sha256: str,
    fitted_head_sha256: str | None,
    output_dir: Path,
    is_zero_shot_native: bool = False,
    dataset_manifest_sha256: str | None = None,
    dataset_release_id: str | None = None,
    dataset_schema_version: str | None = None,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
    grouping_overlay_version: str | None = None,
    overlay_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Attach provenance hashes, audit OOF teacher separation, and persist checksummed targets (Phase 7)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = oof_window_df.copy()
    df["teacher_checkpoint_sha256"] = str(teacher_checkpoint_sha256)
    if not is_zero_shot_native:
        df["fitted_head_sha256"] = str(fitted_head_sha256 or "")
    df["is_zero_shot_native"] = bool(is_zero_shot_native)

    audit = audit_oof_teacher_predictions(
        df,
        split_assignments_df,
        teacher_fit_groups_by_fold=fit_groups_by_fold,
        is_zero_shot_native=is_zero_shot_native,
        group_key=group_key,
    )
    out_p = output_dir / "oof_teacher_predictions.parquet"
    df.to_parquet(out_p, index=False)
    res = {
        **audit,
        "oof_teacher_path": str(out_p),
        "oof_teacher_sha256": sha256_file(out_p),
        "dataset_release_id": str(dataset_release_id) if dataset_release_id else None,
        "dataset_manifest_sha256": str(dataset_manifest_sha256) if dataset_manifest_sha256 else None,
        "dataset_schema_version": str(dataset_schema_version) if dataset_schema_version else None,
        "group_key": group_key,
        "fold_col": fold_col,
        "grouping_overlay_version": grouping_overlay_version,
        "overlay_manifest_sha256": overlay_manifest_sha256,
        "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
        "fitted_head_sha256": str(fitted_head_sha256) if not is_zero_shot_native else None,
        "fit_groups_source": "external_supplied_verified_against_split_assignments",
    }
    atomic_write_json(output_dir / "oof_teacher_audit.json", res)
    return res


def generate_fitted_teacher_oof_from_folds(
    samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    fold_checkpoints_dir: Path,
    teacher_checkpoint_sha256: str,
    split_assignments_df: pd.DataFrame,
    output_dir: Path,
    fit_groups_by_fold: dict[int, set[str]] | None = None,
    dataset_manifest_sha256: str | None = None,
    dataset_release_id: str | None = None,
    dataset_schema_version: str | None = None,
    target_ids: tuple[str, ...] = DEFAULT_TARGETS,
    batch_size: int = 8,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
    grouping_overlay_version: str | None = None,
    overlay_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Generate genuine OOF window predictions directly from each fold's verified best_model.pt (Phase 7).

    - Derives expected training/held-out groups directly from frozen `split_assignments_df` folds
      (using `group_key` and `fold_col`, e.g. `overlay_group_id` / `overlay_development_fold`).
    - Verifies each fold's `best_model.pt` SHA-256 AND compares the checkpoint's recorded
      `train_split_groups` / `val_split_groups` / `held_out_fold` metadata against the frozen folds.
    - Cross-checks optional `fit_groups_by_fold` if supplied and rejects any mismatch.
    - Runs inference STRICTLY on held-out fold validation bags with exact Dataset v1 window IDs/timestamps.
    """
    import json
    import torch

    from biocase_training.evaluation.metrics import assert_locked_test_excluded
    from biocase_training.training.mil_runner import _predict_bags, _sample_fold, _sample_group_id

    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in samples]), "generate_fitted_teacher_oof_from_folds")

    expected_fit_by_fold, expected_val_by_fold = derive_expected_fit_groups_by_fold(
        split_assignments_df, group_key=group_key, fold_col=fold_col
    )
    folds = sorted({_sample_fold(b, fold_col) for b in samples if _sample_fold(b, fold_col) >= 0})
    all_rows: list[dict[str, Any]] = []
    head_shas_by_fold: dict[str, str] = {}
    verified_fit_groups: dict[int, set[str]] = {}

    for f in folds:
        if f not in expected_fit_by_fold or f not in expected_val_by_fold:
            raise OOFLeakageError(f"Fold {f} not present in frozen split_assignments_df.")
        ckpt_dir = fold_checkpoints_dir / f"fold_{f}" / "checkpoints"
        latest_p = ckpt_dir / "latest.json"
        if not latest_p.exists():
            raise FileNotFoundError(f"Missing fold {f} checkpoint metadata: {latest_p}")
        latest = json.loads(latest_p.read_text(encoding="utf-8"))
        best_file = latest.get("best_model_file")
        best_sha = latest.get("best_model_sha256")
        if not best_file or not best_sha:
            raise AssertionError(f"Fold {f} latest.json missing best_model_file/best_model_sha256.")
        best_p = ckpt_dir / str(best_file)
        actual_sha = sha256_file(best_p)
        if actual_sha != str(best_sha):
            raise AssertionError(f"Fold {f} best_model.pt SHA-256 mismatch: expected={best_sha}, actual={actual_sha}")
        head_shas_by_fold[str(f)] = actual_sha

        payload = torch.load(str(best_p), map_location="cpu", weights_only=False)
        ck_meta = payload.get("metadata") or {}
        if ck_meta.get("held_out_fold") is None or int(ck_meta["held_out_fold"]) != int(f):
            raise OOFLeakageError(
                f"Fold {f} checkpoint metadata held_out_fold mismatch: got {ck_meta.get('held_out_fold')!r}."
            )
        if ck_meta.get("outer_val_used_for_selection") is not False:
            raise OOFLeakageError(
                f"Fold {f} checkpoint did not certify outer_val_used_for_selection=False "
                f"(got {ck_meta.get('outer_val_used_for_selection')!r}). Outer held-out fold labels "
                "must never influence checkpoint selection or early stopping."
            )
        if "train_split_groups" not in ck_meta or not ck_meta["train_split_groups"]:
            raise OOFLeakageError(
                f"Fold {f} checkpoint metadata missing 'train_split_groups'; cannot verify OOF separation."
            )
        ck_fit_groups = {str(g) for g in ck_meta["train_split_groups"]}
        held_out_overlap = ck_fit_groups & expected_val_by_fold[f]
        if held_out_overlap:
            raise OOFLeakageError(
                f"Fold {f} checkpoint train_split_groups leaks {len(held_out_overlap)} held-out group(s): "
                f"{sorted(held_out_overlap)[:5]}"
            )
        unexpected_groups = ck_fit_groups - expected_fit_by_fold[f]
        if unexpected_groups:
            raise OOFLeakageError(
                f"Fold {f} checkpoint train_split_groups contains {len(unexpected_groups)} unexpected/forbidden "
                f"group(s) outside frozen fold fit set: {sorted(unexpected_groups)[:5]}"
            )
        tr_samples = [b for b in samples if _sample_fold(b, fold_col) != f]
        va_samples = [b for b in samples if _sample_fold(b, fold_col) == f]
        if not va_samples:
            continue

        expected_data_hash = sha256_json(
            {
                "fold": int(f),
                "train_ids": sorted(b.instance_id for b in tr_samples),
                "val_ids": sorted(b.instance_id for b in va_samples),
            }
        )
        ck_data_hash = str(ck_meta.get("data_manifest_hash") or "")
        if not ck_data_hash or ck_data_hash != expected_data_hash:
            raise OOFLeakageError(
                f"Fold {f} checkpoint data_manifest_hash mismatch: "
                f"checkpoint={ck_data_hash!r}, expected={expected_data_hash!r}."
            )

        if "val_split_groups" not in ck_meta or not ck_meta["val_split_groups"]:
            raise OOFLeakageError(
                f"Fold {f} checkpoint metadata missing 'val_split_groups'; cannot verify held-out fold integrity."
            )
        ck_val_groups = {str(g) for g in ck_meta["val_split_groups"]}
        val_fit_overlap = ck_val_groups & expected_fit_by_fold[f]
        if val_fit_overlap:
            raise OOFLeakageError(
                f"Fold {f} checkpoint val_split_groups contains {len(val_fit_overlap)} training-fold group(s): "
                f"{sorted(val_fit_overlap)[:5]}"
            )
        unexpected_val_groups = ck_val_groups - expected_val_by_fold[f]
        if unexpected_val_groups:
            raise OOFLeakageError(
                f"Fold {f} checkpoint val_split_groups contains {len(unexpected_val_groups)} unexpected/forbidden "
                f"group(s) outside frozen held-out fold: {sorted(unexpected_val_groups)[:5]}"
            )
        expected_sample_val_groups = {_sample_group_id(b, group_key) for b in va_samples}
        if ck_val_groups != expected_sample_val_groups:
            raise OOFLeakageError(
                f"Fold {f} checkpoint val_split_groups disagrees with expected validation samples "
                f"(checkpoint={len(ck_val_groups)} vs expected={len(expected_sample_val_groups)})."
            )

        expected_sample_fit_groups = {_sample_group_id(b, group_key) for b in tr_samples}
        if ck_fit_groups != expected_sample_fit_groups:
            raise OOFLeakageError(
                f"Fold {f} checkpoint train_split_groups disagrees with expected training samples "
                f"(checkpoint={len(ck_fit_groups)} vs expected={len(expected_sample_fit_groups)})."
            )

        if fit_groups_by_fold is not None:
            ext_fg = {str(g) for g in fit_groups_by_fold.get(f, set())}
            if ext_fg != ck_fit_groups:
                raise OOFLeakageError(
                    f"Fold {f} external fit_groups JSON disagrees with checkpoint metadata "
                    f"(external={len(ext_fg)} vs checkpoint={len(ck_fit_groups)})."
                )
        verified_fit_groups[f] = ck_fit_groups

        model = model_factory()
        model.load_state_dict(payload["model_state_dict"])
        _, _, win_probs = _predict_bags(model, va_samples, batch_size=batch_size, require_window_logits=True)
        for b, wp in zip(va_samples, win_probs):
            if wp is None:
                raise ValueError(
                    f"Missing genuine window-level predictions for instance '{b.instance_id}' during Phase 7 OOF."
                )
            n_w = int(wp.shape[0])
            if len(b.window_ids) != n_w or len(b.window_starts_s) != n_w or len(b.window_ends_s) != n_w:
                raise ValueError(
                    f"Instance '{b.instance_id}' missing exact Dataset v1 window IDs/timestamps during Phase 7 OOF."
                )
            for w_i in range(n_w):
                row_w: dict[str, Any] = {
                    "window_id": str(b.window_ids[w_i]),
                    "instance_id": b.instance_id,
                    "development_fold": int(f),
                    "v1_split_group_id": str(b.v1_split_group_id) if b.v1_split_group_id is not None else str(b.split_group_id),
                    "v1_development_fold": int(b.v1_development_fold) if b.v1_development_fold is not None else int(b.development_fold),
                    "window_index": int(w_i),
                    "start_s": float(b.window_starts_s[w_i]),
                    "end_s": float(b.window_ends_s[w_i]),
                    "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
                    "fitted_head_sha256": actual_sha,
                    "is_zero_shot_native": False,
                }
                if group_key == "overlay_group_id":
                    row_w["overlay_group_id"] = _sample_group_id(b, group_key)
                if fold_col == "overlay_development_fold":
                    row_w["overlay_development_fold"] = int(f)
                for c, tid in enumerate(target_ids):
                    row_w[f"prob_{tid}"] = float(wp[w_i, c])
                all_rows.append(row_w)

    oof_df = pd.DataFrame(all_rows)
    if oof_df.empty:
        raise RuntimeError("No OOF teacher window predictions were generated.")

    audit = audit_oof_teacher_predictions(
        oof_df,
        split_assignments_df,
        teacher_fit_groups_by_fold=verified_fit_groups,
        is_zero_shot_native=False,
        group_key=group_key,
    )
    out_p = output_dir / "oof_teacher_predictions.parquet"
    oof_df.to_parquet(out_p, index=False)
    res = {
        **audit,
        "oof_teacher_path": str(out_p),
        "oof_teacher_sha256": sha256_file(out_p),
        "dataset_release_id": str(dataset_release_id) if dataset_release_id else None,
        "dataset_manifest_sha256": str(dataset_manifest_sha256) if dataset_manifest_sha256 else None,
        "dataset_schema_version": str(dataset_schema_version) if dataset_schema_version else None,
        "group_key": group_key,
        "fold_col": fold_col,
        "grouping_overlay_version": grouping_overlay_version,
        "overlay_manifest_sha256": overlay_manifest_sha256,
        "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
        "fitted_head_sha256_by_fold": head_shas_by_fold,
        "fit_groups_source": "frozen_split_assignments_verified_against_checkpoint_metadata",
    }
    atomic_write_json(output_dir / "oof_teacher_audit.json", res)
    return res


def verify_teacher_oof_artifact(
    teacher_oof_path: Path,
    audit_report_path: Path,
    split_assignments_df: pd.DataFrame,
    expected_dataset_manifest_sha256: str | None = None,
    require_fitted_oof: bool = True,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
    expected_overlay_manifest_sha256: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify OOF teacher audit report, parquet SHA-256, release match, fold provenance & zero leakage."""
    import json

    if not Path(audit_report_path).exists():
        raise OOFLeakageError(
            f"OOF teacher audit report missing: {audit_report_path}. Run `generate-oof` before student training."
        )
    if not Path(teacher_oof_path).exists():
        raise FileNotFoundError(f"OOF teacher predictions parquet missing: {teacher_oof_path}")

    audit = json.loads(Path(audit_report_path).read_text(encoding="utf-8"))
    if str(audit.get("status")) != "passed":
        raise OOFLeakageError(f"OOF teacher audit did not pass (status={audit.get('status')!r}).")

    expected_sha = str(audit.get("oof_teacher_sha256") or "")
    actual_sha = sha256_file(Path(teacher_oof_path))
    if not expected_sha or actual_sha != expected_sha:
        raise OOFLeakageError(
            f"OOF teacher parquet SHA-256 mismatch: audit={expected_sha!r}, actual={actual_sha!r}."
        )

    if not str(audit.get("teacher_checkpoint_sha256") or "").strip():
        raise OOFLeakageError("OOF teacher audit missing teacher_checkpoint_sha256 provenance.")

    is_zs = bool(audit.get("is_zero_shot_native", False))
    if require_fitted_oof and is_zs:
        raise OOFLeakageError(
            "Student distillation requires fitted OOF teacher predictions; audit is marked is_zero_shot_native=true."
        )

    if expected_dataset_manifest_sha256:
        rec_sha = str(audit.get("dataset_manifest_sha256") or "")
        if rec_sha != str(expected_dataset_manifest_sha256):
            raise OOFLeakageError(
                f"OOF teacher dataset_manifest_sha256 mismatch: audit={rec_sha!r}, current={expected_dataset_manifest_sha256!r}."
            )

    oof_df = pd.read_parquet(teacher_oof_path)
    if oof_df.empty:
        raise OOFLeakageError("OOF teacher predictions table is empty.")

    # Verify per-row provenance & fold alignment against frozen split_assignments_df
    if expected_overlay_manifest_sha256 is not None and str(audit.get("overlay_manifest_sha256") or "") != str(expected_overlay_manifest_sha256):
        raise OOFLeakageError(
            f"OOF teacher overlay_manifest_sha256 mismatch: audit={audit.get('overlay_manifest_sha256')!r}, "
            f"expected={expected_overlay_manifest_sha256!r}."
        )
    expected_fit_by_fold, _ = derive_expected_fit_groups_by_fold(
        split_assignments_df, group_key=group_key, fold_col=fold_col
    )
    audit_oof_teacher_predictions(
        oof_df,
        split_assignments_df,
        teacher_fit_groups_by_fold=expected_fit_by_fold,
        is_zero_shot_native=is_zs,
        group_key=group_key,
    )

    if not is_zs:
        by_fold_shas = audit.get("fitted_head_sha256_by_fold")
        single_sha = audit.get("fitted_head_sha256")
        if by_fold_shas and isinstance(by_fold_shas, dict):
            for f_val, grp in oof_df.groupby("development_fold"):
                exp_h = str(by_fold_shas.get(str(int(f_val))) or "")
                actual_hs = set(grp["fitted_head_sha256"].astype(str))
                if not exp_h or actual_hs != {exp_h}:
                    raise OOFLeakageError(
                        f"OOF teacher fold {int(f_val)} fitted_head_sha256 mismatch vs audit: "
                        f"expected={exp_h!r}, found={sorted(actual_hs)}."
                    )
        elif single_sha:
            actual_hs = set(oof_df["fitted_head_sha256"].astype(str))
            if actual_hs != {str(single_sha)}:
                raise OOFLeakageError(
                    f"OOF teacher fitted_head_sha256 mismatch vs audit: expected={single_sha!r}, found={sorted(actual_hs)}."
                )
        else:
            raise OOFLeakageError("OOF teacher audit missing fitted_head_sha256 provenance.")

    actual_folds = sorted(int(f) for f in oof_df["development_fold"].unique())
    if audit.get("folds_present") is not None and sorted(int(f) for f in audit["folds_present"]) != actual_folds:
        raise OOFLeakageError(
            f"OOF teacher folds_present mismatch: audit={audit.get('folds_present')}, parquet={actual_folds}."
        )
    if fold_col in split_assignments_df.columns:
        sa_folds = split_assignments_df[["instance_id", fold_col]].rename(
            columns={fold_col: "frozen_fold"}
        )
        chk = oof_df[["instance_id", "development_fold"]].merge(sa_folds, on="instance_id", how="left", validate="many_to_one")
        if (chk["development_fold"].astype(int) != chk["frozen_fold"].astype(int)).any():
            raise OOFLeakageError("OOF teacher development_fold disagrees with frozen split_assignments_df.")
    if "is_zero_shot_native" in oof_df.columns and (oof_df["is_zero_shot_native"].astype(bool) != is_zs).any():
        raise OOFLeakageError("OOF teacher parquet mixes zero-shot native and fitted-head predictions.")

    return oof_df, audit


def verify_teacher_freeze_artifact(
    freeze_path: Path,
    expected_release_id: str,
    expected_manifest_sha256: str,
    expected_schema_version: str,
    expected_selection_policy_sha256: str | None = None,
    expected_policy_hashes: dict[str, str] | None = None,
    expected_grouping_overlay_version: str | None = None,
    expected_overlay_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed check ensuring Phase 6 selected and froze a qualified teacher for this release."""
    import json

    p = Path(freeze_path)
    if not p.exists() or not p.is_file():
        raise OOFLeakageError(
            f"Frozen teacher record missing: {p}. Complete Phase 6 `select-teacher` before Phase 8 student training."
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    if str(data.get("status")) != "teacher_selected" or not isinstance(data.get("selected_teacher"), dict):
        raise OOFLeakageError(
            f"Phase 6 teacher freeze did not select a qualified teacher (status={data.get('status')!r})."
        )
    selected = data["selected_teacher"]
    model_config = selected.get("model_config")
    checkpoint_hashes = selected.get("checkpoint_hashes")
    checkpoint_artifacts = selected.get("checkpoint_artifacts")
    if (
        not selected.get("model_family")
        or not selected.get("architecture")
        or not isinstance(model_config, dict)
        or not model_config
        or sha256_json(model_config) != str(selected.get("model_config_sha256") or "")
    ):
        raise OOFLeakageError("teacher_freeze.json selected teacher has missing or inconsistent architecture/config provenance.")
    if (
        not isinstance(checkpoint_hashes, dict)
        or not checkpoint_hashes
        or sha256_json(checkpoint_hashes) != str(selected.get("checkpoint_identity_sha256") or "")
        or not isinstance(checkpoint_artifacts, dict)
        or set(checkpoint_hashes) != set(checkpoint_artifacts)
    ):
        raise OOFLeakageError("teacher_freeze.json selected teacher has missing or inconsistent checkpoint identity.")
    for key, artifact in checkpoint_artifacts.items():
        if not isinstance(artifact, dict) or not artifact.get("path"):
            raise OOFLeakageError(f"teacher_freeze.json has invalid checkpoint artifact binding for '{key}'.")
        artifact_path = Path(str(artifact["path"]))
        expected_hash = str(checkpoint_hashes[key])
        if not artifact_path.is_file() or sha256_file(artifact_path) != expected_hash or str(artifact.get("sha256")) != expected_hash:
            raise OOFLeakageError(f"teacher_freeze.json checkpoint artifact missing or hash-mismatched for '{key}'.")
        try:
            import torch
        except ImportError as exc:
            raise OOFLeakageError("PyTorch is required to verify selected teacher checkpoint metadata.") from exc
        payload = torch.load(str(artifact_path), map_location="cpu", weights_only=False)
        metadata = payload.get("metadata") if isinstance(payload, dict) else None
        if not isinstance(metadata, dict):
            raise OOFLeakageError(f"teacher_freeze.json checkpoint '{key}' lacks metadata.")
        if (
            metadata.get("dataset_release_id") != data.get("dataset_release_id")
            or metadata.get("dataset_manifest_sha256") != data.get("dataset_manifest_sha256")
            or metadata.get("dataset_schema_version") != data.get("dataset_schema_version")
            or metadata.get("model_architecture", metadata.get("model_family")) != selected.get("architecture")
            or metadata.get("model_config") != model_config
            or metadata.get("preprocessing_config") != selected.get("preprocessing_config")
        ):
            raise OOFLeakageError(f"teacher_freeze.json checkpoint '{key}' provenance/configuration mismatch.")
    rel_id, rel_sha, rel_sch = validate_dataset_provenance(
        data.get("dataset_release_id"),
        data.get("dataset_manifest_sha256"),
        data.get("dataset_schema_version"),
        context="teacher_freeze.json",
    )
    if (
        rel_id != str(expected_release_id)
        or rel_sha != str(expected_manifest_sha256)
        or rel_sch != str(expected_schema_version)
    ):
        raise OOFLeakageError(
            f"teacher_freeze.json provenance mismatch: freeze=({rel_id}, {rel_sha}, {rel_sch}) "
            f"vs release=({expected_release_id}, {expected_manifest_sha256}, {expected_schema_version})."
        )
    if expected_selection_policy_sha256 is not None:
        rec_sel_sha = str(data.get("selection_policy_sha256") or "")
        if rec_sel_sha != str(expected_selection_policy_sha256):
            raise OOFLeakageError(
                f"teacher_freeze.json selection_policy_sha256 mismatch: freeze={rec_sel_sha!r}, current={expected_selection_policy_sha256!r}."
            )
    if expected_policy_hashes is not None and selected.get("policy_versions_and_hashes") != expected_policy_hashes:
        raise OOFLeakageError("teacher_freeze.json selected teacher policy hashes do not match the active policy set.")
    if expected_grouping_overlay_version is not None and str(data.get("grouping_overlay_version") or "") != str(expected_grouping_overlay_version):
        raise OOFLeakageError(
            f"teacher_freeze.json grouping_overlay_version mismatch: freeze={data.get('grouping_overlay_version')!r}, "
            f"expected={expected_grouping_overlay_version!r}."
        )
    if expected_overlay_manifest_sha256 is not None and str(data.get("overlay_manifest_sha256") or "") != str(expected_overlay_manifest_sha256):
        raise OOFLeakageError(
            f"teacher_freeze.json overlay_manifest_sha256 mismatch: freeze={data.get('overlay_manifest_sha256')!r}, "
            f"expected={expected_overlay_manifest_sha256!r}."
        )
    return data


def generate_nested_teacher_oof_for_distillation(
    samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    base_cfg: MILTrainConfig,
    teacher_freeze_path: Path,
    split_assignments_df: pd.DataFrame,
    output_dir: Path,
    target_ids: tuple[str, ...] = DEFAULT_TARGETS,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Generate strictly nested teacher OOF window predictions for leakage-free Phase 8 distillation.

    For each outer student fold `f`:
      - Completely excludes outer fold `f` (zero access to its split_group_id / hard_group_id / session_cluster_id).
      - Trains inner teacher models over the remaining folds `{g != f}`: each inner fold `g` holds out `g`
        and fits on `{k : k != f and k != g}`.
      - Predicts window probabilities for fold `g` strictly using the inner teacher that never saw `f` or `g`.
    """
    import json
    import torch

    from biocase_training.evaluation.metrics import assert_locked_test_excluded
    from biocase_training.training.mil_runner import _predict_bags, _sample_fold, _sample_group_id

    eff_group_key = str(base_cfg.group_key or "split_group_id")
    eff_fold_col = str(base_cfg.fold_col or "development_fold")
    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in samples]), "generate_nested_teacher_oof_for_distillation")
    teacher_freeze = verify_teacher_freeze_artifact(
        teacher_freeze_path,
        expected_release_id=str(base_cfg.dataset_release_id or ""),
        expected_manifest_sha256=str(base_cfg.dataset_manifest_sha256 or ""),
        expected_schema_version=str(base_cfg.dataset_schema_version or ""),
        expected_selection_policy_sha256=str(
            base_cfg.policy_versions_and_hashes.get("selection_policy") or ""
        ),
        expected_policy_hashes={str(k): str(v) for k, v in base_cfg.policy_versions_and_hashes.items()},
        expected_grouping_overlay_version=base_cfg.grouping_overlay_version,
        expected_overlay_manifest_sha256=base_cfg.overlay_manifest_sha256,
    )
    selected = teacher_freeze["selected_teacher"]
    frozen_model_config = selected.get("model_config")
    if (
        selected.get("model_family") != base_cfg.model_family
        or selected.get("architecture") != (base_cfg.model_config or {}).get("architecture")
        or frozen_model_config != base_cfg.model_config
    ):
        raise OOFLeakageError("Nested OOF teacher model family, architecture, or configuration differs from Phase 6 selection.")
    teacher_freeze_sha256 = sha256_file(teacher_freeze_path)
    if selected.get("preprocessing_config") != base_cfg.preprocessing_config:
        raise OOFLeakageError("Nested OOF teacher preprocessing configuration differs from the Phase 6 selected teacher.")
    if selected.get("policy_versions_and_hashes") != base_cfg.policy_versions_and_hashes:
        raise OOFLeakageError("Nested OOF teacher policy hashes differ from the Phase 6 selected teacher.")
    if selected.get("split_fold_protocol") != base_cfg.split_fold_protocol:
        raise OOFLeakageError("Nested OOF teacher split protocol differs from the Phase 6 selected teacher.")
    if selected.get("augmentation_config") is not None and selected.get("augmentation_config") != (
        base_cfg.augmentation_config.to_dict() if base_cfg.augmentation_config is not None else None
    ):
        raise OOFLeakageError("Nested OOF teacher augmentation configuration differs from the Phase 6 selected teacher.")
    frozen_training = selected.get("training_hyperparameters") or {}
    if not isinstance(frozen_training, dict) or any(
        str(frozen_training.get(key)) != str(actual)
        for key, actual in (
            ("epochs", base_cfg.epochs),
            ("batch_size_bags", base_cfg.batch_size_bags),
            ("learning_rate", base_cfg.learning_rate),
            ("weight_decay", base_cfg.weight_decay),
            ("seed", base_cfg.seed),
        )
    ):
        raise OOFLeakageError("Nested OOF teacher training configuration differs from the Phase 6 selected teacher.")
    selected_checkpoint_identity = str(selected.get("checkpoint_identity_sha256") or "")
    if len(selected_checkpoint_identity) != 64:
        raise OOFLeakageError("Phase 6 selected teacher is missing a derived checkpoint identity.")
    checkpoint_hashes = selected.get("checkpoint_hashes")
    checkpoint_artifacts = selected.get("checkpoint_artifacts")
    if not isinstance(checkpoint_hashes, dict) or not isinstance(checkpoint_artifacts, dict):
        raise OOFLeakageError("Phase 6 selected teacher is missing checkpoint artifact provenance.")
    if sha256_json(checkpoint_hashes) != selected_checkpoint_identity or set(checkpoint_hashes) != set(checkpoint_artifacts):
        raise OOFLeakageError("Phase 6 selected teacher checkpoint identity is inconsistent.")
    for key, artifact in checkpoint_artifacts.items():
        if not isinstance(artifact, dict) or not artifact.get("path"):
            raise OOFLeakageError(f"Phase 6 selected teacher checkpoint binding is invalid for '{key}'.")
        artifact_path = Path(str(artifact["path"]))
        digest = str(checkpoint_hashes[key])
        if not artifact_path.is_file() or sha256_file(artifact_path) != digest or str(artifact.get("sha256")) != digest:
            raise OOFLeakageError(f"Phase 6 selected teacher checkpoint is missing or hash-mismatched for '{key}'.")
    expected_nested = derive_expected_nested_fold_sets(
        split_assignments_df, group_key=eff_group_key, fold_col=eff_fold_col
    )
    outer_folds = sorted({_sample_fold(b, eff_fold_col) for b in samples if _sample_fold(b, eff_fold_col) >= 0})
    if len(outer_folds) < 3:
        raise ValueError(
            f"Nested teacher OOF distillation requires >= 3 development folds "
            f"(1 outer held-out + >= 2 inner folds); found {outer_folds}."
        )
    if outer_folds != expected_nested["folds"]:
        raise OOFLeakageError(
            f"Nested OOF sample folds disagree with frozen split_assignments_df: "
            f"samples={outer_folds}, frozen={expected_nested['folds']}."
        )

    rows: list[dict[str, Any]] = []
    fit_groups_by_outer_inner: dict[str, dict[str, list[str]]] = {}
    head_shas_by_outer_inner: dict[str, dict[str, str]] = {}
    head_checkpoints_by_outer_inner: dict[str, dict[str, dict[str, str]]] = {}
    audits_by_outer: dict[str, Any] = {}

    for outer_f in outer_folds:
        outer_pool = [b for b in samples if _sample_fold(b, eff_fold_col) != outer_f]
        inner_folds = sorted({_sample_fold(b, eff_fold_col) for b in outer_pool if _sample_fold(b, eff_fold_col) >= 0})
        fg_inner: dict[int, set[str]] = {}
        fit_groups_by_outer_inner[str(outer_f)] = {}
        head_shas_by_outer_inner[str(outer_f)] = {}
        head_checkpoints_by_outer_inner[str(outer_f)] = {}
        outer_rows: list[dict[str, Any]] = []

        for inner_f in inner_folds:
            tr_in = [b for b in outer_pool if _sample_fold(b, eff_fold_col) != inner_f]
            va_in = [b for b in outer_pool if _sample_fold(b, eff_fold_col) == inner_f]
            expected_fit_groups = expected_nested["fit_groups_by_oi"][outer_f][inner_f]
            expected_val_groups = expected_nested["val_groups_by_oi"][outer_f][inner_f]
            expected_fit_ids = expected_nested["fit_instances_by_oi"][outer_f][inner_f]
            expected_val_ids = expected_nested["val_instances_by_oi"][outer_f][inner_f]
            if (
                {str(b.instance_id) for b in tr_in} != expected_fit_ids
                or {str(b.instance_id) for b in va_in} != expected_val_ids
                or {_sample_group_id(b, eff_group_key) for b in tr_in} != expected_fit_groups
                or {_sample_group_id(b, eff_group_key) for b in va_in} != expected_val_groups
            ):
                raise OOFLeakageError(
                    f"Nested OOF sample split disagrees with independently reconstructed frozen assignments "
                    f"for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            sub_dir = output_dir / f"outer_{outer_f}" / f"inner_{inner_f}"
            in_cfg = MILTrainConfig(
                **{
                    **base_cfg.__dict__,
                    "experiment_id": f"{base_cfg.experiment_id}_of{outer_f}_if{inner_f}",
                    "kd_weight": 0.0,
                }
            )
            tr_res = train_single_fold_mil(
                tr_in,
                va_in,
                model_factory,
                in_cfg,
                sub_dir,
                held_out_fold=inner_f,
                resume=False,
            )
            latest = json.loads(Path(tr_res["latest_checkpoint_json"]).read_text(encoding="utf-8"))
            best_p = Path(tr_res["latest_checkpoint_json"]).parent / str(latest["best_model_file"])
            head_sha = sha256_file(best_p)
            if not latest.get("best_model_sha256") or head_sha != str(latest["best_model_sha256"]):
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint hash mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            payload = torch.load(str(best_p), map_location="cpu", weights_only=False)
            ck_meta = payload.get("metadata") if isinstance(payload, dict) else None
            if not isinstance(ck_meta, dict) or not isinstance(payload.get("model_state_dict"), dict):
                raise OOFLeakageError("Nested OOF inner checkpoint is missing metadata or model_state_dict.")
            if (
                int(ck_meta.get("held_out_fold", -1)) != inner_f
                or set(map(str, ck_meta.get("train_split_groups", []))) != expected_fit_groups
                or set(map(str, ck_meta.get("val_split_groups", []))) != expected_val_groups
                or ck_meta.get("outer_val_used_for_selection") is not False
            ):
                raise OOFLeakageError(
                    f"Nested OOF checkpoint fit/prediction groups or selection metadata mismatch for "
                    f"outer_fold={outer_f}, inner_fold={inner_f}."
                )
            expected_data_hash = sha256_json(
                {
                    "fold": int(inner_f),
                    "train_ids": sorted(expected_fit_ids),
                    "val_ids": sorted(expected_val_ids),
                }
            )
            if ck_meta.get("data_manifest_hash") != expected_data_hash:
                raise OOFLeakageError(
                    f"Nested OOF checkpoint data_manifest_hash mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            if (
                ck_meta.get("dataset_release_id") != base_cfg.dataset_release_id
                or ck_meta.get("dataset_manifest_sha256") != base_cfg.dataset_manifest_sha256
                or ck_meta.get("dataset_schema_version") != base_cfg.dataset_schema_version
                or ck_meta.get("model_family") != base_cfg.model_family
                or ck_meta.get("model_architecture", ck_meta.get("model_family")) != selected["architecture"]
                or ck_meta.get("model_config") != base_cfg.model_config
                or ck_meta.get("preprocessing_config") != base_cfg.preprocessing_config
                or ck_meta.get("policy_versions_and_hashes") != dict(base_cfg.policy_versions_and_hashes)
                or ck_meta.get("split_fold_protocol") != base_cfg.split_fold_protocol
            ):
                raise OOFLeakageError(
                    f"Nested OOF checkpoint provenance/configuration mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            model = model_factory()
            model.load_state_dict(payload["model_state_dict"])
            _, _, win_probs = _predict_bags(model, va_in, batch_size=batch_size, require_window_logits=True)
            if len(win_probs) != len(va_in):
                raise OOFLeakageError(
                    f"Nested OOF prediction count mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )

            fg_inner[inner_f] = set(expected_fit_groups)
            fit_groups_by_outer_inner[str(outer_f)][str(inner_f)] = sorted(expected_fit_groups)
            head_shas_by_outer_inner[str(outer_f)][str(inner_f)] = head_sha
            head_checkpoints_by_outer_inner[str(outer_f)][str(inner_f)] = {
                "path": str(best_p.resolve()),
                "sha256": head_sha,
            }

            for b, wp in zip(va_in, win_probs):
                if wp is None:
                    raise ValueError(f"Missing window predictions for '{b.instance_id}' in nested OOF.")
                n_w = int(wp.shape[0])
                if wp.ndim != 2 or wp.shape[1] != len(target_ids) or not np.isfinite(wp).all() or bool(
                    ((wp < 0.0) | (wp > 1.0)).any()
                ):
                    raise OOFLeakageError(f"Nested OOF predictions are invalid for '{b.instance_id}'.")
                if len(b.window_ids) != n_w or len(b.window_starts_s) != n_w or len(b.window_ends_s) != n_w:
                    raise ValueError(f"Instance '{b.instance_id}' missing exact window IDs/timestamps in nested OOF.")
                for w_i in range(n_w):
                    rw: dict[str, Any] = {
                        "window_id": str(b.window_ids[w_i]),
                        "instance_id": b.instance_id,
                        "outer_fold": int(outer_f),
                        "inner_fold": int(inner_f),
                        "development_fold": int(inner_f),
                        "v1_split_group_id": str(b.v1_split_group_id) if b.v1_split_group_id is not None else str(b.split_group_id),
                        "v1_development_fold": int(b.v1_development_fold) if b.v1_development_fold is not None else int(b.development_fold),
                        "window_index": int(w_i),
                        "start_s": float(b.window_starts_s[w_i]),
                        "end_s": float(b.window_ends_s[w_i]),
                        "teacher_checkpoint_sha256": selected_checkpoint_identity,
                        "fitted_head_sha256": head_sha,
                        "is_zero_shot_native": False,
                    }
                    if eff_group_key == "overlay_group_id":
                        rw["overlay_group_id"] = _sample_group_id(b, eff_group_key)
                    if eff_fold_col == "overlay_development_fold":
                        rw["overlay_development_fold"] = int(inner_f)
                    for c, tid in enumerate(target_ids):
                        rw[f"prob_{tid}"] = float(wp[w_i, c])
                    outer_rows.append(rw)

        outer_df = pd.DataFrame(outer_rows)
        aud = audit_nested_oof_teacher_predictions(
            outer_df,
            split_assignments_df,
            outer_fold=outer_f,
            teacher_fit_groups_by_inner_fold=fg_inner,
            group_key=eff_group_key,
            fold_col=eff_fold_col,
        )
        audits_by_outer[str(outer_f)] = aud
        rows.extend(outer_rows)

    nested_df = pd.DataFrame(rows)
    out_p = output_dir / "nested_oof_teacher_predictions.parquet"
    nested_df.to_parquet(out_p, index=False)
    res = {
        "status": "passed",
        "is_nested_oof": True,
        "is_zero_shot_native": False,
        "nested_oof_teacher_path": str(out_p),
        "nested_oof_teacher_sha256": sha256_file(out_p),
        "dataset_release_id": base_cfg.dataset_release_id,
        "dataset_manifest_sha256": base_cfg.dataset_manifest_sha256,
        "dataset_schema_version": base_cfg.dataset_schema_version,
        "group_key": eff_group_key,
        "fold_col": eff_fold_col,
        "grouping_overlay_version": base_cfg.grouping_overlay_version,
        "overlay_manifest_sha256": base_cfg.overlay_manifest_sha256,
        "policy_versions_and_hashes": dict(base_cfg.policy_versions_and_hashes),
        "model_family": base_cfg.model_family,
        "architecture": selected["architecture"],
        "model_config": dict(base_cfg.model_config),
        "preprocessing_config": dict(base_cfg.preprocessing_config),
        "split_fold_protocol": base_cfg.split_fold_protocol,
        "teacher_checkpoint_sha256": selected_checkpoint_identity,
        "teacher_architecture": selected["architecture"],
        "teacher_model_config_sha256": selected["model_config_sha256"],
        "teacher_checkpoint_identity_sha256": selected_checkpoint_identity,
        "teacher_freeze_sha256": teacher_freeze_sha256,
        "outer_folds": outer_folds,
        "rows_audited": int(len(nested_df)),
        "unique_instances": int(nested_df["instance_id"].nunique()),
        "fit_groups_by_outer_inner": fit_groups_by_outer_inner,
        "fitted_head_sha256_by_outer_inner": head_shas_by_outer_inner,
        "fitted_head_checkpoints_by_outer_inner": head_checkpoints_by_outer_inner,
        "audits_by_outer_fold": audits_by_outer,
    }
    atomic_write_json(output_dir / "nested_oof_teacher_audit.json", res)
    return res


def verify_nested_teacher_oof_artifact(
    nested_oof_path: Path,
    audit_report_path: Path,
    split_assignments_df: pd.DataFrame,
    expected_dataset_manifest_sha256: str | None = None,
    expected_dataset_release_id: str | None = None,
    expected_dataset_schema_version: str | None = None,
    expected_window_df: pd.DataFrame | None = None,
    expected_policy_hashes: dict[str, str] | None = None,
    expected_teacher_freeze_sha256: str | None = None,
    group_key: str = "split_group_id",
    fold_col: str = "development_fold",
    expected_grouping_overlay_version: str | None = None,
    expected_overlay_manifest_sha256: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Verify nested OOF teacher audit, SHA-256, release provenance, and zero cross-fold leakage."""
    import json

    if not Path(audit_report_path).exists():
        raise OOFLeakageError(
            f"Nested OOF teacher audit report missing: {audit_report_path}. Run `generate-oof --nested` before Phase 8."
        )
    if not Path(nested_oof_path).exists():
        raise FileNotFoundError(f"Nested OOF teacher parquet missing: {nested_oof_path}")
    audit = json.loads(Path(audit_report_path).read_text(encoding="utf-8"))
    if str(audit.get("status")) != "passed" or not bool(audit.get("is_nested_oof", False)):
        raise OOFLeakageError("Teacher OOF audit is not a passed nested OOF artifact (is_nested_oof=true required).")
    if bool(audit.get("is_zero_shot_native", False)):
        raise OOFLeakageError("Student distillation requires fitted nested OOF teacher predictions, not zero-shot native scores.")
    exp_sha = str(audit.get("nested_oof_teacher_sha256") or "")
    act_sha = sha256_file(Path(nested_oof_path))
    if not exp_sha or act_sha != exp_sha:
        raise OOFLeakageError(f"Nested OOF teacher parquet SHA-256 mismatch: audit={exp_sha!r}, actual={act_sha!r}.")
    if expected_dataset_manifest_sha256 and str(audit.get("dataset_manifest_sha256") or "") != str(expected_dataset_manifest_sha256):
        raise OOFLeakageError("Nested OOF teacher dataset_manifest_sha256 mismatch.")
    if expected_dataset_release_id and str(audit.get("dataset_release_id") or "") != str(expected_dataset_release_id):
        raise OOFLeakageError("Nested OOF teacher dataset_release_id mismatch.")
    if expected_dataset_schema_version and str(audit.get("dataset_schema_version") or "") != str(expected_dataset_schema_version):
        raise OOFLeakageError("Nested OOF teacher dataset_schema_version mismatch.")
    if expected_policy_hashes is not None and audit.get("policy_versions_and_hashes") != expected_policy_hashes:
        raise OOFLeakageError("Nested OOF teacher policy hashes do not match the current approved policy set.")
    if expected_teacher_freeze_sha256 is not None and str(audit.get("teacher_freeze_sha256") or "") != str(expected_teacher_freeze_sha256):
        raise OOFLeakageError("Nested OOF teacher freeze hash does not match the active Phase 6 freeze.")
    if expected_grouping_overlay_version is not None and str(audit.get("grouping_overlay_version") or "") != str(expected_grouping_overlay_version):
        raise OOFLeakageError(
            f"Nested OOF teacher grouping_overlay_version mismatch: audit={audit.get('grouping_overlay_version')!r}, "
            f"expected={expected_grouping_overlay_version!r}."
        )
    if expected_overlay_manifest_sha256 is not None and str(audit.get("overlay_manifest_sha256") or "") != str(expected_overlay_manifest_sha256):
        raise OOFLeakageError(
            f"Nested OOF teacher overlay_manifest_sha256 mismatch: audit={audit.get('overlay_manifest_sha256')!r}, "
            f"expected={expected_overlay_manifest_sha256!r}."
        )

    nested_df = pd.read_parquet(nested_oof_path)
    if expected_window_df is None:
        raise OOFLeakageError("Nested OOF verification requires the frozen expected development window index.")
    if nested_df.empty:
        raise OOFLeakageError("Nested OOF teacher predictions are empty.")
    if not {"window_id", "instance_id", "development_fold", "start_s", "end_s"}.issubset(expected_window_df.columns):
        raise OOFLeakageError("Expected development window index is missing exact window identity/timestamp columns.")
    expected_nested = derive_expected_nested_fold_sets(
        split_assignments_df, group_key=group_key, fold_col=fold_col
    )
    expected_outer_folds = expected_nested["folds"]
    if len(expected_outer_folds) < 3:
        raise OOFLeakageError(
            f"Nested OOF verification requires >= 3 frozen development folds; found {expected_outer_folds}."
        )
    actual_outer_folds = sorted(int(f) for f in nested_df["outer_fold"].unique())
    if actual_outer_folds != expected_outer_folds:
        raise OOFLeakageError(
            f"Nested OOF outer fold coverage mismatch: expected={expected_outer_folds}, actual={actual_outer_folds}."
        )
    if sorted(int(f) for f in audit.get("outer_folds", [])) != expected_outer_folds:
        raise OOFLeakageError("Nested OOF audit outer_folds does not match frozen Dataset v1 assignments.")
    if int(audit.get("rows_audited", -1)) != len(nested_df):
        raise OOFLeakageError("Nested OOF audit rows_audited does not match the parquet row count.")
    if int(audit.get("unique_instances", -1)) != int(nested_df["instance_id"].nunique()):
        raise OOFLeakageError("Nested OOF audit unique_instances does not match the parquet.")
    expected_window_df = expected_window_df.copy()
    expected_window_df["window_id"] = expected_window_df["window_id"].astype(str)
    expected_window_df["instance_id"] = expected_window_df["instance_id"].astype(str)
    expected_window_df["development_fold"] = pd.to_numeric(expected_window_df["development_fold"], errors="coerce")
    if expected_window_df["development_fold"].isna().any():
        raise OOFLeakageError("Expected development window index contains invalid development_fold values.")
    expected_window_df["development_fold"] = expected_window_df["development_fold"].astype(int)
    if expected_window_df.duplicated(["window_id", "instance_id"]).any():
        raise OOFLeakageError("Expected development window index contains duplicate (window_id, instance_id) rows.")
    exp_starts = pd.to_numeric(expected_window_df["start_s"], errors="coerce").to_numpy(dtype=np.float64)
    exp_ends = pd.to_numeric(expected_window_df["end_s"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(exp_starts).all() or not np.isfinite(exp_ends).all() or bool((exp_ends <= exp_starts).any()):
        raise OOFLeakageError("Expected development window index contains invalid non-finite or empty intervals.")
    all_expected_dev_iids = set(expected_nested["filtered_df"]["instance_id"].astype(str))
    win_df_iids = set(expected_window_df["instance_id"])
    if win_df_iids != all_expected_dev_iids:
        raise OOFLeakageError(
            f"Expected development window index instance coverage disagrees with frozen split_assignments_df: "
            f"missing={len(all_expected_dev_iids - win_df_iids)}, extra={len(win_df_iids - all_expected_dev_iids)}."
        )

    fg_oi = audit.get("fit_groups_by_outer_inner")
    if not isinstance(fg_oi, dict) or set(fg_oi.keys()) != {str(f) for f in expected_outer_folds}:
        raise OOFLeakageError("Nested OOF audit missing or mismatched fit_groups_by_outer_inner provenance.")
    head_shas_oi = audit.get("fitted_head_sha256_by_outer_inner")
    if not isinstance(head_shas_oi, dict) or set(head_shas_oi.keys()) != {str(f) for f in expected_outer_folds}:
        raise OOFLeakageError("Nested OOF audit missing or mismatched fitted_head_sha256_by_outer_inner provenance.")
    head_ckpts_oi = audit.get("fitted_head_checkpoints_by_outer_inner")
    if not isinstance(head_ckpts_oi, dict) or set(head_ckpts_oi.keys()) != {str(f) for f in expected_outer_folds}:
        raise OOFLeakageError(
            "Nested OOF audit missing or mismatched fitted_head_checkpoints_by_outer_inner provenance."
        )

    expected_teacher_sha = str(audit.get("teacher_checkpoint_sha256") or "")
    if not _is_valid_sha256_hex(expected_teacher_sha):
        raise OOFLeakageError("Nested OOF audit missing valid teacher_checkpoint_sha256 provenance.")

    try:
        import torch
    except ImportError as exc:
        raise OOFLeakageError("PyTorch is required to verify nested OOF inner-fold checkpoints.") from exc

    audit_parent = Path(audit_report_path).resolve().parent
    for outer_f in expected_outer_folds:
        outer_key = str(outer_f)
        inner_map_raw = fg_oi.get(outer_key)
        inner_shas_raw = head_shas_oi.get(outer_key)
        inner_ckpts_raw = head_ckpts_oi.get(outer_key)
        expected_inner_folds = set(expected_outer_folds) - {outer_f}
        expected_inner_keys = {str(f) for f in expected_inner_folds}
        if not isinstance(inner_map_raw, dict) or set(inner_map_raw.keys()) != expected_inner_keys:
            raise OOFLeakageError(f"Nested OOF fit-group records are incomplete or mismatched for outer_fold={outer_f}.")
        if not isinstance(inner_shas_raw, dict) or set(inner_shas_raw.keys()) != expected_inner_keys:
            raise OOFLeakageError(f"Nested OOF head SHA-256 records are incomplete or mismatched for outer_fold={outer_f}.")
        if not isinstance(inner_ckpts_raw, dict) or set(inner_ckpts_raw.keys()) != expected_inner_keys:
            raise OOFLeakageError(
                f"Nested OOF inner checkpoint artifact bindings are incomplete or mismatched for outer_fold={outer_f}."
            )
        inner_map = {int(k): {str(g) for g in v} for k, v in inner_map_raw.items()}
        audit_nested_oof_teacher_predictions(
            nested_df,
            split_assignments_df,
            outer_fold=outer_f,
            teacher_fit_groups_by_inner_fold=inner_map,
            group_key=group_key,
            fold_col=fold_col,
        )
        for inner_f in sorted(expected_inner_folds):
            inner_key = str(inner_f)
            expected_fit_groups = expected_nested["fit_groups_by_oi"][outer_f][inner_f]
            expected_val_groups = expected_nested["val_groups_by_oi"][outer_f][inner_f]
            expected_fit_ids = expected_nested["fit_instances_by_oi"][outer_f][inner_f]
            expected_val_ids = expected_nested["val_instances_by_oi"][outer_f][inner_f]
            if inner_map[inner_f] != expected_fit_groups:
                raise OOFLeakageError(
                    f"Nested OOF fit groups disagree with independently reconstructed frozen assignments "
                    f"for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            expected_windows = expected_window_df[
                expected_window_df["development_fold"] == inner_f
            ][["window_id", "instance_id", "start_s", "end_s"]]
            if set(expected_windows["instance_id"]) != expected_val_ids:
                raise OOFLeakageError(
                    f"Expected window index fold assignment disagrees with frozen split_assignments_df "
                    f"for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            actual_windows = nested_df[
                (nested_df["outer_fold"].astype(int) == outer_f)
                & (nested_df["inner_fold"].astype(int) == inner_f)
            ][["window_id", "instance_id", "start_s", "end_s"]]
            expected_keys = set(zip(expected_windows["window_id"], expected_windows["instance_id"]))
            actual_keys = set(zip(actual_windows["window_id"].astype(str), actual_windows["instance_id"].astype(str)))
            if expected_keys != actual_keys:
                raise OOFLeakageError(
                    f"Nested OOF exact window coverage mismatch for outer_fold={outer_f}, inner_fold={inner_f}: "
                    f"missing={len(expected_keys - actual_keys)}, extra={len(actual_keys - expected_keys)}."
                )
            expected_times = expected_windows.set_index(["window_id", "instance_id"])[["start_s", "end_s"]].sort_index()
            actual_times = actual_windows.assign(
                window_id=actual_windows["window_id"].astype(str),
                instance_id=actual_windows["instance_id"].astype(str),
            ).set_index(["window_id", "instance_id"])[["start_s", "end_s"]].sort_index()
            if not np.allclose(expected_times.to_numpy(dtype=np.float64), actual_times.to_numpy(dtype=np.float64), rtol=0.0, atol=1e-6):
                raise OOFLeakageError(
                    f"Nested OOF window timestamps mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            exp_head_sha = str(inner_shas_raw.get(inner_key) or "")
            actual_head_shas = set(
                nested_df.loc[
                    (nested_df["outer_fold"].astype(int) == outer_f)
                    & (nested_df["inner_fold"].astype(int) == inner_f),
                    "fitted_head_sha256",
                ].astype(str)
            )
            if not _is_valid_sha256_hex(exp_head_sha) or actual_head_shas != {exp_head_sha}:
                raise OOFLeakageError(
                    f"Nested OOF checkpoint hash mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            ckpt_binding = inner_ckpts_raw.get(inner_key)
            if not isinstance(ckpt_binding, dict) or not ckpt_binding.get("path"):
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint binding invalid for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            ckpt_path = Path(str(ckpt_binding["path"]))
            if not ckpt_path.is_absolute():
                ckpt_path = (audit_parent / ckpt_path).resolve()
            if not ckpt_path.is_file():
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint file missing for outer_fold={outer_f}, inner_fold={inner_f}: {ckpt_path}."
                )
            actual_file_sha = sha256_file(ckpt_path)
            if actual_file_sha != exp_head_sha or str(ckpt_binding.get("sha256") or "") != exp_head_sha:
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint file SHA-256 mismatch for outer_fold={outer_f}, inner_fold={inner_f}: "
                    f"expected={exp_head_sha!r}, actual={actual_file_sha!r}."
                )
            ck_payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
            ck_meta = ck_payload.get("metadata") if isinstance(ck_payload, dict) else None
            if not isinstance(ck_meta, dict) or not isinstance(ck_payload.get("model_state_dict"), dict):
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint missing metadata or state_dict for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            expected_data_hash = sha256_json(
                {
                    "fold": int(inner_f),
                    "train_ids": sorted(expected_fit_ids),
                    "val_ids": sorted(expected_val_ids),
                }
            )
            if (
                int(ck_meta.get("held_out_fold", -1)) != inner_f
                or ck_meta.get("outer_val_used_for_selection") is not False
                or set(map(str, ck_meta.get("train_split_groups", []))) != expected_fit_groups
                or set(map(str, ck_meta.get("val_split_groups", []))) != expected_val_groups
                or ck_meta.get("data_manifest_hash") != expected_data_hash
            ):
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint group/isolation metadata mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
            for meta_key, audit_key in (
                ("dataset_release_id", "dataset_release_id"),
                ("dataset_manifest_sha256", "dataset_manifest_sha256"),
                ("dataset_schema_version", "dataset_schema_version"),
                ("model_family", "model_family"),
                ("model_config", "model_config"),
                ("preprocessing_config", "preprocessing_config"),
                ("policy_versions_and_hashes", "policy_versions_and_hashes"),
                ("split_fold_protocol", "split_fold_protocol"),
            ):
                if audit.get(audit_key) is not None and ck_meta.get(meta_key) != audit.get(audit_key):
                    raise OOFLeakageError(
                        f"Nested OOF inner checkpoint {meta_key} mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                    )
            expected_arch = audit.get("teacher_architecture") or audit.get("architecture")
            if expected_arch is not None and ck_meta.get("model_architecture", ck_meta.get("model_family")) != expected_arch:
                raise OOFLeakageError(
                    f"Nested OOF inner checkpoint architecture mismatch for outer_fold={outer_f}, inner_fold={inner_f}."
                )
    teacher_shas = set(nested_df["teacher_checkpoint_sha256"].astype(str))
    if teacher_shas != {expected_teacher_sha}:
        raise OOFLeakageError("Nested OOF rows do not match the frozen Phase 6 teacher checkpoint identity.")
    return nested_df, audit


def attach_aligned_teacher_targets_to_student_bags(
    student_samples: list[BagTensorSample],
    student_windows_df: pd.DataFrame,
    teacher_oof_df: pd.DataFrame,
    target_ids: tuple[str, ...] = DEFAULT_TARGETS,
    min_overlap_fraction: float = 0.5,
    method: str = "overlap_weighted_mean",
    min_coverage_fraction: float = 0.5,
    enforce_min_coverage: bool = True,
) -> tuple[list[BagTensorSample], dict[str, Any]]:
    """Temporally align OOF teacher window probabilities onto student bag windows by exact window_id (Section 10.5)."""
    prob_cols = [f"prob_{t}" for t in target_ids]
    aligned = align_teacher_to_student_windows(
        teacher_oof_df,
        student_windows_df,
        prob_cols=prob_cols,
        min_overlap_fraction=min_overlap_fraction,
        method=method,
    )
    by_wid: dict[str, Any] = {str(a.student_window_id): a for a in aligned}

    enriched: list[BagTensorSample] = []
    covered_cnt = 0
    total_cnt = 0
    for b in student_samples:
        n_win = int(b.features.shape[0])
        if len(b.window_ids) != n_win:
            raise ValueError(
                f"Student instance '{b.instance_id}' missing exact window_ids (got {len(b.window_ids)}, expected {n_win})."
            )
        q_arr = np.zeros((n_win, len(target_ids)), dtype=np.float32)
        m_arr = np.zeros((n_win,), dtype=np.float32)
        for i, wid in enumerate(b.window_ids):
            a = by_wid.get(str(wid))
            total_cnt += 1
            if a is not None:
                q_arr[i] = np.asarray(a.soft_target_probs, dtype=np.float32)
                m_arr[i] = float(a.alignment_mask)
                if m_arr[i] > 0.0:
                    covered_cnt += 1
        enriched.append(
            BagTensorSample(
                instance_id=b.instance_id,
                split_group_id=b.split_group_id,
                hard_group_id=b.hard_group_id,
                session_cluster_id=b.session_cluster_id,
                split_role=b.split_role,
                development_fold=b.development_fold,
                source_cohort=b.source_cohort,
                features=b.features,
                y=b.y,
                mask=b.mask,
                weights=b.weights,
                decoded_duration_s=b.decoded_duration_s,
                possible_overlap_cross_split=b.possible_overlap_cross_split,
                teacher_soft_targets=q_arr,
                teacher_alignment_mask=m_arr,
                window_ids=b.window_ids,
                window_starts_s=b.window_starts_s,
                window_ends_s=b.window_ends_s,
                raw_windows=b.raw_windows,
                sample_rate_hz=b.sample_rate_hz,
                feature_cfg_for_aug=b.feature_cfg_for_aug,
                overlay_group_id=b.overlay_group_id,
                overlay_development_fold=b.overlay_development_fold,
                rw_stream_key=b.rw_stream_key,
                v1_split_group_id=b.v1_split_group_id,
                v1_development_fold=b.v1_development_fold,
                eval_y=b.eval_y,
                eval_mask=b.eval_mask,
            )
        )
    cov_frac = float(covered_cnt / total_cnt) if total_cnt else 0.0
    if enforce_min_coverage and cov_frac < float(min_coverage_fraction):
        raise ValueError(
            f"Distillation teacher-student window coverage {cov_frac:.4f} is below required minimum "
            f"{float(min_coverage_fraction):.4f} ({covered_cnt}/{total_cnt} windows covered)."
        )
    return enriched, {
        "alignment_method": method,
        "min_overlap_fraction": float(min_overlap_fraction),
        "min_coverage_fraction": float(min_coverage_fraction),
        "student_windows_total": total_cnt,
        "student_windows_covered": covered_cnt,
        "coverage_fraction": round(cov_frac, 4),
    }


def compare_direct_vs_distilled_student(
    base_samples: list[BagTensorSample],
    distilled_samples: list[BagTensorSample] | None,
    student_factory: Callable[[], Any],
    base_cfg: MILTrainConfig,
    output_dir: Path,
    kd_weight: float = 0.5,
    kd_temperature: float = 2.0,
    resume: bool = False,
    train_samples_override_by_fold: dict[int, list[BagTensorSample]] | None = None,
    require_nested_teacher_oof: bool = True,
    seeds: list[int] | None = None,
    data_loading_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run controlled Phase 8 comparison: direct-supervision vs otherwise matched nested-OOF-distilled student."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if float(kd_weight) > 0.0 and require_nested_teacher_oof and train_samples_override_by_fold is None:
        raise OOFLeakageError(
            "Phase 8 distillation requires nested teacher OOF predictions per outer fold "
            "(`train_samples_override_by_fold`) to prevent cross-fold leakage from outer held-out folds. "
            "Generate them with `generate-oof --nested`."
        )
    if train_samples_override_by_fold is None and distilled_samples is None:
        raise ValueError("Supply either `train_samples_override_by_fold` (nested OOF) or `distilled_samples`.")

    direct_cfg = MILTrainConfig(
        experiment_id=f"{base_cfg.experiment_id}_direct",
        model_family=base_cfg.model_family,
        pooling_mode=base_cfg.pooling_mode,
        epochs=base_cfg.epochs,
        batch_size_bags=base_cfg.batch_size_bags,
        learning_rate=base_cfg.learning_rate,
        weight_decay=base_cfg.weight_decay,
        seed=base_cfg.seed,
        spec_augment_train_only=base_cfg.spec_augment_train_only,
        augmentation_config=base_cfg.augmentation_config,
        balancing_strategy=base_cfg.balancing_strategy,
        threshold_method=base_cfg.threshold_method,
        kd_weight=0.0,
        kd_temperature=kd_temperature,
        bootstrap_replicates=base_cfg.bootstrap_replicates,
        target_ids=base_cfg.target_ids,
        checkpoint_selection_mode=base_cfg.checkpoint_selection_mode,
        inner_val_fraction=base_cfg.inner_val_fraction,
        dataset_release_id=base_cfg.dataset_release_id,
        dataset_manifest_sha256=base_cfg.dataset_manifest_sha256,
        dataset_schema_version=base_cfg.dataset_schema_version,
        split_fold_protocol=base_cfg.split_fold_protocol,
        policy_versions_and_hashes=dict(base_cfg.policy_versions_and_hashes),
        preprocessing_config=dict(base_cfg.preprocessing_config),
        model_config=dict(base_cfg.model_config),
        source_teacher_oof_sha256=None,
        training_windows_per_bag=base_cfg.training_windows_per_bag,
        device=base_cfg.device,
        grouping_overlay_version=base_cfg.grouping_overlay_version,
        overlay_manifest_sha256=base_cfg.overlay_manifest_sha256,
        group_key=base_cfg.group_key,
        fold_col=base_cfg.fold_col,
        primary_metric=base_cfg.primary_metric,
        threshold_source=base_cfg.threshold_source,
    )
    kd_cfg = MILTrainConfig(
        experiment_id=f"{base_cfg.experiment_id}_distilled",
        model_family=base_cfg.model_family,
        pooling_mode=base_cfg.pooling_mode,
        epochs=base_cfg.epochs,
        batch_size_bags=base_cfg.batch_size_bags,
        learning_rate=base_cfg.learning_rate,
        weight_decay=base_cfg.weight_decay,
        seed=base_cfg.seed,
        spec_augment_train_only=base_cfg.spec_augment_train_only,
        augmentation_config=base_cfg.augmentation_config,
        balancing_strategy=base_cfg.balancing_strategy,
        threshold_method=base_cfg.threshold_method,
        kd_weight=float(kd_weight),
        kd_temperature=float(kd_temperature),
        bootstrap_replicates=base_cfg.bootstrap_replicates,
        target_ids=base_cfg.target_ids,
        checkpoint_selection_mode=base_cfg.checkpoint_selection_mode,
        inner_val_fraction=base_cfg.inner_val_fraction,
        dataset_release_id=base_cfg.dataset_release_id,
        dataset_manifest_sha256=base_cfg.dataset_manifest_sha256,
        dataset_schema_version=base_cfg.dataset_schema_version,
        split_fold_protocol=base_cfg.split_fold_protocol,
        policy_versions_and_hashes=dict(base_cfg.policy_versions_and_hashes),
        preprocessing_config=dict(base_cfg.preprocessing_config),
        model_config=dict(base_cfg.model_config),
        source_teacher_oof_sha256=base_cfg.source_teacher_oof_sha256,
        training_windows_per_bag=base_cfg.training_windows_per_bag,
        device=base_cfg.device,
        grouping_overlay_version=base_cfg.grouping_overlay_version,
        overlay_manifest_sha256=base_cfg.overlay_manifest_sha256,
        group_key=base_cfg.group_key,
        fold_col=base_cfg.fold_col,
        primary_metric=base_cfg.primary_metric,
        threshold_source=base_cfg.threshold_source,
    )

    seed_list = [int(s) for s in seeds] if seeds else [int(base_cfg.seed)]
    if len(seed_list) > 1:
        direct_res = run_multi_seed_mil_cv(
            base_samples, student_factory, direct_cfg, seed_list, output_dir / "direct", resume=resume, data_loading_report=data_loading_report
        )
        kd_res = run_multi_seed_mil_cv(
            base_samples if train_samples_override_by_fold is not None else (distilled_samples or []),
            student_factory,
            kd_cfg,
            seed_list,
            output_dir / "distilled",
            resume=resume,
            train_samples_override_by_fold=train_samples_override_by_fold,
            data_loading_report=data_loading_report,
        )
    else:
        direct_res = run_mil_cross_validation(
            base_samples, student_factory, direct_cfg, output_dir / "direct", resume=resume, data_loading_report=data_loading_report
        )
        kd_res = run_mil_cross_validation(
            base_samples if train_samples_override_by_fold is not None else (distilled_samples or []),
            student_factory,
            kd_cfg,
            output_dir / "distilled",
            resume=resume,
            train_samples_override_by_fold=train_samples_override_by_fold,
            data_loading_report=data_loading_report,
        )

    direct_oof = pd.read_parquet(direct_res["oof_predictions_path"])
    kd_oof = pd.read_parquet(kd_res["oof_predictions_path"])
    merged = kd_oof.merge(
        direct_oof[["instance_id", "target_id", "prob"]].rename(columns={"prob": "direct_prob"}),
        on=["instance_id", "target_id"],
        how="left",
        validate="one_to_one",
    )
    if merged["direct_prob"].isna().any():
        raise ValueError("Direct vs distilled student comparison has mismatched OOF row keys.")
    paired = paired_cluster_bootstrap_delta_ap(
        merged,
        model_prob_col="prob",
        baseline_prob_col="direct_prob",
        replicates=base_cfg.bootstrap_replicates,
        seed=seed_list[0],
    )
    distill_supported = bool(paired.get("status") == "ok" and float(paired.get("delta_ci_low", -1.0)) > 0.0)
    comp = {
        "direct_macro_ap": direct_res["macro_average_precision"],
        "distilled_macro_ap": kd_res["macro_average_precision"],
        "direct_within_xc_macro_ap": direct_res.get("within_xc_macro_average_precision"),
        "distilled_within_xc_macro_ap": kd_res.get("within_xc_macro_average_precision"),
        "direct_thresholds_oof": direct_res.get("deployment_thresholds_oof", direct_res.get("thresholds_oof")),
        "distilled_thresholds_oof": kd_res.get("deployment_thresholds_oof", kd_res.get("thresholds_oof")),
        "threshold_source": direct_res.get("threshold_source"),
        "pooled_is_headline_metric": False,
        "folds": direct_res["folds"],
        "seeds": seed_list,
        "n_seeds": len(seed_list),
        "nested_teacher_oof_used": bool(train_samples_override_by_fold is not None),
        "dataset_release_id": base_cfg.dataset_release_id,
        "dataset_manifest_sha256": base_cfg.dataset_manifest_sha256,
        "dataset_schema_version": base_cfg.dataset_schema_version,
        "grouping_overlay_version": base_cfg.grouping_overlay_version,
        "overlay_manifest_sha256": base_cfg.overlay_manifest_sha256,
        "group_key": base_cfg.group_key,
        "fold_col": base_cfg.fold_col,
        "source_teacher_oof_sha256": base_cfg.source_teacher_oof_sha256,
        "paired_delta_distilled_minus_direct": paired,
        "distillation_statistically_supported": distill_supported,
        "kd_weight": float(kd_weight),
        "kd_temperature": float(kd_temperature),
        "locked_test_accessed": False,
        "note": "Distillation is NOT assumed to help; adopt only when paired cluster-bootstrap evidence supports it.",
    }
    atomic_write_json(output_dir / "direct_vs_distilled_comparison.json", comp)
    return comp
