"""Phases 6, 7 & 8: Research teacher selection, OOF prediction generation/audit, and direct vs distilled student."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from biocase_training.distillation.oof_align import (
    OOFLeakageError,
    align_teacher_to_student_windows,
    audit_nested_oof_teacher_predictions,
    audit_oof_teacher_predictions,
    derive_expected_fit_groups_by_fold,
)
from biocase_training.evaluation.metrics import (
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
)
from biocase_training.labels.policy import DEFAULT_TARGETS, SelectionPolicy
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


def select_research_teacher(
    candidates: list[dict[str, Any]],
    selection_policy: SelectionPolicy,
    output_dir: Path,
    dataset_release_id: str | None = None,
    dataset_manifest_sha256: str | None = None,
    dataset_schema_version: str | None = None,
    selection_policy_sha256: str | None = None,
    candidate_sources: list[dict[str, str]] | None = None,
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

    for c in candidates:
        name = str(c.get("experiment_id", "unknown"))
        macro_ap = c.get("macro_average_precision")
        n_seeds = int(c.get("n_seeds", 1))
        paired = c.get("shortcut_comparison", {})
        gate = evaluate_shortcut_gate(
            paired,
            practical_delta_macro_ap=margin,
            require_ci_lower_above_margin=req_ci,
        )
        reasons: list[str] = []
        if macro_ap is None:
            reasons.append("missing_macro_average_precision")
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

        is_ok = len(reasons) == 0
        rec = {
            "experiment_id": name,
            "model_family": str(c.get("model_family", "")),
            "macro_average_precision": macro_ap,
            "n_seeds": n_seeds,
            "model_size_params": int(c.get("model_size_params", 0)),
            "shortcut_gate": gate,
            "qualified": is_ok,
            "disqualification_reasons": reasons,
        }
        evaluations.append(rec)
        if is_ok:
            qualified.append(rec)

    # Sort qualified deterministically: highest macro-AP, then smaller model_size_params, then lexicographic ID
    qualified.sort(key=lambda r: (-(float(r["macro_average_precision"] or 0.0)), int(r["model_size_params"]), str(r["experiment_id"])))
    selected = qualified[0] if qualified else None

    result = {
        "status": "teacher_selected" if selected else "no_qualified_teacher",
        "selected_teacher": selected,
        "dataset_release_id": dataset_release_id,
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "dataset_schema_version": dataset_schema_version,
        "selection_policy_sha256": selection_policy_sha256,
        "candidate_sources": list(candidate_sources) if candidate_sources else [],
        "selection_criteria": {
            "primary_metric": selection_policy.primary_metric,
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
) -> dict[str, Any]:
    """Generate genuine OOF window predictions directly from each fold's verified best_model.pt (Phase 7).

    - Derives expected training/held-out groups directly from frozen `split_assignments_df` folds
      (NEVER trusts an external JSON file alone).
    - Verifies each fold's `best_model.pt` SHA-256 AND compares the checkpoint's recorded
      `train_split_groups` / `val_split_groups` / `held_out_fold` metadata against the frozen folds.
    - Cross-checks optional `fit_groups_by_fold` if supplied and rejects any mismatch.
    - Runs inference STRICTLY on held-out fold validation bags with exact Dataset v1 window IDs/timestamps.
    """
    import json
    import torch

    from biocase_training.evaluation.metrics import assert_locked_test_excluded
    from biocase_training.training.mil_runner import _predict_bags

    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in samples]), "generate_fitted_teacher_oof_from_folds")

    expected_fit_by_fold, expected_val_by_fold = derive_expected_fit_groups_by_fold(split_assignments_df)
    folds = sorted({int(b.development_fold) for b in samples if int(b.development_fold) >= 0})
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
        tr_samples = [b for b in samples if int(b.development_fold) != f]
        va_samples = [b for b in samples if int(b.development_fold) == f]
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
        expected_sample_val_groups = {str(b.split_group_id) for b in va_samples}
        if ck_val_groups != expected_sample_val_groups:
            raise OOFLeakageError(
                f"Fold {f} checkpoint val_split_groups disagrees with expected validation samples "
                f"(checkpoint={len(ck_val_groups)} vs expected={len(expected_sample_val_groups)})."
            )

        expected_sample_fit_groups = {str(b.split_group_id) for b in tr_samples}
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
                    "window_index": int(w_i),
                    "start_s": float(b.window_starts_s[w_i]),
                    "end_s": float(b.window_ends_s[w_i]),
                    "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
                    "fitted_head_sha256": actual_sha,
                    "is_zero_shot_native": False,
                }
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
    expected_fit_by_fold, _ = derive_expected_fit_groups_by_fold(split_assignments_df)
    audit_oof_teacher_predictions(
        oof_df,
        split_assignments_df,
        teacher_fit_groups_by_fold=expected_fit_by_fold,
        is_zero_shot_native=is_zs,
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
    if "development_fold" in split_assignments_df.columns:
        sa_folds = split_assignments_df[["instance_id", "development_fold"]].rename(
            columns={"development_fold": "frozen_fold"}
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
    return data


def generate_nested_teacher_oof_for_distillation(
    samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    base_cfg: MILTrainConfig,
    teacher_checkpoint_sha256: str,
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
    from biocase_training.training.mil_runner import _predict_bags

    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in samples]), "generate_nested_teacher_oof_for_distillation")
    outer_folds = sorted({int(b.development_fold) for b in samples if int(b.development_fold) >= 0})
    if len(outer_folds) < 3:
        raise ValueError(
            f"Nested teacher OOF distillation requires >= 3 development folds "
            f"(1 outer held-out + >= 2 inner folds); found {outer_folds}."
        )

    rows: list[dict[str, Any]] = []
    fit_groups_by_outer_inner: dict[str, dict[str, list[str]]] = {}
    head_shas_by_outer_inner: dict[str, dict[str, str]] = {}
    audits_by_outer: dict[str, Any] = {}

    for outer_f in outer_folds:
        outer_pool = [b for b in samples if int(b.development_fold) != outer_f]
        inner_folds = sorted({int(b.development_fold) for b in outer_pool if int(b.development_fold) >= 0})
        fg_inner: dict[int, set[str]] = {}
        fit_groups_by_outer_inner[str(outer_f)] = {}
        head_shas_by_outer_inner[str(outer_f)] = {}
        outer_rows: list[dict[str, Any]] = []

        for inner_f in inner_folds:
            tr_in = [b for b in outer_pool if int(b.development_fold) != inner_f]
            va_in = [b for b in outer_pool if int(b.development_fold) == inner_f]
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
            payload = torch.load(str(best_p), map_location="cpu", weights_only=False)
            model = model_factory()
            model.load_state_dict(payload["model_state_dict"])
            _, _, win_probs = _predict_bags(model, va_in, batch_size=batch_size, require_window_logits=True)

            fg_inner[inner_f] = set(tr_res["train_split_groups"])
            fit_groups_by_outer_inner[str(outer_f)][str(inner_f)] = sorted(fg_inner[inner_f])
            head_shas_by_outer_inner[str(outer_f)][str(inner_f)] = head_sha

            for b, wp in zip(va_in, win_probs):
                if wp is None:
                    raise ValueError(f"Missing window predictions for '{b.instance_id}' in nested OOF.")
                n_w = int(wp.shape[0])
                if len(b.window_ids) != n_w or len(b.window_starts_s) != n_w or len(b.window_ends_s) != n_w:
                    raise ValueError(f"Instance '{b.instance_id}' missing exact window IDs/timestamps in nested OOF.")
                for w_i in range(n_w):
                    rw: dict[str, Any] = {
                        "window_id": str(b.window_ids[w_i]),
                        "instance_id": b.instance_id,
                        "outer_fold": int(outer_f),
                        "inner_fold": int(inner_f),
                        "development_fold": int(inner_f),
                        "window_index": int(w_i),
                        "start_s": float(b.window_starts_s[w_i]),
                        "end_s": float(b.window_ends_s[w_i]),
                        "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
                        "fitted_head_sha256": head_sha,
                        "is_zero_shot_native": False,
                    }
                    for c, tid in enumerate(target_ids):
                        rw[f"prob_{tid}"] = float(wp[w_i, c])
                    outer_rows.append(rw)

        outer_df = pd.DataFrame(outer_rows)
        aud = audit_nested_oof_teacher_predictions(
            outer_df,
            split_assignments_df,
            outer_fold=outer_f,
            teacher_fit_groups_by_inner_fold=fg_inner,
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
        "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
        "outer_folds": outer_folds,
        "rows_audited": int(len(nested_df)),
        "unique_instances": int(nested_df["instance_id"].nunique()),
        "fit_groups_by_outer_inner": fit_groups_by_outer_inner,
        "fitted_head_sha256_by_outer_inner": head_shas_by_outer_inner,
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

    nested_df = pd.read_parquet(nested_oof_path)
    fg_oi = audit.get("fit_groups_by_outer_inner")
    if not isinstance(fg_oi, dict) or not fg_oi:
        raise OOFLeakageError("Nested OOF audit missing fit_groups_by_outer_inner provenance.")
    for outer_f in sorted(int(f) for f in nested_df["outer_fold"].unique()):
        inner_map_raw = fg_oi.get(str(outer_f))
        if not isinstance(inner_map_raw, dict) or not inner_map_raw:
            raise OOFLeakageError(f"Nested OOF audit missing inner fit groups for outer_fold={outer_f}.")
        inner_map = {int(k): {str(g) for g in v} for k, v in inner_map_raw.items()}
        audit_nested_oof_teacher_predictions(nested_df, split_assignments_df, outer_fold=outer_f, teacher_fit_groups_by_inner_fold=inner_map)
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
        source_teacher_oof_sha256=None,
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
        source_teacher_oof_sha256=base_cfg.source_teacher_oof_sha256,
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
        "folds": direct_res["folds"],
        "seeds": seed_list,
        "n_seeds": len(seed_list),
        "nested_teacher_oof_used": bool(train_samples_override_by_fold is not None),
        "dataset_release_id": base_cfg.dataset_release_id,
        "dataset_manifest_sha256": base_cfg.dataset_manifest_sha256,
        "dataset_schema_version": base_cfg.dataset_schema_version,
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
