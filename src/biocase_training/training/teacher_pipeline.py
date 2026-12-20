"""Phases 6, 7 & 8: Research teacher selection, OOF prediction generation/audit, and direct vs distilled student."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from biocase_training.distillation.oof_align import align_teacher_to_student_windows, audit_oof_teacher_predictions
from biocase_training.evaluation.metrics import (
    evaluate_shortcut_gate,
    paired_cluster_bootstrap_delta_ap,
)
from biocase_training.labels.policy import DEFAULT_TARGETS, SelectionPolicy
from biocase_training.registry.run_registry import atomic_write_json, atomic_write_text, sha256_file
from biocase_training.training.mil_runner import BagTensorSample, MILTrainConfig, run_mil_cross_validation


def select_research_teacher(
    candidates: list[dict[str, Any]],
    selection_policy: SelectionPolicy,
    output_dir: Path,
) -> dict[str, Any]:
    """Select the research teacher using strictly pre-registered development-only rules (Phase 6).

    If no candidate passes the shortcut gate and support criteria, reports `no_qualified_teacher`
    rather than weakening criteria post-hoc.
    """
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
        "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
        "fitted_head_sha256": str(fitted_head_sha256) if not is_zero_shot_native else None,
    }
    atomic_write_json(output_dir / "oof_teacher_audit.json", res)
    return res


def generate_fitted_teacher_oof_from_folds(
    samples: list[BagTensorSample],
    model_factory: Callable[[], Any],
    fold_checkpoints_dir: Path,
    fit_groups_by_fold: dict[int, set[str]],
    teacher_checkpoint_sha256: str,
    split_assignments_df: pd.DataFrame,
    output_dir: Path,
    target_ids: tuple[str, ...] = DEFAULT_TARGETS,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Generate genuine OOF window predictions directly from each fold's verified best_model.pt (Phase 7).

    - Loads each fold's `best_model.pt`, verifies its recorded SHA-256 & provenance, and runs inference
      STRICTLY on held-out fold validation bags (zero locked_test access, zero artificial timestamps).
    - Records actual per-fold `fitted_head_sha256` and audits zero split_group_id leakage.
    """
    import json
    import torch

    from biocase_training.evaluation.metrics import assert_locked_test_excluded
    from biocase_training.training.mil_runner import _predict_bags

    output_dir.mkdir(parents=True, exist_ok=True)
    assert_locked_test_excluded(pd.Series([b.split_role for b in samples]), "generate_fitted_teacher_oof_from_folds")

    folds = sorted({int(b.development_fold) for b in samples if int(b.development_fold) >= 0})
    all_rows: list[dict[str, Any]] = []
    head_shas_by_fold: dict[str, str] = {}

    for f in folds:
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

        model = model_factory()
        payload = torch.load(str(best_p), map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"])

        va_samples = [b for b in samples if int(b.development_fold) == f]
        if not va_samples:
            continue
        _, _, win_probs = _predict_bags(model, va_samples, batch_size=batch_size)
        for b, wp in zip(va_samples, win_probs):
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
        teacher_fit_groups_by_fold=fit_groups_by_fold,
        is_zero_shot_native=False,
    )
    out_p = output_dir / "oof_teacher_predictions.parquet"
    oof_df.to_parquet(out_p, index=False)
    res = {
        **audit,
        "oof_teacher_path": str(out_p),
        "oof_teacher_sha256": sha256_file(out_p),
        "teacher_checkpoint_sha256": str(teacher_checkpoint_sha256),
        "fitted_head_sha256_by_fold": head_shas_by_fold,
    }
    atomic_write_json(output_dir / "oof_teacher_audit.json", res)
    return res


def attach_aligned_teacher_targets_to_student_bags(
    student_samples: list[BagTensorSample],
    student_windows_df: pd.DataFrame,
    teacher_oof_df: pd.DataFrame,
    target_ids: tuple[str, ...] = DEFAULT_TARGETS,
    min_overlap_fraction: float = 0.5,
    method: str = "overlap_weighted_mean",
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
            )
        )
    return enriched, {
        "alignment_method": method,
        "min_overlap_fraction": float(min_overlap_fraction),
        "student_windows_total": total_cnt,
        "student_windows_covered": covered_cnt,
        "coverage_fraction": round(float(covered_cnt / total_cnt), 4) if total_cnt else 0.0,
    }


def compare_direct_vs_distilled_student(
    base_samples: list[BagTensorSample],
    distilled_samples: list[BagTensorSample],
    student_factory: Callable[[], Any],
    base_cfg: MILTrainConfig,
    output_dir: Path,
    kd_weight: float = 0.5,
    kd_temperature: float = 2.0,
    resume: bool = False,
) -> dict[str, Any]:
    """Run controlled Phase 8 comparison: direct-supervision vs otherwise matched OOF-distilled student."""
    output_dir.mkdir(parents=True, exist_ok=True)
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
        kd_weight=0.0,
        kd_temperature=kd_temperature,
        bootstrap_replicates=base_cfg.bootstrap_replicates,
        target_ids=base_cfg.target_ids,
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
        kd_weight=float(kd_weight),
        kd_temperature=float(kd_temperature),
        bootstrap_replicates=base_cfg.bootstrap_replicates,
        target_ids=base_cfg.target_ids,
    )

    direct_res = run_mil_cross_validation(base_samples, student_factory, direct_cfg, output_dir / "direct", resume=resume)
    kd_res = run_mil_cross_validation(distilled_samples, student_factory, kd_cfg, output_dir / "distilled", resume=resume)

    direct_oof = pd.read_parquet(direct_res["oof_predictions_path"])
    kd_oof = pd.read_parquet(kd_res["oof_predictions_path"])
    merged = kd_oof.merge(
        direct_oof[["instance_id", "target_id", "prob"]].rename(columns={"prob": "direct_prob"}),
        on=["instance_id", "target_id"],
        how="inner",
    )
    paired = paired_cluster_bootstrap_delta_ap(
        merged,
        model_prob_col="prob",
        baseline_prob_col="direct_prob",
        replicates=base_cfg.bootstrap_replicates,
        seed=base_cfg.seed,
    )
    distill_supported = bool(paired.get("status") == "ok" and float(paired.get("delta_ci_low", -1.0)) > 0.0)
    comp = {
        "direct_macro_ap": direct_res["macro_average_precision"],
        "distilled_macro_ap": kd_res["macro_average_precision"],
        "paired_delta_distilled_minus_direct": paired,
        "distillation_statistically_supported": distill_supported,
        "kd_weight": float(kd_weight),
        "kd_temperature": float(kd_temperature),
        "locked_test_accessed": False,
        "note": "Distillation is NOT assumed to help; adopt only when paired cluster-bootstrap evidence supports it.",
    }
    atomic_write_json(output_dir / "direct_vs_distilled_comparison.json", comp)
    return comp
