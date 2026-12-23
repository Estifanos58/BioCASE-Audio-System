"""Generate unapproved development-only fold candidates without activating them."""
import argparse
import hashlib
import json
from pathlib import Path

from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.data.stratified_candidates import allocate_stratified, development_groups
from biocase_training.labels.policy import DEFAULT_TARGETS, derive_training_masks, load_development_cv_policy, load_training_label_policy
from biocase_training.registry.run_registry import get_git_commit, get_training_code_fingerprint, is_git_dirty, sha256_file
from biocase_training.release.development_reader import DevelopmentAuditReader
from biocase_training.shortcuts.baselines import check_xc_fold_support, xc_fold_support
from biocase_training.training.trainer import resolve_effective_overlay_dir, verify_all_training_gates


def write_json(path: Path, value: dict) -> None:
    """Use identical UTF-8 bytes on all operating systems."""
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf8"))


def phase15_global_support(manifest, fold_col, n_folds, label_policy, cv_policy):
    """Reproduce the Phase 1.5 all-cohort support filters and hour accounting."""
    dev = manifest[manifest["split_role"].isin(["train", "validation"])
                   & manifest["formal_use_status"].eq("permitted")].copy()
    if label_policy.incomplete_screen_policy != "retain_disclose":
        dev = dev[dev["contamination_screen_complete"].astype(bool)]
    if label_policy.unknown_provenance_policy == "exclude":
        dev = dev[~dev["provenance_is_unknown"].astype(bool)]
    if label_policy.cross_split_overlap_policy == "exclude":
        dev = dev[~dev["possible_overlap_cross_split"].astype(bool)]
    rows, failures = [], []
    for target in DEFAULT_TARGETS:
        target_rows = dev[dev["target_id"].eq(target)]
        for fold in range(n_folds):
            for partition, part in (("validation", target_rows[target_rows[fold_col].eq(fold)]),
                                    ("training", target_rows[~target_rows[fold_col].eq(fold)])):
                pos = part[part["target_state"].eq("1")]
                neg = part[part["bag_state"].eq("0") & part["clean_negative_eligible"]]
                row = {"target_id": target, "fold": fold, "partition": partition,
                       "pos_groups": int(pos["overlay_group_id"].nunique()),
                       "clean_neg_groups": int(neg["overlay_group_id"].nunique()),
                       "pos_hours": float(pos["decoded_duration_s"].fillna(0).sum() / 3600),
                       "clean_neg_hours": float(neg["hard_group_rep_duration_s"].fillna(0).sum() / 3600)}
                rows.append(row)
                if (row["pos_groups"] < cv_policy.minimum_positive_groups_per_target_fold
                        or row["clean_neg_groups"] < cv_policy.minimum_negative_groups_per_target_fold
                        or row["pos_hours"] < cv_policy.minimum_positive_hours_per_target_fold
                        or row["clean_neg_hours"] < cv_policy.minimum_negative_hours_per_target_fold):
                    failures.append(f"Phase 1.5 global support below floor: {target} fold {fold} {partition}")
    return rows, failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, default=Path("configs/training/v2_xc_primary"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    reader = DevelopmentAuditReader(args.release_root)
    output = args.output_dir.resolve()
    if output.exists() or output.is_relative_to(reader.release_root) or output.is_relative_to(Path("releases").resolve()):
        raise ValueError("Use a new output directory outside the dataset and approved releases.")
    info = reader.preflight()
    cv, _ = load_development_cv_policy(args.policy_dir / "development_cv_policy.yaml", require_approved=True)
    if not cv.uses_grouping_overlay():
        raise ValueError("The approved v2 overlay is required.")
    hashes = verify_all_training_gates(args.policy_dir, info.run_id, info.schema_version,
                                       phase="phase_4_task_trained", require_pretrained_checkpoint=False)
    overlay = resolve_effective_overlay_dir(None, cv, command_name="candidate study")
    manifest = build_recording_target_manifest(reader, overlay_dir=overlay,
                                               expected_parent_manifest_sha256=info.manifest_sha256)
    groups = development_groups(manifest)
    lp, _ = load_training_label_policy(args.policy_dir / "training_label_policy.yaml", require_approved=True)
    masks = derive_training_masks(manifest, lp, role_filter="eval_only", apply_training_cohort_scope=True)
    eligible = masks[masks["training_loss_mask"] > 0].copy()
    eligible = eligible[eligible["source_cohort"].eq("xeno-canto")].copy()
    p, n = cv.minimum_within_xc_positive_groups_per_target_fold, cv.minimum_within_xc_negative_groups_per_target_fold
    if p is None or n is None:
        raise ValueError("Approved XC floors are required.")
    provenance = {
        "source_git_commit": get_git_commit(), "source_git_dirty": is_git_dirty(),
        "code_fingerprint": get_training_code_fingerprint(), "dataset_release_id": info.run_id,
        "dataset_manifest_sha256": info.manifest_sha256, "dataset_schema_version": info.schema_version,
        "approved_overlay_sha256": cv.overlay_manifest_sha256, "policy_versions_and_hashes": hashes,
        "method_document_sha256_normalized_lf": hashlib.sha256(
            Path("docs/group_stratified_candidate_method.md").read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
    }
    output.mkdir(parents=True)
    current = xc_fold_support(eligible, "overlay_group_id", "overlay_development_fold", DEFAULT_TARGETS)
    current_fail = check_xc_fold_support(current, p, n, DEFAULT_TARGETS)
    report = {"status": "UNAPPROVED", "active": False, "provenance": provenance,
              "approved_support": current, "approved_failures": current_fail, "candidates": {}}
    def cohort_counts(frame, fold):
        return (frame[["instance_id", "overlay_group_id", "source_cohort", fold]].drop_duplicates()
                .groupby([fold, "source_cohort"], sort=True)
                .agg(recordings=("instance_id", "nunique"), groups=("overlay_group_id", "nunique"))
                .reset_index().to_dict("records"))

    report["approved_cohort_distribution"] = cohort_counts(manifest, "overlay_development_fold")
    for k in (5, 4):
        folder = output / f"candidate_{k}_fold"
        folder.mkdir()
        entry = {"status": "UNAPPROVED", "active": False, "n_folds": k, "seed": 202604}
        try:
            mapping = allocate_stratified(groups, eligible, n_folds=k, min_positive=p, min_negative=n)
            path = folder / "group_folds.csv"
            mapping.to_csv(path, index=False, lineterminator="\n")
            joined = eligible.merge(mapping[["overlay_group_id", "candidate_fold"]],
                                    on="overlay_group_id", validate="many_to_one")
            if len(joined) != len(eligible):
                raise ValueError("Candidate lost eligible rows.")
            all_records = manifest.merge(mapping[["overlay_group_id", "candidate_fold"]],
                                         on="overlay_group_id", validate="many_to_one")
            if (len(all_records) != len(manifest) or all_records["candidate_fold"].isna().any()
                    or all_records.groupby("instance_id")["candidate_fold"].nunique().gt(1).any()
                    or all_records.groupby("overlay_group_id")["candidate_fold"].nunique().gt(1).any()):
                raise ValueError("Candidate coverage or group integrity failed.")
            support = xc_fold_support(joined, "overlay_group_id", "candidate_fold", DEFAULT_TARGETS, n_folds=k)
            failures = check_xc_fold_support(support, p, n, DEFAULT_TARGETS, n_folds=k)
            global_support, global_failures = phase15_global_support(all_records, "candidate_fold", k, lp, cv)
            failures.extend(global_failures)
            for row in support:
                if (row["pos_hours"] < cv.minimum_positive_hours_per_target_fold
                        or row["clean_neg_hours"] < cv.minimum_negative_hours_per_target_fold):
                    failures.append(f"Hours below approved floors: {row['target_id']} fold {row['development_fold']} {row['partition']}")
            support_path = folder / "support.json"
            write_json(support_path, {"support": support, "global_support": global_support, "failures": failures})
            entry.update(group_folds_sha256=sha256_file(path), support_sha256=sha256_file(support_path),
                         groups_total=len(mapping), group_splits=0, support=support, failures=failures,
                         groups_moved=int(mapping["overlay_development_fold"].ne(mapping["candidate_fold"]).sum()),
                         cohort_distribution=cohort_counts(all_records, "candidate_fold"),
                         passes_support=not failures)
        except ValueError as exc:
            entry.update(passes_support=False, failures=[str(exc)])
        candidate_manifest = {"status": "UNAPPROVED", "active": False, "owner_approved": False,
                              "n_folds": k, "seed": 202604, "provenance": provenance,
                              "algorithm": "signature_integer_balance_lexicographic_v1",
                              **{key: entry[key] for key in ("group_folds_sha256", "support_sha256", "passes_support", "failures") if key in entry}}
        mp = folder / "candidate_manifest.json"
        write_json(mp, candidate_manifest)
        entry["candidate_manifest_sha256"] = sha256_file(mp)
        report["candidates"][str(k)] = entry
    report["recommendation"] = ("five_fold_candidate_for_owner_review" if report["candidates"]["5"]["passes_support"]
                                 else "four_fold_candidate_for_owner_review" if report["candidates"]["4"]["passes_support"]
                                 else "two_species_fallback_for_owner_review")
    write_json(output / "comparison.json", report)
    lines = ["# Unapproved development fold comparison", "", f"Recommendation: **{report['recommendation']}**.",
             "", "All counts use policy-eligible XC groups. Each row lists positive and clean-negative groups. "
             "Training is the complement of the indicated validation fold.", "",
             "| Allocation | Target | Fold | Validation + / − | Training + / − | Validation hours + / − |",
             "|---|---|---:|---:|---:|---:|"]
    for name, rows in [("Approved five", current)] + [
        (f"Candidate {k}", v.get("support", [])) for k, v in report["candidates"].items()
    ]:
        by_key = {(r["target_id"], r["development_fold"], r["partition"]): r for r in rows}
        for r in rows:
            if r["partition"] != "validation":
                continue
            t = by_key[(r["target_id"], r["development_fold"], "training")]
            lines.append(f"| {name} | {r['target_id']} | {r['development_fold']} | {r['pos_groups']} / {r['clean_neg_groups']} "
                         f"| {t['pos_groups']} / {t['clean_neg_groups']} | {r['pos_hours']:.4f} / {r['clean_neg_hours']:.4f} |")
    (output / "comparison.md").write_bytes(("\n".join(lines) + "\n").encode("utf8"))
    print(report["recommendation"])


if __name__ == "__main__":
    main()
