"""Package and audit the fixed PR #6 candidate. Never allocate or train models."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from generate_stratified_candidates import phase15_global_support

from biocase_training.data.candidate_validation import validate_fixed_assignment, verify_candidate_rows
from biocase_training.data.grouping_overlay import load_grouping_overlay
from biocase_training.data.manifests import build_recording_target_manifest
from biocase_training.data.stratified_candidates import development_groups
from biocase_training.labels.policy import DEFAULT_TARGETS, derive_training_masks
from biocase_training.labels.policy import (
    load_cross_target_policy, load_development_cv_policy, load_exposure_policy,
    load_selection_policy, load_shortcut_policy, load_training_label_policy,
)
from biocase_training.registry.run_registry import get_git_commit, get_training_code_fingerprint, is_git_dirty, sha256_file
from biocase_training.release.development_reader import DevelopmentAuditReader
from biocase_training.shortcuts.baselines import (
    build_phase_1_5_data_adequacy_report, check_xc_fold_support,
    run_task_matched_shortcut_baseline, xc_fold_support,
)
from biocase_training.shortcuts.suite import SPECS, SUITE_ID, load_suite, validate_policy_features, write_suite
from biocase_training.training.mil_runner import build_baseline_oof_audit
from biocase_training.training.trainer import verify_all_training_gates

PARENT = Path("releases/grouping_overlay_v2_0_0")
ACTIVE = Path("configs/training/v2_xc_primary")
FIXED = Path("reports/model_training/stratified_candidates/candidate_5_fold")
OUTPUT = Path("proposals/biocase_v2_1_0")
PARENT_SHA = "3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86"
DATA_SHA = "bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f"
ASSIGN_SHA = "b5fe9115d022c62f8c78adef38fe8a88abf47fdee71eabd16c0294867cdaf15e"
FIXED_SHA = "3a8dcb4b19233a0663f9842c90f41b74f61bf8c6af707e6753ac912d7d84bdcf"
RELEASE = "run_20261220T071549Z"
POLICIES = ("training_label_policy", "development_cv_policy", "selection_policy",
            "shortcut_policy", "exposure_policy", "cross_target_experiment_policy")


def write_json(path, value):
    path.write_bytes((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def require_hash(path, expected):
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")


def make_policies(folder, overlay_sha):
    folder.mkdir()
    hashes = {}
    for name in POLICIES:
        raw = yaml.safe_load((ACTIVE / f"{name}.yaml").read_text(encoding="utf8"))
        raw["metadata"].update(version="2.1.0", owner_approved=False, approved_by=None, approval_date=None,
            rationale=("Unapproved proposal for label-stratified five-fold development CV over unchanged "
                       "indivisible overlay groups. All other policy decisions remain as in v2.0.0."))
        if name == "development_cv_policy":
            raw.update(grouping_overlay_path=(OUTPUT / "grouping_overlay").as_posix(),
                       grouping_overlay_version="2.1.0", overlay_manifest_sha256=overlay_sha)
        if name == "selection_policy":
            raw["grouping_overlay_version"] = "2.1.0"
        path = folder / f"{name}.yaml"
        path.write_bytes(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True).encode())
        hashes[name] = sha256_file(path)
        parent = yaml.safe_load((ACTIVE / f"{name}.yaml").read_text(encoding="utf8"))
        strip = lambda d: {k: v for k, v in d.items() if k != "metadata" and
            not (name == "development_cv_policy" and k in {"grouping_overlay_path", "grouping_overlay_version", "overlay_manifest_sha256"})
            and not (name == "selection_policy" and k == "grouping_overlay_version")}
        if strip(raw) != strip(parent):
            raise ValueError(f"Unexpected policy change: {name}")
    for name, loader in (("training_label_policy", load_training_label_policy),
                         ("development_cv_policy", load_development_cv_policy),
                         ("selection_policy", load_selection_policy), ("shortcut_policy", load_shortcut_policy),
                         ("exposure_policy", load_exposure_policy)):
        policy, _ = loader(folder / f"{name}.yaml", require_approved=False)
        if policy.metadata.owner_approved:
            raise ValueError("Candidate policy unexpectedly approved.")
    cross, _ = load_cross_target_policy(folder / "cross_target_experiment_policy.yaml", require_approved_if_enabled=False)
    if cross.enabled or cross.metadata.owner_approved:
        raise ValueError("Cross-target experiment must remain disabled and unapproved.")
    return hashes


def composition(manifest, reader):
    records = manifest.drop_duplicates("instance_id").copy()
    metadata = reader.read_table("facts/source_metadata.parquet", columns=["instance_id", "recordist"])
    records = records.merge(metadata, on="instance_id", how="left", validate="one_to_one")
    out = []
    for (fold, cohort), g in records.groupby(["overlay_development_fold", "source_cohort"], sort=True):
        sizes = g.groupby("overlay_group_id").size()
        n = int(len(g))
        out.append({"fold": int(fold), "cohort": str(cohort), "recordings": n, "groups": len(sizes),
            "hours": float(g.decoded_duration_s.sum() / 3600), "largest_group": int(sizes.max()),
            "top_five_group_share": float(sizes.nlargest(5).sum() / n),
            "effective_groups_by_recording_count": float(n*n / (sizes*sizes).sum()),
            "recordists": int(g.recordist.dropna().astype(str).replace("", pd.NA).nunique()),
            "recordist_missing": int((g.recordist.isna() | g.recordist.astype(str).str.strip().eq("")).sum()),
            "session_groups": int(g.overlay_xc_session_group_id.nunique())})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-root", type=Path, required=True)
    args = parser.parse_args()
    if OUTPUT.exists() or OUTPUT.resolve().is_relative_to(args.release_root.resolve()):
        raise ValueError("Proposal output must be new and outside the dataset.")
    if is_git_dirty() is not False:
        raise ValueError("Generate from a clean, committed source revision.")
    source = get_git_commit()
    fingerprint = get_training_code_fingerprint()
    require_hash(PARENT / "overlay_manifest.json", PARENT_SHA)
    require_hash(FIXED / "group_folds.csv", ASSIGN_SHA)
    require_hash(FIXED / "candidate_manifest.json", FIXED_SHA)
    fixed = json.loads((FIXED / "candidate_manifest.json").read_text())
    if fixed["n_folds"] != 5 or fixed["group_folds_sha256"] != ASSIGN_SHA or fixed["active"] or fixed["owner_approved"]:
        raise ValueError("Invalid fixed candidate.")
    require_hash(FIXED / "support.json", fixed["support_sha256"])
    method = Path("docs/group_stratified_candidate_method.md").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(method).hexdigest() != fixed["provenance"]["method_document_sha256_normalized_lf"]:
        raise ValueError("Allocation method document changed.")
    reader = DevelopmentAuditReader(args.release_root)
    info = reader.preflight()
    if (info.run_id, info.manifest_sha256, info.schema_version) != (RELEASE, DATA_SHA, "1.4"):
        raise ValueError("Dataset lineage mismatch.")
    active_hashes = verify_all_training_gates(ACTIVE, RELEASE, "1.4", phase="phase_4_task_trained",
                                              require_pretrained_checkpoint=False)
    if fixed["provenance"]["policy_versions_and_hashes"] != active_hashes:
        raise ValueError("Fixed candidate was generated under different active policies.")
    lp, _ = load_training_label_policy(ACTIVE / "training_label_policy.yaml")
    cv, _ = load_development_cv_policy(ACTIVE / "development_cv_policy.yaml")
    parent_manifest = build_recording_target_manifest(reader, overlay_dir=PARENT,
        expected_parent_manifest_sha256=DATA_SHA)
    mapping = pd.read_csv(FIXED / "group_folds.csv")
    validate_fixed_assignment(development_groups(parent_manifest), mapping)
    ov, _ = load_grouping_overlay(PARENT, expected_parent_manifest_sha256=DATA_SHA,
                                  require_parent_match=True, development_only=True)
    original = ov.copy()
    ov = ov.merge(mapping[["overlay_group_id", "candidate_fold"]], on="overlay_group_id", how="left", validate="many_to_one")
    # Non-permitted development records can have groups outside the fixed assignment.
    # They retain their parent fold; every development group must be covered by the proposal.
    if ov.candidate_fold.isna().any():
        raise ValueError("Parent development assignments contain groups absent from the fixed candidate.")
    ov["overlay_development_fold"] = ov.pop("candidate_fold").astype("int64")
    unchanged = [c for c in original if c != "overlay_development_fold"]
    if not original[unchanged].equals(ov[unchanged]):
        raise ValueError("Candidate changed parent recording metadata or role.")
    if ov.groupby("overlay_group_id").overlay_development_fold.nunique().gt(1).any():
        raise ValueError("Candidate splits a group.")
    OUTPUT.mkdir(parents=True)
    overlay_dir = OUTPUT / "grouping_overlay"
    overlay_dir.mkdir()
    ov.to_parquet(overlay_dir / "overlay_group_assignments.parquet", index=False)
    shutil.copyfile(FIXED / "group_folds.csv", overlay_dir / "group_folds.csv")
    shutil.copyfile(FIXED / "candidate_manifest.json", overlay_dir / "allocation_manifest.json")
    integrity = {"development_recordings": len(ov), "development_groups": int(ov.overlay_group_id.nunique()),
        "duplicate_recordings": 0, "cross_fold_groups": 0, "missing_groups": 0,
        "changed_columns": ["overlay_development_fold"], "split_roles_preserved": True,
        "nondevelopment_rows": "Inherited unchanged from hash-bound parent; not read",
        "window_identity": "Windows inherit their recording's overlay_group_id; no window assignments changed"}
    write_json(overlay_dir / "assignment_integrity.json", integrity)
    artifacts = {p.name: sha256_file(p) for p in sorted(overlay_dir.iterdir())}
    manifest = {"overlay_schema_version": "1.0", "grouping_overlay_version": "2.1.0",
        "status": "UNAPPROVED", "active": False, "owner_approved": False,
        "parent_dataset_release_id": RELEASE, "parent_dataset_manifest_sha256": DATA_SHA,
        "parent_dataset_schema_version": "1.4", "parent_overlay_version": "2.0.0",
        "parent_overlay_manifest_sha256": PARENT_SHA, "parent_overlay_path": PARENT.as_posix(),
        "xc_grouping_mode": "recordist_and_session", "n_folds": 5, "random_seed": 202604,
        "allocation_algorithm": fixed["algorithm"], "allocation_parameters": {
            "positive_groups_min": 4, "clean_negative_groups_min": 20, "seed": 202604},
        "method_document_sha256_normalized_lf": fixed["provenance"]["method_document_sha256_normalized_lf"],
        "assignment_sha256": ASSIGN_SHA, "allocation_manifest_sha256": FIXED_SHA,
        "allocation_source_revision": fixed["provenance"]["source_git_commit"],
        "source_git_commit": source, "code_fingerprint": fingerprint,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "assignment_scope": "development_projection; inherit all other rows from parent",
        "artifacts_sha256": artifacts}
    write_json(overlay_dir / "overlay_manifest.json", manifest)
    overlay_sha = sha256_file(overlay_dir / "overlay_manifest.json")
    hashes = make_policies(OUTPUT / "policies", overlay_sha)
    # The disabled experiment is inventoried separately from the five training-gate hashes.
    policy_hashes = {k: v for k, v in hashes.items() if k != "cross_target_experiment_policy"}
    candidate_cv, _ = load_development_cv_policy(OUTPUT / "policies/development_cv_policy.yaml", require_approved=False)
    candidate_lp, _ = load_training_label_policy(OUTPUT / "policies/training_label_policy.yaml", require_approved=False)
    shortcut, _ = load_shortcut_policy(OUTPUT / "policies/shortcut_policy.yaml", require_approved=False)
    validate_policy_features(shortcut)
    candidate = build_recording_target_manifest(reader, overlay_dir=overlay_dir,
        expected_parent_manifest_sha256=DATA_SHA, allow_unapproved_candidate=True)
    eligible = derive_training_masks(candidate, candidate_lp, role_filter="eval_only")
    eligible = eligible[eligible.training_loss_mask.gt(0)].copy()
    xc = eligible[eligible.source_cohort.eq("xeno-canto")].copy()
    if not xc.training_y.isin([0, 1]).all() or xc.duplicated(["instance_id", "target_id"]).any():
        raise ValueError("Invalid eligible XC labels.")
    # Audit only identity columns of development windows. Windows inherit their recording's group.
    windows = reader.read_table("policy/evaluation_window_index.parquet",
        columns=["window_id", "instance_id", "split_group_id", "split_role"])
    records = candidate[["instance_id", "v1_split_group_id", "split_role", "overlay_group_id",
                         "overlay_development_fold"]].drop_duplicates()
    if not records.instance_id.is_unique or not windows.window_id.is_unique:
        raise ValueError("Duplicate recording or window identity.")
    linked = windows.merge(records, on="instance_id", how="left", suffixes=("_window", "_record"),
                           validate="many_to_one")
    if (linked.overlay_group_id.isna().any() or
        not linked.split_group_id.eq(linked.v1_split_group_id).all() or
        not linked.split_role_window.eq(linked.split_role_record).all()):
        raise ValueError("Window identity or split role mismatch.")
    integrity.update(development_windows=len(linked), window_group_mismatches=0,
        eligible_xc_target_rows=len(xc),
        multilabel_groups=int(xc[xc.training_y.eq(1)].groupby("overlay_group_id").target_id.nunique().gt(1).sum()),
        unknown_labels_used=0, allocation_inputs="Policy-eligible XC development labels only; no scores")
    write_json(OUTPUT / "development_integrity.json", integrity)
    support = xc_fold_support(eligible, "overlay_group_id", "overlay_development_fold", DEFAULT_TARGETS)
    failures = check_xc_fold_support(support, candidate_cv.minimum_within_xc_positive_groups_per_target_fold,
        candidate_cv.minimum_within_xc_negative_groups_per_target_fold, DEFAULT_TARGETS)
    global_support, global_failures = phase15_global_support(candidate, "overlay_development_fold", 5, lp, candidate_cv)
    failures.extend(global_failures)
    for row in support:
        if (row["pos_hours"] < candidate_cv.minimum_positive_hours_per_target_fold or
            row["clean_neg_hours"] < candidate_cv.minimum_negative_hours_per_target_fold):
            failures.append(f"XC duration floor failed: {row['target_id']} fold {row['development_fold']} {row['partition']}")
    features = reader.read_table("facts/shortcut_features.parquet")
    for table, cols in ((reader.read_table("facts/source_metadata.parquet"), ["recordist"]),
        (reader.read_table("facts/audio_measurements.parquet"), ["bit_rate_bps"]),
        (reader.read_table("facts/activity_summary.parquet"), ["active_fraction", "low_fraction", "medium_fraction", "high_fraction", "peak_tier"]),
        (candidate, ["xc_country", "source_site", "source_dataset"])):
        extra = [c for c in cols if c not in features]
        if extra:
            features = features.merge(table[["instance_id", *extra]].drop_duplicates("instance_id"),
                on="instance_id", how="left", validate="one_to_one")
    union = sum((list(x) for x in SPECS[SUITE_ID]), [])
    if not set(union).issubset(features):
        raise ValueError("Missing shortcut features.")
    fx = xc[["instance_id"]].drop_duplicates().merge(features, on="instance_id", how="left", validate="one_to_one")
    coverage = {c: {"observed": int((fx[c].notna() & fx[c].astype(str).str.strip().ne("")).sum()),
                    "recordings": len(fx)} for c in union}
    sc = OUTPUT / "shortcut_baselines"
    sc.mkdir()
    provenance = {"dataset_release_id": RELEASE, "dataset_manifest_sha256": DATA_SHA, "dataset_schema_version": "1.4",
        "policy_versions_and_hashes": policy_hashes, "grouping_overlay_version": "2.1.0",
        "overlay_manifest_sha256": overlay_sha}
    summaries = {}
    for name, (cats, nums) in SPECS.items():
        oof, summary = run_task_matched_shortcut_baseline(xc, features, name, cats, nums,
            bootstrap_replicates=1000, group_col="overlay_group_id", fold_col="overlay_development_fold")
        verify_candidate_rows(oof, xc)
        path = sc / f"{name}_oof.parquet"
        oof.to_parquet(path, index=False)
        config = {"features_used": summary["features_used"], "allowed_roles": summary["allowed_roles"],
            "seed": 202604, "bootstrap_replicates": 1000, "group_col": "overlay_group_id",
            "fold_col": "overlay_development_fold"}
        if name == SUITE_ID:
            config["feature_coverage"] = coverage
        audit = build_baseline_oof_audit(oof, name, config, RELEASE, DATA_SHA, "1.4", policy_hashes,
            oof_predictions_sha256=sha256_file(path), grouping_overlay_version="2.1.0",
            overlay_manifest_sha256=overlay_sha, group_key="overlay_group_id", fold_col="overlay_development_fold")
        write_json(sc / f"{name}_oof_audit.json", audit)
        summaries[name] = summary
    suite_path = write_suite(sc, provenance, generated=set(summaries))
    load_suite(suite_path, provenance)
    write_json(sc / "shortcut_baselines_summary.json", summaries)
    payload, _ = build_phase_1_5_data_adequacy_report(reader, candidate,
        meta_baseline_summary=summaries.get("within_xc_metadata_plus_duration"),
        ltas_baseline_summary=summaries.get("within_xc_low_activity_ltas"),
        approved_label_policy=False, all_required_policies_approved=False, phase_4_policies_approved=False,
        min_pos_groups_per_fold=cv.minimum_positive_groups_per_target_fold,
        min_neg_groups_per_fold=cv.minimum_negative_groups_per_target_fold,
        min_pos_hours_per_fold=cv.minimum_positive_hours_per_target_fold,
        min_neg_hours_per_fold=cv.minimum_negative_hours_per_target_fold, ablation_summaries=summaries,
        dataset_manifest_sha256=DATA_SHA, policy_hashes=policy_hashes,
        group_col="overlay_group_id", fold_col="overlay_development_fold",
        grouping_overlay_version="2.1.0", overlay_manifest_sha256=overlay_sha, xc_support=support,
        xc_min_pos=cv.minimum_within_xc_positive_groups_per_target_fold,
        xc_min_neg=cv.minimum_within_xc_negative_groups_per_target_fold,
        xc_targets=DEFAULT_TARGETS, shortcut_suite_verified=True)
    for key in ("gate_status", "phase_4_ready", "phase_5_pretrained_ready", "approved_label_policy",
                "all_required_policies_approved", "phase_4_policies_approved"):
        payload.pop(key, None)
    payload.update(status="UNAPPROVED_CANDIDATE", owner_approval="PENDING", training_authorization="NOT_AUTHORIZED",
        candidate_support_passes=not payload["support_failures"] and not failures,
        all_cohort_validation_and_complement_support=global_support, candidate_support_failures=failures,
        candidate_technical_validation="passed" if not payload["support_failures"] and not failures else "blocked",
        composite_shortcut_gate="not_evaluated_without_model_oof",
        shortcut_suite_manifest_sha256=sha256_file(suite_path), dataset_release_id=RELEASE,
        dataset_schema_version="1.4", source_git_commit=source, training_code_fingerprint=fingerprint,
        release_integrity_scope="manifest and development projection only")
    write_json(OUTPUT / "phase_1_5_candidate_audit.json", payload)
    write_json(OUTPUT / "composition.json", composition(candidate, reader))
    write_json(OUTPUT / "policy_inventory.json", {"status": "UNAPPROVED", "active": False,
        "candidate_hashes": hashes, "active_training_policy_hashes": active_hashes,
        "overlay_manifest_sha256": overlay_sha})
    write_json(OUTPUT / "package_inventory.json", {"status": "UNAPPROVED", "active": False,
        "source_git_commit": source, "code_fingerprint": fingerprint, "dataset_release_id": RELEASE,
        "dataset_manifest_sha256": DATA_SHA, "overlay_manifest_sha256": overlay_sha,
        "assignment_sha256": ASSIGN_SHA, "policy_hashes": hashes,
        "artifacts_sha256": {p.relative_to(OUTPUT).as_posix(): sha256_file(p)
            for p in sorted(OUTPUT.rglob("*")) if p.is_file()}})
    print("Candidate package generated. Support failures:", payload["support_failures"])


if __name__ == "__main__":
    main()
