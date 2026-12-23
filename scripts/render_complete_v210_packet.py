"""Render the approval packet from the hash-bound complete proposal artifacts."""
import json
from pathlib import Path

from biocase_training.registry.run_registry import sha256_file

ROOT = Path("proposals/biocase_v2_1_0_complete")
DEST = Path("docs/biocase_v210_complete_approval_packet.md")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def digest(name):
    return sha256_file(ROOT / name)


def main():
    inv = read("package_inventory.json")
    audit = read("phase_1_5_candidate_audit.json")
    integrity = read("grouping_overlay/materialization_audit.json")
    sens = read("group_balanced_sensitivity.json")
    suite = read("shortcut_baselines/within_xc_shortcut_suite.json")
    rows = {(r["target_id"], r["development_fold"], r["partition"]): r for r in audit["within_xc_fold_support"]}
    lines = [
        "# BioCASE v2.1.0 complete candidate · owner approval packet", "",
        "**UNAPPROVED — training is not authorized.** The approved v2.0.0 overlay and policies remain active.",
        "The earlier [development projection](../proposals/biocase_v2_1_0/) is historical and superseded for promotion.",
        "", "## Method and lineage", "",
        "The original metadata-grouped allocation gave Quelea fold 3 three positive groups, below the floor of four.",
        "The fixed PR #6 allocation balances eligible XC target/class indicators over indivisible groups, using the documented integer objective, lexicographic tie-breaking and seed 202604.",
        "Multilabel groups contribute to each applicable indicator. Label stratification stabilizes development support and conditions fold composition on observed labels.",
        "It does not create an independent external test set. See [allocation method](group_stratified_candidate_method.md).",
        "", f'- Dataset: `{inv["dataset_release_id"]}`; manifest `{inv["dataset_manifest_sha256"]}`.',
        '- Parent v2.0.0 manifest: `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`.',
        f'- Fixed assignment: `{inv["assignment_sha256"]}`.',
        f'- Complete v2.1.0 manifest: `{inv["overlay_manifest_sha256"]}`.',
        f'- Generating source: `{inv["source_git_commit"]}`; code fingerprint `{inv["code_fingerprint"]}`.',
        f'- Package inventory: `{digest("package_inventory.json")}`.',
        "", "## Materialization", "",
        f'Parent and candidate each contain {integrity["parent_recordings"]} recordings and {integrity["parent_groups"]} groups.',
        f'{integrity["development_recordings"]} development recordings span {integrity["development_groups"]} groups; '
        f'{integrity["nondevelopment_recordings"]} non-development recordings span {integrity["nondevelopment_groups"]} groups.',
        f'{integrity["changed_development_recording_folds"]} development recording folds changed. Missing and duplicate recordings, cross-fold development groups, other-column changes, role changes and non-development metadata differences are all zero.',
        f'{integrity["development_nondev_shared_groups"]} groups occur on both sides of the original development/non-development boundary. These inherited overlaps remain a limitation.',
        "The complete parent schema and non-development rows were checked for semantic equality. Only overlay development folds changed. Parent metadata was copied opaquely.",
        "", "## Support", "",
        "All 30 within-XC cells pass the unchanged group and duration floors. Hours are positive / clean negative. Quelea has 24 independent positive groups, below the separate 50-group teacher qualification floor.",
        "", "| Target | Fold | Validation groups | Validation hours | Complement groups | Complement hours |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for target in ("red_billed_quelea", "village_weaver", "common_bulbul"):
        for fold in range(5):
            v, t = (rows[target, fold, p] for p in ("validation", "training"))
            g = lambda r: f'{r["pos_groups"]} / {r["clean_neg_groups"]}'
            h = lambda r: f'{r["pos_hours"]:.4f} / {r["clean_neg_hours"]:.4f}'
            lines.append(f"| {target} | {fold} | {g(v)} | {h(v)} | {g(t)} | {h(t)} |")
    lines += ["", "### All-cohort support", "", "| Target | Fold | Partition | Groups + / − | Hours + / − |",
              "|---|---:|---|---:|---:|"]
    for r in audit["all_cohort_validation_and_complement_support"]:
        lines.append(f'| {r["target_id"]} | {r["fold"]} | {r["partition"]} | {r["pos_groups"]} / {r["clean_neg_groups"]} | {r["pos_hours"]:.4f} / {r["clean_neg_hours"]:.4f} |')
    lines += ["", "## Composition", "",
              "| Fold | Cohort | Recordings | Groups | Hours | Largest | Top 5 share | Effective groups | Recordists / missing | Session groups |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in read("composition.json"):
        lines.append(f'| {r["fold"]} | {r["cohort"]} | {r["recordings"]} | {r["groups"]} | {r["hours"]:.3f} | {r["largest_group"]} | {r["top_five_group_share"]:.1%} | {r["effective_groups_by_recording_count"]:.1f} | {r["recordists"]} / {r["recordist_missing"]} | {r["session_groups"]} |')
    lines += ["", "Effective groups are the inverse concentration of recording shares. Folds 3 and 4 each contain a 78-recording group. Unequal group sizes and source composition can influence recording-weighted AP.",
              "", "## Sensitivity", "",
              "For each target and scope, each eligible recording receives weight 1 / its group’s eligible recording count. Each group has total weight one. AP uses the original labels and scores. Whole groups are resampled jointly across targets and weighting schemes, with 1,000 draws and seed 202604. Intervals are paired percentile 95% intervals conditional on fixed OOF predictions. Replicates lacking a class are excluded.",
              "These diagnostics leave primary selection and the 0.02 paired shortcut gate unchanged. The composite model comparison is `not_evaluated_without_model_oof`.",
              "", "| Composite shortcut scope | Recording AP | Balanced AP | Difference | Difference CI 95% |",
              "|---|---:|---:|---:|---|"]
    for r in sens["components"]["within_xc_all_non_species_shortcuts"]["results"]:
        m = r["macro"]
        ci = m["difference_ci95"]
        lines.append(f'| {"Pooled development" if r["fold"] is None else "Fold " + str(r["fold"])} | {m["recording_ap"]:.4f} | {m["group_balanced_ap"]:.4f} | {m["difference_balanced_minus_recording"]:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |')
    lines += ["", "Pooled composite AP rises from 0.5284 to 0.7012 under equal group weight. The paired difference interval excludes zero. Large groups materially affect the estimand; these results do not show that they inflate AP. Weighting also changes class prevalence and the relative influence of individual scores.",
              "The [complete sensitivity report](../proposals/biocase_v2_1_0_complete/group_balanced_sensitivity.json) includes per-target, per-fold, all-component estimates, intervals and concentration.",
              "", "## Evidence and policies", "",
              f'- Phase 1.5 audit: `{digest("phase_1_5_candidate_audit.json")}` — support passes, authorization withheld.',
              f'- Shortcut suite: `{digest("shortcut_baselines/within_xc_shortcut_suite.json")}` — ten verified components.',
              f'- Sensitivity: `{digest("group_balanced_sensitivity.json")}`.',
              "OOF predictions were rebound without refitting. Each component was checked against the final development group, fold, role and label identity.",
              "", "| Policy | SHA-256 |", "|---|---|"]
    for name, h in inv["policy_hashes"].items():
        lines.append(f"| {name} | `{h}` |")
    lines += ["", "| Component | OOF SHA-256 | Audit SHA-256 |", "|---|---|---|"]
    for name, e in suite["components"].items():
        lines.append(f'| {name} | `{e["oof_sha256"]}` | `{e["audit_sha256"]}` |')
    lines += ["", "## Downstream and limitations", "",
              "Training, OOF, augmentation and resume use the overlay group/fold aliases and bind policy and overlay hashes. Selection retains XC-only thresholds and within-XC macro AP. Final evaluation requires complete checkpoint policy hashes and XC threshold evidence. Notebooks 00–07 retain approved v2 defaults; no candidate was activated or executed for training or final evaluation.",
              "The original v1 locked-test overlap limitations remain unchanged. These folds cannot establish real-world field generalization. The candidate’s policy approval metadata must change only after explicit approval, which changes policy hashes and requires fresh dependent evidence.",
              "", "## Validation and decisions", "",
              "Regression tests cover materialization, fixed assignment, policy and artifact hashes, authorization rejection, support and sensitivity. CI results are recorded on the [repository PR](https://github.com/Estifanos58/BioCASE-Audio-System/pulls?q=is%3Apr+complete-v210-proposal).",
              "The existing teacher floor and separate checkpoint approval remain in force. Cross-target supervision and private Kaggle upload remain disabled.",
              "The owner must explicitly decide whether to approve this exact overlay and the five core policy contents, including the disclosed concentration and inherited overlap. Teacher/checkpoint approval and permission to start training require separate decisions. No approval is recorded here."]
    DEST.write_bytes(("\n".join(lines) + "\n").encode())


if __name__ == "__main__":
    main()
