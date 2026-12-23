# Development validation comparison

## Decision

Recommend the **five-fold candidate for owner review**. Both candidates satisfy the audited Phase 1.5 support floors. Five folds retains the approved CV design and uses approximately 80% of development groups for each fit. Four folds uses approximately 75% and provides more positives per validation fold, with one fewer held-out fold estimate. Fold estimates share training data in either design.

Both candidates are **UNAPPROVED** and inactive. No training is authorized. The approved v2.0.0 overlay, policies and dataset remain unchanged. The separate teacher qualification floor of 50 groups per target and cohort remains in force. Quelea has 24 eligible XC positive groups across 41 recordings, so no redistribution can satisfy that floor.

## Evidence and method

The approved Quelea positive groups are 5, 6, 5, 3, 5. Fold 3 fails the minimum of 4. Its 26 clean-negative groups pass the minimum of 20. The previous label-blind cohort-size allocation produced 4, 6, 7, 3, 4 Quelea positive groups. It balanced recording counts and could not control rare target-group support.

The [pre-specified method](../../../docs/group_stratified_candidate_method.md) uses the existing indivisible overlay groups, including all clips and derived windows. It forms six binary indicators from policy-eligible XC group labels, retains multi-label groups, and solves a constrained integer balance objective. Lexicographic tie-breaking and SHA-256 ordering with seed 202604 give a deterministic assignment. No model scores or test results enter the method. All unchanged group IDs and development roles are preserved.

The five-fold candidate distributes Quelea positive groups as 5, 5, 4, 5, 5 and clean negatives as 28, 28, 28, 27, 27. Four-fold distributes positives as 6, 6, 6, 6 and negatives as 35, 35, 34, 34. Both candidates pass all three targets' validation and training-complement group floors, XC hour checks and the original Phase 1.5 all-cohort hour accounting. The support JSON files include both partitions and all failures. Group coverage and uniqueness checks found no split groups.

The allocations are label-stratified development designs. Their support is deliberately balanced and their folds cannot establish independent external performance. Existing source confounding, weak labels and the disclosed locked-test contamination remain limitations. No locked-test labels were read. The 50-group qualification requirement cannot be met for Quelea using this release.

## Candidate provenance

Generated from clean source revision `eabeaf7fb031072bf84032432e1f951492bebf98`, code fingerprint `fc53b216d7874c17`, release `run_20261220T071549Z`, schema `1.4`. The approved overlay SHA-256 remains `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`. The candidate manifests bind the original policy hashes and release manifest.

| Candidate | Manifest SHA-256 | Group assignment SHA-256 |
|---|---|---|
| Five-fold | `3a8dcb4b19233a0663f9842c90f41b74f61bf8c6af707e6753ac912d7d84bdcf` | `b5fe9115d022c62f8c78adef38fe8a88abf47fdee71eabd16c0294867cdaf15e` |
| Four-fold | `1fab216d8640eb59b8b1397814fcca7aed1d16a2f2ea687aec3582bb65c184d8` | `b2f0712e2d418a1f41634b63afb801e40f7317d1a2cc5745525b72bb1d830a9e` |

The candidate manifests reference fold maps keyed by approved group ID. They are not approved overlay releases. The [machine-readable comparison](comparison.json) includes support, source distributions, policy hashes and candidate support hashes.

## Implementation and approval requirements

For five-fold adoption, an owner must review label-stratified CV as a methodological change, approve a newly versioned overlay and its exact hash, and explicitly approve updated development-CV and selection policies binding that overlay. Rebuild the overlay-dependent Phase 1.5 report and shortcut suite, verify all hashes and gates, and repin notebooks to the approved code revision. Review all affected policy provenance and record fresh approval metadata where policy contents change. Existing approval metadata cannot authorize a new overlay.

Four-fold requires the same approvals and a new protocol. The current policy schema accepts the five-fold protocol and the fixed-validation alternative. Add an explicit four-fold protocol and fold count to the development-CV and selection schemas and cross-policy validation. Pass the count to Phase 1.5 support and readiness checks in `shortcuts/baselines.py`, `training/trainer.py` and `cli.py`. Generalize the five-fold checks in `shortcuts/suite.py` and `evaluation/final_v2.py`. The MIL and nested teacher runners derive folds from data, but their OOF bindings, nested inner folds, augmentation exclusions, resume fingerprints and selection checks require four-fold regression coverage. Regenerate shortcut OOF files and audits for the candidate, update notebook commands and documentation, and validate the complete pipeline before any authorization.

## Two-species contingency

If the owner rejects both candidates or independent review identifies a methodological problem, consider formal Common Bulbul and Village Weaver evaluation with Quelea exploratory only. The current five-fold proposal makes this contingency unnecessary for Phase 1.5. The 50-group teacher floor still applies and must be checked independently for every retained target and cohort.

A two-species scope needs explicit owner approval of target definitions and claims. Update `training_label_policy.yaml` target IDs and loss weights, `selection_policy.yaml` target scope and macro aggregation, and any affected CV, shortcut and exposure policy bindings. Update `DEFAULT_TARGETS`, model output heads, label masks, checkpoint and export contracts, shortcut coverage, metric aggregation, notebooks and tests. Alternatively retain a separate explicitly exploratory Quelea head with no formal performance claim and exclude it from the approved formal metrics. Do not reinterpret unknown labels as negatives. Cross-target supervision remains disabled. Existing three-target checkpoints are incompatible with a changed output contract unless explicitly migrated and validated.

The owner must separately approve the proposed scope, policy and overlay changes and any subsequent training authorization. Teacher qualification, pretrained exposure and final evaluation require their own gates. No thresholds, labels, approvals or support floors have been changed.

## Support tables

The following tables include each validation fold and its training complement. Counts are independent groups, with one group counted once per target and class.

| Allocation | Target | Fold | Validation + / − | Training + / − | Validation hours + / − |
|---|---|---:|---:|---:|---:|
| Approved five | red_billed_quelea | 0 | 5 / 30 | 19 / 108 | 0.0926 / 1.0425 |
| Approved five | red_billed_quelea | 1 | 6 / 24 | 18 / 114 | 0.1207 / 0.8028 |
| Approved five | red_billed_quelea | 2 | 5 / 30 | 19 / 108 | 0.1799 / 2.0502 |
| Approved five | red_billed_quelea | 3 | 3 / 26 | 21 / 112 | 0.1421 / 1.4231 |
| Approved five | red_billed_quelea | 4 | 5 / 28 | 19 / 110 | 0.0341 / 1.2942 |
| Approved five | village_weaver | 0 | 22 / 30 | 46 / 108 | 0.4011 / 1.0425 |
| Approved five | village_weaver | 1 | 5 / 24 | 63 / 114 | 0.2934 / 0.8028 |
| Approved five | village_weaver | 2 | 12 / 30 | 56 / 108 | 0.4832 / 2.0502 |
| Approved five | village_weaver | 3 | 20 / 26 | 48 / 112 | 0.3552 / 1.4231 |
| Approved five | village_weaver | 4 | 9 / 28 | 59 / 110 | 0.2553 / 1.2942 |
| Approved five | common_bulbul | 0 | 35 / 30 | 106 / 108 | 0.5555 / 1.0425 |
| Approved five | common_bulbul | 1 | 32 / 24 | 109 / 114 | 0.7408 / 0.8028 |
| Approved five | common_bulbul | 2 | 5 / 30 | 136 / 108 | 0.6457 / 2.0502 |
| Approved five | common_bulbul | 3 | 31 / 26 | 110 / 112 | 0.7085 / 1.4231 |
| Approved five | common_bulbul | 4 | 38 / 28 | 103 / 110 | 0.7852 / 1.2942 |
| Candidate 5 | red_billed_quelea | 0 | 5 / 28 | 19 / 110 | 0.0920 / 1.0297 |
| Candidate 5 | red_billed_quelea | 1 | 5 / 28 | 19 / 110 | 0.0571 / 1.0148 |
| Candidate 5 | red_billed_quelea | 2 | 4 / 28 | 20 / 110 | 0.0304 / 0.7921 |
| Candidate 5 | red_billed_quelea | 3 | 5 / 27 | 19 / 111 | 0.2119 / 1.3118 |
| Candidate 5 | red_billed_quelea | 4 | 5 / 27 | 19 / 111 | 0.1780 / 2.4645 |
| Candidate 5 | village_weaver | 0 | 14 / 28 | 54 / 110 | 0.1680 / 1.0297 |
| Candidate 5 | village_weaver | 1 | 14 / 28 | 54 / 110 | 0.1634 / 1.0148 |
| Candidate 5 | village_weaver | 2 | 14 / 28 | 54 / 110 | 0.4357 / 0.7921 |
| Candidate 5 | village_weaver | 3 | 13 / 27 | 55 / 111 | 0.4020 / 1.3118 |
| Candidate 5 | village_weaver | 4 | 13 / 27 | 55 / 111 | 0.6191 / 2.4645 |
| Candidate 5 | common_bulbul | 0 | 29 / 28 | 112 / 110 | 0.3902 / 1.0297 |
| Candidate 5 | common_bulbul | 1 | 28 / 28 | 113 / 110 | 0.5146 / 1.0148 |
| Candidate 5 | common_bulbul | 2 | 28 / 28 | 113 / 110 | 0.6011 / 0.7921 |
| Candidate 5 | common_bulbul | 3 | 28 / 27 | 113 / 111 | 0.3505 / 1.3118 |
| Candidate 5 | common_bulbul | 4 | 28 / 27 | 113 / 111 | 1.5793 / 2.4645 |
| Candidate 4 | red_billed_quelea | 0 | 6 / 35 | 18 / 103 | 0.1010 / 1.1668 |
| Candidate 4 | red_billed_quelea | 1 | 6 / 35 | 18 / 103 | 0.0619 / 1.3172 |
| Candidate 4 | red_billed_quelea | 2 | 6 / 34 | 18 / 104 | 0.1951 / 0.9815 |
| Candidate 4 | red_billed_quelea | 3 | 6 / 34 | 18 / 104 | 0.2114 / 3.1473 |
| Candidate 4 | village_weaver | 0 | 17 / 35 | 51 / 103 | 0.2021 / 1.1668 |
| Candidate 4 | village_weaver | 1 | 17 / 35 | 51 / 103 | 0.1996 / 1.3172 |
| Candidate 4 | village_weaver | 2 | 17 / 34 | 51 / 104 | 0.6553 / 0.9815 |
| Candidate 4 | village_weaver | 3 | 17 / 34 | 51 / 104 | 0.7312 / 3.1473 |
| Candidate 4 | common_bulbul | 0 | 36 / 35 | 105 / 103 | 0.6264 / 1.1668 |
| Candidate 4 | common_bulbul | 1 | 35 / 35 | 106 / 103 | 0.4710 / 1.3172 |
| Candidate 4 | common_bulbul | 2 | 35 / 34 | 106 / 104 | 0.6145 / 0.9815 |
| Candidate 4 | common_bulbul | 3 | 35 / 34 | 106 / 104 | 1.7239 / 3.1473 |
