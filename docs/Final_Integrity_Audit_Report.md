# BioCASE Final Integrity Audit Report

## Status

Integrity hardening is implemented and the safe repository test suite passes. Dataset v1 source data, labels, split assignments and checksums were not edited. The real-release smoke test was intentionally excluded; no real locked-test labels were accessed and no real model training was run.

## Findings addressed

1. **Teacher provenance and nested OOF:** Nested OOF generation is bound to the verified Phase 6 teacher freeze, selected architecture/configuration, checkpoint artifact hashes and Dataset v1 release. The audit derives expected outer/inner fit and prediction groups from frozen Stage 6 assignments and checks exact fold, instance, window and timestamp coverage, group isolation, hashes and artifact provenance. Missing, extra, duplicate or inconsistent records fail closed.
2. **Locked-test integrity:** Evaluation requires the complete approved policy set and verifies checkpoint release ID, manifest digest, schema, architecture, model/preprocessing configuration and checkpoint hash before inference. The one-shot lock is acquired before lazy loading of locked-test labels; failures after acquisition preserve the lock.
3. **Policy enforcement:** Unsupported YAML keys are rejected. Label policies enforce the three-target contract, expected Dataset v1 schema/join/state fields, permitted development roles, clean-negative screening and mandatory locked-test/excluded protections. Selection validates the implemented primary metric, bootstrap protocol, support requirements, tie-breaking rules, within-cohort checks and disqualifying outcomes. Shortcut feature lists are constrained to the implemented allowlists. Unsupported enabled cross-target execution is rejected.
4. **Distillation configuration:** `distillation.yaml` controls whether KD can run. Disabled or invalid KD configuration fails closed; effective settings and their provenance are recorded in run manifests.
5. **Candidate and baseline provenance:** Candidate summaries and baseline OOF inputs are bound to the active release, policy hashes, checkpoints, frozen fold/target/instance coverage and verified prediction content. Incomplete or mismatched comparisons are rejected rather than silently joined.
6. **Threshold evaluation:** Threshold-dependent evaluation metrics use independent fold-held-out threshold selection. Deployment thresholds are separately selected from development OOF data and are not substituted for unbiased evaluation metrics.
7. **Additional repository findings:** Training manifests default to development roles and restrict label/negative-stratum rows to the selected instances. The corresponding synthetic manifest test now asserts that locked-test instances are absent from this default view.

## Validation

- `python -m pytest -q -k "not test_real_dataset_v1_release_read_only_smoke"` — passed (87 tests; the real-release smoke test was excluded by design).
- `python -m compileall -q src tests` — passed.
- Both CLI `main()` entry points returned their help output successfully.
- Pylance workspace diagnostics — no source-file errors; existing warnings remain, including deprecated APIs/unused symbols and test-only TensorFlow annotation diagnostics.
- `git diff --check` — passed.
- Synthetic failure-path coverage includes malformed policies/configuration, disabled distillation, tampered hashes, mismatched releases, missing/extra/duplicate nested OOF rows, group leakage, invalid checkpoint bindings, incomplete baseline comparisons, and locked-test gate ordering.

## Limitations and owner decisions

- Policy templates intentionally remain unapproved. The practical shortcut margin, minimum group/hour/cohort support, label-origin/strength allowlists, final threshold/calibration decisions, and policy approvals remain project-owner decisions; formal teacher selection stays blocked until those are approved.
- No official pretrained checkpoints or hardware target were available for real benchmark or deployment validation. No real training, real-release smoke test, or locked-test label access was performed.
- The locked-test lock is host-local unless backed by shared persistent storage; it does not provide cross-machine or multi-user uniqueness by itself.
- Existing dependency deprecation warnings (PyTorch quantization, TensorFlow Lite, and `gast` under the installed Python version) remain outside this integrity change.
