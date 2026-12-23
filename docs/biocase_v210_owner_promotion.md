# BioCASE v2.1.0 owner approval and promotion

Estifanos Kebede approved the audited BioCASE v2.1.0 configuration on 2026-12-23. This decision covers the five core policies and the complete overlay identified in the [reviewed packet](biocase_v210_complete_approval_packet.md). It grants no permission to train or evaluate.

## Exact lineage

- Reviewed candidate overlay: `a90133a138d4ddfd2b06cfbbdb358570b0ee916409446a087eb422b95166dd22`
- Reviewed package inventory: `0ebc17b75a4f45a6d81909f26a1c2cc8f789dc3e16086c804c0a4c93d52c6bd8`
- Approved fixed assignment: `b5fe9115d022c62f8c78adef38fe8a88abf47fdee71eabd16c0294867cdaf15e`
- Original v2.0.0 overlay: `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`
- Dataset: `run_20261220T071549Z`, manifest `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`.

The promoted manifest records the approval and references the exact reviewed candidate. The assignment parquet and fixed group assignment remain byte-identical to the reviewed candidate. Policy changes cover approval metadata and the promoted overlay path and hash. The original v2.0.0 policies and overlay remain available unchanged.

## Active configuration and blocked execution

The CLI defaults to `configs/training/v2_1_0_xc_primary/`. Its CV policy resolves `releases/grouping_overlay_v2_1_0/`. Use an explicit v2.0.0 policy directory for historical inspection. Existing Kaggle notebooks retain their pinned historical revision and explicit v2.0.0 paths.

The separate `training_authorization.yaml` has `training_authorized: false` and no authorized phases. The execution resolver rejects v2.1.0 until a separate owner decision binds authorization to the exact policy and overlay hashes. Phase 1.5 reports `blocked_training_not_authorized`. Phase 4, pretrained inference, teacher selection, OOF generation, student training and final evaluation remain blocked. Do not change this file without that decision.

## Evidence

The [package inventory](../reports/model_training/v2_1_0/package_inventory.json) binds the promoted manifest, policies, authorization file, Phase 1.5 report and all shortcut artifacts. The [policy inventory](../reports/model_training/v2_1_0/policy_inventory.json) lists the policy hashes. The [shortcut suite](../reports/model_training/v2_1_0/shortcut_baselines/within_xc_shortcut_suite.json) binds each OOF file and audit. The [sensitivity report](../reports/model_training/v2_1_0/group_balanced_sensitivity.json) preserves the separate group-balanced diagnostic.

Existing OOF predictions were reused after verifying historical source fingerprints, artifact hashes, feature configuration and development recording, label, role, group and fold identity. Sensitivity results were reproduced. No models were fitted during promotion. The recording-weighted primary metric and the 0.02 paired shortcut gate remain unchanged. The model comparison remains `not_evaluated_without_model_oof`.

## Restrictions and next decisions

XC remains the primary training and selection cohort. Rwanda and ESC-50 remain diagnostic. Unknown labels stay masked. Cross-target supervision and private Kaggle audio upload remain disabled. Pretrained checkpoint approval is separate and no checkpoint is approved. Quelea has 24 independent positive groups against the teacher qualification floor of 50.

The original v1 locked-test overlap persists. Development folds are not independent external test data. Large recording groups and differing source composition affect fold comparisons. No field-generalization claim follows from this promotion.

The owner must separately authorize specific execution phases and bind that decision to the final hashes. Teacher qualification, pretrained checkpoint approval and locked-test evaluation each retain their separate safeguards. This promotion grants none of those permissions.
