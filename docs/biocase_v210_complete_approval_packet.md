# BioCASE v2.1.0 complete candidate · owner approval packet

**UNAPPROVED — training is not authorized.** The approved v2.0.0 overlay and policies remain active.
The earlier [development projection](../proposals/biocase_v2_1_0/) is historical and superseded for promotion.

## Method and lineage

The original metadata-grouped allocation gave Quelea fold 3 three positive groups, below the floor of four.
The fixed PR #6 allocation balances eligible XC target/class indicators over indivisible groups, using the documented integer objective, lexicographic tie-breaking and seed 202604.
Multilabel groups contribute to each applicable indicator. Label stratification stabilizes development support and conditions fold composition on observed labels.
It does not create an independent external test set. See [allocation method](group_stratified_candidate_method.md).

- Dataset: `run_20261220T071549Z`; manifest `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`.
- Parent v2.0.0 manifest: `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`.
- Fixed assignment: `b5fe9115d022c62f8c78adef38fe8a88abf47fdee71eabd16c0294867cdaf15e`.
- Complete v2.1.0 manifest: `a90133a138d4ddfd2b06cfbbdb358570b0ee916409446a087eb422b95166dd22`.
- Generating source: `677d459b9262993a99fa131b7bab5e8505b4d14c`; code fingerprint `014561aa7ce06988`.
- Package inventory: `0ebc17b75a4f45a6d81909f26a1c2cc8f789dc3e16086c804c0a4c93d52c6bd8`.

## Materialization

Parent and candidate each contain 5445 recordings and 1365 groups.
4612 development recordings span 1132 groups; 833 non-development recordings span 315 groups.
4120 development recording folds changed. Missing and duplicate recordings, cross-fold development groups, other-column changes, role changes and non-development metadata differences are all zero.
82 groups occur on both sides of the original development/non-development boundary. These inherited overlaps remain a limitation.
The complete parent schema and non-development rows were checked for semantic equality. Only overlay development folds changed. Parent metadata was copied opaquely.

## Support

All 30 within-XC cells pass the unchanged group and duration floors. Hours are positive / clean negative. Quelea has 24 independent positive groups, below the separate 50-group teacher qualification floor.

| Target | Fold | Validation groups | Validation hours | Complement groups | Complement hours |
|---|---:|---:|---:|---:|---:|
| red_billed_quelea | 0 | 5 / 28 | 0.0920 / 1.0297 | 19 / 110 | 0.4774 / 5.5831 |
| red_billed_quelea | 1 | 5 / 28 | 0.0571 / 1.0148 | 19 / 110 | 0.5123 / 5.5980 |
| red_billed_quelea | 2 | 4 / 28 | 0.0304 / 0.7921 | 20 / 110 | 0.5390 / 5.8208 |
| red_billed_quelea | 3 | 5 / 27 | 0.2119 / 1.3118 | 19 / 111 | 0.3576 / 5.3010 |
| red_billed_quelea | 4 | 5 / 27 | 0.1780 / 2.4645 | 19 / 111 | 0.3914 / 4.1483 |
| village_weaver | 0 | 14 / 28 | 0.1680 / 1.0297 | 54 / 110 | 1.6202 / 5.5831 |
| village_weaver | 1 | 14 / 28 | 0.1634 / 1.0148 | 54 / 110 | 1.6248 / 5.5980 |
| village_weaver | 2 | 14 / 28 | 0.4357 / 0.7921 | 54 / 110 | 1.3526 / 5.8208 |
| village_weaver | 3 | 13 / 27 | 0.4020 / 1.3118 | 55 / 111 | 1.3862 / 5.3010 |
| village_weaver | 4 | 13 / 27 | 0.6191 / 2.4645 | 55 / 111 | 1.1691 / 4.1483 |
| common_bulbul | 0 | 29 / 28 | 0.3902 / 1.0297 | 112 / 110 | 3.0456 / 5.5831 |
| common_bulbul | 1 | 28 / 28 | 0.5146 / 1.0148 | 113 / 110 | 2.9211 / 5.5980 |
| common_bulbul | 2 | 28 / 28 | 0.6011 / 0.7921 | 113 / 110 | 2.8346 / 5.8208 |
| common_bulbul | 3 | 28 / 27 | 0.3505 / 1.3118 | 113 / 111 | 3.0853 / 5.3010 |
| common_bulbul | 4 | 28 / 27 | 1.5793 / 2.4645 | 113 / 111 | 1.8564 / 4.1483 |

### All-cohort support

| Target | Fold | Partition | Groups + / − | Hours + / − |
|---|---:|---|---:|---:|
| red_billed_quelea | 0 | validation | 6 / 149 | 0.1953 / 1.2353 |
| red_billed_quelea | 0 | training | 28 / 646 | 1.2508 / 6.4637 |
| red_billed_quelea | 1 | validation | 7 / 146 | 0.1263 / 1.2078 |
| red_billed_quelea | 1 | training | 27 / 649 | 1.3198 / 6.4911 |
| red_billed_quelea | 2 | validation | 7 / 147 | 0.2638 / 0.9809 |
| red_billed_quelea | 2 | training | 27 / 648 | 1.1824 / 6.7180 |
| red_billed_quelea | 3 | validation | 6 / 164 | 0.3069 / 1.5382 |
| red_billed_quelea | 3 | training | 28 / 631 | 1.1392 / 6.1607 |
| red_billed_quelea | 4 | validation | 8 / 189 | 0.5539 / 2.7367 |
| red_billed_quelea | 4 | training | 26 / 606 | 0.8922 / 4.9622 |
| village_weaver | 0 | validation | 15 / 149 | 0.9214 / 1.2353 |
| village_weaver | 0 | training | 55 / 646 | 1.6211 / 6.4637 |
| village_weaver | 1 | validation | 14 / 146 | 0.1634 / 1.2078 |
| village_weaver | 1 | training | 56 / 649 | 2.3790 / 6.4911 |
| village_weaver | 2 | validation | 14 / 147 | 0.4357 / 0.9809 |
| village_weaver | 2 | training | 56 / 648 | 2.1068 / 6.7180 |
| village_weaver | 3 | validation | 13 / 164 | 0.4020 / 1.5382 |
| village_weaver | 3 | training | 57 / 631 | 2.1404 / 6.1607 |
| village_weaver | 4 | validation | 14 / 189 | 0.6199 / 2.7367 |
| village_weaver | 4 | training | 56 / 606 | 1.9225 / 4.9622 |
| common_bulbul | 0 | validation | 29 / 149 | 0.3902 / 1.2353 |
| common_bulbul | 0 | training | 121 / 646 | 3.5614 / 6.4637 |
| common_bulbul | 1 | validation | 32 / 146 | 0.8071 / 1.2078 |
| common_bulbul | 1 | training | 118 / 649 | 3.1444 / 6.4911 |
| common_bulbul | 2 | validation | 30 / 147 | 0.6570 / 0.9809 |
| common_bulbul | 2 | training | 120 / 648 | 3.2946 / 6.7180 |
| common_bulbul | 3 | validation | 30 / 164 | 0.5163 / 1.5382 |
| common_bulbul | 3 | training | 120 / 631 | 3.4352 / 6.1607 |
| common_bulbul | 4 | validation | 29 / 189 | 1.5809 / 2.7367 |
| common_bulbul | 4 | training | 121 / 606 | 2.3706 / 4.9622 |

## Composition

| Fold | Cohort | Recordings | Groups | Hours | Largest | Top 5 share | Effective groups | Recordists / missing | Session groups |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | esc50 | 148 | 121 | 0.206 | 4 | 10.8% | 99.6 | 0 / 148 | 121 |
| 0 | other_untagged | 12 | 12 | 0.017 | 1 | 41.7% | 12.0 | 0 / 12 | 12 |
| 0 | rwtest | 207 | 2 | 0.173 | 178 | 100.0% | 1.3 | 0 / 207 | 2 |
| 0 | rwtrain | 821 | 2 | 0.684 | 726 | 100.0% | 1.3 | 0 / 821 | 2 |
| 0 | xeno-canto | 170 | 91 | 1.997 | 37 | 38.2% | 16.5 | 53 / 39 | 124 |
| 1 | esc50 | 139 | 118 | 0.193 | 4 | 11.5% | 99.1 | 0 / 139 | 118 |
| 1 | other_untagged | 9 | 9 | 0.013 | 1 | 55.6% | 9.0 | 0 / 9 | 9 |
| 1 | rwtest | 87 | 6 | 0.073 | 30 | 96.6% | 4.5 | 0 / 87 | 6 |
| 1 | rwtrain | 347 | 6 | 0.289 | 130 | 96.5% | 4.3 | 0 / 347 | 6 |
| 1 | xeno-canto | 169 | 93 | 2.130 | 17 | 28.4% | 37.5 | 48 / 46 | 138 |
| 2 | esc50 | 136 | 119 | 0.189 | 3 | 8.8% | 106.3 | 0 / 136 | 119 |
| 2 | other_untagged | 18 | 18 | 0.025 | 1 | 27.8% | 18.0 | 0 / 18 | 18 |
| 2 | rwtest | 69 | 4 | 0.058 | 36 | 100.0% | 2.8 | 0 / 69 | 4 |
| 2 | rwtrain | 278 | 5 | 0.232 | 148 | 100.0% | 2.8 | 0 / 278 | 5 |
| 2 | xeno-canto | 190 | 84 | 2.169 | 27 | 40.5% | 20.2 | 43 / 41 | 129 |
| 3 | esc50 | 163 | 137 | 0.226 | 6 | 11.0% | 109.3 | 0 / 163 | 137 |
| 3 | other_untagged | 14 | 14 | 0.019 | 1 | 35.7% | 14.0 | 0 / 14 | 14 |
| 3 | rwtest | 66 | 3 | 0.055 | 25 | 100.0% | 2.9 | 0 / 66 | 3 |
| 3 | rwtrain | 247 | 3 | 0.206 | 103 | 100.0% | 2.8 | 0 / 247 | 3 |
| 3 | xeno-canto | 290 | 73 | 3.403 | 78 | 53.4% | 10.1 | 33 / 40 | 171 |
| 4 | esc50 | 196 | 162 | 0.272 | 3 | 7.7% | 138.2 | 0 / 196 | 162 |
| 4 | other_untagged | 15 | 15 | 0.021 | 1 | 33.3% | 15.0 | 0 / 15 | 15 |
| 4 | rwtest | 90 | 3 | 0.075 | 51 | 100.0% | 2.1 | 0 / 90 | 3 |
| 4 | rwtrain | 365 | 5 | 0.303 | 203 | 100.0% | 2.2 | 0 / 365 | 5 |
| 4 | xeno-canto | 366 | 45 | 5.289 | 78 | 53.6% | 12.0 | 32 / 14 | 213 |

Effective groups are the inverse concentration of recording shares. Folds 3 and 4 each contain a 78-recording group. Unequal group sizes and source composition can influence recording-weighted AP.

## Sensitivity

For each target and scope, each eligible recording receives weight 1 / its group’s eligible recording count. Each group has total weight one. AP uses the original labels and scores. Whole groups are resampled jointly across targets and weighting schemes, with 1,000 draws and seed 202604. Intervals are paired percentile 95% intervals conditional on fixed OOF predictions. Replicates lacking a class are excluded.
These diagnostics leave primary selection and the 0.02 paired shortcut gate unchanged. The composite model comparison is `not_evaluated_without_model_oof`.

| Composite shortcut scope | Recording AP | Balanced AP | Difference | Difference CI 95% |
|---|---:|---:|---:|---|
| Pooled development | 0.5284 | 0.7012 | 0.1728 | [0.0628, 0.2487] |
| Fold 0 | 0.7971 | 0.8674 | 0.0703 | [0.0036, 0.1800] |
| Fold 1 | 0.8616 | 0.9088 | 0.0472 | [-0.0571, 0.0794] |
| Fold 2 | 0.5845 | 0.5801 | -0.0044 | [-0.1242, 0.0554] |
| Fold 3 | 0.4003 | 0.4922 | 0.0918 | [-0.0054, 0.1472] |
| Fold 4 | 0.5080 | 0.5624 | 0.0544 | [-0.0653, 0.1667] |

Pooled composite AP rises from 0.5284 to 0.7012 under equal group weight. The paired difference interval excludes zero. Large groups materially affect the estimand; these results do not show that they inflate AP. Weighting also changes class prevalence and the relative influence of individual scores.
The [complete sensitivity report](../proposals/biocase_v2_1_0_complete/group_balanced_sensitivity.json) includes per-target, per-fold, all-component estimates, intervals and concentration.

## Evidence and policies

- Phase 1.5 audit: `6dffdcff0840a15ae58dbc94367224a73a0b6205c763fe699d4eeae17b22f72c` — support passes, authorization withheld.
- Shortcut suite: `9434b57edd3b397847a6baae5dad0a8c25d21f8ba60fdc8a04d38aa87e6c092a` — ten verified components.
- Sensitivity: `027347b013a1fe6b6ab05d0a9a147a0f9de7b63ad39326bd04b081ae4021d86b`.
OOF predictions were rebound without refitting. Each component was checked against the final development group, fold, role and label identity.

| Policy | SHA-256 |
|---|---|
| cross_target_experiment_policy | `52c8a207328aaeda3695189512536709d10da67d1d66ca1259a59c00963a03ea` |
| development_cv_policy | `f1a7fdf28bb8c6c2239f54c6d0e040ca8e8a41837db664c31c4a0ec6c28de4dc` |
| exposure_policy | `8749929f4f63d37228f8e368d139eead5977b1d095edc228ba4d5996288e6bd6` |
| selection_policy | `444b5d81968abed74750dcfa992bd65ca637df623f0f1dcdafdebe7515dfed0b` |
| shortcut_policy | `1acd824af061ec85e339339676134405a0b67b6fb7fb89d4b3b229f985aab520` |
| training_label_policy | `7b37783e473cebf2feec5443a9d535e786862b2cec669aa86c9b858e7dd2b4c5` |

| Component | OOF SHA-256 | Audit SHA-256 |
|---|---|---|
| within_xc_duration_only | `bf4cdb822c4742a230e2c4837bef06b7137c83fba97e3849133ac80dcab6e57d` | `e15e0384a70789309c7d024ac16d53fa4ad5eba8388f27ba24c69497903b7199` |
| within_xc_codec_sr_ch_bitrate | `e736aff58f6587471eacdbb640143c94652d299143d80880044fc5f669a28eab` | `ea03ccb165adafa083824af25cea8562abe009295fa687f40e8ccd15f1ffd824` |
| within_xc_bandwidth_only | `db3b0387997b0d76bcace4656c9a7e274b01142a6f3e5f79590c204ea54d9db0` | `74787b2ea6a6535fa4f94617aa078e3a05a1efcd744c1e414b212e9138b0bca7` |
| within_xc_signal_chain | `c741d3fb600eddc3422e6f330af957152368c51260e8e145b360aaffb033be6b` | `38bf168b4b2861673cf98ffd60d64ecf8fcbbaf7b40e7d3ef0060c3f46e2900b` |
| within_xc_call_density_activity | `2f0bfee69e6da9f42430938cb9491d34d5cfcceefa9bc0164d54253ba8100aef` | `0ab69c8728d41a929edf37f455be313b58782ea5f36f0c92579a27e60fd7782f` |
| within_xc_country_location | `7ec6e64009d4cc679d3da09291622cfc8c88fcf9ff32f4646b6b22084e77902c` | `756d247e0242c542bc526a613374417650afaa210fc64e4396ed73fe582845ca` |
| within_xc_recordist_only | `f23a595e6b3f418d45fa73bbadf58b40a05fd162884f3f045e3235273ec3e944` | `f6ed346051c888aae9059ae0db7847825eb32ad30d04b075cabcb67bbef06eed` |
| within_xc_low_activity_ltas | `e381b9f610bf05bbb0f3d65517df8bf5cf6e1c65ae323b7784c50a82d0e05e18` | `2b7140ee766388dc4a617c5d6c1d21473eaa9ce321f1ee17c0c31d59eb91900b` |
| within_xc_metadata_plus_duration | `9dafed2911e47c60e81a9fb9b26e351996de27e022346c9ed397d6bfdf868c2c` | `53728ddf0eee0e3e2456f8a8f80f8aa1d18617232eabc909a981cd1a0b09df25` |
| within_xc_all_non_species_shortcuts | `2900cf1642dcceddc55e6034dbe52c8035d3a623f2db161fb271b8d7baf4cdcd` | `f8328f57daaa21383ee3da962e077e006ceab31d8d6e9461ad9afa582cb8cb8d` |

## Downstream and limitations

Training, OOF, augmentation and resume use the overlay group/fold aliases and bind policy and overlay hashes. Selection retains XC-only thresholds and within-XC macro AP. Final evaluation requires complete checkpoint policy hashes and XC threshold evidence. Notebooks 00–07 retain approved v2 defaults; no candidate was activated or executed for training or final evaluation.
The original v1 locked-test overlap limitations remain unchanged. These folds cannot establish real-world field generalization. The candidate’s policy approval metadata must change only after explicit approval, which changes policy hashes and requires fresh dependent evidence.

## Validation and decisions

Regression tests cover materialization, fixed assignment, policy and artifact hashes, authorization rejection, support and sensitivity. CI results are recorded on the [repository PR](https://github.com/Estifanos58/BioCASE-Audio-System/pulls?q=is%3Apr+complete-v210-proposal).
The existing teacher floor and separate checkpoint approval remain in force. Cross-target supervision and private Kaggle upload remain disabled.
The owner must explicitly decide whether to approve this exact overlay and the five core policy contents, including the disclosed concentration and inherited overlap. Teacher/checkpoint approval and permission to start training require separate decisions. No approval is recorded here.
