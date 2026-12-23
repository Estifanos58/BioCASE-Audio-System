# BioCASE five-fold proposal · owner approval packet

**UNAPPROVED.** This packet authorizes no training, teacher qualification, or locked-test evaluation.

## Decision and methodology

The approved v2.0.0 protocol uses metadata-grouped development folds. Its Quelea validation fold 3 has 3 positive groups against the required 4. The proposed v2.1.0 retains the same indivisible overlay groups and original split roles, and changes only development fold assignments.

The fixed PR #6 allocation stratifies six binary indicators from eligible XC development labels. A group can carry multiple indicators. The integer program balances indicator and group counts, enforces the existing floors, and resolves ties lexicographically. Within signatures the seed 202604 determines the SHA-256 ordering. See [allocation method](group_stratified_candidate_method.md). No scores or locked-test labels enter allocation. The fixed assignment was not optimized again.

Label stratification uses development outcomes to stabilize support. It is a design choice for development CV, and does not provide an independent holdout. It cannot balance every duration or source characteristic. Four folds remain a documented alternative only.

## Support

Each entry gives positive / clean-negative groups and hours. Training is the complement of the named validation fold. Counts are policy-eligible XC groups; groups can appear in more than one target. All 15 validation cells and 15 complements pass the unchanged 4 / 20 group and 0.01 / 0.10 hour floors. The complete all-cohort accounting and precise values are in the candidate audit.

| Target | Fold | Validation groups + / − | Validation hours + / − | Training groups + / − | Training hours + / − |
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

Quelea has 24 independent positive groups across 41 eligible recordings. The separate 50-group teacher qualification requirement remains unmet.

## Composition and integrity

The development identity audit covers 1,132 groups, 4,612 recordings and 323,938 windows. No duplicate recording, split group, or window identity mismatch was found. All windows inherit their recording group. The 29 multi-label groups retain each eligible target indicator. Unknown labels remain excluded from supervision. The parent retains its disclosed v1 locked-boundary overlap; this proposal does not repair or reinterpret that boundary.

| Fold | Cohort | Recordings | Groups | Hours | Largest group | Top 5 share | Effective groups | Recordists / missing recordings | Session groups |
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

XC recording counts range from 169 to 366. Folds 3 and 4 each contain a 78-recording group and their largest five groups account for about 53% of recordings. Quelea positive hours vary from 0.0304 to 0.2119. Recording-weighted AP and fold comparisons can consequently reflect group size, prevalence and recordist/source composition. Use group-cluster uncertainty and disclose fold-level results. Stratification does not remove this limitation. Effective groups here is the inverse concentration of recording shares, not a count of independent biological observations.

## Exact contents

- Overlay v2.1.0 manifest SHA-256: `88d3f8ab2322ed3204cb27cd67de449ae32dfcf7eda0e676c22fe545d9344381`
- Fixed assignment SHA-256: `b5fe9115d022c62f8c78adef38fe8a88abf47fdee71eabd16c0294867cdaf15e`
- Parent v2.0.0 manifest SHA-256: `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`
- Dataset release: `run_20261220T071549Z`, manifest `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`
- Generating source commit: `90d5ad663993daff716ae268e03e7b91fbbe0d50`, code fingerprint `c45c403d941b63ee`
- Candidate audit SHA-256: `e0e0f197eeb0da7a4bd41852265d22b1f499ee3fbd29fd3a7df09b384b750113`
- Shortcut suite SHA-256: `4fcbe32c81794ed2b38fa812e59e55e02b361d80b1e907c914e7cd7bd22cb5bd`
- Package inventory SHA-256: `30dd54ece608aae15ccc94256d65cfad3f6a122e0f327a5ddd62a90b5d404812`

The overlay stores the development projection and inherits all other rows from the hash-bound parent. It is independently loadable for development audits. Non-development rows were not read. A full active overlay would require an explicitly approved materialization and fresh hash review.

### Proposed policy hashes

| Policy | SHA-256 |
|---|---|
| cross_target_experiment_policy | `52c8a207328aaeda3695189512536709d10da67d1d66ca1259a59c00963a03ea` |
| development_cv_policy | `45d31cbe7b52bba29e5ec9a53e98ecb95da0f14e964b505e4b62e5faad3eeddf` |
| exposure_policy | `8749929f4f63d37228f8e368d139eead5977b1d095edc228ba4d5996288e6bd6` |
| selection_policy | `444b5d81968abed74750dcfa992bd65ca637df623f0f1dcdafdebe7515dfed0b` |
| shortcut_policy | `1acd824af061ec85e339339676134405a0b67b6fb7fb89d4b3b229f985aab520` |
| training_label_policy | `7b37783e473cebf2feec5443a9d535e786862b2cec669aa86c9b858e7dd2b4c5` |

Only metadata and overlay bindings differ from the approved policy package. The protocol retains within-XC macro AP, XC-only OOF thresholds, diagnostic pooled metrics, the 0.02 paired shortcut margin, and separate pretrained approval. Cross-target supervision and private Kaggle uploads remain disabled.

### Shortcut evidence inventory

All ten components were generated and verified against the candidate development rows. The composite gate requires future model OOF predictions; no gate result is claimed here.

| Artifact | SHA-256 |
|---|---|
| shortcut_baselines/shortcut_baselines_summary.json | `f3dff289a5f3b71b9c3c320af90c7eec2c4d1491c745215bd7dc870a85315494` |
| shortcut_baselines/within_xc_all_non_species_shortcuts_oof.parquet | `2900cf1642dcceddc55e6034dbe52c8035d3a623f2db161fb271b8d7baf4cdcd` |
| shortcut_baselines/within_xc_all_non_species_shortcuts_oof_audit.json | `0de1226048bb5b448e8b7a9619df9522b3faadf28a634adc15d887ede09dc932` |
| shortcut_baselines/within_xc_bandwidth_only_oof.parquet | `db3b0387997b0d76bcace4656c9a7e274b01142a6f3e5f79590c204ea54d9db0` |
| shortcut_baselines/within_xc_bandwidth_only_oof_audit.json | `acfd7a96dfe293766a9e3edfbc6cf6a1727bd4d5fba9a97a992b26f4cc9e9d70` |
| shortcut_baselines/within_xc_call_density_activity_oof.parquet | `2f0bfee69e6da9f42430938cb9491d34d5cfcceefa9bc0164d54253ba8100aef` |
| shortcut_baselines/within_xc_call_density_activity_oof_audit.json | `ee1ede2f3d753729e7bc0d99ae9193a7d0a2abfaef53150596f9fb0e93be415d` |
| shortcut_baselines/within_xc_codec_sr_ch_bitrate_oof.parquet | `e736aff58f6587471eacdbb640143c94652d299143d80880044fc5f669a28eab` |
| shortcut_baselines/within_xc_codec_sr_ch_bitrate_oof_audit.json | `56f8d6cceb9a9db2d9e2d36d4bc11a201111eb5d93f3af53877d5005d1800277` |
| shortcut_baselines/within_xc_country_location_oof.parquet | `7ec6e64009d4cc679d3da09291622cfc8c88fcf9ff32f4646b6b22084e77902c` |
| shortcut_baselines/within_xc_country_location_oof_audit.json | `10c5dbfb365efedf80a5d39f5fd2ff4e32af71efcf701c6a11b3c965aefe6ff4` |
| shortcut_baselines/within_xc_duration_only_oof.parquet | `bf4cdb822c4742a230e2c4837bef06b7137c83fba97e3849133ac80dcab6e57d` |
| shortcut_baselines/within_xc_duration_only_oof_audit.json | `441143dbf6d9bed4cb02d5be1c2244eb3e4afb12c89bc533c65815053bf69ed5` |
| shortcut_baselines/within_xc_low_activity_ltas_oof.parquet | `e381b9f610bf05bbb0f3d65517df8bf5cf6e1c65ae323b7784c50a82d0e05e18` |
| shortcut_baselines/within_xc_low_activity_ltas_oof_audit.json | `537c7728992eed712800b4973b7e48703902860e48e458fa888315a1d50354a1` |
| shortcut_baselines/within_xc_metadata_plus_duration_oof.parquet | `9dafed2911e47c60e81a9fb9b26e351996de27e022346c9ed397d6bfdf868c2c` |
| shortcut_baselines/within_xc_metadata_plus_duration_oof_audit.json | `a1c5c0383f5f89c34f8894172dc77e1838e760733a92de2de768282f3daab46a` |
| shortcut_baselines/within_xc_recordist_only_oof.parquet | `f23a595e6b3f418d45fa73bbadf58b40a05fd162884f3f045e3235273ec3e944` |
| shortcut_baselines/within_xc_recordist_only_oof_audit.json | `97b1ab801529d045915ace6b9c7f2156b818945b41157b85a29c465e636690e0` |
| shortcut_baselines/within_xc_shortcut_suite.json | `4fcbe32c81794ed2b38fa812e59e55e02b361d80b1e907c914e7cd7bd22cb5bd` |
| shortcut_baselines/within_xc_signal_chain_oof.parquet | `c741d3fb600eddc3422e6f330af957152368c51260e8e145b360aaffb033be6b` |
| shortcut_baselines/within_xc_signal_chain_oof_audit.json | `180811527ab5cfccec3932fc08db1688dc3fc7e862a70c2077c02bfbe1914bf9` |

## Downstream review

Phase 1.5 and the shortcut suite were exercised through the isolated audit path. The existing training, OOF and augmentation paths accept overlay group/fold columns and retain original v1 fields for provenance. Inner validation checks group separation, and checkpoint/resume fingerprints bind code and configuration. Selection and final evaluation must continue to verify the complete policy hashes and XC threshold source.

These downstream paths were inspected only. No training, pretrained benchmark, model OOF or final evaluation was run. Notebooks 00–07 and CLI defaults still select approved v2.0.0. After approval, update their policy/overlay references, materialize and verify the complete overlay, regenerate all dependent evidence, and recheck all gates. Notebook 07 remains protected.

## Owner decisions

1. Review and explicitly approve the label-stratified methodology and exact overlay contents, including inherited boundary limitations.
2. Approve each exact proposed core policy hash above, or request changes. The disabled cross-target policy remains unapproved.
3. Decide separately whether to authorize any future training after approved artifacts and all gates are verified. Teacher qualification and pretrained checkpoint approval remain separate decisions.

No approval metadata has been set. Any change to the proposed contents requires a new hash review.
