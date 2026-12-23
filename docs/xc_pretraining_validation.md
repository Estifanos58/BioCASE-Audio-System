# XC pre-training validation

**Verdict: BLOCKED.** The approved XC positive-group minimum is 4 per target and fold. Red-billed quelea has 3 in validation fold 3. The approved teacher cohort minimum remains 50. No neural training or locked-test evaluation was run.

## Provenance

- Clean source revision `29ae2afb7ec7db9d1ee5328e7246d8addfe26829`
- Training code fingerprint `d15eaa5f86fcf017`
- Dataset `run_20261220T071549Z`, manifest `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`
- Overlay `2.0.0`, manifest `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`
- Suite manifest `bfab79ebe45b3a24bd66941b847adf419fd4b55472de165d32807c77fe461bb7`
- Policy hashes and output hashes are recorded in the [Phase 1.5 report](../reports/model_training/data_adequacy/phase_1_5_data_adequacy.json), [registry](../reports/model_training/data_adequacy/registry/registry_index.jsonl) and [suite manifest](../reports/model_training/shortcut_baselines/within_xc_shortcut_suite.json).

## XC support

Counts are positive and clean-negative overlay groups. Full instance counts and hours are in the [Phase 1.5 report](../reports/model_training/data_adequacy/phase_1_5_data_adequacy.md).

| Target | Fold | Validation + / − | Training complement + / − |
|---|---:|---:|---:|
| common_bulbul | 0 | 35 / 30 | 106 / 108 |
| common_bulbul | 1 | 32 / 24 | 109 / 114 |
| common_bulbul | 2 | 5 / 30 | 136 / 108 |
| common_bulbul | 3 | 31 / 26 | 110 / 112 |
| common_bulbul | 4 | 38 / 28 | 103 / 110 |
| red_billed_quelea | 0 | 5 / 30 | 19 / 108 |
| red_billed_quelea | 1 | 6 / 24 | 18 / 114 |
| red_billed_quelea | 2 | 5 / 30 | 19 / 108 |
| red_billed_quelea | 3 | 3 / 26 | 21 / 112 |
| red_billed_quelea | 4 | 5 / 28 | 19 / 110 |
| village_weaver | 0 | 22 / 30 | 46 / 108 |
| village_weaver | 1 | 5 / 24 | 63 / 114 |
| village_weaver | 2 | 12 / 30 | 56 / 108 |
| village_weaver | 3 | 20 / 26 | 48 / 112 |
| village_weaver | 4 | 9 / 28 | 59 / 110 |

## Shortcut suite

The values below are standalone comparator macro-AP and 95% cluster-bootstrap intervals. Paired candidate intervals require a trained candidate and remain unavailable. Every paired lower bound must exceed 0.02 for selection. Pooled metrics are diagnostic because the source cohorts have different class distributions.

| Within-XC comparator | Macro-AP | 95% interval |
|---|---:|---:|
| within_xc_duration_only | 0.20370 | 0.14244–0.29422 |
| within_xc_codec_sr_ch_bitrate | 0.32171 | 0.27478–0.39621 |
| within_xc_bandwidth_only | 0.26252 | 0.20173–0.34959 |
| within_xc_signal_chain | 0.26596 | 0.20496–0.35288 |
| within_xc_call_density_activity | 0.31709 | 0.24614–0.41291 |
| within_xc_country_location | 0.47492 | 0.41147–0.55229 |
| within_xc_recordist_only | 0.32368 | 0.28293–0.37942 |
| within_xc_low_activity_ltas | 0.39059 | 0.32915–0.48050 |
| within_xc_metadata_plus_duration | 0.35642 | 0.29843–0.44086 |
| within_xc_all_non_species_shortcuts | 0.60896 | 0.54077–0.71482 |

## Execution and governance

The notebooks write artifacts outside the pinned source checkout to preserve source-state provenance. Attach prior outputs under `reports/model_training` and set `BIOCASE_ARTIFACT_ROOT` when moving between Kaggle sessions. Notebook 04 regenerates Phase 1.5 and supplies the suite manifest. Its training command will remain blocked until an approved resolution of the XC support failure exists.

Pretrained checkpoints remain unapproved. Notebook 03 remains subject to the Phase 5 exposure gate. Notebook 07 requires a separate locked-test permit and shared lock. The original dataset and approved policies remain unchanged.

GitHub Actions runs the repository tests on pushes and pull requests. Require the `tests` check in the main branch protection rule after the first successful run if branch protection cannot be configured for this repository.
