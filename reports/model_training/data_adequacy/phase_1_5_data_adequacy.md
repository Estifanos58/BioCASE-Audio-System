# BioCASE Phase 1.5 — Data Adequacy, Fold Support & Shortcut Baseline Report

- **Gate Status:** `blocked_below_minimum_fold_support`
- **Phase 4 Ready:** `False` | **Phase 5 Pretrained Ready:** `False`
- **Label Policy Approved:** `True` | **Phase 4 Policies Approved:** `True` (unresolved=`0`) | **All Policies Approved (incl. Phase 5 checkpoints):** `False` (unresolved=`1`)
- **Support Filter:** `exclude_incomplete_screen=True` (`excluded_rows=60`), `exclude_unknown_provenance=False`, `exclude_cross_split_overlap=False`
- **Locked Test Excluded From All Diagnostics:** `True`
- **All Target x Fold Have Both Classes:** `True` | **Support Threshold Failures:** `1`
- **Clean Cross-Target Negative Rows (Stage 9):** `0` (3-way species exclusivity NOT supported without separate owner policy)

## 1. Clean Negative Duration Budget (Stage 9 Target-Summed vs Physical Union)

- **Target-summed (all roles):** `23.0142` h | **Formal roles only:** `23.0142` h
- **Physical union (all roles, counted once per `hard_group_id`):** `7.6714` h across `1326` groups (`1330` instances)
- **Physical union (formal roles only):** `7.6714` h across `1326` groups (`1330` instances)

| Split Role | Unique Instances | Unique Hard Groups | Union Dedup Hours |
|---|---:|---:|---:|
| `train` | 1104 | 1100 | 6.6646 |
| `validation` | 226 | 226 | 1.0067 |

## 2. Development Support by Target x Frozen Stage 6 Fold (Combined `train` + `validation`)

> Under recommended Option A, the original `validation` role is part of the development CV pool and is NOT an untouched holdout.

| Target | Fold | Pos (Inst/Grp/h) | Clean Neg (Inst/Grp/h) | Both Classes |
|---|---:|---|---|---|
| `common_bulbul` | 0 | 215 / 36 / 0.689 | 254 / 161 / 1.261 | `True` |
| `common_bulbul` | 1 | 194 / 33 / 0.847 | 250 / 156 / 1.021 | `True` |
| `common_bulbul` | 2 | 122 / 8 / 0.709 | 279 / 161 / 2.267 | `True` |
| `common_bulbul` | 3 | 171 / 33 / 0.812 | 278 / 157 / 1.640 | `True` |
| `common_bulbul` | 4 | 193 / 40 / 0.894 | 269 / 160 / 1.511 | `True` |
| `red_billed_quelea` | 0 | 202 / 8 / 0.257 | 254 / 161 / 1.261 | `True` |
| `red_billed_quelea` | 1 | 222 / 8 / 0.296 | 250 / 156 / 1.021 | `True` |
| `red_billed_quelea` | 2 | 266 / 6 / 0.392 | 279 / 161 / 2.267 | `True` |
| `red_billed_quelea` | 3 | 191 / 4 / 0.295 | 278 / 157 / 1.640 | `True` |
| `red_billed_quelea` | 4 | 212 / 8 / 0.207 | 269 / 160 / 1.511 | `True` |
| `village_weaver` | 0 | 36 / 22 / 0.401 | 254 / 161 / 1.261 | `True` |
| `village_weaver` | 1 | 30 / 5 / 0.293 | 250 / 156 / 1.021 | `True` |
| `village_weaver` | 2 | 32 / 13 / 0.484 | 279 / 161 / 2.267 | `True` |
| `village_weaver` | 3 | 931 / 21 / 1.109 | 278 / 157 / 1.640 | `True` |
| `village_weaver` | 4 | 22 / 9 / 0.255 | 269 / 160 / 1.511 | `True` |

## 3. Source Cohort x Target Label Cross-Tab (Dev Pool)

| Cohort | Target | Total | Weak Pos | Clean Neg | Unknown | Both Classes |
|---|---|---:|---:|---:|---:|---|
| `esc50` | `common_bulbul` | 782 | 0 | 782 | 0 | `False` |
| `esc50` | `red_billed_quelea` | 782 | 0 | 782 | 0 | `False` |
| `esc50` | `village_weaver` | 782 | 0 | 782 | 0 | `False` |
| `other_untagged` | `common_bulbul` | 68 | 0 | 0 | 68 | `False` |
| `other_untagged` | `red_billed_quelea` | 68 | 0 | 0 | 68 | `False` |
| `other_untagged` | `village_weaver` | 68 | 0 | 0 | 68 | `False` |
| `rwtest` | `common_bulbul` | 519 | 131 | 0 | 388 | `False` |
| `rwtest` | `red_billed_quelea` | 519 | 210 | 0 | 309 | `False` |
| `rwtest` | `village_weaver` | 519 | 178 | 0 | 341 | `False` |
| `rwtrain` | `common_bulbul` | 2058 | 489 | 0 | 1569 | `False` |
| `rwtrain` | `red_billed_quelea` | 2058 | 842 | 0 | 1216 | `False` |
| `rwtrain` | `village_weaver` | 2058 | 727 | 0 | 1331 | `False` |
| `xeno-canto` | `common_bulbul` | 1185 | 281 | 548 | 289 | `True` |
| `xeno-canto` | `red_billed_quelea` | 1185 | 42 | 548 | 528 | `True` |
| `xeno-canto` | `village_weaver` | 1185 | 148 | 548 | 422 | `True` |

## 4. Perch v2 5.0s Unpadded Coverage & 16 kHz vs 32 kHz Bandwidth

- **Perch 5.0s Eligible:** `1977 / 4612` (skipped without padding: `2635`)

| Cohort | Dev Instances | Median BW (Hz) | Frac > 8 kHz | Median Dur (s) | Mean Dur (s) | 32k OK | 16k OK |
|---|---:|---:|---:|---:|---:|---:|---:|
| `esc50` | 782 | 2885.4 | 0.1624 | 5.0 | 5.0 | 782 | 782 |
| `other_untagged` | 68 | 2680.9 | 0.0441 | 5.0 | 5.0 | 68 | 68 |
| `rwtest` | 519 | 6296.9 | 0.0886 | 3.0 | 3.0 | 519 | 519 |
| `rwtrain` | 2058 | 6296.9 | 0.0855 | 3.0 | 2.999 | 2058 | 2058 |
| `xeno-canto` | 1185 | 5124.9 | 0.081 | 32.235 | 45.532 | 1165 | 1165 |

## XC-only support

| Target | Fold | Partition | Pos instances / groups / hours | Neg instances / groups / hours |
|---|---:|---|---:|---:|
| red_billed_quelea | 0 | validation | 5 / 5 / 0.0926 | 97 / 30 / 1.0425 |
| red_billed_quelea | 0 | training | 36 / 19 / 0.4768 | 451 / 108 / 5.5703 |
| red_billed_quelea | 1 | validation | 12 / 6 / 0.1207 | 93 / 24 / 0.8028 |
| red_billed_quelea | 1 | training | 29 / 18 / 0.4488 | 455 / 114 / 5.8100 |
| red_billed_quelea | 2 | validation | 12 / 5 / 0.1799 | 123 / 30 / 2.0502 |
| red_billed_quelea | 2 | training | 29 / 19 / 0.3895 | 425 / 108 / 4.5627 |
| red_billed_quelea | 3 | validation | 7 / 3 / 0.1421 | 122 / 26 / 1.4231 |
| red_billed_quelea | 3 | training | 34 / 21 / 0.4273 | 426 / 112 / 5.1897 |
| red_billed_quelea | 4 | validation | 5 / 5 / 0.0341 | 113 / 28 / 1.2942 |
| red_billed_quelea | 4 | training | 36 / 19 / 0.5353 | 435 / 110 / 5.3187 |
| village_weaver | 0 | validation | 36 / 22 / 0.4011 | 97 / 30 / 1.0425 |
| village_weaver | 0 | training | 110 / 46 / 1.3872 | 451 / 108 / 5.5703 |
| village_weaver | 1 | validation | 30 / 5 / 0.2934 | 93 / 24 / 0.8028 |
| village_weaver | 1 | training | 116 / 63 / 1.4948 | 455 / 114 / 5.8100 |
| village_weaver | 2 | validation | 31 / 12 / 0.4832 | 123 / 30 / 2.0502 |
| village_weaver | 2 | training | 115 / 56 / 1.3050 | 425 / 108 / 4.5627 |
| village_weaver | 3 | validation | 27 / 20 / 0.3552 | 122 / 26 / 1.4231 |
| village_weaver | 3 | training | 119 / 48 / 1.4330 | 426 / 112 / 5.1897 |
| village_weaver | 4 | validation | 22 / 9 / 0.2553 | 113 / 28 / 1.2942 |
| village_weaver | 4 | training | 124 / 59 / 1.5330 | 435 / 110 / 5.3187 |
| common_bulbul | 0 | validation | 55 / 35 / 0.5555 | 97 / 30 / 1.0425 |
| common_bulbul | 0 | training | 220 / 106 / 2.8803 | 451 / 108 / 5.5703 |
| common_bulbul | 1 | validation | 66 / 32 / 0.7408 | 93 / 24 / 0.8028 |
| common_bulbul | 1 | training | 209 / 109 / 2.6950 | 455 / 114 / 5.8100 |
| common_bulbul | 2 | validation | 45 / 5 / 0.6457 | 123 / 30 / 2.0502 |
| common_bulbul | 2 | training | 230 / 136 / 2.7900 | 425 / 108 / 4.5627 |
| common_bulbul | 3 | validation | 47 / 31 / 0.7085 | 122 / 26 / 1.4231 |
| common_bulbul | 3 | training | 228 / 110 / 2.7272 | 426 / 112 / 5.1897 |
| common_bulbul | 4 | validation | 62 / 38 / 0.7852 | 113 / 28 / 1.2942 |
| common_bulbul | 4 | training | 213 / 103 / 2.6505 | 435 / 110 / 5.3187 |

XC support failures: ('red_billed_quelea', 3, 'validation'): positive groups 3/4, negative groups 26/20

## 5. Shortcut Decomposition & Within-Cohort (`xeno-canto`) Diagnostics

> **Why pooled shortcuts are extreme:** `esc50` is negatives-only, `rwtrain`/`rwtest` are positives-only (3.0 s), and `xeno-canto` is the only cohort with both classes. Do NOT claim source-independent generalization from Dataset v1.

| Diagnostic Probe | Scope | Macro-AP | 95% Cluster-Bootstrap CI | OOF Rows |
|---|---|---:|---|---:|
| `duration_only` | pooled dev | `0.6064` | `[0.45633, 0.72525]` | 7029 |
| `source_only` | pooled dev | `0.88682` | `[0.65268, 0.94948]` | 7029 |
| `codec_format_only` | pooled dev | `0.76659` | `[0.66972, 0.86172]` | 7029 |
| `signal_chain_no_source_no_duration` | pooled dev | `0.61057` | `[0.45555, 0.70929]` | 7029 |
| `metadata_plus_duration` | pooled dev | `0.84248` | `[0.76176, 0.91457]` | 7029 |
| `low_activity_ltas` | pooled dev | `0.74118` | `[0.56773, 0.83256]` | 7029 |
| `within_xc_metadata_plus_duration` | within `xeno-canto` | `0.35642` | `[0.29499, 0.44485]` | 2106 |
| `within_xc_duration_only` | within `xeno-canto` | `0.2037` | `[0.14485, 0.30557]` | 2106 |
| `within_xc_low_activity_ltas` | within `xeno-canto` | `0.39059` | `[0.32858, 0.47728]` | 2106 |
| `within_xc_codec_sr_ch_bitrate` | within `xeno-canto` | `0.32171` | `[0.27126, 0.40004]` | 2106 |
| `within_xc_bandwidth_only` | within `xeno-canto` | `0.26252` | `[0.20199, 0.3511]` | 2106 |
| `within_xc_signal_chain` | within `xeno-canto` | `0.26596` | `[0.20528, 0.35056]` | 2106 |
| `within_xc_call_density_activity` | within `xeno-canto` | `0.31709` | `[0.24559, 0.40903]` | 2106 |
| `within_xc_country_location` | within `xeno-canto` | `0.47492` | `[0.41668, 0.55089]` | 2106 |
| `within_xc_recordist_only` | within `xeno-canto` | `0.32368` | `[0.27813, 0.37756]` | 2106 |
| `within_xc_all_non_species_shortcuts` | within `xeno-canto` | `0.59117` | `[0.51538, 0.70907]` | 2106 |

## 6. Proceed / Block Recommendation

- **Pre-approval audit & synthetic tests:** PASS
- **Real supervised neural training (Phases 4–8):** `BLOCKED` (`gate_status=blocked_below_minimum_fold_support`).
