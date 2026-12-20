# BioCASE Phase 1.5 — Data Adequacy, Fold Support & Shortcut Baseline Report

- **Gate Status:** `blocked_incomplete_or_unapproved_policies`
- **Label Policy Approved:** `False` | **All Required Policies Approved:** `False` (unresolved=`59`)
- **Locked Test Excluded From All Diagnostics:** `True`
- **All Target x Fold Have Both Classes:** `True` | **Support Threshold Failures:** `0`
- **Clean Cross-Target Negative Rows (Stage 9):** `0` (3-way species exclusivity NOT supported without separate owner policy)

## 1. Clean Negative Duration Budget (Stage 9 Target-Summed vs Physical Union)

- **Target-summed (all roles):** `26.4822` h | **Formal roles only:** `26.1165` h
- **Physical union (all roles, counted once per `hard_group_id`):** `8.8273` h across `1556` groups (`1560` instances)
- **Physical union (formal roles only):** `8.7054` h across `1547` groups (`1551` instances)

| Split Role | Unique Instances | Unique Hard Groups | Union Dedup Hours |
|---|---:|---:|---:|
| `excluded` | 9 | 9 | 0.1219 |
| `locked_test` | 221 | 221 | 1.0341 |
| `train` | 1104 | 1100 | 6.6646 |
| `validation` | 226 | 226 | 1.0067 |

## 2. Development Support by Target x Frozen Stage 6 Fold (Combined `train` + `validation`)

> Under recommended Option A, the original `validation` role is part of the development CV pool and is NOT an untouched holdout.

| Target | Fold | Pos (Inst/Grp/h) | Clean Neg (Inst/Grp/h) | Both Classes |
|---|---:|---|---|---|
| `common_bulbul` | 0 | 185 / 172 / 0.684 | 273 / 215 / 2.492 | `True` |
| `common_bulbul` | 1 | 173 / 171 / 0.754 | 254 / 214 / 1.361 | `True` |
| `common_bulbul` | 2 | 185 / 171 / 1.074 | 264 / 216 / 1.172 | `True` |
| `common_bulbul` | 3 | 177 / 171 / 0.753 | 268 / 214 / 1.174 | `True` |
| `common_bulbul` | 4 | 181 / 171 / 0.764 | 271 / 211 / 1.500 | `True` |
| `red_billed_quelea` | 0 | 220 / 218 / 0.318 | 273 / 215 / 2.492 | `True` |
| `red_billed_quelea` | 1 | 217 / 217 / 0.234 | 254 / 214 / 1.361 | `True` |
| `red_billed_quelea` | 2 | 219 / 218 / 0.299 | 264 / 216 / 1.172 | `True` |
| `red_billed_quelea` | 3 | 219 / 218 / 0.318 | 268 / 214 / 1.174 | `True` |
| `red_billed_quelea` | 4 | 219 / 218 / 0.307 | 271 / 211 / 1.500 | `True` |
| `village_weaver` | 0 | 208 / 204 / 0.472 | 273 / 215 / 2.492 | `True` |
| `village_weaver` | 1 | 207 / 204 / 0.421 | 254 / 214 / 1.361 | `True` |
| `village_weaver` | 2 | 216 / 203 / 0.637 | 264 / 216 / 1.172 | `True` |
| `village_weaver` | 3 | 207 / 203 / 0.456 | 268 / 214 / 1.174 | `True` |
| `village_weaver` | 4 | 215 / 203 / 0.574 | 271 / 211 / 1.500 | `True` |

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

- **Perch 5.0s Eligible:** `2325 / 5445` (skipped without padding: `3120`)

| Cohort | Dev Instances | Median BW (Hz) | Frac > 8 kHz | Median Dur (s) | Mean Dur (s) | 32k OK | 16k OK |
|---|---:|---:|---:|---:|---:|---:|---:|
| `esc50` | 782 | 2885.4 | 0.1624 | 5.0 | 5.0 | 782 | 782 |
| `other_untagged` | 68 | 2680.9 | 0.0441 | 5.0 | 5.0 | 68 | 68 |
| `rwtest` | 519 | 6296.9 | 0.0886 | 3.0 | 3.0 | 519 | 519 |
| `rwtrain` | 2058 | 6296.9 | 0.0855 | 3.0 | 2.999 | 2058 | 2058 |
| `xeno-canto` | 1185 | 5124.9 | 0.081 | 32.235 | 45.532 | 1165 | 1165 |

## 5. Shortcut Decomposition & Within-Cohort (`xeno-canto`) Diagnostics

> **Why pooled shortcuts are extreme:** `esc50` is negatives-only, `rwtrain`/`rwtest` are positives-only (3.0 s), and `xeno-canto` is the only cohort with both classes. Do NOT claim source-independent generalization from Dataset v1.

| Diagnostic Probe | Scope | Macro-AP | 95% Cluster-Bootstrap CI | OOF Rows |
|---|---|---:|---|---:|
| `duration_only` | pooled dev | `0.83932` | `[0.82662, 0.85305]` | 7038 |
| `source_only` | pooled dev | `0.95565` | `[0.94884, 0.96219]` | 7038 |
| `codec_format_only` | pooled dev | `0.94596` | `[0.93599, 0.95562]` | 7038 |
| `signal_chain_no_source_no_duration` | pooled dev | `0.7607` | `[0.73405, 0.78699]` | 7038 |
| `metadata_plus_duration` | pooled dev | `0.97691` | `[0.97272, 0.98134]` | 7038 |
| `low_activity_ltas` | pooled dev | `0.87232` | `[0.8542, 0.89233]` | 7029 |
| `within_xc_metadata_plus_duration` | within `xeno-canto` | `0.35866` | `[0.30738, 0.44098]` | 2115 |
| `within_xc_duration_only` | within `xeno-canto` | `0.19405` | `[0.16629, 0.24094]` | 2115 |
| `within_xc_low_activity_ltas` | within `xeno-canto` | `0.44468` | `[0.38226, 0.51113]` | 2115 |

## 6. Proceed / Block Recommendation

- **Pre-approval audit & synthetic tests:** PASS
- **Real supervised neural training (Phases 4–8):** `BLOCKED` (`gate_status=blocked_incomplete_or_unapproved_policies`).
