# BioCASE Phase 1.5 — Data Adequacy, Fold Support & Shortcut Baseline Report

- **Gate Status:** `blocked_incomplete_or_unapproved_policies`
- **Phase 4 Ready:** `False` | **Phase 5 Pretrained Ready:** `False`
- **Label Policy Approved:** `False` | **Phase 4 Policies Approved:** `False` (unresolved=`15`) | **All Policies Approved (incl. Phase 5 checkpoints):** `False` (unresolved=`16`)
- **Support Filter:** `exclude_incomplete_screen=True` (`excluded_rows=60`), `exclude_unknown_provenance=False`, `exclude_cross_split_overlap=False`
- **Locked Test Excluded From All Diagnostics:** `True`
- **All Target x Fold Have Both Classes:** `True` | **Support Threshold Failures:** `0`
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
| `common_bulbul` | 0 | 183 / 171 / 0.653 | 273 / 215 / 2.492 | `True` |
| `common_bulbul` | 1 | 173 / 171 / 0.754 | 254 / 214 / 1.361 | `True` |
| `common_bulbul` | 2 | 184 / 170 / 1.068 | 264 / 216 / 1.172 | `True` |
| `common_bulbul` | 3 | 176 / 170 / 0.749 | 268 / 214 / 1.174 | `True` |
| `common_bulbul` | 4 | 179 / 171 / 0.728 | 271 / 211 / 1.500 | `True` |
| `red_billed_quelea` | 0 | 220 / 218 / 0.318 | 273 / 215 / 2.492 | `True` |
| `red_billed_quelea` | 1 | 217 / 217 / 0.234 | 254 / 214 / 1.361 | `True` |
| `red_billed_quelea` | 2 | 219 / 218 / 0.299 | 264 / 216 / 1.172 | `True` |
| `red_billed_quelea` | 3 | 218 / 217 / 0.287 | 268 / 214 / 1.174 | `True` |
| `red_billed_quelea` | 4 | 219 / 218 / 0.307 | 271 / 211 / 1.500 | `True` |
| `village_weaver` | 0 | 208 / 204 / 0.472 | 273 / 215 / 2.492 | `True` |
| `village_weaver` | 1 | 206 / 203 / 0.413 | 254 / 214 / 1.361 | `True` |
| `village_weaver` | 2 | 216 / 203 / 0.637 | 264 / 216 / 1.172 | `True` |
| `village_weaver` | 3 | 207 / 203 / 0.456 | 268 / 214 / 1.174 | `True` |
| `village_weaver` | 4 | 214 / 202 / 0.564 | 271 / 211 / 1.500 | `True` |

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

## 5. Shortcut Decomposition & Within-Cohort (`xeno-canto`) Diagnostics

> **Why pooled shortcuts are extreme:** `esc50` is negatives-only, `rwtrain`/`rwtest` are positives-only (3.0 s), and `xeno-canto` is the only cohort with both classes. Do NOT claim source-independent generalization from Dataset v1.

| Diagnostic Probe | Scope | Macro-AP | 95% Cluster-Bootstrap CI | OOF Rows |
|---|---|---:|---|---:|
| `duration_only` | pooled dev | `0.84137` | `[0.83003, 0.85407]` | 7029 |
| `source_only` | pooled dev | `0.95622` | `[0.94993, 0.96287]` | 7029 |
| `codec_format_only` | pooled dev | `0.94597` | `[0.93494, 0.95628]` | 7029 |
| `signal_chain_no_source_no_duration` | pooled dev | `0.76077` | `[0.73276, 0.79007]` | 7029 |
| `metadata_plus_duration` | pooled dev | `0.97718` | `[0.97261, 0.98153]` | 7029 |
| `low_activity_ltas` | pooled dev | `0.87232` | `[0.8542, 0.89233]` | 7029 |
| `within_xc_metadata_plus_duration` | within `xeno-canto` | `0.35484` | `[0.30428, 0.43459]` | 2106 |
| `within_xc_duration_only` | within `xeno-canto` | `0.19035` | `[0.16444, 0.24144]` | 2106 |
| `within_xc_low_activity_ltas` | within `xeno-canto` | `0.44665` | `[0.38012, 0.51821]` | 2106 |

## 6. Proceed / Block Recommendation

- **Pre-approval audit & synthetic tests:** PASS
- **Real supervised neural training (Phases 4–8):** `BLOCKED` (`gate_status=blocked_incomplete_or_unapproved_policies`).
