# BioCASE Phase 1.5 — Data Adequacy, Fold Support & Shortcut Baseline Report

- **Gate Status:** `ready_for_supervised_phase_4`
- **Phase 4 Ready:** `True` | **Phase 5 Pretrained Ready:** `False`
- **Label Policy Approved:** `True` | **Phase 4 Policies Approved:** `True` (unresolved=`0`) | **All Policies Approved (incl. Phase 5 checkpoints):** `False` (unresolved=`1`)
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

## 5. Shortcut Decomposition & Within-Cohort (`xeno-canto`) Diagnostics

> **Why pooled shortcuts are extreme:** `esc50` is negatives-only, `rwtrain`/`rwtest` are positives-only (3.0 s), and `xeno-canto` is the only cohort with both classes. Do NOT claim source-independent generalization from Dataset v1.

| Diagnostic Probe | Scope | Macro-AP | 95% Cluster-Bootstrap CI | OOF Rows |
|---|---|---:|---|---:|
| `duration_only` | pooled dev | `0.6064` | `[0.45678, 0.72642]` | 7029 |
| `source_only` | pooled dev | `0.88682` | `[0.66133, 0.95064]` | 7029 |
| `codec_format_only` | pooled dev | `0.76659` | `[0.67382, 0.8584]` | 7029 |
| `signal_chain_no_source_no_duration` | pooled dev | `0.61057` | `[0.45964, 0.70921]` | 7029 |
| `metadata_plus_duration` | pooled dev | `0.84248` | `[0.76435, 0.9139]` | 7029 |
| `low_activity_ltas` | pooled dev | `0.74118` | `[0.57464, 0.832]` | 7029 |
| `within_xc_metadata_plus_duration` | within `xeno-canto` | `0.35642` | `[0.29843, 0.44086]` | 2106 |
| `within_xc_duration_only` | within `xeno-canto` | `0.2037` | `[0.14244, 0.29422]` | 2106 |
| `within_xc_low_activity_ltas` | within `xeno-canto` | `0.39059` | `[0.32915, 0.4805]` | 2106 |

## 6. Proceed / Block Recommendation

- **Pre-approval audit & synthetic tests:** PASS
- **Real supervised neural training (Phases 4–8):** `UNBLOCKED` (`gate_status=ready_for_supervised_phase_4`).
