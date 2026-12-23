# BioCASE Dataset Confounding & Leakage Audit Report

- **Audit Version:** `2.0.0`
- **Audit Date:** `2026-12-23`
- **Parent Dataset Release:** `run_20261220T071549Z` (`1.0.0`, schema `1.4`, `manifest_sha256`: `bb9d92f2b8fbb900a1d7b7ac3fcd48b39f3d97f4e3c0665f8e5d4cd07f516b6f`)
- **Versioned Grouping Overlay:** `releases/grouping_overlay_v2_0_0` (`v2.0.0`, schema `1.0`, `overlay_manifest_sha256`: `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`)
- **Primary Audit Data Artifact:** [confounding_audit_full.json](file:///d:/Thesis/BioCASE-Audio-System/reports/model_training/confounding_audit/confounding_audit_full.json)
- **Original Audio Modified:** `False` | **Parent Dataset v1 Modified:** `False` | **Folder Labels Modified:** `False`
- **Policy Approval Metadata Modified:** `False` | **Locked-Test Labels Accessed:** `False`
- **Cross-Target Negatives Manufactured:** `False` (`0` rows) | **Pseudo-Labels Added:** `False`

---

## Executive Summary & Training Readiness Verdict

> **Verdict: READY ONLY FOR DIAGNOSTIC / EXPLORATORY BASELINE TRAINING UNDER OVERLAY v2.0.0 AND XC-PRIMARY EVALUATION — NOT READY FOR GENERALIZATION CLAIMS, QUALIFIED TEACHER SELECTION, OR FIELD-DEPLOYMENT CLAIMS.**

This verdict is based on quantitative evidence from this audit, **not** on passing unit tests:

1. **Severe structural source confounding remains intrinsic to the audio.** `esc50` is 100% clean negatives (`44.1 kHz`, `5.0 s`, WAV `pcm_s16le`), `rwtrain`/`rwtest` are 100% weak positives (`32 kHz`, `3.0 s`, WAV `pcm_s16le`), and `xeno-canto` is the **only** cohort containing both positives and clean negatives (`80.1%` MP3, `66.1%` stereo, median `31.9 s`). Under overlay v2.0.0 folds, `source_only` achieves **pooled diagnostic macro-AP = `0.88682`** while scoring **`0.18206` (chance)** inside `xeno-canto` — a **`+0.70476` AP phantom inflation**.
2. **Dataset v1 (`run_20261220T071549Z`) splits have massive grouping leakage.** All `3,031` Rwandan recordings were singleton `split_group_id`s in Stage 6, leaking **21/21** multi-clip `(species, date, tail)` streams across `train`, `validation`, `locked_test`, and dev folds. Additionally, **85/467** Xeno-canto recordist/session groups (`907/1,395` formal XC instances, `65.0%`) cross `split_role`, and **90** cross `development_fold`. Grouping overlay v2.0.0 eliminates **100%** of dev-fold leakage (`0` groups crossing `overlay_development_fold`) and provides a zero-leakage `proposed_v2_split_role` (`0` groups crossing roles).
3. **v1.0.0 `locked_test` is irreversibly stream-overlapping with dev.** `3,249 / 4,612` (`70.4%`) dev instances share an `overlay_group_id` with v1.0.0 `locked_test` (all multi-clip RW streams + shared XC recordists). It cannot measure out-of-stream or out-of-recordist generalization.
4. **Rwandan filename tokens are unverified.** Zero embedded tags and zero sidecar metadata exist for all `3,031` Rwandan files. `raw_tail_token` cannot be confirmed as a recording node ID from source metadata, and **5 consecutive `common_bulbul` non-3.0 s selections (`sel_193..199`)** have 5 distinct `tail` tokens within 21 seconds.
5. **No Rwandan species supports verified leave-node-out generalization.** `village_weaver` is effectively a **single-stream cohort** (`1,064 / 1,065 = 99.91%` from `240625 tail=56`), `common_bulbul` spans only **1 capture date** (`240629`), and `red_billed_quelea` spans **4 dates / 2 capture episodes** with unverified tokens. Under overlay v2.0.0, holding out the Weaver stream collapses pooled `metadata_plus_duration` RW Weaver recall from `1.000` (leakage) to **`0.00221` (`2/905`)**.
6. **Severe non-species shortcuts persist *even within Xeno-canto*.** Under strict recordist-disjoint overlay v2.0.0 folds, `within_xc_all_non_species_shortcuts` (country, codec, SR, channels, bitrate, duration, bandwidth, signal-chain, call density, and low-activity background LTAS — **zero foreground vocalization audio**) reaches **macro-AP = `0.60896`** (95% CI `[0.54189, 0.71482]`): `common_bulbul = 0.86090`, `red_billed_quelea = 0.34571` (**5.0×** prevalence `0.06961`), `village_weaver = 0.62027` (**3.0×** prevalence `0.21037`). Country name alone gives **`common_bulbul` AP = `0.83293`**.
7. **Target domain scarcity (`Ethiopia` and `red_billed_quelea`).** Only **33** Xeno-canto dev recordings are from Ethiopia (`1` `red_billed_quelea`, `4` `village_weaver`, `10` `common_bulbul`, `18` `others`). Screen-complete XC dev `red_billed_quelea` has only **`41` positives** across ~20–24 recordist groups (`3–6` groups/fold under overlay v2.0.0 — below `selection_policy.yaml`'s floor of `50`).

**Bottom line:**
- **Acceptable now:** Running **diagnostic / exploratory** Phase 4 experiments strictly using `releases/grouping_overlay_v2_0_0`, reporting **within-Xeno-canto** metrics as headline, keeping **Rwandan recall** and **ESC-50 FP/h** separate at XC-only thresholds, and treating pooled scores as secondary diagnostics only (after owner updates and re-approves policies documented in [docs/policy_changes_required_for_xc_primary_eval.md](file:///d:/Thesis/BioCASE-Audio-System/docs/policy_changes_required_for_xc_primary_eval.md)).
- **NOT acceptable now:** Claiming source-independent generalization, leave-node-out Rwandan generalization, field false-alarm rates for Ethiopian farms, or promoting a model as a qualified teacher solely from Dataset v1.

---

## 1. Methodology, Safeguards & Verified vs. Hypothesis Framing

- **Strict read-only data access:** Neither `./dataset/` nor `../biocase_dataset_v1_r2/` was modified. Original audio, checksums, and species folder labels (`common_bulbul`, `red_billed_quelea`, `village_weaver`) remain unchanged.
- **Locked-test isolation:** Target labels (`policy/target_labels.parquet`, `policy/negative_strata.parquet`) were loaded **strictly** for `split_role in {'train', 'validation'}` (`locked_test` excluded from all label-dependent summaries, univariate AUCs, probes, threshold selection, and cross-source checks). Grouping/token overlap checks (`releases/grouping_overlay_v2_0_0/leakage_comparison.json`) inspected **metadata and grouping keys only** — zero `locked_test` labels or model predictions.
- **Policy approval metadata preserved:** No existing YAML under `configs/training/` was edited. Required policy revisions are documented separately in [docs/policy_changes_required_for_xc_primary_eval.md](file:///d:/Thesis/BioCASE-Audio-System/docs/policy_changes_required_for_xc_primary_eval.md).
- **No label fabrication:** `unknown` stays masked; `cross_target_weak_negative_clean` remains `0` rows; no pseudo-labels were generated.

### Verified Findings vs. Hypotheses

| Item | Classification | Basis |
|---|---|---|
| All `3,031` RW files have 0 embedded tags (`fmt`+`data` RIFF chunks only) and 0 sidecars | **Verified** | Direct parquet + binary RIFF chunk scan of 20 distinct `raw_tail_token` WAVs |
| `raw_tail_token` is a recording node/sensor serial ID | **Hypothesis (UNCONFIRMED)** | No source metadata documents filename convention; `sel_193..199` contradicts universal constancy |
| Bulk 3.0 s RW `tail` tokens behave like continuous parent-recording / stream exports | **Verified pattern** | `sel_01..N` resets per `tail`, `dt_s` median `3–6 s`, overlapping wall-clock windows, 2 cross-midnight continuations (`tail=52`, `tail=87`) |
| `rw_ei_token` (`ei3224...`) is an Edge Impulse sample ID | **Hypothesis (UNCONFIRMED)** | Format matches Edge Impulse export IDs; no sidecar confirms it |
| `rwtrain` / `rwtest` is a random ~80/20 clip-level split of the same streams | **Verified** | 19/21 RW stream keys contain both tags; all 14 major streams sit at `15.6%–26.3%` `rwtest` with chance univariate AUCs (`0.451–0.548`) |
| Cross-species `tail=82` and `tail=91` are birthday-paradox 2-digit collisions rather than shared devices | **Hypothesis (plausible)** | Expected collisions drawing 21 items from `[00..99]` = `2.10` (observed: `2`); species-scoping avoids assuming either way |
| `other_untagged` (`other_birds_001..080.wav`) originates from a 44.1 kHz 5.0 s compilation similar to ESC-50 | **Hypothesis (UNCONFIRMED)** | Identical format (`44.1 kHz`, mono, `pcm_s16le`, `5.0 s`, 0 tags); remains `unknown` and masked |
| Stage 4 missed ISO-8601 and year-only XC session matches | **Verified** | Direct inspection (`XC543181` vs `XC584723`, both `Dries Van de Loock`, `2020`, `Kasanka National Park`) |

---

## 2. Rwandan Metadata & Filename-Token Verification

**Artifact:** [rw_token_verification.json](file:///d:/Thesis/BioCASE-Audio-System/releases/grouping_overlay_v2_0_0/rw_token_verification.json)

### 2.1 Absence of Source Metadata (Verified)

- Total Rwandan-tagged instances: **`3,031`** (`rwtrain = 2,431`, `rwtest = 600`; all `.wav`, `pcm_s16le`, mono).
- `has_embedded_tags`: **`0 / 3,031`** (sampled 20 WAVs across distinct `raw_tail_token` values: every file contains only `fmt (16)` and `data(...)` RIFF chunks — zero `LIST/INFO`, `bext`, `iXML`, or ID3 tags).
- `has_sidecar_metadata`: **`0 / 3,031`**.
- `source_site != 'unknown'`: **`0 / 3,031`** | `source_dataset != 'unknown'`: **`0 / 3,031`**.
- `provenance_method`: `filename_raw_tag_unresolved_site` for **`3,031 / 3,031`**.
- `raw_ei_token`: present on `common_bulbul` (`729/729`) and `village_weaver` (`1,065/1,065`), absent on `red_billed_quelea` (`0/1,237`); strictly 1 unique value per clip.
- `raw_channel_token`: `ch01` (`2,948`), missing/`NaN` (`82`, all `bulbul tail=72`), `ch01-02` (`1`, `weaver tail=75`).

### 2.2 Complete Stream Table (21 Conservative Species-Scoped Keys)

| Stream / Burst Key | Species | Basis | N | `rwtrain` | `rwtest` | `rwtest` % | Dates | Time Range | SR (Hz) | Med NF (dBFS) | Med Dur (s) |
|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| `rw_stream:common_bulbul:tail=26` | `common_bulbul` | unverified tail | 143 | 116 | 27 | 18.9% | `240629` | `205202..214747` | 32000 | -32.39 | 3.0001 |
| `rw_stream:common_bulbul:tail=44` | `common_bulbul` | unverified tail | 192 | 157 | 35 | 18.2% | `240629` | `205827..220224` | 32000 | -33.90 | 3.0001 |
| `rw_stream:common_bulbul:tail=47` | `common_bulbul` | unverified tail | 78 | 64 | 14 | 18.0% | `240629` | `203145..212303` | 32000 | -25.18 | 3.0001 |
| `rw_stream:common_bulbul:tail=51` | `common_bulbul` | unverified tail | 59 | 46 | 13 | 22.0% | `240629` | `202711..211338` | 32000 | -27.15 | 3.0001 |
| `rw_stream:common_bulbul:tail=69` | `common_bulbul` | unverified tail | 80 | 61 | 19 | 23.8% | `240629` | `201426..210108` | 32000 | -29.79 | 3.0001 |
| `rw_stream:common_bulbul:tail=72` | `common_bulbul` | unverified tail | 82 | 66 | 16 | 19.5% | `240629` | `033809..034721` | 32000 | -33.35 | 3.0001 |
| `rw_stream:common_bulbul:tail=82` | `common_bulbul` | unverified tail | 87 | 67 | 20 | 23.0% | `240629` | `121304..122225` | 32000 | -33.98 | 3.0001 |
| `rw_stream:common_bulbul:tail=89` | `common_bulbul` | unverified tail | 3 | 3 | 0 | 0.0% | `240629` | `211828..213452` | 32000 | -34.62 | 3.0001 |
| `rw_burst:common_bulbul:240629:2058` | `common_bulbul` | non-3s burst | 5 | 4 | 1 | 20.0% | `240629` | `205831..205852` | 32000 | -31.68 | 2.0710 |
| `rw_stream:red_billed_quelea:tail=05` | `red_billed_quelea` | unverified tail | 19 | 14 | 5 | 26.3% | `240719` | `221903..224109` | 32000 | -37.68 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=17` | `red_billed_quelea` | unverified tail | 151 | 120 | 31 | 20.5% | `240719` | `215331..221658` | 32000 | -24.78 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=21` | `red_billed_quelea` | unverified tail | 57 | 47 | 10 | 17.5% | `240629` | `110725..112228` | 32000 | -30.93 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=31` | `red_billed_quelea` | unverified tail | 89 | 73 | 16 | 18.0% | `240719` | `230934..233213` | 32000 | -27.02 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=40` | `red_billed_quelea` | unverified tail | 195 | 157 | 38 | 19.5% | `240719` | `215925..222258` | 32000 | -27.17 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=52` | `red_billed_quelea` | unverified tail | 294 | 234 | 60 | 20.4% | `240629, 240630` | `152411..032917` | 32000 | -29.96 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=60` | `red_billed_quelea` | unverified tail | 54 | 45 | 9 | 16.7% | `240719` | `225309..231642` | 32000 | -37.20 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=82` | `red_billed_quelea` | unverified tail | 134 | 106 | 28 | 20.9% | `240719` | `224515..230842` | 32000 | -28.53 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=87` | `red_billed_quelea` | unverified tail | 212 | 169 | 43 | 20.3% | `240719, 240720` | `235700..001942` | 32000 | -31.49 | 3.0001 |
| `rw_stream:red_billed_quelea:tail=91` | `red_billed_quelea` | unverified tail | 32 | 27 | 5 | 15.6% | `240719` | `222140..224258` | 32000 | -38.14 | 3.0001 |
| `rw_stream:village_weaver:tail=56` | `village_weaver` | unverified tail | **1064** | **854** | **210** | 19.7% | `240625` | `011033..040921` | 32000 | -27.63 | 3.0001 |
| `rw_stream:village_weaver:tail=75` | `village_weaver` | unverified tail | 1 | 1 | 0 | 0.0% | `240502` | `121514` | **44100** | -27.00 | 3.0000 |

### 2.3 Key Forensic Exceptions & Anomalies

1. **Non-3.0 s `common_bulbul` burst (`sel_193..199`, 5 files):** On `240629` between `20:58:31` and `20:58:52`, 5 consecutive selections have non-3.0 s durations (`3.567 s`, `1.956 s`, `1.783 s`, `2.071 s`, `2.186 s`) and **5 distinct `tail` tokens** (`32, 35, 19, 55, 91`), yet were previously split across `train` (2), `validation` (1), and `locked_test` (2) and across `rwtrain` (4) / `rwtest` (1). Grouping by `rw_burst:common_bulbul:240629:2058` keeps them together.
2. **Cross-midnight continuity:** `red_billed_quelea tail=52` spans `240629` (`n=233`) → `240630` (`n=61`), and `tail=87` spans `240719` (`n=42`, `23:57:00..23:59:57`) → `240720` (`n=170`, `00:00:00..00:19:42`). Grouping by species-scoped `tail` prevents midnight splitting.
3. **2-digit cross-species collision check:** `tail=82` appears in `common_bulbul|240629` (`n=87`) and `red_billed_quelea|240719` (`n=134`); `tail=91` appears in `common_bulbul|240629` (`n=1`) and `red_billed_quelea|240719` (`n=32`). Expected birthday-paradox collisions for 21 items in `[00..99]` = `2.10` (observed: `2`). Overlay v2.0.0 keeps stream keys **species-scoped** to avoid false cross-species merges.
4. **Village Weaver anomaly:** The only Rwandan `village_weaver` clip outside `240625 tail=56` is `weaver__rwtrain__ei3224119429_sel_130_ch01-02_240502_121514_75.wav`, which is **`44,100 Hz`** (unique in RW) with **`effective_bandwidth_hz = 21.5 Hz`** and `low_act_centroid_hz = 8.9 Hz` (likely sub-audible/low-frequency artifact).
5. **17 additional low-bandwidth RW clips (`< 500 Hz`):** 16 `common_bulbul` clips (`240629 21:02–21:13`, tails `26` and `44`, BW `125–469 Hz`) and 1 `red_billed_quelea` clip (`240629 23:28:01`, tail `52`, BW `437.5 Hz`) likely reflect wind/rumble/handling noise.
6. **`rwtrain` vs `rwtest` indistinguishability:** Univariate ROC-AUCs predicting `rwtest` vs `rwtrain` inside each species (dev pool) are all near `0.5`: `common_bulbul` (`ts_sec=0.451`, `nf=0.521`, `rms=0.548`, `bw=0.497`), `red_billed_quelea` (`ts_sec=0.485`, `nf=0.473`, `rms=0.481`, `bw=0.524`), `village_weaver` (`ts_sec=0.492`, `nf=0.520`, `rms=0.506`, `bw=0.476`).

### 2.4 Rwandan Cohort Adequacy & Valid Generalization Claims

**Artifact:** [rw_cohort_adequacy.json](file:///d:/Thesis/BioCASE-Audio-System/releases/grouping_overlay_v2_0_0/rw_cohort_adequacy.json)

| Species | Total | `rwtrain` / `rwtest` | Dates | Bulk Streams (`≥10`) | Dominant Stream Share | Shared `rwtrain`/`rwtest` Streams | `leave_node_out_supported` | Exploratory Leave-Stream-Out |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `common_bulbul` | 729 | 584 / 145 | **1** (`240629`) | 7 | 26.3% (`tail=44`) | 8 / 9 | **`False`** | Exploratory only (single date) |
| `red_billed_quelea` | 1,237 | 992 / 245 | 4 (`240629-30`, `240719-20`) | 10 | 23.8% (`tail=52`) | 10 / 10 | **`False`** | Exploratory only (unverified tokens) |
| `village_weaver` | 1,065 | 855 / 210 | 2 (`240625` + 1 anom) | **1** (`tail=56`) | **99.91%** (`1,064/1,065`) | 1 / 2 | **`False`** | **`False` (single bulk stream)** |

---

## 3. Class Distribution & Source/Recording Characteristics by Cohort

### 3.1 Dev-Pool Cohort × Target Supervision Cross-Tab (`locked_test` Excluded)

| Cohort | Target | Total | Weak Pos | Clean Neg | Unknown | Screen Incomplete | Both Classes |
|---|---|---:|---:|---:|---:|---:|---|
| `esc50` | `common_bulbul` | 782 | 0 | 782 | 0 | 0 | `False` |
| `esc50` | `red_billed_quelea` | 782 | 0 | 782 | 0 | 0 | `False` |
| `esc50` | `village_weaver` | 782 | 0 | 782 | 0 | 0 | `False` |
| `other_untagged` | all 3 targets | 68 | 0 | 0 | 68 | 0 | `False` |
| `rwtest` | `common_bulbul` | 519 | 131 | 0 | 388 | 0 | `False` |
| `rwtest` | `red_billed_quelea` | 519 | 210 | 0 | 309 | 0 | `False` |
| `rwtest` | `village_weaver` | 519 | 178 | 0 | 341 | 0 | `False` |
| `rwtrain` | `common_bulbul` | 2,058 | 489 | 0 | 1,569 | 0 | `False` |
| `rwtrain` | `red_billed_quelea` | 2,058 | 842 | 0 | 1,216 | 0 | `False` |
| `rwtrain` | `village_weaver` | 2,058 | 727 | 0 | 1,331 | 0 | `False` |
| **`xeno-canto`** | **`common_bulbul`** | **1,185** | **281** *(275 ok)* | **548** | **289** | **20** | **`True`** |
| **`xeno-canto`** | **`red_billed_quelea`** | **1,185** | **42** *(41 ok)* | **548** | **528** | **20** | **`True`** |
| **`xeno-canto`** | **`village_weaver`** | **1,185** | **148** *(146 ok)* | **548** | **422** | **20** | **`True`** |

*(Note: `xeno-canto` also contains `59` quarantined-contaminated instances across targets, plus `6` bulbul, `1` quelea, `2` weaver screen-incomplete positives excluded by `incomplete_screen_policy='exclude'`. Within-XC screen-complete prevalences: `bulbul = 275/823 (33.4%)`, `quelea = 41/589 (7.0%)`, `weaver = 146/694 (21.0%)`.)*

### 3.2 Recording Chain & Acoustic Characteristics Across All 5,445 Instances (Metadata Only)

| Cohort | N | Codec | Sample Rate (Hz) | Channels | Med Dur (s) [min–max] | Med BW (Hz) | Med RMS (dBFS) | Med NF (dBFS) | Digital-Zero NF (`≤ -200 dBFS`) | Med `active_fraction` |
|---|---:|---|---|---|---|---:|---:|---:|---:|---:|
| `esc50` | 920 | 100% `pcm_s16le` WAV | 100% `44100` | 100% mono | `5.00` [5.00–5.00] | 3,025 | -23.2 | -41.0 | **151 (16.4%)** | 0.538 |
| `other_untagged` | 80 | 100% `pcm_s16le` WAV | 100% `44100` | 100% mono | `5.00` [5.00–5.00] | 2,670 | -20.5 | -47.3 | **22 (27.5%)** | 0.554 |
| `rwtest` | 600 | 100% `pcm_s16le` WAV | 100% `32000` | 100% mono | `3.00` [2.19–3.00] | 6,297 | **-15.7** | **-29.4** | 0 (0.0%) | **0.631** |
| `rwtrain` | 2,431 | 100% `pcm_s16le` WAV | 2,430 `32000`, 1 `44100` | 100% mono | `3.00` [1.78–3.57] | 6,281 | **-15.6** | **-29.3** | 0 (0.0%) | **0.634** |
| `xeno-canto` | 1,414 | 80.1% MP3, 19.9% WAV | `44100` (931), `48000` (455), other (28) | 66.1% stereo (935) | `31.86` [2.99–644.4] | 5,230 | -29.9 | -44.4 | 1 (0.1%) | 0.542 |

**Additional technical/geographic confounders verified:**
- **Digital-zero noise-floor artifact:** `151` `esc50` clips and `22` `other_untagged` clips (vs `0` RW and `1` XC) contain exact digital silence frames causing `noise_floor_dbfs = -240.0` and `dynamic_range_db > 200 dB`.
- **Within-XC codec/SR skew:** `red_billed_quelea` XC dev positives are `40/41 (97.6%)` MP3 (`1` WAV `pcm_s16le`) and `35/41 (85.4%)` stereo; `common_bulbul` is `199/269 (74.0%)` MP3; `others` is `618/730 (84.7%)` MP3.
- **Within-XC country confounding (dev pool):**
  - `Morocco`: `44` `common_bulbul`, **`0` `others`**, `0` quelea, `0` weaver.
  - `Portugal`: **`85` `others`**, `0` targets.
  - `Spain`: `60` `others`, `5` bulbul, `0` quelea, `0` weaver.
  - `Zambia`: `53` `others`, `5` weaver, `0` bulbul, `0` quelea.
  - `Senegal`: `28` bulbul, `8` quelea, `8` weaver, `4` others.
  - `Gambia`: `26` bulbul, `1` quelea, `9` weaver, `4` others.
  - `Ethiopia`: only `33` total (`10` bulbul, `18` others, **`1` quelea**, `4` weaver).
  - `MISSING` locality: `76/269 (28.3%)` bulbul vs `130/730 (17.8%)` others vs `1/41 (2.4%)` quelea.

---

## 4. Before-and-After Split Overlap & Leakage Checks

**Artifacts:** [overlay_manifest.json](file:///d:/Thesis/BioCASE-Audio-System/releases/grouping_overlay_v2_0_0/overlay_manifest.json), [leakage_comparison.json](file:///d:/Thesis/BioCASE-Audio-System/releases/grouping_overlay_v2_0_0/leakage_comparison.json)

Overlay v2.0.0 collapses **`5,046` v1.0.0 `split_group_id`s → `1,365` `overlay_group_id`s** (or `1,841` `overlay_xc_session_group_id`s under ISO-date+locality session-only mode, `1,349` `overlay_date_group_id`s under stricter same-date RW grouping):

| Evaluation / Grouping | Cohort | Formal Inst | Unique Groups | Groups Crossing `split_role` | Inst in Cross-Role Groups | Groups Crossing `dev_fold` | Inst in Cross-Fold Groups | Dev Inst Overlapping v1 `locked_test` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BEFORE: v1.0.0 split vs overlay v2.0.0 groups** | **ALL** | 5,426 | 1,363 | **105** | **3,937 (72.6%)** | **110** | **3,418 (74.1%)** | **3,249 (70.4%)** |
| Before (by cohort) | `rwtrain` | 2,431 | 21 | **20** | **2,430 (99.96%)** | **20** | **2,057 (99.95%)** | *(incl. above)* |
| Before (by cohort) | `rwtest` | 600 | 19 | **17** | **594 (99.0%)** | **18** | **519 (100.0%)** | *(incl. above)* |
| Before (by cohort) | `xeno-canto` | 1,395 | 467 | **85** | **907 (65.0%)** | **90** | **842 (71.0%)** | *(incl. above)* |
| Before (by cohort) | `esc50` | 920 | 795 | 0 | 0 | 0 | 0 | 0 |
| Before (by cohort) | `other_untagged` | 80 | 80 | 0 | 0 | 0 | 0 | 0 |
| **BEFORE: v1.0.0 vs XC ISO-session-only groups** | **ALL** | 5,426 | 1,830 | **86** | **3,279** | **99** | **2,889** | **2,684** |
| **AFTER: overlay v2.0.0 `overlay_development_fold`** | **ALL** | 5,426 | 1,363 | 105 *(v1 frozen)* | 3,937 *(v1 frozen)* | **0** | **0** | 3,249 *(v1 frozen)* |
| **AFTER: `proposed_v2_split_role` + folds** | **ALL** | 5,426 | 1,363 | **0** | **0** | **0** | **0** | **0** |

**Consequence of zero-leakage `proposed_v2_split_role`:** All valid Rwandan `village_weaver` clips (`1,064/1,065`) land in **`train`** (`rwtrain=854`, `rwtest=210`), with only the 1 anomalous 44.1 kHz clip in `validation` and **`0` in `locked_test`**. This proves mathematically that Dataset v1 cannot support both train and held-out-stream test splits for RW `village_weaver`.

**Within-XC Fold Support Comparison (Screen-Complete Dev Pool):**
- `common_bulbul`: v1 `46–47` pos / `80–84` neg groups per fold → overlay v2.0.0 `5–38` pos / `24–30` neg recordist groups per fold (`45–66` pos / `93–123` neg instances).
- `red_billed_quelea`: v1 `6–8` pos / `80–84` neg groups per fold → overlay v2.0.0 `3–6` pos / `24–30` neg recordist groups per fold (`5–12` pos / `93–123` neg instances).
- `village_weaver`: v1 `21–23` pos / `80–84` neg groups per fold → overlay v2.0.0 `5–22` pos / `24–30` neg recordist groups per fold (`22–36` pos / `93–123` neg instances).

---

## 5. Shortcut Tests, Ablations & Cross-Source Evaluation (v2.0.0 Protocol)

**Primary benchmark = within-Xeno-canto (`overlay_development_fold`, thresholds fit on XC OOF only).** Pooled metrics are explicitly demoted to secondary diagnostics.

### 5.1 Pooled-Dev Diagnostic Probes Evaluated Under New XC-Primary Protocol (Overlay v2.0.0 Folds)

| Shortcut Probe | **HEADLINE: Within-XC mAP [95% CI]** | RW Recall (`bulbul` / `quelea` / `weaver`) | ESC-50 FPR (`bulbul` / `quelea` / `weaver`) | ESC-50 FP/h (`bulbul` / `quelea` / `weaver`) | Secondary Pooled mAP *(NOT headline)* |
|---|---|---|---|---|---:|
| `source_only` | `0.18206` `[0.1331, 0.2477]` | `1.000` / `1.000` / `1.000` | `0.000` / `0.000` / `0.000` | `0.0` / `0.0` / `0.0` | `0.88682` |
| `codec_format_sr_ch_bitrate` | `0.29074` `[0.2507, 0.3482]` | `1.000` / `1.000` / `0.000` | `1.000` / `0.000` / `0.000` | `720.0` / `0.0` / `0.0` | `0.77397` |
| `duration_only` | `0.17339` `[0.1380, 0.2145]` | `1.000` / `1.000` / `1.000` | `1.000` / `1.000` / `1.000` | `720.0` / `720.0` / `720.0` | `0.60640` |
| `bandwidth_only` | `0.26531` `[0.1897, 0.3633]` | `0.718` / `0.518` / `0.000` | `0.744` / `0.243` / `0.166` | `535.9` / `174.9` / `119.7` | `0.40076` |
| `signal_chain_no_source_no_duration` | `0.22924` `[0.1810, 0.2943]` | `1.000` / `0.999` / **`0.010`** | `0.811` / `0.526` / `0.425` | `583.7` / `378.4` / `305.7` | `0.61057` |
| `call_density_activity_only` | `0.28220` `[0.2025, 0.3819]` | `1.000` / `0.431` / `0.000` | `0.762` / `0.107` / `0.242` | `548.7` / `77.3` / `174.0` | `0.56432` |
| `metadata_plus_duration` | `0.37359` `[0.3249, 0.4563]` | `1.000` / `1.000` / **`0.002`** | `0.000` / `0.000` / `0.001` | `0.0` / `0.0` / `0.9` | `0.84248` |
| `low_activity_ltas` | `0.35439` `[0.2808, 0.4447]` | `1.000` / `0.790` / `0.573` | `0.907` / `0.081` / `0.233` | `652.8` / `58.0` / `167.6` | `0.74118` |

*Key insight:* Look at `village_weaver` recall on `metadata_plus_duration` (`0.00221`, `2/905`: `rwtrain=2/727`, `rwtest=0/178`), `codec_format_sr_ch_bitrate` (`0.000`), `bandwidth_only` (`0.000`), `call_density_activity_only` (`0.000`), and `signal_chain` (`0.00994`) — once the single Weaver stream is held out into one fold, pooled shortcut models completely fail to recall RW Weaver! And `low_activity_ltas` (non-target quiet frames alone) triggers `652.8 FP/h` on ESC-50 for `common_bulbul` and `167.6 FP/h` for `village_weaver` while still achieving `0.573–1.000` RW recall across streams (`quelea` per-stream range: `0.533–1.000`, median `0.780`, `10` streams).

### 5.2 Within-Xeno-canto Shortcut Ablations: v1.0.0 Folds vs. Overlay v2.0.0 Recordist-Disjoint Folds

| Within-XC Probe *(Zero Foreground Vocalization Audio)* | v1.0.0 Folds mAP [95% CI] | Overlay v2.0.0 Folds mAP [95% CI] | Δ (v2 − v1) | v2 `bulbul` AP *(prev `0.334`)* | v2 `quelea` AP *(prev `0.070`)* | v2 `weaver` AP *(prev `0.210`)* |
|---|---|---|---|---:|---:|---:|
| `within_xc_duration_only` | `0.19035` `[0.1656, 0.2377]` | `0.20370` `[0.1411, 0.2915]` | `+0.013` | `0.320` | `0.072` | `0.219` |
| `within_xc_codec_sr_ch_bitrate` | `0.35448` `[0.3162, 0.4025]` | `0.32171` `[0.2719, 0.3986]` | `-0.033` | `0.546` | `0.068` | `0.351` |
| `within_xc_bandwidth_only` | `0.28397` `[0.2523, 0.3287]` | `0.26252` `[0.1971, 0.3441]` | `-0.021` | `0.419` | `0.084` | `0.285` |
| `within_xc_signal_chain` | `0.28629` `[0.2435, 0.3577]` | `0.26596` `[0.2043, 0.3520]` | `-0.020` | `0.438` | `0.083` | `0.278` |
| `within_xc_call_density_activity` | `0.32619` `[0.2764, 0.4037]` | `0.31709` `[0.2438, 0.4165]` | `-0.009` | `0.374` | `0.224` | `0.353` |
| `within_xc_country_location` | **`0.55878`** `[0.5066, 0.6327]` | **`0.47492`** `[0.4109, 0.5523]` | **`-0.084`** | **`0.833`** | `0.146` | `0.446` |
| `within_xc_recordist_only` | **`0.40058`** `[0.3581, 0.4526]` | **`0.32368`** `[0.2829, 0.3804]` | **`-0.077`** | **`0.515`** | `0.084` | `0.371` |
| `within_xc_low_activity_ltas` | **`0.44665`** `[0.3773, 0.5144]` | **`0.39059`** `[0.3311, 0.4790]` | **`-0.056`** | `0.392` | **`0.409`** | `0.371` |
| `within_xc_metadata_plus_duration` | `0.35484` `[0.3047, 0.4317]` | `0.35642` `[0.2955, 0.4371]` | `+0.002` | `0.565` | `0.084` | `0.421` |
| `within_xc_all_non_species_shortcuts` | **`0.62707`** `[0.5462, 0.7501]` | **`0.60896`** `[0.5419, 0.7148]` | `-0.018` | **`0.861`** | **`0.346`** | **`0.620`** |

*(Note: Why is `within_xc_recordist_only` still above chance on recordist-disjoint folds? Because metadata **missingness** itself differs by class: `28.3%` of `bulbul` vs `17.8%` of `others` vs `2.4%` of `quelea` lack a recordist tag.)*

### 5.3 Top Univariate Within-XC Shortcut ROC-AUCs (Dev Pool)

- **`common_bulbul`:** `effective_bandwidth_hz = 0.320` (lower BW, inv `0.680`), `bit_rate_bps = 0.637`, `low_act_ltas_b6 = 0.410`, `noise_floor_dbfs = 0.419`, `near_silence_fraction = 0.563`.
- **`red_billed_quelea`:** `low_act_centroid_hz = 0.691`, `effective_bandwidth_hz = 0.684`, `low_act_ltas_b3 = 0.657`, `dynamic_range_db = 0.359`, `high_fraction = 0.362`, `low_act_ltas_b6 = 0.623`, `decoded_duration_s = 0.623`.
- **`village_weaver`:** `effective_bandwidth_hz = 0.674`, `active_fraction = 0.635`, `low_act_ltas_b3 = 0.629`, `low_act_ltas_b6 = 0.623`, `native_sample_rate_hz = 0.614`, `noise_floor_dbfs = 0.609`.

---

## 6. Implemented Code & Configuration Changes

| Artifact | Purpose |
|---|---|
| [grouping_overlay.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/data/grouping_overlay.py) | Builds/verifies versioned metadata-only grouping overlay (`v2.0.0`), zero test-label access, RW species-scoped stream/burst grouping, XC ISO-date + recordist grouping, before/after leakage checks, and fail-closed `apply_grouping_overlay_to_manifest`. |
| [releases/grouping_overlay_v2_0_0/](file:///d:/Thesis/BioCASE-Audio-System/releases/grouping_overlay_v2_0_0) | Checksummed overlay release (`overlay_manifest.json`, `overlay_group_assignments.parquet`, `rw_token_verification.json`, `rw_cohort_adequacy.json`, `leakage_comparison.json`). |
| [manifests.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/data/manifests.py) | Supports optional `overlay_dir` with parent manifest SHA-256 verification and zero-leakage fold checks on `overlay_group_id` / `overlay_development_fold`. |
| [baselines.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/shortcuts/baselines.py) | Supports `overlay_group_id` / `overlay_development_fold` in shortcut baselines, ablation suite, and Phase 1.5 adequacy reports with overlay provenance metadata. |
| [confounding_eval.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/evaluation/confounding_eval.py) | XC-only threshold selection, XC-primary evaluation, separate RW recall (with per-stream breakdown & `leave_node_out_supported=False`) and ESC-50 FP/h evaluation, demoted pooled diagnostics. |
| [confounding_audit.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/shortcuts/confounding_audit.py) | Expanded reproducible shortcut/confounding audit (source, codec/SR/ch/bitrate, duration, bandwidth, signal-chain, call density/activity, country, recordist, background LTAS; v1 vs overlay v2.0.0). |
| [metrics.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/evaluation/metrics.py) | Exact NumPy `max_f1` & tie-aware `_fast_average_precision_np` (verified `diff = 1.11e-16` vs `sklearn.metrics.average_precision_score`). |
| [mil_runner.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/training/mil_runner.py) | Enforces `overlay_group_id` / `overlay_development_fold` across training, inner-val splitting, leakage checks, checkpoints, OOF predictions, and baseline audit validation; emits `primary_within_xc_headline`, `xc_primary_and_cross_source`, and `pooled_is_headline_metric: False`. |
| [teacher_pipeline.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/training/teacher_pipeline.py) | Supports `primary_metric="within_xc_macro_average_precision"` with XC-only shortcut gates, strict support gates, cross-source diagnostics, and `pooled_is_headline_metric: False`. |
| [policy.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/labels/policy.py) | Extends schemas & cross-policy validators for overlay v2.0.0 and XC-primary evaluation while preserving legacy v1 compatibility and all safeguards (no `configs/training/*.yaml` approval metadata modified). |
| [trainer.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/training/trainer.py) | Adds cross-policy consistency checks for `group_key`/`cluster_key` and `grouping_overlay_version`. |
| [cli.py](file:///d:/Thesis/BioCASE-Audio-System/src/biocase_training/cli.py) | Added `build-grouping-overlay`, `run-confounding-audit`, and fail-closed `--overlay-dir` support in `phase-1-5-audit` and `train-mil`. |
| [04_task_trained_mil.ipynb](file:///d:/Thesis/BioCASE-Audio-System/notebooks/kaggle/04_task_trained_mil.ipynb) | Passes `--overlay-dir` (defaulting to `releases/grouping_overlay_v2_0_0`) to `phase-1-5-audit` and `train-mil`, failing closed if missing. |
| [policy_changes_required_for_xc_primary_eval.md](file:///d:/Thesis/BioCASE-Audio-System/docs/policy_changes_required_for_xc_primary_eval.md) | Documents all required policy YAML updates **without modifying approval metadata**. |
| [test_confounding_fixes.py](file:///d:/Thesis/BioCASE-Audio-System/tests/training/test_confounding_fixes.py) | Regression tests for RW token/burst/collision rules, Weaver single-stream adequacy, overlay zero-leakage/checksums, Phase 4 overlay enforcement, baseline provenance, XC-primary teacher selection, policy v2 schema validation, and `locked_test` blocking. |

---

## 7. Remaining Risks, Unsupported Claims & Recommended Mitigations

### Unsupported Claims on Dataset v1
- **Do NOT claim** leave-node-out or leave-date-out Rwandan generalization for any of the three species.
- **Do NOT claim** `rwtest` is an independent test set (it shares 19/21 streams with `rwtrain` at ~80/20).
- **Do NOT claim** pooled AP/AUC/F1 measures acoustic species discrimination.
- **Do NOT claim** ESC-50 FP/h predicts Ethiopian smallholder-farm false-alarm rates.
- **Do NOT claim** window-level detection accuracy (0 human-localized window ground truths).
- **Do NOT claim** 3-way exclusivity / cross-target negatives (0 verified clean cross-target rows).

### Recommended Mitigations Before Final Thesis Claims
1. **Collect matched target-domain Ethiopian farm audio:** Positive **and** clean-negative recordings on the actual deployment microphone/hardware, spanning multiple distinct farms, dates, and times of day (especially `red_billed_quelea` and `village_weaver`).
2. **Expand `red_billed_quelea` Xeno-canto coverage:** Current screen-complete dev set has only `41` positives (below `50`); prioritize diverse non-overlapping recordists and countries.
3. **Add `xeno-canto` country/recordist-aware evaluation & acoustic controls:** Apply random gain/EQ/band-limit/codec-simulation/background-mixing augmentations (train-fold only!) and compare candidate models against **`within_xc_all_non_species_shortcuts` (`0.60896` mAP)** and **`within_xc_low_activity_ltas` (`0.39059` mAP)** on overlay v2.0.0 folds.
4. **Filter/flag anomalous RW clips before domain-transfer evaluation:** Separately report RW recall with and without the 1 `44.1 kHz / 21.5 Hz BW` `village_weaver` clip and 17 `< 500 Hz BW` clips.
5. **Re-confirm provenance of RW filename tokens** with the original Rwandan dataset authors before ever upgrading `raw_tail_token` beyond unverified stream evidence.
6. **Review & sign off updated policies:** Use [docs/policy_changes_required_for_xc_primary_eval.md](file:///d:/Thesis/BioCASE-Audio-System/docs/policy_changes_required_for_xc_primary_eval.md) to approve XC-primary training/selection policies before launching full GPU training.

---

## 8. Exact Commands to Reproduce

```powershell
# 1. Build versioned metadata-only grouping overlay (read-only over Dataset v1)
python -m biocase_training build-grouping-overlay `
  --release-root "..\biocase_dataset_v1_r2" `
  --output-dir "releases\grouping_overlay_v2_0_0" `
  --xc-grouping-mode recordist_and_session `
  --n-folds 5 `
  --seed 202604

# 2. Run complete reproducible confounding & shortcut audit (dev pool only; locked_test excluded)
python -m biocase_training run-confounding-audit `
  --release-root "..\biocase_dataset_v1_r2" `
  --policy-dir "configs\training" `
  --overlay-dir "releases\grouping_overlay_v2_0_0" `
  --output-dir "reports\model_training\confounding_audit" `
  --bootstrap-replicates 300 `
  --seed 202604

# 3. Run regression tests (confounding fixes + v2 end-to-end Phase 4->6->7->8)
python -m pytest -v tests/training/test_confounding_fixes.py tests/training/test_v2_end_to_end_regressions.py
```

### Verification Metadata
- `overlay_manifest.json` SHA-256: `3cdd1da14a428fad4acd57e8008fdb8a5a1293d6804e1d9228a5344d18f40f86`
- `overlay_group_assignments.parquet` SHA-256: `00f5c2d63d83e082ee8bc3ba378becca58059928885f1e2332605d3887357161`
- `rw_token_verification.json` SHA-256: `ed271906dc69f13ff542f8cd2fbcc3a46490f652187176cf97d7f237fd57be8f`
- `rw_cohort_adequacy.json` SHA-256: `f90825e97006a0f97b960157fea3750d341710dce091a19efe6ac5c24693affd2`
- `leakage_comparison.json` SHA-256: `6844d892a18f475f5eb38f2882c8bc0c80d611a12d94e05ad44da8f26e84d076`

### Codebase Integration Status (2026-12-23)
- Phases 4, 5, 6, 7, and 8 are unified on grouping overlay v2.0.0 (`overlay_group_id` / `overlay_development_fold`) with original Dataset v1 fields (`v1_split_group_id` / `v1_development_fold`) preserved separately and zero silent fallback when an overlay policy is active.
- Under v2, Xeno-canto-only OOF thresholds are canonical (`thresholds_oof`, `deployment_thresholds_oof`); pooled thresholds are demoted to `pooled_diagnostic_thresholds_oof`.
- `training_cohort_scope` (`"xeno_canto_only"` vs `"all_permitted_with_rw_domain_disclosed"`) is explicitly enforced in `derive_training_masks`.
- Kaggle Notebooks 01–06 all pass `--overlay-dir "$OVERLAY_DIR"`, and Notebook 04 uses `within_xc_metadata_plus_duration_oof.parquet` with its matching audit JSON.
- Owner approval metadata in `configs/training/*.yaml` remains unmodified (Dataset v1 approvals only). Full v2 training remains **BLOCKED** pending explicit fresh owner sign-off on the v2 policy YAMLs and regenerated Phase 1.5 / baseline artifacts.
