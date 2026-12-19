# BioCASE Dataset Preparation Pipeline — Master Plan

**Version:** 1.4  
**Date:** 15 December 2026  
**Input root:** `./dataset` (configured in `configs/dataset_v1.yaml`; resolves to `D:\Thesis\BioCASE-Audio-System\dataset` on the active workstation)  
**Output root:** `../biocase_dataset_v1_r2`  
**Companion research plan:** `MASTER_PLAN_v1.4.md`  
**Release target:** BioCASE Dataset v1

---

## 1. Purpose and boundaries

Build one reproducible, bounded-memory pipeline that inventories and prepares the complete unified BioCASE corpus for model development. The active input is the single configured root `./dataset` (resolving to `D:\Thesis\BioCASE-Audio-System\dataset` on the active workstation; historical snapshots in `report/_dataset_audit/` record the earlier `D:\Thesis\dataset` location unmodified), which contains the current audio collection arranged into species/sound-category folders.

The pipeline must preserve source files, discover the actual download-site provenance of individual recordings, validate audio integrity, identify duplicate/related recordings, preserve recording-level label uncertainty, freeze leakage-aware groups and splits, produce canonical audio and evaluation indexes, measure source/class shortcuts, and publish a versioned dataset release.

The folder/category and download-site provenance are independent attributes. The pipeline must not assume that all files in a folder came from one website or that one website contributes to only one folder. It must not infer download source from codec, sample rate, channels, duration or acoustic signature. Unknown provenance remains explicitly unknown.

**Dataset v1 does not train a bird detector, train teacher heads, perform MIL optimization, select a final architecture, or claim ESP32 feasibility.** Fixed pretrained-model inference may be included as evidence-only contamination screening after split freeze, provided the model contract and exposure are verified. Training, model selection and firmware benchmarking belong to later workstreams.

The pipeline scans only the configured unified root. Any future addition of another root requires an explicit owner decision, a new configuration and a new dataset version.

## 2. Research objective and label contract

### 2.1 Target taxonomy

| Target ID | Common name | Scientific name |
|---|---|---|
| `red_billed_quelea` | Red-billed Quelea | *Quelea quelea* |
| `village_weaver` | Village Weaver | *Ploceus cucullatus* |
| `common_bulbul` | Common Bulbul | *Pycnonotus barbatus* |

Preserve original non-target bird and environmental labels as auxiliary evidence. Do not collapse `Others` or `Background` into a confirmed negative class without source and contamination evidence.

### 2.2 Label scope

Folder/category labels and most download-site labels are recording-level. They may identify what is reported to occur in a recording but do not localize the target to every time interval. Keep separate:

- original folder/category label;
- original source-provided species/event label;
- canonical target mapping;
- recording/bag-level state;
- independently localized interval/window evidence, where available;
- fixed-model silver evidence;
- candidate weak-negative status;
- unknown, mixed, disputed or unresolved content.

Every target label row must provide `state` (`1`, `0`, `unknown`), `label_scope`, `label_origin`, `label_strength`, nullable `label_weight`, `weight_policy`, `loss_mask`, `weak_negative_eligible` and `eval_label_basis`. In Dataset v1 set `label_weight=null` and `weight_policy=unset_downstream`. The structural gate checks state/scope/origin/strength/loss mask; it must not require an invented numeric weight. Unknown is never converted to zero automatically.

No recording-positive label may be copied to every window. Activity tiers do not establish species identity. A window-positive requires independent interval-localizing evidence; otherwise the window label remains unknown and positive supervision remains at bag level.

### 2.3 Candidate-negative rule

A recording may be marked `weak_negative_eligible=1` only when source evidence supports an exclusive non-target bird species or a known non-bird environmental source category, available metadata contains no target/co-occurrence evidence, and the fixed-model contamination screen (if available) has not flagged possible target contamination. Model non-detection is not evidence of absence.

Weak-negative rows default to `loss_mask=0` and `label_weight=null` for training. They may be used in declared bag-level evaluation only where the eligibility conditions are met. For E1/E6 recording-bag AP, the negative set is only permitted weak-negative-eligible recording bags; unknowns are excluded. Window-level AP without localized window labels is prohibited.

### 2.4 Formal-use status

Every verified source record carries `formal_use_status`: `permitted`, `pending`, `not_permitted` or `unknown`, plus source terms/license evidence, attribution, decision date and authority. Only `permitted` items/groups may enter formal train, validation or locked-test assignments. Unknown or unresolved data remains inventoried but outside formal model views. Apply the same rule to every download site; do not create source-specific defaults without evidence.

---

## 3. Input facts and provenance policy

### 3.1 Active input root

`./dataset` (`D:\Thesis\BioCASE-Audio-System\dataset`) is the one active root. Its current folders are source-provided species/sound categories. Keep the relative folder path and original label as immutable facts. Never rename or reorganize the source tree during pipeline execution.

### 3.2 Audit snapshot

The latest inventory scan reported 5,445 audio files, approximately 21.58 hours and 4.22 GB:

| Folder category | Files | Approximate duration |
|---|---:|---:|
| Red-billed Quelea | 1,286 | 1.665 h |
| Village Weaver | 1,239 | 3.059 h |
| Common Bulbul | 1,051 | 4.637 h |
| Others | 949 | 10.941 h |
| Background | 920 | approximately 1.28 h |
| **Total** | **5,445** | **21.58 h** |

Reported technical totals: 4,314 WAV, 1,131 MP3, sample rates from 8–96 kHz, 4,510 mono and 935 stereo. FFprobe inspected all 5,445 file headers; a full decode and integrity test remains required. The pipeline must recompute all counts and must not use these values as fixed acceptance totals.

### 3.3 Provenance fields and source matching

Determine source provenance using, in descending order of confidence:

1. original source recording ID and source-page URL;
2. download manifest or original metadata sidecar;
3. embedded tags or source-specific filename pattern verified against that source's official format;
4. exact hash match to a known source manifest;
5. corroborating recording metadata such as recordist, location, date and title.

Store source-site identity separately from folder labels. A source-specific parser (for example, a dataset clip ID/fold parser) may operate only on files for which that source is established. A folder name, sample rate, codec, channel count or duration alone is insufficient evidence. If evidence is incomplete, use `source_site=unknown`, `source_dataset=unknown` or a bounded confidence value, with an explanation.

For every file preserve original relative path, folder labels, filename, file hash, source URL/ID, source species/event name, recordist, date, locality, license, attribution, download metadata and parser/evidence fields where available. The source website list is discovered from this corpus; it is not pre-assigned from folder names.


---

## 4. Non-negotiable processing principles

1. **Source immutability:** never move, rename, delete, overwrite or modify source files.
2. **Single root:** Dataset v1 scans only the configured unified root. Do not silently include other roots.
3. **Separate facts and policy:** preserve observed metadata in immutable fact tables; store label/split/eligibility decisions in versioned policy tables; create derived manifests as disposable views.
4. **Stable identity:** distinguish file instance, byte content, decoded audio content, recording, hard group and session group.
5. **Unknown is not negative:** never infer target absence from missing labels or a model non-detection.
6. **No window label inheritance:** recording-positive does not make every crop positive.
7. **No model-based evaluation selection:** primary evaluation windows use a fixed-hop, non-learned index.
8. **No padding for student/evaluation windows:** under-length recordings remain in the corpus but are ineligible for that window length. Teacher-specific padding, if required, is a separate evidence product.
9. **Split before windows/augmentation:** group assignments are frozen before generating windows or training augmentation views.
10. **Formal-use gate:** only sources marked `permitted` may enter formal train/validation/locked-test views.
11. **Conservative duplicates:** fingerprint candidates are not hard duplicates until independently confirmed.
12. **Reproducibility:** pin decoders, resamplers, configs, environment and random seeds; publish checksums.

## 5. Architecture and identity model

### 5.1 Facts, Policy and Views

- **Facts:** immutable inventory, original hashes, decoded measurements, source metadata, labels as supplied, model outputs and observed relationships.
- **Policy:** versioned folder-to-target mapping, formal-use status, label state, negative eligibility, duplicate/session thresholds and split assignments.
- **Views:** canonical audio, window indexes, training/evaluation manifests, augmentation pools, reports and dataset card. Views can be regenerated from facts plus policy.

### 5.2 Stable identifiers

| ID | Definition |
|---|---|
| `root_id` | Configured ID for the one active corpus root. |
| `instance_id` | One physical file instance, derived from `root_id` and normalized relative path. |
| `content_id` | SHA-256 of original file bytes. |
| `audio_content_id` | Hash of decoded PCM under the pinned decoder and normalization contract. |
| `source_recording_id` | Recording ID assigned by the actual source site/dataset, if verified. |
| `recording_id` | Canonical recording entity, with derivation evidence if no source ID exists. |
| `hard_group_id` | Component of exact duplicates, confirmed excerpts or verified parent/segment identities. |
| `session_cluster_id` | Verified common recording/acquisition session. |
| `split_group_id` | Indivisible unit formed by hard groups joined by verified session links. |

All release tables use relative POSIX paths. Absolute input/output paths appear only in local configuration and run metadata. Source ID and source-site fields must not be synthesized from folder labels.

---

## 6. Execution model and stage order

The local deterministic workflow is split into Pass A1 and Pass A2. It must run with bounded memory on Windows CPU and stream files rather than loading the corpus into RAM.

Main command:

```powershell
python -m biocase_pipeline run --profile local --config configs/dataset_v1.yaml
```

### 6.1 Authoritative stages

Use the exact stage keys below. Stage `5` is not a valid key; the two label/evidence steps are `5a` and `5b`.

| Order | CLI key | Pass | Operation | Dependency |
|---:|---|---|---|---|
| 1 | `0` | A1 | Initialize run, validate config, register the one root, check output path and disk space. | — |
| 2 | `1` | A1 | Recursive inventory, folder/category labels, byte hashes and stable IDs. | 0 |
| 3 | `2` | A1 | Full decode, signal-health measures and duplicate-analysis PCM representation. | 1 |
| 4 | `3` | A1 | Download-site/source provenance, original metadata, license and formal-use evidence. | 1–2 |
| 5 | `4` | A1 | Exact/near-duplicate detection and parent/session relationship graph. | 2–3 |
| 6 | `5a` | A1 | Source/folder-only recording labels, taxonomy mapping and provisional label/negative contract. | 1–4 |
| 7 | `6` | A1 | Hard/session groups, group-aware splits, exclusion impact and owner freeze checkpoint. | 0–5a |
| 8 | `7` | A2 | Canonical 32/16 kHz mono audio from original decoded sources. | 6 |
| 9 | `5b` | A2 | Optional fixed pretrained bird-detector contamination evidence from original decode. | 6 and verified model config |
| 10 | `8` | A2 | Non-learned activity metrics and fixed-hop coverage index. | 6–7; independent of 5b |
| 11 | `9` | A2 | Candidate-negative strata and independent negative-hour accounting. | 5a, 5b if available, 7–8 |
| 12 | `10` | A2 | No-padding window eligibility and fixed-hop evaluation indexes. | 6–9 |
| 13 | `11` | A2 | Metadata and low-activity acoustic shortcut diagnostics. | 6–10 |
| 14 | `12` | A2 | Split-aware augmentation configurations and source-pool manifests. | 6, 9–10 |
| 15 | `13` | A2 | Structural release validation, checksums, dataset card and release manifests. | 0–12 |

**Pass A1** comprises `0,1,2,3,4,5a,6`. Stages 0–5a can produce provisional artifacts before every source-use status is resolved, but Stage 6 must not freeze formal splits until the configuration and all entering source-use statuses are approved.

**Pass A2** comprises `7,5b,8,9,10,11,12,13`. Stage 5b runs only after the split freeze; it may update contamination and negative eligibility but must never modify group IDs, split assignments, folder labels or formal-use status. Stages 5b and 8 may run independently after Stage 6.

The CLI must support `--dry-run`, `--resume`, `--verify-only` and `--stage 0|1|2|3|4|5a|5b|6|7|8|9|10|11|12|13`. Reject ambiguous `--stage 5`.

### 6.2 Fixed pretrained model evidence

BirdNET or another fixed pretrained bird detector may be used only as an evidence-only contamination screen after split freeze, if its model/version, license, species-label support and input contract are verified. A proposed sensitive threshold is `0.05`; it flags possible contamination, not target truth. Prepare input directly from the original decode using the model's verified input rate/channels/scaling. Do not use the filtered 32 kHz canonical derivative unless that is the verified model input. Record model exposure for each source/file; a model cannot be called independent where its training data may overlap the tested recording source.

A positive flag creates `possible_target_contamination`; it does not become a confirmed label. A non-detection cannot clear a candidate negative. Model firing locations do not select primary evaluation windows. If the detector does not support one target, mark that target unsupported and do not substitute a related species class. Dataset v1 can still complete without this evidence stage, but the release card must state that contamination screening was incomplete.

### 6.3 Optional Kaggle evidence profile

A separate optional command may compute fixed-model embeddings/prediction caches on Kaggle:

```bash
python -m biocase_pipeline run --profile kaggle-evidence --config configs/dataset_v1.yaml
```

It must import/export using the frozen dataset and split manifests, IDs and checksums. It cannot change source facts, formal-use status or frozen split assignments. Kaggle environments may be offline; all required model weights and dependencies must be packaged and verified before the run.

### 6.4 Teacher-specific inputs

If a fixed teacher requires longer input than the original clip, any padding is teacher-only and must be recorded separately with model ID/version, source duration, expected duration, padding method and `padded_fraction`. Do not tile/repeat clips. Teacher-padded material is not a student training window or primary evaluation window and does not create a window label.

---

## 7. Stage requirements

### Stage 0 — Run initialization and root registration

- Validate that `primary_root` resolves to the configured unified dataset root (`./dataset`, or an explicitly approved equivalent) and derive a relocation-independent `root_id`.
- Register exactly one active input root with a stable `root_id`.
- Confirm the output root is outside the input root; reject nested output paths.
- Check available disk space, config schema/version, package versions and safe-resume state.
- Create immutable config snapshot (archiving any prior differing snapshot to `config_history/` rather than silently overwriting), run metadata (including informational `git_commit` separate from processing `code_fingerprint`), log and status record.
- Do not traverse external roots, junctions or symlinks outside the configured root.

Outputs: `run_metadata.json`, `config_snapshot.yaml`, `config_history/` (when config changes), `registered_roots.parquet`, `stage_status.json`, run log.

### Stage 1 — Recursive inventory and identifiers

- Enumerate audio files and related metadata/sidecars without modifying the tree.
- Store normalized relative path, filename, extension, byte size, timestamps, folder labels and file type.
- Compute SHA-256 `content_id` for original bytes.
- Create `instance_id` using root ID and normalized relative path.
- Preserve full folder/category path as raw source-provided category; do not map a target label until the taxonomy policy is applied.
- Detect symlinks, junctions, archives and nested paths that could cause repeated traversal.
- Record duplicates as file facts; do not delete them.

Outputs: `files.parquet`, `folder_taxonomy.parquet`, `file_hashes.parquet`, `inventory_report.md`.

### Stage 2 — Full decode and signal-health audit

Decode every supported audio file fully with a pinned FFmpeg build. Record success/failure, native sample rate, channels, codec/container, bit depth, duration, decoded sample count, non-finite samples, truncation evidence and any recovery attempt.

Measure silence/near-silence, zero runs, clipping, peak/RMS, DC offset, noise floor, dynamic range, effective bandwidth and suspicious repeated blocks. For stereo, record channel correlation, dead/imbalanced channels and anti-phase/cancellation risk before choosing a downmix rule.

Generate a temporary duplicate-analysis representation directly from original decoded audio: 16 kHz mono float PCM using the pinned decoder and configured `soxr` resampler. Follow the configured stereo `downmix_policy`: select a safe active channel when one channel is dead or clearly dominant, downmix only balanced non-antiphase stereo, and mark ambiguous symmetric anti-phase or silent/unusable recordings unavailable (`dup_status != "ok"`, empty hash) rather than averaging opposite-phase channels to silence. Report `channel_imbalance_db` as null/undefined when a dead channel has zero/sub-floor energy rather than clamping artifacts. Store parameters, `downmix_policy`, and installed `soxr` version in Stage 2 fingerprints so library upgrades invalidate stale outputs, and verify source audio SHA-256 hashes against Stage 1 before `--resume` skips or reuses batch checkpoints. This is not the canonical model audio.

Do not remove invalid files. Mark `integrity_disposition` (`eligible`, `hold_uncertain_integrity`, `ineligible_truncated_or_corrupt`), `model_eligible`, `recovery_status` (`not_needed` for eligible files; `not_attempted` when recovery was not run on ineligible/uncertain files), and `ineligibility_reason`; files with `uncertain` truncation/warning status must be held (`model_eligible=false`) rather than silently treated as eligible. Retain a recovery attempt only if the recovered file passes the same validation criteria.

Outputs: `decode_results.parquet`, `audio_measurements.parquet`, `signal_health.parquet`, `stereo_diagnostics.parquet`, `duplicate_analysis_manifest.parquet`, `decode_report.md`.

### Stage 3 — Download-site provenance, metadata and licensing

- Verify current source audio files, relevant sidecars (`.json`, `.csv`, `.tsv`), and any configured external provenance manifest (`paths.external_provenance_manifest`) still match recorded SHA-256 hashes before extracting provenance, skipping on `--resume`, or passing `--verify-only`.
- Read original URLs, IDs, titles, creators/recordists, location/date, source species/event labels, license/attribution, sidecars, external provenance manifests, embedded tags (ignoring encoder-only tags such as `ISFT`/`TSSE`/`TENC`), and download manifests.
- Identify each actual website/source collection from file-level evidence. Preserve `source_site`, `source_dataset`, `source_recording_id`, `source_id_verification_status`, `source_page_url`, `source_file_url`, `source_label`, `recordist`, `recording_date`, `locality`, `license`, `compilation_license`, `license_url`, `attribution`, `provenance_method`, `provenance_confidence`, `provenance_conflict_flag`, `raw_ei_token`, `raw_selection_token`, `raw_session_candidate_key`, `cross_split_weak_date_overlap`, `cross_split_session_candidate`, `cross_split_evidence_tier`, and validated `formal_use_status` (invalid or missing values coerce to `unknown` and never imply permission). Never overwrite an individual recording license with a compilation-level license, never make unsupported legal-compatibility claims, distinguish filename-derived identifiers from independently verified source evidence, and separate weak date-only overlaps from stronger session/timestamp/selection/ID candidates.
- Keep folder/category and source-site fields independent. One source may feed multiple categories; one category may contain multiple sources.
- Use source-specific filename/ID parsers only after source identification. If source ID patterns conflict, preserve the raw value and flag the conflict rather than choosing one silently.
- Resolve source usage terms and attribution where possible. Store a citation/link to source terms and the evidence for formal-use status. Unknown/pending/not-permitted data remains outside formal splits.
- Optional API enrichment must be cached and reproducible; the pipeline must still work if an API key/network is unavailable.
- Do not infer provenance from codec, sample rate, file duration, channels or acoustic chain.

Outputs: `source_metadata.parquet`, `source_recordings.parquet`, `license_attribution.parquet`, `provenance_coverage_report.md`, `unresolved_provenance.parquet`.

### Stage 4 — Duplicate detection and relationship graph

Do not run naive all-pairs waveform correlation. Use a staged process:

1. Original-byte SHA-256 equality.
2. Decoded-PCM hash equality under the pinned decode/normalization contract.
3. Verified source recording IDs, parent/segment IDs and explicit download manifest relationships.
4. Named fingerprint candidate generator: `audfprint` landmark/constellation fingerprints on the Stage 2 16 kHz mono duplicate-analysis representation.
5. Confirm shortlisted matches using offset consistency, aligned log-Mel patch similarity or cross-correlation, duration/overlap consistency and source metadata.
6. Optional embedding-neighbor retrieval can propose candidates but never proves identity.

Calibrate fingerprint thresholds and minimum useful duration against planted positive controls (offset excerpts, re-encodes, gain changes, noise and varied overlap) and true-negative controls (different sessions of the same species and similar soundscapes). Exact byte duplicate recovery must be 100% on planted exact controls. Near-duplicate auto-hard-linking is disabled unless the control suite demonstrates zero false hard merges. Otherwise retain candidates as soft links or quarantine from locked evaluation.

Relationship types:

- `hard_content`: exact duplicate, confirmed excerpt or verified parent/segment identity;
- `verified_session`: same verified recording/acquisition session;
- `soft`: recordist/site/source similarity or moderate/unverified content match.

Do not merge every recording from the same site/source chain into one hard group. Store method, score, threshold, confidence, supporting evidence and policy version on every relationship edge. Cross-class duplicate conflicts are flagged and excluded from affected formal evaluation until resolved.

Outputs: `duplicate_exact.parquet`, `duplicate_candidates.parquet`, `group_links.parquet`, `hard_groups.parquet`, `session_clusters.parquet`, `soft_group_attributes.parquet`, `duplicate_validation_report.md`.

### Stage 5a — Source/folder label mapping (before split freeze)

This stage uses source metadata and folder/category labels only; it does not use BirdNET/Perch or any learned audio score to assign source labels, negative eligibility or splits.

- Preserve raw folder labels and raw source labels.
- Map folder/source categories to canonical target IDs using an explicit reviewed taxonomy table.
- Support multi-label recording bags where source evidence indicates co-occurrence.
- Store the original evidence and mapping rule/version for every mapping.
- If source and folder labels conflict, retain both, set the canonical mapping unresolved and create a review item; do not overwrite one with the other.
- Generic `Others`, generic `Background`, mixed species categories and unknown source labels remain unknown for target absence unless they meet the weak-negative rule.
- Build the per-target `{1,0,unknown}` state contract with scope, origin, strength, null weight, `weight_policy=unset_downstream`, loss mask and `eval_label_basis`.
- Default weak negatives to `loss_mask=0`; only mark `weak_negative_eligible=1` when the source evidence rule is satisfied.

Outputs: `label_evidence.parquet`, `canonical_label_map.parquet`, `target_labels.parquet`, `training_label_contract.yaml`, `review_items.parquet`.

### Stage 6 — Hard/session groups, split assignments and freeze

Create split groups before any window enumeration or augmentation.

**Grouping:** hard content groups comprise exact duplicates, confirmed excerpts and verified parent/segment relationships. Verified session clusters are created only from explicit source session/parent IDs or sufficiently exact metadata evidence with documented rules. Recordist-only, broad locality, same website or similar codec are soft attributes. The `split_group_id` is the indivisible union of hard groups connected by verified session links.

**Group-size guard:** apply the guard to both hard groups and session-expanded split groups. Flag any component exceeding either 5% of any target class's file instances or 50 instances overall. Stop automatic merging for uncertain/moderate edges. Never break a verified indivisible component to satisfy the cap; if it is oversized, report `grouping_infeasible` and block the affected formal freeze pending owner disposition.

**Split roles:** assign whole `split_group_id` units to train, validation and locked test according to the proportions, seed, fold count and stratification policy in the owner-approved config. The split must balance target/source support as far as the available independent groups permit. Do not treat windows as independent split units. If support is insufficient for a target/role, mark the evaluation infeasible instead of duplicating or fabricating groups.

**Possible overlap across roles:** a confirmed hard/session relation must not cross roles. If a moderate candidate crosses train and locked test, preserve the edge as soft, flag `possible_overlap_cross_split`, and publish full locked-test results plus a candidate-clean subset excluding linked test-side candidates. Do not call the relation confirmed. If later evidence confirms a hard/session link, create a new split version and regenerate affected assignments; never silently edit the frozen manifest.

**Freeze checkpoint requires:** owner approval of dataset config; source-use decisions for every item entering a formal split; unresolved provenance and license summaries; class/source/session group counts; group-guard impact; split proportions/seed/folds; excluded data counts/durations; and a checksummed frozen split table. All split roles are generated from the unified corpus.

Outputs: `hard_groups.parquet`, `session_clusters.parquet`, `split_groups.parquet`, `split_assignments.parquet`, `cross_split_candidates.parquet`, `pre_freeze_exclusion_impact.md`, `split_freeze_decision.md`, `grouping_feasibility_report.md`.

### Stage 7 — Canonical audio generation

Keep source files unchanged. Proposed settings for owner approval:

- decoder: pinned FFmpeg build;
- resampler: `soxr` VHQ;
- passband fraction: approximately `0.91` of output Nyquist;
- target rates: 32 kHz and 16 kHz;
- canonical channels: mono, after stereo diagnostics and approved channel/downmix policy;
- canonical storage: WAV, signed PCM int16.

For each target rate, generate directly from the original decoded audio rather than cascading 16 kHz from the 32 kHz derivative. Apply a consistent filter/resampling path to all categories, including sources already at a target rate. Validate effective passband and anti-alias behavior using test signals. Record input/output hashes, versions, PCM scale, rounding, peak and clipping statistics. Proposed passband edges are approximately 14.56 kHz at 32 kHz and 7.28 kHz at 16 kHz; verify with the pinned implementation before release.

Outputs: `canonical_audio_manifest.parquet`, 32/16 kHz WAV derivatives, `resampler_validation.md`, PCM test vectors.

### Stage 5b — Fixed-model contamination evidence (after split freeze)

Run only after Stage 6 and never use outputs to alter split assignments, group identity, source labels or formal-use status. Use a verified fixed pretrained model such as BirdNET only if its species support, license and input contract are checked. The proposed sensitive contamination flag threshold is `0.05`; do not use it as a label threshold. Generate model input directly from original decoded audio using the verified model contract, not from a filtered canonical derivative unless explicitly required by the model.

Store model version, supported labels, exact input representation, score/time, model exposure and flag evidence. A target firing creates `possible_target_contamination`; non-detection does not clear a negative. If unavailable, record the stage as skipped/incomplete and disclose it.

Outputs: `model_evidence.parquet`, `target_contamination_candidates.parquet`, `post_evidence_exclusion_impact.md`.

### Stage 8 — Non-learned activity and coverage

Proposed activity settings for owner approval: 25 ms frame, 10 ms hop, 1–8 kHz analysis band, per-recording noise floor as the 20th percentile of valid-frame log energy. Tiers: low +3 to less than +6 dB above noise floor; medium +6 to less than +12 dB; high at least +12 dB; below +3 dB is inactive/uncertain. Keep raw measures and mark insufficient data as unknown.

Activity is not a species label. Do not delete quiet recordings or select primary evaluation windows by activity/model firing. The tiers are secondary reporting strata.

Outputs: `activity_intervals.parquet`, `activity_summary.parquet`, `coverage_report.md`.

### Stage 9 — Negative strata and independent negative duration

Build distinct strata for known non-target birds, known non-bird environmental sounds, mixed/unknown recordings and target-positive bags. Apply the Stage 5a weak-negative rule and Stage 5b contamination flags. Never label `Others` or `Background` negative solely from folder name. Estimate negative hours after removing duplicates, overlaps, non-permitted sources and contaminated/candidate recordings. Report independent recording/session groups as well as total hours; do not double-count overlapping windows.

Outputs: `negative_strata.parquet`, `negative_duration_budget.md`, `negative_eligibility_report.md`.

### Stage 10 — Window eligibility and evaluation index

Evaluate candidate student window lengths 1.0, 1.5, 2.0 and 3.0 seconds; a 5.0-second teacher/context view may be reported separately if useful. No padding or tiling for student/evaluation windows. A recording shorter than a window remains inventoried but is ineligible for that length.

Primary evaluation index: deterministic fixed-hop windows from all eligible permitted recordings. Activity tier is a secondary stratum only. Proposed hop is 50% of window length; make it configurable and store exact sample boundaries. For window-length comparisons, report both each length's full eligible set and the intersection of recordings eligible at every compared length.

Each index row stores recording/group/split IDs, start/end sample, sample rate, window length/hop, padding status, label state/scope, `eval_label_basis`, eligibility reason and source evidence IDs. Natural window metrics require localized labels; bag labels may support recording-level aggregation only.

Outputs: `window_eligibility.parquet`, `evaluation_window_index.parquet`, `window_coverage_report.md`.

### Stage 11 — Source shortcut diagnostics

Run:

1. metadata-only logistic/regression baseline using technical features;
2. expanded metadata baseline including verified source-site/recording identifiers;
3. low-activity acoustic probe using long-term average spectrum and/or MFCC summary statistics with logistic regression and grouped cross-validation;
4. in-source versus held-out-source comparisons where enough independent groups exist.

Use only non-learned signal activity to identify low-activity regions. These diagnostics assess source/class confounding; they are not detector metrics. Record feature definitions, group splits, sample coverage, model and metrics.

Outputs: `shortcut_features.parquet`, `shortcut_probe_results.parquet`, `source_confounding_report.md`.

### Stage 12 — Split-aware augmentation configuration

Store augmentation recipes, ranges, seeds, source manifests and compatibility rules. Do not materialize a large augmentation library unless a later experiment requires it. No validation/locked-test source may appear in a training augmentation pool. Use class-independent transform sampling so a transform or codec does not become a class identifier. Synthetic mixture labels use `eval_label_basis=synthetic_constructed`; source foreground purity remains `unverified` unless independently localized.

Outputs: `augmentation_config.yaml`, `augmentation_pool_manifest.parquet` (if materialized), `augmentation_policy.md`.

### Stage 13 — Dataset release validation

Validate all primary/foreign keys, row uniqueness, file counts, audio hashes, formal-use status, label contract, group/split exclusivity, canonical audio hashes, no-padding eligibility, index consistency, augmentation split safety and reproducibility. Compare pre/post source hashes to prove no source file changed.

Outputs: `dataset_card.md`, `limitations_and_claims.md`, `final_audit_report.md`, `release_manifest.json`, `checksums.sha256`, `release_validation.json`, `dataset_v1_schema.md`.

---

## 8. Data schema requirements

Parquet is the canonical tabular format. CSV/JSON/Markdown exports are generated from Parquet and are not independently maintained sources of truth. All primary keys are unique, all foreign keys resolve, and all times/samples have explicit units.

| Table | Primary key | Required content |
|---|---|---|
| `files` | `instance_id` | `root_id`, relative path, filename, extension, size, timestamps, folder/category path, `content_id`, inventory status. |
| `audio_measurements` | `instance_id` | decoder/version/status, codec/container, native rate/channels/bit depth, decoded samples, duration, `audio_content_id`. |
| `signal_health` | `instance_id` | silence/zero runs, clipping, DC, RMS/loudness, noise floor, bandwidth, spectral ratios, stereo diagnostics. |
| `source_metadata` | `source_metadata_id` | `instance_id`, `source_site`, `source_dataset`, `source_recording_id`, source URLs, original label, recordist, date/location, license, attribution, provenance method/confidence, `formal_use_status`. |
| `label_evidence` | `evidence_id` | entity ID, original/canonical label, scope, evidence type/strength, source, model ID/version/exposure, confidence and uncertainty. |
| `target_labels` | `target_label_id` | entity ID, target/auxiliary ID, state, scope, origin, strength, nullable weight, weight policy, loss mask, weak-negative eligibility, evaluation basis, evidence IDs. |
| `group_links` | `link_id` | left/right instance IDs, relation type, method, score, threshold, confidence, evidence and policy version. |
| `hard_groups` | `hard_group_id` | member IDs, component size and evidence summary. |
| `session_clusters` | `session_cluster_id` | member IDs, session evidence, confidence and rule version. |
| `split_groups` | `split_group_id` | member hard/session groups, member instances and construction evidence. |
| `split_assignments` | `instance_id` | hard/session/split group IDs, split/fold/role, `formal_use_status`, assignment reason and frozen version. |
| `review_items` | `review_item_id` | item type, entity IDs, severity, evidence, default disposition and review state. |
| `activity_intervals` | `activity_id` | instance/group/split IDs, start/end samples, features, activity tier and uncertainty. |
| `window_eligibility` | composite key | instance/group/split, rate, window length, eligible duration and reason. |
| `evaluation_window_index` | `window_id` | instance/group/split, boundaries, rate/length/hop, padding status, label status and evaluation basis. |
| `negative_strata` | `negative_record_id` | entity, stratum, purity status, label state, eligibility and evidence. |
| `canonical_audio` | `derivative_id` | instance ID, rate, channels, PCM scale, decoder/resampler, output hash/path. |
| `model_evidence` | `model_evidence_id` | instance/window, model/version, exposure, input contract, target label, score/time and flag. |

Use explicit integer/string/boolean/float/timestamp dtypes. Declare foreign keys between all child tables and `files`, `source_metadata`, `label_evidence`, group and split tables. Composite keys must include the policy/config version where the same entity can have multiple derived policies.

---

## 9. Output directory layout

```text
biocase_dataset_v1/
  run_metadata.json
  config_snapshot.yaml
  logs/
  facts/
    files.parquet
    audio_measurements.parquet
    signal_health.parquet
    source_metadata.parquet
    label_evidence.parquet
    group_links.parquet
  policy/
    taxonomy_mapping.yaml
    formal_use_decisions.parquet
    target_labels.parquet
    split_assignments.parquet
    policy_versions.json
  derived/
    audio_16k/
    audio_32k/
    activity/
    windows/
    negative_strata/
    augmentation/
    model_evidence/
  reports/
  release/
    dataset_v1_schema.md
    dataset_card.md
    limitations_and_claims.md
    release_manifest.json
    checksums.sha256
    release_validation.json
```

Folder names may be adjusted for implementation clarity, but the facts/policy/derived separation and all release artifacts must remain identifiable.

## 10. Configuration and reproducibility

All processing parameters belong in `configs/dataset_v1.yaml`; code must not quietly override them. Values marked proposed must receive owner approval before release. Pin Python and package versions, FFmpeg build, resampler build, BirdNET weights/package when used, and OS-specific behavior. Store the config snapshot and environment lock with every run.

The local process must stream audio and tables in batches. Do not load all decoded waveforms into RAM. Estimate output storage before canonicalization and stop safely if the configured reserve is unavailable. Support checkpointed resume and verify-only operation.

The same pinned environment/config must reproduce canonical audio hashes and split/label tables, apart from run timestamps and log-only fields. Cross-environment PCM comparisons must use a documented tolerance and test vectors.

## 11. Structural release gates

### Inventory and provenance

- Every in-root audio file is represented once as an `instance_id`.
- Fresh inventory counts are reported; the current 5,445-file snapshot is not hard-coded.
- Folder/category labels and download-site provenance are stored separately.
- Source parser coverage and unresolved source identities are reported.
- Formal-use status and license evidence exist for every item entering formal splits; only `permitted` items are eligible.
- No source is attributed from technical format or folder name alone.

### Audio and canonicalization

- Every audio file has a full-decode status and failure reason where applicable.
- Truncation, non-finite samples, clipping, padding/silence, bandwidth and stereo risks are measured.
- Eligible files have 16/32 kHz derivatives or a documented reason for ineligibility.
- Originals remain unchanged; canonical outputs pass resampling/PCM test vectors.

### Duplicates, groups and splits

- Exact duplicate controls recover 100% of exact matches.
- Near-duplicate auto-hard-links are disabled unless planted/true-negative controls demonstrate zero false hard merges.
- All verified hard/session-linked instances remain in one split group.
- No `split_group_id` crosses train/validation/locked-test roles.
- Component-size guard is applied to hard groups and session-expanded split groups; verified oversized components block the affected freeze.
- Moderate cross-split candidates are flagged and full/candidate-clean locked-test reporting is produced.
- Split configuration, seed, folds and final assignments are frozen and checksummed.

### Labels and evaluation

- Every target-label row has valid state/scope/origin/strength/loss-mask values; `label_weight` is nullable.
- Unknown is never silently converted to zero.
- Weak-negative eligibility has explicit evidence; E1/E6 AP excludes unknowns and uses only permitted weak-negative-eligible bags as negatives.
- No recording label is silently propagated to window ground truth.
- Primary evaluation index is fixed-hop and model-independent; activity tiers are secondary.
- Natural window-level metrics are not produced without localized labels.
- Negative-hour estimates exclude duplicate/overlap/non-permitted/contaminated material and report independent group counts.

### Reproducibility and release

- Tables have unique primary keys and valid foreign keys.
- Repeated pinned runs reproduce the same canonical audio hashes and split/label policy tables.
- All output artifacts have code/config/source provenance.
- Dataset card, limitations/claims, schema, checksums, release manifest and validation report are present.

## 12. Diagnostic reports required

Even when they do not block the basic technical dataset build, report:

- class/source file, duration and independent-group counts;
- provenance coverage and unresolved source identity;
- source-use status counts and license restrictions;
- duplicate candidate recall/precision and false-hard-merge controls;
- session-link coverage and soft relation counts;
- metadata-only and low-activity acoustic shortcut performance;
- fixed-hop window coverage by class/source/split/window length;
- window-length common-eligible-set comparisons;
- contamination-screen coverage and unsupported model labels;
- independent candidate-negative hours and group count;
- effective bandwidth and source technical differences;
- any source-held-out evaluation marked infeasible due to insufficient independent groups.

Do not invent a universal numeric pass threshold for shortcut classifier accuracy. Its purpose is to identify possible source/class leakage. Report group-aware metrics and uncertainty.

## 13. Implementation handoff

Before code:

1. Gemini or another implementation agent produces a typed schema document and config implementation plan from this specification.
2. The owner reviews and approves the schema, configuration values, source-use policy, split allocation and fingerprint/activity parameters.
3. Implement Stages 0–3 first and inspect the resulting unified-root inventory, decode and provenance reports.
4. Implement Stages 4–6 and stop at the split-freeze checkpoint for owner review.
5. Implement Pass A2 against the frozen assignments.

Do not ask an agent to implement every stage in one unreviewed task. Do not let an implementation agent decide source permissions, infer source website from technical metadata, change label semantics or revise a frozen split without explicit approval.

## 14. Known limitations

- Source recording labels do not provide interval-level ground truth.
- No human-annotated natural gold set is planned.
- The download source may remain unknown for some files after investigation.
- Source/class confounding may remain even after canonical resampling.
- A target-positive recording can contain target-free windows; a generic negative folder can contain target events.
- Candidate negative hours are not verified target-absent hours.
- ESP32 performance cannot be claimed until the board, microphone and firmware path are confirmed and tested.
