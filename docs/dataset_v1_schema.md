# BioCASE Dataset v1 — Schema Reference & Methodological Extensions

**Specification version:** `1.4`  
**Pipeline coverage:** Stages `0–13` (complete Pass A1 + Pass A2 implementation)

For full upstream requirements and freeze rules, see [docs/MASTER_PLAN_v1.4.md](file:///d:/Thesis/BioCASE-Audio-System/docs/MASTER_PLAN_v1.4.md) and [docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md](file:///d:/Thesis/BioCASE-Audio-System/docs/BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md).

---

## 1. Stage Artifact Inventory

### Stages 0–3 (Foundation, Audio Health, Provenance)
- `config_snapshot.yaml`, `config_history/*.yaml`, `run_metadata.json`, `stage_status.json`, `registered_roots.parquet` (Stage 0)
- `facts/files.parquet`, `facts/folder_taxonomy.parquet`, `facts/file_hashes.parquet` (Stage 1)
- `facts/decode_results.parquet`, `facts/audio_measurements.parquet`, `facts/signal_health.parquet`, `facts/stereo_diagnostics.parquet`, `facts/duplicate_analysis_manifest.parquet` (Stage 2)
- `facts/source_metadata.parquet`, `facts/source_recordings.parquet`, `facts/license_attribution.parquet`, `facts/unresolved_provenance.parquet` (Stage 3)

### Stage 4 (`src/biocase_pipeline/stages/stage4.py`)
- `facts/group_links.parquet`: pairwise duplicate/near-duplicate/session edges with `link_id`, `left_instance_id`, `right_instance_id`, `relation_type` (`hard_content`, `verified_session`, `soft`), `method`, `score`, `threshold`, `confidence`, `cross_class_conflict`, `evidence`.
- `facts/hard_groups.parquet`: connected components over exact byte SHA-256, exact decoded PCM SHA-256, exact 16 kHz dup PCM SHA-256, independently verified source recording IDs, and (only when `auto_near_duplicate_hard_links=true`) thresholded landmark-constellation + aligned cross-correlation matches.
- `facts/near_duplicate_candidates.parquet`: shortlisted spectral-peak constellation pairs with `offset_frames`, `offset_sec`, `confirmation_corr`, `overlap_duration_s`, `promoted_to_hard_link`.
- `facts/session_clusters.parquet`: conservative session clusters (`explicit_source_session_or_parent_id`, verified sequence, or exact `recordist + full date + normalized locality`).
- `facts/soft_group_attributes.parquet`: non-merging soft overlap diagnostics (including RW weak date overlaps and unpromoted near-duplicates).

### Stage 5a (`src/biocase_pipeline/stages/stage5a.py`)
- `facts/label_evidence.parquet`: normalized pre-model evidence rows from folder category, source primary label, `also_species`, and ESC-50 taxonomy (specific avian taxa `1 rooster`, `6 hen`, `9 crow` separated from non-bird environmental classes and generic `14 chirping_birds`, which remains `unknown` and never enters weak negatives).
- `facts/canonical_label_map.parquet`: per-instance summary (`folder_category`, `source_site`, `source_label`, `also_species`, `mapped_targets_positive`, `auxiliary_nature`, `has_label_conflict`).
- `policy/target_labels.parquet`: recording-level three-state supervision (`state` in `{"1", "0", "unknown"}`), nullable `label_weight` (`None`), `weight_policy = "unset_downstream"`, `loss_mask`, `weak_negative_eligible`, `eval_label_basis`.
- `policy/training_label_contract.yaml`: machine-readable summary of Layer 1 contract constraints.
- `policy/review_items.parquet`: queued folder-vs-source or cross-class hard-group conflicts held at `"unknown"`.

### Stage 6 (`src/biocase_pipeline/stages/stage6.py`)
- `policy/split_groups.parquet`: indivisible union of `hard_groups` and `session_clusters`, component-guard flags (`oversized_component_flag`, `grouping_infeasible`), `split_eligible`.
- `policy/split_assignments.parquet`: per-instance split assignment (`train`, `validation`, `locked_test`, `excluded`), `development_fold`, `formal_use_status` (only `"permitted"` enters formal splits), `possible_overlap_cross_split`, `frozen_version`.
- `facts/cross_split_candidates.parquet`: unmerged soft overlap pairs crossing split roles.

### Stage 7 (`src/biocase_pipeline/stages/stage7.py`)
- `canonical_audio/32k/<instance_id>.wav` and `canonical_audio/16k/<instance_id>.wav` (mono signed 16-bit PCM WAVs, each derived directly from native decode with Stage 2 `dup_channel_policy` and ~0.91 Nyquist passband filter).
- `facts/canonical_audio_manifest.parquet`: derivative paths, sample counts, durations, peak/RMS checks, SHA-256 checksums, and skip reasons (`skipped_unavailable_ambiguous_antiphase`, etc.).
- `reports/resampler_validation.md`: synthetic tone passband/alias-attenuation verification results.

### Stage 5b (`src/biocase_pipeline/stages/stage5b.py`)
- `facts/model_evidence.parquet`: window-level detections (`confidence >= min_confidence_flag_threshold`), timestamps (`start_s`, `end_s`), explicit `is_padded` and `teacher_padded_evidence_only` flags, `model_exposure`, and `contamination_flag`. BirdNET exposure is recorded honestly as `verified_external_disjoint` (explicit `known_disjoint_sources`), `possible_public_training_archive_overlap` (e.g., Xeno-canto, Macaulay Library, iNaturalist, Freesound, ESC-50), or `unknown_exposure` (unestablished local/farm sources), never hardcoded `"external_pretrained"`.
- `facts/model_screen_summary.parquet`: per-`(instance_id, model_name)` screen completeness (`ok`, `skipped_below_min_segment`, `skipped_*`), `model_exposure`, unpadded vs padded window counts, peak target & raw class predictions.
- `facts/model_concordance.parquet`: per-`(instance_id, target_id)` comparison across Stage 5a weak bag state, BirdNET v2.4.0 (`birdnet_exposure`), and optional Rwandan FarmMonitoring v9 (`both_models_support_target`, `disagreement_birdnet_only`, `disagreement_rwandan_only`, `unsupported_weak_positive_*`, `rwandan_exposure_blocked_rwtrain`, `rwandan_exposure_caution_rwtest`).
- `facts/target_contamination_candidates.parquet`: non-positive recordings flagged with external model target detections (`birdnet` with `birdnet_exposure`; Rwandan only if explicitly opted in).

### Stage 8 (`src/biocase_pipeline/stages/stage8.py`)
- `facts/activity_intervals.parquet`: merged non-learned 1–8 kHz bandpass energy intervals (`low`, `medium`, `high`) above per-recording 20th-percentile valid-frame noise floor.
- `facts/activity_summary.parquet`: per-instance activity fractions and peak tier (`inactive_or_uncertain` / `unknown` for ultra-short clips; strictly `tier_use = "secondary_reporting_strata_only"`).

### Stage 9 (`src/biocase_pipeline/stages/stage9.py`)
- `policy/negative_strata.parquet`: per-`(instance_id, target_id)` strata (`environment_clean`, `other_bird_clean`, `cross_target_weak_negative_clean`, `quarantined_contaminated`, `screen_incomplete`, `target_positive`, `unknown_not_negative`). Never converts `"unknown"` to `"0"`.
- `reports/negative_duration_budget.md`: unique `hard_group_id` deduplicated clean negative hours per target, split role, and stratum.

### Stage 10 (`src/biocase_pipeline/stages/stage10.py`)
- `policy/window_eligibility.parquet`: no-padding eligibility across student window lengths (`1.0, 1.5, 2.0, 3.0 s`) and optional `5.0 s` teacher view, including `common_eligible_all_student_lengths`.
- `policy/evaluation_window_index.parquet`: fixed-hop (`0.5 * L`) unpadded windows carrying strictly separated columns for `bag_state_*`, `clean_weak_neg_*`, `window_state_*` (`"unknown"` unless independent `paths.localized_annotations_manifest` covers the interval), `silver_state_*`, `birdnet_exposure`, `birdnet_max_conf_*`, `rwandan_max_conf_*`, and `activity_peak_tier`.
- `policy/window_target_labels.parquet`: normalized `{1, 0, unknown}` Layer 2 verified window target label table (`loss_mask = 1` only when human-localized and `formal_use_status == "permitted"`, `label_weight = None`, `weight_policy = "unset_downstream"`).
- `policy/silver_window_labels.parquet`: normalized Layer 4 silver pseudo-window labels (`silver_state` in `{"1", "0", "unknown"}`, `clean_weak_neg_eligible`, `birdnet_exposure`, `is_verified_ground_truth = False`, `may_use_for_natural_window_eval = False`, `silver_loss_mask = 1` strictly for unpadded external-model-localized candidates inside permitted `train` positive bags with allowed disjoint exposure and zero disagreement; `unknown_exposure`, `possible_public_training_archive_overlap` loss masks, `locked_test`, non-detections, and unlocalized weak-negative `bag_state == "0"` windows stay `"unknown"` / masked `0`).

### Stage 11 (`src/biocase_pipeline/stages/stage11.py`)
- `facts/shortcut_features.parquet`: technical metadata, expanded source identifiers, and non-learned low-activity (`inactive_or_uncertain`) 8-band LTAS / spectral centroid / flatness features.
- `facts/shortcut_probe_results.parquet`: grouped CV (`GroupKFold(split_group_id)`) and held-out-source transfer probe results evaluated strictly on `formal_use_status == "permitted"` AND `split_role in {"train", "validation"}` (`locked_test_excluded = True`, `n_locked_test_excluded`), reporting `balanced_accuracy`, `macro_f1`, chance baseline, or `infeasible_insufficient_independent_groups`.
- `reports/source_confounding_report.md`: source/class confounding audit without fabricated numerical build cutoffs.

### Stage 12 (`src/biocase_pipeline/stages/stage12.py`)
- `policy/augmentation_config.yaml`: deterministic split-aware augmentation recipe (`random_seed`, class-independent transform bounds, `synthetic_constructed` / `unverified` foreground claims).
- `derived/augmentation_pool_manifest.parquet`: foreground & clean background source pool strictly restricted to `split_role == "train"` & `formal_use_status == "permitted"` (`materialize_audio_copy = False` by default).
- `reports/augmentation_policy.md`.

### Stage 13 (`src/biocase_pipeline/stages/stage13.py`)
- `release/release_validation.json` & `release/final_audit_report.md`: automated structural gate verification covering source immutability, PK uniqueness, FK integrity across all Stages 1–12 tables (strictly excluding non-audio files from audio-only tables), split exclusivity & Stage 11 `locked_test` isolation, `{1, 0, unknown}` + `evidence_ids` lineage + exposure-gated silver non-fabrication contracts (including forbidding unlocalized `bag_state == "0"` -> `silver_state == "0"`), canonical WAV SHA-256 checksums, no-padding windows, and augmentation split safety.
- `release/dataset_card.md`, `release/limitations_and_claims.md`, `release/dataset_v1_schema.md`, `release/release_manifest.json`, `release/checksums.sha256`.

### Provisional Research-Only Workflow (`--profile provisional-research`, `src/biocase_pipeline/stages/provisional.py`)
- Executes pre-freeze Stages `0–5a` and writes exploratory `provisional/provisional_split_groups.parquet`, `provisional/provisional_split_assignments.parquet`, `provisional/provisional_research_summary.json`, and `provisional/provisional_research_report.md` (`provisional_research_only = True`, `formal_release_eligible = False`).
- Strictly preserves unresolved Stage 3 `formal_use_status` values without alteration and never bypasses Stage 6 formal freeze or creates `policy/split_assignments.parquet` / `release/`.

---

## Rwandan Model Methodological Extension

The local Rwandan model (`FarmMonitoring_2024_Cloned`, Edge Impulse deployment `v9_float32`, binary `--stream` protocol at `32 kHz` mono `1.5 s` / `48,000` float32 samples scaled to `[-32768, 32767]`, 8 closed-set softmax classes) was evaluated as a potential second evidence source alongside BirdNET v2.4.0 (`48 kHz` `3.0 s`, 6,522-class global avian classifier).

Because of three empirical constraints verified on the local codebase and representative recordings:
1. **Training-data leakage / non-independence:** Recordings containing `__rwtrain__` directly overlap the Rwandan training source corpus, and `__rwtest__` comes from the same project capture campaign.
2. **Closed-set out-of-distribution (OOD) calibration bias:** Because all probability mass sums to `1.0` across only 8 classes (`Bulbul`, `Chubbs_cis`, `ComWaxbill`, `Other`, `RedBilledQuelea`, `VillageWeaver`, `WBRchat`, `Yellow-fronted Canary`), out-of-domain non-bird recordings (e.g., ESC-50 environmental clips) and non-target Xeno-canto clips can trigger high closed-set target probabilities even when BirdNET detects zero target signal.
3. **Edge Impulse license terms:** Predictions cannot be used to train competing general redistribution releases or treated as ground truth.

Stage 5b adopts the following methodological extension:
- Disabled by default (`rwandan_model.enabled: false`); supports `--stream` C++ runner or external predictions CSV when enabled.
- Assigns explicit `model_exposure` (`in_training_source_rwtrain`, `same_project_source_rwtest`, `external_to_rwandan_training`).
- Emits `facts/model_concordance.parquet` to diagnose agreement (`both_models_support_target`), cross-model disagreement (`disagreement_birdnet_only`, `disagreement_rwandan_only`), unsupported weak positives (`unsupported_weak_positive_*`), and Rwandan non-target predictions (`rwandan_top_non_target_class`).
- Keeps `rwandan_model.allow_contamination_exclusion: false` by default so Rwandan OOD spikes remain advisory diagnostics and never unilaterally quarantine verified BirdNET-clean environmental/non-target negatives.
- Never converts any model prediction (BirdNET or Rwandan) into `window_state == "1"`, `split_assignments`, or evaluation window selection.
