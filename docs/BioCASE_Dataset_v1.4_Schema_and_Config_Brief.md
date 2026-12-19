# BioCASE Dataset v1 — Schema and Configuration Approval Brief

**Specification version:** 1.4  
**Input:** `./dataset` (`D:\Thesis\BioCASE-Audio-System\dataset` on active workstation; one unified corpus)  
**Release target:** `BioCASE Dataset v1`

## Purpose

This brief defines the decisions that must be explicit in the schema and `configs/dataset_v1.yaml` before the pipeline is implemented. Folder/category labels and actual download-site provenance are independent fields. The implementation must trace source identity from file-level evidence and must not infer it from folder name, codec, sample rate, channels or duration.

## Approval required before formal split freeze

1. Source-use statuses and license/attribution decisions for every recording/source entering formal splits.
2. Folder/source-to-canonical taxonomy mapping.
3. Resampler, downmix and canonical PCM settings.
4. Fingerprint confirmation thresholds after planted-control validation.
5. Activity frame/tier settings.
6. Train/validation/locked-test proportions, development fold count, seed and stratification policy.
7. Owner disposition of any verified oversized indivisible group.

## Required schema fields

| Table | Required keys/fields |
|---|---|
| `files` | `instance_id` PK, `root_id`, relative path, filename, size, folder/category path, `content_id` |
| `audio_measurements` | `instance_id` PK/FK, decoder/version/status, native format, duration, samples, `audio_content_id` |
| `stereo_diagnostics` | `instance_id` PK/FK, per-channel RMS/peak/clipping, `channel_imbalance_db` (null if dead/sub-floor), `dead_channel_flag`/`dead_channel_side`, `channel_correlation`, `antiphase_risk_flag`, `stereo_diagnosis` |
| `duplicate_analysis_manifest` | `instance_id` PK/FK, rate/channels/resampler/`dup_channel_policy`, `dup_samples`, `dup_pcm_sha256`, `dup_status` (marks ambiguous anti-phase or silent audio unavailable) |
| `source_metadata` | `source_metadata_id` PK, `instance_id` FK, `source_site`, `source_dataset`, `source_recording_id`, `source_id_verification_status`, source URLs, original label, recordist/date/location, license/`compilation_license`, attribution, provenance method/confidence/conflicts, separated RW weak-date vs session cross-split fields, validated `formal_use_status` |
| `target_labels` | `target_label_id` PK, entity ID, target ID, state, scope, origin, strength, nullable weight, weight policy, loss mask, weak-negative eligibility, evaluation basis |
| `group_links` | `link_id` PK, left/right instance IDs, relation type, method, score, confidence, evidence and policy version |
| `split_assignments` | `instance_id` PK/FK, hard/session/split group IDs, split/fold/role, formal-use status, assignment reason and frozen version |
| `evaluation_window_index` | `window_id` PK, instance/group/split IDs, start/end sample, rate/length/hop, padding status, label status and evaluation basis |

All child tables must declare foreign keys. Use explicit types, units, nullability and uniqueness constraints. The full schema belongs in `dataset_v1_schema.md`.

## Configuration requirements

- One active input root only: `./dataset` (resolved relative to repository root via `configs/dataset_v1.yaml`). Optional external provenance metadata may be supplied via `paths.external_provenance_manifest` outside `./dataset`.
- Output path must be outside the input root; differing config snapshots are archived under `config_history/` rather than overwritten.
- Formal split eligibility: `formal_use_status=permitted` only; invalid or missing `formal_use_status` coerces to `unknown`, and compilation licensing policies (`formal_use.esc50_policy`) remain configurable and separate from individual recording licenses.
- Processing thresholds for `processing.channels.*` and `processing.signal_health.*` are declared in `configs/dataset_v1.yaml`.
- Label weights: null; `weight_policy=unset_downstream`.
- Weak-negative default loss mask: 0; `weak_negative_eligible` must be evidence-based.
- Candidate fingerprint method: `audfprint` landmarks on a common 16 kHz mono analysis representation; thresholds remain unset until planted-control calibration; no automatic near-duplicate hard merging before the precision gate passes.
- Proposed canonical rates: 16 and 32 kHz mono PCM int16; `soxr` VHQ; passband fraction approximately 0.91 Nyquist, subject to test-vector verification.
- Proposed activity: 25 ms frame, 10 ms hop, 1–8 kHz, noise floor from the 20th percentile of valid-frame log energy; tiers at +3, +6 and +12 dB.
- Proposed BirdNET contamination flag: 0.05 only after exact model/input/target support verification; no model-based evaluation-window selection. Optional Rwandan model (`rwandan_model.enabled`) is exposure-gated (`__rwtrain__`/`__rwtest__`) and advisory-only (`allow_contamination_exclusion: false` by default).
- Primary evaluation index: fixed hop; activity is secondary stratification.
- Student/evaluation windows: no padding or tiling.
- Split proportions, fold count and seed must be set in configuration and owner-approved before Stage 6.

## Work sequence

1. Approve typed schema and config fields.
2. Run Stages 0–3 for the one unified root; review inventory, decode and actual download-site provenance.
3. Run Stages 4–6; inspect duplicate/session graph, source-use decisions, group sizes and proposed splits; approve the freeze checkpoint.
4. Run Pass A2 to build canonical audio, evidence, activity, negatives, evaluation indexes, diagnostics and release outputs.

Do not start model training before Dataset v1 passes its release gate.
