# BioCASE Master Plan

**Version:** 1.4  
**Date:** 15 December 2026  
**Status:** Research and implementation specification. Formal dataset splits require approved source-use records, an owner-approved configuration, and a successful Dataset v1 release gate.  
**Project:** Offline AI-Based Smart Pest Detection and Deterrence System for Ethiopian Smallholder Farms  
**Companion specification:** `BioCASE_Dataset_Preparation_Pipeline_Master_Plan_v1.4.md`

---

## 1. Project objective

Develop an offline audio subsystem that detects the presence of three bird species relevant to agricultural-pest monitoring:

| Target ID | Common name | Scientific name |
|---|---|---|
| `red_billed_quelea` | Red-billed Quelea | *Quelea quelea* |
| `village_weaver` | Village Weaver | *Ploceus cucullatus* |
| `common_bulbul` | Common Bulbul | *Pycnonotus barbatus* |

The audio model produces per-window presence scores for the three targets. A separate on-device decision engine aggregates scores over time and decides whether to trigger an action. The detector is not required to count birds or create precise event timestamps.

### Fixed project constraints

- The target species remain the three listed above.
- No human interval-level annotation or human-created gold test set will be used.
- Source-provided folder/species categories are recording-level supervision. They do not prove that every crop or time interval contains the named species.
- The deployed detector must operate offline on an ESP32-class microcontroller. The exact board, microphone, capture format and firmware signal path are not yet confirmed.
- Model training and expensive experiments use Kaggle or other cloud compute. Local Windows processing must be bounded-memory and suitable for an 8 GB RAM machine.
- Source files are immutable. Every derived file and manifest is written outside the input dataset.
- Public availability does not by itself establish permission for thesis use. Source terms, license, attribution and formal-use status must be recorded.

## 2. Dataset definition and provenance

### 2.1 One unified dataset

The active corpus is one unified dataset configured via `configs/dataset_v1.yaml` (`./dataset`, resolving to `D:\Thesis\BioCASE-Audio-System\dataset` on the active workstation; historical audit artifacts in `report/_dataset_audit/` reflect the prior `D:\Thesis\dataset` path and are preserved unmodified).

All currently collected audio is organized within this root into folders representing the species or sound category assigned by the original download source. The folders are the organization of one corpus; they are not separate active datasets that should be processed or split independently.

The folder/category label and the download-site provenance are separate facts:

- **Folder/category label:** the category assigned when the recording was downloaded and organized. Preserve it exactly as supplied. Use it as recording-level label evidence, not interval-level truth.
- **Source provenance:** the actual website, database or dataset from which that recording was downloaded, supported by source IDs, original URLs, metadata, sidecars, download manifests or other file-level evidence.

Do not assume a one-to-one relationship between a folder and a download site. A folder may contain files from more than one source, and one source may contribute files to several folders. Do not infer a download source from sample rate, codec, channel count, duration or acoustic signature alone. If the origin cannot be established, store it as unknown and retain the evidence used to investigate it.

Dataset v1 scans this configured root only. Any future addition of another root requires an explicit owner decision, a new configuration and a new dataset version.

### 2.2 Current inventory snapshot

The most recent audit of the unified root reported the following figures:

| Folder category | Files | Approximate duration |
|---|---:|---:|
| Red-billed Quelea | 1,286 | 1.665 h |
| Village Weaver | 1,239 | 3.059 h |
| Common Bulbul | 1,051 | 4.637 h |
| Others | 949 | 10.941 h |
| Background | 920 | approximately 1.28 h |
| **Total** | **5,445** | **21.58 h** |

Additional audit observations: approximately 4.22 GB; 4,314 WAV and 1,131 MP3 files; native sample rates reported from 8 kHz to 96 kHz; 4,510 mono and 935 stereo files. FFprobe successfully inspected the headers of all 5,445 files, but header inspection does not establish complete decodability or absence of truncation and signal defects.

These are inventory-snapshot values, not fixed pipeline expectations. Every run must rescan the root and report current totals, differences, duration and technical properties. Do not hard-code the above counts into validation logic.

### 2.3 Source traceability

For each recording, preserve as much of the following as the source provides: download site, source dataset/collection, source recording ID, original page/URL, original species/event name, recordist/creator, recording date, location, vocalization/event type, quality fields, license, attribution text, download date and any original metadata file. Store a provenance confidence and the exact evidence used to associate a file with a source.

Source-specific parsers may be used only when the file is positively identified as belonging to that source. For example, a dataset-specific ID or fold rule must not be applied to every file in a similarly named folder merely because the technical format looks familiar.

### 2.4 Formal-use status

Each source record must have `formal_use_status` with one of these values:

- `permitted`
- `pending`
- `not_permitted`
- `unknown`

Store the evidence, applicable terms/license, attribution requirement, decision date and decision authority. A file with unknown origin or unresolved use permission remains inventoried but is excluded from formal train, validation and locked-test views. Only recordings whose applicable source-use status is `permitted` may enter formal splits. This applies to every download source equally; there is no source-specific exemption.

Keep the audio corpus internal unless redistribution rights are explicitly established. Restrictions such as non-commercial use, no-derivatives terms, attribution conditions or limits on derivative distribution must be reflected in the release policy.

## 3. Label and evidence policy

### 3.1 Recording-level versus window-level labels

The folder/category and most download-site labels describe the recording. A recording may contain silence, other species, mixed vocalizations or environmental sounds. A crop from a recording inherits the recording's provenance and bag-level label, but it does not automatically inherit a positive window label.

Each target label must include:

- `state`: `1`, `0` or `unknown`;
- `label_scope`: `recording`, `window` or other explicitly supported scope;
- `label_origin`: source folder, source metadata, independent localization or model-generated evidence;
- `label_strength`: strong, weak or unresolved according to the evidence policy;
- `label_weight`: nullable in Dataset v1;
- `weight_policy`: `unset_downstream` unless a later training experiment defines a weight;
- `loss_mask`: whether the row is eligible for the specified training loss;
- `weak_negative_eligible`: explicit flag for a narrowly defined weak-negative recording;
- `eval_label_basis`: the evidence basis used for evaluation.

`unknown` is not equivalent to `0`. Do not force a negative label when the source merely lacks a target annotation. `label_weight` must remain null in Dataset v1; the dataset-preparation process must not invent a universal weight.

### 3.2 Window labels

- A recording-level target-positive label does not make every window positive.
- Activity/energy tiers do not identify species and cannot create window-positive labels.
- A window can be positive only when independent interval-localizing evidence supports that target in that window.
- Without localization, retain the bag-level positive and keep crop/window labels `unknown`; any later bag-level or multiple-instance learning is a model-development experiment.
- Machine-generated predictions are silver evidence, not ground truth.

### 3.3 Negative categories

Preserve the original species/event names and distinguish known non-target birds from environmental sounds and mixed/unknown material. `Others`, mixed recordings and generic `Background` are not automatically confirmed negatives.

A candidate weak-negative recording may be eligible only where source evidence supports an exclusive non-target species or a known non-bird environmental category, no target/co-occurrence evidence is present in the available metadata, and no fixed-model contamination flag is present. A model non-detection alone never proves absence. Dataset v1 defaults weak negatives to `loss_mask=0`, `label_weight=null` and `weak_negative_eligible=1` only when the eligibility rule is met.

For recording-level average-precision evaluations, use permitted target-positive recording bags as positives and only permitted `weak_negative_eligible` recording bags as negatives. Exclude unknowns. Do not claim natural window-level AP or accuracy without localized window labels.

## 4. Model-development strategy

### 4.1 Task framing

Use multi-label target outputs for Red-billed Quelea, Village Weaver and Common Bulbul. Preserve auxiliary non-target bird and environmental category evidence separately when supported. Do not collapse all non-target material into one class before examining its composition and source.

### 4.2 Model sequence

1. Complete Dataset v1 and approve its provenance, labels, groups, splits and limitations.
2. Establish transparent lightweight baselines and source-confounding diagnostics.
3. Compare candidate offline teacher/embedding models only where their label support, input contract, licensing and training-data exposure are documented.
4. Train compact student models using grouped development data and validation-only decisions.
5. Compare student window lengths (initial candidates: 1.0, 1.5, 2.0 and 3.0 seconds) and sample rates (16 and 32 kHz) using fair, like-for-like eligible recording sets.
6. Quantize and verify the final student on the confirmed microcontroller and real capture path.

Do not train teacher heads, MIL models or the final detector inside the Dataset v1 preparation package. They belong to model development after the dataset release gate.

### 4.3 Fixed-model evidence

A fixed pretrained detector such as BirdNET may be run as an evidence-only contamination screen if its model version, species-label support, licensing and input contract are verified. A proposed sensitive flag threshold is `0.05`; this is a contamination-candidate threshold, not a positive-label threshold. Predictions must not overwrite source labels, create confirmed negatives or select primary evaluation windows. A missing prediction cannot clear a negative candidate.

Record model ID/version, input representation, source exposure, target support, score/time and evidence basis. Never treat a model as independent on recordings known or suspected to overlap its training data. If its exposure cannot be established, mark it possible/unknown and restrict claims.

### 4.4 Augmentation

Generate augmentation only after the split assignment is frozen. All source foregrounds, background recordings and transform configurations must be split-safe. Do not mix or augment from validation or locked-test data into training. Keep transformations configurable and record their parameters, source IDs and random seeds. Augmentation does not create verified ground truth and cannot fix source/class confounding by itself.

## 5. Provenance, grouping and data splitting

### 5.1 Identity levels

Keep separate identifiers for:

- `instance_id`: one physical file instance under the unified root;
- `content_id`: SHA-256 identity of original file bytes;
- `audio_content_id`: decoded-PCM identity under a pinned decoder/normalization contract;
- `source_recording_id`: identifier assigned by the actual download source, when known;
- `recording_id`: canonical recording entity;
- `hard_group_id`: exact duplicate, confirmed excerpt or verified parent/segment component;
- `session_cluster_id`: verified shared recording/acquisition session;
- `split_group_id`: indivisible unit formed from hard groups and verified session relations;
- soft source/recordist/site attributes for stratification and domain-shift analysis.

A moved file may become a new instance while retaining identical content identity. Do not use a file path as a content identifier.

### 5.2 Grouping rules

Exact byte duplicates, identical decoded audio, confirmed excerpts and verified parent/segment relationships must never cross formal split roles. Verified shared acquisition sessions also remain in one split group. Use source-provided session/parent IDs where available. A combination such as exact recordist + exact date + exact normalized locality may be supporting session evidence, but must be documented and reviewed. Recordist-only, broad site-only or source-chain similarity is soft evidence and must not merge groups automatically.

Near-duplicate candidates require fingerprint shortlisting and independent confirmation. If confidence is insufficient, retain a soft candidate edge; do not silently promote it to a hard group. If a possible overlap connects training and locked-test items, report it and provide both full locked-test results and a candidate-clean subset excluding linked test-side candidates.

Apply the component guard to both hard groups and session-expanded split groups. Trigger review if a component exceeds either 5% of a class's file instances or 50 instances overall. Never break a verified indivisible relationship to satisfy the guard. If a verified component is too large to assign safely, report `grouping_infeasible` and block the affected split freeze pending owner disposition.

### 5.3 Split roles

Create all train, validation and locked-test roles from the unified corpus after recording and session grouping. Use source/recording groups as the allocation units, not windows. Maintain:

- training data;
- validation data for model/threshold selection;
- a locked grouped test set reserved until design choices are frozen;
- grouped development folds for repeatable cross-validation where class/group support permits;
- source-held-out evaluations only where the held-out source contains enough independent positive and relevant negative groups.

Exact allocation proportions, random seed and fold count must be declared in the approved configuration and recorded in the frozen split manifest. Do not let the implementation agent select them silently. Where a class lacks sufficient independent groups for a role, mark that evaluation infeasible rather than manufacturing support.

### 5.4 Split freeze and late evidence

Freeze group assignments before window enumeration, augmentation or model training. The owner checkpoint must review source-use status, source provenance completeness, duplicate/session groups, per-class independent group counts, split proportions, exclusions and the locked-test manifest.

If a confirmed hard link is discovered across frozen split roles, create a new split/dataset version and regenerate the affected assignments. Never silently modify the frozen test set. For moderate/unverified cross-split candidates, preserve the evidence, report full and candidate-clean test results, and do not describe the candidate as a confirmed duplicate/session.

## 6. Source confounding and shortcut diagnostics

Resampling to a common rate does not remove recording-chain signatures such as noise floor, bandwidth, microphones, codecs, reverberation, duration or padding. Dataset v1 must measure source/class confounding rather than assume it has been removed.

Required diagnostics:

- technical-metadata classifier using codec, sample rate, channels, bitrate, duration, signal health and bandwidth;
- expanded metadata classifier including verified download-site and recording-source identifiers;
- lightweight acoustic probe on low-activity regions using long-term average spectrum and/or MFCC summaries with grouped evaluation;
- grouped in-source and held-out-source comparisons where feasible;
- per-class/source coverage and the independent hard/session group counts.

These probes diagnose shortcut risk; they are not bird detectors. A high metadata score means source and class are confounded and must be disclosed. Primary evaluation window selection must be fixed-hop and non-learned. Activity tiers may be used as secondary reporting strata only; BirdNET/Perch/model firing locations must not determine the primary evaluation set.

## 7. Evaluation and claims

Use recording/group-aware metrics and confidence intervals. Report per-target average precision, recall at declared operating points where support allows, group-level performance, source-held-out performance when feasible, calibration, and false-positive events per hour only when there is sufficient independent target-absent audio. Bootstrap by verified session/group or parent recording, not by treating overlapping windows as independent observations.

Use a clear evidence label for every evaluation result:

- source-label agreement;
- weak-negative recording-bag evaluation;
- fixed-model agreement/consistency;
- synthetic constructed mixture;
- independently localized evidence, only if it exists.

Do not claim natural interval-level accuracy, field accuracy, deployment false-alarm rate or species absence solely from source labels or teacher non-detection. Synthetic mixtures can test known constructed cases, but foreground species purity may remain unverified when the source recording itself has only a bag-level label. State this limitation explicitly.

For false-alarm estimates, use independent negative hours/groups and report the assumptions and uncertainty bound. A nominal number of hours in `Others` or `Background` is not a verified negative-hour budget.

## 8. Deployment and signal-processing contract

The eventual device input path must specify microphone, I2S slot/bit depth, sample rate, gain, channel selection/downmix, scaling and filtering. The final training preprocessing must be reproducible on-device or matched by a validated firmware DSP implementation.

Dataset v1 should provide 16 kHz and 32 kHz mono PCM derivatives for controlled experiments. Use a single pinned decoder/resampler configuration for all source categories. The proposed resampler is `soxr` VHQ with a passband fraction near 0.91 of Nyquist; generate each rate directly from the original decode. Verify the effective passband and ensure files at an already-target sample rate do not receive a different filter path from files that were resampled. Record PCM scaling, rounding, clipping and hashes.

The exact student front end (log-Mel, PCEN/MFE or other), quantization, runtime, tensor arena, memory and latency budgets remain open until the hardware is confirmed. The 32 kHz / 1.5-second configuration is an experiment candidate, not a fixed device requirement.

## 9. Project phases and gates

| Phase | Work | Gate |
|---|---|---|
| 0 — Dataset v1 | Inventory, decode, provenance, permissions, duplicates, labels, grouping, splits, canonical audio, windows, diagnostics and release package. | Owner approves provenance/use status and split-freeze report; all structural Dataset v1 gates pass. |
| 1 — Baselines | Transparent recording/group baselines and source-shortcut diagnostics. | Metrics and evidence basis documented; no test leakage. |
| 2 — Teacher/embedding studies | Fixed pretrained models and embedding-based experiments with verified input contracts and exposure tracking. | Model support and limitations documented; validation-only selection. |
| 3 — Student training | Multi-label student experiments, windows/rate comparisons, augmentation and calibration. | Grouped validation plan registered; locked test remains untouched. |
| 4 — Locked evaluation | Final selected model evaluated on locked groups and supported source-held-out tests. | Evaluation claims reflect label quality and group independence. |
| 5 — Edge implementation | Quantization, ESP32 runtime, microphone capture, firmware preprocessing and replay tests. | Feature/PCM parity and on-device resource budgets verified. |
| 6 — System decision logic | Temporal score aggregation, persistence, cooldown and deterrence trigger behavior. | Decision-engine behavior tested on replay streams; acceptable false-trigger rate defined. |

## 10. Open decisions

The following are genuine owner/configuration decisions; implementation agents must not invent answers:

- final train/validation/locked-test proportions and development fold count;
- duplicate fingerprint thresholds after planted-control calibration;
- session-link evidence policy beyond direct source IDs and exact metadata matches;
- source formal-use decisions where license/terms are unresolved;
- final student window length, sample rate and front end;
- exact ESP32 board, microphone, capture configuration and memory/latency budget;
- decision-engine score cadence, persistence, cooldown and acceptable false-trigger rate.

## 11. Agent execution rules

- Read this plan and the companion pipeline before implementation.
- Do not move, rename, delete or overwrite source recordings.
- Do not assume source website from folder name or technical format.
- Do not treat recording labels as crop labels or model outputs as truth.
- Do not train or tune on locked-test data.
- Do not silently choose unresolved split, filter, label or hardware parameters.
- Keep source hashes, download-site provenance, license and model-exposure metadata.
- Use deterministic configs, seeds and versioned manifests; keep a run log and checksums.
- Implement Dataset v1 first. Model training is a separate phase.

## 12. Experiment registry

Register every experiment with dataset release/checksum, split ID, label policy, code commit, config, random seeds, model/version/exposure, augmentation settings, per-target metrics, confidence intervals, source/group support and device metrics where applicable.

## 13. Glossary

- **Recording/bag label:** label assigned to the source recording or folder category; does not label every crop.
- **Window label:** label for a time segment; unknown without independent localization evidence.
- **Silver evidence:** machine-generated prediction or score, not human-verified truth.
- **Hard group:** connected set of duplicates/confirmed excerpts/verified parent segments that must remain in one split.
- **Session cluster:** recordings with sufficiently verified common acquisition-session identity.
- **Soft relation:** possible source, recordist, site or similarity relationship that is retained for audit but not automatically merged.
- **Weak negative:** an explicitly eligible recording-level negative candidate based on source evidence; not proof of field absence.
- **FP/hour:** false-positive events per hour of eligible target-absent audio, with independence assumptions disclosed.
