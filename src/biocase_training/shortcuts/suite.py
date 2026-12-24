"""Provenance-bound XC shortcut comparison suite."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from biocase_training.shortcuts.baselines import DEFAULT_META_CAT_COLS, DEFAULT_META_NUM_COLS, DEFAULT_LOW_ACT_LTAS_COLS
from biocase_training.registry.run_registry import get_training_code_fingerprint, sha256_file, sha256_json, atomic_write_json
from biocase_training.labels.policy import DEFAULT_TARGETS
from biocase_training.registry.historical_evidence import historical_provenance, validate_historical_audit

SUITE_ID = "within_xc_all_non_species_shortcuts"
SIGNAL = ["rms_dbfs", "noise_floor_dbfs", "dynamic_range_db", "effective_bandwidth_hz",
          "clipping_fraction", "dc_offset", "near_silence_fraction"]
LTAS = [f"low_act_ltas_b{i}" for i in range(8)] + ["low_act_centroid_hz", "low_act_flatness"]
SPECS = {
    "within_xc_duration_only": ([], ["decoded_duration_s"]),
    "within_xc_codec_sr_ch_bitrate": (["container_format", "codec_name"], ["native_sample_rate_hz", "channels", "bit_rate_bps"]),
    "within_xc_bandwidth_only": ([], ["effective_bandwidth_hz"]),
    "within_xc_signal_chain": ([], SIGNAL),
    "within_xc_call_density_activity": (["peak_tier"], ["active_fraction", "low_fraction", "medium_fraction", "high_fraction", "near_silence_fraction"]),
    "within_xc_country_location": (["xc_country"], []),
    "within_xc_recordist_only": (["recordist"], []),
    "within_xc_low_activity_ltas": ([], DEFAULT_LOW_ACT_LTAS_COLS),
    "within_xc_metadata_plus_duration": (DEFAULT_META_CAT_COLS, DEFAULT_META_NUM_COLS),
    SUITE_ID: (["source_site", "source_dataset", "container_format", "codec_name", "xc_country", "recordist", "peak_tier"],
        ["native_sample_rate_hz", "channels", "decoded_duration_s", *SIGNAL,
         "bit_rate_bps", "active_fraction", "low_fraction", "medium_fraction", "high_fraction", *DEFAULT_LOW_ACT_LTAS_COLS]),
}
KEYS = ["instance_id", "target_id", "split_group_id", "development_fold", "split_role",
        "overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold", "y"]


def validate_policy_features(policy: Any) -> None:
    """Require the registered union to implement the complete active policy."""
    cats, nums = SPECS[SUITE_ID]
    expected_cats = list(policy.metadata_duration_categorical_cols)
    expected_nums = list(policy.metadata_duration_numeric_cols) + list(policy.inactive_audio_ltas_cols)
    if cats != expected_cats or nums != expected_nums or len(set(cats + nums)) != len(cats + nums):
        raise ValueError("Registered XC shortcut union differs from the approved shortcut policy.")


def row_identity(df: pd.DataFrame) -> pd.DataFrame:
    if not set(KEYS).issubset(df) or df[KEYS].isna().any().any() or df.duplicated(["instance_id", "target_id"]).any():
        raise ValueError("Missing, null or duplicate XC suite provenance.")
    if not df["source_cohort"].eq("xeno-canto").all():
        raise ValueError("Non-XC rows in shortcut suite.")
    if not df["split_group_id"].eq(df["overlay_group_id"]).all() or not df["development_fold"].eq(df["overlay_development_fold"]).all():
        raise ValueError("XC suite active group/fold alias mismatch.")
    return df[KEYS].sort_values(["instance_id", "target_id"]).reset_index(drop=True)


def validate_complete_identity(df: pd.DataFrame) -> None:
    cells = df.groupby(["target_id", "development_fold"])["y"].agg(lambda x: set(x))
    if set(cells.index) != {(t, f) for t in DEFAULT_TARGETS for f in range(5)} or not all(v == {0, 1} for v in cells):
        raise ValueError("XC shortcut suite requires both classes in all 15 target/fold cells.")


def write_suite(directory: Path, provenance: dict[str, Any], generated: set[str] | None = None) -> Path:
    components = {}
    identity = None
    failures = []
    for name in SPECS:
        oof = directory / f"{name}_oof.parquet"
        audit = directory / f"{name}_oof_audit.json"
        if (generated is not None and name not in generated) or not oof.is_file() or not audit.is_file():
            failures.append(f"missing {name}")
            continue
        try:
            frame = pd.read_parquet(oof)
            current = row_identity(frame)
            validate_complete_identity(frame)
            if identity is None:
                identity = current
            elif not identity.equals(current):
                failures.append(f"row mismatch {name}")
        except ValueError as exc:
            failures.append(f"{name}: {exc}")
        components[name] = {"oof": oof.name, "audit": audit.name,
                            "oof_sha256": sha256_file(oof), "audit_sha256": sha256_file(audit)}
    path = directory / "within_xc_shortcut_suite.json"
    generation = provenance.get("generation_provenance")
    fingerprints = ({"code_fingerprint": generation["code_fingerprint"],
                     "validation_code_fingerprint": get_training_code_fingerprint()}
                    if generation else {"code_fingerprint": get_training_code_fingerprint()})
    atomic_write_json(path, {"suite_id": SUITE_ID, "status": "complete" if not failures else "blocked",
                            "failures": failures, "components": components,
                            **provenance, **fingerprints})
    return path


def load_suite(path: Path, expected: dict[str, Any]) -> dict[str, tuple[pd.DataFrame, dict]]:
    manifest = json.loads(path.read_text(encoding="utf8"))
    if manifest.get("suite_id") != SUITE_ID or manifest.get("status") != "complete":
        raise ValueError("Incomplete or incorrect XC shortcut suite.")
    generation = manifest.get("generation_provenance")
    if generation is not None:
        if (generation != historical_provenance() or
                manifest.get("code_fingerprint") != generation["code_fingerprint"]):
            raise ValueError("Shortcut suite historical generation fingerprint mismatch.")
        if manifest.get("validation_code_fingerprint") != get_training_code_fingerprint():
            raise ValueError("Stale shortcut suite validation fingerprint.")
    elif manifest.get("code_fingerprint") != get_training_code_fingerprint():
        raise ValueError("Stale shortcut suite code fingerprint.")
    for key, value in expected.items():
        if not value or manifest.get(key) != value:
            raise ValueError(f"Shortcut suite {key} mismatch.")
    if set(manifest.get("components", {})) != set(SPECS):
        raise ValueError("Shortcut suite component coverage mismatch.")
    result = {}
    identity = None
    for name, entry in manifest["components"].items():
        if entry.get("oof") != f"{name}_oof.parquet" or entry.get("audit") != f"{name}_oof_audit.json":
            raise ValueError("Unexpected suite component path.")
        op, ap = path.parent / entry["oof"], path.parent / entry["audit"]
        if sha256_file(op) != entry.get("oof_sha256") or sha256_file(ap) != entry.get("audit_sha256"):
            raise ValueError(f"Shortcut suite hash mismatch: {name}")
        audit = json.loads(ap.read_text(encoding="utf8"))
        if generation is not None:
            validate_historical_audit(audit)
            if audit.get("validation_code_fingerprint") != manifest.get("validation_code_fingerprint"):
                raise ValueError(f"Shortcut component validation fingerprint mismatch: {name}")
        elif audit.get("generation_provenance") is not None:
            raise ValueError(f"Unexpected historical component: {name}")
        if audit.get("baseline_id") != name or audit.get("oof_predictions_sha256") != entry["oof_sha256"]:
            raise ValueError(f"Shortcut suite audit mismatch: {name}")
        config = audit.get("baseline_config", {}).get("features_used", {})
        if audit.get("baseline_config_sha256") != sha256_json(audit.get("baseline_config")):
            raise ValueError(f"Shortcut suite config hash mismatch: {name}")
        cats, nums = SPECS[name]
        if config.get("categorical") != cats or config.get("numeric") != nums:
            raise ValueError(f"Shortcut suite registered features mismatch: {name}")
        if audit.get("baseline_config", {}).get("allowed_roles") != ["train", "validation"]:
            raise ValueError(f"Shortcut suite development roles mismatch: {name}")
        if audit.get("baseline_config", {}).get("group_col") != "overlay_group_id" or audit.get("baseline_config", {}).get("fold_col") != "overlay_development_fold":
            raise ValueError(f"Shortcut suite grouping configuration mismatch: {name}")
        if audit.get("cohort_scope") != "xeno-canto":
            raise ValueError(f"Shortcut suite cohort mismatch: {name}")
        if name == SUITE_ID:
            coverage = audit["baseline_config"].get("feature_coverage") or {}
            if set(coverage) != set(cats + nums) or any(
                not isinstance(v, dict) or not 0 <= v.get("observed", -1) <= v.get("recordings", -1)
                for v in coverage.values()
            ):
                raise ValueError("XC shortcut union feature coverage audit is incomplete.")
        for key in ("dataset_release_id", "dataset_manifest_sha256", "dataset_schema_version",
                    "policy_versions_and_hashes", "overlay_manifest_sha256", "grouping_overlay_version", "code_fingerprint"):
            if audit.get(key) != manifest.get(key):
                raise ValueError(f"Shortcut component provenance mismatch: {name}/{key}")
        df = pd.read_parquet(op)
        current = row_identity(df)
        validate_complete_identity(df)
        if identity is None:
            identity = current
        elif not identity.equals(current):
            raise ValueError(f"Shortcut suite row mismatch: {name}")
        result[name] = (df, audit)
    return result


def compare_suite(candidate: pd.DataFrame, suite: dict[str, tuple[pd.DataFrame, dict]], *,
                  release_id: str, manifest_sha: str, schema_version: str, policy_hashes: dict,
                  overlay_sha: str, overlay_version: str, replicates: int, seed: int,
                  margin: float) -> dict:
    from biocase_training.training.mil_runner import validate_baseline_oof_against_eval
    from biocase_training.evaluation.metrics import paired_cluster_bootstrap_delta_ap, evaluate_shortcut_gate
    if set(suite) != set(SPECS) or replicates < 100 or margin != 0.02:
        raise ValueError("Incomplete suite or invalid approved comparison settings.")
    results = {}
    for name, (baseline, audit) in suite.items():
        row_identity(baseline)
        merged = validate_baseline_oof_against_eval(
            candidate, baseline, audit, manifest_sha, release_id, schema_version, policy_hashes,
            expected_overlay_manifest_sha256=overlay_sha, expected_grouping_overlay_version=overlay_version)
        for col in ("overlay_group_id", "overlay_development_fold", "v1_split_group_id", "v1_development_fold"):
            if col not in merged or col not in baseline:
                raise ValueError(f"Missing candidate {col}")
            check = merged[["instance_id", "target_id", col]].merge(
                baseline[["instance_id", "target_id", col]], on=["instance_id", "target_id"],
                suffixes=("_model", "_base"), validate="one_to_one")
            if check.isna().any().any() or not check[col + "_model"].astype(str).eq(check[col + "_base"].astype(str)).all():
                raise ValueError(f"Shortcut {name} {col} mismatch")
        for (_, y), g in merged.groupby(["target_id", "y"]):
            if g["overlay_group_id"].nunique() < 2:
                raise ValueError("Insufficient paired bootstrap class groups.")
        paired = paired_cluster_bootstrap_delta_ap(merged, "prob", "base_prob", group_col="overlay_group_id",
                                                  replicates=replicates, confidence_level=0.95, seed=seed)
        if paired.get("replicates_valid", 0) < 0.95 * replicates:
            paired["status"] = "insufficient_valid_replicates"
        gate = evaluate_shortcut_gate(paired, margin, True)
        results[name] = {"paired_comparison": paired, **gate}
    passed = all(r["passed"] for r in results.values())
    return {"status": "passed" if passed else "blocked_or_inconclusive", "passed": passed,
            "baseline_id": SUITE_ID, "components": results}
