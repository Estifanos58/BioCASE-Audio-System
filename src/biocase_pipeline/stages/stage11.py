"""Stage 11: Source-confounding and shortcut diagnostics (technical metadata, expanded metadata, and low-activity acoustics)."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import soundfile as sf
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from biocase_pipeline.checkpoint import (
    compute_files_signature,
    get_code_fingerprint,
    is_stage_completed,
    mark_stage_completed,
    mark_stage_started,
    verify_stage_checksums,
)
from biocase_pipeline.config import DatasetConfig
from biocase_pipeline.io_utils import ProgressReporter, atomic_write_text, verify_parquet_schema, write_parquet
from biocase_pipeline.stages.stage0 import validate_roots

LOGGER = logging.getLogger("biocase_pipeline.stage11")

STAGE11_OUTPUTS = [
    "facts/shortcut_features.parquet",
    "facts/shortcut_probe_results.parquet",
    "reports/source_confounding_report.md",
]

TECH_NUMERIC_COLS = [
    "native_sample_rate_hz",
    "channels",
    "decoded_duration_s",
    "rms_dbfs",
    "noise_floor_dbfs",
    "dynamic_range_db",
    "effective_bandwidth_hz",
    "clipping_fraction",
    "dc_offset",
    "near_silence_fraction",
]
TECH_CATEGORICAL_COLS = ["container_format", "codec_name"]
EXPANDED_CATEGORICAL_COLS = ["container_format", "codec_name", "source_site", "source_dataset"]
LTAS_COLS = [f"low_act_ltas_b{i}" for i in range(8)] + ["low_act_centroid_hz", "low_act_flatness"]

SHORTCUT_FEATURES_SCHEMA = pa.schema(
    [
        ("instance_id", pa.string()),
        ("split_group_id", pa.string()),
        ("split_role", pa.string()),
        ("formal_use_status", pa.string()),
        ("folder_category", pa.string()),
        ("source_site", pa.string()),
        ("source_dataset", pa.string()),
        ("container_format", pa.string()),
        ("codec_name", pa.string()),
        ("native_sample_rate_hz", pa.int64()),
        ("channels", pa.int64()),
        ("decoded_duration_s", pa.float64()),
        ("rms_dbfs", pa.float64()),
        ("noise_floor_dbfs", pa.float64()),
        ("dynamic_range_db", pa.float64()),
        ("effective_bandwidth_hz", pa.float64()),
        ("clipping_fraction", pa.float64()),
        ("dc_offset", pa.float64()),
        ("near_silence_fraction", pa.float64()),
        ("low_activity_probe_available", pa.bool_()),
        ("low_activity_sample_count", pa.int64()),
        *[(col, pa.float64()) for col in LTAS_COLS],
    ]
)

SHORTCUT_PROBE_RESULTS_SCHEMA = pa.schema(
    [
        ("probe_name", pa.string()),
        ("evaluation_regime", pa.string()),
        ("heldout_source_site", pa.string()),
        ("target_column", pa.string()),
        ("status", pa.string()),
        ("n_instances", pa.int64()),
        ("n_split_groups", pa.int64()),
        ("n_classes", pa.int64()),
        ("accuracy", pa.float64()),
        ("balanced_accuracy", pa.float64()),
        ("macro_f1", pa.float64()),
        ("chance_baseline_balanced_acc", pa.float64()),
        ("locked_test_excluded", pa.bool_()),
        ("n_locked_test_excluded", pa.int64()),
        ("notes", pa.string()),
    ]
)


def _compute_low_activity_features(
    wav_path: Path,
    active_intervals: list[tuple[float, float]],
) -> tuple[bool, int, dict[str, float]]:
    """Compute LTAS 8-band profile and spectral stats strictly over non-learned low-activity segments."""
    nan_feats = {c: float("nan") for c in LTAS_COLS}
    if not wav_path.exists():
        return False, 0, nan_feats

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1, dtype=np.float32)
    n = int(audio.size)
    if sr <= 0 or n < 1024:
        return False, 0, nan_feats

    inactive_mask = np.ones(n, dtype=bool)
    for s_s, e_s in active_intervals:
        i0 = max(0, int(round(s_s * sr)))
        i1 = min(n, int(round(e_s * sr)))
        if i1 > i0:
            inactive_mask[i0:i1] = False

    low_sig = audio[inactive_mask]
    if int(low_sig.size) < 1024:
        return False, int(low_sig.size), nan_feats

    n_fft = 512
    hop = 256
    n_frames = 1 + (int(low_sig.size) - n_fft) // hop
    if n_frames < 1:
        return False, int(low_sig.size), nan_feats

    hann = np.hanning(n_fft).astype(np.float32)
    # Bounded cap of 400 evenly spaced frames for bounded memory & speed
    frame_indices = np.linspace(0, n_frames - 1, min(n_frames, 400), dtype=int)
    spectra = np.empty((len(frame_indices), n_fft // 2 + 1), dtype=np.float64)
    for idx_out, fi in enumerate(frame_indices):
        seg = low_sig[fi * hop : fi * hop + n_fft] * hann
        spectra[idx_out] = np.abs(np.fft.rfft(seg)) ** 2

    mean_pow = np.mean(spectra, axis=0) + 1e-18
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    n_bins = len(mean_pow)
    band_edges = np.linspace(0, n_bins, 9, dtype=int)

    feats: dict[str, float] = {}
    for b in range(8):
        b0, b1 = int(band_edges[b]), max(int(band_edges[b]) + 1, int(band_edges[b + 1]))
        feats[f"low_act_ltas_b{b}"] = float(10.0 * math.log10(float(np.mean(mean_pow[b0:b1]))))

    pow_sum = float(np.sum(mean_pow))
    feats["low_act_centroid_hz"] = float(np.sum(freqs * mean_pow) / pow_sum) if pow_sum > 0 else 0.0
    geo_mean = float(np.exp(np.mean(np.log(mean_pow))))
    arith_mean = float(np.mean(mean_pow))
    feats["low_act_flatness"] = float(geo_mean / arith_mean) if arith_mean > 0 else 0.0
    return True, int(low_sig.size), feats


def _build_clf(cat_cols: list[str], num_cols: list[str]) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            )
        )
    return Pipeline(
        [
            ("prep", ColumnTransformer(transformers=transformers)),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )


def _eval_grouped_cv(
    df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    probe_name: str,
    target_col: str = "folder_category",
) -> dict[str, Any]:
    n_inst = len(df)
    n_groups = int(df["split_group_id"].nunique()) if n_inst else 0
    n_classes = int(df[target_col].nunique()) if n_inst else 0
    chance = 1.0 / n_classes if n_classes > 0 else float("nan")

    if n_inst < 6 or n_groups < 2 or n_classes < 2:
        return {
            "probe_name": probe_name,
            "evaluation_regime": "grouped_cv",
            "heldout_source_site": "",
            "target_column": target_col,
            "status": "infeasible_insufficient_independent_groups",
            "n_instances": n_inst,
            "n_split_groups": n_groups,
            "n_classes": n_classes,
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "chance_baseline_balanced_acc": chance,
            "notes": f"Need >=6 instances, >=2 groups, >=2 classes (got n={n_inst}, groups={n_groups}, classes={n_classes}).",
        }

    k_splits = min(5, n_groups)
    gkf = GroupKFold(n_splits=k_splits)
    y = df[target_col].astype(str).to_numpy()
    groups = df["split_group_id"].astype(str).to_numpy()
    X = df[cat_cols + num_cols]

    preds = np.empty(n_inst, dtype=object)
    evaluated = np.zeros(n_inst, dtype=bool)
    for tr_idx, te_idx in gkf.split(X, y, groups):
        y_tr = y[tr_idx]
        if len(set(y_tr)) < 2:
            continue
        clf = _build_clf(cat_cols, num_cols)
        clf.fit(X.iloc[tr_idx], y_tr)
        preds[te_idx] = clf.predict(X.iloc[te_idx])
        evaluated[te_idx] = True

    if not evaluated.any():
        return {
            "probe_name": probe_name,
            "evaluation_regime": "grouped_cv",
            "heldout_source_site": "",
            "target_column": target_col,
            "status": "infeasible_single_class_folds",
            "n_instances": n_inst,
            "n_split_groups": n_groups,
            "n_classes": n_classes,
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "chance_baseline_balanced_acc": chance,
            "notes": "No CV fold had >=2 classes in training folds.",
        }

    y_ev = y[evaluated]
    p_ev = preds[evaluated]
    return {
        "probe_name": probe_name,
        "evaluation_regime": f"grouped_cv_{k_splits}fold",
        "heldout_source_site": "",
        "target_column": target_col,
        "status": "ok",
        "n_instances": int(evaluated.sum()),
        "n_split_groups": n_groups,
        "n_classes": n_classes,
        "accuracy": float(accuracy_score(y_ev, p_ev)),
        "balanced_accuracy": float(balanced_accuracy_score(y_ev, p_ev)),
        "macro_f1": float(f1_score(y_ev, p_ev, average="macro", zero_division=0)),
        "chance_baseline_balanced_acc": chance,
        "notes": "Shortcut confounding diagnostic (higher score indicates stronger source/metadata predictability).",
    }


def _eval_heldout_source(
    df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    probe_name: str,
    target_col: str = "folder_category",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    sources = sorted(s for s in df["source_site"].dropna().astype(str).unique() if s and s != "unknown")
    if len(sources) < 2:
        results.append(
            {
                "probe_name": probe_name,
                "evaluation_regime": "heldout_source",
                "heldout_source_site": "all",
                "target_column": target_col,
                "status": "infeasible_insufficient_independent_groups",
                "n_instances": len(df),
                "n_split_groups": int(df["split_group_id"].nunique()) if len(df) else 0,
                "n_classes": int(df[target_col].nunique()) if len(df) else 0,
                "accuracy": float("nan"),
                "balanced_accuracy": float("nan"),
                "macro_f1": float("nan"),
                "chance_baseline_balanced_acc": float("nan"),
                "notes": f"Need >=2 resolved source_site values for held-out-source comparison (found {len(sources)}).",
            }
        )
        return results

    for src in sources:
        te = df[df["source_site"].astype(str) == src]
        tr = df[(df["source_site"].astype(str) != src) & (df["source_site"].astype(str) != "unknown")]
        shared_classes = set(tr[target_col].astype(str)) & set(te[target_col].astype(str))
        tr_sub = tr[tr[target_col].astype(str).isin(shared_classes)]
        te_sub = te[te[target_col].astype(str).isin(shared_classes)]
        if (
            len(shared_classes) < 2
            or int(tr_sub["split_group_id"].nunique()) < 3
            or int(te_sub["split_group_id"].nunique()) < 2
        ):
            results.append(
                {
                    "probe_name": probe_name,
                    "evaluation_regime": "heldout_source",
                    "heldout_source_site": src,
                    "target_column": target_col,
                    "status": "infeasible_insufficient_independent_groups",
                    "n_instances": len(te_sub),
                    "n_split_groups": int(te_sub["split_group_id"].nunique()) if len(te_sub) else 0,
                    "n_classes": len(shared_classes),
                    "accuracy": float("nan"),
                    "balanced_accuracy": float("nan"),
                    "macro_f1": float("nan"),
                    "chance_baseline_balanced_acc": float("nan"),
                    "notes": f"Insufficient shared classes ({len(shared_classes)}) or independent groups in held-out source '{src}'.",
                }
            )
            continue

        clf = _build_clf(cat_cols, num_cols)
        clf.fit(tr_sub[cat_cols + num_cols], tr_sub[target_col].astype(str))
        p_te = clf.predict(te_sub[cat_cols + num_cols])
        y_te = te_sub[target_col].astype(str).to_numpy()
        results.append(
            {
                "probe_name": probe_name,
                "evaluation_regime": "heldout_source",
                "heldout_source_site": src,
                "target_column": target_col,
                "status": "ok",
                "n_instances": len(te_sub),
                "n_split_groups": int(te_sub["split_group_id"].nunique()),
                "n_classes": len(shared_classes),
                "accuracy": float(accuracy_score(y_te, p_te)),
                "balanced_accuracy": float(balanced_accuracy_score(y_te, p_te)),
                "macro_f1": float(f1_score(y_te, p_te, average="macro", zero_division=0)),
                "chance_baseline_balanced_acc": 1.0 / len(shared_classes),
                "notes": f"Trained on non-{src} sources, evaluated on held-out source '{src}'.",
            }
        )
    return results


def run_stage11(
    config: DatasetConfig,
    run_id: str,
    config_hash: str = "",
    dry_run: bool = False,
    resume: bool = False,
    verify_only: bool = False,
) -> dict[str, Any]:
    """Execute Stage 11: source confounding and shortcut risk diagnostics."""
    _, output_resolved = validate_roots(config)
    files_path = output_resolved / "facts/files.parquet"

    if verify_only:
        if not files_path.exists():
            raise FileNotFoundError("facts/files.parquet missing during Stage 11 verify-only.")
        for req in ("6", "7", "8", "9", "10"):
            verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})
        files_df = pd.read_parquet(files_path)
        files_sig = compute_files_signature(files_df)
        expected_fp = {
            "config_hash": config_hash,
            "files_signature": files_sig,
            "code_fingerprint": get_code_fingerprint(),
        }
        verify_stage_checksums(output_resolved, "11", expected_fingerprints=expected_fp)
        feat_df = verify_parquet_schema(output_resolved / "facts/shortcut_features.parquet", SHORTCUT_FEATURES_SCHEMA)
        res_df = verify_parquet_schema(
            output_resolved / "facts/shortcut_probe_results.parquet", SHORTCUT_PROBE_RESULTS_SCHEMA
        )
        if res_df.empty or "locked_test_excluded" not in res_df.columns or not bool(res_df["locked_test_excluded"].all()):
            raise AssertionError("Stage 11 shortcut_probe_results.parquet failed locked_test_excluded=True invariant!")
        return {"status": "verified", "feature_rows": len(feat_df), "probe_rows": len(res_df)}

    for req in ("6", "7", "8", "9", "10"):
        if not is_stage_completed(output_resolved, req):
            raise RuntimeError(f"Stage 11 requires Stage {req} to be completed first.")
        verify_stage_checksums(output_resolved, req, expected_fingerprints={"config_hash": config_hash})

    files_df = pd.read_parquet(files_path)
    files_sig = compute_files_signature(files_df)
    expected_fp = {
        "config_hash": config_hash,
        "files_signature": files_sig,
        "code_fingerprint": get_code_fingerprint(),
    }

    if resume and is_stage_completed(output_resolved, "11", expected_fingerprints=expected_fp):
        verify_stage_checksums(output_resolved, "11", expected_fingerprints=expected_fp)
        res_df = pd.read_parquet(output_resolved / "facts/shortcut_probe_results.parquet")
        LOGGER.info("Stage 11 already completed with matching fingerprint; skipping (--resume).")
        return {"status": "skipped_resume", "probe_rows": len(res_df)}

    audio_df = files_df[(files_df["is_audio"]) & (files_df["inventory_status"] == "inventoried")].copy()
    if dry_run:
        return {"status": "dry_run", "instances": len(audio_df)}

    mark_stage_started(output_resolved, "11", run_id)

    meas_df = pd.read_parquet(output_resolved / "facts/audio_measurements.parquet")
    sh_df = pd.read_parquet(output_resolved / "facts/signal_health.parquet")
    sm_df = pd.read_parquet(output_resolved / "facts/source_metadata.parquet")
    sa_df = pd.read_parquet(output_resolved / "policy/split_assignments.parquet")
    can_df = pd.read_parquet(output_resolved / "facts/canonical_audio_manifest.parquet")
    act_df = pd.read_parquet(output_resolved / "facts/activity_intervals.parquet")

    act_by_iid: dict[str, list[tuple[float, float]]] = {}
    for r in act_df.itertuples(index=False):
        act_by_iid.setdefault(str(r.instance_id), []).append((float(r.start_s), float(r.end_s)))

    can_by_iid: dict[str, Path] = {}
    for r in can_df[can_df["status"] == "ok"].sort_values("target_sample_rate_hz").to_dict(orient="records"):
        iid = str(r["instance_id"])
        # Prefer 16k canonical audio for bounded-memory 0..8 kHz LTAS probe
        if iid not in can_by_iid or int(r["target_sample_rate_hz"]) == 16000:
            can_by_iid[iid] = output_resolved / Path(str(r["relative_path"]))

    merged = (
        audio_df[["instance_id"]]
        .merge(sa_df[["instance_id", "split_group_id", "split_role", "formal_use_status"]], on="instance_id", how="left")
        .merge(sm_df[["instance_id", "folder_category", "source_site", "source_dataset"]], on="instance_id", how="left")
        .merge(
            meas_df[
                ["instance_id", "container_format", "codec_name", "native_sample_rate_hz", "channels", "decoded_duration_s"]
            ],
            on="instance_id",
            how="left",
        )
        .merge(
            sh_df[
                [
                    "instance_id",
                    "rms_dbfs",
                    "noise_floor_dbfs",
                    "dynamic_range_db",
                    "effective_bandwidth_hz",
                    "clipping_fraction",
                    "dc_offset",
                    "near_silence_fraction",
                ]
            ],
            on="instance_id",
            how="left",
        )
        .sort_values("instance_id")
        .reset_index(drop=True)
    )

    feat_rows: list[dict[str, Any]] = []
    progress = ProgressReporter(LOGGER, "11", "shortcut_features", len(merged), every=500, min_interval_s=15.0, unit="files")
    for rec in merged.to_dict(orient="records"):
        progress.update(1)
        iid = str(rec["instance_id"])
        avail, low_cnt, ltas = (False, 0, {c: float("nan") for c in LTAS_COLS})
        wav_p = can_by_iid.get(iid)
        if wav_p is not None:
            avail, low_cnt, ltas = _compute_low_activity_features(wav_p, act_by_iid.get(iid, []))

        def _f(v: Any) -> float:
            if v is None or pd.isna(v):
                return float("nan")
            fv = float(v)
            return fv if math.isfinite(fv) else float("nan")

        row_dict: dict[str, Any] = {
            "instance_id": iid,
            "split_group_id": str(rec.get("split_group_id") or ""),
            "split_role": str(rec.get("split_role") or "excluded"),
            "formal_use_status": str(rec.get("formal_use_status") or "unknown"),
            "folder_category": str(rec.get("folder_category") or "unknown"),
            "source_site": str(rec.get("source_site") or "unknown"),
            "source_dataset": str(rec.get("source_dataset") or "unknown"),
            "container_format": str(rec.get("container_format") or "unknown"),
            "codec_name": str(rec.get("codec_name") or "unknown"),
            "native_sample_rate_hz": int(rec["native_sample_rate_hz"]) if pd.notna(rec.get("native_sample_rate_hz")) else 0,
            "channels": int(rec["channels"]) if pd.notna(rec.get("channels")) else 0,
            "decoded_duration_s": _f(rec.get("decoded_duration_s")),
            "rms_dbfs": _f(rec.get("rms_dbfs")),
            "noise_floor_dbfs": _f(rec.get("noise_floor_dbfs")),
            "dynamic_range_db": _f(rec.get("dynamic_range_db")),
            "effective_bandwidth_hz": _f(rec.get("effective_bandwidth_hz")),
            "clipping_fraction": _f(rec.get("clipping_fraction")),
            "dc_offset": _f(rec.get("dc_offset")),
            "near_silence_fraction": _f(rec.get("near_silence_fraction")),
            "low_activity_probe_available": bool(avail),
            "low_activity_sample_count": int(low_cnt),
        }
        row_dict.update(ltas)
        feat_rows.append(row_dict)

    feat_df = pd.DataFrame(feat_rows, columns=[f.name for f in SHORTCUT_FEATURES_SCHEMA])
    write_parquet(feat_df, output_resolved / "facts/shortcut_features.parquet", schema=SHORTCUT_FEATURES_SCHEMA)

    # Evaluate exploratory shortcut probes strictly on permitted train/validation splits (NEVER locked_test!)
    n_locked_excl = int((feat_df["split_role"] == "locked_test").sum())
    allowed_statuses = set(config.formal_use.allowed_statuses_for_formal_splits)
    formal_df = feat_df[
        (feat_df["formal_use_status"].isin(allowed_statuses))
        & (feat_df["split_role"].isin(["train", "validation"]))
    ].copy()
    LOGGER.info("Stage 11 [probes] running GroupKFold and held-out-source shortcut probes (locked_test excluded=%d)...", n_locked_excl)
    probe_rows = [
        _eval_grouped_cv(formal_df, TECH_CATEGORICAL_COLS, TECH_NUMERIC_COLS, "tech_metadata_logistic"),
        _eval_grouped_cv(formal_df, EXPANDED_CATEGORICAL_COLS, TECH_NUMERIC_COLS, "expanded_metadata_logistic"),
    ]
    low_df = formal_df[formal_df["low_activity_probe_available"]].copy()
    probe_rows.append(_eval_grouped_cv(low_df, [], LTAS_COLS, "low_activity_ltas_logistic"))
    probe_rows.extend(_eval_heldout_source(formal_df, TECH_CATEGORICAL_COLS, TECH_NUMERIC_COLS, "tech_metadata_heldout_source"))
    probe_rows.extend(_eval_heldout_source(low_df, [], LTAS_COLS, "low_activity_ltas_heldout_source"))
    for pr in probe_rows:
        pr["locked_test_excluded"] = True
        pr["n_locked_test_excluded"] = n_locked_excl

    res_df = pd.DataFrame(probe_rows, columns=[f.name for f in SHORTCUT_PROBE_RESULTS_SCHEMA])
    write_parquet(res_df, output_resolved / "facts/shortcut_probe_results.parquet", schema=SHORTCUT_PROBE_RESULTS_SCHEMA)

    # Generate class x source breakdown & technical summary markdown report
    cov_grp = feat_df.groupby(["folder_category", "source_site"]).agg(
        instances=("instance_id", "count"),
        split_groups=("split_group_id", "nunique"),
        median_bw_hz=("effective_bandwidth_hz", "median"),
    )

    rep_lines = [
        "# BioCASE Stage 11 Source-Confounding & Shortcut Diagnostics Report",
        "",
        f"- Probes use `LogisticRegression` under `GroupKFold(split_group_id)` strictly on `formal_use_status == 'permitted'` AND `split_role in {{'train', 'validation'}}` (`locked_test` excluded: {n_locked_excl} instances).",
        "- Low-activity probes compute LTAS strictly outside non-learned Stage 8 `activity_intervals`.",
        "- High probe score warns of source/recording-chain confounding; no arbitrary numeric build gate is enforced.",
        "",
        "## Probe Results",
        "",
        "| Probe | Regime | Held-Out Source | Status | N | Groups | Classes | Balanced Acc | Macro F1 | Chance |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in res_df.itertuples(index=False):
        bacc = f"{r.balanced_accuracy:.3f}" if pd.notna(r.balanced_accuracy) else "n/a"
        mf1 = f"{r.macro_f1:.3f}" if pd.notna(r.macro_f1) else "n/a"
        ch_acc = f"{r.chance_baseline_balanced_acc:.3f}" if pd.notna(r.chance_baseline_balanced_acc) else "n/a"
        rep_lines.append(
            f"| `{r.probe_name}` | `{r.evaluation_regime}` | `{r.heldout_source_site or '-'}` | `{r.status}` | {int(r.n_instances)} | {int(r.n_split_groups)} | {int(r.n_classes)} | {bacc} | {mf1} | {ch_acc} |"
        )
    rep_lines.extend(
        [
            "",
            "## Class x Source Coverage & Bandwidth",
            "",
            "| Folder Category | Source Site | Instances | Independent Split Groups | Median Bandwidth (Hz) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for (fcat, ssite), row in cov_grp.iterrows():
        bw = f"{row['median_bw_hz']:.0f}" if pd.notna(row["median_bw_hz"]) else "n/a"
        rep_lines.append(f"| `{fcat}` | `{ssite}` | {int(row['instances'])} | {int(row['split_groups'])} | {bw} |")

    atomic_write_text(output_resolved / "reports/source_confounding_report.md", "\n".join(rep_lines) + "\n")

    metrics = {
        "feature_rows": len(feat_df),
        "low_activity_available": int(feat_df["low_activity_probe_available"].sum()),
        "probe_rows": len(res_df),
        "probes_ok": int((res_df["status"] == "ok").sum()),
    }
    mark_stage_completed(
        output_resolved, "11", run_id, outputs=STAGE11_OUTPUTS, metrics=metrics, fingerprints=expected_fp
    )
    LOGGER.info("Stage 11 completed: %s", metrics)
    return {"status": "completed", **metrics}
