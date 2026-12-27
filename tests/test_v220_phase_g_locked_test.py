"""Regression tests for Phase G one-shot locked-test evaluator."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_v220_phase_g_locked_test_kaggle as pg


def test_authorization_yaml_is_valid_and_pins_frozen_config():
    auth = pg.load_and_verify_authorization()
    assert auth["metadata"]["owner_approved"] is True
    assert auth["locked_test_evaluation_authorized"] is True
    assert auth["one_shot_only"] is True
    assert auth["no_retraining_or_threshold_tuning_permitted"] is True
    assert auth["precision"] == "FP32"
    assert auth["frozen_thresholds_xc_oof_only"] == {
        "red_billed_quelea": 0.48,
        "village_weaver": 0.545,
        "common_bulbul": 0.58,
    }
    assert len(auth["approved_checkpoints_sha256"]) == 5


def test_evaluate_cohort_metrics_and_bootstrap_exact():
    rows = []
    for i in range(10):
        y = 1 if i >= 5 else 0
        for tid in pg.TARGETS:
            rows.append(
                {
                    "instance_id": f"lt_{i}",
                    "split_group_id": f"grp_{i}",
                    "source_cohort": "xeno-canto",
                    "split_role": "locked_test",
                    "target_id": tid,
                    "y": y,
                    "prob": 0.9 if y else 0.1,
                    "decoded_duration_s": 5.0,
                }
            )
    df = pd.DataFrame(rows)
    res = pg.evaluate_cohort_metrics(df, pg.FROZEN_XC_THRESHOLDS, "locked_test_xeno_canto")
    assert res["macro_f1"] == 1.0
    assert res["macro_ap"] == 1.0
    for tid in pg.TARGETS:
        assert res["per_species"][tid]["confusion_matrix"] == {"tn": 5, "fp": 0, "fn": 0, "tp": 5}
    ci = pg.cluster_bootstrap_f1_ap(df, pg.FROZEN_XC_THRESHOLDS, replicates=50, seed=42)
    assert ci["status"] == "ok"
    assert ci["macro_f1_ci_low"] == 1.0


def test_phase_g_script_requests_locked_test_role_explicitly():
    src = (SCRIPTS_DIR / "run_v220_phase_g_locked_test_kaggle.py").read_text(encoding="utf8")
    assert 'allowed_roles={"train", "validation", "locked_test"}' in src
