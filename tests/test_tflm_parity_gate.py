"""Regression tests verifying TFLite vs TFLite Micro parity checks fail closed on mismatch."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools/tflm_host_validator"))


class _FakeInterpreter:
    def __init__(self, in_shape: list[int], out_vals: np.ndarray, in_q: tuple[float, int], out_q: tuple[float, int]) -> None:
        self._in_shape = in_shape
        self._out_vals = out_vals
        self._in_q = in_q
        self._out_q = out_q

    def allocate_tensors(self) -> None:
        pass

    def get_input_details(self) -> list[dict]:
        return [{"index": 0, "shape": self._in_shape, "quantization": self._in_q}]

    def get_output_details(self) -> list[dict]:
        return [{"index": 1, "shape": list(self._out_vals.shape), "quantization": self._out_q}]

    def set_tensor(self, idx: int, arr: np.ndarray) -> None:
        pass

    def invoke(self) -> None:
        pass

    def get_tensor(self, idx: int) -> np.ndarray:
        return self._out_vals


def test_verify_mbv3_tflm_fails_closed_on_encoder_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import verify_mbv3_tflm as v

    enc_out = np.full((1, 4), 127, dtype=np.int8)
    head_out = np.array([[10, 20, 30]], dtype=np.int8)
    fake_it_enc = _FakeInterpreter([1, 4, 4, 3], enc_out, (0.05, -1), (0.01, 0))
    fake_it_head = _FakeInterpreter([1, 2, 4], head_out, (0.01, 0), (0.02, 0))
    calls = {"n": 0}

    def _fake_interp(**kwargs):
        calls["n"] += 1
        return fake_it_enc if "encoder" in kwargs["model_path"] else fake_it_head

    fake_tf = SimpleNamespace(
        lite=SimpleNamespace(
            Interpreter=_fake_interp,
            experimental=SimpleNamespace(OpResolverType=SimpleNamespace(BUILTIN_WITHOUT_DEFAULT_DELEGATES=0)),
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    def _fake_run_tflm(validator, model_path, input_bin, arena_bytes, benchmark_runs=1):
        if arena_bytes == 1024:
            return 6, {"status": "error"}
        if input_bin is not None and input_bin.name == "bad.bin":
            return 8, {"status": "error"}
        if "encoder" in model_path.name:
            # Simulate the real 255-LSB GreedyMemoryPlanner overwrite wrap-around (+127 -> -128)
            return 0, {
                "status": "ok",
                "arena_used_bytes": 15152,
                "host_mean_latency_ms": 0.5,
                "input_mutated_by_invoke": True,
                "input_quant": {"scale": 0.05, "zero_point": -1},
                "output_quant": {"scale": 0.01, "zero_point": 0},
                "outputs_int8": [-128, 127, -128, 127],
                "outputs_dequant": [-1.28, 1.27, -1.28, 1.27],
            }
        return 0, {
            "status": "ok",
            "arena_used_bytes": 2320,
            "host_mean_latency_ms": 0.01,
            "input_mutated_by_invoke": True,
            "input_quant": {"scale": 0.01, "zero_point": 0},
            "output_quant": {"scale": 0.02, "zero_point": 0},
            "outputs_int8": [10, 20, 30],
            "outputs_dequant": [0.2, 0.4, 0.6],
        }

    monkeypatch.setattr(v, "_run_tflm", _fake_run_tflm)
    with pytest.raises(AssertionError, match="TFLite vs TFLM parity failed.*encoder=255"):
        v.verify_two_subgraph_pipeline(
            tmp_path / "validator",
            tmp_path / "encoder.tflite",
            tmp_path / "mil_head.tflite",
            n_bags=1,
            max_lsb_diff=1,
            fail_on_parity=True,
        )


def test_verify_mbv3_tflm_fails_closed_on_quant_mismatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import verify_mbv3_tflm as v

    enc_out = np.array([[10, 20, 30, 40]], dtype=np.int8)
    head_out = np.array([[10, 20, 30]], dtype=np.int8)
    fake_it_enc = _FakeInterpreter([1, 4, 4, 3], enc_out, (0.05, -1), (0.01, 0))
    fake_it_head = _FakeInterpreter([1, 2, 4], head_out, (0.01, 0), (0.02, 0))
    fake_tf = SimpleNamespace(
        lite=SimpleNamespace(
            Interpreter=lambda **kw: fake_it_enc if "encoder" in kw["model_path"] else fake_it_head,
            experimental=SimpleNamespace(OpResolverType=SimpleNamespace(BUILTIN_WITHOUT_DEFAULT_DELEGATES=0)),
        )
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)

    def _fake_run_tflm(validator, model_path, input_bin, arena_bytes, benchmark_runs=1):
        return 0, {
            "status": "ok",
            "arena_used_bytes": 15152,
            "host_mean_latency_ms": 0.5,
            "input_mutated_by_invoke": False,
            "input_quant": {"scale": 0.09, "zero_point": -1},  # mismatched scale
            "output_quant": {"scale": 0.01, "zero_point": 0},
            "outputs_int8": [10, 20, 30, 40],
            "outputs_dequant": [0.1, 0.2, 0.3, 0.4],
        }

    monkeypatch.setattr(v, "_run_tflm", _fake_run_tflm)
    with pytest.raises(AssertionError, match="Encoder input quant mismatch"):
        v.verify_two_subgraph_pipeline(
            tmp_path / "validator",
            tmp_path / "encoder.tflite",
            tmp_path / "mil_head.tflite",
            n_bags=1,
            max_lsb_diff=1,
            fail_on_parity=True,
        )


def test_main_cc_restores_input_buffer_each_benchmark_invoke() -> None:
    src = (REPO_ROOT / "tools/tflm_host_validator/main.cc").read_text(encoding="utf8")
    assert "saved_input" in src
    assert "input_mutated_by_invoke" in src
    assert "std::memcpy(input->data.int8, saved_input.data(), input->bytes);" in src
    assert "output->bytes" in src
