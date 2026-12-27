"""Compare host TensorFlow Lite vs pinned host TensorFlow Lite Micro INT8 outputs and error paths."""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def _run_validator(validator: Path, args: list[str]) -> tuple[int, dict]:
    proc = subprocess.run([str(validator), *args], capture_output=True, text=True, check=False)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1]) if lines else {"status": "no_json", "stdout": proc.stdout, "stderr": proc.stderr}
    return proc.returncode, payload


def verify_parity_and_errors(validator: Path, model_path: Path, arena_bytes: int = 262144, n_samples: int = 8) -> dict:
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = float(in_det["quantization"][0]), int(in_det["quantization"][1])
    out_scale, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])
    shape = [int(x) for x in in_det["shape"]]
    assert np.dtype(in_det["dtype"]) == np.int8 and np.dtype(out_det["dtype"]) == np.int8

    rng = np.random.default_rng(20261227)
    max_int8_diff = 0
    max_dequant_diff = 0.0
    arena_used = None

    with tempfile.TemporaryDirectory() as td:
        for i in range(n_samples):
            x_q = rng.integers(-128, 128, size=shape, dtype=np.int8)
            in_bin = Path(td) / f"in_{i}.bin"
            in_bin.write_bytes(x_q.tobytes())

            interp.set_tensor(in_det["index"], x_q)
            interp.invoke()
            tfl_out_q = interp.get_tensor(out_det["index"])[0].astype(np.int32)
            tfl_out_f = (tfl_out_q - out_zp) * out_scale

            rc, res = _run_validator(
                validator,
                [
                    "--model", str(model_path),
                    "--input-bin", str(in_bin),
                    "--arena-bytes", str(arena_bytes),
                    "--expected-mels", str(shape[1]),
                    "--expected-frames", str(shape[2]),
                ],
            )
            assert rc == 0 and res.get("status") == "ok", f"TFLM failed on sample {i}: rc={rc} res={res}"
            assert res["input_shape"] == shape
            assert res["input_dtype"] == "int8" and res["output_dtype"] == "int8"
            assert abs(float(res["input_quant"]["scale"]) - in_scale) <= 1e-7
            assert int(res["input_quant"]["zero_point"]) == in_zp
            assert abs(float(res["output_quant"]["scale"]) - out_scale) <= 1e-7
            assert int(res["output_quant"]["zero_point"]) == out_zp

            tflm_out_q = np.asarray(res["outputs_int8"], dtype=np.int32)
            tflm_out_f = np.asarray(res["outputs_dequant"], dtype=np.float64)
            int8_diff = int(np.max(np.abs(tfl_out_q - tflm_out_q)))
            deq_diff = float(np.max(np.abs(tfl_out_f - tflm_out_f)))
            max_int8_diff = max(max_int8_diff, int8_diff)
            max_dequant_diff = max(max_dequant_diff, deq_diff)
            arena_used = int(res["arena_used_bytes"])

        # Negative error-handling checks
        rc_miss, _ = _run_validator(validator, ["--model", str(Path(td) / "missing.tflite")])
        assert rc_miss != 0, "Expected non-zero exit code for missing model"

        rc_small, _ = _run_validator(validator, ["--model", str(model_path), "--arena-bytes", "1024"])
        assert rc_small != 0, "Expected non-zero exit code for undersized arena"

        bad_bin = Path(td) / "bad.bin"
        bad_bin.write_bytes(b"\x00\x01\x02")
        rc_badin, _ = _run_validator(validator, ["--model", str(model_path), "--input-bin", str(bad_bin)])
        assert rc_badin != 0, "Expected non-zero exit code for wrong input size"

    assert max_int8_diff <= 1, f"TFLite vs TFLM INT8 output diff too large: {max_int8_diff} LSB"
    summary = {
        "status": "ok",
        "n_samples": n_samples,
        "arena_budget_bytes": arena_bytes,
        "arena_used_bytes": arena_used,
        "arena_within_provisional_budget": (arena_used is not None and arena_used < arena_bytes),
        "max_abs_int8_lsb_diff": max_int8_diff,
        "max_abs_dequant_diff": round(max_dequant_diff, 8),
        "error_handling_checks_passed": True,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validator", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--arena-bytes", type=int, default=262144)
    p.add_argument("--n-samples", type=int, default=8)
    args = p.parse_args()
    verify_parity_and_errors(args.validator, args.model, args.arena_bytes, args.n_samples)
