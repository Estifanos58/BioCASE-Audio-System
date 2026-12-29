"""End-to-end host TFLite Micro execution & parity harness for MobileNetV3 + gated attention MIL.

Runs BOTH subgraphs (encoder across N_w windows -> MIL head -> 3 logits) through the compiled
`tflm_host_validator --mode mobilenetv3` binary and compares against TensorFlow Lite built-ins.
Strictly reports HOST measurements only (never physical ESP32-S3 measurements).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _run_tflm(validator: Path, model_path: Path, input_bin: Path | None, arena_bytes: int, benchmark_runs: int = 1) -> tuple[int, dict[str, Any]]:
    cmd = [
        str(validator),
        "--mode", "mobilenetv3",
        "--model", str(model_path),
        "--arena-bytes", str(arena_bytes),
        "--benchmark-runs", str(benchmark_runs),
    ]
    if input_bin is not None:
        cmd.extend(["--input-bin", str(input_bin)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    payload = json.loads(lines[-1]) if lines else {"status": "no_json", "stdout": proc.stdout}
    if proc.returncode != 0 and proc.stderr:
        payload["stderr"] = proc.stderr[-800:]
    return proc.returncode, payload


def _run_tflite(interp: Any, x_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    out_s, out_zp = float(out_det["quantization"][0]), int(out_det["quantization"][1])
    interp.set_tensor(in_det["index"], x_q)
    interp.invoke()
    yq = interp.get_tensor(out_det["index"])[0].astype(np.int32)
    yf = (yq - out_zp) * out_s
    return yq, yf


def verify_two_subgraph_pipeline(
    validator: Path,
    encoder_path: Path,
    mil_head_path: Path,
    *,
    encoder_arena_bytes: int = 8 * 1024 * 1024,
    head_arena_bytes: int = 256 * 1024,
    n_bags: int = 2,
    benchmark_runs: int = 3,
    max_lsb_diff: int = 1,
    fail_on_parity: bool = True,
) -> dict[str, Any]:
    import tensorflow as tf

    enc_it = tf.lite.Interpreter(
        model_path=str(encoder_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    enc_it.allocate_tensors()
    head_it = tf.lite.Interpreter(
        model_path=str(mil_head_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    head_it.allocate_tensors()

    enc_in = enc_it.get_input_details()[0]
    enc_out = enc_it.get_output_details()[0]
    head_in = head_it.get_input_details()[0]
    head_out = head_it.get_output_details()[0]
    enc_shape = [int(d) for d in enc_in["shape"]]
    head_shape = [int(d) for d in head_in["shape"]]  # [1, N_w, D]
    n_w = head_shape[1]

    enc_out_s, enc_out_zp = float(enc_out["quantization"][0]), int(enc_out["quantization"][1])
    head_in_s, head_in_zp = float(head_in["quantization"][0]), int(head_in["quantization"][1])

    rng = np.random.default_rng(20261229)
    max_enc_lsb = 0
    max_head_iso_lsb = 0
    max_head_lsb = 0
    max_final_deq = 0.0
    enc_arena_used = 0
    head_arena_used = 0
    enc_host_ms = 0.0
    head_host_ms = 0.0
    enc_input_mutated = False
    head_input_mutated = False

    with tempfile.TemporaryDirectory() as td:
        for bi in range(n_bags):
            embs_tfl_f = []
            embs_tflm_f = []
            for wi in range(n_w):
                x_q = rng.integers(-128, 128, size=enc_shape, dtype=np.int8)
                tfl_eq, tfl_ef = _run_tflite(enc_it, x_q)
                bin_p = Path(td) / f"enc_{bi}_{wi}.bin"
                bin_p.write_bytes(x_q.tobytes())
                rc, res = _run_tflm(
                    validator, encoder_path, bin_p, encoder_arena_bytes,
                    benchmark_runs=(benchmark_runs if (bi == 0 and wi == 0) else 1),
                )
                assert rc == 0 and res.get("status") == "ok", f"TFLM encoder failed: rc={rc} res={res}"
                tflm_eq = np.asarray(res["outputs_int8"], dtype=np.int32)
                tflm_ef = np.asarray(res["outputs_dequant"], dtype=np.float64)
                # Explicit quantization parameter parity check
                enc_in_s, enc_in_zp = float(enc_in["quantization"][0]), int(enc_in["quantization"][1])
                if abs(float(res["input_quant"]["scale"]) - enc_in_s) > 1e-7 or int(res["input_quant"]["zero_point"]) != enc_in_zp:
                    raise AssertionError(f"Encoder input quant mismatch: tfl=({enc_in_s},{enc_in_zp}) tflm={res['input_quant']}")
                if abs(float(res["output_quant"]["scale"]) - enc_out_s) > 1e-7 or int(res["output_quant"]["zero_point"]) != enc_out_zp:
                    raise AssertionError(f"Encoder output quant mismatch: tfl=({enc_out_s},{enc_out_zp}) tflm={res['output_quant']}")
                enc_diff = int(np.max(np.abs(tfl_eq - tflm_eq)))
                if enc_diff > 1 and bi == 0 and wi == 0:
                    print(
                        json.dumps({
                            "diagnostic": "encoder_mismatch_bag0_win0",
                            "max_abs_lsb": enc_diff,
                            "tfl_int8": tfl_eq.tolist(),
                            "tflm_int8": tflm_eq.tolist(),
                            "abs_diff": np.abs(tfl_eq - tflm_eq).tolist(),
                            "enc_in_quant": [enc_in_s, enc_in_zp],
                            "enc_out_quant": [enc_out_s, enc_out_zp],
                            "tflm_benchmark_runs": (benchmark_runs if (bi == 0 and wi == 0) else 1),
                        }),
                        flush=True,
                    )
                max_enc_lsb = max(max_enc_lsb, enc_diff)
                enc_arena_used = int(res["arena_used_bytes"])
                enc_input_mutated = enc_input_mutated or bool(res.get("input_mutated_by_invoke", False))
                if bi == 0 and wi == 0:
                    enc_host_ms = float(res["host_mean_latency_ms"])
                embs_tfl_f.append(tfl_ef)
                embs_tflm_f.append(tflm_ef)

            # Re-quantize encoder embeddings into MIL head input scale/zp identically for both runtimes.
            bag_tfl = np.clip(np.round(np.stack(embs_tfl_f, axis=0) / head_in_s) + head_in_zp, -128, 127).astype(np.int8)[None, ...]
            bag_tflm = np.clip(np.round(np.stack(embs_tflm_f, axis=0) / head_in_s) + head_in_zp, -128, 127).astype(np.int8)[None, ...]

            # 1) Isolated MIL head parity (identical INT8 bytes fed to both TFLite and TFLM)
            tfl_iso_lq, tfl_iso_lf = _run_tflite(head_it, bag_tfl)
            h_iso_bin = Path(td) / f"head_iso_{bi}.bin"
            h_iso_bin.write_bytes(bag_tfl.tobytes())
            rc_iso, res_iso = _run_tflm(
                validator, mil_head_path, h_iso_bin, head_arena_bytes, benchmark_runs=1,
            )
            assert rc_iso == 0 and res_iso.get("status") == "ok", f"TFLM isolated mil_head failed: rc={rc_iso} res={res_iso}"
            tflm_iso_lq = np.asarray(res_iso["outputs_int8"], dtype=np.int32)
            max_head_iso_lsb = max(max_head_iso_lsb, int(np.max(np.abs(tfl_iso_lq - tflm_iso_lq))))

            # 2) End-to-end two-subgraph pipeline parity (TFLM encoder -> TFLM MIL head)
            tfl_lq, tfl_lf = tfl_iso_lq, tfl_iso_lf
            h_bin = Path(td) / f"head_{bi}.bin"
            h_bin.write_bytes(bag_tflm.tobytes())
            rc_h, res_h = _run_tflm(
                validator, mil_head_path, h_bin, head_arena_bytes,
                benchmark_runs=(benchmark_runs if bi == 0 else 1),
            )
            assert rc_h == 0 and res_h.get("status") == "ok", f"TFLM mil_head failed: rc={rc_h} res={res_h}"
            head_out_s, head_out_zp = float(head_out["quantization"][0]), int(head_out["quantization"][1])
            if abs(float(res_h["input_quant"]["scale"]) - head_in_s) > 1e-7 or int(res_h["input_quant"]["zero_point"]) != head_in_zp:
                raise AssertionError(f"MIL head input quant mismatch: tfl=({head_in_s},{head_in_zp}) tflm={res_h['input_quant']}")
            if abs(float(res_h["output_quant"]["scale"]) - head_out_s) > 1e-7 or int(res_h["output_quant"]["zero_point"]) != head_out_zp:
                raise AssertionError(f"MIL head output quant mismatch: tfl=({head_out_s},{head_out_zp}) tflm={res_h['output_quant']}")
            head_input_mutated = head_input_mutated or bool(res_h.get("input_mutated_by_invoke", False))
            tflm_lq = np.asarray(res_h["outputs_int8"], dtype=np.int32)
            tflm_lf = np.asarray(res_h["outputs_dequant"], dtype=np.float64)
            max_head_lsb = max(max_head_lsb, int(np.max(np.abs(tfl_lq - tflm_lq))))
            max_final_deq = max(max_final_deq, float(np.max(np.abs(tfl_lf - tflm_lf))))
            head_arena_used = int(res_h["arena_used_bytes"])
            if bi == 0:
                head_host_ms = float(res_h["host_mean_latency_ms"])

        # Negative checks: undersized arena & malformed input
        rc_small, _ = _run_tflm(validator, encoder_path, None, 1024)
        assert rc_small != 0, "Expected failure on undersized encoder arena"
        bad_p = Path(td) / "bad.bin"
        bad_p.write_bytes(b"\x01\x02")
        rc_bad, _ = _run_tflm(validator, mil_head_path, bad_p, head_arena_bytes)
        assert rc_bad != 0, "Expected failure on malformed MIL head input"

    parity_passed = (
        max_enc_lsb <= max_lsb_diff
        and max_head_iso_lsb <= max_lsb_diff
        and max_head_lsb <= max_lsb_diff
    )
    summary = {
        "status": "ok" if parity_passed else "parity_failed",
        "runtime": "host_linux_x86_64_tflite_micro_reference_kernels",
        "physical_esp32_measured": False,
        "encoder_file": encoder_path.name,
        "mil_head_file": mil_head_path.name,
        "n_bags": n_bags,
        "windows_per_bag": n_w,
        "encoder_input_shape": enc_shape,
        "mil_head_input_shape": head_shape,
        "encoder_arena_used_bytes": enc_arena_used,
        "mil_head_arena_used_bytes": head_arena_used,
        "encoder_host_mean_latency_ms": round(enc_host_ms, 2),
        "mil_head_host_mean_latency_ms": round(head_host_ms, 2),
        "encoder_input_mutated_by_invoke": enc_input_mutated,
        "mil_head_input_mutated_by_invoke": head_input_mutated,
        "max_lsb_diff_tolerance": max_lsb_diff,
        "encoder_max_abs_int8_lsb_diff": max_enc_lsb,
        "mil_head_isolated_max_abs_int8_lsb_diff": max_head_iso_lsb,
        "mil_head_max_abs_int8_lsb_diff": max_head_lsb,
        "final_max_abs_dequant_diff": round(max_final_deq, 6),
        "parity_passed": parity_passed,
        "error_handling_checks_passed": True,
    }
    print(json.dumps(summary, indent=2))
    if fail_on_parity and not parity_passed:
        raise AssertionError(
            f"TFLite vs TFLM parity failed (tol={max_lsb_diff} LSB): "
            f"encoder={max_enc_lsb}, mil_head_isolated={max_head_iso_lsb}, "
            f"mil_head_e2e={max_head_lsb}, final_deq={max_final_deq:.6f}"
        )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validator", type=Path, required=True)
    p.add_argument("--encoder", type=Path, required=True)
    p.add_argument("--mil-head", type=Path, required=True)
    p.add_argument("--encoder-arena-bytes", type=int, default=8 * 1024 * 1024)
    p.add_argument("--head-arena-bytes", type=int, default=256 * 1024)
    p.add_argument("--max-lsb-diff", type=int, default=1)
    p.add_argument("--no-fail-on-parity", action="store_true")
    args = p.parse_args()
    verify_two_subgraph_pipeline(
        args.validator, args.encoder, args.mil_head,
        encoder_arena_bytes=args.encoder_arena_bytes,
        head_arena_bytes=args.head_arena_bytes,
        max_lsb_diff=args.max_lsb_diff,
        fail_on_parity=(not args.no_fail_on_parity),
    )
