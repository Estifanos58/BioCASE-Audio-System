"""Verify native Keras/TF BioCASENet (std 1x2 stem & 2x2 stem) QAT export & parity in pinned TFLM."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def _load_biocasenet_keras() -> Any:
    """Import biocasenet_keras.py directly without triggering biocase_v290/__init__ (pandas)."""
    import importlib.util

    mod_path = REPO_ROOT / "src" / "biocase_v290" / "biocasenet_keras.py"
    spec = importlib.util.spec_from_file_location("biocasenet_keras_standalone", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _verify_variant(validator: Path, name: str, stem_stride: tuple[int, int], td: Path) -> dict[str, Any]:
    import tensorflow as tf

    bcn = _load_biocasenet_keras()
    build_biocasenet_keras = bcn.build_biocasenet_keras
    estimate_biocasenet_macs_and_params = bcn.estimate_biocasenet_macs_and_params
    export_biocasenet_qat_to_int8_tflite = bcn.export_biocasenet_qat_to_int8_tflite

    tf.keras.utils.set_random_seed(20261231)
    rng = np.random.default_rng(20261231)
    shape = (128, 301, 3)

    qat = build_biocasenet_keras(
        input_shape=shape, stem_stride=stem_stride, width_mult=1.0, emb_dim=320,
        qat_mode=True, name_prefix=name,
    )
    # Run calibration forward passes in training mode to initialize EMA ranges
    for _ in range(4):
        x = rng.standard_normal((1, *shape)).astype(np.float32)
        _ = qat(x, training=True)

    rep = [rng.standard_normal((1, *shape)).astype(np.float32) for _ in range(8)]
    tfl_bytes, export_audit = export_biocasenet_qat_to_int8_tflite(
        qat, input_shape=shape, stem_stride=stem_stride, width_mult=1.0, emb_dim=320,
        name_prefix=name, representative_samples=rep,
    )
    m_path = td / f"{name}_int8.tflite"
    m_path.write_bytes(tfl_bytes)

    def _run_parity_with_resolver(resolver_type: Any, label: str) -> dict[str, Any]:
        interp = tf.lite.Interpreter(
            model_path=str(m_path),
            experimental_op_resolver_type=resolver_type,
        )
        interp.allocate_tensors()
        in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
        in_s, in_zp = float(in_d["quantization"][0]), int(in_d["quantization"][1])
        diffs_r = []
        arena_r = 0
        host_ms_r = 0.0
        mutated_r = False
        for i in range(4):
            x_f = rng.standard_normal((1, *shape)).astype(np.float32)
            x_q = np.clip(np.round(x_f / in_s) + in_zp, -128, 127).astype(np.int8)
            interp.set_tensor(in_d["index"], x_q)
            interp.invoke()
            tfl_q = interp.get_tensor(out_d["index"]).reshape(-1).astype(np.int32)

            in_bin = td / f"{name}_{label}_{i}.bin"
            in_bin.write_bytes(x_q.tobytes())
            proc = subprocess.run(
                [
                    str(validator), "--mode", "mobilenetv3", "--model", str(m_path),
                    "--input-bin", str(in_bin), "--arena-bytes", str(8 * 1024 * 1024),
                    "--benchmark-runs", str(2 if i == 0 else 1),
                ],
                capture_output=True, text=True, check=False,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
            res = json.loads(lines[-1]) if lines else {"status": "no_json"}
            if proc.returncode != 0 or res.get("status") != "ok":
                return {"resolver": label, "status": "tflm_failed", "rc": proc.returncode, "res": res, "parity_lte_1lsb": False}
            tflm_q = np.asarray(res["outputs_int8"], dtype=np.int32).reshape(-1)
            diffs_r.append(np.abs(tfl_q - tflm_q))
            arena_r = int(res["arena_used_bytes"])
            mutated_r = mutated_r or bool(res.get("input_mutated_by_invoke", False))
            if i == 0:
                host_ms_r = float(res["host_mean_latency_ms"])
        flat_r = np.concatenate(diffs_r, axis=0)
        max_r = int(flat_r.max())
        return {
            "resolver": label,
            "status": "ok",
            "arena_used_bytes": arena_r,
            "host_mean_latency_ms": round(host_ms_r, 2),
            "input_mutated_by_invoke": mutated_r,
            "max_abs_lsb": max_r,
            "elementwise_mean_lsb": round(float(flat_r.mean()), 4),
            "parity_lte_1lsb": bool(max_r <= 1),
        }

    builtin_no_del = _run_parity_with_resolver(
        tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        "BUILTIN_WITHOUT_DEFAULT_DELEGATES",
    )
    builtin_ref = None
    if hasattr(tf.lite.experimental.OpResolverType, "BUILTIN_REF"):
        builtin_ref = _run_parity_with_resolver(
            tf.lite.experimental.OpResolverType.BUILTIN_REF,
            "BUILTIN_REF",
        )

    all_gates_passed = bool(
        export_audit.get("contract_passed", False)
        and export_audit.get("float_tensor_count", 1) == 0
        and not export_audit.get("has_relu_0_to_1", True)
        and not export_audit.get("has_hard_swish", True)
        and not export_audit.get("has_mul", True)
        and export_audit.get("io_scales_survived", False)
        and export_audit.get("intermediate_scale_audit", {}).get("all_survived", False)
        and builtin_no_del.get("parity_lte_1lsb", False)
    )
    return {
        "variant": name,
        "status": "ok" if all_gates_passed else "gate_failed",
        "complexity": estimate_biocasenet_macs_and_params(input_shape=shape, stem_stride=stem_stride),
        "export": export_audit,
        "tflm_vs_builtin_no_delegates": builtin_no_del,
        "tflm_vs_builtin_ref": builtin_ref,
        "tflm_arena_used_bytes": builtin_no_del.get("arena_used_bytes"),
        "tflm_host_mean_latency_ms": builtin_no_del.get("host_mean_latency_ms"),
        "input_mutated_by_invoke": builtin_no_del.get("input_mutated_by_invoke"),
        "max_abs_lsb": builtin_no_del.get("max_abs_lsb"),
        "elementwise_mean_lsb": builtin_no_del.get("elementwise_mean_lsb"),
        "parity_lte_1lsb": builtin_no_del.get("parity_lte_1lsb", False),
        "all_gates_passed": all_gates_passed,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--validator", type=Path, required=True)
    p.add_argument("--allow-fail", action="store_true", help="Only for local diagnostics; CI must NOT pass this flag.")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        out = {
            "biocasenet_std_stem": _verify_variant(args.validator, "bcn_std", (1, 2), td_p),
            "biocasenet_2x2_stem": _verify_variant(args.validator, "bcn_2x2", (2, 2), td_p),
        }
    print(json.dumps(out, indent=2), flush=True)
    failed = [k for k, v in out.items() if not v.get("all_gates_passed", False)]
    if failed and not args.allow_fail:
        print(f"ERROR: Acceptance gates FAILED for: {failed}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
