"""Kaggle-native entry point for BioCASE v2.1.0 Phase 4 execution, preflight, and safe resume."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from audit_v210_phase4_readiness import MANIFEST, digest
from run_v210_phase4 import check_runtime_authorization, execute, preflight_only

DEFAULT_KAGGLE_INPUT = Path("/kaggle/input")
DEFAULT_KAGGLE_PREFLIGHT_OUTPUT = Path("/kaggle/working/biocase_v210_phase4_preflight")
DEFAULT_KAGGLE_OUTPUT = Path("/kaggle/working/biocase_v210_phase4_run")


def discover_kaggle_release(input_root: Path = DEFAULT_KAGGLE_INPUT, *, expected_manifest_sha256: str = MANIFEST) -> Path:
    """Locate the single attached BioCASE Dataset v1 release under /kaggle/input/."""
    input_root = input_root.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Kaggle input directory does not exist: {input_root}")
    candidates: list[Path] = []
    for manifest_path in sorted(input_root.rglob("release/release_manifest.json")):
        if not manifest_path.is_file():
            continue
        release_root = manifest_path.parents[1]
        if release_root in candidates:
            continue
        actual_sha = digest(manifest_path)
        if actual_sha != expected_manifest_sha256:
            raise ValueError(
                f"Found release_manifest.json with unexpected SHA-256 at {manifest_path}: "
                f"expected={expected_manifest_sha256}, actual={actual_sha}."
            )
        candidates.append(release_root)
    if not candidates:
        raise FileNotFoundError(
            f"No BioCASE release matching manifest SHA-256 {expected_manifest_sha256} found under {input_root}."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Ambiguous dataset mount: found {len(candidates)} matching releases under {input_root}: "
            f"{[str(c) for c in candidates]}."
        )
    return candidates[0]


def discover_kaggle_checkpoint_root(input_root: Path = DEFAULT_KAGGLE_INPUT) -> Path | None:
    """Locate an attached private checkpoint dataset containing execution_provenance.json."""
    input_root = input_root.resolve()
    if not input_root.is_dir():
        return None
    matches = sorted(p.parent for p in input_root.rglob("execution_provenance.json") if p.is_file())
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous checkpoint mount: found {len(matches)} execution_provenance.json files under {input_root}: "
            f"{[str(m) for m in matches]}."
        )
    return matches[0] if matches else None


def resolve_output_dir(output_dir: Path | None, release_root: Path, *, input_root: Path = DEFAULT_KAGGLE_INPUT) -> Path:
    """Ensure outputs are always written outside read-only input directories and release root."""
    target = (output_dir if output_dir is not None else DEFAULT_KAGGLE_OUTPUT).resolve()
    resolved_input = input_root.resolve()
    resolved_release = release_root.resolve()
    if target == resolved_release or resolved_release in target.parents:
        raise ValueError(f"Output directory must be outside release root: {target}")
    if target == resolved_input or resolved_input in target.parents:
        raise ValueError(f"Output directory must be outside read-only Kaggle input root: {target}")
    return target


def validate_distinct_directories(preflight_dir: Path, run_dir: Path) -> None:
    """Ensure preflight output and training run output directories do not collide."""
    p_res, r_res = preflight_dir.resolve(), run_dir.resolve()
    if p_res == r_res or p_res in r_res.parents or r_res in p_res.parents:
        raise ValueError(
            f"Preflight directory ({p_res}) and training run directory ({r_res}) must be separate and non-overlapping."
        )


def export_checkpoint_bundle(run_dir: Path, archive_path: Path) -> Path:
    """Package provenance, Phase 1.5, and checkpoint files for cross-session Kaggle resume."""
    run_dir = run_dir.resolve()
    staging = archive_path.parent / f".{archive_path.stem}_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        copied = False
        for rel in ("execution_provenance.json", "phase_1_5", "phase_4"):
            src = run_dir / rel
            if not src.exists():
                continue
            dst = staging / rel
            if src.is_dir():
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            copied = True
        if not copied:
            raise ValueError(f"No provenance or checkpoint artifacts found to export in {run_dir}")
        base_name = str(archive_path.with_suffix(""))
        if base_name.endswith(".tar"):
            base_name = base_name[:-4]
        created = Path(shutil.make_archive(base_name, "gztar", root_dir=staging))
        return created
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="BioCASE v2.1.0 Phase 4 Kaggle runner")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_KAGGLE_INPUT)
    parser.add_argument("--release-root", type=Path, default=None, help="Override auto-discovery under /kaggle/input.")
    parser.add_argument("--preflight-dir", type=Path, default=DEFAULT_KAGGLE_PREFLIGHT_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_KAGGLE_OUTPUT)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--eval-window-chunk-size", type=int, default=64)
    parser.add_argument(
        "--time-budget-seconds",
        type=float,
        default=8 * 3600,
        help="Controlled epoch-boundary pause budget (seconds) before Kaggle session limit.",
    )
    parser.add_argument("--export-archive", type=Path, default=None, help="Export resumable checkpoint tar.gz after run.")
    args = parser.parse_args(argv)

    if args.preflight_only and args.execute:
        parser.error("Pass either --preflight-only or --execute, not both.")
    if not args.preflight_only and not args.execute:
        parser.error("Specify --preflight-only or --execute. No training was started.")
    if not args.source_commit:
        parser.error("--source-commit <40-char-sha> is required for authorized Kaggle preflight and execution.")

    # Fail closed on non-Kaggle or unauthorized runtimes BEFORE any dataset discovery or audio access.
    check_runtime_authorization()

    validate_distinct_directories(args.preflight_dir, args.output_dir)

    release_root = (
        args.release_root.resolve()
        if args.release_root is not None
        else discover_kaggle_release(args.input_root)
    )
    preflight_dir = resolve_output_dir(args.preflight_dir, release_root, input_root=args.input_root)
    output_dir = resolve_output_dir(args.output_dir, release_root, input_root=args.input_root)
    resume_from = args.resume_from
    if args.resume and resume_from is None and args.input_root.is_dir():
        discovered = discover_kaggle_checkpoint_root(args.input_root)
        if discovered is not None:
            resume_from = discovered

    if args.preflight_only:
        summary: dict[str, Any] = preflight_only(
            release_root,
            preflight_dir,
            args.source_commit,
            resume_from=resume_from,
            verify_audio=True,
            require_origin_main=True,
        )
        print(json.dumps(summary, indent=2))
        if not summary["resource_check_passed"]:
            raise SystemExit(2)
        return

    from biocase_training.training.mil_runner import TrainingPausedForTimeBudget

    def _safe_export(status: str, detail: dict[str, Any] | None = None) -> None:
        status_payload = {"status": status, **(detail or {})}
        if output_dir.is_dir():
            (output_dir / "run_status.json").write_text(json.dumps(status_payload, indent=2) + "\n", encoding="utf8")
        if args.export_archive is not None and output_dir.is_dir():
            try:
                exported = export_checkpoint_bundle(output_dir, args.export_archive)
                print(f"Exported checkpoint bundle ({status}): {exported}", flush=True)
            except Exception as exp_exc:
                print(f"Warning: failed to export checkpoint bundle ({status}): {exp_exc}", flush=True)

    try:
        execute(
            release_root,
            output_dir,
            args.source_commit,
            resume=args.resume,
            resume_from=resume_from,
            eval_window_chunk_size=args.eval_window_chunk_size,
            time_budget_seconds=args.time_budget_seconds,
        )
    except TrainingPausedForTimeBudget as pause:
        _safe_export(
            "paused_time_budget",
            {"fold": pause.fold, "epoch": pause.epoch, "seed": pause.seed, "message": str(pause)},
        )
        print(f"PAUSED_FOR_TIME_BUDGET: {pause}", flush=True)
        return
    except Exception as exc:
        _safe_export("failed_with_recovery_export", {"error_type": type(exc).__name__, "error": str(exc)})
        raise
    _safe_export("completed")


if __name__ == "__main__":
    main()
