"""Command-line interface for BioCASE Dataset v1 Preparation Pipeline (Stages 0-3)."""

from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import click
import psutil

from biocase_pipeline.config import compute_config_hash, load_config
from biocase_pipeline.stages.stage0 import run_stage0, validate_roots
from biocase_pipeline.stages.stage1 import run_stage1
from biocase_pipeline.stages.stage2 import run_stage2
from biocase_pipeline.stages.stage3 import run_stage3
from biocase_pipeline.stages.stage4 import run_stage4
from biocase_pipeline.stages.stage5a import run_stage5a
from biocase_pipeline.stages.stage5b import run_stage5b
from biocase_pipeline.stages.stage6 import run_stage6
from biocase_pipeline.stages.stage7 import run_stage7
from biocase_pipeline.stages.stage8 import run_stage8
from biocase_pipeline.stages.stage9 import run_stage9
from biocase_pipeline.stages.stage10 import run_stage10
from biocase_pipeline.stages.stage11 import run_stage11
from biocase_pipeline.stages.stage12 import run_stage12
from biocase_pipeline.stages.stage13 import run_stage13
from biocase_pipeline.stages.provisional import run_provisional_research

PREFREEZE_STAGES = ("0", "1", "2", "3", "4", "5a")
POSTFREEZE_STAGES = ("6", "7", "5b", "8", "9", "10", "11", "12", "13")
IMPLEMENTED_STAGES = (*PREFREEZE_STAGES, *POSTFREEZE_STAGES)


def _configure_logging(log_file: Path | None) -> None:
    root_logger = logging.getLogger("biocase_pipeline")
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root_logger.addHandler(sh)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root_logger.addHandler(fh)


@click.group()
def main() -> None:
    """BioCASE Dataset Preparation Pipeline CLI."""


@main.command("run")
@click.option(
    "--profile",
    type=click.Choice(["local", "kaggle-evidence", "provisional-research"]),
    default="local",
    show_default=True,
)
@click.option("--config", "config_path", type=click.Path(path_type=Path), required=True)
@click.option(
    "--stage",
    "stage_key",
    type=str,
    default=None,
    help="Run a specific stage (0, 1, 2, 3, 4, 5a, 6, 7, 5b, 8, 9, 10, 11, 12, or 13). Omit to run pipeline pass.",
)
@click.option(
    "--pass",
    "pass_name",
    type=click.Choice(["stages_0_3", "prefreeze", "all"]),
    default=None,
    help="Run a stage group when --stage is omitted (defaults to prefreeze unless config_status is owner_approved).",
)
@click.option("--dry-run", is_flag=True, default=False, help="Validate and plan without writing outputs.")
@click.option("--resume", is_flag=True, default=False, help="Resume from completed stages/batches.")
@click.option("--verify-only", is_flag=True, default=False, help="Verify existing stage outputs and schemas.")
@click.option("--batch-size", type=click.IntRange(min=1), default=250, show_default=True, help="Stage 2 batch size (must be >= 1).")
@click.option("--workers", type=click.IntRange(min=1), default=4, show_default=True, help="Parallel FFmpeg workers (must be >= 1).")
def run_cmd(
    profile: str,
    config_path: Path,
    stage_key: str | None,
    pass_name: str | None,
    dry_run: bool,
    resume: bool,
    verify_only: bool,
    batch_size: int,
    workers: int,
) -> None:
    """Execute BioCASE Dataset Preparation Stages 0-13."""
    cfg, raw_cfg = load_config(config_path)

    if profile == "kaggle-evidence":
        if stage_key is not None and stage_key != "5b":
            raise click.UsageError("Profile 'kaggle-evidence' may only execute Stage '5b' against frozen manifests.")
        stages_to_run = ["5b"]
    elif profile == "provisional-research":
        if pass_name == "all":
            raise click.UsageError(
                "Profile 'provisional-research' must never execute formal post-freeze Stages 6-13 (--pass all)."
            )
        if stage_key is not None:
            if stage_key not in (*PREFREEZE_STAGES, "provisional"):
                raise click.UsageError(
                    "Profile 'provisional-research' may only run pre-freeze stages (0-5a) or 'provisional'."
                )
            stages_to_run = [stage_key]
        elif pass_name == "stages_0_3":
            stages_to_run = ["0", "1", "2", "3"]
        else:
            stages_to_run = [*PREFREEZE_STAGES, "provisional"]
    elif stage_key is not None:
        if stage_key == "provisional":
            stages_to_run = ["provisional"]
        elif stage_key == "5":
            raise click.UsageError("Stage '5' is ambiguous/invalid; use '5a' or '5b'.")
        elif stage_key not in IMPLEMENTED_STAGES:
            raise click.UsageError(
                f"Stage '{stage_key}' is not implemented (valid stages: {', '.join(IMPLEMENTED_STAGES)})."
            )
        else:
            stages_to_run = [stage_key]
    elif pass_name == "stages_0_3":
        stages_to_run = ["0", "1", "2", "3"]
    elif pass_name == "prefreeze":
        stages_to_run = list(PREFREEZE_STAGES)
    elif pass_name == "all":
        stages_to_run = list(IMPLEMENTED_STAGES)
    elif cfg.config_status == "owner_approved":
        stages_to_run = list(IMPLEMENTED_STAGES)
    else:
        stages_to_run = list(PREFREEZE_STAGES)

    # Validate root/output paths BEFORE creating any log directories on disk.
    _, out_root = validate_roots(cfg)
    config_hash = compute_config_hash(raw_cfg)

    log_file = None if (dry_run or verify_only) else (out_root / "logs/pipeline.log")
    _configure_logging(log_file)

    logger = logging.getLogger("biocase_pipeline.cli")
    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    t0 = time.perf_counter()
    proc = psutil.Process()

    logger.info(
        "Starting run_id=%s profile=%s stages=%s config_status=%s dry_run=%s resume=%s verify_only=%s",
        run_id,
        profile,
        stages_to_run,
        cfg.config_status,
        dry_run,
        resume,
        verify_only,
    )
    if stage_key is None and pass_name is None and cfg.config_status != "owner_approved":
        logger.warning(
            "Running Pass A1 pre-freeze stages only (%s) because config_status=%r != 'owner_approved'.",
            PREFREEZE_STAGES,
            cfg.config_status,
        )

    total_stages = len(stages_to_run)
    for st_pos, st in enumerate(stages_to_run, start=1):
        st_t0 = time.perf_counter()
        logger.info("Stage %s [%d/%d] starting...", st, st_pos, total_stages)
        if st == "0":
            res = run_stage0(cfg, raw_cfg, run_id=run_id, dry_run=dry_run, resume=resume, verify_only=verify_only)
        elif st == "1":
            res = run_stage1(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "2":
            res = run_stage2(
                cfg,
                run_id=run_id,
                config_hash=config_hash,
                dry_run=dry_run,
                resume=resume,
                verify_only=verify_only,
                batch_size=batch_size,
                max_workers=workers,
            )
        elif st == "3":
            res = run_stage3(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "4":
            res = run_stage4(
                cfg,
                run_id=run_id,
                config_hash=config_hash,
                dry_run=dry_run,
                resume=resume,
                verify_only=verify_only,
                max_workers=workers,
            )
        elif st == "5a":
            res = run_stage5a(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "provisional":
            res = run_provisional_research(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "6":
            res = run_stage6(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "7":
            res = run_stage7(
                cfg,
                run_id=run_id,
                config_hash=config_hash,
                dry_run=dry_run,
                resume=resume,
                verify_only=verify_only,
                max_workers=workers,
            )
        elif st == "5b":
            res = run_stage5b(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "8":
            res = run_stage8(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "9":
            res = run_stage9(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "10":
            res = run_stage10(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "11":
            res = run_stage11(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "12":
            res = run_stage12(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        elif st == "13":
            res = run_stage13(
                cfg, run_id=run_id, config_hash=config_hash, dry_run=dry_run, resume=resume, verify_only=verify_only
            )
        else:
            raise AssertionError(f"Unexpected stage {st}")

        elapsed = time.perf_counter() - st_t0
        rss_mb = proc.memory_info().rss / (1024**2)
        logger.info("Stage %s finished in %.2fs (RSS=%.1f MB): %s", st, elapsed, rss_mb, res)

    total_elapsed = time.perf_counter() - t0
    logger.info("Pipeline run_id=%s completed in %.2fs.", run_id, total_elapsed)


if __name__ == "__main__":
    main()
