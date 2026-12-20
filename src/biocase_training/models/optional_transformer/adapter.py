"""Track D: Optional Bird-MAE / BEATs transformer family (deferred & gated per Section 6.5)."""

from __future__ import annotations

from dataclasses import dataclass

from biocase_training.models.interfaces import ModelContractError


@dataclass(frozen=True)
class OptionalTransformerGate:
    """Explicit prerequisite checklist before running Bird-MAE or BEATs benchmarks."""

    baseline_complete: bool = False
    birdnet_benchmark_complete: bool = False
    perch_benchmark_complete: bool = False
    checkpoint_license_verified: bool = False
    exposure_documented: bool = False
    coverage_quantified: bool = False
    distinct_research_question: str | None = None

    def check(self) -> None:
        blockers: list[str] = []
        if not self.baseline_complete:
            blockers.append("baseline_complete is false")
        if not self.birdnet_benchmark_complete:
            blockers.append("birdnet_benchmark_complete is false")
        if not self.perch_benchmark_complete:
            blockers.append("perch_benchmark_complete is false")
        if not self.checkpoint_license_verified:
            blockers.append("checkpoint_license_verified is false")
        if not self.exposure_documented:
            blockers.append("exposure_documented is false (note: Bird-MAE/BirdSet overlaps Xeno-canto)")
        if not self.coverage_quantified:
            blockers.append("coverage_quantified is false")
        if not self.distinct_research_question:
            blockers.append("distinct_research_question is unset")
        if blockers:
            raise ModelContractError("Track D optional transformer gate blocked: " + "; ".join(blockers))
