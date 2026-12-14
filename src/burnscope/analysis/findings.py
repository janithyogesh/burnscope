"""What a waste detector reports, and the list of detectors.

A detector is a plain function: it takes the stored runs and the price list and returns
findings. Each finding says what was seen (evidence), how to fix it, and roughly how
much the analysed runs would have saved. Detectors are independent, so their savings
can overlap and are not added up.
"""

from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict, Field

from burnscope.pricing import PricingTable
from burnscope.runner import RunResult, Target


class Finding(BaseModel):
    """One kind of waste found in the runs of one model."""

    model_config = ConfigDict(frozen=True)

    detector: str
    """Short id of the detector, e.g. 'cache-miss'."""
    title: str
    target: Target
    evidence: tuple[str, ...]
    fix: str
    affected_runs: int
    total_runs: int
    estimated_saving_usd: float = Field(ge=0)
    """Over the analysed runs, at paid-tier list prices."""
    share_of_cost: float = Field(ge=0)
    """estimated_saving_usd as a share of these runs' total cost."""
    saving_note: str
    """How the saving was estimated, in one sentence."""
    example_run_ids: tuple[str, ...] = ()


Detector = Callable[[Sequence[RunResult], PricingTable], list[Finding]]


def detect_all(results: Sequence[RunResult], pricing: PricingTable) -> list[Finding]:
    """Run every detector; findings come back largest estimated saving first."""
    from burnscope.analysis.detectors import DETECTORS  # the detectors import this module

    findings = [finding for detector in DETECTORS for finding in detector(results, pricing)]
    return sorted(findings, key=lambda f: f.estimated_saving_usd, reverse=True)
