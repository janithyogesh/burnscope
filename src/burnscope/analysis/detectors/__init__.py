"""Waste detectors. Each is a function (runs, pricing) -> list[Finding].

To add a detector, write a module with one such function and add it to DETECTORS.
"""

from burnscope.analysis.detectors.cache_misses import detect_cache_misses
from burnscope.analysis.detectors.output_limit import detect_output_limit_hits
from burnscope.analysis.detectors.repeated_tool_calls import detect_repeated_tool_calls
from burnscope.analysis.findings import Detector

DETECTORS: tuple[Detector, ...] = (
    detect_cache_misses,
    detect_repeated_tool_calls,
    detect_output_limit_hits,
)

__all__ = [
    "DETECTORS",
    "detect_cache_misses",
    "detect_output_limit_hits",
    "detect_repeated_tool_calls",
]
