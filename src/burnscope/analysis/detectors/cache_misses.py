"""Detector: the prompt cache keeps missing because the start of the prompt changes.

Providers cache the *start* of a prompt. If something that changes on every call (a
timestamp, a request id) sits at the start, no two calls share a start and nothing is
cached, so the long fixed part (instructions, a handbook) is paid at full price again
and again.

The detector only reports when it can see that cause: consecutive calls in a run
whose prompts differ within their first few percent. A provider that never caches
anything (as Groq did in our measurements) is not reported, since the agent can't fix
that.

The saving assumes a share of each affected prompt would be served from cache. That
share is taken from calls of the same model that did get cache hits; without any, it
is assumed to be half, which is close to what burnscope measured on Gemini.
"""

import itertools
import json
import statistics
from collections.abc import Sequence

from burnscope.analysis.detectors._common import dollars, plural, runs_by_target, runs_cost, share
from burnscope.analysis.findings import Finding
from burnscope.models import TokenUsage
from burnscope.pricing import PricingTable
from burnscope.recorder import CallRecord
from burnscope.runner import RunResult

MIN_PROMPT_TOKENS = 1024
"""Shorter prompts are below most providers' minimum cacheable size."""
EARLY_CHANGE = 0.05
"""A change within the first 5% of the prompt counts as 'the start changes'."""
LOW_HIT_SHARE = 0.25
DEFAULT_CACHE_SHARE = 0.5

FIX = (
    "Move everything that changes between calls (dates, times, request ids, user "
    "details) to the end of the prompt, after the long fixed part, so every call starts "
    "with the same text. If the date is needed, give the day, not the second."
)


def _prompt_tokens(call: CallRecord) -> int:
    return call.usage.uncached_input + call.usage.cached_input


def _text(call: CallRecord) -> str:
    return json.dumps(call.request_messages, sort_keys=True, ensure_ascii=False)


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _start(call: CallRecord, chars: int) -> str:
    """The first characters of the call's first message, for evidence."""
    content = call.request_messages[0].get("content", "") if call.request_messages else ""
    text = " ".join(str(content).split())
    return text[:chars] + ("…" if len(text) > chars else "")


def _as_if_cached(call: CallRecord, cache_share: float) -> CallRecord:
    prompt = _prompt_tokens(call)
    cached = max(call.usage.cached_input, round(prompt * cache_share))
    usage = call.usage.model_copy(
        update={"cached_input": cached, "uncached_input": prompt - cached}
    )
    return call.model_copy(update={"usage": TokenUsage.model_validate(usage.model_dump())})


def detect_cache_misses(results: Sequence[RunResult], pricing: PricingTable) -> list[Finding]:
    """Find models whose prompt cache misses because each prompt starts differently."""
    findings = []
    for target, runs in runs_by_target(results):
        long_calls = [
            c for r in runs for c in r.recording.calls if _prompt_tokens(c) >= MIN_PROMPT_TOKENS
        ]
        prompt = sum(_prompt_tokens(c) for c in long_calls)
        cached = sum(c.usage.cached_input for c in long_calls)
        hit_share = share(cached, prompt)
        if not long_calls or hit_share >= LOW_HIT_SHARE:
            continue

        pairs = 0
        changed: list[tuple[CallRecord, CallRecord, int]] = []
        affected_runs = []
        for run in runs:
            calls = [c for c in run.recording.calls if _prompt_tokens(c) >= MIN_PROMPT_TOKENS]
            run_changed = False
            for before, after in itertools.pairwise(calls):
                pairs += 1
                a, b = _text(before), _text(after)
                at = _common_prefix(a, b)
                if at < EARLY_CHANGE * min(len(a), len(b)):
                    changed.append((before, after, at))
                    run_changed = True
            if run_changed:
                affected_runs.append(run)
        if not pairs or len(changed) < pairs / 2:
            continue  # the start mostly stays the same: the misses have another cause

        hits = [
            c.usage.cached_input / _prompt_tokens(c)
            for r in results
            if r.target == target
            for c in r.recording.calls
            if c.usage.cached_input and _prompt_tokens(c) >= MIN_PROMPT_TOKENS
        ]
        cache_share = statistics.median(hits) if hits else DEFAULT_CACHE_SHARE
        saving = sum(
            dollars(after, pricing) - dollars(_as_if_cached(after, cache_share), pricing)
            for _, after, _ in changed
        )
        before, after, _ = changed[0]
        total = runs_cost(runs)
        source = (
            f"the median among this model's {plural(len(hits), 'call')} that did get cache hits"
            if hits
            else "an assumption: no cache hits were seen for this model"
        )
        findings.append(
            Finding(
                detector="cache-miss",
                title="Prompt cache misses: the start of the prompt changes on every call",
                target=target,
                evidence=(
                    f"Only {hit_share:.0%} of prompt tokens were served from cache "
                    f"({cached:,} of {prompt:,}) in calls of {MIN_PROMPT_TOKENS:,}+ tokens.",
                    f"In {len(changed)} of {pairs} pairs of consecutive calls, the prompt "
                    f"changed within its first {EARLY_CHANGE:.0%}.",
                    f'One call started: "{_start(before, 60)}"',
                    f'The next call started: "{_start(after, 60)}"',
                ),
                fix=FIX,
                affected_runs=len(affected_runs),
                total_runs=len(runs),
                estimated_saving_usd=max(0.0, saving),
                share_of_cost=share(max(0.0, saving), total),
                saving_note=(
                    f"Each affected call is priced as if {cache_share:.0%} of its prompt had "
                    f"been cached ({source}). The first call of each run is not counted."
                ),
                example_run_ids=tuple(r.run_id for r in affected_runs[:5]),
            )
        )
    return findings
