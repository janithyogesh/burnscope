"""Detector: the same tool called with the same arguments more than once in a run.

Usually the agent forgot a result it already had (for example it trims the
conversation), so the model asks again. The saving counted is the cost of the model
calls whose tool requests were *all* repeats: those calls produced nothing new.
"""

import json
from collections import Counter
from collections.abc import Sequence

from burnscope.analysis.detectors._common import dollars, plural, runs_by_target, runs_cost, share
from burnscope.analysis.findings import Finding
from burnscope.pricing import PricingTable
from burnscope.runner import RunResult

FIX = (
    "Send the whole conversation, including earlier tool calls and their results, in "
    "every request, or keep a cache of tool results keyed by (tool, arguments) and "
    "return the saved result instead of running the tool again."
)


def _normalise(arguments: str) -> str:
    """Arguments as canonical JSON, so {"a":1} and { "a": 1 } count as the same call."""
    try:
        return json.dumps(json.loads(arguments), sort_keys=True)
    except json.JSONDecodeError:
        return arguments.strip()


def detect_repeated_tool_calls(
    results: Sequence[RunResult], pricing: PricingTable
) -> list[Finding]:
    """Find runs that repeat identical tool calls."""
    findings = []
    for target, runs in runs_by_target(results):
        affected: list[tuple[RunResult, Counter[tuple[str, str]]]] = []
        wasted_calls = 0
        saving = 0.0
        for run in runs:
            seen: Counter[tuple[str, str]] = Counter()
            for call in run.recording.calls:
                keys = [(t.name, _normalise(t.arguments)) for t in call.tool_calls]
                if keys and all(key in seen for key in keys):
                    wasted_calls += 1
                    saving += dollars(call, pricing)
                seen.update(keys)
            repeats = Counter({k: n for k, n in seen.items() if n > 1})
            if repeats:
                affected.append((run, repeats))
        if not affected:
            continue

        worst_run, worst = max(affected, key=lambda item: max(item[1].values()))
        (name, args), times = worst.most_common(1)[0]
        total = runs_cost(runs)
        findings.append(
            Finding(
                detector="repeated-tool-call",
                title="The same tool call is repeated within a run",
                target=target,
                evidence=(
                    f"{plural(len(affected), 'run')} of {len(runs)} called a tool again "
                    "with exactly the same arguments.",
                    f"Worst case: {name}({args}) was called {times} times in run "
                    f"{worst_run.run_id} ({worst_run.task_id}).",
                    f"{plural(wasted_calls, 'model call')} only asked for results the agent "
                    "had already been given.",
                ),
                fix=FIX,
                affected_runs=len(affected),
                total_runs=len(runs),
                estimated_saving_usd=saving,
                share_of_cost=share(saving, total),
                saving_note="The cost of the model calls whose tool requests were all repeats.",
                example_run_ids=tuple(run.run_id for run, _ in affected[:5]),
            )
        )
    return findings
