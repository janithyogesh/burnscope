"""Run an agent on every task, several times, on several models.

Each (repeat, task, model) is one *run*. Runs for different providers go in parallel,
each provider with its own small concurrency limit, so a slow free tier (Groq's 8,000
tokens per minute) doesn't hold up a fast one. Inside a run, rate-limit retries are
handled by the provider client.

A run ends in one of four states:

- passed / failed: the agent answered and the task's check decided.
- error: the agent crashed or a call failed; the calls made so far are kept, because
  they still cost money.
- skipped: not started, because the spend cap was reached or the provider stopped
  answering (for example a daily limit).
"""

import asyncio
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, PositiveInt, model_validator

from burnscope.agent import Agent, AgentContext, ChatBackend
from burnscope.checks import CheckResult, check_answer
from burnscope.costs import run_cost
from burnscope.pricing import PricingTable
from burnscope.providers.openai_compat import ProviderCallError
from burnscope.recorder import RunRecording
from burnscope.tasks import Task, TaskFile

RunStatus = Literal["passed", "failed", "error", "skipped"]

DEFAULT_CONCURRENCY = {"groq": 1, "google": 2}


class Target(BaseModel):
    """A model to run on: a provider and its model ID."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    model: str

    @classmethod
    def parse(cls, text: str) -> Self:
        """Read 'provider/model', e.g. 'groq/openai/gpt-oss-20b'."""
        provider, _, model = text.partition("/")
        if not provider or not model:
            raise ValueError(
                f"{text!r} should be 'provider/model', e.g. 'google/gemini-3.1-flash-lite'."
            )
        return cls(provider=provider, model=model)

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class RunPlan(BaseModel):
    """What to run: models, repeats and limits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    targets: tuple[Target, ...] = Field(min_length=1)
    repeats: PositiveInt = 2
    max_cost_usd: float | None = Field(default=None, ge=0)
    """Stop starting new runs once runs so far would cost this much at list prices."""
    max_calls_per_run: PositiveInt = 20
    concurrency: dict[str, PositiveInt] = Field(default_factory=lambda: dict(DEFAULT_CONCURRENCY))

    @model_validator(mode="after")
    def _unique_targets(self) -> Self:
        if len(set(self.targets)) != len(self.targets):
            raise ValueError("The same model is listed more than once.")
        return self

    def run_count(self, task_file: TaskFile) -> int:
        """How many runs the plan makes."""
        return len(task_file.tasks) * self.repeats * len(self.targets)


class RunResult(BaseModel):
    """The outcome of one run, with every model call it made."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    task_id: str
    target: Target
    repeat: PositiveInt
    status: RunStatus
    answer: str | None = None
    check: CheckResult | None = None
    error: str | None = None
    started_at: AwareDatetime | None = None
    duration_s: float = 0.0
    cost_usd: float | None = None
    """Paid-tier list price of the run's calls; None if a model has no price."""
    recording: RunRecording = Field(default_factory=RunRecording)


def _utc_now() -> datetime:
    return datetime.now(UTC)


async def run_all(
    agent: Agent,
    task_file: TaskFile,
    plan: RunPlan,
    backends: Mapping[str, ChatBackend],
    pricing: PricingTable,
    *,
    on_result: Callable[[RunResult], None] | None = None,
    now: Callable[[], datetime] = _utc_now,
    perf_counter: Callable[[], float] = time.perf_counter,
) -> list[RunResult]:
    """Run the plan and return one result per run, in plan order.

    `backends` maps provider name to a client (e.g. `ChatClient`). `on_result` is
    called as each run finishes, for progress output.
    """
    missing = sorted({t.provider for t in plan.targets} - set(backends))
    if missing:
        raise ValueError(f"No client for provider(s): {', '.join(missing)}.")

    jobs = [
        (index, repeat, task, target)
        for index, (repeat, task, target) in enumerate(
            (repeat, task, target)
            for repeat in range(1, plan.repeats + 1)
            for task in task_file.tasks
            for target in plan.targets
        )
    ]
    results: dict[int, RunResult] = {}
    spent = 0.0
    stopped: dict[str, str] = {}  # provider -> why its remaining runs are skipped

    async def one(repeat: int, task: Task, target: Target) -> RunResult:
        nonlocal spent
        base = {
            "run_id": uuid.uuid4().hex[:12],
            "task_id": task.id,
            "target": target,
            "repeat": repeat,
        }
        if plan.max_cost_usd is not None and spent >= plan.max_cost_usd:
            reason = f"spend cap of ${plan.max_cost_usd:g} reached (${spent:.4f} so far)"
            return RunResult(**base, status="skipped", error=reason)
        if target.provider in stopped:
            return RunResult(**base, status="skipped", error=stopped[target.provider])

        ctx = AgentContext(
            backends[target.provider], target.model, max_calls=plan.max_calls_per_run
        )
        started_at, start = now(), perf_counter()
        answer: str | None = None
        check: CheckResult | None = None
        error: str | None = None
        try:
            answer = await agent(task.input, ctx)
        except ProviderCallError as failure:
            error = str(failure)
            if failure.status == 429:
                stopped[target.provider] = f"{target.provider} stopped answering: {failure}"
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        else:
            check = check_answer(task_file, task, answer)

        cost = run_cost(ctx.recording, pricing)
        spent += cost or 0.0
        if error is not None:
            status: RunStatus = "error"
        else:
            status = "passed" if check is not None and check.passed else "failed"
        return RunResult(
            **base,
            status=status,
            answer=answer,
            check=check,
            error=error,
            started_at=started_at,
            duration_s=max(0.0, perf_counter() - start),
            cost_usd=cost,
            recording=ctx.recording,
        )

    async def worker(queue: deque[tuple[int, int, Task, Target]]) -> None:
        while queue:
            index, repeat, task, target = queue.popleft()
            result = await one(repeat, task, target)
            results[index] = result
            if on_result is not None:
                on_result(result)

    queues: dict[str, deque[tuple[int, int, Task, Target]]] = {}
    for job in jobs:
        queues.setdefault(job[3].provider, deque()).append(job)
    await asyncio.gather(
        *(
            worker(queue)
            for provider, queue in queues.items()
            for _ in range(plan.concurrency.get(provider, 1))
        )
    )
    return [results[index] for index, *_ in jobs]
