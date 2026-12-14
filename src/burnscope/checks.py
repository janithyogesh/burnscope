"""Decide whether an agent's answer to a task is a success.

Every check returns a `CheckResult` with a short reason, so a report can say *why* a
run failed ("missing: '30 days'"), not just that it did. A run that produced no answer
at all (it crashed or hit a limit) always fails.
"""

import importlib.util
import inspect
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from burnscope.tasks import ContainsCheck, ExactCheck, PythonCheck, Task, TaskFile


class CheckError(ValueError):
    """A check couldn't be loaded, for example a missing file or function."""


class CheckResult(BaseModel):
    """Whether an answer passed, and why."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    reason: str


CheckFunction = Callable[[str, Task], Any]
"""A Python check: takes the answer and the task, returns a bool, a (bool, reason)
tuple or a CheckResult."""


def check_answer(task_file: TaskFile, task: Task, answer: str | None) -> CheckResult:
    """Run the task's check on the agent's answer."""
    if answer is None or not answer.strip():
        return CheckResult(passed=False, reason="no answer")
    check = task.check
    if isinstance(check, ExactCheck):
        return _exact(check, answer)
    if isinstance(check, ContainsCheck):
        return _contains(check, answer)
    return _python(check, task_file.base_dir, task, answer)


def _exact(check: ExactCheck, answer: str) -> CheckResult:
    got, want = answer.strip(), check.exact.strip()
    if check.ignore_case:
        got, want = got.casefold(), want.casefold()
    if got == want:
        return CheckResult(passed=True, reason="exact match")
    return CheckResult(passed=False, reason=f"expected {check.exact!r}, got {_short(answer)!r}")


def _contains(check: ContainsCheck, answer: str) -> CheckResult:
    text = answer if check.case_sensitive else answer.casefold()
    missing = [
        phrase
        for phrase in check.contains
        if (phrase if check.case_sensitive else phrase.casefold()) not in text
    ]
    if not missing:
        return CheckResult(passed=True, reason="contains every phrase")
    return CheckResult(passed=False, reason="missing: " + ", ".join(repr(m) for m in missing))


def _python(check: PythonCheck, base_dir: Path, task: Task, answer: str) -> CheckResult:
    function = load_python_check(check, base_dir)
    try:
        result = function(answer, task)
    except Exception as error:
        return CheckResult(
            passed=False, reason=f"check {check.python} raised {type(error).__name__}: {error}"
        )
    if isinstance(result, CheckResult):
        return result
    if isinstance(result, bool):
        return CheckResult(passed=result, reason=f"{check.python} returned {result}")
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], bool)
        and isinstance(result[1], str)
    ):
        return CheckResult(passed=result[0], reason=result[1])
    return CheckResult(
        passed=False,
        reason=f"check {check.python} returned {result!r}; return True/False, "
        "a (bool, reason) tuple or a CheckResult",
    )


def load_python_check(check: PythonCheck, base_dir: Path) -> CheckFunction:
    """Import the check's function from its file (relative to `base_dir`)."""
    return _load(str((base_dir / check.file).resolve()), check.function)


@cache
def _load(file: str, name: str) -> CheckFunction:
    path = Path(file)
    if not path.is_file():
        raise CheckError(f"Check file not found: {path}")
    module_name = f"burnscope_checks_{abs(hash(file))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise CheckError(f"Can't import {path} as Python.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        raise CheckError(f"Importing {path} failed: {type(error).__name__}: {error}") from None
    function = getattr(module, name, None)
    if not callable(function):
        raise CheckError(f"{path} has no function {name!r}.")
    if len(inspect.signature(function).parameters) != 2:
        raise CheckError(f"{path}:{name} should take two arguments: (answer, task).")
    checked: CheckFunction = function
    return checked


def _short(text: str, limit: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
