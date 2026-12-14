"""Task files: the sample tasks an agent is run on, and how to check each answer.

A task file is YAML:

    name: support-bot
    tasks:
      - id: return-window
        input: How many days do I have to return a book?
        check:
          contains: ["30 days"]
      - id: order-status
        input: Where is order 1042?
        check:
          python: checks.py:order_1042_ok

Check types (one per task):

- `exact: "42"`: the whole answer, ignoring surrounding spaces, must equal the text.
  Add `ignore_case: true` to ignore upper/lower case.
- `contains: [...]`: every phrase must appear in the answer (case is ignored unless
  `case_sensitive: true`).
- `python: file.py:function`: your own function decides. The file path is relative to
  the task file. It is Python code that runs on your machine, so only use task files
  you trust.
"""

from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

NonEmpty = Annotated[str, StringConstraints(min_length=1)]


class TaskFileError(ValueError):
    """A task file is missing, not valid YAML, or not in the expected format."""


class ExactCheck(BaseModel):
    """The answer must equal `exact`, ignoring spaces around it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    exact: str
    ignore_case: bool = False


class ContainsCheck(BaseModel):
    """Every phrase in `contains` must appear in the answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    contains: tuple[NonEmpty, ...] = Field(min_length=1)
    case_sensitive: bool = False


class PythonCheck(BaseModel):
    """A function `file.py:function`, relative to the task file, decides."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    python: Annotated[str, StringConstraints(pattern=r"^[^:]+\.py:[A-Za-z_][A-Za-z0-9_]*$")]

    @property
    def file(self) -> str:
        """The Python file, relative to the task file."""
        return self.python.rsplit(":", 1)[0]

    @property
    def function(self) -> str:
        """The function's name."""
        return self.python.rsplit(":", 1)[1]


Check = ExactCheck | ContainsCheck | PythonCheck
CHECK_KINDS = ("exact", "contains", "python")


class Task(BaseModel):
    """One sample task: the input the agent gets and how to check its answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
    input: NonEmpty
    check: Check
    notes: str | None = None

    @field_validator("check", mode="before")
    @classmethod
    def _one_check_type(cls, value: Any) -> Any:
        if isinstance(value, dict):
            kinds = [k for k in CHECK_KINDS if k in value]
            if len(kinds) != 1:
                raise ValueError(
                    f"a check needs exactly one of {', '.join(CHECK_KINDS)}; got "
                    f"{', '.join(map(str, value)) or 'nothing'}"
                )
        return value


class TaskFile(BaseModel):
    """A named set of tasks. `base_dir` is the folder of the file it was loaded from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: NonEmpty
    description: str | None = None
    tasks: tuple[Task, ...] = Field(min_length=1)
    base_dir: Path = Path(".")

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        seen: set[str] = set()
        for task in self.tasks:
            if task.id in seen:
                raise ValueError(f"Task id {task.id!r} is used more than once.")
            seen.add(task.id)
        return self

    def task(self, task_id: str) -> Task:
        """Look up a task by id."""
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(f"No task {task_id!r} in {self.name!r}.")


def load_tasks(path: Path) -> TaskFile:
    """Read and validate a task file, including that every Python check can be found.

    Raises TaskFileError with the file name and the problem.
    """
    from burnscope.checks import CheckError, load_python_check  # avoid an import cycle

    try:
        raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise TaskFileError(f"Task file not found: {path}") from None
    except yaml.YAMLError as error:
        raise TaskFileError(f"Task file {path} is not valid YAML:\n{error}") from None
    if not isinstance(raw, dict):
        raise TaskFileError(f"Task file {path} should hold 'name' and 'tasks' at the top.")
    try:
        task_file = TaskFile.model_validate({**raw, "base_dir": path.resolve().parent})
    except ValidationError as error:
        raise TaskFileError(f"Task file {path} has problems:\n{error}") from None

    for task in task_file.tasks:
        if isinstance(task.check, PythonCheck):
            try:
                load_python_check(task.check, task_file.base_dir)
            except CheckError as error:
                raise TaskFileError(f"Task {task.id!r} in {path}: {error}") from None
    return task_file
