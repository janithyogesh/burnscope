"""Tests for task files and answer checks."""

from pathlib import Path

import pytest

from burnscope.checks import CheckResult, check_answer
from burnscope.tasks import TaskFile, TaskFileError, load_tasks

CHECKS_PY = """\
from burnscope.checks import CheckResult

def says_yes(answer, task):
    return "yes" in answer.lower()

def with_reason(answer, task):
    return ("1042" in answer, "order number " + ("found" if "1042" in answer else "missing"))

def full_result(answer, task):
    return CheckResult(passed=True, reason=f"fine for {task.id}")

def broken(answer, task):
    raise RuntimeError("bug in check")

def bad_return(answer, task):
    return "maybe"

def one_argument(answer):
    return True
"""


def write(tmp_path: Path, yaml_text: str, checks: str | None = CHECKS_PY) -> Path:
    if checks is not None:
        (tmp_path / "checks.py").write_text(checks, encoding="utf-8")
    path = tmp_path / "tasks.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return path


def one_task(tmp_path: Path, check: str) -> TaskFile:
    return load_tasks(
        write(tmp_path, f"name: demo\ntasks:\n  - id: t1\n    input: hi\n    check: {check}\n")
    )


def run(task_file: TaskFile, answer: str | None) -> CheckResult:
    return check_answer(task_file, task_file.tasks[0], answer)


# --- loading ----------------------------------------------------------------------


def test_a_task_file_loads_with_all_three_check_types(tmp_path: Path) -> None:
    task_file = load_tasks(
        write(
            tmp_path,
            """\
name: support-bot
description: bookshop help desk
tasks:
  - id: sum
    input: What is 40 + 2?
    check: {exact: "42"}
  - id: return-window
    input: How long do I have to return a book?
    check: {contains: ["30 days"]}
  - id: order
    input: Where is order 1042?
    check: {python: "checks.py:with_reason"}
""",
        )
    )

    assert [t.id for t in task_file.tasks] == ["sum", "return-window", "order"]
    assert task_file.base_dir == tmp_path.resolve()
    assert task_file.task("order").input == "Where is order 1042?"


@pytest.mark.parametrize(
    ("yaml_text", "message"),
    [
        ("name: x\ntasks: []\n", "at least 1"),
        ("tasks:\n  - {id: a, input: hi, check: {exact: x}}\n", "name"),
        (
            "name: x\ntasks:\n  - {id: a, input: hi, check: {exact: x}}\n"
            "  - {id: a, input: yo, check: {exact: y}}\n",
            "'a' is used more than once",
        ),
        ("name: x\ntasks:\n  - {id: a, input: hi, check: {judge: x}}\n", "exactly one of"),
        (
            "name: x\ntasks:\n  - {id: a, input: hi, check: {exact: x, contains: [y]}}\n",
            "exactly one of",
        ),
        ("name: x\ntasks:\n  - {id: a, input: hi, check: {contains: []}}\n", "at least 1"),
        ("name: x\ntasks:\n  - {id: a, input: '', check: {exact: x}}\n", "at least 1"),
        ("name: x\ntasks:\n  - {id: 'a b', input: hi, check: {exact: x}}\n", "pattern"),
        ("name: x\ntasks:\n  - {id: a, input: hi, check: {python: nofunc}}\n", "pattern"),
        ("- just a list\n", "should hold 'name' and 'tasks'"),
        ("name: [unclosed\n", "not valid YAML"),
    ],
)
def test_bad_task_files_explain_the_problem(tmp_path: Path, yaml_text: str, message: str) -> None:
    with pytest.raises(TaskFileError, match=message):
        load_tasks(write(tmp_path, yaml_text))


def test_a_missing_task_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(TaskFileError, match="Task file not found"):
        load_tasks(tmp_path / "nope.yaml")


@pytest.mark.parametrize(
    ("check", "checks_py", "message"),
    [
        ('{python: "missing.py:f"}', CHECKS_PY, "Check file not found"),
        ('{python: "checks.py:nope"}', CHECKS_PY, "has no function 'nope'"),
        ('{python: "checks.py:one_argument"}', CHECKS_PY, r"two arguments: \(answer, task\)"),
        ('{python: "checks.py:f"}', "import nonexistent_module_xyz\n", "Importing .* failed"),
    ],
)
def test_python_checks_are_found_when_the_file_loads(
    tmp_path: Path, check: str, checks_py: str, message: str
) -> None:
    path = write(
        tmp_path, f"name: x\ntasks:\n  - id: t1\n    input: hi\n    check: {check}\n", checks_py
    )

    with pytest.raises(TaskFileError, match=f"Task 't1' .*{message}"):
        load_tasks(path)


# --- checking answers -------------------------------------------------------------


@pytest.mark.parametrize("answer", [None, "", "   \n"])
def test_no_answer_always_fails(tmp_path: Path, answer: str | None) -> None:
    assert run(one_task(tmp_path, '{contains: ["x"]}'), answer) == CheckResult(
        passed=False, reason="no answer"
    )


def test_exact_ignores_surrounding_spaces_but_not_case_by_default(tmp_path: Path) -> None:
    task_file = one_task(tmp_path, '{exact: "Yes"}')

    assert run(task_file, "  Yes\n").passed
    result = run(task_file, "yes")
    assert not result.passed and result.reason == "expected 'Yes', got 'yes'"


def test_exact_can_ignore_case(tmp_path: Path) -> None:
    assert run(one_task(tmp_path, '{exact: "Yes", ignore_case: true}'), "YES").passed


def test_contains_lists_the_missing_phrases(tmp_path: Path) -> None:
    task_file = one_task(tmp_path, '{contains: ["30 days", "receipt", "Refund"]}')

    assert run(task_file, "Within 30 days, with a receipt. refund to card.").passed
    result = run(task_file, "Within 30 days.")
    assert result == CheckResult(passed=False, reason="missing: 'receipt', 'Refund'")


def test_contains_can_be_case_sensitive(tmp_path: Path) -> None:
    task_file = one_task(tmp_path, '{contains: ["ISBN"], case_sensitive: true}')

    assert not run(task_file, "the isbn is 123").passed


@pytest.mark.parametrize(
    ("function", "answer", "expected"),
    [
        ("says_yes", "Yes!", CheckResult(passed=True, reason="checks.py:says_yes returned True")),
        (
            "with_reason",
            "Order 1042 shipped",
            CheckResult(passed=True, reason="order number found"),
        ),
        ("with_reason", "Shipped", CheckResult(passed=False, reason="order number missing")),
        ("full_result", "anything", CheckResult(passed=True, reason="fine for t1")),
    ],
)
def test_python_checks_can_return_bool_tuple_or_result(
    tmp_path: Path, function: str, answer: str, expected: CheckResult
) -> None:
    assert run(one_task(tmp_path, f'{{python: "checks.py:{function}"}}'), answer) == expected


def test_a_python_check_that_crashes_fails_the_run_with_the_reason(tmp_path: Path) -> None:
    result = run(one_task(tmp_path, '{python: "checks.py:broken"}'), "hi")

    assert not result.passed
    assert "raised RuntimeError: bug in check" in result.reason


def test_a_python_check_with_an_odd_return_value_fails_with_advice(tmp_path: Path) -> None:
    result = run(one_task(tmp_path, '{python: "checks.py:bad_return"}'), "hi")

    assert not result.passed
    assert "returned 'maybe'" in result.reason
