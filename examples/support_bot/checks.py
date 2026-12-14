"""Answer checks for tasks.yaml. Each takes (answer, task) and returns (passed, reason)."""

from typing import Any


def _has(answer: str, *phrases: str) -> list[str]:
    """The phrases missing from the answer (case ignored)."""
    text = answer.casefold()
    return [p for p in phrases if p.casefold() not in text]


def _result(missing: list[str], what: str) -> tuple[bool, str]:
    if missing:
        return False, f"{what}: missing " + ", ".join(repr(m) for m in missing)
    return True, what


def order_status_ok(answer: str, task: Any) -> tuple[bool, str]:
    """Says the order has shipped and gives the expected delivery date."""
    return _result(_has(answer, "shipped", "18"), "status and delivery date")


def gift_card_return_ok(answer: str, task: Any) -> tuple[bool, str]:
    """Says it can be returned (30-day window) and the refund goes to the gift card."""
    return _result(_has(answer, "30", "gift card"), "return window and refund method")


def damaged_book_ok(answer: str, task: Any) -> tuple[bool, str]:
    """Asks for a photo and offers a free replacement."""
    return _result(_has(answer, "photo", "replacement"), "damaged-item policy")
