"""Tests for pricing files, date-based price lookup and the cost calculator."""

from datetime import date
from pathlib import Path

import pytest

from burnscope.models import TokenUsage
from burnscope.pricing import (
    PricePeriod,
    PricingError,
    UnpricedModelError,
    cost_of,
    load_pricing,
)

VALID_YAML = """\
currency: USD
price_basis: paid-tier list price, Standard tier
providers:
  acme:
    models:
      "full-model":
        source: https://example.com/pricing
        checked: 2026-11-01
        prices:
          - input: 2.0
            output: 8.0
            cached_input: 0.5
            cache_write: 2.5
            reasoning: 10.0
      "changing-model":
        source: https://example.com/pricing
        checked: 2026-01-01
        verified: false
        prices:
          - input: 0.75
            output: 3.75
          - effective_from: 2027-01-01
            input: 1.50
            output: 7.50
      "dated-model":
        source: https://example.com/pricing
        checked: 2026-11-01
        prices:
          - effective_from: 2026-06-01
            input: 1.0
            output: 2.0
      "org/open-model":
        source: https://example.com/pricing
        checked: 2026-11-01
        prices:
          - input: 0.1
            output: 0.4
  ollama:
    models:
      "open-model:20b":
        borrowed_from: {provider: acme, model: org/open-model}
      "tiny:4b":
        unpriced: no provider sells this model per token
"""

DAY = date(2026, 11, 28)


@pytest.fixture
def pricing_file(tmp_path: Path) -> Path:
    return write(tmp_path, VALID_YAML)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "pricing.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def one_model(entry: str) -> str:
    """A pricing file with a single acme model whose YAML body is `entry`."""
    body = "\n".join("        " + line for line in entry.strip().splitlines())
    return (
        f'currency: USD\nprice_basis: test\nproviders:\n  acme:\n    models:\n      "m":\n{body}\n'
    )


# --- loading ---------------------------------------------------------------


def test_loads_valid_file(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)
    price = table.price_for("acme", "full-model", on=DAY)

    assert table.price_basis == "paid-tier list price, Standard tier"
    assert price.period.input == 2.0
    assert price.basis == "list"
    assert price.label == "list price"
    assert price.checked == date(2026, 11, 1)
    assert price.verified is True


def test_missing_file_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(PricingError, match="not found"):
        load_pricing(tmp_path / "nope.yaml")


def test_invalid_yaml_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(PricingError, match="not valid YAML"):
        load_pricing(write(tmp_path, "currency: [unclosed"))


def test_negative_price_is_rejected(tmp_path: Path) -> None:
    text = VALID_YAML.replace("input: 0.75", "input: -0.75")

    with pytest.raises(PricingError, match="changing-model"):
        load_pricing(write(tmp_path, text))


def test_unknown_field_is_rejected(tmp_path: Path) -> None:
    text = VALID_YAML.replace("output: 3.75", "outptu: 3.75")

    with pytest.raises(PricingError, match="outptu"):
        load_pricing(write(tmp_path, text))


def test_old_local_flag_is_rejected(tmp_path: Path) -> None:
    # 'local: true' used to mean "every model is free"; it is no longer accepted.
    text = VALID_YAML.replace("  ollama:\n", "  ollama:\n    local: true\n")

    with pytest.raises(PricingError, match="local"):
        load_pricing(write(tmp_path, text))


def test_price_basis_is_required(tmp_path: Path) -> None:
    text = VALID_YAML.replace("price_basis: paid-tier list price, Standard tier\n", "")

    with pytest.raises(PricingError, match="price_basis"):
        load_pricing(write(tmp_path, text))


def test_only_usd_is_supported(tmp_path: Path) -> None:
    with pytest.raises(PricingError, match="currency"):
        load_pricing(write(tmp_path, VALID_YAML.replace("USD", "EUR")))


def test_model_with_prices_needs_source(tmp_path: Path) -> None:
    text = one_model("checked: 2026-11-01\nprices:\n  - {input: 1.0, output: 2.0}")

    with pytest.raises(PricingError, match="source"):
        load_pricing(write(tmp_path, text))


@pytest.mark.parametrize(
    "entry",
    [
        "unpriced: x\nborrowed_from: {provider: acme, model: m}",
        "unpriced: x\nsource: s\nchecked: 2026-11-01\nprices:\n  - {input: 1.0, output: 2.0}",
        "source: s\nchecked: 2026-11-01",
    ],
    ids=["two kinds", "prices and unpriced", "no kind"],
)
def test_model_needs_exactly_one_kind_of_price(tmp_path: Path, entry: str) -> None:
    with pytest.raises(PricingError, match="exactly one of"):
        load_pricing(write(tmp_path, one_model(entry)))


@pytest.mark.parametrize(
    ("periods", "problem"),
    [
        ("[]", "at least one"),
        (
            "\n  - {input: 1.0, output: 2.0}\n  - {input: 2.0, output: 4.0}",
            "only the first",
        ),
        (
            "\n  - {effective_from: 2027-01-01, input: 1.0, output: 2.0}"
            "\n  - {effective_from: 2026-01-01, input: 2.0, output: 4.0}",
            "increasing order",
        ),
        (
            "\n  - {effective_from: 2027-01-01, input: 1.0, output: 2.0}"
            "\n  - {effective_from: 2027-01-01, input: 2.0, output: 4.0}",
            "increasing order",
        ),
    ],
    ids=["empty", "two undated", "out of order", "same date twice"],
)
def test_bad_price_periods_are_rejected(tmp_path: Path, periods: str, problem: str) -> None:
    text = one_model(f"source: s\nchecked: 2026-11-01\nprices: {periods}")

    with pytest.raises(PricingError, match=problem):
        load_pricing(write(tmp_path, text))


def test_borrowing_from_an_unlisted_model_is_rejected(tmp_path: Path) -> None:
    text = VALID_YAML.replace("model: org/open-model}", "model: org/missing}")

    with pytest.raises(PricingError, match="org/missing, which is not listed"):
        load_pricing(write(tmp_path, text))


@pytest.mark.parametrize("target", ["tiny:4b", "open-model:20b"], ids=["unpriced", "borrowed"])
def test_borrowing_from_a_model_without_prices_is_rejected(tmp_path: Path, target: str) -> None:
    text = VALID_YAML.replace(
        "{provider: acme, model: org/open-model}", f'{{provider: ollama, model: "{target}"}}'
    )

    with pytest.raises(PricingError, match="has no 'prices' of its own"):
        load_pricing(write(tmp_path, text))


# --- lookup ----------------------------------------------------------------


def test_price_changes_on_its_effective_date(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    before = table.price_for("acme", "changing-model", on=date(2026, 12, 31))
    after = table.price_for("acme", "changing-model", on=date(2027, 1, 1))

    assert (before.period.input, before.period.output) == (0.75, 3.75)
    assert (after.period.input, after.period.output) == (1.50, 7.50)


def test_undated_first_period_covers_every_earlier_date(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    assert table.price_for("acme", "changing-model", on=date(2000, 1, 1)).period.input == 0.75


def test_date_before_a_dated_first_period_has_no_price(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    assert table.price_for("acme", "dated-model", on=date(2026, 6, 1)).period.input == 1.0
    with pytest.raises(PricingError, match="first price applies from 2026-06-01"):
        table.price_for("acme", "dated-model", on=date(2026, 5, 31))


def test_model_ids_with_slashes_and_colons_work(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    assert table.price_for("acme", "org/open-model", on=DAY).period.input == 0.1


def test_borrowed_price_uses_the_lenders_price_and_says_so(pricing_file: Path) -> None:
    price = load_pricing(pricing_file).price_for("ollama", "open-model:20b", on=DAY)

    assert (price.period.input, price.period.output) == (0.1, 0.4)
    assert price.basis == "borrowed"
    assert price.label == "borrowed from acme/org/open-model"
    assert price.source == "https://example.com/pricing"


def test_unpriced_model_raises_instead_of_costing_nothing(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    with pytest.raises(UnpricedModelError, match="no provider sells this model"):
        table.price_for("ollama", "tiny:4b", on=DAY)


def test_unknown_model_error_lists_known_models_and_says_how_to_fix(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    with pytest.raises(PricingError, match=r"acme/mystery.*known models: changing-model"):
        table.price_for("acme", "mystery", on=DAY)


def test_unlisted_local_model_is_an_error_not_free(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    with pytest.raises(PricingError, match=r"ollama/llama3\.2"):
        table.price_for("ollama", "llama3.2", on=DAY)


def test_unknown_provider_error_lists_known_ones(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    with pytest.raises(PricingError, match="acme, ollama"):
        table.price_for("nobody", "m", on=DAY)


def test_lists_unverified_models(pricing_file: Path) -> None:
    assert load_pricing(pricing_file).unverified() == ["acme/changing-model"]


def test_lists_stale_models(pricing_file: Path) -> None:
    table = load_pricing(pricing_file)

    assert table.stale(today=DAY) == ["acme/changing-model"]
    assert table.stale(today=DAY, max_age_days=400) == []


# --- cost calculation --------------------------------------------------------


def test_cost_uses_each_kinds_own_price() -> None:
    price = PricePeriod(input=2.0, output=8.0, cached_input=0.5, cache_write=2.5, reasoning=10.0)
    usage = TokenUsage(
        uncached_input=1_000_000,
        cached_input=1_000_000,
        cache_write=1_000_000,
        output=1_000_000,
        reasoning=1_000_000,
    )

    cost = cost_of(usage, price)

    assert cost.uncached_input == pytest.approx(2.0)
    assert cost.cached_input == pytest.approx(0.5)
    assert cost.cache_write == pytest.approx(2.5)
    assert cost.output == pytest.approx(8.0)
    assert cost.reasoning == pytest.approx(10.0)
    assert cost.total == pytest.approx(23.0)


def test_missing_prices_fall_back() -> None:
    price = PricePeriod(input=1.0, output=4.0)
    usage = TokenUsage(cached_input=1_000_000, cache_write=1_000_000, reasoning=1_000_000)

    cost = cost_of(usage, price)

    assert cost.cached_input == pytest.approx(1.0)  # no discount known: input price
    assert cost.cache_write == pytest.approx(1.0)  # input price
    assert cost.reasoning == pytest.approx(4.0)  # output price


def test_realistic_call() -> None:
    # 3,000 input and 200 output tokens at $2.50 / $10 per million.
    price = PricePeriod(input=2.5, output=10.0)
    cost = cost_of(TokenUsage(uncached_input=3_000, output=200), price)

    assert cost.total == pytest.approx(0.0075 + 0.002)


def test_zero_usage_costs_nothing() -> None:
    assert cost_of(TokenUsage(), PricePeriod(input=5.0, output=15.0)).total == 0.0
