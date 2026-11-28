"""Checks on the price list that ships with burnscope (no network)."""

from datetime import UTC, datetime

from burnscope.data import load_default_pricing


def test_bundled_pricing_loads_and_uses_paid_list_prices() -> None:
    table = load_default_pricing()

    assert table.price_basis == "paid-tier list price, Standard tier"


def test_every_bundled_model_has_a_price_today_and_a_real_check_date() -> None:
    table = load_default_pricing()
    today = datetime.now(UTC).date()

    for provider, models in table.providers.items():
        for name in models.models:
            price = table.price_for(provider, name, on=today)
            assert price.period.input > 0, f"{provider}/{name} has a $0 input price"
            assert price.checked is not None and price.checked <= today


def test_bundled_gemini_flash_price_doubles_on_2027_01_01() -> None:
    table = load_default_pricing()
    before = table.price_for("google", "gemini-3.8-flash", on=datetime(2026, 12, 31).date())
    after = table.price_for("google", "gemini-3.8-flash", on=datetime(2027, 1, 1).date())

    assert (before.period.input, after.period.input) == (0.75, 1.50)
