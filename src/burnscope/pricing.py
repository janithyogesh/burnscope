"""Model prices and the cost calculator.

Prices live in a YAML file, in US dollars per million tokens:

    currency: USD
    price_basis: paid-tier list price, Standard tier   # shown next to every cost
    providers:
      google:
        models:
          "gemini-3.8-flash":
            source: https://...         # where the price was published
            checked: 2026-11-28         # when someone last checked it
            verified: true              # false if the price could not be confirmed
            prices:                     # one entry per price period, oldest first
              - input: 0.75             # no effective_from: covers every earlier date
                output: 3.75
                cached_input: 0.075
              - effective_from: 2027-01-01
                input: 1.50
                output: 7.50
                cached_input: 0.15
      ollama:
        models:
          "gpt-oss:20b":
            borrowed_from: {provider: groq, model: openai/gpt-oss-20b}
          "qwen3:4b":
            unpriced: no provider sells this model per token

Each model has exactly one of:
- `prices`: its own list prices, possibly changing on fixed dates;
- `borrowed_from`: another model's list price (e.g. the same open weights sold by a
  provider), labelled as borrowed wherever it is shown;
- `unpriced`: no price at all. Looking it up raises UnpricedModelError, so it can
  never silently count as $0.

Prices are looked up by the exact model ID and the **run date: the UTC date on which
the run started**. Unknown providers and models raise PricingError.

Fallback rules for optional prices: reasoning tokens use the output price, and
cached input and cache writes use the normal input price (no discount known).

Known limitations: Standard tier only (no batch, flex or priority prices), no
long-prompt price tiers, no per-hour cache storage cost, no grounding or other tool
fees, and text-token prices only (no audio or image prices).
"""

import itertools
from datetime import date
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, ValidationError, model_validator

from burnscope.models import TokenUsage

TOKENS_PER_PRICE_UNIT = 1_000_000


class PricingError(Exception):
    """A pricing file is invalid, or a model has no price."""


class UnpricedModelError(PricingError):
    """The model is known but deliberately has no price (marked `unpriced`)."""


class PricePeriod(BaseModel):
    """A model's prices from `effective_from` until the next period, per million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    effective_from: date | None = None
    input: NonNegativeFloat
    output: NonNegativeFloat
    cached_input: NonNegativeFloat | None = None
    cache_write: NonNegativeFloat | None = None
    reasoning: NonNegativeFloat | None = None

    @property
    def effective_cached_input(self) -> float:
        """Price for cached input; the normal input price if none is published."""
        return self.input if self.cached_input is None else self.cached_input

    @property
    def effective_cache_write(self) -> float:
        """Price for cache writes; the normal input price if none is published."""
        return self.input if self.cache_write is None else self.cache_write

    @property
    def effective_reasoning(self) -> float:
        """Price for reasoning tokens; the output price if none is published."""
        return self.output if self.reasoning is None else self.reasoning


class PriceRef(BaseModel):
    """Points at another model's price. Two fields, because model IDs can contain '/'."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}/{self.model}"


class ModelEntry(BaseModel):
    """One model in the pricing file: its own prices, a borrowed price, or none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prices: tuple[PricePeriod, ...] | None = None
    borrowed_from: PriceRef | None = None
    unpriced: str | None = None
    source: str | None = None
    checked: date | None = None
    verified: bool = True

    @model_validator(mode="after")
    def _check(self) -> Self:
        kinds = [self.prices is not None, self.borrowed_from is not None, self.unpriced is not None]
        if sum(kinds) != 1:
            raise ValueError("needs exactly one of 'prices', 'borrowed_from' or 'unpriced'")
        if self.prices is not None:
            self._check_periods(self.prices)
            if self.source is None or self.checked is None:
                raise ValueError("a model with 'prices' needs both 'source' and 'checked'")
        return self

    @staticmethod
    def _check_periods(periods: tuple[PricePeriod, ...]) -> None:
        if not periods:
            raise ValueError("'prices' needs at least one entry")
        if any(p.effective_from is None for p in periods[1:]):
            raise ValueError("only the first entry in 'prices' may leave out 'effective_from'")
        dates = [p.effective_from for p in periods if p.effective_from is not None]
        if any(later <= earlier for earlier, later in itertools.pairwise(dates)):
            raise ValueError("'effective_from' dates must be in increasing order, oldest first")

    def period_on(self, day: date) -> PricePeriod | None:
        """The price period in force on `day`, or None if `day` is before the first one."""
        current = None
        for period in self.prices or ():
            if period.effective_from is None or period.effective_from <= day:
                current = period
        return current


class ProviderPricing(BaseModel):
    """Prices for every model of one provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: dict[str, ModelEntry] = {}


class ResolvedPrice(BaseModel):
    """The price that applies to one model on one date, and where it comes from."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model: str
    period: PricePeriod
    basis: Literal["list", "borrowed"]
    borrowed_from: PriceRef | None = None
    source: str | None
    checked: date | None
    verified: bool

    @property
    def label(self) -> str:
        """Short description for reports, e.g. 'borrowed from groq/openai/gpt-oss-20b'."""
        return "list price" if self.borrowed_from is None else f"borrowed from {self.borrowed_from}"


class PricingTable(BaseModel):
    """All prices from one pricing file."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    currency: Literal["USD"]
    price_basis: str
    providers: dict[str, ProviderPricing]

    @model_validator(mode="after")
    def _borrowed_prices_exist(self) -> Self:
        for provider, entry in self.providers.items():
            for name, model in entry.models.items():
                ref = model.borrowed_from
                if ref is None:
                    continue
                target = self.providers.get(ref.provider, ProviderPricing()).models.get(ref.model)
                if target is None:
                    raise ValueError(f"{provider}/{name} borrows from {ref}, which is not listed")
                if target.prices is None:
                    raise ValueError(
                        f"{provider}/{name} borrows from {ref}, which has no 'prices' of its own"
                    )
        return self

    def price_for(self, provider: str, model: str, *, on: date) -> ResolvedPrice:
        """Return the price of `model` from `provider` on the run date `on`.

        `on` is the UTC date on which the run started. Raises PricingError if the
        provider or model is unknown, or `on` is before the model's first price;
        UnpricedModelError if the model is marked `unpriced`.
        """
        entry = self._entry(provider, model)
        if entry.unpriced is not None:
            raise UnpricedModelError(
                f"{provider}/{model} has no price ({entry.unpriced}). Report its tokens "
                "only, or add 'prices' or 'borrowed_from' in your pricing file."
            )
        ref = entry.borrowed_from
        lender = entry if ref is None else self._entry(ref.provider, ref.model)
        period = lender.period_on(on)
        if period is None:
            first = lender.prices[0].effective_from if lender.prices else None
            raise PricingError(
                f"No price for {provider}/{model} on {on}: its first price applies from "
                f"{first}. Add an earlier price period to your pricing file."
            )
        return ResolvedPrice(
            provider=provider,
            model=model,
            period=period,
            basis="list" if ref is None else "borrowed",
            borrowed_from=ref,
            source=lender.source,
            checked=lender.checked,
            verified=lender.verified,
        )

    def _entry(self, provider: str, model: str) -> ModelEntry:
        if provider not in self.providers:
            known = ", ".join(sorted(self.providers)) or "none"
            raise PricingError(
                f"No prices for provider {provider!r} (known providers: {known}). "
                "Add it to your pricing file."
            )
        models = self.providers[provider].models
        if model not in models:
            known = ", ".join(sorted(models)) or "none"
            raise PricingError(
                f"No price for {provider}/{model} (known models: {known}). Add it under "
                f'providers.{provider}.models as "{model}" in your pricing file.'
            )
        return models[model]

    def unverified(self) -> list[str]:
        """Models with their own prices that could not be confirmed, as 'provider/model'."""
        return [name for name, entry in self._priced() if not entry.verified]

    def stale(self, today: date, max_age_days: int = 90) -> list[str]:
        """Models with their own prices last checked more than `max_age_days` ago."""
        return [
            name
            for name, entry in self._priced()
            if entry.checked is not None and (today - entry.checked).days > max_age_days
        ]

    def _priced(self) -> list[tuple[str, ModelEntry]]:
        return [
            (f"{provider}/{name}", entry)
            for provider, pricing in self.providers.items()
            for name, entry in pricing.models.items()
            if entry.prices is not None
        ]


class CostBreakdown(BaseModel):
    """Cost of one or more model calls in dollars, split by token kind."""

    model_config = ConfigDict(frozen=True)

    uncached_input: float = 0.0
    cached_input: float = 0.0
    cache_write: float = 0.0
    output: float = 0.0
    reasoning: float = 0.0

    @property
    def total(self) -> float:
        """Cost of every token kind together."""
        return (
            self.uncached_input
            + self.cached_input
            + self.cache_write
            + self.output
            + self.reasoning
        )


def cost_of(usage: TokenUsage, price: PricePeriod) -> CostBreakdown:
    """Calculate what `usage` costs at `price` (e.g. `table.price_for(...).period`)."""

    def dollars(tokens: int, price_per_million: float) -> float:
        return tokens * price_per_million / TOKENS_PER_PRICE_UNIT

    return CostBreakdown(
        uncached_input=dollars(usage.uncached_input, price.input),
        cached_input=dollars(usage.cached_input, price.effective_cached_input),
        cache_write=dollars(usage.cache_write, price.effective_cache_write),
        output=dollars(usage.output, price.output),
        reasoning=dollars(usage.reasoning, price.effective_reasoning),
    )


def load_pricing(path: Path) -> PricingTable:
    """Read and validate a pricing YAML file.

    Raises PricingError with the file name and the problem if the file is
    missing, is not valid YAML, or does not match the expected format.
    """
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PricingError(f"Pricing file not found: {path}") from None
    except yaml.YAMLError as error:
        raise PricingError(f"Pricing file {path} is not valid YAML:\n{error}") from None
    try:
        return PricingTable.model_validate(raw)
    except ValidationError as error:
        raise PricingError(f"Pricing file {path} has problems:\n{error}") from None
