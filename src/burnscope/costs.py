"""What recorded calls would cost at the paid-tier list price.

A call is priced on the UTC date it started. It is priced as the model the API says
answered (`reported_model`), since that is what a provider bills; if that model isn't
in the price list, the requested model is used instead, with a note.
"""

from pydantic import BaseModel, ConfigDict

from burnscope.pricing import CostBreakdown, PricingError, PricingTable, cost_of
from burnscope.recorder import CallRecord, RunRecording


class CallCost(BaseModel):
    """The cost of one call, or why it has none."""

    model_config = ConfigDict(frozen=True)

    breakdown: CostBreakdown | None
    priced_as: str | None
    """'provider/model' whose price was used."""
    note: str | None = None


def call_cost(call: CallRecord, table: PricingTable) -> CallCost:
    """Price one call. A model without a price gives `breakdown=None` and a note."""
    day = call.started_at.date()
    reported, requested = call.reported_model, call.requested_model
    candidates = [reported] if reported == requested else [reported, requested]
    problems = []
    for model in candidates:
        try:
            price = table.price_for(call.provider, model, on=day)
        except PricingError as error:  # includes UnpricedModelError
            problems.append(str(error))
            continue
        note = None
        if model != reported:
            note = f"priced as the requested model {model}; {reported} has no price"
        return CallCost(
            breakdown=cost_of(call.usage, price.period),
            priced_as=f"{call.provider}/{model}",
            note=note,
        )
    return CallCost(breakdown=None, priced_as=None, note=" ".join(problems))


def run_cost(recording: RunRecording, table: PricingTable) -> float | None:
    """Total dollars for a run's calls, or None if any call has no price."""
    total = 0.0
    for call in recording.calls:
        cost = call_cost(call, table).breakdown
        if cost is None:
            return None
        total += cost.total
    return total
