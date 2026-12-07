"""Calculate costs from a versioned rate card and explicit provider usage."""

from decimal import Decimal
from typing import get_args

from Backend.ai_settings import ProviderName

from .contracts import Pricing, Rate

TOKENS = {"input": "total_input_tokens", "output": "total_output_tokens",
          "cached_input": "total_cached_tokens", "reasoning": "total_thought_tokens"}
MILLION = 1_000_000


def rate_for(pricing: Pricing, model: str, provider: str | None) -> Rate | None:
    if provider is not None:
        if rate := pricing.models.get(f"{provider}/{model}"):
            return rate
    # The unqualified rate keys in historical cards are Google rates.
    return pricing.models.get(model) if provider in {None, "google"} else None


def calculate(model: str, usage: dict, pricing: Pricing, provider: str | None = None) -> float | None:
    """Return an unavailable estimate if any required billed component is absent."""
    rate = rate_for(pricing, model, provider)
    if rate is None:
        return None
    input_tokens = usage.get(TOKENS["input"])
    cached = usage.get(TOKENS["cached_input"]) if rate.cached_input is not None else 0
    output = usage.get(TOKENS["output"])
    reasoning = usage.get(TOKENS["reasoning"])
    if (input_tokens is None or cached is None or not 0 <= cached <= input_tokens
            or (rate.output and output is None) or (rate.reasoning and reasoning is None)):
        return None
    amount = ((input_tokens - cached) * rate.input + cached * (rate.cached_input or 0)
              + (output or 0) * rate.output + (reasoning or 0) * rate.reasoning)
    return float(amount / MILLION)


def estimate(maximum_calls: dict[str, int], attempts: int, pricing: Pricing) -> dict:
    """Plan an experiment using configurable per-call token budgets."""
    calls = {model: count * attempts for model, count in maximum_calls.items()}
    amounts: dict[str, Decimal | None] = {}
    for model, count in calls.items():
        provider, _, identifier = model.partition("/")
        rate = (rate_for(pricing, identifier, provider) if provider in get_args(ProviderName) and identifier
                else rate_for(pricing, model, None))
        amounts[model] = (count * (rate.planning_input_tokens * rate.input +
                                  rate.planning_output_and_reasoning_tokens * max(rate.output, rate.reasoning)) / MILLION
                          if rate is not None else None)
    return {"calls": calls, "planning_usd": float(sum(amounts.values())) if None not in amounts.values() else None}
