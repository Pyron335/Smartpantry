"""Calculate costs from a versioned rate card and explicit provider usage."""

from decimal import Decimal
from typing import get_args

from Backend.ai_settings import ProviderName

from .contracts import Pricing, Rate

TOKENS = {"input": "total_input_tokens", "output": "total_output_tokens",
          "cached_input": "total_cached_tokens", "reasoning": "total_thought_tokens"}
MILLION = 1_000_000


def rate_for(pricing: Pricing, model: str, provider: str | None, endpoint: str | None = None) -> Rate | None:
    rate = pricing.models.get(f"{provider}/{model}") if provider is not None else None
    if rate is None and provider in {None, "google"}:
        # Unqualified keys in historical price cards were Google rates.
        rate = pricing.models.get(model)
    if rate is None or (endpoint is not None and rate.endpoint not in {None, endpoint}):
        return None
    return rate


def cost_breakdown(model: str, usage: dict, pricing: Pricing, provider: str | None = None, *,
                   endpoint: str | None = None) -> dict[str, Decimal] | None:
    """Price mutually exclusive billing components only when their required counts are known."""
    rate = rate_for(pricing, model, provider, endpoint)
    if rate is None:
        return None
    input_tokens = usage.get(TOKENS["input"])
    cached = usage.get(TOKENS["cached_input"]) if rate.cached_input is not None else 0
    written = usage.get("cache_write_tokens") if rate.cache_write is not None else 0
    output = usage.get(TOKENS["output"])
    reasoning = usage.get(TOKENS["reasoning"])
    if (input_tokens is None or cached is None or written is None or not 0 <= cached + written <= input_tokens
            or (rate.input_limit is not None and input_tokens > rate.input_limit)
            or (rate.output and output is None) or (rate.reasoning and reasoning is None)
            or (rate.cache_write is None and usage.get("cache_write_tokens", 0))):
        return None
    extended = 0
    if written and rate.cache_write_extended is not None:
        extended = usage.get("cache_write_extended_tokens")
        if extended is None or not 0 <= extended <= written:
            return None
    visible_output = output or 0
    reasoning_cost = (reasoning or 0) * rate.reasoning
    if rate.reasoning_in_output and reasoning is not None:
        if not 0 <= reasoning <= visible_output:
            return None
        visible_output -= reasoning
        reasoning_cost = reasoning * rate.output
    costs = {
        "Entrada": (input_tokens - cached - written) * rate.input,
        "Caché": cached * (rate.cached_input or 0),
        "Escritura de caché": (written - extended) * (rate.cache_write or 0)
                             + extended * (rate.cache_write_extended or 0),
        "Salida": visible_output * rate.output,
    }
    if reasoning is not None or not rate.reasoning_in_output:
        costs["Razonamiento"] = reasoning_cost
    return {name: Decimal(cost) / MILLION for name, cost in costs.items()}


def calculate(model: str, usage: dict, pricing: Pricing, provider: str | None = None, *,
              endpoint: str | None = None) -> float | None:
    """Return an unavailable estimate if any required billed component is absent."""
    breakdown = cost_breakdown(model, usage, pricing, provider, endpoint=endpoint)
    return float(sum(breakdown.values())) if breakdown is not None else None


def estimate(maximum_calls: dict[str, int], attempts: int, pricing: Pricing) -> dict:
    """Plan an experiment using configurable per-call token budgets."""
    calls = {model: count * attempts for model, count in maximum_calls.items()}
    amounts: dict[str, Decimal | None] = {}
    for model, count in calls.items():
        provider, _, identifier = model.partition("/")
        rate = (rate_for(pricing, identifier, provider) if provider in get_args(ProviderName) and identifier
                else rate_for(pricing, model, None))
        amounts[model] = (count * (rate.planning_input_tokens * max(rate.input, rate.cache_write or 0,
                                                                  rate.cache_write_extended or 0) +
                                  rate.planning_output_and_reasoning_tokens * max(rate.output, rate.reasoning)) / MILLION
                          if rate is not None else None)
    return {"calls": calls, "planning_usd": float(sum(amounts.values())) if None not in amounts.values() else None}
