"""Cost calculation engine. Decimal money, never float."""
from decimal import Decimal, ROUND_HALF_UP

from .pricing import PricingVersion

QUANT = Decimal("0.00000001")  # 8dp: per-request costs are fractions of a cent


def calculate_cost(pricing: PricingVersion, input_tokens: int, output_tokens: int,
                   cached_input_tokens: int = 0) -> Decimal:
    for rate in (pricing.input_per_1m, pricing.output_per_1m, pricing.cached_input_per_1m):
        if rate is not None and (not rate.is_finite() or rate < 0):
            raise ValueError("Pricing rates must be finite and non-negative.")
    if min(input_tokens, output_tokens, cached_input_tokens) < 0:
        raise ValueError("Token counts cannot be negative.")
    if cached_input_tokens > input_tokens:
        raise ValueError("Cached input tokens cannot exceed input tokens.")
    billable_input = input_tokens - cached_input_tokens
    cached_rate = pricing.cached_input_per_1m
    if cached_rate is None:
        cached_rate = pricing.input_per_1m  # no cached discount configured
    cost = (
        Decimal(billable_input) * pricing.input_per_1m
        + Decimal(cached_input_tokens) * cached_rate
        + Decimal(output_tokens) * pricing.output_per_1m
    ) / Decimal(1_000_000)
    return cost.quantize(QUANT, rounding=ROUND_HALF_UP)
