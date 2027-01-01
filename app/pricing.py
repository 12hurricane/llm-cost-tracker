"""Versioned, manual pricing configuration (Decision 2: manual first).

Every usage log pins the pricing version used, so changing a price never
silently rewrites historical cost reports.
Prices are USD per 1M tokens. Seed values are manual config — verify against
the provider's pricing page before relying on them for real billing.
"""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True)
class PricingVersion:
    provider: str
    model: str
    version: int
    input_per_1m: Decimal
    output_per_1m: Decimal
    cached_input_per_1m: Decimal | None = None
    effective_from: date = date(2026, 1, 1)
    currency: str = "USD"


# Seed catalogue: OpenAI + Groq, text models only (MVP scope).
SEED_PRICING = [
    PricingVersion("openai", "gpt-4o-mini", 1, Decimal("0.15"), Decimal("0.60"), Decimal("0.075")),
    PricingVersion("openai", "gpt-4o", 1, Decimal("2.50"), Decimal("10.00"), Decimal("1.25")),
    PricingVersion("groq", "llama-3.3-70b-versatile", 1, Decimal("0.59"), Decimal("0.79")),
    PricingVersion("groq", "llama-3.1-8b-instant", 1, Decimal("0.05"), Decimal("0.08")),
]


class UnknownModelError(ValueError):
    pass


class PricingStore:
    """In-memory view over pricing versions; persistence lives in store.py."""

    def __init__(self, versions=None):
        self._versions = list(versions if versions is not None else SEED_PRICING)

    def current(self, provider: str, model: str) -> PricingVersion:
        matches = [v for v in self._versions if v.provider == provider and v.model == model]
        if not matches:
            raise UnknownModelError(f"No pricing for {provider}/{model}. Add it via POST /pricing.")
        return max(matches, key=lambda v: v.version)

    def get_version(self, provider: str, model: str, version: int) -> PricingVersion:
        for v in self._versions:
            if (v.provider, v.model, v.version) == (provider, model, version):
                return v
        raise UnknownModelError(f"No pricing version {version} for {provider}/{model}.")

    def add_version(self, provider, model, input_per_1m, output_per_1m,
                    cached_input_per_1m=None, effective_from=None) -> PricingVersion:
        existing = [v.version for v in self._versions if v.provider == provider and v.model == model]
        new = PricingVersion(
            provider=provider, model=model, version=(max(existing) + 1 if existing else 1),
            input_per_1m=Decimal(str(input_per_1m)), output_per_1m=Decimal(str(output_per_1m)),
            cached_input_per_1m=Decimal(str(cached_input_per_1m)) if cached_input_per_1m is not None else None,
            effective_from=effective_from or date.today(),
        )
        self._versions.append(new)
        return new

    def all_current(self):
        keys = {(v.provider, v.model) for v in self._versions}
        return [self.current(p, m) for p, m in sorted(keys)]

    def history(self, provider, model):
        return sorted([v for v in self._versions if v.provider == provider and v.model == model],
                      key=lambda v: v.version)
