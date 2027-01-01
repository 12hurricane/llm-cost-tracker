"""Versioned, manual pricing configuration (Decision 2: manual first).

Pricing versions are persisted in the database (pricing_versions table,
append-only) when a session factory is supplied — the CostTracker always
supplies one, so manually added versions survive restarts. A bare
PricingStore() with no factory is an in-memory seed catalogue, kept for
unit tests of the cost engine only.

Every usage log pins the pricing version used, so changing a price never
silently rewrites historical cost reports.
Prices are USD per 1M tokens. Seed values are manual config — verify against
the provider's pricing page before relying on them for real billing.
"""
import threading
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from .store import PricingVersionRow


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
# Inserted into the DB on first use; never overwrites existing rows.
SEED_PRICING = [
    PricingVersion("openai", "gpt-4o-mini", 1, Decimal("0.15"), Decimal("0.60"), Decimal("0.075")),
    PricingVersion("openai", "gpt-4o", 1, Decimal("2.50"), Decimal("10.00"), Decimal("1.25")),
    PricingVersion("groq", "llama-3.3-70b-versatile", 1, Decimal("0.59"), Decimal("0.79")),
    PricingVersion("groq", "llama-3.1-8b-instant", 1, Decimal("0.05"), Decimal("0.08")),
]


class UnknownModelError(ValueError):
    pass


def validate_rate(value, name):
    """Finite, non-negative Decimal rate; rejects negative/NaN/Infinity."""
    try:
        rate = Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number.")
    if not rate.is_finite() or rate < 0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return rate


def _to_version(row: PricingVersionRow) -> PricingVersion:
    return PricingVersion(
        provider=row.provider, model=row.model, version=row.version,
        input_per_1m=Decimal(str(row.input_per_1m)),
        output_per_1m=Decimal(str(row.output_per_1m)),
        cached_input_per_1m=(Decimal(str(row.cached_input_per_1m))
                             if row.cached_input_per_1m is not None else None),
        effective_from=row.effective_from, currency=row.currency)


class PricingStore:
    """Pricing versions, DB-backed when session_factory is given."""

    def __init__(self, versions=None, session_factory=None):
        self._sessions = session_factory
        self._lock = threading.Lock()
        if self._sessions is not None:
            self._seed()
            self._versions = self._load()
        else:
            self._versions = list(versions if versions is not None else SEED_PRICING)

    # ---- persistence -----------------------------------------------------
    def _seed(self):
        with self._sessions() as s:
            for seed in SEED_PRICING:
                exists = s.scalar(select(PricingVersionRow).where(
                    PricingVersionRow.provider == seed.provider,
                    PricingVersionRow.model == seed.model,
                    PricingVersionRow.version == seed.version))
                if exists is None:
                    s.add(PricingVersionRow(
                        provider=seed.provider, model=seed.model, version=seed.version,
                        input_per_1m=seed.input_per_1m, output_per_1m=seed.output_per_1m,
                        cached_input_per_1m=seed.cached_input_per_1m,
                        effective_from=seed.effective_from, currency=seed.currency))
            try:
                s.commit()
            except IntegrityError:  # another process seeded first
                s.rollback()

    def _load(self):
        with self._sessions() as s:
            rows = s.scalars(select(PricingVersionRow).order_by(
                PricingVersionRow.provider, PricingVersionRow.model,
                PricingVersionRow.version))
            return [_to_version(r) for r in rows]

    def _refresh(self):
        """Pick up versions added by another instance/process or before a
        restart. No-op for the in-memory catalogue."""
        if self._sessions is not None:
            self._versions = self._load()

    # ---- queries ----------------------------------------------------------
    def current(self, provider: str, model: str) -> PricingVersion:
        self._refresh()
        matches = [v for v in self._versions if v.provider == provider and v.model == model]
        if not matches:
            raise UnknownModelError(f"No pricing for {provider}/{model}. Add it via POST /pricing.")
        # Respect effective_from: a future-dated version is not current yet.
        effective = [v for v in matches if v.effective_from <= date.today()]
        if not effective:
            raise UnknownModelError(
                f"Pricing for {provider}/{model} exists but none is effective yet.")
        return max(effective, key=lambda v: v.version)

    def get_version(self, provider: str, model: str, version: int) -> PricingVersion:
        self._refresh()
        for v in self._versions:
            if (v.provider, v.model, v.version) == (provider, model, version):
                return v
        raise UnknownModelError(f"No pricing version {version} for {provider}/{model}.")

    def add_version(self, provider, model, input_per_1m, output_per_1m,
                    cached_input_per_1m=None, effective_from=None) -> PricingVersion:
        """Append a new version (persisted first, then cached). Old versions
        are never edited or deleted."""
        input_per_1m = validate_rate(input_per_1m, "input_per_1m")
        output_per_1m = validate_rate(output_per_1m, "output_per_1m")
        if cached_input_per_1m is not None:
            cached_input_per_1m = validate_rate(cached_input_per_1m, "cached_input_per_1m")
        if not provider or not model:
            raise ValueError("provider and model are required.")
        with self._lock:
            for _attempt in range(3):  # retry if a concurrent add took the number
                self._refresh()
                existing = [v.version for v in self._versions
                            if v.provider == provider and v.model == model]
                new = PricingVersion(
                    provider=provider, model=model,
                    version=(max(existing) + 1 if existing else 1),
                    input_per_1m=input_per_1m,
                    output_per_1m=output_per_1m,
                    cached_input_per_1m=cached_input_per_1m,
                    effective_from=effective_from or date.today(),
                )
                if self._sessions is None:
                    self._versions.append(new)
                    return new
                try:
                    with self._sessions() as s:
                        # Re-check inside the write transaction as well.
                        db_max = s.scalar(select(func.max(PricingVersionRow.version)).where(
                            PricingVersionRow.provider == provider,
                            PricingVersionRow.model == model))
                        if db_max is not None and db_max >= new.version:
                            continue
                        s.add(PricingVersionRow(
                            provider=new.provider, model=new.model, version=new.version,
                            input_per_1m=new.input_per_1m, output_per_1m=new.output_per_1m,
                            cached_input_per_1m=new.cached_input_per_1m,
                            effective_from=new.effective_from, currency=new.currency))
                        s.commit()
                except IntegrityError:
                    continue
                self._refresh()
                return new
            raise RuntimeError(f"Could not allocate a pricing version for {provider}/{model}.")

    def all_current(self):
        self._refresh()
        keys = {(v.provider, v.model) for v in self._versions}
        current = []
        for p, m in sorted(keys):
            try:
                current.append(self.current(p, m))
            except UnknownModelError:
                pass  # only future-dated pricing; not current yet
        return current

    def history(self, provider, model):
        self._refresh()
        return sorted([v for v in self._versions if v.provider == provider and v.model == model],
                      key=lambda v: v.version)
