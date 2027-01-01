"""Persistence: SQLAlchemy. PostgreSQL in production (DATABASE_URL),
SQLite by default so the demo/tests run with zero setup.
"""
import os
from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import (Boolean, Date, DateTime, Integer, Numeric, String,
                        UniqueConstraint, create_engine, inspect, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class PricingVersionRow(Base):
    """Persisted pricing version. Rows are append-only: a price change is a
    new row, never an edit, so history survives restarts forever."""
    __tablename__ = "pricing_versions"
    __table_args__ = (UniqueConstraint("provider", "model", "version",
                                       name="uq_pricing_provider_model_version"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(50), index=True)
    model: Mapped[str] = mapped_column(String(100), index=True)
    version: Mapped[int] = mapped_column(Integer)
    input_per_1m: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    output_per_1m: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    cached_input_per_1m: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    effective_from: Mapped[date] = mapped_column(Date, default=date(2026, 1, 1))
    currency: Mapped[str] = mapped_column(String(3), default="USD")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class UsageLog(Base):
    __tablename__ = "usage_logs"
    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(50), index=True)
    model: Mapped[str] = mapped_column(String(100), index=True)
    project_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    user_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    # Actual, provider-reported usage (source of truth)
    input_tokens: Mapped[int] = mapped_column(Integer)
    output_tokens: Mapped[int] = mapped_column(Integer)
    cached_input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    actual_cost: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    # Pre-request estimate, kept so estimate-vs-actual can be compared
    estimated_input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_cost: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    # Critical: the pricing version this cost was calculated with, forever.
    pricing_version: Mapped[int] = mapped_column(Integer)
    # Idempotency: one usage log per reservation / per caller-supplied key.
    # Unique in the DB, so a retried settlement cannot double-count spend.
    reservation_id: Mapped[int | None] = mapped_column(Integer, nullable=True, unique=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True, unique=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)


class Budget(Base):
    __tablename__ = "budgets"
    id: Mapped[int] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(20))          # "project" | "user"
    scope_id: Mapped[str] = mapped_column(String(100), index=True)
    period: Mapped[str] = mapped_column(String(20), default="monthly")  # daily|monthly
    limit_usd: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    hard_limit: Mapped[bool] = mapped_column(Boolean, default=False)


class BudgetReservation(Base):
    """Pre-request hold on budget (FR-13). reserved -> settled|released.

    Pins provider/model/pricing_version at reserve time: settlement must
    price actual usage with that exact version, even if pricing changes
    while the provider request is in flight.
    """
    __tablename__ = "budget_reservations"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    user_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    amount_usd: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    status: Mapped[str] = mapped_column(String(20), default="reserved", index=True)
    provider: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    pricing_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    usage_log_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[int] = mapped_column(primary_key=True)
    budget_id: Mapped[int] = mapped_column(Integer, index=True)
    threshold_pct: Mapped[int] = mapped_column(Integer)     # 50 | 80 | 100
    spent_usd: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


# Columns added after the first release; create_all does not alter existing
# tables, so add them in place for databases created by the MVP.
_ADDED_COLUMNS = {
    "usage_logs": {"reservation_id": "INTEGER", "idempotency_key": "VARCHAR(200)"},
    "budget_reservations": {"provider": "VARCHAR(50)", "model": "VARCHAR(100)",
                            "pricing_version": "INTEGER"},
}


def _migrate(engine):
    insp = inspect(engine)
    with engine.begin() as conn:
        for table, columns in _ADDED_COLUMNS.items():
            if not insp.has_table(table):
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            for name, ddl in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
        # Unique indexes enforce idempotency also on migrated tables
        # (NULLs stay distinct, so unkeyed logs are unaffected).
        for idx, table, col in (
                ("uq_usage_logs_reservation_id", "usage_logs", "reservation_id"),
                ("uq_usage_logs_idempotency_key", "usage_logs", "idempotency_key")):
            if insp.has_table(table):
                conn.execute(text(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {idx} ON {table} ({col})"))


def make_session_factory(database_url: str | None = None):
    url = database_url or os.getenv("DATABASE_URL", "sqlite:///./llm_cost_tracker.db")
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    kwargs = {}
    if ":memory:" in url:  # one shared connection, else each thread sees an empty DB
        from sqlalchemy.pool import StaticPool
        kwargs["poolclass"] = StaticPool
    engine = create_engine(url, connect_args=connect_args, **kwargs)
    Base.metadata.create_all(engine)
    _migrate(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)
