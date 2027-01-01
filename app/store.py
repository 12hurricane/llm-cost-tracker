"""Persistence: SQLAlchemy. PostgreSQL in production (DATABASE_URL),
SQLite by default so the demo/tests run with zero setup.
"""
import os
from datetime import datetime, timezone
from decimal import Decimal

from sqlalchemy import Boolean, DateTime, Integer, Numeric, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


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
    """Pre-request hold on budget (FR-13). reserved -> settled|released."""
    __tablename__ = "budget_reservations"
    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    user_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    amount_usd: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    status: Mapped[str] = mapped_column(String(20), default="reserved", index=True)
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


def make_session_factory(database_url: str | None = None):
    url = database_url or os.getenv("DATABASE_URL", "sqlite:///./llm_cost_tracker.db")
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    kwargs = {}
    if ":memory:" in url:  # one shared connection, else each thread sees an empty DB
        from sqlalchemy.pool import StaticPool
        kwargs["poolclass"] = StaticPool
    engine = create_engine(url, connect_args=connect_args, **kwargs)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)
