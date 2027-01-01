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
    # Idempotency keys are scoped to the caller: two projects may reuse
    # the same key without colliding (NULL keys stay distinct).
    __table_args__ = (UniqueConstraint("tenant_id", "project_id", "user_id", "idempotency_key",
                                       name="uq_usage_logs_scoped_idempotency"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    provider: Mapped[str] = mapped_column(String(50), index=True)
    model: Mapped[str] = mapped_column(String(100), index=True)
    tenant_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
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
    idempotency_key: Mapped[str | None] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)


class Budget(Base):
    __tablename__ = "budgets"
    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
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
    tenant_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    project_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    user_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    amount_usd: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    status: Mapped[str] = mapped_column(String(30), default="reserved", index=True)  # "reconciliation_required" is 23 chars; PG enforces length, SQLite does not
    provider: Mapped[str | None] = mapped_column(String(50), nullable=True)
    model: Mapped[str | None] = mapped_column(String(100), nullable=True)
    pricing_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    usage_log_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), index=True)
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Alert(Base):
    __tablename__ = "alerts"
    # One alert per budget + period + threshold: monthly alerts reset
    # each period, and concurrent settlements cannot duplicate them.
    __table_args__ = (UniqueConstraint("tenant_id", "budget_id", "period_start", "threshold_pct",
                                       name="uq_alerts_budget_period_threshold"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(100), index=True, default="default")
    budget_id: Mapped[int] = mapped_column(Integer, index=True)
    period_start: Mapped[date] = mapped_column(Date, default=date.today, index=True)
    threshold_pct: Mapped[int] = mapped_column(Integer)     # 50 | 80 | 100
    spent_usd: Mapped[Decimal] = mapped_column(Numeric(18, 8))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


# Columns added after the first release; create_all does not alter existing
# tables, so add them in place for databases created by the MVP.
_ADDED_COLUMNS = {
    "usage_logs": {"reservation_id": "INTEGER", "idempotency_key": "VARCHAR(200)",
                   "tenant_id": "VARCHAR(100) DEFAULT 'default'"},
    "budgets": {"tenant_id": "VARCHAR(100) DEFAULT 'default'"},
    "budget_reservations": {"provider": "VARCHAR(50)", "model": "VARCHAR(100)",
                            "pricing_version": "INTEGER",
                            "tenant_id": "VARCHAR(100) DEFAULT 'default'"},
    "alerts": {"period_start": "DATE",
               "tenant_id": "VARCHAR(100) DEFAULT 'default'"},
}


def _drop_legacy_global_idempotency(engine, conn, insp):
    """Remove the pre-v0.2 GLOBAL unique on idempotency_key alone.

    It came from ``unique=True`` on the column, so it is a table
    constraint (SQLite auto-index / PostgreSQL *_key constraint), not
    the named index earlier migrations dropped — dropping that index
    left the constraint in place and scoped keys still collided across
    projects on upgraded databases.
    """
    if engine.dialect.name == "sqlite":
        legacy, rebuild = [], False
        for row in conn.execute(text("PRAGMA index_list(usage_logs)")).fetchall():
            name, unique, origin = row[1], row[2], row[3]
            if not unique:
                continue
            cols = [r[2] for r in conn.execute(
                text(f'PRAGMA index_info("{name}")')).fetchall()]
            if cols == ["idempotency_key"]:
                legacy.append(name)
                rebuild = rebuild or origin == "u"  # constraint-backed
        if not legacy:
            return
        if not rebuild:  # plain CREATE UNIQUE INDEX: droppable
            for name in legacy:
                conn.execute(text(f'DROP INDEX IF EXISTS "{name}"'))
            return
        # SQLite cannot drop a constraint: rebuild the table without it,
        # preserving columns/defaults/data and every other index; the
        # caller re-adds reservation + scoped-idempotency unique indexes.
        info = conn.execute(text("PRAGMA table_info(usage_logs)")).fetchall()
        pk_cols = [r[1] for r in info if r[5]]
        defs = []
        for _cid, name, ctype, notnull, default, pk in info:
            d = f'"{name}" {ctype or "TEXT"}'
            if pk and len(pk_cols) == 1:
                d += " PRIMARY KEY"
            if notnull:
                d += " NOT NULL"
            if default is not None:
                d += f" DEFAULT {default}"
            defs.append(d)
        if len(pk_cols) > 1:
            defs.append("PRIMARY KEY (" + ", ".join(f'"{c}"' for c in pk_cols) + ")")
        keep_indexes = [sql for name, sql in conn.execute(text(
            "SELECT name, sql FROM sqlite_master WHERE type='index' "
            "AND tbl_name='usage_logs' AND sql IS NOT NULL")).fetchall()
            if name not in legacy]
        col_list = ", ".join(f'"{r[1]}"' for r in info)
        conn.execute(text(
            f"CREATE TABLE usage_logs_new ({', '.join(defs)})"))
        conn.execute(text(
            f"INSERT INTO usage_logs_new ({col_list}) "
            f"SELECT {col_list} FROM usage_logs"))
        conn.execute(text("DROP TABLE usage_logs"))
        conn.execute(text("ALTER TABLE usage_logs_new RENAME TO usage_logs"))
        for sql in keep_indexes:
            conn.execute(text(sql))
    else:  # PostgreSQL etc.: drop the constraint / index by name
        constraints = insp.get_unique_constraints("usage_logs")
        constraint_names = {c["name"] for c in constraints}
        for c in constraints:
            if c["column_names"] == ["idempotency_key"] and c["name"]:
                conn.execute(text(
                    f'ALTER TABLE usage_logs DROP CONSTRAINT "{c["name"]}"'))
        for idx in insp.get_indexes("usage_logs"):
            if (idx["unique"] and idx["column_names"] == ["idempotency_key"]
                    and idx["name"] not in constraint_names):
                conn.execute(text(f'DROP INDEX IF EXISTS "{idx["name"]}"'))


def _drop_plain_index(engine, conn, table, name):
    """Drop the pre-tenant unique index/constraint of this name.
    Fresh DBs get the tenant-scoped constraint from create_all under
    the same name — that one must be kept (PostgreSQL refuses to drop
    its backing index anyway)."""
    if engine.dialect.name == "sqlite":
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name=:n"),
            {"n": name}).fetchone()
        if row and row[0] and "tenant_id" not in row[0]:
            conn.execute(text(f'DROP INDEX IF EXISTS "{name}"'))
    else:
        row = conn.execute(text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conname=:n"), {"n": name}).fetchone()
        if row:
            if "tenant_id" not in row[0]:
                conn.execute(text(
                    f'ALTER TABLE {table} DROP CONSTRAINT "{name}"'))
        else:
            conn.execute(text(f'DROP INDEX IF EXISTS "{name}"'))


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
        if insp.has_table("usage_logs"):
            conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_usage_logs_reservation_id "
                "ON usage_logs (reservation_id)"))
            # v0.2: idempotency scoped to caller; remove the old global
            # unique constraint/index (not just the named index).
            _drop_legacy_global_idempotency(engine, conn, insp)
            # v0.5 tenant isolation: pre-existing rows belong to the
            # "default" tenant; idempotency scope gains tenant_id so two
            # tenants may reuse project/user/key without colliding.
            conn.execute(text(
                "UPDATE usage_logs SET tenant_id='default' "
                "WHERE tenant_id IS NULL"))
            _drop_plain_index(engine, conn, "usage_logs", "uq_usage_logs_scoped_idempotency")
            conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_usage_logs_tenant_idempotency "
                "ON usage_logs (tenant_id, project_id, user_id, idempotency_key)"))
        if engine.dialect.name == "postgresql" and insp.has_table("budget_reservations"):
            # status was VARCHAR(20) but 'reconciliation_required' needs 23;
            # SQLite ignored the length, PostgreSQL rejects the update.
            conn.execute(text(
                "ALTER TABLE budget_reservations "
                "ALTER COLUMN status TYPE VARCHAR(30)"))
        for _t in ("budgets", "budget_reservations", "alerts"):
            if insp.has_table(_t):
                conn.execute(text(
                    f"UPDATE {_t} SET tenant_id='default' WHERE tenant_id IS NULL"))
        if insp.has_table("alerts"):
            # Backfill period_start from created_at, dedupe, then enforce.
            rows = conn.execute(text(
                "SELECT id, budget_id, threshold_pct, period_start, created_at "
                "FROM alerts ORDER BY id")).fetchall()
            seen = set()
            for rid, bid, thr, pstart, created in rows:
                if pstart is None:
                    pstart = str(created)[:10] if created else date.today().isoformat()
                    conn.execute(text("UPDATE alerts SET period_start=:p WHERE id=:i"),
                                 {"p": pstart, "i": rid})
                key = (bid, str(pstart)[:10], thr)
                if key in seen:
                    conn.execute(text("DELETE FROM alerts WHERE id=:i"), {"i": rid})
                seen.add(key)
            _drop_plain_index(engine, conn, "alerts", "uq_alerts_budget_period_threshold")
            conn.execute(text(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_alerts_tenant_budget_period_threshold "
                "ON alerts (tenant_id, budget_id, period_start, threshold_pct)"))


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
