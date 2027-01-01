"""Persistence: SQLAlchemy. PostgreSQL in production (DATABASE_URL),
SQLite by default so the demo/tests run with zero setup.
"""
import os
import re
import threading
from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import (Boolean, CheckConstraint, Date, DateTime, Integer, Numeric, String,
                        Text, UniqueConstraint, create_engine, event, inspect, text)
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
    # One budget per tenant+scope+period: duplicates made enforcement
    # ambiguous (which limit applies?). set_budget upserts this row.
    __table_args__ = (UniqueConstraint(
        "tenant_id", "scope", "scope_id", "period",
        name="uq_budgets_tenant_scope_period"),)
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


class ApiKey(Base):
    """DB-backed API key (v0.6). Only the SHA-256 hash of a high-entropy
    random secret is stored; plaintext is returned once at creation.
    key_id is the public lookup identifier embedded in the presented
    key (lct_<key_id>.<secret>), so auth is one indexed lookup + a
    constant-time hash comparison. The row is the authority for
    tenant/role/projects — never client-supplied values."""
    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint("role IN ('user','admin')", name="ck_api_keys_role"),
        CheckConstraint("length(tenant_id) > 0", name="ck_api_keys_tenant"),
        CheckConstraint("length(principal_id) > 0", name="ck_api_keys_principal"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    key_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    tenant_id: Mapped[str] = mapped_column(String(100), index=True)
    principal_id: Mapped[str] = mapped_column(String(100), index=True)
    role: Mapped[str] = mapped_column(String(10))
    projects: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_by: Mapped[str] = mapped_column(String(100), default="admin")


# Columns added after the first release; create_all does not alter existing
# tables, so add them in place for databases created by the MVP.
_ADDED_COLUMNS = {
    "usage_logs": {"reservation_id": "INTEGER", "idempotency_key": "VARCHAR(200)",
                   "tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL"},
    "budgets": {"tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL"},
    "budget_reservations": {"provider": "VARCHAR(50)", "model": "VARCHAR(100)",
                            "pricing_version": "INTEGER",
                            "tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL"},
    "alerts": {"period_start": "DATE",
               "tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL"},
}


# --- SQLite table rebuild preserving the original definition ---------
# Rebuilding from PRAGMA table_info alone silently loses foreign keys,
# CHECK/UNIQUE constraints and column collations; recreating only plain
# indexes loses triggers. So rebuilds start from the original
# CREATE TABLE sql, transform it, and recreate indexes + triggers.

def _sqlite_split_top_level(body):
    """Split a CREATE TABLE body on top-level commas (quote/paren aware)."""
    parts, depth, quote, start = [], 0, None, 0
    i = 0
    while i < len(body):
        ch = body[i]
        if quote:
            if ch == quote:
                if body[i + 1:i + 2] == quote:  # escaped '' or ""
                    i += 1
                else:
                    quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:i]); start = i + 1
        i += 1
    parts.append(body[start:])
    return parts


def _sqlite_transform_table_sql(sql, table, transform_segment):
    """Rename table to <table>_new, applying transform_segment to each
    top-level definition; a segment returning None is dropped.
    Everything else (FKs, CHECKs, PK, WITHOUT ROWID/STRICT) is kept
    verbatim from the original definition."""
    m = re.match(r"(?is)\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
                 r"(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[\w]+)"
                 r"(?:\s*\.\s*(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[\w]+))?\s*\(",
                 sql)
    if not m:
        raise RuntimeError(f"cannot parse CREATE TABLE for {table}")
    open_paren = m.end() - 1
    depth, quote, i = 0, None, open_paren
    while i < len(sql):
        ch = sql[i]
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"`":
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        i += 1
    body, suffix = sql[open_paren + 1:i], sql[i + 1:]
    segments = [transform_segment(seg)
                for seg in _sqlite_split_top_level(body)]
    segments = [seg for seg in segments if seg is not None]
    return (f'CREATE TABLE "{table}_new" ('
            + ", ".join(seg.strip() for seg in segments) + ")" + suffix)


def _sqlite_rebuild_table(conn, table, new_sql, drop_indexes=()):
    """Swap in new_sql (for <table>_new), preserving rows, plain
    indexes and triggers. Constraint-backed auto-indexes travel with
    the table definition itself."""
    keep = conn.execute(text(
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE tbl_name=:t AND type IN ('index','trigger') "
        "AND sql IS NOT NULL"), {"t": table}).fetchall()
    # Generated columns (hidden 2/3) cannot be inserted into.
    cols = [r[1] for r in conn.execute(
        text(f"PRAGMA table_xinfo({table})")).fetchall() if r[6] == 0]
    col_list = ", ".join(f'"{c}"' for c in cols)
    # v0.5.3: DROP TABLE on a parent fires ON DELETE CASCADE in child
    # tables when FK enforcement is on, silently deleting child rows
    # (defer_foreign_keys does NOT prevent this). Enforcement can only
    # be toggled outside a transaction, so _migrate disables it before
    # BEGIN and restores it after COMMIT (SQLite's documented table-
    # rebuild procedure). Fail closed rather than cascade-delete.
    if conn.execute(text("PRAGMA foreign_keys")).scalar():
        raise RuntimeError(
            "refusing SQLite table rebuild with PRAGMA foreign_keys=ON: "
            "DROP TABLE would cascade-delete child rows; disable FK "
            "enforcement before the migration transaction")
    conn.execute(text("PRAGMA defer_foreign_keys=ON"))
    conn.execute(text(new_sql))
    conn.execute(text(f"INSERT INTO {table}_new ({col_list}) "
                      f"SELECT {col_list} FROM {table}"))
    conn.execute(text(f"DROP TABLE {table}"))
    conn.execute(text(f"ALTER TABLE {table}_new RENAME TO {table}"))
    for _type, name, sql in keep:
        if name not in drop_indexes:
            conn.execute(text(sql))


def _segment_column(seg):
    m = re.match(r'\s*(?:"([^"]+)"|`([^`]+)`|\[([^\]]+)\]|(\w+))', seg)
    return next((g for g in m.groups() if g), "").lower() if m else ""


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
        # SQLite cannot drop a constraint: rebuild from the original
        # definition without the global unique, preserving FKs,
        # CHECKs, other constraints, indexes and triggers; the caller
        # re-adds reservation + scoped-idempotency unique indexes.
        def strip_global_unique(seg):
            stripped = seg.strip()
            if re.match(r"(?is)(CONSTRAINT\s+\S+\s+)?UNIQUE\s*\(\s*"
                        r'"?idempotency_key"?\s*\)\s*$', stripped):
                return None  # table-level UNIQUE(idempotency_key)
            if _segment_column(seg) == "idempotency_key":
                seg = re.sub(r"(?i)\bUNIQUE\b(\s+ON\s+CONFLICT\s+\w+)?",
                             "", seg, count=1)
            return seg
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='usage_logs'")).fetchone()
        _sqlite_rebuild_table(
            conn, "usage_logs",
            _sqlite_transform_table_sql(row[0], "usage_logs",
                                        strip_global_unique),
            drop_indexes=set(legacy))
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
            "WHERE conname=:n "
            "AND connamespace = current_schema()::regnamespace"), {"n": name}).fetchone()
        if row:
            if "tenant_id" not in row[0]:
                conn.execute(text(
                    f'ALTER TABLE {table} DROP CONSTRAINT "{name}"'))
        else:
            conn.execute(text(f'DROP INDEX IF EXISTS "{name}"'))


_TENANT_TABLES = ("usage_logs", "budgets", "budget_reservations", "alerts")


def _unique_sets(engine, conn, table):
    """[(name, (cols...), is_constraint)] for unique constraints/indexes."""
    out = []
    if engine.dialect.name == "sqlite":
        for row in conn.execute(text(f"PRAGMA index_list({table})")).fetchall():
            name, unique, origin = row[1], row[2], row[3]
            if not unique:
                continue
            cols = tuple(r[2] for r in conn.execute(
                text(f'PRAGMA index_info("{name}")')).fetchall())
            out.append((name, cols, origin == "u"))
    else:
        for name, cols in conn.execute(text(
                "SELECT c.conname, array_agg(a.attname ORDER BY k.ord) "
                "FROM pg_constraint c "
                "JOIN LATERAL unnest(c.conkey) WITH ORDINALITY k(attnum, ord) ON true "
                "JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum "
                f"WHERE c.conrelid = '{table}'::regclass AND c.contype = 'u' "
                "GROUP BY c.conname")).fetchall():
            out.append((name, tuple(cols), True))
        for name, cols in conn.execute(text(
                "SELECT idx.relname, array_agg(a.attname ORDER BY k.ord) "
                "FROM pg_index i JOIN pg_class idx ON idx.oid = i.indexrelid "
                "JOIN LATERAL unnest(string_to_array(i.indkey::text, ' ')::int[]) "
                "WITH ORDINALITY k(attnum, ord) ON true "
                "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
                f"WHERE i.indrelid = '{table}'::regclass AND i.indisunique "
                "AND NOT EXISTS (SELECT 1 FROM pg_constraint c "
                "WHERE c.conindid = i.indexrelid) "
                "GROUP BY idx.relname")).fetchall():
            out.append((name, tuple(cols), False))
    return out


def _ensure_unique(engine, conn, table, index_name, cols):
    """Create unique index only if no equivalent constraint/index exists;
    drop a redundant plain index when a constraint already covers it
    (fresh v0.5 DBs got both)."""
    cols = tuple(cols)
    sets = _unique_sets(engine, conn, table)
    covering = [(n, is_c) for n, c, is_c in sets if c == cols]
    if any(is_c for _n, is_c in covering):
        for name, is_c in covering:
            if not is_c:  # redundant duplicate of the constraint
                conn.execute(text(f'DROP INDEX IF EXISTS "{name}"'))
        return
    if covering:
        return  # plain unique index already enforces it
    conn.execute(text(
        f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} "
        f"ON {table} ({', '.join(cols)})"))


def _dedupe_budgets(conn):
    """One budget per tenant+scope+period. Pre-v0.5.1 duplicates: keep
    the most recently set row (max id, matching set_budget upsert
    semantics), repoint its alerts, delete the superseded rows."""
    rows = conn.execute(text(
        "SELECT id, tenant_id, scope, scope_id, period FROM budgets "
        "ORDER BY id")).fetchall()
    keep = {}
    for rid, tenant, scope, scope_id, period in rows:
        keep[(tenant, scope, scope_id, period)] = rid  # last wins
    keep_ids = set(keep.values())
    for rid, tenant, scope, scope_id, period in rows:
        if rid not in keep_ids:
            winner = keep[(tenant, scope, scope_id, period)]
            conn.execute(text(
                "UPDATE alerts SET budget_id=:w WHERE budget_id=:i"),
                {"w": winner, "i": rid})
            conn.execute(text("DELETE FROM budgets WHERE id=:i"), {"i": rid})


def _sqlite_enforce_tenant_not_null(conn, table):
    """SQLite cannot ALTER COLUMN SET NOT NULL: rebuild if nullable,
    starting from the original CREATE TABLE so foreign keys, CHECK /
    UNIQUE constraints, indexes and triggers all survive. Runs last
    in migration so plain unique indexes (the migrated-DB
    enforcement) are recreated by the rebuild."""
    info = conn.execute(text(f"PRAGMA table_info({table})")).fetchall()
    tenant = [r for r in info if r[1] == "tenant_id"]
    if not tenant or tenant[0][3]:  # absent or already NOT NULL
        return
    def make_not_null(seg):
        if _segment_column(seg) == "tenant_id":
            if not re.search(r"(?i)\bNOT\s+NULL\b", seg):
                if not re.search(r"(?i)\bDEFAULT\b", seg):
                    seg = seg.rstrip() + " DEFAULT 'default'"
                seg = seg.rstrip() + " NOT NULL"
        return seg
    row = conn.execute(text(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=:t"),
        {"t": table}).fetchone()
    _sqlite_rebuild_table(
        conn, table,
        _sqlite_transform_table_sql(row[0], table, make_not_null))

def _migrate_txn(engine, conn, insp):
    """Migration body; caller owns the transaction (and, for SQLite,
    the foreign_keys pragma dance around it)."""
    for table, columns in _ADDED_COLUMNS.items():
        if not insp.has_table(table):
            continue
        existing = {c["name"] for c in insp.get_columns(table)}
        for name, ddl in columns.items():
            if name not in existing:
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}"))
    # v0.5 tenant backfill (v0.5.1: before NOT NULL enforcement).
    for table in _TENANT_TABLES:
        if insp.has_table(table):
            conn.execute(text(
                f"UPDATE {table} SET tenant_id='default' "
                "WHERE tenant_id IS NULL"))
    if insp.has_table("budgets"):
        _dedupe_budgets(conn)
    if insp.has_table("usage_logs"):
        _ensure_unique(engine, conn, "usage_logs",
                       "uq_usage_logs_reservation_id", ("reservation_id",))
        # v0.2: idempotency scoped to caller; remove the old global
        # unique constraint/index (not just the named index).
        _drop_legacy_global_idempotency(engine, conn, insp)
        _drop_plain_index(engine, conn, "usage_logs", "uq_usage_logs_scoped_idempotency")
        _ensure_unique(
            engine, conn, "usage_logs", "uq_usage_logs_tenant_idempotency",
            ("tenant_id", "project_id", "user_id", "idempotency_key"))
    if engine.dialect.name == "postgresql" and insp.has_table("budget_reservations"):
        # status was VARCHAR(20) but 'reconciliation_required' needs 23;
        # SQLite ignored the length, PostgreSQL rejects the update.
        conn.execute(text(
            "ALTER TABLE budget_reservations "
            "ALTER COLUMN status TYPE VARCHAR(30)"))
    if insp.has_table("alerts"):
        # Backfill period_start from created_at, dedupe, then enforce.
        rows = conn.execute(text(
            "SELECT id, tenant_id, budget_id, threshold_pct, period_start, "
            "created_at FROM alerts ORDER BY id")).fetchall()
        seen = set()
        for rid, tenant, bid, thr, pstart, created in rows:
            if pstart is None:
                pstart = str(created)[:10] if created else date.today().isoformat()
                conn.execute(text("UPDATE alerts SET period_start=:p WHERE id=:i"),
                             {"p": pstart, "i": rid})
            key = (tenant, bid, str(pstart)[:10], thr)
            if key in seen:
                conn.execute(text("DELETE FROM alerts WHERE id=:i"), {"i": rid})
            seen.add(key)
        _drop_plain_index(engine, conn, "alerts", "uq_alerts_budget_period_threshold")
        _ensure_unique(
            engine, conn, "alerts", "uq_alerts_tenant_budget_period_threshold",
            ("tenant_id", "budget_id", "period_start", "threshold_pct"))
    if insp.has_table("budgets"):
        _ensure_unique(
            engine, conn, "budgets", "uq_budgets_tenant_scope_period_idx",
            ("tenant_id", "scope", "scope_id", "period"))
    # v0.5.1: tenant_id NOT NULL on upgraded DBs too (fresh DBs
    # already have it from the model). Backfill above ran first.
    for table in _TENANT_TABLES:
        if not insp.has_table(table):
            continue
        if engine.dialect.name == "postgresql":
            conn.execute(text(
                f"ALTER TABLE {table} ALTER COLUMN tenant_id SET NOT NULL"))
        elif engine.dialect.name == "sqlite":
            _sqlite_enforce_tenant_not_null(conn, table)


def _migrate(engine):
    insp = inspect(engine)
    if engine.dialect.name != "sqlite":
        with engine.begin() as conn:
            _migrate_txn(engine, conn, insp)
        return
    # SQLite documented rebuild procedure (v0.5.3): foreign_keys can
    # only be toggled outside a transaction, and DROP TABLE on a
    # parent cascade-deletes children while it is ON. So: OFF before
    # BEGIN (autocommit), migrate in one transaction, foreign_key_check
    # before COMMIT (fail/rollback only on violations the migration
    # itself introduced; pre-existing orphans are not silently fixed
    # or allowed to brick startup), then restore enforcement ON.
    with engine.connect() as conn:
        ac = conn.execution_options(isolation_level="AUTOCOMMIT")
        ac.execute(text("PRAGMA foreign_keys=OFF"))
        if ac.execute(text("PRAGMA foreign_keys")).scalar():
            raise RuntimeError("could not disable SQLite foreign_keys "
                               "before migration; refusing to rebuild")
        if conn.in_transaction():  # pragma reads autobegin; clear it
            conn.rollback()
        # v0.5.4: AUTOCOMMIT set above persists on the shared DBAPI
        # connection, so conn.begin() was NOT a real transaction and a
        # mid-migration failure left earlier statements committed
        # (reproduced). Restore a transactional isolation level before
        # BEGIN so the whole migration commits or rolls back as one.
        txn = conn.execution_options(isolation_level="SERIALIZABLE")
        try:
            with txn.begin():
                dbapi = txn.connection.dbapi_connection
                if dbapi.isolation_level is None:  # still AUTOCOMMIT
                    raise RuntimeError(
                        "SQLite migration connection is in AUTOCOMMIT; "
                        "refusing to migrate without atomicity")
                # v0.5.5: isolation_level alone does not prove a real
                # transaction. Python sqlite3 legacy transaction
                # control implicitly BEGINs only before DML, not DDL,
                # and SQLAlchemy's pysqlite dialect defers to it — so
                # on a genuinely old schema the first
                # ALTER TABLE ADD COLUMN executed with
                # dbapi.in_transaction == False and survived rollback
                # (reproduced). Start the DBAPI transaction explicitly
                # (IMMEDIATE takes the write lock up front) before any
                # migration DDL; SQLAlchemy commit/rollback then act
                # on this same real transaction.
                if not dbapi.in_transaction:
                    txn.exec_driver_sql("BEGIN IMMEDIATE")
                if not dbapi.in_transaction:
                    raise RuntimeError(
                        "SQLite migration transaction did not start; "
                        "refusing to run DDL outside a transaction")
                before = {tuple(r) for r in txn.execute(
                    text("PRAGMA foreign_key_check")).fetchall()}
                _migrate_txn(engine, txn, insp)
                after = {tuple(r) for r in txn.execute(
                    text("PRAGMA foreign_key_check")).fetchall()}
                introduced = after - before
                if introduced:
                    raise RuntimeError(
                        "migration introduced foreign key violations: "
                        f"{sorted(introduced)!r}; rolling back")
        finally:
            if conn.in_transaction():
                conn.rollback()
            ac.execute(text("PRAGMA foreign_keys=ON"))
            if not ac.execute(text("PRAGMA foreign_keys")).scalar():
                raise RuntimeError("could not restore SQLite "
                                   "foreign_keys=ON after migration")


# Serialises create_all+migrate within a process; PostgreSQL advisory
# lock (below) serialises across processes/workers.
_INIT_LOCK = threading.Lock()
_MIGRATION_LOCK_KEY = 727272001


def make_session_factory(database_url: str | None = None):
    url = database_url or os.getenv("DATABASE_URL", "sqlite:///./llm_cost_tracker.db")
    connect_args = ({"check_same_thread": False, "timeout": 30}
                    if url.startswith("sqlite") else {})
    kwargs = {}
    if ":memory:" in url:  # one shared connection, else each thread sees an empty DB
        from sqlalchemy.pool import StaticPool
        kwargs["poolclass"] = StaticPool
    engine = create_engine(url, connect_args=connect_args, **kwargs)
    if engine.dialect.name == "sqlite":
        # SQLite FK enforcement is per-connection and off by default;
        # enable it on every app connection (v0.5.3). _migrate turns
        # it off only around its rebuild transaction, then restores ON.
        @event.listens_for(engine, "connect")
        def _sqlite_fk_on(dbapi_conn, _record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    with _INIT_LOCK:
        if engine.dialect.name == "postgresql":
            # Multi-worker startup: only one process runs DDL/migration;
            # others wait, then see the finished schema. Session-level
            # advisory lock on a dedicated connection, held across
            # create_all + _migrate, released explicitly.
            with engine.connect() as lock_conn:
                lock_conn.execute(text(
                    "SELECT pg_advisory_lock(:k)"), {"k": _MIGRATION_LOCK_KEY})
                lock_conn.commit()
                try:
                    Base.metadata.create_all(engine)
                    _migrate(engine)
                finally:
                    lock_conn.execute(text(
                        "SELECT pg_advisory_unlock(:k)"),
                        {"k": _MIGRATION_LOCK_KEY})
                    lock_conn.commit()
        else:
            Base.metadata.create_all(engine)
            _migrate(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)
