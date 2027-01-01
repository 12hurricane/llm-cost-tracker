"""Persistence: SQLAlchemy. PostgreSQL in production (DATABASE_URL),
SQLite by default so the demo/tests run with zero setup.
"""
import hashlib
import json
import os
import re
import threading
from datetime import date, datetime, timezone
from decimal import Decimal

from sqlalchemy import (BigInteger, Boolean, CheckConstraint, Date, DateTime,
                        ForeignKeyConstraint, Integer, Numeric, String, Text,
                        UniqueConstraint,
                        create_engine, event, inspect, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


# Bounded reconciliation reason codes (v0.9.2). Operators get a safe,
# structured cause without persisting raw exception messages, prompts,
# provider bodies, headers, or credential material.
RECONCILIATION_REASON_CODES = (
    "provider_timeout",
    "connection_error",
    "provider_server_error",
    "unknown_provider_outcome",
    "settlement_failure",
    "reconciliation_update_failure",
)


# --- v0.9.5 audit hash chain -------------------------------------------
# Threat model: ordinary application users cannot modify audit rows
# (no update/delete endpoint), but a privileged DB operator could.
# Each event carries a global sequence, the previous event's hash and
# its own SHA-256 over a canonical encoding of every stored field, and
# a singleton head row pins the latest (sequence, hash). Modifying,
# deleting, reordering or inserting an event breaks verification.
# LIMIT: this is tamper-EVIDENCE, not tamper-proofing — an operator
# who can rewrite the whole table AND the head row can recompute a
# self-consistent chain. Detecting that requires anchoring the head
# hash outside the database (see README v0.9.5); no external
# infrastructure is added here.
AUDIT_GENESIS_HASH = "0" * 64

def _audit_created_iso(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:  # SQLite drops tz; stored values are UTC
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()

def audit_event_hash(sequence, prev_hash, event_type, key_id, tenant_id,
                     principal_id, role, actor_id, detail, created_at):
    """SHA-256 over the canonical event encoding. `detail` may be a
    dict or its stored JSON text; unparseable stored detail hashes as
    a raw marker so verification fails instead of raising."""
    if isinstance(detail, str):
        try:
            detail = json.loads(detail or "{}")
        except Exception:
            detail = {"__unparseable__": detail}
    payload = {
        "sequence": int(sequence), "prev_hash": prev_hash,
        "event_type": event_type, "key_id": key_id,
        "tenant_id": tenant_id, "principal_id": principal_id,
        "role": role, "actor_id": actor_id, "detail": detail,
        "created_at": _audit_created_iso(created_at),
    }
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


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
    __table_args__ = (
        UniqueConstraint("tenant_id", "project_id", "user_id", "idempotency_key",
                         name="uq_usage_logs_scoped_idempotency"),
        # Referenced by budget_reservations' composite tenant FK.
        UniqueConstraint("tenant_id", "id", name="uq_usage_logs_tenant_id"),
        # v0.8: a usage log may only reference a reservation of the
        # SAME tenant (NULL reservation_id = direct log, unchecked).
        ForeignKeyConstraint(
            ["tenant_id", "reservation_id"],
            ["budget_reservations.tenant_id", "budget_reservations.id"],
            name="fk_usage_logs_tenant_reservation"),
    )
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
    __table_args__ = (
        UniqueConstraint("tenant_id", "scope", "scope_id", "period",
                         name="uq_budgets_tenant_scope_period"),
        # Referenced by alerts' composite tenant FK.
        UniqueConstraint("tenant_id", "id", name="uq_budgets_tenant_id"),
    )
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
    __table_args__ = (
        # Referenced by usage_logs' composite tenant FK.
        UniqueConstraint("tenant_id", "id",
                         name="uq_budget_reservations_tenant_id"),
        # v0.8: settlement may only point at a usage log of the SAME
        # tenant (NULL usage_log_id = not settled, unchecked).
        ForeignKeyConstraint(
            ["tenant_id", "usage_log_id"],
            ["usage_logs.tenant_id", "usage_logs.id"],
            name="fk_budget_reservations_tenant_usage"),
        CheckConstraint(
            "reconciliation_reason_code IS NULL OR "
            "reconciliation_reason_code IN ('provider_timeout',"
            "'connection_error','provider_server_error',"
            "'unknown_provider_outcome','settlement_failure',"
            "'reconciliation_update_failure')",
            name="ck_budget_reservations_reconciliation_reason"),
        CheckConstraint(
            "reconciliation_attempt_count IS NOT NULL AND "
            "reconciliation_attempt_count >= 0",
            name="ck_budget_reservations_reconciliation_attempts"),
        CheckConstraint(
            "(reconciliation_reason_code IS NULL OR "
            "(reconciliation_required_at IS NOT NULL AND "
            "reconciliation_attempt_count > 0)) AND "
            "(reconciliation_required_at IS NULL OR "
            "reconciliation_attempt_count > 0)",
            name="ck_budget_reservations_reconciliation_metadata"),
    )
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
    # v0.9.2 reconciliation metadata. required_at is the FIRST time
    # the hold entered reconciliation_required; reason_code is the
    # latest bounded cause; attempt_count counts mark attempts.
    # Preserved after settlement/confirmed release as history.
    reconciliation_required_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True)
    reconciliation_reason_code: Mapped[str | None] = mapped_column(
        String(40), nullable=True)
    reconciliation_attempt_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False)


class Alert(Base):
    __tablename__ = "alerts"
    # One alert per budget + period + threshold: monthly alerts reset
    # each period, and concurrent settlements cannot duplicate them.
    __table_args__ = (
        UniqueConstraint("tenant_id", "budget_id", "period_start", "threshold_pct",
                         name="uq_alerts_budget_period_threshold"),
        # v0.8: an alert may only reference a budget of the SAME
        # tenant; deleting that budget cascades to its alerts.
        ForeignKeyConstraint(
            ["tenant_id", "budget_id"], ["budgets.tenant_id", "budgets.id"],
            name="fk_alerts_tenant_budget", ondelete="CASCADE"),
    )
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


class ApiKeyAuditEvent(Base):
    """Append-only API-key audit trail (v0.8).

    One row per lifecycle/auth event, written in the SAME transaction
    as the create/revoke/rotate it records (auth events are sampled,
    see app/apikeys.py). Never contains the secret or its hash —
    key_id is the public identifier. Deliberately NO foreign key to
    api_keys: the trail must survive deletion of a key row, and
    failed-auth events reference the presented key_id. There is no
    update/delete endpoint; rows are only ever inserted and read.
    """
    __tablename__ = "api_key_audit_events"
    __table_args__ = (
        CheckConstraint(
            "event_type IN ('created','revoked','rotated',"
            "'auth_succeeded','auth_failed')",
            name="ck_api_key_audit_event_type"),
        # v0.8.1: audit rows must carry a real identity (defence in
        # depth behind app/apikeys._audit validation).
        CheckConstraint("role IN ('user','admin')",
                        name="ck_api_key_audit_role"),
        CheckConstraint("length(key_id) > 0 AND length(tenant_id) > 0 "
                        "AND length(principal_id) > 0 "
                        "AND length(actor_id) > 0",
                        name="ck_api_key_audit_identity"),
        # v0.9.5 hash chain (see AUDIT_GENESIS_HASH above).
        UniqueConstraint("sequence", name="uq_api_key_audit_sequence"),
        CheckConstraint("sequence > 0 AND length(prev_hash) = 64 "
                        "AND length(event_hash) = 64",
                        name="ck_api_key_audit_chain"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    event_type: Mapped[str] = mapped_column(String(30), index=True)
    key_id: Mapped[str] = mapped_column(String(32), index=True)
    tenant_id: Mapped[str] = mapped_column(String(100), index=True)
    principal_id: Mapped[str] = mapped_column(String(100), index=True)
    role: Mapped[str] = mapped_column(String(10))
    actor_id: Mapped[str] = mapped_column(String(100), index=True)
    detail: Mapped[str] = mapped_column(Text, default="{}")  # JSON, no secrets
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc),
        index=True)
    # Hash-chain position/linkage; assigned under the head-row lock in
    # app/apikeys._audit, atomically with the recorded operation.
    sequence: Mapped[int] = mapped_column(BigInteger)
    prev_hash: Mapped[str] = mapped_column(String(64))
    event_hash: Mapped[str] = mapped_column(String(64))


class AuditChainHead(Base):
    """Singleton (id=1) pin of the audit chain tip (v0.9.5).

    Appends lock this row (SELECT ... FOR UPDATE) before assigning a
    sequence, so concurrent writers on PostgreSQL serialise and can
    never fork the chain or reuse a sequence; on SQLite the write
    lock + bounded retry do the same. Verification compares the
    recomputed tip against this row, so truncating the last events
    is detected unless the head is also rewritten (documented
    limit: anchor the head hash externally to detect that)."""
    __tablename__ = "api_key_audit_chain_head"
    __table_args__ = (
        CheckConstraint("id = 1 AND last_sequence >= 0 "
                        "AND length(last_hash) = 64",
                        name="ck_api_key_audit_chain_head"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    last_sequence: Mapped[int] = mapped_column(BigInteger, default=0)
    last_hash: Mapped[str] = mapped_column(
        String(64), default=AUDIT_GENESIS_HASH)


class RateLimitBucket(Base):
    """Shared rate-limit state (v0.9). One row per scope+subject+
    fixed window; hits incremented by a single atomic upsert, so all
    workers/instances sharing this database enforce one limit.
    subject is a SHA-256 hash (client IP / admin principal) — never
    a raw IP, API key, or auth header."""
    __tablename__ = "rate_limit_buckets"
    __table_args__ = (
        UniqueConstraint("scope", "subject", "window_start",
                         name="uq_rate_limit_bucket"),
        CheckConstraint("hits > 0", name="ck_rate_limit_hits"),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    scope: Mapped[str] = mapped_column(String(30), index=True)
    subject: Mapped[str] = mapped_column(String(64))
    window_start: Mapped[int] = mapped_column(BigInteger, index=True)
    hits: Mapped[int] = mapped_column(Integer, default=1)


# Columns added after the first release; create_all does not alter existing
# tables, so add them in place for databases created by the MVP.
_ADDED_COLUMNS = {
    "usage_logs": {"reservation_id": "INTEGER", "idempotency_key": "VARCHAR(200)",
                   "tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL"},
    "budgets": {"tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL"},
    "budget_reservations": {"provider": "VARCHAR(50)", "model": "VARCHAR(100)",
                            "pricing_version": "INTEGER",
                            "tenant_id": "VARCHAR(100) DEFAULT 'default' NOT NULL",
                            "reconciliation_required_at":
                                "TIMESTAMP WITH TIME ZONE",
                            "reconciliation_reason_code": "VARCHAR(40)",
                            "reconciliation_attempt_count":
                                "INTEGER DEFAULT 0 NOT NULL"},
    "api_key_audit_events": {"sequence": "BIGINT",
                             "prev_hash": "VARCHAR(64)",
                             "event_hash": "VARCHAR(64)"},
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


def _sqlite_transform_table_sql(sql, table, transform_segment,
                                extra_segments=()):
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
    segments.extend(extra_segments)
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

# --- v0.8 composite tenant foreign keys -------------------------------
# Application-level tenant filtering existed since v0.5; these make
# the DATABASE reject cross-tenant references even for direct SQL /
# future code paths that forget a filter. Every tenant-owned
# relationship in the schema is covered:
#   alerts(tenant_id, budget_id)            -> budgets(tenant_id, id)
#   usage_logs(tenant_id, reservation_id)   -> budget_reservations(...)
#   budget_reservations(tenant_id, usage_log_id) -> usage_logs(...)
# api_keys/api_key_audit_events carry tenant_id but there is no
# tenants table to reference, and pricing_versions is global, so no
# further composite FK is feasible without a tenants table.
_COMPOSITE_TENANT_FKS = (
    # (constraint name, child, ref column, parent, on-delete or None)
    ("fk_alerts_tenant_budget", "alerts", "budget_id", "budgets", "CASCADE"),
    ("fk_usage_logs_tenant_reservation", "usage_logs", "reservation_id",
     "budget_reservations", None),
    ("fk_budget_reservations_tenant_usage", "budget_reservations",
     "usage_log_id", "usage_logs", None),
)
# Referenced (tenant_id, id) must be unique in each parent.
_TENANT_ID_UNIQUE_PARENTS = ("budgets", "budget_reservations", "usage_logs")


def _composite_fk_exists(engine, conn, name, child, ref, parent):
    if engine.dialect.name == "sqlite":
        groups = {}
        for row in conn.execute(
                text(f"PRAGMA foreign_key_list({child})")).fetchall():
            # (id, seq, table, from, to, on_update, on_delete, match)
            groups.setdefault(row[0], []).append(row)
        for rows in groups.values():
            pairs = [(r[3], r[4]) for r in sorted(rows, key=lambda r: r[1])]
            if rows[0][2] == parent and pairs == [("tenant_id", "tenant_id"),
                                                  (ref, "id")]:
                return True
        return False
    return bool(conn.execute(text(
        "SELECT 1 FROM pg_constraint WHERE conname=:n AND contype='f' "
        f"AND conrelid = '{child}'::regclass"), {"n": name}).fetchone())


def _sqlite_add_composite_fk(conn, name, child, ref, parent, ondelete):
    """SQLite cannot ALTER TABLE ADD CONSTRAINT: rebuild the child
    from its original definition, dropping any pre-v0.8 single-column
    FK to the same parent (inline REFERENCES or table-level) and
    appending the composite constraint. FK enforcement is OFF for
    the whole migration transaction (see _migrate); the caller's
    foreign_key_check verifies the result before COMMIT."""
    def strip_old_fk(seg):
        stripped = seg.strip()
        if re.match(r"(?is)(CONSTRAINT\s+\S+\s+)?FOREIGN\s+KEY\s*\(", stripped):
            if re.search(rf"(?is)REFERENCES\s+\"?{parent}\"?\b", stripped):
                return None  # superseded by the composite FK
            return seg
        if _segment_column(seg) == ref:
            seg = re.sub(
                rf"(?is)\s+REFERENCES\s+\"?{parent}\"?\s*\([^)]*\)"
                r"(\s+ON\s+(DELETE|UPDATE)\s+"
                r"(CASCADE|SET\s+NULL|SET\s+DEFAULT|RESTRICT|NO\s+ACTION))*",
                "", seg)
        return seg
    row = conn.execute(text(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name=:t"),
        {"t": child}).fetchone()
    clause = (f'CONSTRAINT "{name}" FOREIGN KEY ("tenant_id", "{ref}") '
              f'REFERENCES "{parent}" ("tenant_id", "id")')
    if ondelete:
        clause += f" ON DELETE {ondelete}"
    _sqlite_rebuild_table(
        conn, child,
        _sqlite_transform_table_sql(row[0], child, strip_old_fk,
                                    extra_segments=(clause,)))


def _ensure_composite_tenant_fks(engine, conn, insp):
    """Add the v0.8 composite FKs to upgraded databases (fresh DBs
    already have them from the models). Runs last in migration:
    tenant columns exist, are backfilled/NOT NULL, budgets deduped.

    Existing rows that already violate a relationship (orphan or
    cross-tenant reference — only reachable by direct DB edits, the
    application never writes them) fail the migration closed with
    counts, rolling everything back: silently deleting/reassigning
    accounting rows, or skipping the constraint while claiming it,
    would both be worse. Fix the rows and restart to retry."""
    for parent in _TENANT_ID_UNIQUE_PARENTS:
        if insp.has_table(parent):
            _ensure_unique(engine, conn, parent,
                           f"uq_{parent}_tenant_id_idx",
                           ("tenant_id", "id"))
    missing = []
    for name, child, ref, parent, ondelete in _COMPOSITE_TENANT_FKS:
        if not (insp.has_table(child) and insp.has_table(parent)):
            continue
        if not _composite_fk_exists(engine, conn, name, child, ref, parent):
            missing.append((name, child, ref, parent, ondelete))
    if not missing:
        return
    violations = []
    for name, child, ref, parent, _ondelete in missing:
        count = conn.execute(text(
            f"SELECT COUNT(*) FROM {child} c "
            f"LEFT JOIN {parent} p ON p.tenant_id = c.tenant_id "
            f"AND p.id = c.{ref} "
            f"WHERE c.{ref} IS NOT NULL AND p.id IS NULL")).scalar()
        if count:
            violations.append(f"{name}: {count} orphan/cross-tenant row(s) "
                              f"in {child}")
    if violations:
        raise RuntimeError(
            "cannot add composite tenant foreign keys; fix these rows "
            "and restart (migration rolled back, nothing changed): "
            + "; ".join(violations))
    for name, child, ref, parent, ondelete in missing:
        if engine.dialect.name == "sqlite":
            _sqlite_add_composite_fk(conn, name, child, ref, parent, ondelete)
        else:  # PostgreSQL
            clause = (f'ALTER TABLE {child} ADD CONSTRAINT "{name}" '
                      f'FOREIGN KEY (tenant_id, {ref}) '
                      f'REFERENCES {parent} (tenant_id, id)')
            if ondelete:
                clause += f" ON DELETE {ondelete}"
            conn.execute(text(clause))


_AUDIT_CHECKS = (
    ("ck_api_key_audit_role", "role IN ('user','admin')"),
    ("ck_api_key_audit_identity",
     "length(key_id) > 0 AND length(tenant_id) > 0 "
     "AND length(principal_id) > 0 AND length(actor_id) > 0"),
)

def _ensure_audit_checks(engine, conn, insp):
    """v0.8.1: add audit identity CHECKs to upgraded DBs (fresh DBs
    have them from the model). Violating pre-existing rows fail the
    migration closed with counts, like composite FKs — audit rows
    are never silently rewritten or deleted."""
    if not insp.has_table("api_key_audit_events"):
        return
    if engine.dialect.name == "sqlite":
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='api_key_audit_events'")).fetchone()
        missing = [(n, c) for n, c in _AUDIT_CHECKS
                   if row and n not in (row[0] or "")]
    else:
        existing = {r[0] for r in conn.execute(text(
            "SELECT conname FROM pg_constraint WHERE contype='c' "
            "AND conrelid='api_key_audit_events'::regclass")).fetchall()}
        missing = [(n, c) for n, c in _AUDIT_CHECKS if n not in existing]
    if not missing:
        return
    violations = []
    for name, clause in missing:
        count = conn.execute(text(
            f"SELECT COUNT(*) FROM api_key_audit_events "
            f"WHERE NOT ({clause})")).scalar()
        if count:
            violations.append(f"{name}: {count} violating audit row(s)")
    if violations:
        raise RuntimeError(
            "cannot add audit identity checks; fix these rows and "
            "restart (migration rolled back, nothing changed): "
            + "; ".join(violations))
    if engine.dialect.name == "sqlite":
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='api_key_audit_events'")).fetchone()
        segments = tuple(f'CONSTRAINT "{n}" CHECK ({c})'
                         for n, c in missing)
        _sqlite_rebuild_table(
            conn, "api_key_audit_events",
            _sqlite_transform_table_sql(row[0], "api_key_audit_events",
                                        lambda seg: seg,
                                        extra_segments=segments))
    else:
        for name, clause in missing:
            conn.execute(text(
                f'ALTER TABLE api_key_audit_events '
                f'ADD CONSTRAINT "{name}" CHECK ({clause})'))


def _ensure_audit_chain(engine, conn, insp):
    """v0.9.5: backfill/verify the audit hash chain on upgraded DBs.

    Historical rows (all chain columns NULL) are chained in id order
    inside the migration transaction — this anchors them from now on;
    it cannot prove they were untampered before the upgrade, and the
    README says so. Rows already chained are VERIFIED, never
    re-hashed: a mismatch (or a mixed chained/unchained table, or a
    head row disagreeing with the tip) fails the migration closed
    with everything rolled back, instead of blessing tampered rows.
    The head table is created by create_all between migration
    passes, so head sync runs on whichever pass finds it."""
    if not insp.has_table("api_key_audit_events"):
        return
    rows = conn.execute(text(
        "SELECT id, event_type, key_id, tenant_id, principal_id, role, "
        "actor_id, detail, created_at, sequence, prev_hash, event_hash "
        "FROM api_key_audit_events ORDER BY id")).fetchall()
    chained = [r for r in rows if r[9] is not None]
    if chained and len(chained) != len(rows):
        raise RuntimeError(
            "api_key_audit_events mixes chained and unchained rows; "
            "refusing to re-hash (possible tampering) — investigate "
            "and restart (migration rolled back, nothing changed)")
    prev, tip_seq = AUDIT_GENESIS_HASH, 0
    if not chained:
        for seq, r in enumerate(rows, start=1):
            digest = audit_event_hash(seq, prev, r[1], r[2], r[3], r[4],
                                      r[5], r[6], r[7], r[8])
            conn.execute(text(
                "UPDATE api_key_audit_events SET sequence=:s, "
                "prev_hash=:p, event_hash=:h WHERE id=:i"),
                {"s": seq, "p": prev, "h": digest, "i": r[0]})
            prev, tip_seq = digest, seq
    else:
        for expect, r in enumerate(
                sorted(rows, key=lambda x: x[9]), start=1):
            digest = audit_event_hash(r[9], r[10], r[1], r[2], r[3],
                                      r[4], r[5], r[6], r[7], r[8])
            if r[9] != expect or r[10] != prev or r[11] != digest:
                raise RuntimeError(
                    f"audit hash chain verification failed at sequence "
                    f"{r[9]} during migration; refusing to re-hash "
                    "(possible tampering) — investigate and restart "
                    "(migration rolled back, nothing changed)")
            prev, tip_seq = digest, r[9]
    # Enforce sequence uniqueness + chain CHECKs + NOT NULL.
    _ensure_unique(engine, conn, "api_key_audit_events",
                   "uq_api_key_audit_sequence_idx", ("sequence",))
    clause = ("sequence > 0 AND length(prev_hash) = 64 "
              "AND length(event_hash) = 64")
    if engine.dialect.name == "sqlite":
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='api_key_audit_events'")).fetchone()
        table_sql = row[0] or "" if row else ""
        info = conn.execute(text(
            "PRAGMA table_info(api_key_audit_events)")).fetchall()
        nullable = {r[1] for r in info if not r[3]}
        need = [c for c in ("sequence", "prev_hash", "event_hash")
                if c in nullable]
        if need or "ck_api_key_audit_chain" not in table_sql:
            def make_not_null(seg):
                if _segment_column(seg) in (
                        "sequence", "prev_hash", "event_hash"):
                    if not re.search(r"(?i)\bNOT\s+NULL\b", seg):
                        seg = seg.rstrip() + " NOT NULL"
                return seg
            segments = () if "ck_api_key_audit_chain" in table_sql else (
                f'CONSTRAINT "ck_api_key_audit_chain" CHECK ({clause})',)
            _sqlite_rebuild_table(
                conn, "api_key_audit_events",
                _sqlite_transform_table_sql(
                    row[0], "api_key_audit_events", make_not_null,
                    extra_segments=segments))
    else:
        existing = {r[0] for r in conn.execute(text(
            "SELECT conname FROM pg_constraint WHERE contype='c' "
            "AND conrelid='api_key_audit_events'::regclass")).fetchall()}
        if "ck_api_key_audit_chain" not in existing:
            conn.execute(text(
                "ALTER TABLE api_key_audit_events ADD CONSTRAINT "
                f'"ck_api_key_audit_chain" CHECK ({clause})'))
        for col in ("sequence", "prev_hash", "event_hash"):
            conn.execute(text(
                f"ALTER TABLE api_key_audit_events "
                f"ALTER COLUMN {col} SET NOT NULL"))
    # Sync the singleton head (present after create_all).
    if insp.has_table("api_key_audit_chain_head"):
        head = conn.execute(text(
            "SELECT last_sequence, last_hash FROM "
            "api_key_audit_chain_head WHERE id=1")).fetchone()
        if head is None:
            conn.execute(text(
                "INSERT INTO api_key_audit_chain_head "
                "(id, last_sequence, last_hash) VALUES (1, :s, :h)"),
                {"s": tip_seq, "h": prev})
        elif head[0] == 0 and head[1] == AUDIT_GENESIS_HASH and tip_seq:
            # Fresh head table on a pre-chain database: anchor it to
            # the just-backfilled/verified tip.
            conn.execute(text(
                "UPDATE api_key_audit_chain_head SET last_sequence=:s, "
                "last_hash=:h WHERE id=1"), {"s": tip_seq, "h": prev})
        elif head[0] != tip_seq or head[1] != prev:
            raise RuntimeError(
                "audit chain head disagrees with the event tip "
                f"(head sequence {head[0]}, tip sequence {tip_seq}); "
                "possible truncation/tampering — investigate and "
                "restart (migration rolled back, nothing changed)")


_RECONCILIATION_CHECKS = (
    ("ck_budget_reservations_reconciliation_reason",
     "reconciliation_reason_code IS NULL OR "
     "reconciliation_reason_code IN ('provider_timeout',"
     "'connection_error','provider_server_error',"
     "'unknown_provider_outcome','settlement_failure',"
     "'reconciliation_update_failure')"),
    ("ck_budget_reservations_reconciliation_attempts",
     "reconciliation_attempt_count IS NOT NULL AND "
     "reconciliation_attempt_count >= 0"),
    ("ck_budget_reservations_reconciliation_metadata",
     "(reconciliation_reason_code IS NULL OR "
     "(reconciliation_required_at IS NOT NULL AND "
     "reconciliation_attempt_count > 0)) AND "
     "(reconciliation_required_at IS NULL OR "
     "reconciliation_attempt_count > 0)"),
)

def _ensure_reconciliation_metadata(engine, conn, insp):
    """v0.9.2: add bounded reconciliation-metadata CHECKs (and the
    attempt-count NOT NULL) to upgraded DBs; fresh DBs have them from
    the model. Existing reservations keep NULL required_at/reason
    (their original cause is unknown — never invented) and attempt
    count 0. Pre-existing violating rows fail closed with counts and
    roll the whole migration back."""
    if not insp.has_table("budget_reservations"):
        return
    conn.execute(text(
        "UPDATE budget_reservations "
        "SET reconciliation_attempt_count=0 "
        "WHERE reconciliation_attempt_count IS NULL"))
    if engine.dialect.name == "sqlite":
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='budget_reservations'")).fetchone()
        table_sql = row[0] or "" if row else ""
        missing = [(n, c) for n, c in _RECONCILIATION_CHECKS
                   if n not in table_sql]
        info = conn.execute(text(
            "PRAGMA table_info(budget_reservations)")).fetchall()
        attempt = [r for r in info
                   if r[1] == "reconciliation_attempt_count"]
        attempt_nullable = bool(attempt and not attempt[0][3])
    else:
        existing = {r[0] for r in conn.execute(text(
            "SELECT conname FROM pg_constraint WHERE contype='c' "
            "AND conrelid='budget_reservations'::regclass")).fetchall()}
        missing = [(n, c) for n, c in _RECONCILIATION_CHECKS
                   if n not in existing]
        attempt_nullable = False
    violations = []
    for name, clause in missing:
        count = conn.execute(text(
            f"SELECT COUNT(*) FROM budget_reservations "
            f"WHERE NOT ({clause})")).scalar()
        if count:
            violations.append(
                f"{name}: {count} violating reservation row(s)")
    if violations:
        raise RuntimeError(
            "cannot add reconciliation metadata checks; fix these "
            "rows and restart (migration rolled back, nothing "
            "changed): " + "; ".join(violations))
    if engine.dialect.name == "sqlite":
        if not missing and not attempt_nullable:
            return
        def make_attempt_not_null(seg):
            if _segment_column(seg) == "reconciliation_attempt_count":
                if not re.search(r"(?i)\bDEFAULT\b", seg):
                    seg = seg.rstrip() + " DEFAULT 0"
                if not re.search(r"(?i)\bNOT\s+NULL\b", seg):
                    seg = seg.rstrip() + " NOT NULL"
            return seg
        row = conn.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='budget_reservations'")).fetchone()
        segments = tuple(f'CONSTRAINT "{n}" CHECK ({c})'
                         for n, c in missing)
        _sqlite_rebuild_table(
            conn, "budget_reservations",
            _sqlite_transform_table_sql(
                row[0], "budget_reservations", make_attempt_not_null,
                extra_segments=segments))
    else:
        for name, clause in missing:
            conn.execute(text(
                f'ALTER TABLE budget_reservations '
                f'ADD CONSTRAINT "{name}" CHECK ({clause})'))
        conn.execute(text(
            "ALTER TABLE budget_reservations "
            "ALTER COLUMN reconciliation_attempt_count SET NOT NULL"))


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
    # v0.8: composite tenant FKs (database-enforced tenant boundary
    # for alerts/usage/reservations relationships).
    _ensure_composite_tenant_fks(engine, conn, insp)
    _ensure_audit_checks(engine, conn, insp)
    _ensure_audit_chain(engine, conn, insp)
    _ensure_reconciliation_metadata(engine, conn, insp)


def _migrate(engine, create_all=False):
    """v0.8.2: optionally run create_all INSIDE the migration
    transaction, between the two migration passes. Previously
    make_session_factory ran migrate -> create_all -> migrate as
    three separate commits, so a failure in the second pass left
    freshly created tables (and the first pass) committed: a
    partially migrated database. Now the whole initialisation
    commits or rolls back as one."""
    insp = inspect(engine)
    if engine.dialect.name != "sqlite":
        with engine.begin() as conn:
            _migrate_txn(engine, conn, insp)
            if create_all:
                Base.metadata.create_all(bind=conn)
                _migrate_txn(engine, conn, inspect(conn))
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
                try:
                    before = {tuple(r) for r in txn.execute(
                        text("PRAGMA foreign_key_check")).fetchall()}
                except Exception as e:
                    # A child table created fresh (composite FK) can
                    # reference a not-yet-upgraded parent lacking the
                    # (tenant_id, id) unique target: SQLite reports
                    # "foreign key mismatch" instead of violations.
                    # The migration itself adds the missing columns/
                    # uniques, so baseline is unknown (None) and any
                    # violation left afterwards fails closed below.
                    if "foreign key mismatch" not in str(e).lower():
                        raise
                    before = None
                _migrate_txn(engine, txn, insp)
                if create_all:
                    Base.metadata.create_all(bind=txn)
                    _migrate_txn(engine, txn, inspect(txn))
                after = {tuple(r) for r in txn.execute(
                    text("PRAGMA foreign_key_check")).fetchall()}
                introduced = after if before is None else after - before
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
                    # v0.8/v0.8.2: migrate existing tables BEFORE
                    # create_all (fresh child composite FKs reference
                    # already-upgraded parents), then migrate again
                    # for anything create_all added — all in ONE
                    # transaction under the advisory lock.
                    _migrate(engine, create_all=True)
                finally:
                    lock_conn.execute(text(
                        "SELECT pg_advisory_unlock(:k)"),
                        {"k": _MIGRATION_LOCK_KEY})
                    lock_conn.commit()
        else:
            _migrate(engine, create_all=True)
    return sessionmaker(bind=engine, expire_on_commit=False)
