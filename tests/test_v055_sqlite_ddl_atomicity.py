"""v0.5.5: SQLite DDL atomicity on a genuinely old schema.

Defect reproduced pre-fix: Python sqlite3 legacy transaction control
implicitly BEGINs only before DML, not DDL, and SQLAlchemy's pysqlite
dialect defers to it. So on a predecessor schema missing the
_ADDED_COLUMNS, _migrate's first ALTER TABLE ADD COLUMN ran with
dbapi.in_transaction == False and survived rollback — a partially
migrated database. The v0.5.4 test missed this because its
predecessor already had the tenant columns, so the first migration
statement was an UPDATE (DML), which does start a transaction.

Fix: explicit BEGIN IMMEDIATE inside the SQLAlchemy transaction,
verified via dbapi.in_transaction, before any migration DDL.
"""
import sqlite3

import pytest
from sqlalchemy import create_engine, text

import app.store as store
from app.store import make_session_factory

TABLES = ("usage_logs", "budgets", "budget_reservations", "alerts",
          "audit_log")


def _old_db(path):
    """Pre-_ADDED_COLUMNS schema: no tenant_id, reservation_id,
    idempotency_key, provider/model/pricing_version or period_start,
    decorated with FK/index/trigger objects that must survive."""
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE usage_logs (id INTEGER PRIMARY KEY, provider VARCHAR(50),
      model VARCHAR(100), project_id VARCHAR(100), user_id VARCHAR(100),
      input_tokens INTEGER, output_tokens INTEGER,
      cached_input_tokens INTEGER, actual_cost NUMERIC(18,8),
      estimated_input_tokens INTEGER, estimated_cost NUMERIC(18,8),
      pricing_version INTEGER, created_at DATETIME,
      CHECK (input_tokens >= 0));
    CREATE INDEX ix_usage_project ON usage_logs (project_id);
    INSERT INTO usage_logs VALUES (1,'groq','m','production','u',100,0,0,
      0.001,NULL,NULL,1,'2027-01-01 00:00:00');
    CREATE TABLE budgets (id INTEGER PRIMARY KEY, scope VARCHAR(20),
      scope_id VARCHAR(100), period VARCHAR(20),
      limit_usd NUMERIC(18,8), hard_limit BOOLEAN,
      CHECK (limit_usd > 0));
    CREATE INDEX ix_budgets_scope ON budgets (scope_id);
    INSERT INTO budgets VALUES (1,'project','production','monthly',5.0,1);
    CREATE TABLE budget_reservations (id INTEGER PRIMARY KEY,
      project_id VARCHAR(100), user_id VARCHAR(100),
      amount_usd NUMERIC(18,8), status VARCHAR(30),
      usage_log_id INTEGER, created_at DATETIME, settled_at DATETIME);
    INSERT INTO budget_reservations VALUES (1,'production','u',0.01,
      'reserved',NULL,'2027-01-01 00:00:00',NULL);
    CREATE TABLE alerts (id INTEGER PRIMARY KEY,
      budget_id INTEGER REFERENCES budgets(id) ON DELETE CASCADE,
      threshold_pct INTEGER, spent_usd NUMERIC(18,8), created_at DATETIME);
    INSERT INTO alerts VALUES (1,1,50,0.5,'2027-01-01 00:00:00');
    CREATE TABLE audit_log (id INTEGER PRIMARY KEY, note VARCHAR(100));
    CREATE TRIGGER trg_budget_audit AFTER INSERT ON budgets
      BEGIN INSERT INTO audit_log (note) VALUES ('budget:' || NEW.scope_id); END;
    """)
    con.commit()
    con.close()


def _snapshot(db):
    con = sqlite3.connect(db)
    snap = {"master": con.execute(
        "SELECT type,name,tbl_name,sql FROM sqlite_master "
        "ORDER BY type,name").fetchall()}
    for table in TABLES:
        snap[f"{table}:info"] = con.execute(
            f"PRAGMA table_info({table})").fetchall()
        snap[f"{table}:fk"] = con.execute(
            f"PRAGMA foreign_key_list({table})").fetchall()
        snap[f"{table}:rows"] = con.execute(
            f"SELECT * FROM {table} ORDER BY id").fetchall()
        indexes = con.execute(f"PRAGMA index_list({table})").fetchall()
        snap[f"{table}:indexes"] = [
            (idx, con.execute(f'PRAGMA index_info("{idx[1]}")').fetchall())
            for idx in indexes]
    snap["fk_check"] = con.execute("PRAGMA foreign_key_check").fetchall()
    con.close()
    return snap


class _FailAfterAlters:
    """Connection proxy: run the real migration, but raise immediately
    after the Nth successful ALTER TABLE ... ADD COLUMN (before any
    migration DML if N is small). Records DBAPI transaction state
    immediately before the first ALTER."""

    def __init__(self, conn, fail_after, seen):
        self._conn = conn
        self._fail_after = fail_after
        self._seen = seen
        self._alters = 0

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def execute(self, statement, *args, **kwargs):
        sql = str(statement).strip().upper()
        is_alter = sql.startswith("ALTER TABLE") and "ADD COLUMN" in sql
        if is_alter and self._alters == 0:
            dbapi = self._conn.connection.dbapi_connection
            self._seen["in_transaction_before_first_alter"] = \
                dbapi.in_transaction
        result = self._conn.execute(statement, *args, **kwargs)
        if is_alter:
            self._alters += 1
            if self._alters >= self._fail_after:
                raise RuntimeError(
                    f"injected failure after ALTER #{self._alters}")
        return result


def _run_failing_migration(db, monkeypatch, fail_after):
    seen = {}
    orig = store._migrate_txn

    def wrapped(engine, conn, insp):
        orig(engine, _FailAfterAlters(conn, fail_after, seen), insp)

    monkeypatch.setattr(store, "_migrate_txn", wrapped)
    with pytest.raises(RuntimeError, match="injected failure"):
        store._migrate(create_engine(f"sqlite:///{db}"))
    monkeypatch.undo()
    return seen


def test_failure_after_first_alter_rolls_back_old_schema(tmp_path,
                                                         monkeypatch):
    db = tmp_path / "v055a.db"
    _old_db(db)
    before = _snapshot(db)
    # Sanity: genuinely old — none of the added columns exist yet.
    usage_cols = {r[1] for r in before["usage_logs:info"]}
    assert not ({"tenant_id", "reservation_id", "idempotency_key"}
                & usage_cols)

    seen = _run_failing_migration(db, monkeypatch, fail_after=1)

    # A real DBAPI transaction was active before the first DDL...
    assert seen["in_transaction_before_first_alter"] is True
    # ...so rollback restored the original schema and data completely:
    # no added column, index, trigger or row change remains.
    assert _snapshot(db) == before


def test_failure_after_multiple_alters_rolls_back_old_schema(tmp_path,
                                                             monkeypatch):
    db = tmp_path / "v055b.db"
    _old_db(db)
    before = _snapshot(db)

    seen = _run_failing_migration(db, monkeypatch, fail_after=4)

    assert seen["in_transaction_before_first_alter"] is True
    assert _snapshot(db) == before


def test_retry_after_ddl_rollback_succeeds_and_is_idempotent(
        tmp_path, monkeypatch):
    db = tmp_path / "v055c.db"
    _old_db(db)
    _run_failing_migration(db, monkeypatch, fail_after=1)

    url = f"sqlite:///{db}"
    factory = make_session_factory(url)  # retry: full migration
    with factory() as s:
        assert s.execute(text("PRAGMA foreign_keys")).scalar() == 1
    make_session_factory(url)  # idempotent rerun
    make_session_factory(url)

    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys=ON")
    # All added columns present, tenant backfilled + NOT NULL.
    for table in ("usage_logs", "budgets", "budget_reservations",
                  "alerts"):
        cols = {r[1]: r for r in con.execute(f"PRAGMA table_info({table})")}
        assert cols["tenant_id"][3] == 1, f"{table}.tenant_id nullable"
        assert con.execute(
            f"SELECT tenant_id FROM {table} WHERE id=1"
        ).fetchone() == ("default",)
    usage_cols = {r[1] for r in con.execute("PRAGMA table_info(usage_logs)")}
    assert {"reservation_id", "idempotency_key"} <= usage_cols
    # Parent/child rows survived; no duplicates from reruns.
    assert con.execute("SELECT COUNT(*) FROM budgets").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    # FK definition, index and trigger preserved.
    fks = con.execute("PRAGMA foreign_key_list(alerts)").fetchall()
    # v0.8: single-column FK upgraded to composite tenant FK.
    assert [(f[2], f[3], f[4], f[6]) for f in fks] == [
        ("budgets", "tenant_id", "tenant_id", "CASCADE"),
        ("budgets", "budget_id", "id", "CASCADE")]
    names = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('index','trigger')")}
    assert {"ix_usage_project", "ix_budgets_scope",
            "trg_budget_audit"} <= names
    # FK enforced, and ON DELETE CASCADE still works.
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO alerts (tenant_id,budget_id,period_start,"
                    "threshold_pct,spent_usd) VALUES "
                    "('default',999,'2027-02-01',50,0.5)")
    con.rollback()
    con.execute("DELETE FROM budgets WHERE id=1")
    assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0
    con.close()
