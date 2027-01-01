"""v0.5.4: SQLite migration must be one real transaction.

Defect reproduced pre-fix: _migrate set AUTOCOMMIT on the connection
to toggle PRAGMA foreign_keys, and that isolation level persisted on
the shared DBAPI connection, so the following conn.begin() was not a
real transaction. A failure midway left earlier DDL/DML committed
(partially migrated database), despite the rollback claim.
"""
import sqlite3

import pytest
from sqlalchemy import create_engine, text

import app.store as store
from app.store import make_session_factory
from tests.test_v052_migration_hardening import _predecessor_db


def _snapshot(db):
    con = sqlite3.connect(db)
    snap = {
        "schema": con.execute(
            "SELECT type,name,tbl_name,sql FROM sqlite_master "
            "ORDER BY type,name").fetchall(),
        "usage": con.execute("SELECT * FROM usage_logs").fetchall(),
        "budgets": con.execute("SELECT * FROM budgets").fetchall(),
        "alerts": con.execute("SELECT * FROM alerts").fetchall(),
        "reservations": con.execute(
            "SELECT * FROM budget_reservations").fetchall(),
    }
    con.close()
    return snap


def test_failed_migration_rolls_back_everything(tmp_path, monkeypatch):
    db = tmp_path / "v054.db"
    _predecessor_db(db)
    before = _snapshot(db)

    orig = store._migrate_txn
    seen = {}

    def fail_after_real_work(engine, conn, insp):
        seen["in_transaction"] = conn.in_transaction()
        seen["isolation_level"] = conn.connection.dbapi_connection.isolation_level
        orig(engine, conn, insp)  # backfills, rebuilds, new indexes...
        conn.execute(text("INSERT INTO audit_log(note) VALUES('partial')"))
        raise RuntimeError("injected mid-migration failure")

    monkeypatch.setattr(store, "_migrate_txn", fail_after_real_work)
    with pytest.raises(RuntimeError, match="injected"):
        store._migrate(create_engine(f"sqlite:///{db}"))

    # A genuine transaction, not AUTOCOMMIT.
    assert seen["in_transaction"] is True
    assert seen["isolation_level"] is not None
    # Original schema and data fully intact: no partial DDL/DML.
    assert _snapshot(db) == before

    # Retrying the migration succeeds and enforces FKs.
    monkeypatch.undo()
    factory = make_session_factory(f"sqlite:///{db}")
    with factory() as s:
        assert s.execute(text("PRAGMA foreign_keys")).scalar() == 1
    con = sqlite3.connect(db)
    assert con.execute("SELECT tenant_id FROM usage_logs WHERE id=1"
                       ).fetchone() == ("default",)
    assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 1
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    con.close()
