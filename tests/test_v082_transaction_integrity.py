"""v0.8.2: migration + audit transaction integrity.

- Initialisation (migrate -> create_all -> migrate) is ONE
  transaction: a failure in the second migration pass rolls back
  the tables create_all just made AND the first pass's changes,
  instead of leaving a partially migrated database.
- API-key create/revoke/rotate and their audit events commit or
  roll back together: if the audit insert fails, the operation
  does not happen (no unaudited key, no unaudited revocation, no
  half-rotation).
- A failed sampled auth-audit write rolls back only itself
  (SAVEPOINT), not the throttled last_used_at update, and never
  changes the auth outcome.
"""
import sqlite3

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

import app.store as store
from app import apikeys
from app.store import make_session_factory


def _exec(sessions, sql):
    with sessions() as s:
        s.execute(text(sql))
        s.commit()


def test_audit_failure_rolls_back_create_revoke_rotate(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path}/a.db")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"])
    # Real DB-level failure of every audit insert from now on.
    _exec(sessions,
          "CREATE TRIGGER fail_audit BEFORE INSERT ON "
          "api_key_audit_events BEGIN SELECT RAISE(ABORT, 'no audit'); END")
    with pytest.raises(IntegrityError):
        apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="bob", role="user",
                               projects=["p1"])
    with pytest.raises(IntegrityError):
        apikeys.revoke_api_key(sessions, k["key_id"])
    with pytest.raises(IntegrityError):
        apikeys.rotate_api_key(sessions, k["key_id"])
    # Nothing happened: one key, still active, only its created event.
    keys = apikeys.list_api_keys(sessions)
    assert [x["key_id"] for x in keys] == [k["key_id"]]
    assert keys[0]["active"] is True and keys[0]["revoked_at"] is None
    assert [e["event_type"] for e in apikeys.list_audit_events(sessions)] \
        == ["created"]
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is not False
    # Retry succeeds once the failure is gone.
    _exec(sessions, "DROP TRIGGER fail_audit")
    rotated = apikeys.rotate_api_key(sessions, k["key_id"])
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is False
    assert apikeys.principal_for_db_key(
        sessions, rotated["api_key"]) is not False


def test_auth_audit_failure_keeps_last_used_and_outcome(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path}/b.db")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"])
    _exec(sessions,
          "CREATE TRIGGER fail_auth_audit BEFORE INSERT ON "
          "api_key_audit_events WHEN NEW.event_type='auth_succeeded' "
          "BEGIN SELECT RAISE(ABORT, 'no audit'); END")
    p = apikeys.principal_for_db_key(sessions, k["api_key"])
    assert p is not False and p.tenant_id == "acme"
    # last_used_at survived the audit failure (savepoint, not a
    # whole-transaction rollback); no auth_succeeded event recorded.
    assert apikeys.list_api_keys(sessions)[0]["last_used_at"] is not None
    assert [e["event_type"] for e in apikeys.list_audit_events(sessions)] \
        == ["created"]


def test_init_failure_rolls_back_create_all_and_first_pass(
        tmp_path, monkeypatch):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    # Predecessor: budgets without tenant_id, everything else missing.
    conn.execute("CREATE TABLE budgets (id INTEGER PRIMARY KEY, "
                 "scope VARCHAR(20), scope_id VARCHAR(100), "
                 "period VARCHAR(20), limit_usd NUMERIC, "
                 "created_at DATETIME)")
    conn.execute("INSERT INTO budgets VALUES (1,'project','p1',"
                 "'monthly',100,'2026-01-01')")
    conn.commit(); conn.close()

    calls = {"n": 0}
    real = store._ensure_audit_checks

    def fail_second_pass(engine, conn_, insp):
        calls["n"] += 1
        if calls["n"] == 2:  # after create_all, inside the same txn
            raise RuntimeError("injected second-pass failure")
        return real(engine, conn_, insp)

    monkeypatch.setattr(store, "_ensure_audit_checks", fail_second_pass)
    with pytest.raises(RuntimeError, match="injected"):
        make_session_factory(f"sqlite:///{db}")
    monkeypatch.undo()

    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    cols = {r[1] for r in conn.execute("PRAGMA table_info(budgets)")}
    rows = conn.execute("SELECT id, scope_id FROM budgets").fetchall()
    conn.close()
    # create_all's tables AND the first pass's tenant_id column were
    # rolled back; original data intact.
    assert tables == {"budgets"}
    assert "tenant_id" not in cols
    assert rows == [(1, "p1")]
    # Retry without the failure completes the whole init.
    sessions = make_session_factory(f"sqlite:///{db}")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"])
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is not False
