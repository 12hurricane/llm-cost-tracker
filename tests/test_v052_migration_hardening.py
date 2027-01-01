"""v0.5.2: SQLite migration preservation + narrow budget
IntegrityError handling.

The SQLite rebuilds (tenant NOT NULL, legacy global-idempotency
removal) must preserve foreign keys, CHECK/UNIQUE constraints,
indexes and triggers — not just rows and plain indexes. And
set_budget may retry only the exact budget-uniqueness race; every
other integrity failure propagates.
"""
import sqlite3

import pytest
from sqlalchemy.exc import IntegrityError

from app.service import CostTracker, _is_budget_unique_conflict
from app.store import make_session_factory


def _predecessor_db(path):
    """v0.5-shaped DB (nullable tenant_id) + legacy global idempotency
    unique, decorated with FK/CHECK/UNIQUE/index/trigger objects the
    rebuilds must not lose."""
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE usage_logs (id INTEGER PRIMARY KEY, provider VARCHAR(50),
      model VARCHAR(100), tenant_id VARCHAR(100), project_id VARCHAR(100),
      user_id VARCHAR(100), input_tokens INTEGER, output_tokens INTEGER,
      cached_input_tokens INTEGER, actual_cost NUMERIC(18,8),
      estimated_input_tokens INTEGER, estimated_cost NUMERIC(18,8),
      pricing_version INTEGER, reservation_id INTEGER UNIQUE,
      idempotency_key VARCHAR(200) UNIQUE, created_at DATETIME,
      CHECK (input_tokens >= 0));
    CREATE INDEX ix_usage_project ON usage_logs (project_id);
    INSERT INTO usage_logs VALUES (1,'groq','m',NULL,'production','u',100,0,0,
      0.001,NULL,NULL,1,NULL,'k1','2027-01-01 00:00:00');
    CREATE TABLE budgets (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100),
      scope VARCHAR(20), scope_id VARCHAR(100), period VARCHAR(20),
      limit_usd NUMERIC(18,8), hard_limit BOOLEAN,
      CHECK (limit_usd > 0), UNIQUE (scope, scope_id, period, tenant_id));
    CREATE INDEX ix_budgets_scope ON budgets (scope_id);
    INSERT INTO budgets VALUES (1,'acme','project','production','monthly',5.0,1);
    CREATE TABLE budget_reservations (id INTEGER PRIMARY KEY,
      tenant_id VARCHAR(100), project_id VARCHAR(100), user_id VARCHAR(100),
      amount_usd NUMERIC(18,8), status VARCHAR(30), provider VARCHAR(50),
      model VARCHAR(100), pricing_version INTEGER, usage_log_id INTEGER,
      created_at DATETIME, settled_at DATETIME);
    INSERT INTO budget_reservations VALUES (1,NULL,'production','u',0.01,
      'reserved',NULL,NULL,NULL,NULL,'2027-01-01 00:00:00',NULL);
    CREATE TABLE alerts (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100),
      budget_id INTEGER REFERENCES budgets(id) ON DELETE CASCADE,
      period_start DATE, threshold_pct INTEGER, spent_usd NUMERIC(18,8),
      created_at DATETIME,
      UNIQUE (tenant_id, budget_id, period_start, threshold_pct));
    INSERT INTO alerts VALUES (1,'acme',1,'2027-01-01',50,0.5,
      '2027-01-01 00:00:00');
    CREATE TABLE audit_log (id INTEGER PRIMARY KEY, note VARCHAR(100));
    CREATE TRIGGER trg_budget_audit AFTER INSERT ON budgets
      BEGIN INSERT INTO audit_log (note) VALUES ('budget:' || NEW.scope_id); END;
    CREATE TRIGGER trg_usage_audit AFTER INSERT ON usage_logs
      BEGIN INSERT INTO audit_log (note) VALUES ('usage:' || NEW.project_id); END;
    """)
    con.commit(); con.close()


def test_sqlite_rebuild_preserves_fk_check_unique_index_trigger(tmp_path):
    db = tmp_path / "v052.db"
    _predecessor_db(db)
    url = f"sqlite:///{db}"
    t = CostTracker(session_factory=make_session_factory(url))
    make_session_factory(url)  # rerun safe

    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys=ON")
    # Rows preserved, tenant backfilled + NOT NULL enforced.
    assert con.execute("SELECT tenant_id FROM usage_logs WHERE id=1"
                       ).fetchone()[0] == "default"
    for table in ("usage_logs", "budgets", "budget_reservations", "alerts"):
        col = [r for r in con.execute(f"PRAGMA table_info({table})")
               if r[1] == "tenant_id"][0]
        assert col[3] == 1, f"{table}.tenant_id still nullable"
    # FK preserved on alerts and actually enforced / cascading.
    fks = con.execute("PRAGMA foreign_key_list(alerts)").fetchall()
    # v0.8: single-column FK upgraded to composite tenant FK.
    assert [(f[2], f[3], f[4], f[6]) for f in fks] == [
        ("budgets", "tenant_id", "tenant_id", "CASCADE"),
        ("budgets", "budget_id", "id", "CASCADE")]
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO alerts (tenant_id,budget_id,period_start,"
                    "threshold_pct,spent_usd) VALUES "
                    "('acme',999,'2027-02-01',50,0.5)")
    con.rollback()
    # CHECK constraints preserved and enforced.
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO budgets (tenant_id,scope,scope_id,period,"
                    "limit_usd) VALUES ('acme','project','x','monthly',-1)")
    con.rollback()
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO usage_logs (provider,model,tenant_id,"
                    "project_id,user_id,input_tokens,output_tokens,"
                    "actual_cost,pricing_version) VALUES "
                    "('g','m','acme','p','u',-5,0,0.1,1)")
    con.rollback()
    # Plain indexes preserved.
    idx = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='index'")}
    assert {"ix_usage_project", "ix_budgets_scope"} <= idx
    # Triggers preserved and firing.
    trg = {r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger'")}
    assert {"trg_budget_audit", "trg_usage_audit"} <= trg
    t.set_budget("project", "newproj", "3", tenant_id="acme")
    t.log_usage("groq", "llama-3.1-8b-instant", 10, 0,
                project_id="production", user_id="u", tenant_id="acme",
                idempotency_key="k1")  # legacy global unique is gone
    notes = [r[0] for r in con.execute("SELECT note FROM audit_log")]
    assert "budget:newproj" in notes and "usage:production" in notes
    # FK cascade still works after rebuilds.
    con.execute("DELETE FROM budgets WHERE id=1")
    assert con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0] == 0
    con.close()


def _tracker(tmp_path):
    url = f"sqlite:///{tmp_path/'b.db'}"
    return CostTracker(session_factory=make_session_factory(url)), url


def test_set_budget_unrelated_integrity_error_propagates(tmp_path):
    t, url = _tracker(tmp_path)
    t.set_budget("project", "p", "5")
    # An unrelated unique (scope_id alone): a second period for the
    # same scope_id violates it, but that is NOT the budget race.
    con = sqlite3.connect(tmp_path / "b.db")
    con.execute("CREATE UNIQUE INDEX ux_budgets_scope_id_only "
                "ON budgets (scope_id)")
    con.commit(); con.close()
    with pytest.raises(IntegrityError):
        t.set_budget("project", "p", "7", period="daily")
    # Original budget untouched; no silent retry-as-update happened.
    budgets = t.list_budgets()
    assert [(b["period"], float(b["limit_usd"])) for b in budgets] == [
        ("monthly", 5.0)]


def test_budget_conflict_classifier_is_exact():
    def exc(msg):
        return IntegrityError("stmt", {}, Exception(msg))
    assert _is_budget_unique_conflict(exc(
        "UNIQUE constraint failed: budgets.tenant_id, budgets.scope, "
        "budgets.scope_id, budgets.period"))
    assert not _is_budget_unique_conflict(exc(
        "UNIQUE constraint failed: budgets.scope_id"))
    assert not _is_budget_unique_conflict(exc(
        "CHECK constraint failed: limit_usd > 0"))
    assert not _is_budget_unique_conflict(exc(
        "FOREIGN KEY constraint failed"))


def test_set_budget_retry_exhaustion_is_bounded(tmp_path):
    t, _url = _tracker(tmp_path)
    calls = {"n": 0}

    class Boom:
        def __enter__(self):
            calls["n"] += 1
            raise IntegrityError("stmt", {}, Exception(
                "UNIQUE constraint failed: budgets.tenant_id, "
                "budgets.scope, budgets.scope_id, budgets.period"))

        def __exit__(self, *a):
            return False

    t._sessions = lambda: Boom()
    with pytest.raises(RuntimeError, match="conflicted twice"):
        t.set_budget("project", "p", "5")
    assert calls["n"] == 2  # bounded: one retry, then give up loudly
