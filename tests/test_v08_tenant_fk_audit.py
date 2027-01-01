"""v0.8: composite tenant FKs + API-key audit events.

Database must reject cross-tenant references even via direct SQL;
predecessor DBs gain the FKs by migration, violating rows fail the
migration closed (rolled back), and key lifecycle/auth events land
in an append-only audit trail with no secret/hash.
"""
import hashlib, json, sqlite3
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
import app.main as main
from app.service import CostTracker
from app.store import make_session_factory

ADMIN = {"X-API-Key": "ops-key"}
def h(k): return hashlib.sha256(k.encode()).hexdigest()

def client(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": h("ops-key")}]))
    main.tracker = CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def test_composite_fks_reject_cross_tenant_direct_sql():
    t = CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    t.set_budget("project", "production", "10", tenant_id="acme")
    t.set_budget("project", "production", "10", tenant_id="globex")
    r = t.reserve_budget("production", "alice", "0.01", tenant_id="acme")
    settled = t.settle_reservation(r["id"], "groq", "llama-3.1-8b-instant",
                                   100, 10)
    assert settled["tenant_id"] == "acme"  # normal flow still works
    # Fresh unsettled reservation for the FK probe: the settled one's
    # id already sits in usage_logs, so UNIQUE(reservation_id) would
    # fire before the FK and prove nothing (v0.8.1).
    r_fresh = t.reserve_budget("production", "alice", "0.01",
                               tenant_id="acme")
    with t.session_factory() as s:
        acme_budget = s.execute(text(
            "SELECT id FROM budgets WHERE tenant_id='acme'")).scalar()
        # alert: globex tenant pointing at acme's budget -> rejected
        # v0.8.1: assert the FOREIGN KEY itself rejected it (a NOT
        # NULL/UNIQUE failure would prove nothing about tenant FKs).
        with pytest.raises(Exception, match="FOREIGN KEY constraint failed"):
            with s.begin_nested():
                s.execute(text(
                    "INSERT INTO alerts (tenant_id,budget_id,period_start,"
                    "threshold_pct,spent_usd,created_at) VALUES "
                    "('globex',:b,'2027-01-01',50,0.5,'2027-01-01')"), {"b": acme_budget})
        # same-tenant alert is fine
        s.execute(text(
            "INSERT INTO alerts (tenant_id,budget_id,period_start,"
            "threshold_pct,spent_usd,created_at) VALUES "
            "('acme',:b,'2027-01-01',50,0.5,'2027-01-01')"),
            {"b": acme_budget})
        # usage log: globex tenant referencing acme's reservation.
        # cached_input_tokens included: omitting it failed NOT NULL
        # in v0.8, so that test never proved the FK (v0.8.1 fix).
        with pytest.raises(Exception, match="FOREIGN KEY constraint failed"):
            with s.begin_nested():
                s.execute(text(
                    "INSERT INTO usage_logs (provider,model,tenant_id,"
                    "project_id,user_id,input_tokens,output_tokens,"
                    "cached_input_tokens,actual_cost,pricing_version,"
                    "reservation_id,created_at) VALUES "
                    "('g','m','globex','production','alice',1,1,0,0.001,1,:r,'2027-01-01')"),
                    {"r": r_fresh["id"]})
        # reservation: globex tenant referencing acme's usage log
        with pytest.raises(Exception, match="FOREIGN KEY constraint failed"):
            with s.begin_nested():
                s.execute(text(
                    "INSERT INTO budget_reservations (tenant_id,project_id,"
                    "user_id,amount_usd,status,usage_log_id,created_at) VALUES "
                    "('globex','production','alice',0.01,'settled',:u,'2027-01-01')"),
                    {"u": settled["id"]})
        # Positive controls: identical rows under the SAME tenant
        # succeed, so only the tenant mismatch was rejected above.
        r2 = t.reserve_budget("production", "alice", "0.01",
                              tenant_id="acme")
        s.execute(text(
            "INSERT INTO usage_logs (provider,model,tenant_id,"
            "project_id,user_id,input_tokens,output_tokens,"
            "cached_input_tokens,actual_cost,pricing_version,"
            "reservation_id,created_at) VALUES "
            "('g','m','acme','production','alice',1,1,0,0.001,1,:r,'2027-01-01')"),
            {"r": r2["id"]})
        s.execute(text(
            "INSERT INTO budget_reservations (tenant_id,project_id,"
            "user_id,amount_usd,status,usage_log_id,created_at) VALUES "
            "('acme','production','alice',0.01,'settled',:u,'2027-01-01')"),
            {"u": settled["id"]})
        s.commit()
        for tbl in ("alerts", "usage_logs", "budget_reservations"):
            fks = s.execute(text(f"PRAGMA foreign_key_list({tbl})")).fetchall()
            assert [f[3] for f in fks] == ["tenant_id",
                                           {"alerts": "budget_id",
                                            "usage_logs": "reservation_id",
                                            "budget_reservations": "usage_log_id"}[tbl]]

def _predecessor(db, alert_tenant="acme"):
    con = sqlite3.connect(db)
    con.executescript(f"""
        CREATE TABLE budgets (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100),
          scope VARCHAR(20), scope_id VARCHAR(100), period VARCHAR(20),
          limit_usd NUMERIC(18,8), hard_limit BOOLEAN);
        INSERT INTO budgets VALUES (1,'acme','project','production','monthly',5,0);
        CREATE TABLE alerts (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100),
          budget_id INTEGER REFERENCES budgets(id) ON DELETE CASCADE,
          period_start DATE, threshold_pct INTEGER, spent_usd NUMERIC(18,8),
          created_at DATETIME);
        INSERT INTO alerts VALUES (1,'{alert_tenant}',1,'2027-01-01',50,0.5,
          '2027-01-01 00:00:00');
    """)
    con.commit(); con.close()

def test_predecessor_gains_composite_fk_and_rerun_idempotent(tmp_path):
    db = tmp_path / "v07.db"; _predecessor(db)
    url = f"sqlite:///{db}"
    make_session_factory(url); make_session_factory(url)  # rerun safe
    con = sqlite3.connect(db); con.execute("PRAGMA foreign_keys=ON")
    assert con.execute("SELECT tenant_id,budget_id FROM alerts").fetchall() == [("acme", 1)]
    fks = con.execute("PRAGMA foreign_key_list(alerts)").fetchall()
    assert [(f[2], f[3], f[4], f[6]) for f in fks] == [
        ("budgets", "tenant_id", "tenant_id", "CASCADE"),
        ("budgets", "budget_id", "id", "CASCADE")]
    with pytest.raises(sqlite3.IntegrityError,
                       match="FOREIGN KEY constraint failed"):
        con.execute("INSERT INTO alerts (tenant_id,budget_id,period_start,"
                    "threshold_pct,spent_usd) VALUES ('globex',1,'2027-02-01',50,0.5)")
    con.rollback(); con.close()

def test_violating_predecessor_fails_closed_then_retry(tmp_path):
    db = tmp_path / "bad.db"; _predecessor(db, alert_tenant="globex")
    url = f"sqlite:///{db}"
    with pytest.raises(RuntimeError, match="fk_alerts_tenant_budget"):
        make_session_factory(url)
    # Rolled back: original row untouched, no composite FK added.
    con = sqlite3.connect(db)
    assert con.execute("SELECT tenant_id FROM alerts").fetchall() == [("globex",)]
    assert [f[3] for f in con.execute("PRAGMA foreign_key_list(alerts)")] == ["budget_id"]
    con.execute("UPDATE alerts SET tenant_id='acme'"); con.commit(); con.close()
    make_session_factory(url)  # retry after fix succeeds
    con = sqlite3.connect(db)
    assert [f[3] for f in con.execute("PRAGMA foreign_key_list(alerts)")] == [
        "tenant_id", "budget_id"]
    con.close()

def test_api_key_audit_trail(monkeypatch):
    c = client(monkeypatch)
    r = c.post("/api-keys", json={"tenant_id": "acme", "principal_id": "alice",
               "role": "user", "projects": ["p1"]}, headers=ADMIN)
    assert r.status_code == 201, r.text
    k = r.json(); hdr = {"X-API-Key": k["api_key"]}
    assert c.get("/models", headers=hdr).status_code == 200
    assert c.get("/models", headers={"X-API-Key": k["api_key"] + "x"}).status_code == 401
    assert c.get("/models", headers={"X-API-Key": "lct_unknown.secret"}).status_code == 401
    rot = c.post(f"/api-keys/{k['key_id']}/rotate", headers=ADMIN).json()
    assert c.post(f"/api-keys/{rot['key_id']}/revoke", headers=ADMIN).status_code == 200
    assert c.post(f"/api-keys/{rot['key_id']}/revoke", headers=ADMIN).status_code == 200

    # Admin only; user key (now revoked) and no key are rejected.
    assert c.get("/api-keys/audit-events").status_code == 401
    events = c.get("/api-keys/audit-events", headers=ADMIN).json()
    kinds = [(e["event_type"], e["key_id"]) for e in reversed(events)]
    assert kinds == [("created", k["key_id"]),
                     ("auth_succeeded", k["key_id"]),
                     ("auth_failed", k["key_id"]),
                     ("rotated", k["key_id"]),
                     ("created", rot["key_id"]),
                     ("revoked", rot["key_id"])]  # idempotent revoke: no 2nd event
    assert all(e["actor_id"] == "ops" for e in events
               if e["event_type"] in ("created", "revoked", "rotated"))
    failed = [e for e in events if e["event_type"] == "auth_failed"][0]
    assert failed["detail"] == {"reason": "wrong_secret"}
    assert failed["tenant_id"] == "acme" and failed["principal_id"] == "alice"
    rotated = [e for e in events if e["event_type"] == "rotated"][0]
    assert rotated["detail"] == {"rotated_to": rot["key_id"]}
    blob = json.dumps(events)
    assert k["api_key"] not in blob and rot["api_key"] not in blob
    assert "key_hash" not in blob
    # Filters work.
    only = c.get("/api-keys/audit-events",
                 params={"event_type": "revoked", "tenant_id": "acme"},
                 headers=ADMIN).json()
    assert len(only) == 1 and only[0]["key_id"] == rot["key_id"]
    assert c.get("/api-keys/audit-events", params={"tenant_id": "globex"},
                 headers=ADMIN).json() == []
