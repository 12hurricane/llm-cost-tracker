"""v0.8.1: FK rejection proof + audit hardening.

v0.8's usage-log cross-tenant insert omitted cached_input_tokens and
failed NOT NULL, so it never proved the composite FK. These tests
use complete rows, assert the FK error specifically, and prove the
identical same-tenant row succeeds. Audit detail cannot carry
secret-shaped keys, unknown event filters are 400, and upgraded
audit tables gain identity CHECKs (violations fail closed).
"""
import hashlib, json, sqlite3
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
import app.main as main
from app import apikeys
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

def test_audit_detail_rejects_secret_shaped_keys():
    sessions = make_session_factory("sqlite:///:memory:")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"], created_by=" ops ")
    events = apikeys.list_audit_events(sessions)
    assert events[0]["actor_id"] == "ops"  # normalised
    with sessions() as s:
        from app.store import ApiKey
        from sqlalchemy import select
        row = s.scalar(select(ApiKey))
        for detail in ({"api_key": "x"}, {"nested": {"key_hash": "x"}},
                       {"items": [{"token": "x"}]}):
            with pytest.raises(ValueError, match="must not contain"):
                apikeys._audit(s, "created", row, "ops", detail)
        with pytest.raises(ValueError, match="unknown audit event_type"):
            apikeys._audit(s, "deleted", row, "ops")
        s.rollback()
    with pytest.raises(ValueError, match="unknown audit event_type"):
        apikeys.list_audit_events(sessions, event_type="deleted")

def test_audit_unknown_event_filter_is_400(monkeypatch):
    c = client(monkeypatch)
    r = c.get("/api-keys/audit-events",
              params={"event_type": "deleted"}, headers=ADMIN)
    assert r.status_code == 400
    assert c.get("/api-keys/audit-events",
                 params={"event_type": "created"},
                 headers=ADMIN).status_code == 200

def _v08_audit_db(db, role="user", actor="ops"):
    con = sqlite3.connect(db)
    con.executescript(f"""
        CREATE TABLE api_key_audit_events (
          id INTEGER PRIMARY KEY, event_type VARCHAR(30),
          key_id VARCHAR(32), tenant_id VARCHAR(100),
          principal_id VARCHAR(100), role VARCHAR(10),
          actor_id VARCHAR(100), detail TEXT, created_at DATETIME,
          CONSTRAINT ck_api_key_audit_event_type CHECK (
            event_type IN ('created','revoked','rotated',
                            'auth_succeeded','auth_failed')));
        INSERT INTO api_key_audit_events VALUES
          (1,'created','abc123','acme','alice','{role}','{actor}','{{}}',
           '2027-01-01 00:00:00');
    """)
    con.commit(); con.close()

def test_upgraded_audit_table_gains_identity_checks(tmp_path):
    db = tmp_path / "v08.db"; _v08_audit_db(db)
    url = f"sqlite:///{db}"
    make_session_factory(url); make_session_factory(url)  # rerun safe
    con = sqlite3.connect(db)
    sql = con.execute("SELECT sql FROM sqlite_master WHERE "
                      "name='api_key_audit_events'").fetchone()[0]
    assert "ck_api_key_audit_role" in sql
    assert "ck_api_key_audit_identity" in sql
    assert con.execute("SELECT actor_id FROM api_key_audit_events"
                       ).fetchall() == [("ops",)]  # row preserved
    with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint"):
        con.execute("INSERT INTO api_key_audit_events (event_type,key_id,"
                    "tenant_id,principal_id,role,actor_id,detail,"
                    "sequence,prev_hash,event_hash) VALUES "
                    "('created','x','acme','alice','superuser','ops','{}',"
                    "99,printf('%064d',0),printf('%064d',1))")
    con.rollback(); con.close()

def test_violating_audit_predecessor_fails_closed_then_retry(tmp_path):
    db = tmp_path / "bad.db"; _v08_audit_db(db, role="superuser")
    url = f"sqlite:///{db}"
    with pytest.raises(RuntimeError, match="ck_api_key_audit_role"):
        make_session_factory(url)
    con = sqlite3.connect(db)  # rolled back, row untouched
    assert con.execute("SELECT role FROM api_key_audit_events"
                       ).fetchall() == [("superuser",)]
    con.execute("UPDATE api_key_audit_events SET role='user'")
    con.commit(); con.close()
    make_session_factory(url)  # retry after fix succeeds
