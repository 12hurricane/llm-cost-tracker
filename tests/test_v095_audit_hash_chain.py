"""v0.9.5: audit hash chain — tamper-evidence for the key trail.

Every audit event carries a global sequence, prev_hash and its own
SHA-256 over all stored fields; a singleton head row pins the tip.
Modified / deleted / reordered / inserted / truncated events must
fail verification. Historical rows are chained by migration (that
anchors them from upgrade on; it cannot prove pre-upgrade history).
"""
import hashlib, json, sqlite3, threading
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
import app.main as main
from app import apikeys
from app.service import CostTracker
from app.store import AUDIT_GENESIS_HASH, make_session_factory

ADMIN = {"X-API-Key": "ops-key"}
def h(k): return hashlib.sha256(k.encode()).hexdigest()

def seeded(url="sqlite:///:memory:"):
    sessions = make_session_factory(url)
    k = apikeys.create_api_key(sessions, "acme", "alice", "user",
                               ["p1"], created_by="ops")
    apikeys.revoke_api_key(sessions, k["key_id"], actor_id="ops")
    apikeys.create_api_key(sessions, "acme", "bob", "user",
                           ["p1"], created_by="ops")
    return sessions

def sql(sessions, stmt, **kw):
    with sessions() as s:
        s.execute(text(stmt), kw); s.commit()

def test_chain_links_and_verifies():
    sessions = seeded()
    events = sorted(apikeys.list_audit_events(sessions),
                    key=lambda e: e["sequence"])
    assert [e["sequence"] for e in events] == [1, 2, 3]
    assert events[0]["prev_hash"] == AUDIT_GENESIS_HASH
    for prev, cur in zip(events, events[1:]):
        assert cur["prev_hash"] == prev["event_hash"]
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] and out["events"] == 3
    assert out["last_sequence"] == 3
    assert out["head_hash"] == events[-1]["event_hash"]

def test_verify_endpoint_admin_only(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY",
              "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": h("ops-key")}]))
    main.tracker = CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))
    c = TestClient(main.app)
    assert c.get("/api-keys/audit-events/verify").status_code == 401
    r = c.get("/api-keys/audit-events/verify", headers=ADMIN)
    assert r.status_code == 200 and r.json()["valid"] is True

@pytest.mark.parametrize("tamper", [
    # modified field
    "UPDATE api_key_audit_events SET actor_id='mallory' WHERE sequence=2",
    # modified detail
    "UPDATE api_key_audit_events SET detail='{\"x\"\\:1}' WHERE sequence=1",
    # deleted middle event
    "DELETE FROM api_key_audit_events WHERE sequence=2",
    # truncated tip (head pin catches it)
    "DELETE FROM api_key_audit_events WHERE sequence=3",
    # forged hash
    "UPDATE api_key_audit_events SET event_hash=printf('%064d',7) "
    "WHERE sequence=2",
    # head rewritten to hide truncation is out of scope (external
    # anchor), but a head that disagrees with events is caught:
    "UPDATE api_key_audit_chain_head SET last_sequence=99 WHERE id=1",
])
def test_tampering_detected(tamper):
    sessions = seeded()
    assert apikeys.verify_audit_chain(sessions)["valid"]
    sql(sessions, tamper)
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] is False and out["error"]

def test_reordered_events_detected():
    sessions = seeded()
    sql(sessions, "UPDATE api_key_audit_events SET sequence=999 "
                  "WHERE sequence=2")
    sql(sessions, "UPDATE api_key_audit_events SET sequence=2 "
                  "WHERE sequence=3")
    sql(sessions, "UPDATE api_key_audit_events SET sequence=3 "
                  "WHERE sequence=999")
    assert apikeys.verify_audit_chain(sessions)["valid"] is False

def test_inserted_forged_event_detected_and_duplicate_sequence_rejected():
    sessions = seeded()
    # Even a correctly self-hashed forged next event disagrees with
    # the pinned head.
    from datetime import datetime, timezone
    from app.store import audit_event_hash
    events = apikeys.list_audit_events(sessions)
    tip = max(events, key=lambda e: e["sequence"])
    now = datetime.now(timezone.utc)
    digest = audit_event_hash(4, tip["event_hash"], "created",
                              tip["key_id"], "acme", "alice", "user",
                              "mallory", {}, now)
    sql(sessions,
        "INSERT INTO api_key_audit_events (event_type,key_id,tenant_id,"
        "principal_id,role,actor_id,detail,created_at,sequence,"
        "prev_hash,event_hash) VALUES ('created',:k,'acme','alice',"
        "'user','mallory','{}',:t,4,:p,:h)",
        k=tip["key_id"], t=now, p=tip["event_hash"], h=digest)
    assert apikeys.verify_audit_chain(sessions)["valid"] is False
    with pytest.raises(Exception):  # UNIQUE(sequence) at the DB level
        sql(sessions,
            "INSERT INTO api_key_audit_events (event_type,key_id,"
            "tenant_id,principal_id,role,actor_id,detail,created_at,"
            "sequence,prev_hash,event_hash) VALUES ('created',:k,"
            "'acme','alice','user','mallory','{}',:t,4,:p,:h)",
            k=tip["key_id"], t=now, p=tip["event_hash"], h=digest)

def test_historical_rows_chained_by_migration_then_continue(tmp_path):
    db = tmp_path / "pre095.db"
    con = sqlite3.connect(db)
    con.executescript("""
        CREATE TABLE api_key_audit_events (
          id INTEGER PRIMARY KEY, event_type VARCHAR(30),
          key_id VARCHAR(32), tenant_id VARCHAR(100),
          principal_id VARCHAR(100), role VARCHAR(10),
          actor_id VARCHAR(100), detail TEXT, created_at DATETIME);
        INSERT INTO api_key_audit_events VALUES
          (1,'created','abc123','acme','alice','user','ops','{}',
           '2027-01-01 00:00:00'),
          (2,'revoked','abc123','acme','alice','user','ops','{}',
           '2027-01-01 01:00:00');
    """)
    con.commit(); con.close()
    url = f"sqlite:///{db}"
    sessions = make_session_factory(url)
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] and out["events"] == 2
    apikeys.create_api_key(sessions, "acme", "carol", "user", ["p1"],
                           created_by="ops")
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] and out["last_sequence"] == 3
    make_session_factory(url)  # rerun: verify, never re-hash
    assert apikeys.verify_audit_chain(sessions)["valid"]
    # Tamper after chaining: next startup refuses to bless it.
    sql(sessions, "UPDATE api_key_audit_events SET actor_id='mallory' "
                  "WHERE sequence=1")
    with pytest.raises(RuntimeError, match="hash chain"):
        make_session_factory(url)

def test_concurrent_appends_never_fork_sqlite(tmp_path):
    url = f"sqlite:///{tmp_path/'chain.db'}"
    make_session_factory(url)
    errors = []
    def worker(i):
        try:
            apikeys.create_api_key(make_session_factory(url), "acme",
                                   f"user{i}", "user", ["p1"],
                                   created_by="ops")
        except Exception as e:  # noqa: BLE001 - asserted below
            errors.append(e)
    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(8)]
    [t.start() for t in threads]
    [t.join(timeout=60) for t in threads]
    assert not errors
    sessions = make_session_factory(url)
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] and out["events"] == 8
    seqs = sorted(e["sequence"]
                  for e in apikeys.list_audit_events(sessions))
    assert seqs == list(range(1, 9))
