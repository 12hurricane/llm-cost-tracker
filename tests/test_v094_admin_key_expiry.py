import hashlib, json, threading
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
from sqlalchemy import select, update
import app.main as main
from app import apikeys
from app.service import CostTracker
from app.store import ApiKey, ApiKeyAuditEvent, make_session_factory

ADMIN = {"X-API-Key": "ops-key"}
def h(k): return hashlib.sha256(k.encode()).hexdigest()
def client(monkeypatch, url="sqlite:///:memory:"):
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY",
              "LLM_COST_TRACKER_ADMIN_KEY_DEFAULT_DAYS",
              "LLM_COST_TRACKER_ADMIN_KEY_MAX_DAYS"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": h("ops-key")}]))
    main.tracker = CostTracker(session_factory=make_session_factory(url))
    return TestClient(main.app)
def mk_admin(c, **kw):
    body = {"principal_id": "root2", "role": "admin"}; body.update(kw)
    return c.post("/api-keys", json=body, headers=ADMIN)
def days_until(iso):
    return (datetime.fromisoformat(iso)
            - datetime.now(timezone.utc)).total_seconds() / 86400

def test_admin_default_expiry_and_cap(monkeypatch):
    c = client(monkeypatch)
    r = mk_admin(c); assert r.status_code == 201, r.text
    assert 29 < days_until(r.json()["expires_at"]) <= 30
    far = (datetime.now(timezone.utc) + timedelta(days=365)).isoformat()
    assert mk_admin(c, expires_at=far).status_code == 400
    ok = (datetime.now(timezone.utc) + timedelta(days=90)).isoformat()
    assert mk_admin(c, principal_id="root3", expires_at=ok).status_code == 201
    # user keys unchanged: no forced expiry
    u = c.post("/api-keys", headers=ADMIN, json={
        "tenant_id": "acme", "principal_id": "alice",
        "role": "user", "projects": ["p1"]})
    assert u.status_code == 201 and u.json()["expires_at"] is None
    # invalid policy fails closed, creates nothing
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_KEY_DEFAULT_DAYS", "100")
    assert mk_admin(c, principal_id="root4").status_code == 400
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_KEY_DEFAULT_DAYS", "x")
    assert mk_admin(c, principal_id="root4").status_code == 400

def test_rotation_caps_legacy_admin_and_never_escalates(monkeypatch):
    c = client(monkeypatch)
    k = mk_admin(c).json()
    # simulate pre-v0.9.4 legacy admin: no expiry, still works
    with main.tracker.session_factory() as s:
        s.execute(update(ApiKey).where(ApiKey.key_id == k["key_id"])
                  .values(expires_at=None)); s.commit()
    assert c.get("/api-keys", headers={"X-API-Key": k["api_key"]}).status_code == 200
    rot = c.post(f"/api-keys/{k['key_id']}/rotate", headers=ADMIN)
    assert rot.status_code == 201, rot.text
    assert rot.json()["role"] == "admin"
    assert 29 < days_until(rot.json()["expires_at"]) <= 30
    # user rotation stays user/tenant-scoped
    u = c.post("/api-keys", headers=ADMIN, json={
        "tenant_id": "acme", "principal_id": "alice",
        "role": "user", "projects": ["p1"]}).json()
    ru = c.post(f"/api-keys/{u['key_id']}/rotate", headers=ADMIN).json()
    assert ru["role"] == "user" and ru["tenant_id"] == "acme"
    assert c.get("/api-keys", headers={"X-API-Key": ru["api_key"]}).status_code == 403

def test_emergency_revoke_admins_and_recovery(monkeypatch):
    c = client(monkeypatch)
    a1, a2 = mk_admin(c).json(), mk_admin(c, principal_id="root3").json()
    u = c.post("/api-keys", headers=ADMIN, json={
        "tenant_id": "acme", "principal_id": "alice",
        "role": "user", "projects": ["p1"]}).json()
    # user cannot trigger it
    assert c.post("/api-keys/emergency-revoke-admins",
                  headers={"X-API-Key": u["api_key"]}).status_code == 403
    r = c.post("/api-keys/emergency-revoke-admins", headers=ADMIN)
    assert r.status_code == 200 and r.json()["revoked_admin_keys"] == 2
    for a in (a1, a2):  # dead on next request
        assert c.get("/api-keys",
                     headers={"X-API-Key": a["api_key"]}).status_code == 401
    assert c.get("/models", headers={"X-API-Key": u["api_key"]}).status_code == 200
    # idempotent; env break-glass still works and can mint a fresh admin
    r2 = c.post("/api-keys/emergency-revoke-admins", headers=ADMIN)
    assert r2.json()["revoked_admin_keys"] == 0
    assert mk_admin(c, principal_id="recovered").status_code == 201
    with main.tracker.session_factory() as s:
        ev = s.scalars(select(ApiKeyAuditEvent).where(
            ApiKeyAuditEvent.event_type == "revoked")).all()
        assert len(ev) == 2 and all(e.role == "admin" for e in ev)

def test_concurrent_emergency_revoke_claims_each_key_once(monkeypatch, tmp_path):
    c = client(monkeypatch, f"sqlite:///{tmp_path}/k.db")
    for i in range(3):
        assert mk_admin(c, principal_id=f"root{i}").status_code == 201
    sessions = main.tracker.session_factory
    totals, errors = [], []
    def run():
        try: totals.append(
            apikeys.emergency_revoke_admin_keys(sessions)["revoked_admin_keys"])
        except Exception as e: errors.append(e)
    ts = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errors and sum(totals) == 3
