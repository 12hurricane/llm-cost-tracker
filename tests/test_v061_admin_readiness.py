"""v0.6.1: explicit global admin keys; readiness missing-vs-invalid."""
import hashlib, json
from fastapi.testclient import TestClient
import app.main as main
from app import apikeys
from app.service import CostTracker
from app.store import ApiKey, make_session_factory

ADMIN = {"X-API-Key": "ops-key"}
def h(k): return hashlib.sha256(k.encode()).hexdigest()

def client(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"], "key_sha256": h("ops-key")}]))
    main.tracker = CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def test_admin_key_misleading_scope_rejected_explicit_global_works(monkeypatch):
    c = client(monkeypatch)
    for body in ({"tenant_id": "acme", "principal_id": "a2", "role": "admin"},
                 {"tenant_id": "*", "principal_id": "a2", "role": "admin", "projects": ["p1"]},
                 {"principal_id": "a2", "role": "admin", "projects": ["p1", "*"]}):
        r = c.post("/api-keys", json=body, headers=ADMIN)
        assert r.status_code == 400, (body, r.text)
    # explicit global (tenant omitted -> "*") works across tenants
    r = c.post("/api-keys", json={"principal_id": "a2", "role": "admin"}, headers=ADMIN)
    assert r.status_code == 201, r.text
    k = r.json()
    assert k["tenant_id"] == "*" and k["projects"] == ["*"] and k["scope"] == "global"
    hdr = {"X-API-Key": k["api_key"]}
    assert c.get("/spending/project/p1?tenant_id=globex", headers=hdr).status_code == 200
    assert c.get("/api-keys", headers=hdr).status_code == 200
    # user key omitting tenant is still rejected (wildcard user)
    assert c.post("/api-keys", json={"principal_id": "u", "projects": ["p1"]},
                  headers=ADMIN).status_code == 400

def test_env_admin_misleading_scope_fails_closed(monkeypatch):
    c = client(monkeypatch)
    for entry in ({"id": "ops", "role": "admin", "tenant_id": "acme",
                   "projects": ["*"], "key_sha256": h("ops-key")},
                  {"id": "ops", "role": "admin", "projects": ["p1"],
                   "key_sha256": h("ops-key")}):
        monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([entry]))
        assert c.get("/ready").status_code == 503
        assert c.get("/models", headers=ADMIN).status_code == 503

def test_readiness_missing_vs_invalid_env_with_db_key(monkeypatch):
    c = client(monkeypatch)
    r = c.post("/api-keys", json={"tenant_id": "acme", "principal_id": "alice",
                                  "projects": ["p1"]}, headers=ADMIN)
    hdr = {"X-API-Key": r.json()["api_key"]}
    # missing env + active DB key -> ready, requests work
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    assert c.get("/ready").json()["auth_mode"] == "database"
    assert c.get("/models", headers=hdr).status_code == 200
    # invalid env + active DB key -> NOT ready, consistent with requests
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", "not-json")
    assert c.get("/ready").status_code == 503
    assert c.get("/models", headers=hdr).status_code == 503
    # missing env, no DB keys -> not ready
    main.tracker = CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    assert c.get("/ready").status_code == 503

def test_rotate_legacy_misleading_admin_normalises_to_global(monkeypatch):
    c = client(monkeypatch)
    sessions = main.tracker.session_factory
    with sessions() as s:  # pre-v0.6.1 row: named tenant/projects, never enforced
        s.add(ApiKey(key_id="legacyadmin1", key_hash=h("old-secret"),
                     tenant_id="acme", principal_id="oldops", role="admin",
                     projects=json.dumps(["p1"]), created_by="admin"))
        s.commit()
    out = apikeys.rotate_api_key(sessions, "legacyadmin1")
    assert out["tenant_id"] == "*" and out["projects"] == ["*"] and out["scope"] == "global"
    assert c.get("/models", headers={"X-API-Key": out["api_key"]}).status_code == 200
