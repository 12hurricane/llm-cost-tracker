"""v0.6.2: identifiers normalised BEFORE wildcard checks, all paths.

Regression: a user key created with tenant_id=" * " passed the
wildcard check, was stored trimmed as "*", and matched every tenant.
"""
import hashlib, json
import pytest
from fastapi.testclient import TestClient
import app.main as main
from app import apikeys
from app.auth import Principal
from app.service import CostTracker
from app.store import ApiKey, make_session_factory

ADMIN = {"X-API-Key": "ops-key"}
def h(k): return hashlib.sha256(k.encode()).hexdigest()

def client(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY",
              "LLM_COST_TRACKER_TENANT_ID", "LLM_COST_TRACKER_USER_PROJECTS",
              "LLM_COST_TRACKER_USER_ID"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"], "key_sha256": h("ops-key")}]))
    main.tracker = CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def usage(pid="p1", uid="alice", tid=None):
    d = {"provider": "groq", "model": "llama-3.1-8b-instant",
         "input_tokens": 10, "output_tokens": 5, "project_id": pid, "user_id": uid}
    if tid is not None: d["tenant_id"] = tid
    return d

def test_whitespace_wildcard_user_key_rejected_rest(monkeypatch):
    c = client(monkeypatch)
    for body in ({"tenant_id": " * ", "principal_id": "eve", "projects": ["p1"]},
                 {"tenant_id": "\t*\n", "principal_id": "eve", "projects": ["p1"]},
                 {"tenant_id": "acme", "principal_id": "eve", "projects": [" * "]},
                 {"tenant_id": "acme", "principal_id": "eve", "projects": ["p1", " p1 "]}):
        r = c.post("/api-keys", json=body, headers=ADMIN)
        assert r.status_code == 400, (body, r.text)
    assert c.get("/api-keys", headers=ADMIN).json() == []

def test_normalised_ids_stored_and_enforced_rest(monkeypatch):
    c = client(monkeypatch)
    r = c.post("/api-keys", json={"tenant_id": " acme ", "principal_id": " alice ",
                                  "projects": [" p1 "]}, headers=ADMIN)
    assert r.status_code == 201, r.text
    k = r.json()
    assert (k["tenant_id"], k["principal_id"], k["projects"]) == ("acme", "alice", ["p1"])
    hdr = {"X-API-Key": k["api_key"]}
    # padded own ids work and are stored normalised
    assert c.post("/usage", json=usage(" p1 ", " alice ", " acme "), headers=hdr).status_code == 201
    rows = c.get("/usage", headers=hdr).json()
    assert rows[0]["tenant_id"] == "acme" and rows[0]["project_id"] == "p1"
    # whitespace wildcard / other tenant never honoured
    for tid in (" * ", "*", " globex "):
        assert c.post("/usage", json=usage(tid=tid), headers=hdr).status_code == 403, tid
        assert c.get(f"/spending/project/p1?tenant_id={tid}", headers=hdr).status_code == 403, tid
    assert c.post("/usage", json=usage(pid=" * "), headers=hdr).status_code == 403
    assert c.get("/spending/project/%20*%20", headers=hdr).status_code == 403

def test_env_principal_whitespace_wildcard_fails_closed(monkeypatch):
    c = client(monkeypatch)
    for entry in ({"id": "eve", "role": "user", "tenant_id": " * ",
                   "projects": ["p1"], "key_sha256": h("eve-key")},
                  {"id": "eve", "role": "user", "tenant_id": "acme",
                   "projects": [" * "], "key_sha256": h("eve-key")},
                  {"id": "eve", "role": "admin", "tenant_id": " acme ",
                   "projects": ["*"], "key_sha256": h("eve-key")}):
        monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([entry]))
        assert c.get("/ready").status_code == 503, entry
        assert c.get("/models", headers={"X-API-Key": "eve-key"}).status_code == 503, entry
    # padded ordinary env principal is normalised, not a distinct identity
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": " alice ", "role": "user", "tenant_id": " acme ",
         "projects": [" p1 "], "key_sha256": h("alice-key")}]))
    hdr = {"X-API-Key": "alice-key"}
    assert c.post("/usage", json=usage(), headers=hdr).status_code == 201
    assert c.post("/usage", json=usage(tid="globex"), headers=hdr).status_code == 403

def test_legacy_whitespace_wildcard_fails_closed(monkeypatch):
    c = client(monkeypatch)
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", "user-key")
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_API_KEY", "admin-key")
    hdr = {"X-API-Key": "user-key"}
    for var, val in (("LLM_COST_TRACKER_TENANT_ID", " * "),
                     ("LLM_COST_TRACKER_USER_PROJECTS", "p1, * ")):
        monkeypatch.setenv(var, val)
        assert c.get("/models", headers=hdr).status_code == 503, var
        monkeypatch.delenv(var)
    monkeypatch.setenv("LLM_COST_TRACKER_TENANT_ID", " acme ")
    monkeypatch.setenv("LLM_COST_TRACKER_USER_PROJECTS", " p1 ")
    monkeypatch.setenv("LLM_COST_TRACKER_USER_ID", " alice ")
    assert c.post("/usage", json=usage(), headers=hdr).status_code == 201
    assert c.post("/usage", json=usage(tid=" * "), headers=hdr).status_code == 403

def test_prefix_wildcard_db_row_fails_closed_and_cannot_rotate(monkeypatch):
    c = client(monkeypatch)
    sessions = main.tracker.session_factory
    with sessions() as s:  # pre-fix row exactly as the bug stored it
        s.add(ApiKey(key_id="badwild1", key_hash=h("bad-secret"), tenant_id="*",
                     principal_id="eve", role="user",
                     projects=json.dumps(["p1"]), created_by="admin"))
        s.add(ApiKey(key_id="badwild2", key_hash=h("bad2-secret"), tenant_id="acme",
                     principal_id="eve", role="user",
                     projects=json.dumps([" * "]), created_by="admin"))
        s.commit()
    for key in ("lct_badwild1.bad-secret", "lct_badwild2.bad2-secret"):
        hdr = {"X-API-Key": key}
        assert c.get("/models", headers=hdr).status_code == 401, key
        assert c.get("/spending/project/p1?tenant_id=globex", headers=hdr).status_code == 401
    with pytest.raises(apikeys.ApiKeyConflict):
        apikeys.rotate_api_key(sessions, "badwild1")
    # Principal defence in depth, independent of storage path
    p = Principal("eve", "user", (" * ",), " * ")
    assert not p.can_tenant("acme") and not p.can_tenant("*") and not p.can_project("p1")
