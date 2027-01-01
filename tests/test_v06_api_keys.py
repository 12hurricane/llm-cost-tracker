import hashlib, json, threading
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
from sqlalchemy import select, update
import app.main as main
from app import apikeys
from app.service import CostTracker
from app.store import ApiKey, make_session_factory

ADMIN={"X-API-Key":"ops-key"}
def h(k): return hashlib.sha256(k.encode()).hexdigest()
def client(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id":"ops","role":"admin","projects":["*"],"key_sha256":h("ops-key")}]))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)
def usage(pid,uid,tid=None):
    d={"provider":"groq","model":"llama-3.1-8b-instant","input_tokens":10,"output_tokens":5,"project_id":pid,"user_id":uid}
    if tid: d["tenant_id"]=tid
    return d
def make(c,**kw):
    body={"tenant_id":"acme","principal_id":"alice","role":"user","projects":["p1"]}; body.update(kw)
    r=c.post("/api-keys",json=body,headers=ADMIN); assert r.status_code==201, r.text
    return r.json()

def test_create_list_auth_isolation_and_no_secret_stored(monkeypatch):
    c=client(monkeypatch); k=make(c); hdr={"X-API-Key":k["api_key"]}
    assert k["api_key"].startswith("lct_") and k["active"]
    listed=c.get("/api-keys",headers=ADMIN).json()
    assert len(listed)==1 and "api_key" not in listed[0] and "key_hash" not in listed[0]
    assert k["api_key"] not in json.dumps(listed)
    with main.tracker.session_factory() as s:
        row=s.scalar(select(ApiKey))
        assert k["api_key"] not in row.key_hash and len(row.key_hash)==64
    assert c.post("/usage",json=usage("p1","alice"),headers=hdr).status_code==201
    assert c.post("/usage",json=usage("p2","alice"),headers=hdr).status_code==403
    assert c.post("/usage",json=usage("p1","bob"),headers=hdr).status_code==403
    assert c.post("/usage",json=usage("p1","alice","globex"),headers=hdr).status_code==403
    assert c.get("/spending/project/p1",headers=hdr).status_code==200
    # wrong secret / malformed
    assert c.get("/models",headers={"X-API-Key":k["api_key"]+"x"}).status_code==401
    assert c.get("/models",headers={"X-API-Key":"lct_nope"}).status_code==401
    listed=c.get("/api-keys",headers=ADMIN).json()
    assert listed[0]["last_used_at"] is not None

def test_user_cannot_manage_keys_and_validation(monkeypatch):
    c=client(monkeypatch); k=make(c); hdr={"X-API-Key":k["api_key"]}
    assert c.post("/api-keys",json={"tenant_id":"acme","principal_id":"x","role":"admin"},headers=hdr).status_code==403
    assert c.get("/api-keys",headers=hdr).status_code==403
    assert c.post(f"/api-keys/{k['key_id']}/revoke",headers=hdr).status_code==403
    assert c.post(f"/api-keys/{k['key_id']}/rotate",headers=hdr).status_code==403
    for body in ({"projects":["*"]},{"tenant_id":"*"},{"role":"superuser"},
                 {"expires_at":"2020-01-01T00:00:00Z"},{"principal_id":""}):
        b={"tenant_id":"acme","principal_id":"alice","projects":["p1"]}; b.update(body)
        assert c.post("/api-keys",json=b,headers=ADMIN).status_code in (400,422), body

def test_revoke_immediate_idempotent_and_rotate(monkeypatch):
    c=client(monkeypatch); k=make(c); hdr={"X-API-Key":k["api_key"]}
    assert c.get("/models",headers=hdr).status_code==200
    r=c.post(f"/api-keys/{k['key_id']}/revoke",headers=ADMIN); assert r.status_code==200 and not r.json()["active"]
    assert c.get("/models",headers=hdr).status_code==401  # next request
    assert c.post(f"/api-keys/{k['key_id']}/revoke",headers=ADMIN).status_code==200
    assert c.post(f"/api-keys/{k['key_id']}/rotate",headers=ADMIN).status_code==409
    assert c.post("/api-keys/unknown/revoke",headers=ADMIN).status_code==404
    k2=make(c,principal_id="carol")
    rot=c.post(f"/api-keys/{k2['key_id']}/rotate",headers=ADMIN)
    assert rot.status_code==201 and rot.json()["rotated_from"]==k2["key_id"]
    assert c.get("/models",headers={"X-API-Key":k2["api_key"]}).status_code==401
    assert c.get("/models",headers={"X-API-Key":rot.json()["api_key"]}).status_code==200

def test_expired_key_rejected(monkeypatch):
    c=client(monkeypatch)
    exp=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
    k=make(c,expires_at=exp); hdr={"X-API-Key":k["api_key"]}
    assert c.get("/models",headers=hdr).status_code==200
    with main.tracker.session_factory() as s:
        s.execute(update(ApiKey).values(expires_at=datetime.now(timezone.utc)-timedelta(seconds=1))); s.commit()
    assert c.get("/models",headers=hdr).status_code==401
    assert c.post(f"/api-keys/{k['key_id']}/rotate",headers=ADMIN).status_code==409

def test_db_key_works_without_env_and_ready(monkeypatch):
    c=client(monkeypatch); k=make(c)
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    assert c.get("/models",headers={"X-API-Key":k["api_key"]}).status_code==200
    r=c.get("/ready"); assert r.status_code==200 and r.json()["auth_mode"]=="database"
    assert c.get("/models",headers=ADMIN).status_code==503

def test_concurrent_rotate_only_one_wins(monkeypatch, tmp_path):
    c=client(monkeypatch)
    # File DB: in-memory StaticPool shares ONE connection across threads
    # (sqlite3 API misuse), which is not how concurrent writers run.
    main.tracker=CostTracker(session_factory=make_session_factory(f"sqlite:///{tmp_path}/k.db"))
    k=make(c)
    sessions=main.tracker.session_factory; results,errors=[],[]
    def rot():
        try: results.append(apikeys.rotate_api_key(sessions,k["key_id"]))
        except Exception as e: errors.append(e)
    ts=[threading.Thread(target=rot) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert len(results)==1 and len(errors)==3
    assert all(isinstance(e,apikeys.ApiKeyConflict) for e in errors)
