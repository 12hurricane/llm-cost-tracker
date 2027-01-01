import hashlib, json
from fastapi.testclient import TestClient
import app.main as main
from app.service import CostTracker
from app.store import make_session_factory

def h(k): return hashlib.sha256(k.encode()).hexdigest()
ALICE={"X-API-Key":"alice-key"}; BOB={"X-API-Key":"bob-key"}; ADMIN={"X-API-Key":"ops-key"}

def client(monkeypatch):
    monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id":"alice","role":"user","projects":["p1"],"key_sha256":h("alice-key")},
        {"id":"bob","role":"user","projects":["p2"],"key_sha256":h("bob-key")},
        {"id":"ops","role":"admin","projects":["*"],"key_sha256":h("ops-key")}]))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def usage(pid, uid): return {"provider":"groq","model":"llama-3.1-8b-instant","input_tokens":10,"output_tokens":5,"project_id":pid,"user_id":uid}

def test_tenant_isolation(monkeypatch):
    c=client(monkeypatch)
    assert c.post("/usage",json=usage("p1","alice"),headers=ALICE).status_code==201
    assert c.post("/usage",json=usage("p2","alice"),headers=ALICE).status_code==403
    assert c.post("/usage",json=usage("p1","bob"),headers=ALICE).status_code==403
    assert c.get("/spending/project/p1",headers=ALICE).status_code==200
    assert c.get("/spending/project/p2",headers=ALICE).status_code==403
    assert c.get("/spending/user/bob",headers=ALICE).status_code==403
    assert [r["project_id"] for r in c.get("/usage",headers=ALICE).json()]==["p1"]
    assert c.get("/usage",params={"project_id":"p2"},headers=ALICE).status_code==403
    assert c.get("/budgets/check",params={"project_id":"p2","user_id":"alice"},headers=ALICE).status_code==403
    # admin any project, user cannot admin
    assert c.get("/spending/project/p2",headers=ADMIN).status_code==200
    assert c.post("/budgets",json={"scope":"project","scope_id":"p2","limit_usd":"1"},headers=ADMIN).status_code==201
    assert c.get("/budgets",headers=ALICE).json()==[]
    assert len(c.get("/budgets",headers=ADMIN).json())==1
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"0.06","output_per_1m":"0.09"},headers=ALICE).status_code==403

def test_legacy_user_key_scoped_to_default(monkeypatch):
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY","legacy")
    monkeypatch.delenv("LLM_COST_TRACKER_USER_PROJECTS", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_USER_ID", raising=False)
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    c=TestClient(main.app); hdr={"X-API-Key":"legacy"}
    assert c.post("/usage",json=usage("default","default"),headers=hdr).status_code==201
    assert c.post("/usage",json=usage("other","default"),headers=hdr).status_code==403
