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

import pytest
from app.auth import AuthConfigError, principal_for_key

def _cfg(monkeypatch, entries):
    for v in ("LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY","LLM_COST_TRACKER_AUTH_DISABLED"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON",
                       entries if isinstance(entries,str) else json.dumps(entries))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

@pytest.mark.parametrize("role", ["uesr","disabled","","superuser","Admin","USER",None,123])
def test_invalid_role_fails_closed(monkeypatch, role):
    c=_cfg(monkeypatch,[{"id":"x","role":role,"projects":["*"],"key_sha256":h("k")}])
    r=c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"1","output_per_1m":"1"},headers={"X-API-Key":"k"})
    assert r.status_code==503  # never admin, never success
    assert c.get("/models",headers={"X-API-Key":"k"}).status_code==503
    with pytest.raises(AuthConfigError): principal_for_key("k")

@pytest.mark.parametrize("entries", [
    [{"id":"a","role":"user","projects":[],"key_sha256":h("k")},{"id":"a","role":"admin","projects":[],"key_sha256":h("k2")}],
    [{"id":"a","role":"user","projects":[],"key_sha256":h("k")},{"id":"b","role":"admin","projects":[],"key_sha256":h("k")}],
    [{"id":"a","role":"user","projects":[],"key_sha256":"not-a-hash"}],
    [{"id":"a","role":"user","projects":[],"key_sha256":""}],
    [{"id":"","role":"user","projects":[],"key_sha256":h("k")}],
    [{"id":"a","role":"user","projects":"p1","key_sha256":h("k")}],
    [{"id":"a","role":"user","projects":[123],"key_sha256":h("k")}],
    [{"id":"a","role":"user","projects":["p","p"],"key_sha256":h("k")}],
    [{"id":"a","role":"user","key_sha256":h("k"),"extra":1}],
    [], {"id":"a"}, "not json",
])
def test_invalid_principal_config_fails_closed(monkeypatch, entries):
    c=_cfg(monkeypatch,entries)
    assert c.get("/models",headers={"X-API-Key":"k"}).status_code==503
    assert h("k") not in c.get("/models",headers={"X-API-Key":"k"}).text

def test_valid_roles_and_admin_explicit(monkeypatch):
    c=client(monkeypatch)
    assert c.get("/models",headers=ALICE).status_code==200
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"0.06","output_per_1m":"0.09"},headers=ADMIN).status_code==201
    assert c.get("/reservations/stale",headers=ALICE).status_code==403
    assert c.get("/reservations/stale",headers=ADMIN).status_code==200

# --- v0.4.2: wildcard user, dev bypass != admin, readiness --------------

def test_user_wildcard_projects_rejected_fail_closed(monkeypatch):
    c=_cfg(monkeypatch,[
        {"id":"alice","role":"user","projects":["*"],"key_sha256":h("alice-key")},
        {"id":"ops","role":"admin","projects":["*"],"key_sha256":h("ops-key")}])
    # Config is invalid as a whole: nobody gets access, admin included,
    # and alice certainly cannot reach another project any way.
    for hdr in (ALICE, ADMIN):
        assert c.get("/usage",params={"project_id":"p2"},headers=hdr).status_code==503
        assert c.post("/usage",json=usage("p2","alice"),headers=hdr).status_code==503
        assert c.get("/spending/project/p2",headers=hdr).status_code==503
        assert c.get("/budgets",headers=hdr).status_code==503
        assert c.get("/budgets/check",params={"project_id":"p2","user_id":"alice"},headers=hdr).status_code==503
    assert c.get("/ready").status_code==503
    with pytest.raises(AuthConfigError): principal_for_key("alice-key")
    # Wildcard mixed with explicit projects is still rejected.
    c=_cfg(monkeypatch,[{"id":"alice","role":"user","projects":["p1","*"],"key_sha256":h("alice-key")}])
    assert c.get("/models",headers=ALICE).status_code==503

def test_legacy_user_projects_wildcard_rejected(monkeypatch):
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY","legacy")
    monkeypatch.setenv("LLM_COST_TRACKER_USER_PROJECTS","*")
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    c=TestClient(main.app)
    assert c.get("/spending/project/anything",headers={"X-API-Key":"legacy"}).status_code==503
    assert c.get("/ready").status_code==503

def test_admin_wildcard_global_access_still_works(monkeypatch):
    c=client(monkeypatch)  # ops admin projects ["*"], alice p1 only
    assert c.get("/spending/project/any-project",headers=ADMIN).status_code==200
    assert c.post("/usage",json=usage("any-project","anyone"),headers=ADMIN).status_code==201
    assert c.get("/ready").json()=={"status":"ready","auth_mode":"configured"}

def test_dev_bypass_removed_no_unauthenticated_access(monkeypatch):
    # v0.4.3: the bypass is gone entirely. Even with the old env var
    # set, unauthenticated callers get 503 (unconfigured) everywhere,
    # user and admin routes alike — never 200, never admin.
    for v in ("LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY","LLM_COST_TRACKER_PRINCIPALS_JSON"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_AUTH_DISABLED","true")
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    c=TestClient(main.app)
    assert c.get("/health").status_code==200
    assert c.get("/ready").status_code==503
    assert c.get("/models").status_code==503
    assert c.get("/usage").status_code==503
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"1","output_per_1m":"1"}).status_code==503
    assert c.post("/budgets",json={"scope":"project","scope_id":"p1","limit_usd":"1"}).status_code==503
    assert c.get("/reservations/stale").status_code==503
    assert c.post("/reservations/recovery/sweep").status_code==503
    assert c.post("/reservations/1/reconcile",json={"action":"mark_reconciliation_required"}).status_code==503

def test_readiness_invalid_and_unconfigured(monkeypatch):
    # Invalid role / duplicate id / duplicate hash: health ok, ready 503.
    for entries in (
        [{"id":"x","role":"uesr","projects":[],"key_sha256":h("k")}],
        [{"id":"a","role":"user","projects":[],"key_sha256":h("k")},
         {"id":"a","role":"admin","projects":[],"key_sha256":h("k2")}],
        [{"id":"a","role":"user","projects":[],"key_sha256":h("k")},
         {"id":"b","role":"admin","projects":[],"key_sha256":h("k")}]):
        c=_cfg(monkeypatch,entries)
        assert c.get("/health").status_code==200
        r=c.get("/ready"); assert r.status_code==503 and h("k") not in r.text
    # Unconfigured (no keys, no dev flag): not ready, fail closed.
    for v in ("LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY",
              "LLM_COST_TRACKER_PRINCIPALS_JSON","LLM_COST_TRACKER_AUTH_DISABLED"):
        monkeypatch.delenv(v, raising=False)
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    c=TestClient(main.app)
    assert c.get("/health").status_code==200
    assert c.get("/ready").status_code==503
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"1","output_per_1m":"1"}).status_code==503

def test_startup_validation_records_readiness(monkeypatch):
    c=_cfg(monkeypatch,[{"id":"alice","role":"user","projects":["*"],"key_sha256":h("alice-key")}])
    with TestClient(main.app) as started:  # runs startup handler
        assert started.get("/ready").status_code==503
        assert main.app.state.auth_ready is False
    c=client(monkeypatch)
    with TestClient(main.app) as started:
        assert started.get("/ready").status_code==200
        assert main.app.state.auth_ready is True

# --- v0.4.4: duplicate legacy credentials fail closed ----------------

def _legacy_client(monkeypatch, user, admin, principals=None):
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", user)
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_API_KEY", admin)
    if principals is None:
        monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON", raising=False)
    else:
        monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps(principals))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def test_identical_legacy_user_admin_keys_rejected(monkeypatch):
    c=_legacy_client(monkeypatch, "shared-secret", "shared-secret")
    hdr={"X-API-Key":"shared-secret"}
    # Never admin, never user: whole auth config fails closed.
    assert c.get("/health").status_code==200
    r=c.get("/ready"); assert r.status_code==503 and "shared-secret" not in r.text
    assert c.get("/models",headers=hdr).status_code==503
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"1","output_per_1m":"1"},headers=hdr).status_code==503
    assert c.get("/reservations/stale",headers=hdr).status_code==503
    with pytest.raises(AuthConfigError): principal_for_key("shared-secret")
    with pytest.raises(AuthConfigError): principal_for_key(None)

def test_identical_legacy_keys_rejected_even_with_principals(monkeypatch):
    c=_legacy_client(monkeypatch, "shared-secret", "shared-secret", principals=[
        {"id":"alice","role":"user","projects":["p1"],"key_sha256":h("alice-key")}])
    assert c.get("/ready").status_code==503
    assert c.get("/models",headers=ALICE).status_code==503
    assert c.get("/models",headers={"X-API-Key":"shared-secret"}).status_code==503

@pytest.mark.parametrize("legacy_env", ["LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY"])
def test_legacy_key_duplicating_principal_key_rejected(monkeypatch, legacy_env):
    # A legacy credential reusing a principal's key is ambiguous
    # identity (e.g. legacy admin == alice's user key) — fail closed.
    monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv(legacy_env, "alice-key")
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id":"alice","role":"user","projects":["p1"],"key_sha256":h("alice-key")}]))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    c=TestClient(main.app)
    assert c.get("/ready").status_code==503
    assert c.get("/models",headers=ALICE).status_code==503
    with pytest.raises(AuthConfigError): principal_for_key("alice-key")

def test_distinct_legacy_keys_still_work(monkeypatch):
    c=_legacy_client(monkeypatch, "user-secret", "admin-secret")
    assert c.get("/ready").status_code==200
    assert c.get("/models",headers={"X-API-Key":"user-secret"}).status_code==200
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"1","output_per_1m":"1"},headers={"X-API-Key":"user-secret"}).status_code==403
    assert c.post("/pricing",json={"provider":"groq","model":"llama-3.1-8b-instant","input_per_1m":"1","output_per_1m":"1"},headers={"X-API-Key":"admin-secret"}).status_code==201
