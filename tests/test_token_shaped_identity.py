"""Token-shaped identity leakage: a raw URL-safe secret component
passes a plain character allowlist, so identity fields additionally
reject long opaque high-entropy values, embedded credential markers
and embedded hash runs — while word-like ids, emails, UUIDs and long
hyphenated names stay valid. Historical rows carrying such values are
withheld on audit read and fail DB-key auth closed."""
import base64, hashlib, json
import pytest
from sqlalchemy import select
from app import apikeys, auth
from app.store import ApiKey, ApiKeyAuditEvent, make_session_factory

# Deterministic fake token: same shape as secrets.token_urlsafe(32).
TOKEN = base64.urlsafe_b64encode(
    hashlib.sha256(b"fake").digest()).decode().rstrip("=")
HASH = hashlib.sha256(b"x").hexdigest()
BAD = [TOKEN, "sk-" + TOKEN, "prefix_" + TOKEN, TOKEN + ".extra",
       "id-" + HASH, HASH, "x-lct_abc123", "Bearer" + TOKEN]
GOOD = ["alice", "acme-corp", "hr-rag", "ops", "default", "production",
        "tariq.jameel@example.com",
        "550e8400-e29b-41d4-a716-446655440000",
        "employee-leave-request-automation-n8n",
        "HealthcareAutomation2026", "project_alpha_2026"]

def test_valid_identity_policy():
    assert all(not auth.valid_identity(v) for v in BAD)
    assert all(auth.valid_identity(v) for v in GOOD)
    assert auth.valid_identity("*", allow_wildcard=True)
    assert not auth.valid_identity("*")

def test_token_shaped_identities_rejected_at_creation():
    sessions = make_session_factory("sqlite:///:memory:")
    apikeys.create_api_key(sessions, tenant_id="acme",
                           principal_id="alice", role="user",
                           projects=["p1"], created_by="ops")
    for bad in BAD:
        for kwargs in ({"principal_id": bad}, {"tenant_id": bad},
                       {"projects": [bad]}, {"created_by": bad}):
            args = {"tenant_id": "acme", "principal_id": "bob",
                    "role": "user", "projects": ["p1"],
                    "created_by": "ops"}
            args.update(kwargs)
            with pytest.raises(ValueError):
                apikeys.create_api_key(sessions, **args)
    assert len(apikeys.list_api_keys(sessions)) == 1
    blob = json.dumps(apikeys.list_audit_events(sessions))
    assert TOKEN not in blob and HASH not in blob

def test_legitimate_identities_still_create_and_authenticate():
    sessions = make_session_factory("sqlite:///:memory:")
    k = apikeys.create_api_key(
        sessions, tenant_id="acme-corp",
        principal_id="tariq.jameel@example.com", role="user",
        projects=["employee-leave-request-automation-n8n"],
        created_by="ops")
    p = apikeys.principal_for_db_key(sessions, k["api_key"])
    assert p.id == "tariq.jameel@example.com"
    assert p.can_project("employee-leave-request-automation-n8n")

def test_historical_token_identity_withheld_and_fails_closed():
    sessions = make_session_factory("sqlite:///:memory:")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"], created_by="ops")
    with sessions() as s:
        s.add(ApiKeyAuditEvent(sequence=999, prev_hash='a'*64,
            event_hash='b'*64,
                        event_type="created", key_id=k["key_id"], tenant_id=TOKEN,
            principal_id="sk-" + TOKEN, role="user", actor_id=TOKEN,
            detail="{}"))
        row = s.scalar(select(ApiKey))
        row.principal_id = TOKEN  # pre-policy stored row
        s.commit()
    events = apikeys.list_audit_events(sessions)
    assert TOKEN not in json.dumps(events)
    assert events[0]["tenant_id"] == "[withheld]"
    assert events[0]["actor_id"] == "[withheld]"
    # Unsafe stored identity: auth fails closed, audit copies nothing.
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is False
    assert TOKEN not in json.dumps(apikeys.list_audit_events(sessions))

def test_env_and_legacy_token_identities_fail_closed(monkeypatch):
    digest = hashlib.sha256(b"alice-key").hexdigest()
    for entry in ({"id": TOKEN, "role": "user", "tenant_id": "acme",
                   "projects": ["p1"], "key_sha256": digest},
                  {"id": "alice", "role": "user", "tenant_id": TOKEN,
                   "projects": ["p1"], "key_sha256": digest},
                  {"id": "alice", "role": "user", "tenant_id": "acme",
                   "projects": [TOKEN], "key_sha256": digest}):
        monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON",
                           json.dumps([entry]))
        with pytest.raises(auth.AuthConfigError):
            auth.principal_for_key("alice-key")
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", "user-key")
    monkeypatch.setenv("LLM_COST_TRACKER_USER_ID", TOKEN)
    with pytest.raises(auth.AuthConfigError):
        auth.principal_for_key("user-key")

def test_rest_admin_cannot_use_token_shaped_ids(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main
    from app.service import CostTracker
    monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": hashlib.sha256(b"ops-key").hexdigest()}]))
    main.tracker = CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))
    c = TestClient(main.app)
    admin = {"X-API-Key": "ops-key"}
    body = {"provider": "groq", "model": "llama-3.1-8b-instant",
            "input_tokens": 10, "output_tokens": 5}
    for patch in ({"project_id": TOKEN, "user_id": "alice"},
                  {"project_id": "p1", "user_id": TOKEN},
                  {"project_id": "p1", "user_id": "alice",
                   "tenant_id": TOKEN}):
        assert c.post("/usage", json={**body, **patch},
                      headers=admin).status_code == 403
    assert c.post("/budgets", headers=admin, json={
        "scope": "project", "scope_id": TOKEN,
        "limit_usd": "1"}).status_code == 400
    assert c.post("/usage", headers=admin, json={
        **body, "project_id": "p1", "user_id": "alice"}).status_code == 201
