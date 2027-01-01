"""Historical API-key rows predate identity validation: _meta (list,
revoke, create/rotate responses) must withhold token-shaped stored
tenant/principal/projects/created_by, like the audit read path."""
import base64, hashlib, json
from sqlalchemy import select
from app import apikeys
from app.store import ApiKey, make_session_factory

TOKEN = base64.urlsafe_b64encode(
    hashlib.sha256(b"fake").digest()).decode().rstrip("=")

def _historical(sessions):
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["production", "hr-rag"],
                               created_by="ops")
    with sessions() as s:
        row = s.scalar(select(ApiKey).where(ApiKey.key_id == k["key_id"]))
        row.tenant_id = TOKEN
        row.principal_id = "sk-" + TOKEN
        row.projects = json.dumps(["production", TOKEN, "hr-rag"])
        row.created_by = "Bearer" + TOKEN
        s.commit()
    return k

def test_list_and_revoke_withhold_historical_identities():
    sessions = make_session_factory("sqlite:///:memory:")
    k = _historical(sessions)
    meta = apikeys.list_api_keys(sessions)[0]
    assert TOKEN not in json.dumps(meta)
    assert meta["tenant_id"] == "[withheld]"
    assert meta["principal_id"] == "[withheld]"
    assert meta["created_by"] == "[withheld]"
    # Each project sanitised independently; valid ones intact.
    assert meta["projects"] == ["production", "[withheld]", "hr-rag"]
    revoked = apikeys.revoke_api_key(sessions, k["key_id"])
    assert TOKEN not in json.dumps(revoked)
    assert revoked["tenant_id"] == "[withheld]"
    # Stored row itself is not silently modified/migrated.
    with sessions() as s:
        assert s.scalar(select(ApiKey)).tenant_id == TOKEN

def test_valid_metadata_unchanged_and_auth_fails_closed():
    sessions = make_session_factory("sqlite:///:memory:")
    good = apikeys.create_api_key(
        sessions, tenant_id="acme-corp",
        principal_id="tariq.jameel@example.com", role="user",
        projects=["production"], created_by="ops")
    assert good["tenant_id"] == "acme-corp"
    assert good["principal_id"] == "tariq.jameel@example.com"
    assert good["projects"] == ["production"]
    assert good["created_by"] == "ops"
    k = _historical(sessions)
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is False
    assert TOKEN not in json.dumps(apikeys.list_audit_events(sessions))

def test_rest_get_api_keys_withholds(monkeypatch):
    from fastapi.testclient import TestClient
    import app.main as main
    from app.service import CostTracker
    monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": hashlib.sha256(b"ops-key").hexdigest()}]))
    sessions = make_session_factory("sqlite:///:memory:")
    main.tracker = CostTracker(session_factory=sessions)
    k = _historical(sessions)
    c = TestClient(main.app)
    admin = {"X-API-Key": "ops-key"}
    r = c.get("/api-keys", headers=admin)
    assert r.status_code == 200 and TOKEN not in r.text
    assert r.json()[0]["principal_id"] == "[withheld]"
    r = c.post(f"/api-keys/{k['key_id']}/revoke", headers=admin)
    assert r.status_code == 200 and TOKEN not in r.text

def test_nonconforming_historical_key_id_withheld():
    # Generated ids are exactly 16 lowercase hex chars; anything else
    # in a historical/corrupted row (32-char token, uppercase, short,
    # arbitrary word) must not be echoed by metadata or audit reads.
    sessions = make_session_factory("sqlite:///:memory:")
    for fake in (TOKEN[:32], "0123456789ABCDEF", "abc123",
                 "secretvalue", "0123456789abcdef0",
                 # Whitespace-padded exact ids are NOT normalised
                 # into acceptance: withheld like any nonconforming id.
                 " 0123456789abcdef ", "\t0123456789abcdef\n"):
        k = apikeys.create_api_key(sessions, tenant_id="acme",
                                   principal_id="alice", role="user",
                                   projects=["production"],
                                   created_by="ops")
        assert len(k["key_id"]) == 16  # valid id returned unchanged
        with sessions() as s:
            row = s.scalar(select(ApiKey).where(
                ApiKey.key_id == k["key_id"]))
            row.key_id = fake
            s.commit()
        meta = [m for m in apikeys.list_api_keys(sessions)
                if m["key_id"] == "[withheld]"]
        assert meta and fake not in json.dumps(
            apikeys.list_api_keys(sessions))
        revoked = apikeys.revoke_api_key(sessions, fake)
        assert revoked["key_id"] == "[withheld]"
        assert fake not in json.dumps(revoked)
        assert fake not in json.dumps(apikeys.list_audit_events(sessions))
        with sessions() as s:  # stored row not silently modified
            assert s.scalar(select(ApiKey).where(
                ApiKey.key_id == fake)) is not None
