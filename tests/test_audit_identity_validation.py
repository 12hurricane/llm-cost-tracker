"""Audit identity/key-id validation: detail key_ids are exactly the
generated 16-hex format, and identity fields (principal/tenant/
actor/project) only accept safe identifiers, so header-shaped values
can never enter or be returned from the audit trail."""
import hashlib, json
import pytest
from sqlalchemy import select
from app import apikeys, auth
from app.store import ApiKey, ApiKeyAuditEvent, make_session_factory

HEADER = "Authorization: Basic dXNlcjpwYXNz"

def _setup():
    sessions = make_session_factory("sqlite:///:memory:")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"], created_by="ops")
    return sessions, k

def test_detail_key_id_exact_format_only():
    for bad in ("secretvalue", "password123", "0123456789ABCDEF",
                "0123456789abcde", "0123456789abcdef0",
                "lct_0123456789abcdef", "legacyadmin1"):
        with pytest.raises(ValueError):
            apikeys._validate_detail("rotated", {"rotated_to": bad})
        with pytest.raises(ValueError):
            apikeys._validate_detail("created", {"rotated_from": bad})
    assert apikeys._validate_detail(
        "rotated", {"rotated_to": "0123456789abcdef"}) == \
        {"rotated_to": "0123456789abcdef"}

def test_header_shaped_identities_rejected_at_creation():
    sessions, k = _setup()
    for kwargs in ({"principal_id": HEADER},
                   {"principal_id": "Bearer abc.def"},
                   {"tenant_id": HEADER},
                   {"tenant_id": "acme corp"},
                   {"projects": [HEADER]},
                   {"principal_id": "lct_example.secret"},
                   {"principal_id": "a" * 64},  # hash-shaped
                   {"created_by": HEADER}):
        args = {"tenant_id": "acme", "principal_id": "bob",
                "role": "user", "projects": ["p1"], "created_by": "ops"}
        args.update(kwargs)
        with pytest.raises(ValueError):
            apikeys.create_api_key(sessions, **args)
    events = apikeys.list_audit_events(sessions)
    assert HEADER not in json.dumps(events)
    assert len(apikeys.list_api_keys(sessions)) == 1  # nothing created

def test_audit_actor_strict_and_unsafe_row_identity_withheld():
    sessions, k = _setup()
    with sessions() as s:
        row = s.scalar(select(ApiKey))
        with pytest.raises(ValueError):  # header-shaped actor
            apikeys._audit(s, "revoked", row, HEADER)
        s.rollback()
        # Pre-validation row carrying unsafe identities: the trail
        # stores "[withheld]", never the header value, and revocation
        # auditing is not blocked.
        row.tenant_id, row.principal_id = HEADER, HEADER
        apikeys._audit(s, "revoked", row, "ops")
        s.commit()
    events = apikeys.list_audit_events(sessions)
    assert HEADER not in json.dumps(events)
    assert events[0]["tenant_id"] == "[withheld]"
    assert events[0]["principal_id"] == "[withheld]"

def test_stored_unsafe_audit_identity_never_returned():
    sessions, k = _setup()
    with sessions() as s:  # row written before identity validation
        s.add(ApiKeyAuditEvent(sequence=999, prev_hash='a'*64,
            event_hash='b'*64,
                        event_type="created", key_id=k["key_id"], tenant_id=HEADER,
            principal_id=HEADER, role="user", actor_id=HEADER,
            detail=json.dumps({"rotated_from": "secretvalue"})))
        s.commit()
    events = apikeys.list_audit_events(sessions)
    assert HEADER not in json.dumps(events)
    assert "secretvalue" not in json.dumps(events)
    assert events[0]["detail"] == {}

def test_env_principal_identity_format_enforced(monkeypatch):
    digest = hashlib.sha256(b"alice-key").hexdigest()
    for entry in ({"id": HEADER, "role": "user", "tenant_id": "acme",
                   "projects": ["p1"], "key_sha256": digest},
                  {"id": "alice", "role": "user", "tenant_id": HEADER,
                   "projects": ["p1"], "key_sha256": digest},
                  {"id": "alice", "role": "user", "tenant_id": "acme",
                   "projects": [HEADER], "key_sha256": digest}):
        monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON",
                           json.dumps([entry]))
        with pytest.raises(auth.AuthConfigError):
            auth.principal_for_key("alice-key")
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", "user-key")
    monkeypatch.setenv("LLM_COST_TRACKER_USER_ID", HEADER)
    with pytest.raises(auth.AuthConfigError):
        auth.principal_for_key("user-key")

def test_db_key_with_unsafe_stored_identity_fails_closed():
    sessions, k = _setup()
    with sessions() as s:
        row = s.scalar(select(ApiKey))
        row.principal_id = HEADER
        s.commit()
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is False
    assert HEADER not in json.dumps(apikeys.list_audit_events(sessions))
