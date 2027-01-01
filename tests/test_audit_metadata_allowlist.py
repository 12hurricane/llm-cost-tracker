"""Audit metadata strict allowlist: a secret under a harmless field
name must be rejected, not just secret-shaped field names."""
import hashlib, json
import pytest
from sqlalchemy import select
from app import apikeys
from app.store import ApiKey, ApiKeyAuditEvent, make_session_factory

def _setup():
    sessions = make_session_factory("sqlite:///:memory:")
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["p1"], created_by="ops")
    return sessions, k

def test_secret_values_rejected_under_any_field_name():
    sessions, k = _setup()
    secret, key_hash = k["api_key"], hashlib.sha256(
        k["api_key"].split(".", 1)[1].encode()).hexdigest()
    bad = [
        ("auth_failed", {"reason": secret}),          # harmless name
        ("created", {"note": secret}),                # unknown field
        ("created", {"rotated_from": {"x": secret}}),  # nested
        ("created", {"rotated_from": [secret]}),       # nested list
        ("revoked", {"authorization": f"Bearer {secret}"}),
        ("auth_failed", {"reason": f"Bearer {secret}"}),
        ("auth_failed", {"reason": key_hash}),         # hash as value
        ("rotated", {"rotated_to": key_hash}),
        ("rotated", {"rotated_to": secret}),
        ("created", {"api_key": "x"}),
        ("auth_succeeded", {"reason": "wrong_secret"}),  # wrong event
        ("created", "not-an-object"),
        ("rotated", {"rotated_to": 123}),              # wrong type
        ("auth_failed", {}),                           # missing reason
        ("rotated", {}),                               # missing target
        ("auth_failed", {"reason": "made_up_reason"}),
    ]
    with sessions() as s:
        row = s.scalar(select(ApiKey))
        for event_type, detail in bad:
            with pytest.raises(ValueError):
                apikeys._audit(s, event_type, row, "ops", detail)
        with pytest.raises(ValueError):  # secret-shaped actor
            apikeys._audit(s, "revoked", row, secret)
        s.rollback()
    events = apikeys.list_audit_events(sessions)
    assert secret not in json.dumps(events)
    assert key_hash not in json.dumps(events)

def test_valid_metadata_for_every_event_type():
    sessions, k = _setup()
    assert apikeys.principal_for_db_key(sessions, k["api_key"])
    assert apikeys.principal_for_db_key(
        sessions, k["api_key"] + "x") is False
    rot = apikeys.rotate_api_key(sessions, k["key_id"], created_by="ops")
    apikeys.revoke_api_key(sessions, rot["key_id"], actor_id="ops")
    events = list(reversed(apikeys.list_audit_events(sessions)))
    assert [e["event_type"] for e in events] == [
        "created", "auth_succeeded", "auth_failed", "rotated",
        "created", "revoked"]
    assert events[0]["detail"] == {}
    assert events[2]["detail"] == {"reason": "wrong_secret"}
    assert events[3]["detail"] == {"rotated_to": rot["key_id"]}
    assert events[4]["detail"] == {"rotated_from": k["key_id"]}
    assert k["api_key"] not in json.dumps(events)
    assert rot["api_key"] not in json.dumps(events)

def test_pre_allowlist_stored_secret_never_returned():
    sessions, k = _setup()
    with sessions() as s:  # simulate a row written before the fix
        s.add(ApiKeyAuditEvent(sequence=999, prev_hash='a'*64,
            event_hash='b'*64,
                        event_type="auth_failed", key_id=k["key_id"],
            tenant_id="acme", principal_id="alice", role="user",
            actor_id="unauthenticated",
            detail=json.dumps({"reason": k["api_key"]})))
        s.commit()
    events = apikeys.list_audit_events(sessions)
    assert k["api_key"] not in json.dumps(events)
    assert events[0]["detail"] == {}  # invalid stored detail withheld
