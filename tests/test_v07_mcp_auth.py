"""v0.7.0: MCP tools authenticate via LLM_COST_TRACKER_MCP_API_KEY and
enforce tenant/project/user boundaries; fail closed."""
import hashlib, json
import pytest
import app.tools as tools
from app import apikeys
from app.service import CostTracker
from app.store import make_session_factory

def _setup(monkeypatch, key="alice-key"):
    principals = [
        {"id": "alice", "role": "user", "tenant_id": "acme",
         "projects": ["production"],
         "key_sha256": hashlib.sha256(b"alice-key").hexdigest()},
        {"id": "bob", "role": "user", "tenant_id": "globex",
         "projects": ["production"],
         "key_sha256": hashlib.sha256(b"bob-key").hexdigest()},
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": hashlib.sha256(b"admin-key").hexdigest()},
    ]
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps(principals))
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    if key is None:
        monkeypatch.delenv("LLM_COST_TRACKER_MCP_API_KEY", raising=False)
    else:
        monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", key)
    tools._tracker = CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))
    return tools._tracker

def test_missing_and_invalid_credentials_fail_closed(monkeypatch):
    _setup(monkeypatch, key=None)
    for call in (lambda: tools.estimate_llm_cost("groq", "llama-3.1-8b-instant"),
                 lambda: tools.get_project_spending("production"),
                 lambda: tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1, 1)):
        with pytest.raises(tools.McpAuthError):
            call()
    _setup(monkeypatch, key="wrong-key")
    with pytest.raises(tools.McpAuthError):
        tools.get_project_spending("production")

def test_tenant_project_user_isolation(monkeypatch):
    _setup(monkeypatch)  # alice / acme / production
    tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1_000_000, 0,
                        project_id="production")  # user defaults to alice
    assert tools.get_project_spending("production")["requests"] == 1
    assert tools.get_user_spending("alice")["requests"] == 1
    # forged tenant / wildcard / other project / other user: denied
    for call in (
            lambda: tools.get_project_spending("production", tenant_id="globex"),
            lambda: tools.get_project_spending("production", tenant_id=" * "),
            lambda: tools.get_project_spending("other"),
            lambda: tools.get_user_spending("bob"),
            lambda: tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1, 1,
                                        project_id="production", user_id="bob"),
            lambda: tools.check_budget("production", user_id="bob"),
            lambda: tools.check_budget("production", tenant_id="globex")):
        with pytest.raises(tools.McpAuthError):
            call()
    # bob: same project name, different tenant — sees none of alice's usage
    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", "bob-key")
    assert tools.get_project_spending("production")["requests"] == 0
    # admin: global policy
    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", "admin-key")
    assert tools.get_project_spending("production")["requests"] == 1
    assert tools.get_project_spending("production", tenant_id="acme")["requests"] == 1
    assert tools.get_user_spending("alice")["requests"] == 1

def test_db_key_revocation_effective_next_call(monkeypatch):
    tracker = _setup(monkeypatch, key="admin-key")
    created = apikeys.create_api_key(tracker.session_factory, tenant_id="acme",
                                     principal_id="alice", role="user",
                                     projects=["production"], created_by="ops")
    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", created["api_key"])
    assert tools.get_project_spending("production")["requests"] == 0
    apikeys.revoke_api_key(tracker.session_factory, created["key_id"])
    with pytest.raises(tools.McpAuthError):  # no stale cache, no env fallback
        tools.get_project_spending("production")


def test_db_key_does_not_bypass_invalid_env_config(monkeypatch):
    """v0.7.1: MCP matches REST — present-but-invalid env auth config
    fails closed even with a valid DB key; missing env config is fine."""
    tracker = _setup(monkeypatch, key="admin-key")
    created = apikeys.create_api_key(tracker.session_factory, tenant_id="acme",
                                     principal_id="alice", role="user",
                                     projects=["production"], created_by="ops")
    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", created["api_key"])
    assert tools.get_project_spending("production")["requests"] == 0
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", "not-json")
    with pytest.raises(tools.McpAuthError, match="invalid auth configuration"):
        tools.get_project_spending("production")
    # Missing (not invalid) env config: DB key alone still authenticates.
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    assert tools.get_project_spending("production")["requests"] == 0
