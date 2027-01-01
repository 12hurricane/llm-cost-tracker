import app.main as main
import app.tools as tools
from app.service import CostTracker
from app.store import make_session_factory
from fastapi.testclient import TestClient


def fresh():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


def test_api_flow(monkeypatch):
    # v0.4.3: no dev bypass — local dev uses an ordinary user key
    # scoped to explicit projects, plus a separate admin key.
    monkeypatch.delenv('LLM_COST_TRACKER_PRINCIPALS_JSON', raising=False)
    monkeypatch.setenv('LLM_COST_TRACKER_API_KEY', 'dev-user-key')
    monkeypatch.setenv('LLM_COST_TRACKER_ADMIN_API_KEY', 'dev-admin-key')
    monkeypatch.setenv('LLM_COST_TRACKER_USER_PROJECTS', 'demo')
    monkeypatch.delenv('LLM_COST_TRACKER_USER_ID', raising=False)
    main.tracker = fresh()
    c = TestClient(main.app)
    user = {"X-API-Key": "dev-user-key"}; admin = {"X-API-Key": "dev-admin-key"}
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/models").status_code == 401  # unauthenticated: no bypass
    assert len(c.get("/models", headers=user).json()) == 4
    est = c.post("/estimate", headers=user, json={"provider": "openai", "model": "gpt-4o-mini",
                                    "input_tokens": 1000, "expected_output_tokens": 500}).json()
    assert est["estimated_cost_usd"] == "0.00045000"
    log = c.post("/usage", headers=user, json={"provider": "openai", "model": "gpt-4o-mini",
                                 "input_tokens": 1000, "output_tokens": 500,
                                 "project_id": "demo"}).json()
    assert log["pricing_version"] == 1
    assert c.get("/spending/project/demo", headers=user).json()["requests"] == 1
    # budget creation is admin-only: user 403, admin 201.
    assert c.post("/budgets", headers=user, json={"scope": "project", "scope_id": "demo",
                                    "limit_usd": "0.001", "hard_limit": True}).status_code == 403
    assert c.post("/budgets", headers=admin, json={"scope": "project", "scope_id": "demo",
                                    "limit_usd": "0.001", "hard_limit": True}).status_code == 201
    check = c.get("/budgets/check", headers=user, params={"project_id": "demo",
                                            "estimated_cost_usd": "0.01"}).json()
    assert check["allowed"] is False
    assert c.post("/estimate", headers=user, json={"provider": "x", "model": "y"}).status_code == 404


def test_mcp_tools_query_spending(monkeypatch):
    monkeypatch.delenv('LLM_COST_TRACKER_PRINCIPALS_JSON', raising=False)
    monkeypatch.setenv('LLM_COST_TRACKER_API_KEY', 'mcp-user-key')
    monkeypatch.setenv('LLM_COST_TRACKER_MCP_API_KEY', 'mcp-user-key')
    monkeypatch.setenv('LLM_COST_TRACKER_USER_ID', 'tariq')
    monkeypatch.setenv('LLM_COST_TRACKER_USER_PROJECTS', 'demo')
    monkeypatch.delenv('LLM_COST_TRACKER_TENANT_ID', raising=False)
    tools._tracker = fresh()
    tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1_000_000, 0,
                        project_id="demo", user_id="tariq")
    assert tools.get_project_spending("demo")["total_cost_usd"] == "0.05000000"
    assert tools.get_user_spending("tariq")["requests"] == 1
    est = tools.estimate_llm_cost("groq", "llama-3.1-8b-instant", prompt="hello")
    assert est["provider"] == "groq"
    assert tools.check_budget("demo")["allowed"] is True
