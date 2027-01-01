import app.main as main
import app.tools as tools
from app.service import CostTracker
from app.store import make_session_factory
from fastapi.testclient import TestClient


def fresh():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


def test_api_flow(monkeypatch):
    # explicit local-dev opt-in; auth fails closed without keys/flag
    monkeypatch.delenv('LLM_COST_TRACKER_API_KEY', raising=False)
    monkeypatch.delenv('LLM_COST_TRACKER_ADMIN_API_KEY', raising=False)
    monkeypatch.delenv('LLM_COST_TRACKER_PRINCIPALS_JSON', raising=False)
    monkeypatch.setenv('LLM_COST_TRACKER_AUTH_DISABLED', 'true')
    main.tracker = fresh()
    c = TestClient(main.app)
    assert c.get("/health").json()["status"] == "ok"
    assert len(c.get("/models").json()) == 4
    est = c.post("/estimate", json={"provider": "openai", "model": "gpt-4o-mini",
                                    "input_tokens": 1000, "expected_output_tokens": 500}).json()
    assert est["estimated_cost_usd"] == "0.00045000"
    log = c.post("/usage", json={"provider": "openai", "model": "gpt-4o-mini",
                                 "input_tokens": 1000, "output_tokens": 500,
                                 "project_id": "demo"}).json()
    assert log["pricing_version"] == 1
    assert c.get("/spending/project/demo").json()["requests"] == 1
    # v0.4.2: dev bypass is not admin — budget creation via API is 403;
    # seed the budget through the service layer for this flow test.
    assert c.post("/budgets", json={"scope": "project", "scope_id": "demo",
                                    "limit_usd": "0.001", "hard_limit": True}).status_code == 403
    main.tracker.set_budget("project", "demo", "0.001", hard_limit=True)
    check = c.get("/budgets/check", params={"project_id": "demo",
                                            "estimated_cost_usd": "0.01"}).json()
    assert check["allowed"] is False
    assert c.post("/estimate", json={"provider": "x", "model": "y"}).status_code == 404


def test_mcp_tools_query_spending():
    tools._tracker = fresh()
    tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1_000_000, 0,
                        project_id="demo", user_id="tariq")
    assert tools.get_project_spending("demo")["total_cost_usd"] == "0.05000000"
    assert tools.get_user_spending("tariq")["requests"] == 1
    est = tools.estimate_llm_cost("groq", "llama-3.1-8b-instant", prompt="hello")
    assert est["provider"] == "groq"
    assert tools.check_budget("demo")["allowed"] is True
