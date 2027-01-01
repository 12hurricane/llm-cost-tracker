"""Shared tool functions used by both the MCP server and tests (R5).

Trusted local process only: no tenant authorization is enforced here;
REST API authentication does not protect these functions. Do not expose
them over a network without equivalent authorization.
"""
from .service import CostTracker

_tracker = None


def get_tracker() -> CostTracker:
    global _tracker
    if _tracker is None:
        _tracker = CostTracker()
    return _tracker


def estimate_llm_cost(provider: str, model: str, prompt: str = "",
                      expected_output_tokens: int = 0) -> dict:
    """Estimate the USD cost of an LLM request before sending it."""
    return get_tracker().estimate(provider, model, prompt=prompt,
                                  expected_output_tokens=expected_output_tokens)


def log_llm_usage(provider: str, model: str, input_tokens: int, output_tokens: int,
                  project_id: str = "default", user_id: str = "default",
                  tenant_id: str = "default") -> dict:
    """Log provider-reported token usage and its actual calculated cost."""
    return get_tracker().log_usage(provider, model, input_tokens, output_tokens,
                                   project_id=project_id, user_id=user_id, tenant_id=tenant_id)


def get_project_spending(project_id: str, tenant_id: str = "default") -> dict:
    """Total actual spending, requests and tokens for a project."""
    return get_tracker().spending("project", project_id, tenant_id=tenant_id)


def get_user_spending(user_id: str, tenant_id: str = "default") -> dict:
    """Total actual spending, requests and tokens for a user."""
    return get_tracker().spending("user", user_id, tenant_id=tenant_id)


def check_budget(project_id: str = "default", user_id: str = "default",
                 estimated_cost_usd: str | None = None,
                 tenant_id: str = "default") -> dict:
    """Check soft/hard budgets; allowed=False means a hard limit blocks it."""
    return get_tracker().check_budget(project_id, user_id, estimated_cost_usd, tenant_id=tenant_id)


TOOLS = [estimate_llm_cost, log_llm_usage, get_project_spending,
         get_user_spending, check_budget]
