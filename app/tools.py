"""MCP tool functions (R5), authenticated since v0.7.0.

Every call resolves a verified principal from the
LLM_COST_TRACKER_MCP_API_KEY environment variable (a DB-backed
``lct_...`` key or an env-configured principal/legacy key) — fresh on
each call, so revocation/expiry take effect immediately. Missing,
invalid, expired or revoked credentials fail closed; there is no
unauthenticated fallback. Tenant identity comes from the principal,
never from caller-supplied arguments: a user may only touch its own
tenant/projects/user id; admins follow the global-admin policy.
Local stdio transport only; do not expose over a network.
"""
import os

from . import apikeys
from .auth import (AuthConfigError, configured, principal_for_key,
                   valid_identity, validate_auth_config)
from .service import CostTracker

_tracker = None


def get_tracker() -> CostTracker:
    global _tracker
    if _tracker is None:
        _tracker = CostTracker()
    return _tracker


class McpAuthError(PermissionError):
    """Missing/invalid MCP credential or unauthorized access."""


def _principal():
    key = os.getenv("LLM_COST_TRACKER_MCP_API_KEY")
    if not key:
        raise McpAuthError(
            "MCP authentication required: set LLM_COST_TRACKER_MCP_API_KEY "
            "to a valid API key (no unauthenticated MCP access)")
    tracker = get_tracker()
    try:
        principal = apikeys.principal_for_db_key(tracker.session_factory, key)
        if principal is False:
            raise McpAuthError("invalid, revoked or expired MCP API key")
        if principal is not None:
            # Match REST: a valid DB key does not bypass invalid env
            # auth configuration when such configuration is present.
            # Missing env config remains fine once DB keys exist.
            if configured():
                validate_auth_config()
        else:  # not a DB key: env principal / legacy key
            principal = principal_for_key(key)
    except AuthConfigError as e:
        raise McpAuthError(f"invalid auth configuration: {e}") from e
    if principal is None or principal.role not in ("user", "admin"):
        raise McpAuthError("invalid MCP API key")
    return principal


def _tenant(principal, tenant_id, *, for_write=False):
    """Resolve tenant from the principal; caller value may only agree."""
    supplied = tenant_id.strip() if isinstance(tenant_id, str) else tenant_id
    if principal.role == "admin":
        if supplied in (None, "", "*"):
            return "default" if for_write else None  # None = all tenants
        if not valid_identity(supplied):
            raise McpAuthError("tenant access denied")
        return supplied
    if supplied not in (None, "") and not principal.can_tenant(supplied):
        raise McpAuthError("tenant access denied")
    return principal.tenant_id.strip()


def _check(principal, project_id=None, user_id=None):
    if project_id is not None and (not valid_identity(
            project_id.strip() if isinstance(project_id, str) else project_id)
            or not principal.can_project(project_id)):
        raise McpAuthError("project access denied")
    if user_id is not None and (not valid_identity(
            user_id.strip() if isinstance(user_id, str) else user_id)
            or not principal.can_user(user_id)):
        raise McpAuthError("user access denied")


def estimate_llm_cost(provider: str, model: str, prompt: str = "",
                      expected_output_tokens: int = 0) -> dict:
    """Estimate the USD cost of an LLM request before sending it."""
    _principal()
    return get_tracker().estimate(provider, model, prompt=prompt,
                                  expected_output_tokens=expected_output_tokens)


def log_llm_usage(provider: str, model: str, input_tokens: int, output_tokens: int,
                  project_id: str = "default", user_id: str | None = None,
                  tenant_id: str | None = None) -> dict:
    """Log provider-reported token usage and its actual calculated cost."""
    principal = _principal()
    user_id = principal.id if user_id is None else user_id
    _check(principal, project_id, user_id)
    return get_tracker().log_usage(
        provider, model, input_tokens, output_tokens,
        project_id=project_id.strip(), user_id=user_id.strip(),
        tenant_id=_tenant(principal, tenant_id, for_write=True))


def get_project_spending(project_id: str, tenant_id: str | None = None) -> dict:
    """Total actual spending, requests and tokens for a project."""
    principal = _principal()
    _check(principal, project_id=project_id)
    return get_tracker().spending(
        "project", project_id.strip(), tenant_id=_tenant(principal, tenant_id))


def get_user_spending(user_id: str, tenant_id: str | None = None) -> dict:
    """Total actual spending, requests and tokens for a user."""
    principal = _principal()
    _check(principal, user_id=user_id)
    return get_tracker().spending(
        "user", user_id.strip(), tenant_id=_tenant(principal, tenant_id))


def check_budget(project_id: str = "default", user_id: str | None = None,
                 estimated_cost_usd: str | None = None,
                 tenant_id: str | None = None) -> dict:
    """Check soft/hard budgets; allowed=False means a hard limit blocks it."""
    principal = _principal()
    user_id = principal.id if user_id is None else user_id
    _check(principal, project_id, user_id)
    return get_tracker().check_budget(
        project_id.strip(), user_id.strip(), estimated_cost_usd,
        tenant_id=_tenant(principal, tenant_id, for_write=True))


TOOLS = [estimate_llm_cost, log_llm_usage, get_project_spending,
         get_user_spending, check_budget]
