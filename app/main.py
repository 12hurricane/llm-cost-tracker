"""REST API (R4). Run: uvicorn app.main:app --reload

Auth: set LLM_COST_TRACKER_API_KEY (user role) and/or
LLM_COST_TRACKER_ADMIN_API_KEY (admin role) in the environment, then send
`X-API-Key: <key>`. Pricing updates, budget creation and reservation
recovery require the ADMIN key; other endpoints accept either key.
/health stays open. FAIL-CLOSED: if neither key is set, protected
endpoints return 503 unless LLM_COST_TRACKER_AUTH_DISABLED=true is set
explicitly (local development only — never in production; configured
keys always win over the flag). Keys are compared in constant time and
never stored.
"""
import hmac
import os
from decimal import Decimal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .pricing import UnknownModelError
from .service import BudgetExceededError, CostTracker

app = FastAPI(title="LLM Cost Tracker", version="0.3.1")
tracker = CostTracker()


def _auth_explicitly_disabled() -> bool:
    return os.getenv("LLM_COST_TRACKER_AUTH_DISABLED", "").strip().lower() in (
        "1", "true", "yes")


def _role_for_key(key: str | None) -> str | None:
    """'admin' | 'user' | None (invalid) | 'disabled' (explicit dev mode)
    | 'unconfigured' (no keys and no explicit opt-out: fail closed)."""
    admin = os.getenv("LLM_COST_TRACKER_ADMIN_API_KEY") or None
    user = os.getenv("LLM_COST_TRACKER_API_KEY") or None
    if admin is None and user is None:
        return "disabled" if _auth_explicitly_disabled() else "unconfigured"
    if key:
        if admin and hmac.compare_digest(key, admin):
            return "admin"
        if user and hmac.compare_digest(key, user):
            return "user"
    return None


def _require(role: str | None, admin_only: bool):
    if role == "unconfigured":
        raise HTTPException(
            503, "API auth is not configured: set LLM_COST_TRACKER_API_KEY "
                 "and/or LLM_COST_TRACKER_ADMIN_API_KEY (or, for local "
                 "development only, LLM_COST_TRACKER_AUTH_DISABLED=true)")
    if role is None:
        raise HTTPException(401, "missing or invalid X-API-Key")
    if admin_only and role == "user":
        raise HTTPException(403, "admin API key required")
    # admin, user (non-admin routes), or explicit dev-mode disabled


def require_user(x_api_key: str | None = Header(default=None)):
    _require(_role_for_key(x_api_key), admin_only=False)


def require_admin(x_api_key: str | None = Header(default=None)):
    _require(_role_for_key(x_api_key), admin_only=True)



class EstimateIn(BaseModel):
    provider: str
    model: str
    prompt: str = ""
    expected_output_tokens: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)


class UsageIn(BaseModel):
    provider: str
    model: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    project_id: str = "default"
    user_id: str = "default"
    estimated_input_tokens: int | None = None
    estimated_cost_usd: str | None = None
    idempotency_key: str | None = None


class PricingIn(BaseModel):
    provider: str
    model: str
    input_per_1m: str
    output_per_1m: str
    cached_input_per_1m: str | None = None


class BudgetIn(BaseModel):
    scope: str
    scope_id: str
    limit_usd: str
    period: str = "monthly"
    hard_limit: bool = False


def _guard(fn):
    try:
        return fn()
    except UnknownModelError as e:
        raise HTTPException(404, str(e))
    except (ValueError, BudgetExceededError) as e:
        raise HTTPException(400, str(e))


@app.get("/health")
def health():
    return {"status": "ok", "service": "llm-cost-tracker"}


@app.get("/models", dependencies=[Depends(require_user)])
def models():
    return [{"provider": p.provider, "model": p.model, "pricing_version": p.version,
             "input_per_1m_usd": str(p.input_per_1m), "output_per_1m_usd": str(p.output_per_1m),
             "cached_input_per_1m_usd": str(p.cached_input_per_1m) if p.cached_input_per_1m else None}
            for p in tracker.pricing.all_current()]


@app.post("/pricing", status_code=201, dependencies=[Depends(require_admin)])
def add_pricing(body: PricingIn):
    """Manual pricing update: creates a NEW version, history is preserved."""
    p = _guard(lambda: tracker.pricing.add_version(
        body.provider, body.model, body.input_per_1m, body.output_per_1m,
        body.cached_input_per_1m))
    return {"provider": p.provider, "model": p.model, "pricing_version": p.version,
            "input_per_1m_usd": str(p.input_per_1m), "output_per_1m_usd": str(p.output_per_1m)}


@app.get("/pricing/{provider}/{model}/history", dependencies=[Depends(require_user)])
def pricing_history(provider: str, model: str):
    return [{"version": p.version, "input_per_1m_usd": str(p.input_per_1m),
             "output_per_1m_usd": str(p.output_per_1m),
             "effective_from": p.effective_from.isoformat()}
            for p in tracker.pricing.history(provider, model)]


@app.post("/estimate", dependencies=[Depends(require_user)])
def estimate(body: EstimateIn):
    return _guard(lambda: tracker.estimate(body.provider, body.model, prompt=body.prompt,
                                           expected_output_tokens=body.expected_output_tokens,
                                           input_tokens=body.input_tokens))


@app.post("/usage", status_code=201, dependencies=[Depends(require_user)])
def log_usage(body: UsageIn):
    return _guard(lambda: tracker.log_usage(
        body.provider, body.model, body.input_tokens, body.output_tokens,
        cached_input_tokens=body.cached_input_tokens, project_id=body.project_id,
        user_id=body.user_id, estimated_input_tokens=body.estimated_input_tokens,
        estimated_cost=body.estimated_cost_usd,
        idempotency_key=body.idempotency_key))


@app.get("/usage", dependencies=[Depends(require_user)])
def list_usage(project_id: str | None = None, user_id: str | None = None, limit: int = 100):
    return tracker.list_usage(project_id, user_id, limit)


@app.get("/spending/project/{project_id}", dependencies=[Depends(require_user)])
def project_spending(project_id: str):
    return tracker.spending("project", project_id)


@app.get("/spending/user/{user_id}", dependencies=[Depends(require_user)])
def user_spending(user_id: str):
    return tracker.spending("user", user_id)


@app.post("/budgets", status_code=201, dependencies=[Depends(require_admin)])
def set_budget(body: BudgetIn):
    return _guard(lambda: tracker.set_budget(body.scope, body.scope_id, body.limit_usd,
                                             body.period, body.hard_limit))


@app.get("/budgets", dependencies=[Depends(require_user)])
def budgets():
    return tracker.list_budgets()


@app.get("/budgets/check", dependencies=[Depends(require_user)])
def check_budget(project_id: str = "default", user_id: str = "default",
                 estimated_cost_usd: str | None = None):
    return tracker.check_budget(project_id, user_id, estimated_cost_usd)


class ReconcileIn(BaseModel):
    action: str  # settle | mark_reconciliation_required | release_confirmed_not_billed
    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    reason: str = ""
    confirm_not_billed: bool = False


@app.get("/reservations/stale", dependencies=[Depends(require_admin)])
def stale_reservations(older_than_seconds: float = 3600,
                       limit: int = 100, offset: int = 0):
    """Unresolved holds past the threshold. Listing changes nothing."""
    return _guard(lambda: tracker.list_stale_reservations(
        older_than_seconds, limit=limit, offset=offset))


@app.post("/reservations/recovery/sweep", dependencies=[Depends(require_admin)])
def recovery_sweep(older_than_seconds: float = 3600, batch_size: int = 100):
    """Flag one atomic batch of stale holds reconciliation_required;
    repeat while has_more. Never auto-releases: the provider may
    already have billed."""
    return _guard(lambda: tracker.flag_stale_reservations(
        older_than_seconds, batch_size=batch_size))


@app.post("/reservations/{reservation_id}/reconcile",
          dependencies=[Depends(require_admin)])
def reconcile(reservation_id: int, body: ReconcileIn):
    return _guard(lambda: tracker.reconcile_reservation(
        reservation_id, body.action, provider=body.provider, model=body.model,
        input_tokens=body.input_tokens, output_tokens=body.output_tokens,
        cached_input_tokens=body.cached_input_tokens, reason=body.reason,
        confirm_not_billed=body.confirm_not_billed))
