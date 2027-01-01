"""REST API (R4). Run: uvicorn app.main:app --reload

Auth: set LLM_COST_TRACKER_API_KEY (user role) and/or
LLM_COST_TRACKER_ADMIN_API_KEY (admin role) in the environment, then send
`X-API-Key: <key>`. Pricing updates, budget creation and reservation
recovery require the ADMIN key; other endpoints accept either key.
/health stays open. FAIL-CLOSED: if no credentials are configured,
protected endpoints return 503. There is NO unauthenticated
development bypass (removed in v0.4.3): local development uses an
ordinary user API key with explicit project membership. Keys are
compared in constant time and never stored.
/health is liveness only; /ready validates auth configuration.
"""
import hmac
import os
from contextlib import asynccontextmanager
from decimal import Decimal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .pricing import UnknownModelError
from .auth import (AuthConfigError, configured, principal_for_key,
                   valid_identity, validate_auth_config)
from .service import BudgetExceededError, CostTracker
from . import apikeys as _apikeys
from . import ratelimit as _ratelimit
from datetime import datetime

@asynccontextmanager
async def _lifespan(app):
    # Detect invalid auth config at startup and record readiness;
    # protected endpoints also fail closed (503) per request.
    try:
        app.state.auth_mode = validate_auth_config()
        app.state.auth_ready = True
    except AuthConfigError:
        app.state.auth_mode = "invalid"
        app.state.auth_ready = False
    yield


app = FastAPI(title="LLM Cost Tracker", version="0.9.6", lifespan=_lifespan)
tracker = CostTracker()


def _client_ip(request):
    """Bucket identity for auth failures. X-Forwarded-For is honoured
    ONLY behind a configured trusted proxy; otherwise any client
    could spoof a fresh bucket per request."""
    if _ratelimit.trusted_proxy():
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    return request.client.host if request.client else "unknown"


def _rate_limit(scope, subject):
    """Record a hit; 429 + Retry-After once over the limit, 503 if
    the limiter cannot be enforced (fail closed, never silently
    unprotected). The response reveals nothing about any key."""
    try:
        count, limit, retry_after = _ratelimit.hit(
            tracker.session_factory, scope, subject)
    except (_ratelimit.RateLimitConfigError,
            _ratelimit.RateLimitUnavailable) as e:
        raise HTTPException(503, f"rate limiting unavailable: {e}")
    if count > limit:
        raise HTTPException(
            429, "too many requests; retry later",
            headers={"Retry-After": str(retry_after)})


def _auth_failed(request):
    # Count the failure first: once over the limit this raises 429
    # instead of 401. Valid credentials are never blocked by other
    # clients' failures — only failures consume the bucket.
    _rate_limit("auth_fail", _client_ip(request))
    raise HTTPException(401, "missing or invalid X-API-Key")


def _principal(request: Request, x_api_key: str | None = Header(default=None)):
    # DB-backed keys (v0.6, lct_...) are authoritative for their
    # tenant/role/projects and checked fresh every request, so
    # revocation/expiry take effect immediately. A malformed/revoked/
    # expired DB key never falls back to env keys.
    db_principal = _apikeys.principal_for_db_key(tracker.session_factory, x_api_key)
    if db_principal is False:
        _auth_failed(request)
    if db_principal is not None:
        # Still validate env config if present: invalid env config
        # fails closed rather than being bypassed by a DB key.
        if configured():  # absent env is fine once DB keys exist
            try:
                validate_auth_config()
            except AuthConfigError as e:
                raise HTTPException(503, f"invalid auth configuration: {e}")
        return db_principal
    try:
        principal = principal_for_key(x_api_key)
    except AuthConfigError as e:
        raise HTTPException(503, f"invalid auth configuration: {e}")
    if principal is not None and principal.role == "unconfigured":
        raise HTTPException(503, "API auth is not configured: set principals/API keys")
    if principal is None:
        _auth_failed(request)
    return principal

def require_user(principal=Depends(_principal)):
    if principal.role not in ("user", "admin"):
        raise HTTPException(403, "valid principal role required")
    return principal

def require_admin(request: Request, principal=Depends(_principal)):
    # Exactly "admin". No unknown/missing role is ever treated as
    # admin, and there is no development bypass role. Repeated
    # non-admin attempts on admin endpoints consume the auth-failure
    # bucket (429 once over the limit, 403 below it).
    if principal.role != "admin":
        _rate_limit("auth_fail", _client_ip(request))
        raise HTTPException(403, "admin API key required")
    return principal


def _admin_key_op(request, principal):
    """Rate-limit sensitive key lifecycle ops per admin principal +
    client, before the operation runs."""
    _rate_limit("admin_key_ops",
                f"{principal.id}|{_client_ip(request)}")

def _admin_op(request, principal, scope, tenant=None):
    """v0.9.3: pricing/budget/recovery writes and admin list reads,
    per admin principal + client (+ tenant where the op names one),
    counted before the operation runs; blocked ops do not run."""
    _rate_limit(scope, f"{tenant or '*'}|{principal.id}|{_client_ip(request)}")

def _tenant_op(principal, scope, tenant):
    """v0.9.3: usage ingestion / expensive queries per tenant +
    principal, so one tenant cannot exhaust another tenant's quota.
    Admin global reads bucket under '*' unless a tenant is named."""
    _rate_limit(scope, f"{tenant or '*'}|{principal.id}")

def _norm(value):
    return value.strip() if isinstance(value, str) else value

def _check_project(principal, project_id):
    project_id = _norm(project_id)  # " * " is "*", never a project name
    if not valid_identity(project_id) or not principal.can_project(project_id):
        raise HTTPException(403, "principal is not a member of this project")
    return project_id

def _tenant(principal, requested=None):
    """Resolve the tenant for a request. A user principal is pinned to
    its own tenant: asking for another tenant is 403, never silently
    honoured. Admin is global: explicit tenant_id, else None (all
    tenants) for reads / "default" for writes (handled by caller)."""
    requested = _norm(requested)
    if principal.role == "admin":
        if requested and not valid_identity(requested, allow_wildcard=True):
            raise HTTPException(403, "principal cannot access another tenant")
        return requested or None
    if requested and not principal.can_tenant(requested):
        raise HTTPException(403, "principal cannot access another tenant")
    return principal.tenant_id.strip()

def _check_user(principal, user_id):
    user_id = _norm(user_id)
    if not valid_identity(user_id) or not principal.can_user(user_id):
        raise HTTPException(403, "principal cannot access another user")
    return user_id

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
    tenant_id: str | None = None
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
    tenant_id: str = "default"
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
    """Liveness only — says nothing about auth configuration."""
    return {"status": "ok", "service": "llm-cost-tracker"}


@app.get("/ready")
def ready():
    """Readiness: 200 only if auth config is valid and configured;
    503 on invalid/unconfigured auth. No secrets exposed."""
    if not configured():
        # Missing env credentials may be replaced by DB keys; INVALID
        # env config may not — it fails closed on requests too, so
        # readiness must not report healthy while DB-key requests 503.
        if _apikeys.has_active_api_key(tracker.session_factory):
            return {"status": "ready", "auth_mode": "database"}
        raise HTTPException(503, "not ready: API auth is not configured "
                                 "and no active database API key exists")
    try:
        mode = validate_auth_config()
    except AuthConfigError as e:
        raise HTTPException(503, f"not ready: invalid auth configuration: {e}")
    return {"status": "ready", "auth_mode": mode}


@app.get("/models", dependencies=[Depends(require_user)])
def models():
    return [{"provider": p.provider, "model": p.model, "pricing_version": p.version,
             "input_per_1m_usd": str(p.input_per_1m), "output_per_1m_usd": str(p.output_per_1m),
             "cached_input_per_1m_usd": str(p.cached_input_per_1m) if p.cached_input_per_1m else None}
            for p in tracker.pricing.all_current()]


@app.post("/pricing", status_code=201)
def add_pricing(body: PricingIn, request: Request,
                principal=Depends(require_admin)):
    """Manual pricing update: creates a NEW version, history is preserved."""
    _admin_op(request, principal, "admin_write")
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


@app.post("/estimate")
def estimate(body: EstimateIn, principal=Depends(require_user)):
    _tenant_op(principal, "query", _tenant(principal))
    return _guard(lambda: tracker.estimate(body.provider, body.model, prompt=body.prompt,
                                           expected_output_tokens=body.expected_output_tokens,
                                           input_tokens=body.input_tokens))


@app.post("/usage", status_code=201)
def log_usage(body: UsageIn, principal=Depends(require_user)):
    project_id = _check_project(principal, body.project_id)
    user_id = _check_user(principal, body.user_id)
    tenant = _tenant(principal, body.tenant_id) or "default"
    _tenant_op(principal, "usage_ingest", tenant)
    return _guard(lambda: tracker.log_usage(
        body.provider, body.model, body.input_tokens, body.output_tokens,
        cached_input_tokens=body.cached_input_tokens, project_id=project_id,
        user_id=user_id, tenant_id=tenant,
        estimated_input_tokens=body.estimated_input_tokens,
        estimated_cost=body.estimated_cost_usd,
        idempotency_key=body.idempotency_key))


@app.get("/usage")
def list_usage(project_id: str | None = None, user_id: str | None = None, limit: int = 100,
               tenant_id: str | None = None, principal=Depends(require_user)):
    if project_id: project_id = _check_project(principal, project_id)
    if user_id: user_id = _check_user(principal, user_id)
    allowed = None if principal.role == "admin" else list(principal.projects)
    tenant = _tenant(principal, tenant_id)
    _tenant_op(principal, "query", tenant)
    return tracker.list_usage(project_id, user_id, limit, project_ids=allowed,
                              tenant_id=tenant)


@app.get("/spending/project/{project_id}")
def project_spending(project_id: str, tenant_id: str | None = None,
                     principal=Depends(require_user)):
    project_id = _check_project(principal, project_id)
    tenant = _tenant(principal, tenant_id)
    _tenant_op(principal, "query", tenant)
    return tracker.spending("project", project_id, tenant_id=tenant)


@app.get("/spending/user/{user_id}")
def user_spending(user_id: str, tenant_id: str | None = None,
                  principal=Depends(require_user)):
    user_id = _check_user(principal, user_id)
    tenant = _tenant(principal, tenant_id)
    _tenant_op(principal, "query", tenant)
    return tracker.spending("user", user_id, tenant_id=tenant)


@app.post("/budgets", status_code=201)
def set_budget(body: BudgetIn, request: Request,
               principal=Depends(require_admin)):
    _admin_op(request, principal, "admin_write", _norm(body.tenant_id))
    if not valid_identity(_norm(body.scope_id)) or \
            not valid_identity(_norm(body.tenant_id)):
        raise HTTPException(400, "scope_id and tenant_id must be safe identifiers")
    return _guard(lambda: tracker.set_budget(body.scope, _norm(body.scope_id),
                                             body.limit_usd, body.period,
                                             body.hard_limit,
                                             tenant_id=_norm(body.tenant_id)))


@app.get("/budgets")
def budgets(tenant_id: str | None = None, principal=Depends(require_user)):
    tenant = _tenant(principal, tenant_id)
    _tenant_op(principal, "query", tenant)
    rows = tracker.list_budgets(tenant_id=tenant)
    if principal.role == "admin":
        return rows
    return [b for b in rows if (b["scope"] == "project" and principal.can_project(b["scope_id"]))
            or (b["scope"] == "user" and principal.can_user(b["scope_id"]))]


@app.get("/budgets/check")
def check_budget(project_id: str = "default", user_id: str = "default",
                 estimated_cost_usd: str | None = None,
                 tenant_id: str | None = None, principal=Depends(require_user)):
    project_id = _check_project(principal, project_id)
    user_id = _check_user(principal, user_id)
    tenant = _tenant(principal, tenant_id) or "default"
    _tenant_op(principal, "query", tenant)
    return tracker.check_budget(project_id, user_id, estimated_cost_usd,
                                tenant_id=tenant)


class ReconcileIn(BaseModel):
    action: str  # settle | mark_reconciliation_required | release_confirmed_not_billed
    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    reason: str = ""
    # Bounded code persisted for mark_reconciliation_required;
    # free-form reason text is never stored as metadata.
    reason_code: str | None = None
    confirm_not_billed: bool = False


@app.get("/reservations/stale")
def stale_reservations(request: Request, older_than_seconds: float = 3600,
                       limit: int = 100, offset: int = 0,
                       principal=Depends(require_admin)):
    """Unresolved holds past the threshold. Listing changes nothing."""
    _admin_op(request, principal, "admin_read")
    return _guard(lambda: tracker.list_stale_reservations(
        older_than_seconds, limit=limit, offset=offset))


@app.post("/reservations/recovery/sweep")
def recovery_sweep(request: Request, older_than_seconds: float = 3600,
                   batch_size: int = 100, principal=Depends(require_admin)):
    _admin_op(request, principal, "admin_write")
    """Flag one atomic batch of stale holds reconciliation_required;
    repeat while has_more. Never auto-releases: the provider may
    already have billed."""
    return _guard(lambda: tracker.flag_stale_reservations(
        older_than_seconds, batch_size=batch_size))


@app.post("/reservations/{reservation_id}/reconcile")
def reconcile(reservation_id: int, body: ReconcileIn, request: Request,
              principal=Depends(require_admin)):
    _admin_op(request, principal, "admin_write")
    return _guard(lambda: tracker.reconcile_reservation(
        reservation_id, body.action, provider=body.provider, model=body.model,
        input_tokens=body.input_tokens, output_tokens=body.output_tokens,
        cached_input_tokens=body.cached_input_tokens, reason=body.reason,
        confirm_not_billed=body.confirm_not_billed,
        reason_code=body.reason_code))


class ApiKeyIn(BaseModel):
    # Admin keys are global: tenant_id must be "*" (the default, so an
    # admin key can omit it). User keys must name their tenant.
    tenant_id: str = "*"
    principal_id: str
    role: str = "user"
    projects: list[str] = []
    expires_at: datetime | None = None

@app.post("/api-keys", status_code=201)
def create_api_key(body: ApiKeyIn, request: Request,
                   principal=Depends(require_admin)):
    """Admin only. Plaintext secret returned exactly once."""
    _admin_key_op(request, principal)
    try:
        return _apikeys.create_api_key(
            tracker.session_factory, body.tenant_id, body.principal_id,
            body.role, body.projects, body.expires_at, created_by=principal.id)
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/api-keys")
def list_api_keys(request: Request, tenant_id: str | None = None,
                  principal=Depends(require_admin)):
    """Admin only. Metadata only — never secret or hash."""
    _admin_op(request, principal, "admin_read", _norm(tenant_id))
    return _apikeys.list_api_keys(tracker.session_factory, tenant_id)

@app.get("/api-keys/audit-events")
def list_api_key_audit_events(request: Request, tenant_id: str | None = None,
                              key_id: str | None = None,
                              event_type: str | None = None,
                              limit: int = 100,
                              principal=Depends(require_admin)):
    _admin_op(request, principal, "admin_read", _norm(tenant_id))
    """Admin only. Append-only key audit trail (v0.8), newest first;
    never contains secrets or hashes."""
    try:
        return _apikeys.list_audit_events(tracker.session_factory, tenant_id,
                                          key_id, event_type, limit)
    except ValueError as e:
        raise HTTPException(400, str(e))

@app.get("/api-keys/audit-events/verify")
def verify_api_key_audit_chain(request: Request,
                               principal=Depends(require_admin)):
    """Admin only: recompute the audit hash chain (v0.9.5) and
    compare with the pinned head. Anchor head_hash externally to
    detect a full-chain rewrite by a privileged DB operator."""
    _admin_op(request, principal, "admin_read")
    return _apikeys.verify_audit_chain(tracker.session_factory)

@app.post("/api-keys/emergency-revoke-admins")
def emergency_revoke_admins(request: Request,
                            principal=Depends(require_admin)):
    """Admin only: revoke ALL DB admin keys at once (leaked root key
    response). Env break-glass admin is unaffected for recovery."""
    _admin_key_op(request, principal)
    return _apikeys.emergency_revoke_admin_keys(
        tracker.session_factory, actor_id=principal.id)

@app.post("/api-keys/{key_id}/revoke")
def revoke_api_key(key_id: str, request: Request,
                   principal=Depends(require_admin)):
    _admin_key_op(request, principal)
    try:
        return _apikeys.revoke_api_key(tracker.session_factory, key_id,
                                       actor_id=principal.id)
    except _apikeys.ApiKeyNotFound:
        raise HTTPException(404, "unknown key_id")

@app.post("/api-keys/{key_id}/rotate", status_code=201)
def rotate_api_key(key_id: str, request: Request,
                   principal=Depends(require_admin)):
    """Atomically revoke old key and issue replacement (secret once)."""
    _admin_key_op(request, principal)
    try:
        return _apikeys.rotate_api_key(tracker.session_factory, key_id,
                                       created_by=principal.id)
    except _apikeys.ApiKeyNotFound:
        raise HTTPException(404, "unknown key_id")
    except _apikeys.ApiKeyConflict as e:
        raise HTTPException(409, str(e))
