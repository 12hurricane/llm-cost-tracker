"""REST API (R4). Run: uvicorn app.main:app --reload"""
from decimal import Decimal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pricing import UnknownModelError
from .service import BudgetExceededError, CostTracker

app = FastAPI(title="LLM Cost Tracker", version="0.2.0")
tracker = CostTracker()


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


@app.get("/models")
def models():
    return [{"provider": p.provider, "model": p.model, "pricing_version": p.version,
             "input_per_1m_usd": str(p.input_per_1m), "output_per_1m_usd": str(p.output_per_1m),
             "cached_input_per_1m_usd": str(p.cached_input_per_1m) if p.cached_input_per_1m else None}
            for p in tracker.pricing.all_current()]


@app.post("/pricing", status_code=201)
def add_pricing(body: PricingIn):
    """Manual pricing update: creates a NEW version, history is preserved."""
    p = _guard(lambda: tracker.pricing.add_version(
        body.provider, body.model, body.input_per_1m, body.output_per_1m,
        body.cached_input_per_1m))
    return {"provider": p.provider, "model": p.model, "pricing_version": p.version,
            "input_per_1m_usd": str(p.input_per_1m), "output_per_1m_usd": str(p.output_per_1m)}


@app.get("/pricing/{provider}/{model}/history")
def pricing_history(provider: str, model: str):
    return [{"version": p.version, "input_per_1m_usd": str(p.input_per_1m),
             "output_per_1m_usd": str(p.output_per_1m),
             "effective_from": p.effective_from.isoformat()}
            for p in tracker.pricing.history(provider, model)]


@app.post("/estimate")
def estimate(body: EstimateIn):
    return _guard(lambda: tracker.estimate(body.provider, body.model, prompt=body.prompt,
                                           expected_output_tokens=body.expected_output_tokens,
                                           input_tokens=body.input_tokens))


@app.post("/usage", status_code=201)
def log_usage(body: UsageIn):
    return _guard(lambda: tracker.log_usage(
        body.provider, body.model, body.input_tokens, body.output_tokens,
        cached_input_tokens=body.cached_input_tokens, project_id=body.project_id,
        user_id=body.user_id, estimated_input_tokens=body.estimated_input_tokens,
        estimated_cost=body.estimated_cost_usd,
        idempotency_key=body.idempotency_key))


@app.get("/usage")
def list_usage(project_id: str | None = None, user_id: str | None = None, limit: int = 100):
    return tracker.list_usage(project_id, user_id, limit)


@app.get("/spending/project/{project_id}")
def project_spending(project_id: str):
    return tracker.spending("project", project_id)


@app.get("/spending/user/{user_id}")
def user_spending(user_id: str):
    return tracker.spending("user", user_id)


@app.post("/budgets", status_code=201)
def set_budget(body: BudgetIn):
    return _guard(lambda: tracker.set_budget(body.scope, body.scope_id, body.limit_usd,
                                             body.period, body.hard_limit))


@app.get("/budgets")
def budgets():
    return tracker.list_budgets()


@app.get("/budgets/check")
def check_budget(project_id: str = "default", user_id: str = "default",
                 estimated_cost_usd: str | None = None):
    return tracker.check_budget(project_id, user_id, estimated_cost_usd)
