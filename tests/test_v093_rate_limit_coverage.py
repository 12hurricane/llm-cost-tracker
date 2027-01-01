"""v0.9.3 rate-limit coverage: admin write/read, usage ingestion,
expensive queries — per tenant+principal, blocked ops do not run."""
import hashlib, json
from fastapi.testclient import TestClient
import app.main as main
from app.service import CostTracker
from app.store import make_session_factory

ADMIN = {"X-API-Key": "ops-key"}
ALICE = {"X-API-Key": "alice-key"}   # acme
BOB = {"X-API-Key": "bob-key"}       # globex, same project/user names

def h(k): return hashlib.sha256(k.encode()).hexdigest()

def client(monkeypatch, **limits):
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY",
              "LLM_COST_TRACKER_TRUSTED_PROXY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"], "key_sha256": h("ops-key")},
        {"id": "alice", "role": "user", "tenant_id": "acme",
         "projects": ["production"], "key_sha256": h("alice-key")},
        {"id": "bob", "role": "user", "tenant_id": "globex",
         "projects": ["production"], "key_sha256": h("bob-key")}]))
    for scope, value in limits.items():
        monkeypatch.setenv(f"LLM_COST_TRACKER_RATE_LIMIT_{scope}_MAX", str(value))
        monkeypatch.setenv(f"LLM_COST_TRACKER_RATE_LIMIT_{scope}_WINDOW_SECONDS", "60")
    main.tracker = CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

PRICING = {"provider": "openai", "model": "gpt-4o",
           "input_per_1m": "2.50", "output_per_1m": "10.00"}
USAGE = {"provider": "openai", "model": "gpt-4o", "input_tokens": 10,
         "output_tokens": 5, "project_id": "production"}

def test_admin_write_pricing_budget_recovery_blocked(monkeypatch):
    c = client(monkeypatch, ADMIN_WRITE=2)
    assert c.post("/pricing", json=PRICING, headers=ADMIN).status_code == 201
    assert c.post("/reservations/recovery/sweep", headers=ADMIN).status_code == 200
    r = c.post("/pricing", json=PRICING, headers=ADMIN)
    assert r.status_code == 429 and 1 <= int(r.headers["Retry-After"]) <= 60
    # Blocked pricing op did not run: still only seed + 1 version.
    hist = c.get("/pricing/openai/gpt-4o/history", headers=ADMIN).json()
    assert len(hist) == 2
    # Reconcile shares admin_write and is blocked before running.
    assert c.post("/reservations/1/reconcile",
                  json={"action": "mark_reconciliation_required"},
                  headers=ADMIN).status_code == 429
    # Budget write buckets per tenant: another tenant still allowed.
    budget = {"tenant_id": "acme", "scope": "project",
              "scope_id": "production", "limit_usd": "10"}
    assert c.post("/budgets", json=budget, headers=ADMIN).status_code == 201
    assert c.post("/budgets", json=budget, headers=ADMIN).status_code == 201
    assert c.post("/budgets", json=budget, headers=ADMIN).status_code == 429
    assert c.post("/budgets", json={**budget, "tenant_id": "globex"},
                  headers=ADMIN).status_code == 201

def test_admin_read_lists_blocked(monkeypatch):
    c = client(monkeypatch, ADMIN_READ=2)
    assert c.get("/api-keys", headers=ADMIN).status_code == 200
    assert c.get("/api-keys/audit-events", headers=ADMIN).status_code == 200
    r = c.get("/reservations/stale", headers=ADMIN)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert c.get("/api-keys", headers=ADMIN).status_code == 429
    # Cheap authenticated read unaffected.
    assert c.get("/models", headers=ADMIN).status_code == 200

def test_usage_ingest_per_tenant_isolation(monkeypatch):
    c = client(monkeypatch, USAGE_INGEST=2)
    body = {**USAGE, "user_id": "alice"}
    assert c.post("/usage", json=body, headers=ALICE).status_code == 201
    assert c.post("/usage", json=body, headers=ALICE).status_code == 201
    r = c.post("/usage", json=body, headers=ALICE)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    # Bob (other tenant, same project) has his own quota.
    assert c.post("/usage", json={**USAGE, "user_id": "bob"},
                  headers=BOB).status_code == 201
    # Blocked ingest did not record usage.
    rows = c.get("/usage", headers=ADMIN).json()
    assert len(rows) == 3

def test_expensive_queries_per_tenant_isolation(monkeypatch):
    c = client(monkeypatch, QUERY=2)
    assert c.get("/spending/project/production", headers=ALICE).status_code == 200
    assert c.get("/usage", headers=ALICE).status_code == 200
    r = c.get("/budgets/check?project_id=production&user_id=alice",
              headers=ALICE)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert c.get("/spending/project/production", headers=BOB).status_code == 200
    assert c.post("/estimate", json={"provider": "openai", "model": "gpt-4o",
                                     "prompt": "hi"},
                  headers=BOB).status_code == 200

def test_new_scopes_fail_closed_on_bad_config(monkeypatch):
    c = client(monkeypatch)
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WRITE_MAX", "banana")
    assert c.post("/pricing", json=PRICING, headers=ADMIN).status_code == 503
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_USAGE_INGEST_MAX", "0")
    assert c.post("/usage", json={**USAGE, "user_id": "alice"},
                  headers=ALICE).status_code == 503
