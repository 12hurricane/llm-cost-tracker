"""PostgreSQL integration/concurrency tests (marker: postgres).

SQLite thread tests cannot prove PostgreSQL row-locking across
independent sessions/engines, so these run only against a real
PostgreSQL (CI: postgres:16 service). Each concurrent worker gets its
OWN CostTracker with its OWN engine/session factory — no shared
session, no shared in-process lock — so only DB locking can save us.

Run:  TEST_DATABASE_URL=postgresql+psycopg://user:pass@host:5432/testdb \
        python -m pytest -q -m postgres
Without TEST_DATABASE_URL they skip, UNLESS POSTGRES_TESTS_REQUIRED=1
(CI sets it, so a missing database fails loudly instead of skipping).
The target database is wiped (all tables dropped) per test — never
point this at production data.
"""
import hashlib
import json
import os
import threading
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, text

from app.service import BudgetExceededError, CostTracker
from app.store import Base, BudgetReservation, make_session_factory
from pg_test_safety import validate_test_database_url

URL = os.getenv("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.postgres

if not URL:
    if os.getenv("POSTGRES_TESTS_REQUIRED") == "1":
        raise RuntimeError(
            "POSTGRES_TESTS_REQUIRED=1 but TEST_DATABASE_URL is not set")
    pytestmark = [pytest.mark.postgres,
                  pytest.mark.skip(reason="TEST_DATABASE_URL not set")]


@pytest.fixture()
def pg():
    """Clean schema + factory for independent trackers (own engine each)."""
    validate_test_database_url(URL)  # opt-in + test-db name, before DROP
    engine = create_engine(URL)
    assert engine.dialect.name == "postgresql", "not a PostgreSQL URL"
    Base.metadata.drop_all(engine)
    # Also drop legacy objects a migration test may have left behind.
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS usage_logs CASCADE"))
    engine.dispose()
    make_session_factory(URL)  # create schema + migrate once, sequentially

    def new_tracker():
        return CostTracker(session_factory=make_session_factory(URL))

    yield new_tracker
    engine = create_engine(URL)
    Base.metadata.drop_all(engine)
    engine.dispose()


def run_concurrent(fns):
    """Run fns simultaneously (barrier start); return (results, errors)."""
    barrier = threading.Barrier(len(fns))
    results, errors = [None] * len(fns), [None] * len(fns)

    def wrap(i, fn):
        barrier.wait(timeout=30)
        try:
            results[i] = fn()
        except Exception as e:  # noqa: BLE001 - asserted by caller
            errors[i] = e

    threads = [threading.Thread(target=wrap, args=(i, f))
               for i, f in enumerate(fns)]
    [t.start() for t in threads]
    [t.join(timeout=60) for t in threads]
    assert not any(t.is_alive() for t in threads), "worker thread hung"
    return results, errors


def test_pg_concurrent_reservations_never_exceed_hard_budget(pg):
    pg().set_budget("project", "p", "1.00", hard_limit=True)
    trackers = [pg() for _ in range(10)]  # independent engines/locks
    results, errors = run_concurrent(
        [lambda t=t: t.reserve_budget("p", "u", "0.40") for t in trackers])
    ok = [r for r in results if r]
    assert len(ok) == 2  # 2 x 0.40 fits $1; a third would oversubscribe
    assert all(isinstance(e, BudgetExceededError) for e in errors if e)
    check = pg().check_budget("p", "u")["checks"][0]
    assert Decimal(check["reserved_usd"]) == Decimal("0.80")


def test_pg_concurrent_settlement_creates_one_log(pg):
    t = pg(); t.set_budget("project", "p", "10", hard_limit=True)
    r = t.reserve_budget("p", "u", "0.01")
    trackers = [pg() for _ in range(6)]
    results, errors = run_concurrent(
        [lambda tr=tr: tr.settle_reservation(
            r["id"], "groq", "llama-3.3-70b-versatile", 1000, 100)
         for tr in trackers])
    assert not [e for e in errors if e], errors
    assert len({log["id"] for log in results}) == 1  # idempotent retries
    assert pg().spending("project", "p")["requests"] == 1


def test_pg_settle_vs_release_only_one_wins(pg):
    t = pg(); t.set_budget("project", "p", "10", hard_limit=True)
    r = t.reserve_budget("p", "u", "0.01")
    a, b = pg(), pg()
    results, errors = run_concurrent([
        lambda: a.settle_reservation(
            r["id"], "groq", "llama-3.3-70b-versatile", 1000, 100),
        lambda: b.release_reservation(r["id"]),
    ])
    wins = [x for x in results if x]
    assert len(wins) == 1 and len([e for e in errors if e]) == 1
    final = pg()._get_reservation(r["id"])["status"]
    assert final in ("settled", "released")  # never both
    assert pg().spending("project", "p")["requests"] == (
        1 if final == "settled" else 0)


def test_pg_concurrent_idempotency_same_and_different_payload(pg):
    trackers = [pg() for _ in range(6)]
    results, errors = run_concurrent(
        [lambda tr=tr: tr.log_usage(
            "groq", "llama-3.3-70b-versatile", 100, 10,
            project_id="p", user_id="u", idempotency_key="k1")
         for tr in trackers])
    assert not [e for e in errors if e], errors
    assert len({log["id"] for log in results}) == 1
    # Same scoped key, different payload: conflict, even concurrently.
    a, b = pg(), pg()
    results, errors = run_concurrent([
        lambda: a.log_usage("groq", "llama-3.3-70b-versatile", 100, 10,
                            project_id="p", user_id="u",
                            idempotency_key="k2"),
        lambda: b.log_usage("groq", "llama-3.3-70b-versatile", 999, 10,
                            project_id="p", user_id="u",
                            idempotency_key="k2"),
    ])
    assert len([x for x in results if x]) == 1
    assert len([e for e in errors if isinstance(e, ValueError)]) == 1
    # Same key under another project is a different scope: allowed.
    pg().log_usage("groq", "llama-3.3-70b-versatile", 100, 10,
                   project_id="other", user_id="u", idempotency_key="k1")


def _make_stale(tracker, n, project="p"):
    ids = [tracker.reserve_budget(project, "u", "0.01")["id"]
           for _ in range(n)]
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    with tracker._sessions() as s:
        for rid in ids:
            s.get(BudgetReservation, rid).created_at = old
        s.commit()
    return ids


def test_pg_recovery_pagination_and_no_starvation(pg):
    t = pg(); t.set_budget("project", "p", "100", hard_limit=True)
    ids = _make_stale(t, 25)
    flagged = []
    for _ in range(10):  # batch 10: sweeps must reach all 25, then stop
        out = pg().flag_stale_reservations(older_than_seconds=3600,
                                           batch_size=10)
        assert out["auto_released"] == 0
        flagged += out["flagged_ids"]
        if not out["has_more"]:
            break
    assert sorted(flagged) == sorted(ids)  # none starved, none twice
    again = pg().flag_stale_reservations(older_than_seconds=3600,
                                         batch_size=10)
    assert again["flagged_ids"] == []  # idempotent


def test_pg_recovery_vs_settlement_race(pg):
    t = pg(); t.set_budget("project", "p", "100", hard_limit=True)
    ids = _make_stale(t, 8)
    sweeper, settler = pg(), pg()
    results, errors = run_concurrent([
        lambda: sweeper.flag_stale_reservations(older_than_seconds=3600,
                                                batch_size=100),
        lambda: [settler.settle_reservation(
            rid, "groq", "llama-3.3-70b-versatile", 10, 1) for rid in ids],
    ])
    # Settlement of a flagged hold still works; sweep never releases and
    # never un-settles. Final state: every hold settled, one log each.
    assert pg().spending("project", "p")["requests"] == len(ids)
    for rid in ids:
        assert pg()._get_reservation(rid)["status"] == "settled"


def test_pg_migration_from_legacy_global_idempotency(pg):
    """Real predecessor schema: usage_logs with GLOBAL unique key."""
    engine = create_engine(URL)
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS usage_logs CASCADE"))
        c.execute(text("""
            CREATE TABLE usage_logs (
              id SERIAL PRIMARY KEY, provider VARCHAR(50), model VARCHAR(100),
              project_id VARCHAR(100), user_id VARCHAR(100),
              input_tokens INTEGER, output_tokens INTEGER,
              cached_input_tokens INTEGER DEFAULT 0,
              actual_cost NUMERIC(18,8), estimated_input_tokens INTEGER,
              estimated_cost NUMERIC(18,8), pricing_version INTEGER,
              reservation_id INTEGER UNIQUE,
              idempotency_key VARCHAR(200) UNIQUE,
              created_at TIMESTAMPTZ DEFAULT now())"""))
        c.execute(text("""
            INSERT INTO usage_logs (provider, model, project_id, user_id,
              input_tokens, output_tokens, actual_cost, pricing_version,
              idempotency_key)
            VALUES ('groq','llama-3.3-70b-versatile','p','u',100,10,
                    0.001,1,'legacy-key')"""))
    engine.dispose()
    t = pg()  # init runs migration against the legacy table
    # Data preserved, and the same key is now reusable in another project.
    assert t.spending("project", "p")["requests"] == 1
    t.log_usage("groq", "llama-3.3-70b-versatile", 100, 10,
                project_id="other", user_id="u",
                idempotency_key="legacy-key")
    # Re-running init/migration is safe (idempotent).
    pg()
    assert pg().spending("project", "p")["requests"] == 1


def test_pg_tenant_authorization(pg, monkeypatch):
    """Tenant auth enforced against PostgreSQL-backed data (v0.4.3):
    Alice (p1) cannot touch Bob's project/user data; admin can;
    missing/invalid keys rejected; wildcard user config fails closed."""
    from fastapi.testclient import TestClient
    import app.main as main

    def h(k):
        return hashlib.sha256(k.encode()).hexdigest()

    def set_principals(entries):
        monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
        monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
        monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON",
                           json.dumps(entries))

    set_principals([
        {"id": "alice", "role": "user", "projects": ["p1"],
         "key_sha256": h("alice-key")},
        {"id": "bob", "role": "user", "projects": ["p2"],
         "key_sha256": h("bob-key")},
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": h("ops-key")}])
    main.tracker = pg()  # PostgreSQL-backed tracker behind the REST API
    c = TestClient(main.app)
    alice = {"X-API-Key": "alice-key"}
    bob = {"X-API-Key": "bob-key"}
    admin = {"X-API-Key": "ops-key"}
    usage = lambda pid, uid: {"provider": "groq",
                              "model": "llama-3.1-8b-instant",
                              "input_tokens": 10, "output_tokens": 5,
                              "project_id": pid, "user_id": uid}
    # Seed Bob's data + budgets (admin creates budgets).
    assert c.post("/usage", json=usage("p2", "bob"),
                  headers=bob).status_code == 201
    for scope, sid in (("project", "p2"), ("user", "bob")):
        assert c.post("/budgets", headers=admin, json={
            "scope": scope, "scope_id": sid,
            "limit_usd": "1"}).status_code == 201
    # Alice cannot read/write Bob's project or user data.
    assert c.post("/usage", json=usage("p2", "alice"),
                  headers=alice).status_code == 403
    assert c.post("/usage", json=usage("p1", "bob"),
                  headers=alice).status_code == 403
    assert c.get("/usage", params={"project_id": "p2"},
                 headers=alice).status_code == 403
    assert [r["project_id"] for r in
            c.get("/usage", headers=alice).json()] == []
    assert c.get("/spending/project/p2", headers=alice).status_code == 403
    assert c.get("/spending/user/bob", headers=alice).status_code == 403
    assert c.get("/budgets", headers=alice).json() == []
    assert c.get("/budgets/check", headers=alice, params={
        "project_id": "p2", "user_id": "alice"}).status_code == 403
    assert c.get("/budgets/check", headers=alice, params={
        "project_id": "p1", "user_id": "bob"}).status_code == 403
    # Alice's own access works; admin retains global/admin access.
    assert c.post("/usage", json=usage("p1", "alice"),
                  headers=alice).status_code == 201
    assert c.get("/spending/project/p2", headers=admin).status_code == 200
    assert len(c.get("/budgets", headers=admin).json()) == 2
    assert c.get("/reservations/stale", headers=admin).status_code == 200
    assert c.get("/reservations/stale", headers=alice).status_code == 403
    # Missing / invalid keys rejected; no bypass.
    assert c.get("/models").status_code == 401
    assert c.get("/models",
                 headers={"X-API-Key": "wrong"}).status_code == 401
    monkeypatch.setenv("LLM_COST_TRACKER_AUTH_DISABLED", "true")
    assert c.get("/models").status_code == 401  # old bypass env: ignored
    # Wildcard user configuration fails closed for everyone.
    set_principals([{"id": "alice", "role": "user", "projects": ["*"],
                     "key_sha256": h("alice-key")}])
    assert c.get("/models", headers=alice).status_code == 503
    assert c.get("/ready").status_code == 503
