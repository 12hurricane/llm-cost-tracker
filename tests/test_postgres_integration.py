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
from pg_test_safety import (best_effort_cleanup,
                            validate_test_database_url, verified_engine)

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
    """Clean schema + factory for independent trackers (own engine each).

    Every engine this fixture creates is disposed at teardown. Each
    undisposed engine pool retains idle connections, and with ~26
    tests creating several trackers each the suite exhausted
    PostgreSQL's default 100 connection slots in CI (``remaining
    connection slots are reserved for roles with the SUPERUSER
    attribute``) even though no test needed that many at once.
    """
    # Opt-in + host allowlist + test-db name + least-privilege live
    # role, all verified before any DROP (tests/pg_test_safety.py).
    engine = verified_engine(URL, create_engine)
    assert engine.dialect.name == "postgresql", "not a PostgreSQL URL"
    Base.metadata.drop_all(engine)
    # Also drop legacy objects a migration test may have left behind.
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS usage_logs CASCADE"))
    engine.dispose()
    # Create schema + migrate once, sequentially; dispose immediately
    # so its pool does not hold idle connections for the whole test.
    make_session_factory(URL).kw["bind"].dispose()

    engines = []

    def new_tracker():
        # Dispose idle pools of trackers created earlier in this test:
        # long tests call pg() dozens of times sequentially and each
        # engine retains ~2 idle connections (init lock + migration),
        # which alone can exhaust connection slots mid-test. Dispose
        # is not terminal — a tracker used again (e.g. concurrent
        # workers created in a list) simply reconnects on checkout,
        # and checked-out connections are unaffected.
        for eng in engines:
            eng.dispose()
        factory = make_session_factory(URL)
        engines.append(factory.kw["bind"])
        return CostTracker(session_factory=factory)

    yield new_tracker
    # Return every pooled connection before dropping the schema, so
    # idle connections cannot accumulate across tests.
    for eng in engines:
        eng.dispose()
    engine = verified_engine(URL, create_engine)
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


def test_pg_same_project_same_user_tenant_isolation(pg, monkeypatch):
    """v0.5.1: identical project_id AND user_id in two tenants stay
    isolated on PostgreSQL (usage/spending/budgets/alerts/reservations/
    idempotency), tenant_id NOT NULL, no duplicate unique indexes,
    budget uniqueness, concurrent init under advisory lock."""
    from fastapi.testclient import TestClient
    import app.main as main
    from app.store import _unique_sets

    def h(k):
        return hashlib.sha256(k.encode()).hexdigest()
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "alice", "role": "user", "tenant_id": "acme",
         "projects": ["production"], "key_sha256": h("alice-key")},
        {"id": "bob", "role": "user", "tenant_id": "globex",
         "projects": ["production"], "key_sha256": h("bob-key")},
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": h("ops-key")}]))
    main.tracker = pg()
    c = TestClient(main.app)
    alice, bob, admin = ({"X-API-Key": k} for k in
                         ("alice-key", "bob-key", "ops-key"))
    usage = lambda uid, tok: {"provider": "groq",
                              "model": "llama-3.1-8b-instant",
                              "input_tokens": tok, "output_tokens": 0,
                              "project_id": "production", "user_id": uid}
    assert c.post("/usage", json=usage("alice", 1000),
                  headers=alice).status_code == 201
    assert c.post("/usage", json=usage("bob", 2000),
                  headers=bob).status_code == 201
    sa = c.get("/spending/project/production", headers=alice).json()
    sb = c.get("/spending/project/production", headers=bob).json()
    assert (sa["requests"], sa["input_tokens"]) == (1, 1000)
    assert (sb["requests"], sb["input_tokens"]) == (1, 2000)
    assert c.get("/spending/project/production", headers=alice,
                 params={"tenant_id": "globex"}).status_code == 403
    assert c.get("/spending/project/production",
                 headers=admin).json()["requests"] == 2
    # Budgets: same scope both tenants distinct; re-set upserts.
    for tenant in ("acme", "globex"):
        r = c.post("/budgets", headers=admin, json={
            "tenant_id": tenant, "scope": "project",
            "scope_id": "production", "limit_usd": "0.000001"})
        assert r.status_code == 201 and r.json()["tenant_id"] == tenant
    r = c.post("/budgets", headers=admin, json={
        "tenant_id": "acme", "scope": "project", "scope_id": "production",
        "limit_usd": "0.000002"})
    assert r.status_code == 201
    assert len(c.get("/budgets", headers=alice).json()) == 1
    assert len(c.get("/budgets", headers=bob).json()) == 1
    assert len(c.get("/budgets", headers=admin).json()) == 2
    # Service level, identical user_id: idempotency + reservations.
    t = pg()
    kw = dict(project_id="production", user_id="u", idempotency_key="req-1")
    a = t.log_usage("groq", "llama-3.1-8b-instant", 100, 0,
                    tenant_id="acme", **kw)
    b = t.log_usage("groq", "llama-3.1-8b-instant", 100, 0,
                    tenant_id="globex", **kw)
    assert a["id"] != b["id"]
    assert t.log_usage("groq", "llama-3.1-8b-instant", 100, 0,
                       tenant_id="acme", **kw)["id"] == a["id"]
    t.set_budget("project", "production", "0.10", hard_limit=True,
                 period="daily", tenant_id="acme")
    t.reserve_budget("production", "u", "0.09", tenant_id="acme")
    with pytest.raises(BudgetExceededError):
        t.reserve_budget("production", "u", "0.02", tenant_id="acme")
    r2 = t.reserve_budget("production", "u", "0.09", tenant_id="globex")
    log = t.settle_reservation(r2["id"], "groq", "llama-3.1-8b-instant",
                               1000, 0)
    assert log["tenant_id"] == "globex"
    # Schema: tenant_id NOT NULL everywhere; one unique per scope.
    engine = create_engine(URL)
    with engine.connect() as conn:
        nullable = conn.execute(text(
            "SELECT table_name FROM information_schema.columns "
            "WHERE column_name='tenant_id' AND is_nullable='YES' "
            "AND table_name IN ('usage_logs','budgets',"
            "'budget_reservations','alerts')")).fetchall()
        assert nullable == []
        for table, cols in (
                ("usage_logs", ("tenant_id", "project_id", "user_id",
                                "idempotency_key")),
                ("usage_logs", ("reservation_id",)),
                ("alerts", ("tenant_id", "budget_id", "period_start",
                            "threshold_pct")),
                ("budgets", ("tenant_id", "scope", "scope_id", "period"))):
            covering = [n for n, cc, _ in _unique_sets(engine, conn, table)
                        if cc == cols]
            assert len(covering) == 1, (table, cols, covering)
        # Alerts recorded per tenant only (tiny soft budgets above).
        alert_tenants = {r[0] for r in conn.execute(
            text("SELECT DISTINCT tenant_id FROM alerts")).fetchall()}
        assert alert_tenants <= {"acme", "globex"}
    engine.dispose()
    # Concurrent startup/migration: advisory lock serialises DDL.
    results, errors = run_concurrent(
        [lambda: make_session_factory(URL) for _ in range(6)])
    for factory in results:  # return pooled connections (CI slots)
        if factory is not None:
            factory.kw["bind"].dispose()
    assert not [e for e in errors if e], errors
    assert pg().spending("project", "production",
                         tenant_id=None)["requests"] >= 4


def test_pg_v051_migration_not_null_and_budget_dedupe(pg):
    """Real v0.5 predecessor on PG: nullable tenant_id with NULLs,
    duplicate budgets, redundant plain unique indexes."""
    engine = create_engine(URL)
    with engine.begin() as c:
        for tbl in ("alerts", "budget_reservations", "budgets", "usage_logs"):
            c.execute(text(f"DROP TABLE IF EXISTS {tbl} CASCADE"))
        c.execute(text("""
            CREATE TABLE usage_logs (
              id SERIAL PRIMARY KEY, provider VARCHAR(50), model VARCHAR(100),
              tenant_id VARCHAR(100), project_id VARCHAR(100),
              user_id VARCHAR(100), input_tokens INTEGER,
              output_tokens INTEGER, cached_input_tokens INTEGER DEFAULT 0,
              actual_cost NUMERIC(18,8), estimated_input_tokens INTEGER,
              estimated_cost NUMERIC(18,8), pricing_version INTEGER,
              reservation_id INTEGER UNIQUE, idempotency_key VARCHAR(200),
              created_at TIMESTAMPTZ DEFAULT now(),
              UNIQUE (tenant_id, project_id, user_id, idempotency_key))"""))
        c.execute(text("CREATE UNIQUE INDEX uq_usage_logs_tenant_idempotency "
                       "ON usage_logs (tenant_id, project_id, user_id, "
                       "idempotency_key)"))
        c.execute(text("CREATE UNIQUE INDEX uq_usage_logs_reservation_id "
                       "ON usage_logs (reservation_id)"))
        c.execute(text("""
            INSERT INTO usage_logs (provider, model, tenant_id, project_id,
              user_id, input_tokens, output_tokens, actual_cost,
              pricing_version, idempotency_key)
            VALUES ('groq','m',NULL,'production','u',100,0,0.001,1,'k1')"""))
        c.execute(text("""
            CREATE TABLE budgets (id SERIAL PRIMARY KEY,
              tenant_id VARCHAR(100), scope VARCHAR(20),
              scope_id VARCHAR(100), period VARCHAR(20),
              limit_usd NUMERIC(18,8), hard_limit BOOLEAN)"""))
        c.execute(text("INSERT INTO budgets (tenant_id,scope,scope_id,"
                       "period,limit_usd,hard_limit) VALUES "
                       "('acme','project','production','monthly',1,false),"
                       "('acme','project','production','monthly',5,true),"
                       "(NULL,'project','production','monthly',9,false)"))
        c.execute(text("""
            CREATE TABLE budget_reservations (id SERIAL PRIMARY KEY,
              tenant_id VARCHAR(100), project_id VARCHAR(100),
              user_id VARCHAR(100), amount_usd NUMERIC(18,8),
              status VARCHAR(30), provider VARCHAR(50), model VARCHAR(100),
              pricing_version INTEGER, usage_log_id INTEGER,
              created_at TIMESTAMPTZ DEFAULT now(), settled_at TIMESTAMPTZ)"""))
        c.execute(text("INSERT INTO budget_reservations (tenant_id,"
                       "project_id,user_id,amount_usd,status) VALUES "
                       "(NULL,'production','u',0.01,'reserved')"))
        c.execute(text("""
            CREATE TABLE alerts (id SERIAL PRIMARY KEY,
              tenant_id VARCHAR(100), budget_id INTEGER,
              period_start DATE, threshold_pct INTEGER,
              spent_usd NUMERIC(18,8), created_at TIMESTAMPTZ DEFAULT now(),
              UNIQUE (tenant_id, budget_id, period_start, threshold_pct))"""))
        c.execute(text("CREATE UNIQUE INDEX "
                       "uq_alerts_tenant_budget_period_threshold ON alerts "
                       "(tenant_id, budget_id, period_start, threshold_pct)"))
        c.execute(text("INSERT INTO alerts (tenant_id,budget_id,"
                       "period_start,threshold_pct,spent_usd) VALUES "
                       "('acme',1,'2027-01-01',50,0.5)"))
    engine.dispose()
    t = pg()  # init: migration under advisory lock
    pg()      # rerun safe
    budgets = t.list_budgets(tenant_id=None)
    assert sorted((b["tenant_id"], float(b["limit_usd"]))
                  for b in budgets) == [("acme", 5.0), ("default", 9.0)]
    assert t.spending("project", "production",
                      tenant_id="default")["requests"] == 1
    from app.store import _unique_sets
    engine = create_engine(URL)
    with engine.connect() as conn:
        assert conn.execute(text(
            "SELECT COUNT(*) FROM information_schema.columns "
            "WHERE column_name='tenant_id' AND is_nullable='YES' AND "
            "table_name IN ('usage_logs','budgets','budget_reservations',"
            "'alerts')")).scalar() == 0
        assert conn.execute(text(
            "SELECT budget_id FROM alerts")).scalar() == 2  # repointed
        for table, cols in (
                ("usage_logs", ("tenant_id", "project_id", "user_id",
                                "idempotency_key")),
                ("usage_logs", ("reservation_id",)),
                ("alerts", ("tenant_id", "budget_id", "period_start",
                            "threshold_pct")),
                ("budgets", ("tenant_id", "scope", "scope_id", "period"))):
            covering = [n for n, cc, _ in _unique_sets(engine, conn, table)
                        if cc == cols]
            assert len(covering) == 1, (table, cols, covering)
    engine.dispose()


def _schema_url(schema):
    from urllib.parse import quote
    sep = "&" if "?" in URL else "?"
    return URL + sep + "options=" + quote(f"-csearch_path={schema}")


def _spawn_first_startup(schema_url, go_file, n, write):
    """n independent PROCESSES race make_session_factory() on the same
    uninitialized schema (released together via go_file), then each
    writes + reads. Threads after migration prove nothing; this is
    genuine first startup."""
    import subprocess
    import sys
    from pathlib import Path
    code = (
        "import os, sys, time\n"
        "go, url, idx, write = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n"
        "while not os.path.exists(go): time.sleep(0.02)\n"
        "from app.store import make_session_factory\n"
        "from app.service import CostTracker\n"
        "t = CostTracker(session_factory=make_session_factory(url))\n"
        "if write == 'budget':\n"
        "    t.set_budget('project', f'p{idx}', '5')\n"
        "    assert t.list_budgets()\n"
        "print('ok', idx)\n")
    env = {**os.environ,
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    procs = [subprocess.Popen(
        [sys.executable, "-c", code, str(go_file), schema_url, str(i), write],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        for i in range(n)]
    go_file.touch()  # release all at once
    outs = [p.communicate(timeout=120) for p in procs]
    assert [p.returncode for p in procs] == [0] * n, outs
    assert all("ok" in out for out, _ in outs), outs


def test_pg_first_startup_multiprocess_fresh_schema(pg, tmp_path):
    """v0.5.2 Phase 1: concurrent first startup on a genuinely fresh
    schema — advisory lock must yield exactly one valid schema, and
    every process can then read/write. Cleanup drops only the
    generated test schema inside the validated test database."""
    import uuid
    validate_test_database_url(URL)
    schema = f"test_first_{uuid.uuid4().hex[:12]}"
    engine = create_engine(URL)
    with engine.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine.dispose()
    t = None
    try:
        _spawn_first_startup(_schema_url(schema), tmp_path / "go", 6,
                             write="budget")
        t = CostTracker(session_factory=make_session_factory(
            _schema_url(schema)))
        assert sorted(b["scope_id"] for b in t.list_budgets()) == [
            f"p{i}" for i in range(6)]
        engine = create_engine(_schema_url(schema))
        with engine.connect() as c:
            tables = {r[0] for r in c.execute(text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema=:s"), {"s": schema})}
            assert {"usage_logs", "budgets", "budget_reservations",
                    "alerts", "pricing_versions"} <= tables
            assert c.execute(text(
                "SELECT COUNT(*) FROM information_schema.columns "
                "WHERE table_schema=:s AND column_name='tenant_id' "
                "AND is_nullable='YES'"), {"s": schema}).scalar() == 0
        engine.dispose()
    finally:
        if t is not None:
            t.session_factory.kw["bind"].dispose()
        engine = create_engine(URL)
        with engine.begin() as c:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()


def test_pg_first_startup_multiprocess_predecessor_schema(pg, tmp_path):
    """Same race, but migrating a legacy predecessor schema (global
    idempotency unique, no tenant_id): data preserved, one schema."""
    import uuid
    validate_test_database_url(URL)
    schema = f"test_pred_{uuid.uuid4().hex[:12]}"
    engine = create_engine(URL)
    with engine.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{schema}"'))
        c.execute(text(f'SET search_path TO "{schema}"'))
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
    t = None
    try:
        _spawn_first_startup(_schema_url(schema), tmp_path / "go", 4,
                             write="budget")
        t = CostTracker(session_factory=make_session_factory(
            _schema_url(schema)))
        assert t.spending("project", "p")["requests"] == 1  # preserved
        t.log_usage("groq", "llama-3.3-70b-versatile", 100, 10,
                    project_id="other", user_id="u",
                    idempotency_key="legacy-key")  # scoped now
        assert len(t.list_budgets()) == 4
    finally:
        if t is not None:
            t.session_factory.kw["bind"].dispose()
        engine = create_engine(URL)
        with engine.begin() as c:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()


def test_pg_concurrent_set_budget_same_and_different(pg):
    """v0.5.2 Phase 2 on PG: concurrent same-budget upserts converge
    to one row; different budgets all land; unrelated integrity
    errors propagate instead of being retried as upserts."""
    trackers = [pg() for _ in range(6)]
    results, errors = run_concurrent(
        [lambda t=t, i=i: t.set_budget("project", "same", str(i + 1))
         for i, t in enumerate(trackers)])
    assert not [e for e in errors if e], errors
    same = [b for b in pg().list_budgets() if b["scope_id"] == "same"]
    assert len(same) == 1
    trackers = [pg() for _ in range(6)]
    results, errors = run_concurrent(
        [lambda t=t, i=i: t.set_budget("project", f"diff{i}", "5")
         for i, t in enumerate(trackers)])
    assert not [e for e in errors if e], errors
    assert len(pg().list_budgets()) == 7
    # Unrelated unique violation must surface, not be swallowed.
    engine = create_engine(URL)
    with engine.begin() as c:
        c.execute(text("CREATE UNIQUE INDEX ux_budgets_scope_id_only "
                       "ON budgets (scope_id)"))
    engine.dispose()
    from sqlalchemy.exc import IntegrityError
    with pytest.raises(IntegrityError):
        pg().set_budget("project", "same", "9", period="daily")


def test_pg_api_key_lifecycle(pg, monkeypatch):
    """v0.6 DB keys on PostgreSQL: create/auth/revoke/rotate, concurrent
    rotation across independent engines — only one wins."""
    from fastapi.testclient import TestClient
    import app.main as main
    from app import apikeys
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": hashlib.sha256(b"ops-key").hexdigest()}]))
    main.tracker = pg()
    c = TestClient(main.app); admin = {"X-API-Key": "ops-key"}
    r = c.post("/api-keys", json={"tenant_id": "acme", "principal_id": "alice",
                                  "projects": ["p1"]}, headers=admin)
    assert r.status_code == 201, r.text
    k = r.json(); hdr = {"X-API-Key": k["api_key"]}
    assert c.get("/models", headers=hdr).status_code == 200
    assert c.get("/api-keys", headers=hdr).status_code == 403
    # Concurrent rotation from independent engines/sessions.
    trackers = [pg(), pg()]
    results, errors = run_concurrent(
        [lambda t=t: apikeys.rotate_api_key(t.session_factory, k["key_id"])
         for t in trackers])
    assert len([r for r in results if r]) == 1
    assert len([e for e in errors if e]) == 1
    assert c.get("/models", headers=hdr).status_code == 401  # old revoked
    new_key = [r for r in results if r][0]["api_key"]
    assert c.get("/models", headers={"X-API-Key": new_key}).status_code == 200
    listed = c.get("/api-keys", headers=admin).json()
    assert len(listed) == 2 and all("key_hash" not in x for x in listed)


def test_pg_mcp_auth_tenant_isolation(pg, monkeypatch):
    """v0.7/v0.7.1 MCP tools on PostgreSQL: all five tools, DB-key
    principal enforced, identical project/user ids isolated per tenant,
    forged tenant denied, invalid env config not bypassed by a DB key,
    revocation effective next call."""
    import app.tools as tools
    from app import apikeys
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY",
              "LLM_COST_TRACKER_PRINCIPALS_JSON"):
        monkeypatch.delenv(v, raising=False)
    tracker = pg(); tools._tracker = tracker
    # Same principal id and project name in two tenants.
    acme = apikeys.create_api_key(
        tracker.session_factory, tenant_id="acme", principal_id="alice",
        role="user", projects=["production"], created_by="ops")
    globex = apikeys.create_api_key(
        tracker.session_factory, tenant_id="globex", principal_id="alice",
        role="user", projects=["production"], created_by="ops")
    tracker.set_budget("project", "production", "10.00", tenant_id="acme")
    tracker.set_budget("project", "production", "20.00", tenant_id="globex")

    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", acme["api_key"])
    assert tools.estimate_llm_cost(
        "groq", "llama-3.1-8b-instant", prompt="hi")["provider"] == "groq"
    tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1000, 0,
                        project_id="production")
    assert tools.get_project_spending("production")["requests"] == 1
    assert tools.get_user_spending("alice")["requests"] == 1
    checks = tools.check_budget("production")["checks"]
    assert len(checks) == 1 and checks[0]["tenant_id"] == "acme"
    assert Decimal(checks[0]["limit_usd"]) == Decimal("10.00")
    # Forged tenant on read, write, user-spending and budget check.
    for call in (
            lambda: tools.get_project_spending("production", tenant_id="globex"),
            lambda: tools.get_user_spending("alice", tenant_id="globex"),
            lambda: tools.check_budget("production", tenant_id="globex"),
            lambda: tools.log_llm_usage("groq", "llama-3.1-8b-instant", 1, 1,
                                        project_id="production",
                                        tenant_id="globex")):
        with pytest.raises(tools.McpAuthError):
            call()

    # Globex alice sees none of acme's usage/budget despite identical ids.
    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", globex["api_key"])
    assert tools.get_project_spending("production")["requests"] == 0
    assert tools.get_user_spending("alice")["requests"] == 0
    checks = tools.check_budget("production")["checks"]
    assert len(checks) == 1 and checks[0]["tenant_id"] == "globex"
    assert Decimal(checks[0]["limit_usd"]) == Decimal("20.00")

    # v0.7.1: present-but-invalid env config fails closed even with a
    # valid DB key (matching REST); missing env config remains fine.
    monkeypatch.setenv("LLM_COST_TRACKER_MCP_API_KEY", acme["api_key"])
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", "not-json")
    with pytest.raises(tools.McpAuthError, match="invalid auth configuration"):
        tools.get_project_spending("production")
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON")
    assert tools.get_project_spending("production")["requests"] == 1

    apikeys.revoke_api_key(tracker.session_factory, acme["key_id"])
    with pytest.raises(tools.McpAuthError):
        tools.get_project_spending("production")


def test_pg_composite_tenant_fks_and_api_key_audit(pg):
    """v0.8 on PostgreSQL: DB rejects cross-tenant references via
    direct SQL; audit trail records create/rotate/revoke/auth."""
    from sqlalchemy.exc import IntegrityError
    from app import apikeys
    t = pg()
    t.set_budget("project", "production", "10", tenant_id="acme")
    r = t.reserve_budget("production", "alice", "0.01", tenant_id="acme")
    settled = t.settle_reservation(r["id"], "groq",
                                   "llama-3.1-8b-instant", 100, 10)
    assert settled["tenant_id"] == "acme"
    r_fresh = t.reserve_budget("production", "alice", "0.01",
                               tenant_id="acme")  # unsettled: UNIQUE(reservation_id) must not mask the FK
    with t.session_factory() as s:
        names = {row[0] for row in s.execute(text(
            "SELECT conname FROM pg_constraint WHERE contype='f'")).fetchall()}
        assert {"fk_alerts_tenant_budget",
                "fk_usage_logs_tenant_reservation",
                "fk_budget_reservations_tenant_usage"} <= names
        acme_budget = s.execute(text(
            "SELECT id FROM budgets WHERE tenant_id='acme'")).scalar()
        # v0.8.1: complete columns (cached_input_tokens omitted in
        # v0.8 failed NOT NULL, proving nothing) and assert the
        # named composite FK itself rejected each cross-tenant row.
        for constraint, sql, params in (
            ("fk_alerts_tenant_budget",
             "INSERT INTO alerts (tenant_id,budget_id,period_start,"
             "threshold_pct,spent_usd,created_at) VALUES "
             "('globex',:b,'2027-01-01',50,0.5,now())", {"b": acme_budget}),
            ("fk_usage_logs_tenant_reservation",
             "INSERT INTO usage_logs (provider,model,tenant_id,project_id,"
             "user_id,input_tokens,output_tokens,cached_input_tokens,"
             "actual_cost,pricing_version,reservation_id,created_at) VALUES "
             "('g','m','globex','production','alice',1,1,0,0.001,1,:r,now())",
             {"r": r_fresh["id"]}),
            ("fk_budget_reservations_tenant_usage",
             "INSERT INTO budget_reservations (tenant_id,project_id,user_id,"
             "amount_usd,status,usage_log_id,created_at) VALUES "
             "('globex','production','alice',0.01,'settled',:u,now())",
             {"u": settled["id"]}),
        ):
            with pytest.raises(IntegrityError) as exc:
                with s.begin_nested():
                    s.execute(text(sql), params)
            assert exc.value.orig.diag.constraint_name == constraint
        # Positive controls: same rows under acme succeed.
        r2 = t.reserve_budget("production", "alice", "0.01",
                              tenant_id="acme")
        with t.session_factory() as s2:
            s2.execute(text(
                "INSERT INTO alerts (tenant_id,budget_id,period_start,"
                "threshold_pct,spent_usd,created_at) VALUES "
                "('acme',:b,'2027-01-01',50,0.5,now())"),
                {"b": acme_budget})
            s2.execute(text(
                "INSERT INTO usage_logs (provider,model,tenant_id,"
                "project_id,user_id,input_tokens,output_tokens,"
                "cached_input_tokens,actual_cost,pricing_version,"
                "reservation_id,created_at) VALUES "
                "('g','m','acme','production','alice',1,1,0,0.001,1,:r,now())"),
                {"r": r2["id"]})
            s2.execute(text(
                "INSERT INTO budget_reservations (tenant_id,project_id,"
                "user_id,amount_usd,status,usage_log_id,created_at) VALUES "
                "('acme','production','alice',0.01,'settled',:u,now())"),
                {"u": settled["id"]})
            s2.commit()
    k = apikeys.create_api_key(t.session_factory, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["production"], created_by="ops")
    assert apikeys.principal_for_db_key(
        t.session_factory, k["api_key"]) is not None
    assert apikeys.principal_for_db_key(
        t.session_factory, k["api_key"] + "x") is False
    rot = apikeys.rotate_api_key(t.session_factory, k["key_id"],
                                 created_by="ops")
    apikeys.revoke_api_key(t.session_factory, rot["key_id"], actor_id="ops")
    apikeys.revoke_api_key(t.session_factory, rot["key_id"], actor_id="ops")
    events = apikeys.list_audit_events(t.session_factory, tenant_id="acme")
    assert [e["event_type"] for e in reversed(events)] == [
        "created", "auth_succeeded", "auth_failed", "rotated",
        "created", "revoked"]
    assert all(k["api_key"] not in json.dumps(e) for e in events)


def test_pg_v082_audit_and_init_transaction_rollback(pg, monkeypatch):
    """v0.8.2 on PostgreSQL: audit insert failure rolls back the
    key operation; init failure in the second migration pass rolls
    back create_all + first pass (one transaction)."""
    import uuid
    from sqlalchemy.exc import SQLAlchemyError
    import app.store as store
    from app import apikeys
    t = pg()
    sessions = t.session_factory
    k = apikeys.create_api_key(sessions, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["production"])
    with sessions() as s:
        s.execute(text(
            "CREATE OR REPLACE FUNCTION fail_audit() RETURNS trigger "
            "AS $$ BEGIN RAISE EXCEPTION 'no audit'; END $$ "
            "LANGUAGE plpgsql"))
        s.execute(text(
            "CREATE TRIGGER fail_audit BEFORE INSERT ON "
            "api_key_audit_events FOR EACH ROW "
            "EXECUTE FUNCTION fail_audit()"))
        s.commit()
    with pytest.raises(SQLAlchemyError):
        apikeys.rotate_api_key(sessions, k["key_id"])
    with pytest.raises(SQLAlchemyError):
        apikeys.revoke_api_key(sessions, k["key_id"])
    keys = apikeys.list_api_keys(sessions)
    assert [x["key_id"] for x in keys] == [k["key_id"]]
    assert keys[0]["active"] is True
    assert [e["event_type"] for e in apikeys.list_audit_events(sessions)] \
        == ["created"]
    with sessions() as s:
        s.execute(text("DROP TRIGGER fail_audit ON api_key_audit_events"))
        s.commit()
    assert apikeys.principal_for_db_key(sessions, k["api_key"]) is not False

    # Init atomicity in a fresh schema: predecessor budgets table,
    # failure injected in the second pass (after create_all).
    schema = f"test_v082_{uuid.uuid4().hex[:12]}"
    engine = create_engine(URL)
    try:
        with engine.begin() as c:
            c.execute(text(f'CREATE SCHEMA "{schema}"'))
            c.execute(text(
                f'CREATE TABLE "{schema}".budgets (id SERIAL PRIMARY KEY, '
                "scope VARCHAR(20), scope_id VARCHAR(100), "
                "period VARCHAR(20), limit_usd NUMERIC, "
                "created_at TIMESTAMPTZ)"))
        calls = {"n": 0}
        real = store._ensure_audit_checks

        def fail_second_pass(eng, conn, insp):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected second-pass failure")
            return real(eng, conn, insp)

        monkeypatch.setattr(store, "_ensure_audit_checks", fail_second_pass)
        with pytest.raises(RuntimeError, match="injected"):
            make_session_factory(_schema_url(schema))
        monkeypatch.undo()
        with engine.connect() as c:
            tables = {r[0] for r in c.execute(text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema=:s"), {"s": schema})}
            cols = {r[0] for r in c.execute(text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema=:s AND table_name='budgets'"),
                {"s": schema})}
        assert tables == {"budgets"}  # create_all rolled back
        assert "tenant_id" not in cols  # first pass rolled back
        make_session_factory(_schema_url(schema)).kw["bind"].dispose()
    finally:
        with engine.begin() as c:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()


def test_pg_rate_limit_atomic_across_workers(pg, monkeypatch):
    """v0.9: concurrent hits from independent engines/sessions share
    one DB bucket — distinct counts 1..N, no bypass; endpoint 429."""
    from fastapi.testclient import TestClient
    import app.main as main
    from app import ratelimit
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", "1000")
    trackers = [pg() for _ in range(4)]
    fns = [lambda t=t: [ratelimit.hit(t.session_factory, "auth_fail",
                                      "198.51.100.7")[0] for _ in range(5)]
           for t in trackers]
    results, errors = run_concurrent(fns)
    assert not any(errors), errors
    assert sorted(c for batch in results for c in batch) == list(range(1, 21))
    # Endpoint behaviour on PostgreSQL: limit 2 -> third failure 429.
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": hashlib.sha256(b"ops-key").hexdigest()}]))
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", "2")
    main.tracker = pg()
    c = TestClient(main.app)
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/models", headers={"X-API-Key": "wrong"}).status_code == 401
    r = c.get("/models", headers={"X-API-Key": "wrong"})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1
    assert c.get("/models", headers={"X-API-Key": "ops-key"}).status_code == 200


def test_pg_rate_limit_cleanup_scope_aware(pg, monkeypatch):
    """Cleanup in one scope never deletes another scope's active
    bucket, in both window directions, on PostgreSQL."""
    from app import ratelimit
    factory = pg().session_factory
    now = 3600 * 1000 + 1800
    def buckets():
        with factory() as s:
            return {(r[0], r[1]): r[2] for r in s.execute(text(
                "SELECT scope, window_start, hits FROM rate_limit_buckets"))}
    def windows(auth_win, admin_win):
        monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_MAX", "1000")
        monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_AUTH_FAIL_WINDOW_SECONDS", str(auth_win))
        monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_MAX", "1000")
        monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WINDOW_SECONDS", str(admin_win))
    windows(3600, 60)  # Case A
    ratelimit.hit(factory, "auth_fail", "198.51.100.7", now=now)
    ratelimit.hit(factory, "auth_fail", "198.51.100.7", now=now)
    ratelimit.hit(factory, "admin_key_ops", "ops", now=now)
    assert buckets()[("auth_fail", 3600 * 1000)] == 2
    windows(60, 3600)  # Case B, fresh subject
    ratelimit.hit(factory, "admin_key_ops", "ops2", now=now)
    ratelimit.hit(factory, "admin_key_ops", "ops2", now=now)
    ratelimit.hit(factory, "auth_fail", "198.51.100.8", now=now)
    assert buckets()[("admin_key_ops", 3600 * 1000)] == 2


def test_pg_audit_metadata_allowlist(pg):
    """Secret under a harmless audit field name is rejected on
    PostgreSQL too; legitimate lifecycle metadata still records."""
    from sqlalchemy import select as sa_select
    from app import apikeys
    from app.store import ApiKey
    factory = pg().session_factory
    k = apikeys.create_api_key(factory, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["production"], created_by="ops")
    with factory() as s:
        row = s.scalar(sa_select(ApiKey))
        for event_type, detail in (
                ("auth_failed", {"reason": k["api_key"]}),
                ("created", {"note": k["api_key"]}),
                ("rotated", {"rotated_to": {"x": k["api_key"]}})):
            with pytest.raises(ValueError):
                apikeys._audit(s, event_type, row, "ops", detail)
        s.rollback()
    # Exact key-id format + safe identity formats on PostgreSQL too.
    for bad in ("secretvalue", "password123"):
        with pytest.raises(ValueError):
            apikeys._validate_detail("rotated", {"rotated_to": bad})
    with pytest.raises(ValueError):
        apikeys.create_api_key(
            factory, tenant_id="acme",
            principal_id="Authorization: Basic dXNlcjpwYXNz",
            role="user", projects=["production"], created_by="ops")
    # Token-shaped identity (raw URL-safe secret shape) rejected too.
    import base64 as _b64
    token = _b64.urlsafe_b64encode(
        hashlib.sha256(b"fake").digest()).decode().rstrip("=")
    for kwargs in ({"principal_id": token}, {"tenant_id": "sk-" + token},
                   {"projects": [token]}, {"created_by": token}):
        args = {"tenant_id": "acme", "principal_id": "bob",
                "role": "user", "projects": ["production"],
                "created_by": "ops"}
        args.update(kwargs)
        with pytest.raises(ValueError):
            apikeys.create_api_key(factory, **args)
    rot = apikeys.rotate_api_key(factory, k["key_id"], created_by="ops")
    events = apikeys.list_audit_events(factory)
    assert k["api_key"] not in json.dumps(events)
    assert rot["api_key"] not in json.dumps(events)
    assert "Authorization: Basic" not in json.dumps(events)
    assert token not in json.dumps(events)
    assert {"rotated_to": rot["key_id"]} in [e["detail"] for e in events]


def test_pg_historical_key_metadata_withheld(pg):
    """_meta withholds token-shaped historical identities on PG too."""
    import base64 as _b64
    from sqlalchemy import select as sa_select
    from app import apikeys
    from app.store import ApiKey
    factory = pg().session_factory
    token = _b64.urlsafe_b64encode(
        hashlib.sha256(b"fake").digest()).decode().rstrip("=")
    k = apikeys.create_api_key(factory, tenant_id="acme",
                               principal_id="alice", role="user",
                               projects=["production"], created_by="ops")
    with factory() as s:
        row = s.scalar(sa_select(ApiKey))
        row.tenant_id, row.principal_id = token, "sk-" + token
        row.projects = json.dumps(["production", token])
        row.created_by = token
        s.commit()
    meta = apikeys.list_api_keys(factory)[0]
    assert token not in json.dumps(meta)
    assert meta["projects"] == ["production", "[withheld]"]
    revoked = apikeys.revoke_api_key(factory, k["key_id"])
    assert token not in json.dumps(revoked)
    # Nonconforming historical key_id (not 16 lowercase hex) withheld
    # from metadata and audit reads on PG too; valid id unchanged.
    assert meta["key_id"] == k["key_id"]
    fake = token[:32]
    with factory() as s:
        row = s.scalar(sa_select(ApiKey))
        row.key_id = fake
        s.commit()
    meta = apikeys.list_api_keys(factory)[0]
    assert meta["key_id"] == "[withheld]"
    assert fake not in json.dumps(meta)
    assert fake not in json.dumps(apikeys.list_audit_events(factory))


def test_pg_sdk_provider_failure_lifecycle(pg):
    """SDK failure lifecycle on real PostgreSQL, persisted-state checks.

    Ambiguous failures (generic HTTP statuses incl. 400/401/403/404/
    422/429/408/409/5xx, timeout, reset) retain the hold as
    reconciliation_required; only ProviderRejectedError / trusted
    not_billed=True releases; settlement failure retains; a retained
    hold then settles exactly once. State is read back through fresh
    engines/sessions, not the SDK's own tracker."""
    from app.sdk import (ProviderOutcomeUnknownError, ProviderRejectedError,
                         TrackedClient, UsageUnknownError)

    class StatusError(RuntimeError):
        def __init__(self, code):
            super().__init__(f"HTTP {code}")
            self.status_code = code

    pg().set_budget("project", "p", "10", hard_limit=True)

    def client(tracker=None):
        return TrackedClient(tracker or pg(), "openai", "gpt-4o-mini",
                             project_id="p", user_id="u")

    def rows(sql, **params):
        engine = create_engine(URL)  # independent engine/session
        try:
            with engine.connect() as c:
                return c.execute(text(sql), params).all()
        finally:
            engine.dispose()

    def status_of(rid):
        return rows("SELECT status FROM budget_reservations WHERE id=:i",
                    i=rid)[0][0]

    def reserved():
        checks = pg().check_budget("p", "u")["checks"]
        return sum(Decimal(c["reserved_usd"]) for c in checks)

    def usage_count():
        return rows("SELECT count(*) FROM usage_logs")[0][0]

    # Positive control: successful call settles, hold freed, one log.
    resp = {"usage": {"prompt_tokens": 100, "completion_tokens": 10}}
    assert client().call(lambda: resp, prompt="hi") is resp
    assert reserved() == 0 and usage_count() == 1

    # Ambiguous: every generic status + timeout/reset retains the hold.
    ambiguous = [StatusError(c) for c in
                 (400, 401, 403, 404, 422, 429, 408, 409, 500, 503)]
    ambiguous += [TimeoutError("read timed out"),
                  ConnectionResetError("reset by peer")]
    retained = []
    for exc in ambiguous:
        before = reserved()
        with pytest.raises(ProviderOutcomeUnknownError) as err:
            client().call(lambda e=exc: (_ for _ in ()).throw(e),
                          prompt="hello", expected_output_tokens=1000)
        rid = err.value.reservation_id
        assert err.value.original is exc
        assert status_of(rid) == "reconciliation_required"
        assert reserved() > before  # budget hold still counts
        with pytest.raises(ValueError):  # not releasable as if free
            pg().release_reservation(rid)
        retained.append(rid)
    assert usage_count() == 1  # no phantom usage from failures

    # Recovery: settle one retained hold; re-settle is idempotent
    # (same log, no duplicate usage / double settlement).
    log = pg().settle_reservation(retained[0], "openai", "gpt-4o-mini",
                                  100, 10)
    assert status_of(retained[0]) == "settled" and usage_count() == 2
    again = pg().settle_reservation(retained[0], "openai", "gpt-4o-mini",
                                    100, 10)
    assert again["id"] == log["id"] and usage_count() == 2
    # Another retained hold releases only via confirmed-not-billed.
    out = pg().reconcile_reservation(
        retained[1], "release_confirmed_not_billed",
        confirm_not_billed=True, reason="provider confirmed no charge")
    assert out["status"] == "released"
    assert status_of(retained[1]) == "released"

    # Confirmed rejections release: ProviderRejectedError and the
    # trusted not_billed=True marker. Hold removed, no usage logged.
    not_billed = RuntimeError("rejected by provider")
    not_billed.not_billed = True
    for exc in (ProviderRejectedError("invalid request"), not_billed):
        before = reserved()
        with pytest.raises(type(exc)):
            client().call(lambda e=exc: (_ for _ in ()).throw(e),
                          prompt="hello", expected_output_tokens=1000)
        assert reserved() == before and usage_count() == 2
        latest = rows("SELECT status FROM budget_reservations "
                      "ORDER BY id DESC LIMIT 1")[0][0]
        assert latest == "released"

    # Settlement failure after provider success: hold retained, then
    # recoverable exactly once through a fresh tracker.
    tracker = pg()
    real_settle = tracker.settle_reservation
    tracker.settle_reservation = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("db write failed"))
    before = reserved()
    with pytest.raises(UsageUnknownError) as err:
        client(tracker).call(lambda: resp, prompt="hi")
    rid = err.value.reservation_id
    assert status_of(rid) == "reconciliation_required"
    assert reserved() > before and usage_count() == 2
    tracker.settle_reservation = real_settle
    log = pg().settle_reservation(rid, "openai", "gpt-4o-mini", 100, 10)
    assert status_of(rid) == "settled" and usage_count() == 3
    again = pg().settle_reservation(rid, "openai", "gpt-4o-mini", 100, 10)
    assert again["id"] == log["id"] and usage_count() == 3


def test_pg_reconciliation_metadata_migration_and_lifecycle(pg):
    """v0.9.2 on real PostgreSQL: predecessor table without the
    metadata columns migrates (columns + CHECKs + NOT NULL attempt
    count, historical rows preserved with unknown cause), then the
    mark/repeat/settle lifecycle persists bounded codes only."""
    engine = create_engine(URL)
    with engine.begin() as c:
        c.execute(text("DROP TABLE budget_reservations CASCADE"))
        c.execute(text("""
            CREATE TABLE budget_reservations (
              id SERIAL PRIMARY KEY, tenant_id VARCHAR(100) NOT NULL,
              project_id VARCHAR(100), user_id VARCHAR(100),
              amount_usd NUMERIC(18,8), status VARCHAR(30),
              provider VARCHAR(50), model VARCHAR(100),
              pricing_version INTEGER, usage_log_id INTEGER,
              created_at TIMESTAMPTZ DEFAULT now(),
              settled_at TIMESTAMPTZ)"""))
        c.execute(text("""
            INSERT INTO budget_reservations
              (tenant_id, project_id, user_id, amount_usd, status,
               provider, model, pricing_version)
            VALUES ('default','p','u',0.01,'reconciliation_required',
                    'openai','gpt-4o-mini',1),
                   ('default','p','u',0.01,'reserved',
                    'openai','gpt-4o-mini',1)"""))
    engine.dispose()
    make_session_factory(URL).kw["bind"].dispose()  # migration

    def rows(sql, **params):
        eng = create_engine(URL)
        try:
            with eng.connect() as c:
                return c.execute(text(sql), params).all()
        finally:
            eng.dispose()

    cols = {r[0]: r[1] for r in rows(
        "SELECT column_name, is_nullable FROM information_schema.columns "
        "WHERE table_name='budget_reservations'")}
    assert cols["reconciliation_required_at"] == "YES"
    assert cols["reconciliation_reason_code"] == "YES"
    assert cols["reconciliation_attempt_count"] == "NO"
    checks = {r[0] for r in rows(
        "SELECT conname FROM pg_constraint WHERE contype='c' "
        "AND conrelid='budget_reservations'::regclass")}
    assert {"ck_budget_reservations_reconciliation_reason",
            "ck_budget_reservations_reconciliation_attempts",
            "ck_budget_reservations_reconciliation_metadata"} <= checks
    hist = rows("SELECT status, reconciliation_required_at,"
                " reconciliation_reason_code,"
                " reconciliation_attempt_count FROM budget_reservations"
                " ORDER BY id")
    assert hist[0][0] == "reconciliation_required"
    assert hist[0][1] is None and hist[0][2] is None and hist[0][3] == 0
    # DB itself rejects an unbounded code.
    eng = create_engine(URL)
    with pytest.raises(Exception) as exc:
        with eng.begin() as c:
            c.execute(text(
                "INSERT INTO budget_reservations (tenant_id, project_id,"
                " user_id, amount_usd, status,"
                " reconciliation_required_at,"
                " reconciliation_reason_code,"
                " reconciliation_attempt_count) VALUES ('default','p','u',"
                " 0.01,'reconciliation_required',now(),'made_up',1)"))
    assert "ck_budget_reservations_reconciliation_reason" in str(exc.value)
    eng.dispose()

    t = pg()
    rid = rows("SELECT id FROM budget_reservations ORDER BY id")[1][0]
    with pytest.raises(ValueError):
        t.mark_reconciliation_required(rid, reason_code="made_up")
    first = pg().mark_reconciliation_required(
        rid, reason_code="provider_timeout")
    assert first["reconciliation_attempt_count"] == 1
    second = pg().mark_reconciliation_required(
        rid, reason="raw secret text never stored")
    assert second["reconciliation_required_at"] == \
        first["reconciliation_required_at"]
    assert second["reconciliation_reason_code"] == \
        "unknown_provider_outcome"
    assert second["reconciliation_attempt_count"] == 2
    persisted = rows(
        "SELECT status, reconciliation_reason_code,"
        " reconciliation_attempt_count FROM budget_reservations"
        " WHERE id=:i", i=rid)[0]
    assert tuple(persisted) == ("reconciliation_required",
                                "unknown_provider_outcome", 2)
    log = pg().settle_reservation(rid, "openai", "gpt-4o-mini", 100, 10)
    assert log["reservation"]["reconciliation_reason_code"] == \
        "unknown_provider_outcome"
    assert log["reservation"]["reconciliation_attempt_count"] == 2
    assert rows("SELECT status FROM budget_reservations WHERE id=:i",
                i=rid)[0][0] == "settled"


def test_pg_rate_limit_expanded_scopes(pg, monkeypatch):
    """v0.9.3: new scopes share one DB bucket across workers on
    PostgreSQL; per-tenant subjects stay independent; endpoint 429."""
    from fastapi.testclient import TestClient
    import app.main as main
    from app import ratelimit
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_USAGE_INGEST_MAX", "1000")
    trackers = [pg() for _ in range(4)]
    fns = [lambda t=t: [ratelimit.hit(t.session_factory, "usage_ingest",
                                      "acme|alice")[0] for _ in range(5)]
           for t in trackers]
    results, errors = run_concurrent(fns)
    assert not any(errors), errors
    assert sorted(c for batch in results for c in batch) == list(range(1, 21))
    # Another tenant's subject is a separate bucket.
    assert ratelimit.hit(trackers[0].session_factory, "usage_ingest",
                         "globex|bob")[0] == 1
    for v in ("LLM_COST_TRACKER_API_KEY", "LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id": "ops", "role": "admin", "projects": ["*"],
         "key_sha256": hashlib.sha256(b"ops-key").hexdigest()}]))
    monkeypatch.setenv("LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WRITE_MAX", "2")
    monkeypatch.setenv(
        "LLM_COST_TRACKER_RATE_LIMIT_ADMIN_WRITE_WINDOW_SECONDS", "60")
    main.tracker = pg()
    c = TestClient(main.app)
    body = {"provider": "openai", "model": "gpt-4o",
            "input_per_1m": "2.50", "output_per_1m": "10.00"}
    hdr = {"X-API-Key": "ops-key"}
    assert c.post("/pricing", json=body, headers=hdr).status_code == 201
    assert c.post("/pricing", json=body, headers=hdr).status_code == 201
    r = c.post("/pricing", json=body, headers=hdr)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) >= 1


def test_pg_admin_key_expiry_cap_and_emergency_revoke(pg):
    """v0.9.4 on PostgreSQL: admin expiry default/cap, rotation of a
    legacy no-expiry admin comes under the cap without escalation,
    emergency revoke kills all DB admins (user untouched), recovery
    mints a fresh capped admin."""
    from sqlalchemy import select, update
    from app import apikeys
    from app.store import ApiKey
    sessions = pg().session_factory
    a = apikeys.create_api_key(sessions, "*", "root2", "admin")
    exp = datetime.fromisoformat(a["expires_at"])
    assert timedelta(days=29) < exp - datetime.now(timezone.utc) \
        <= timedelta(days=30)
    with pytest.raises(ValueError):
        apikeys.create_api_key(
            sessions, "*", "root3", "admin",
            expires_at=datetime.now(timezone.utc) + timedelta(days=365))
    with sessions() as s:  # legacy pre-cap admin
        s.execute(update(ApiKey).where(ApiKey.key_id == a["key_id"])
                  .values(expires_at=None)); s.commit()
    rot = apikeys.rotate_api_key(sessions, a["key_id"])
    assert rot["role"] == "admin" and rot["expires_at"] is not None
    u = apikeys.create_api_key(sessions, "acme", "alice", "user", ["p1"])
    out = apikeys.emergency_revoke_admin_keys(sessions, actor_id="ops")
    assert out["revoked_admin_keys"] == 1
    assert apikeys.principal_for_db_key(sessions, rot["api_key"]) is False
    assert apikeys.principal_for_db_key(sessions, u["api_key"]) is not False
    fresh = apikeys.create_api_key(sessions, "*", "recovered", "admin")
    assert fresh["expires_at"] is not None
    assert apikeys.emergency_revoke_admin_keys(sessions)["revoked_admin_keys"] == 1


def test_pg_audit_hash_chain_concurrent_and_tamper(pg):
    """v0.9.5 on PostgreSQL: concurrent key creation from independent
    engines serialises on the chain head row (no fork, no reused
    sequence), verification passes, direct-SQL tampering and
    truncation are detected, and a pre-chain predecessor table is
    backfilled by migration then continues the chain."""
    from app import apikeys
    # Predecessor: drop chain tables, recreate pre-v0.9.5 audit shape.
    engine = create_engine(URL)
    with engine.begin() as c:
        c.execute(text("DROP TABLE api_key_audit_chain_head"))
        c.execute(text("DROP TABLE api_key_audit_events"))
        c.execute(text(
            "CREATE TABLE api_key_audit_events ("
            "id SERIAL PRIMARY KEY, event_type VARCHAR(30), "
            "key_id VARCHAR(32), tenant_id VARCHAR(100), "
            "principal_id VARCHAR(100), role VARCHAR(10), "
            "actor_id VARCHAR(100), detail TEXT, "
            "created_at TIMESTAMPTZ)"))
        c.execute(text(
            "INSERT INTO api_key_audit_events (event_type,key_id,"
            "tenant_id,principal_id,role,actor_id,detail,created_at) "
            "VALUES ('created','abc123','acme','alice','user','ops',"
            "'{}','2027-01-01T00:00:00Z')"))
    engine.dispose()
    sessions = make_session_factory(URL)  # migration backfills chain
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] and out["events"] == 1

    factories = [make_session_factory(URL) for _ in range(8)]
    results, errors = run_concurrent([
        (lambda f=f, i=i: apikeys.create_api_key(
            f, "acme", f"user{i}", "user", ["p1"], created_by="ops"))
        for i, f in enumerate(factories)])
    assert not [e for e in errors if e], errors
    for f in factories:  # return pooled connections before continuing
        f.kw["bind"].dispose()
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] and out["events"] == 9
    seqs = sorted(e["sequence"]
                  for e in apikeys.list_audit_events(sessions, limit=500))
    assert seqs == list(range(1, 10))  # no fork / reuse under concurrency

    with sessions() as s:  # privileged-operator tamper
        s.execute(text("UPDATE api_key_audit_events "
                       "SET actor_id='mallory' WHERE sequence=5"))
        s.commit()
    assert apikeys.verify_audit_chain(sessions)["valid"] is False
    with sessions() as s:  # restore, then truncate the tip
        s.execute(text("UPDATE api_key_audit_events "
                       "SET actor_id='ops' WHERE sequence=5"))
        s.execute(text("DELETE FROM api_key_audit_events "
                       "WHERE sequence=9"))
        s.commit()
    out = apikeys.verify_audit_chain(sessions)
    assert out["valid"] is False and "head" in out["error"]
    sessions.kw["bind"].dispose()


def test_pg_live_owner_role_membership_rejected():
    """Live proof (not a simulated row): a login that is merely a
    MEMBER of the database-owner role — not the owner itself — can
    SET ROLE to the owner, so the guard must reject it before DROP.

    The least-privilege test role cannot create roles/databases, so
    provisioning uses PG_TEST_BOOTSTRAP_URL (CI: the disposable
    service container's bootstrap superuser, same endpoint and
    database as TEST_DATABASE_URL — enforced below). It is used
    only to create/drop the fixed *_test roles/database here. Those
    fixed names (lct_owner_role_test, lct_owner_member_test,
    llm_cost_tracker_owner_test) are reserved for this test: setup
    drops them unconditionally, so only ever point the bootstrap URL
    at a disposable instance.
    """
    from urllib.parse import quote, urlparse, urlunparse

    from pg_test_safety import UnsafeTestDatabaseError

    bootstrap = os.getenv("PG_TEST_BOOTSTRAP_URL", "")
    if not bootstrap:
        if os.getenv("POSTGRES_TESTS_REQUIRED") == "1":
            raise AssertionError(
                "POSTGRES_TESTS_REQUIRED=1 but PG_TEST_BOOTSTRAP_URL "
                "is not set; the live owner-membership test must not "
                "silently skip in CI")
        pytest.skip("PG_TEST_BOOTSTRAP_URL not set")

    # Tie the bootstrap connection to the already-validated
    # disposable target: same host/socket, port and database.
    expected_db = validate_test_database_url(URL)
    test_p, boot_p = urlparse(URL), urlparse(bootstrap)
    assert boot_p.scheme in ("postgresql", "postgresql+psycopg")
    assert (boot_p.hostname or "") == (test_p.hostname or "")
    assert boot_p.port == test_p.port
    assert boot_p.query == test_p.query
    assert boot_p.path.lstrip("/") == expected_db

    owner, member = "lct_owner_role_test", "lct_owner_member_test"
    member_db = "llm_cost_tracker_owner_test"
    member_pw = "ci-owner-member-only"  # CI/test-only dummy

    def with_target(url, user=None, password=None, db=None):
        p = urlparse(url)
        host = p.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        netloc = host + (f":{p.port}" if p.port else "")
        if user:
            netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{netloc}"
        elif p.username:  # keep bootstrap/socket userinfo as given
            netloc = f"{quote(p.username, safe='')}:{quote(p.password or '', safe='')}@{netloc}"
        return urlunparse(("postgresql+psycopg", netloc,
                           "/" + (db or p.path.lstrip("/")),
                           "", p.query, ""))

    boot = create_engine(with_target(bootstrap),
                         isolation_level="AUTOCOMMIT")
    body_error = None
    try:
        with boot.connect() as c:
            for stmt in (
                    f'DROP DATABASE IF EXISTS "{member_db}" WITH (FORCE)',
                    f'DROP ROLE IF EXISTS "{member}"',
                    f'DROP ROLE IF EXISTS "{owner}"',
                    f'CREATE ROLE "{owner}" NOLOGIN',
                    f'CREATE ROLE "{member}" LOGIN PASSWORD '
                    f"'{member_pw}' NOSUPERUSER NOCREATEDB NOCREATEROLE "
                    "NOREPLICATION NOBYPASSRLS",
                    f'GRANT "{owner}" TO "{member}"',
                    f'CREATE DATABASE "{member_db}" OWNER "{owner}"',
                    f'GRANT CONNECT ON DATABASE "{member_db}" '
                    f'TO "{member}"'):
                c.execute(text(stmt))

        member_url = with_target(URL, member, member_pw, member_db)
        # Prove the semantics on the live server: member, not owner,
        # yet SET ROLE to the owner succeeds and can create objects.
        eng = create_engine(member_url)
        try:
            with eng.begin() as c:
                row = c.execute(text(
                    "SELECT current_user, "
                    "(SELECT rolname FROM pg_roles WHERE oid = "
                    " (SELECT datdba FROM pg_database "
                    "  WHERE datname = current_database())), "
                    "pg_has_role(current_user, "
                    " (SELECT datdba FROM pg_database "
                    "  WHERE datname = current_database()), 'MEMBER')"
                )).fetchone()
                assert row == (member, owner, True), row
                c.execute(text(f'SET ROLE "{owner}"'))
                c.execute(text(
                    "CREATE TABLE public.owner_membership_probe "
                    "(id INTEGER)"))
                c.execute(text(
                    "INSERT INTO public.owner_membership_probe "
                    "VALUES (1)"))
                c.execute(text("RESET ROLE"))
        finally:
            eng.dispose()

        # Positive control: the ordinary least-privilege role passes.
        verified_engine(URL, create_engine).dispose()
        # The member login is rejected before any DROP...
        with pytest.raises(UnsafeTestDatabaseError,
                           match="member of owner role"):
            verified_engine(member_url, create_engine)
        # ...and the probe table the member created as owner survives.
        probe = create_engine(with_target(bootstrap, db=member_db))
        try:
            with probe.connect() as c:
                assert c.execute(text(
                    "SELECT count(*) FROM "
                    "public.owner_membership_probe")).scalar() == 1
        finally:
            probe.dispose()
    except BaseException as exc:
        body_error = exc
        raise
    finally:
        # Best-effort cleanup: every DROP is attempted even if an
        # earlier one fails (e.g. the database drop failing must not
        # strand the roles), and the bootstrap engine is disposed
        # even if connecting for cleanup fails. Cleanup failures are
        # surfaced, but never mask the primary test failure.
        best_effort_cleanup(
            boot,
            (f'DROP DATABASE IF EXISTS "{member_db}" WITH (FORCE)',
             f'DROP ROLE IF EXISTS "{member}"',
             f'DROP ROLE IF EXISTS "{owner}"'),
            body_error=body_error,
            label="owner-membership test cleanup")


def test_pg_cleanup_failed_drop_does_not_poison_later_drops():
    """Live proof: a failed cleanup DROP must not abort later DROPs.

    On PostgreSQL a failed statement poisons its transaction; if
    cleanup reused that connection, the probe-table DROPs below
    would fail with "current transaction is aborted" and the tables
    would survive. best_effort_cleanup uses a fresh
    connection/transaction per statement, so they must be gone.
    Runs as the least-privilege test role on the disposable test
    database (verified_engine guard first); probe tables only.
    """
    setup = verified_engine(URL, create_engine)
    try:
        with setup.begin() as c:
            c.execute(text("DROP TABLE IF EXISTS "
                           "public.cleanup_probe_a"))
            c.execute(text("DROP TABLE IF EXISTS "
                           "public.cleanup_probe_b"))
            c.execute(text("CREATE TABLE public.cleanup_probe_a "
                           "(id INTEGER)"))
            c.execute(text("CREATE TABLE public.cleanup_probe_b "
                           "(id INTEGER)"))
    finally:
        setup.dispose()

    # Default isolation (not AUTOCOMMIT): the poisoning case.
    engine = verified_engine(URL, create_engine)
    with pytest.raises(AssertionError) as ei:
        best_effort_cleanup(
            engine,
            # No IF EXISTS: genuinely fails on the live server.
            ("DROP TABLE public.cleanup_probe_missing",
             "DROP TABLE public.cleanup_probe_a",
             "DROP TABLE public.cleanup_probe_b"),
            label="cleanup poisoning probe")
    assert "cleanup_probe_missing" in str(ei.value)
    assert "transaction is aborted" not in str(ei.value)

    check = verified_engine(URL, create_engine)
    try:
        with check.connect() as c:
            remaining = c.execute(text(
                "SELECT count(*) FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_name IN "
                "('cleanup_probe_a', 'cleanup_probe_b')")).scalar()
        assert remaining == 0, "later cleanup DROPs were poisoned"
    finally:
        check.dispose()
