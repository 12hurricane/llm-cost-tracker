"""v0.5 true tenant isolation: same project_id/user_id in two tenants
must never mix. Admin stays global."""
import hashlib, json, sqlite3
import pytest
from fastapi.testclient import TestClient
import app.main as main
from app.service import BudgetExceededError, CostTracker
from app.store import make_session_factory

def h(k): return hashlib.sha256(k.encode()).hexdigest()
# Both tenants deliberately reuse project "production" AND user ids are
# distinct principals; alice/bob each pinned to their tenant.
ALICE={"X-API-Key":"alice-key"}; BOB={"X-API-Key":"bob-key"}; ADMIN={"X-API-Key":"ops-key"}

def client(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id":"alice","role":"user","tenant_id":"acme","projects":["production"],"key_sha256":h("alice-key")},
        {"id":"bob","role":"user","tenant_id":"globex","projects":["production"],"key_sha256":h("bob-key")},
        {"id":"ops","role":"admin","projects":["*"],"key_sha256":h("ops-key")}]))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    return TestClient(main.app)

def usage(uid, tokens=1000):
    return {"provider":"groq","model":"llama-3.1-8b-instant","input_tokens":tokens,
            "output_tokens":0,"project_id":"production","user_id":uid}

def test_same_project_id_isolated_by_tenant(monkeypatch):
    c=client(monkeypatch)
    a=c.post("/usage",json=usage("alice",1000),headers=ALICE); assert a.status_code==201
    b=c.post("/usage",json=usage("bob",2000),headers=BOB); assert b.status_code==201
    assert a.json()["tenant_id"]=="acme" and b.json()["tenant_id"]=="globex"
    # Spending for the SAME project_id shows only own tenant's rows.
    sa=c.get("/spending/project/production",headers=ALICE).json()
    sb=c.get("/spending/project/production",headers=BOB).json()
    assert (sa["requests"],sa["input_tokens"],sa["tenant_id"])==(1,1000,"acme")
    assert (sb["requests"],sb["input_tokens"],sb["tenant_id"])==(1,2000,"globex")
    assert [r["tenant_id"] for r in c.get("/usage",headers=ALICE).json()]==["acme"]
    # Explicitly asking for the other tenant: 403, not data.
    assert c.get("/spending/project/production",params={"tenant_id":"globex"},headers=ALICE).status_code==403
    assert c.get("/usage",params={"tenant_id":"globex"},headers=ALICE).status_code==403
    bad=usage("alice"); bad["tenant_id"]="globex"
    assert c.post("/usage",json=bad,headers=ALICE).status_code==403
    # Admin global: all tenants, or one tenant on request.
    assert c.get("/spending/project/production",headers=ADMIN).json()["requests"]==2
    assert c.get("/spending/project/production",params={"tenant_id":"acme"},headers=ADMIN).json()["requests"]==1
    assert len(c.get("/usage",headers=ADMIN).json())==2

def test_budgets_and_alerts_isolated_by_tenant(monkeypatch):
    c=client(monkeypatch)
    # Admin creates a hard budget for acme/production only.
    r=c.post("/budgets",json={"tenant_id":"acme","scope":"project","scope_id":"production",
                              "limit_usd":"0.00001","hard_limit":True},headers=ADMIN)
    assert r.status_code==201 and r.json()["tenant_id"]=="acme"
    assert len(c.get("/budgets",headers=ALICE).json())==1
    assert c.get("/budgets",headers=BOB).json()==[]          # same project, other tenant
    assert len(c.get("/budgets",headers=ADMIN).json())==1
    chk_a=c.get("/budgets/check",params={"project_id":"production","user_id":"alice"},headers=ALICE).json()
    chk_b=c.get("/budgets/check",params={"project_id":"production","user_id":"bob"},headers=BOB).json()
    assert len(chk_a["checks"])==1 and chk_b["checks"]==[] and chk_b["allowed"] is True
    # Usage in globex must not trigger acme budget alerts / spend.
    assert c.post("/usage",json=usage("bob",100000),headers=BOB).json()["alerts_triggered"]==[]
    chk_a2=c.get("/budgets/check",params={"project_id":"production","user_id":"alice"},headers=ALICE).json()
    from decimal import Decimal; assert Decimal(chk_a2["checks"][0]["spent_usd"])==0

def test_service_reservations_and_idempotency_per_tenant():
    t=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    t.set_budget("project","production","0.10",hard_limit=True,tenant_id="acme")
    r=t.reserve_budget("production","alice","0.09",tenant_id="acme")
    assert r["tenant_id"]=="acme"
    with pytest.raises(BudgetExceededError):
        t.reserve_budget("production","alice","0.02",tenant_id="acme")
    # Same project in another tenant: acme's budget/hold do not apply.
    r2=t.reserve_budget("production","bob","0.09",tenant_id="globex")
    assert t.check_budget("production","bob",tenant_id="globex")["checks"]==[]
    # Settlement lands in the reservation's tenant.
    log=t.settle_reservation(r2["id"],"groq","llama-3.1-8b-instant",1000,0)
    assert log["tenant_id"]=="globex"
    assert t.spending("project","production",tenant_id="acme")["requests"]==0
    assert t.spending("project","production",tenant_id="globex")["requests"]==1
    assert t.spending("project","production",tenant_id=None)["requests"]==1
    # Same idempotency key + project + user, different tenants: no collision.
    kw=dict(project_id="production",user_id="u",idempotency_key="req-1")
    a=t.log_usage("groq","llama-3.1-8b-instant",100,0,tenant_id="acme",**kw)
    b=t.log_usage("groq","llama-3.1-8b-instant",100,0,tenant_id="globex",**kw)
    assert a["id"]!=b["id"]
    assert t.log_usage("groq","llama-3.1-8b-instant",100,0,tenant_id="acme",**kw)["id"]==a["id"]

def test_wildcard_tenant_user_rejected(monkeypatch):
    for v in ("LLM_COST_TRACKER_API_KEY","LLM_COST_TRACKER_ADMIN_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_PRINCIPALS_JSON", json.dumps([
        {"id":"alice","role":"user","tenant_id":"*","projects":["production"],"key_sha256":h("alice-key")}]))
    main.tracker=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    c=TestClient(main.app)
    assert c.get("/usage",headers=ALICE).status_code==503
    assert c.get("/ready").status_code==503

def test_migration_backfills_default_tenant(tmp_path):
    """Pre-v0.5 DB (no tenant_id anywhere) upgrades in place: rows land
    in 'default', data preserved, rerun safe."""
    db=tmp_path/"old.db"
    con=sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE usage_logs (id INTEGER PRIMARY KEY, provider VARCHAR(50), model VARCHAR(100),
      project_id VARCHAR(100), user_id VARCHAR(100), input_tokens INTEGER, output_tokens INTEGER,
      cached_input_tokens INTEGER, actual_cost NUMERIC(18,8), estimated_input_tokens INTEGER,
      estimated_cost NUMERIC(18,8), pricing_version INTEGER, reservation_id INTEGER,
      idempotency_key VARCHAR(200), created_at DATETIME);
    CREATE UNIQUE INDEX uq_usage_logs_scoped_idempotency
      ON usage_logs (project_id, user_id, idempotency_key);
    INSERT INTO usage_logs VALUES (1,'groq','llama-3.1-8b-instant','production','u',100,0,0,
      0.00000500,NULL,NULL,1,NULL,'req-1','2027-01-01 00:00:00');
    CREATE TABLE budgets (id INTEGER PRIMARY KEY, scope VARCHAR(20), scope_id VARCHAR(100),
      period VARCHAR(20), limit_usd NUMERIC(18,8), hard_limit BOOLEAN);
    INSERT INTO budgets VALUES (1,'project','production','monthly',1.0,0);
    CREATE TABLE budget_reservations (id INTEGER PRIMARY KEY, project_id VARCHAR(100),
      user_id VARCHAR(100), amount_usd NUMERIC(18,8), status VARCHAR(30), provider VARCHAR(50),
      model VARCHAR(100), pricing_version INTEGER, usage_log_id INTEGER,
      created_at DATETIME, settled_at DATETIME);
    CREATE TABLE alerts (id INTEGER PRIMARY KEY, budget_id INTEGER, period_start DATE,
      threshold_pct INTEGER, spent_usd NUMERIC(18,8), created_at DATETIME);
    """); con.commit(); con.close()
    url=f"sqlite:///{db}"
    t=CostTracker(session_factory=make_session_factory(url))
    rows=t.list_usage(tenant_id="default")
    assert len(rows)==1 and rows[0]["tenant_id"]=="default"
    assert t.list_budgets(tenant_id="default")[0]["tenant_id"]=="default"
    assert t.list_usage(tenant_id="acme")==[]
    # Same key now reusable in another tenant; migration rerun is safe.
    t.log_usage("groq","llama-3.1-8b-instant",100,0,project_id="production",
                user_id="u",idempotency_key="req-1",tenant_id="acme")
    t2=CostTracker(session_factory=make_session_factory(url))
    assert t2.spending("project","production",tenant_id=None)["requests"]==2

# ---- v0.5.1 hardening ---------------------------------------------------
def test_budget_uniqueness_upsert_and_tenant_scope():
    t=CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))
    a=t.set_budget("project","production","1.00",tenant_id="acme")
    b=t.set_budget("project","production","2.00",hard_limit=True,tenant_id="acme")
    assert a["id"]==b["id"] and float(b["limit_usd"])==2.0 and b["hard_limit"]
    assert len(t.list_budgets(tenant_id="acme"))==1  # updated, not duplicated
    # Same scope in another tenant / another period: distinct budgets.
    t.set_budget("project","production","3.00",tenant_id="globex")
    t.set_budget("project","production","4.00",period="daily",tenant_id="acme")
    assert len(t.list_budgets(tenant_id=None))==3

def test_v051_migration_not_null_dedupe_budgets_and_indexes(tmp_path):
    """v0.5-shaped DB: nullable tenant_id (with NULLs), duplicate
    budgets, redundant plain unique indexes beside constraints."""
    db=tmp_path/"v05.db"; con=sqlite3.connect(db)
    con.executescript("""
    CREATE TABLE usage_logs (id INTEGER PRIMARY KEY, provider VARCHAR(50), model VARCHAR(100),
      tenant_id VARCHAR(100), project_id VARCHAR(100), user_id VARCHAR(100),
      input_tokens INTEGER, output_tokens INTEGER, cached_input_tokens INTEGER,
      actual_cost NUMERIC(18,8), estimated_input_tokens INTEGER,
      estimated_cost NUMERIC(18,8), pricing_version INTEGER, reservation_id INTEGER UNIQUE,
      idempotency_key VARCHAR(200), created_at DATETIME,
      UNIQUE (tenant_id, project_id, user_id, idempotency_key));
    CREATE UNIQUE INDEX uq_usage_logs_tenant_idempotency
      ON usage_logs (tenant_id, project_id, user_id, idempotency_key);
    CREATE UNIQUE INDEX uq_usage_logs_reservation_id ON usage_logs (reservation_id);
    INSERT INTO usage_logs VALUES (1,'groq','m',NULL,'production','u',100,0,0,0.001,
      NULL,NULL,1,NULL,'k1','2027-01-01 00:00:00');
    CREATE TABLE budgets (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100), scope VARCHAR(20),
      scope_id VARCHAR(100), period VARCHAR(20), limit_usd NUMERIC(18,8), hard_limit BOOLEAN);
    INSERT INTO budgets VALUES (1,'acme','project','production','monthly',1.0,0);
    INSERT INTO budgets VALUES (2,'acme','project','production','monthly',5.0,1);
    INSERT INTO budgets VALUES (3,NULL,'project','production','monthly',9.0,0);
    CREATE TABLE budget_reservations (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100),
      project_id VARCHAR(100), user_id VARCHAR(100), amount_usd NUMERIC(18,8),
      status VARCHAR(30), provider VARCHAR(50), model VARCHAR(100),
      pricing_version INTEGER, usage_log_id INTEGER, created_at DATETIME, settled_at DATETIME);
    INSERT INTO budget_reservations VALUES (1,NULL,'production','u',0.01,'reserved',
      NULL,NULL,NULL,NULL,'2027-01-01 00:00:00',NULL);
    CREATE TABLE alerts (id INTEGER PRIMARY KEY, tenant_id VARCHAR(100), budget_id INTEGER,
      period_start DATE, threshold_pct INTEGER, spent_usd NUMERIC(18,8), created_at DATETIME,
      UNIQUE (tenant_id, budget_id, period_start, threshold_pct));
    CREATE UNIQUE INDEX uq_alerts_tenant_budget_period_threshold
      ON alerts (tenant_id, budget_id, period_start, threshold_pct);
    INSERT INTO alerts VALUES (1,'acme',1,'2027-01-01',50,0.5,'2027-01-01 00:00:00');
    """); con.commit(); con.close()
    url=f"sqlite:///{db}"
    t=CostTracker(session_factory=make_session_factory(url))
    make_session_factory(url)  # rerun safe
    con=sqlite3.connect(db)
    for table in ("usage_logs","budgets","budget_reservations","alerts"):
        col=[r for r in con.execute(f"PRAGMA table_info({table})") if r[1]=="tenant_id"][0]
        assert col[3]==1, f"{table}.tenant_id still nullable"
        assert con.execute(f"SELECT COUNT(*) FROM {table} WHERE tenant_id IS NULL").fetchone()[0]==0
    # Duplicate budgets collapsed to most recent (id 2, limit 5, hard);
    # NULL-tenant budget became its own 'default' budget; alert repointed.
    budgets=t.list_budgets(tenant_id=None)
    assert sorted((b["tenant_id"],float(b["limit_usd"])) for b in budgets)==[
        ("acme",5.0),("default",9.0)]
    assert con.execute("SELECT budget_id FROM alerts").fetchone()[0]==2
    # Redundant plain indexes dropped; exactly one unique per scope.
    from app.store import _unique_sets
    from sqlalchemy import create_engine
    e=create_engine(url)
    with e.connect() as c:
        for table,cols in (("usage_logs",("tenant_id","project_id","user_id","idempotency_key")),
                           ("usage_logs",("reservation_id",)),
                           ("alerts",("tenant_id","budget_id","period_start","threshold_pct")),
                           ("budgets",("tenant_id","scope","scope_id","period"))):
            covering=[n for n,cc,_ in _unique_sets(e,c,table) if cc==cols]
            assert len(covering)==1,(table,cols,covering)
    # NOT NULL actually enforced.
    import sqlite3 as s3
    with pytest.raises(s3.IntegrityError):
        con.execute("INSERT INTO budgets (tenant_id,scope,scope_id,period,limit_usd) "
                    "VALUES (NULL,'project','x','monthly',1)")
    con.close()
    assert t.spending("project","production",tenant_id="default")["requests"]==1

def test_concurrent_init_same_sqlite_file(tmp_path):
    import threading
    url=f"sqlite:///{tmp_path/'race.db'}"
    errors=[]
    def init():
        try: make_session_factory(url)
        except Exception as ex: errors.append(ex)
    threads=[threading.Thread(target=init) for _ in range(8)]
    [th.start() for th in threads]; [th.join(30) for th in threads]
    assert not errors,errors
