"""API-key auth (admin-only pricing) + stale reservation recovery.

Recovery invariant: a stale hold is flagged reconciliation_required and
retained — never auto-released, because the provider may have billed.
"""
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

import app.main as main
from app.service import CostTracker
from app.store import BudgetReservation, make_session_factory

USER = {"X-API-Key": "user-key-test"}
ADMIN = {"X-API-Key": "admin-key-test"}


def fresh():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", "user-key-test")
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_API_KEY", "admin-key-test")
    main.tracker = fresh()
    return TestClient(main.app)


def test_health_open_but_api_requires_key(client):
    assert client.get("/health").status_code == 200
    assert client.get("/models").status_code == 401
    assert client.get("/models", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/models", headers=USER).status_code == 200
    assert client.get("/models", headers=ADMIN).status_code == 200


def test_pricing_and_budgets_are_admin_only(client):
    body = {"provider": "groq", "model": "llama-3.1-8b-instant",
            "input_per_1m": "0.06", "output_per_1m": "0.09"}
    assert client.post("/pricing", json=body).status_code == 401
    assert client.post("/pricing", json=body, headers=USER).status_code == 403
    r = client.post("/pricing", json=body, headers=ADMIN)
    assert r.status_code == 201 and r.json()["pricing_version"] == 2
    budget = {"scope": "project", "scope_id": "demo", "limit_usd": "1"}
    assert client.post("/budgets", json=budget, headers=USER).status_code == 403
    assert client.post("/budgets", json=budget, headers=ADMIN).status_code == 201
    # user key can still do normal work
    assert client.post("/estimate", headers=USER, json={
        "provider": "groq", "model": "llama-3.1-8b-instant",
        "input_tokens": 100}).status_code == 200


def test_auth_fails_closed_when_no_keys_configured(monkeypatch):
    monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_AUTH_DISABLED", raising=False)
    main.tracker = fresh()
    c = TestClient(main.app)
    assert c.get("/health").status_code == 200
    # fail closed: no silent public admin/user access
    assert c.get("/models").status_code == 503
    assert c.post("/pricing", json={
        "provider": "groq", "model": "llama-3.1-8b-instant",
        "input_per_1m": "0.06", "output_per_1m": "0.09"}).status_code == 503
    assert c.get("/reservations/stale").status_code == 503


def test_former_dev_bypass_env_is_ignored_no_access(monkeypatch):
    # v0.4.3 removed the bypass: setting the old env var grants nothing.
    monkeypatch.delenv("LLM_COST_TRACKER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_ADMIN_API_KEY", raising=False)
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_AUTH_DISABLED", "true")
    main.tracker = fresh()
    c = TestClient(main.app)
    assert c.get("/health").status_code == 200
    assert c.get("/ready").status_code == 503
    assert c.get("/models").status_code == 503
    assert c.post("/pricing", json={
        "provider": "groq", "model": "llama-3.1-8b-instant",
        "input_per_1m": "1", "output_per_1m": "1"}).status_code == 503


def test_docker_compose_requires_secrets_and_wires_auth():
    import pathlib
    compose = pathlib.Path("docker-compose.yml").read_text()
    assert "${LLM_COST_TRACKER_API_KEY:?" in compose
    assert "${LLM_COST_TRACKER_ADMIN_API_KEY:?" in compose
    assert "${POSTGRES_PASSWORD:?" in compose
    assert "POSTGRES_PASSWORD: costtracker" not in compose
    assert "costtracker:costtracker@" not in compose
    assert "AUTH_DISABLED" not in compose  # bypass removed v0.4.3
    assert '"127.0.0.1:8000:8000"' in compose  # loopback only
    assert '"8000:8000"' not in compose


def _age(tracker, reservation_id, seconds):
    old = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    with tracker._sessions() as s:
        s.execute(update(BudgetReservation)
                  .where(BudgetReservation.id == reservation_id)
                  .values(created_at=old))
        s.commit()


def test_stale_list_and_sweep_never_auto_releases():
    t = fresh()
    t.set_budget("project", "demo", "0.01", hard_limit=True)
    stale = t.reserve_budget("demo", "tariq", "0.005",
                             provider="groq", model="llama-3.1-8b-instant")
    fresh_r = t.reserve_budget("demo", "tariq", "0.001",
                               provider="groq", model="llama-3.1-8b-instant")
    _age(t, stale["id"], 7200)
    listed = t.list_stale_reservations(older_than_seconds=3600)
    assert [r["id"] for r in listed] == [stale["id"]]
    assert listed[0]["age_seconds"] >= 3600
    # listing changed nothing; sweep flags, never releases
    out = t.flag_stale_reservations(older_than_seconds=3600)
    assert out["flagged_ids"] == [stale["id"]] and out["auto_released"] == 0
    assert out["stale"][0]["status"] == "reconciliation_required"
    # hold still counts against the hard budget
    check = t.check_budget("demo", "tariq", "0.005")
    assert check["checks"][0]["reserved_usd"] == "0.00600000"
    assert check["allowed"] is False
    # ordinary release is refused for a reconciliation hold
    with pytest.raises(ValueError):
        t.release_reservation(stale["id"])
    # fresh reservation untouched
    assert t.list_stale_reservations(older_than_seconds=3600)[0]["id"] == stale["id"]
    assert fresh_r["status"] == "reserved"


def test_reconcile_settle_and_confirmed_release():
    t = fresh()
    r = t.reserve_budget("demo", "tariq", "0.005",
                         provider="groq", model="llama-3.1-8b-instant")
    _age(t, r["id"], 7200)
    t.flag_stale_reservations(3600)
    # settle requires real usage
    with pytest.raises(ValueError):
        t.reconcile_reservation(r["id"], "settle")
    log = t.reconcile_reservation(r["id"], "settle", provider="groq",
                                  model="llama-3.1-8b-instant",
                                  input_tokens=1000, output_tokens=0)
    assert log["reservation"]["status"] == "settled"
    assert t.list_stale_reservations(0) == []

    r2 = t.reserve_budget("demo", "tariq", "0.005",
                          provider="groq", model="llama-3.1-8b-instant")
    t.mark_reconciliation_required(r2["id"])
    # manual release needs explicit not-billed confirmation + reason
    with pytest.raises(ValueError):
        t.reconcile_reservation(r2["id"], "release_confirmed_not_billed")
    with pytest.raises(ValueError):
        t.reconcile_reservation(r2["id"], "release_confirmed_not_billed",
                                confirm_not_billed=True)
    out = t.reconcile_reservation(
        r2["id"], "release_confirmed_not_billed", confirm_not_billed=True,
        reason="provider dashboard shows no charge for this request")
    assert out["status"] == "released"
    with pytest.raises(ValueError):
        t.reconcile_reservation(r2["id"], "auto_release")


def test_recovery_endpoints_admin_only(client):
    r = main.tracker.reserve_budget("demo", "tariq", "0.005",
                                    provider="groq",
                                    model="llama-3.1-8b-instant")
    _age(main.tracker, r["id"], 7200)
    assert client.get("/reservations/stale").status_code == 401
    assert client.get("/reservations/stale", headers=USER).status_code == 403
    stale = client.get("/reservations/stale", headers=ADMIN).json()
    assert [x["id"] for x in stale] == [r["id"]]
    sweep = client.post("/reservations/recovery/sweep", headers=ADMIN).json()
    assert sweep["flagged_ids"] == [r["id"]] and sweep["auto_released"] == 0
    rec = client.post(f"/reservations/{r['id']}/reconcile", headers=ADMIN, json={
        "action": "settle", "provider": "groq",
        "model": "llama-3.1-8b-instant",
        "input_tokens": 1000, "output_tokens": 0})
    assert rec.status_code == 200
    assert rec.json()["reservation"]["status"] == "settled"


def test_sweep_pagination_no_starvation_and_atomic_batch():
    t = fresh()
    # One already-flagged hold must not occupy every sweep batch.
    first = t.reserve_budget("demo", "tariq", "0.001",
                             provider="groq", model="llama-3.1-8b-instant")
    _age(t, first["id"], 7200)
    t.mark_reconciliation_required(first["id"])
    ids = []
    for _ in range(5):
        r = t.reserve_budget("demo", "tariq", "0.001",
                             provider="groq", model="llama-3.1-8b-instant")
        _age(t, r["id"], 7200)
        ids.append(r["id"])
    seen = []
    for _ in range(10):  # batches of 2 must reach every hold
        out = t.flag_stale_reservations(3600, batch_size=2)
        assert out["auto_released"] == 0
        assert len(out["flagged_ids"]) <= 2
        seen += out["flagged_ids"]
        if not out["has_more"]:
            break
    assert sorted(seen) == sorted(ids)  # none starved, none duplicated
    assert out["remaining_reserved_stale"] == 0
    # listing paginates over all 6 unresolved holds
    page1 = t.list_stale_reservations(3600, limit=4, offset=0)
    page2 = t.list_stale_reservations(3600, limit=4, offset=4)
    assert len(page1) == 4 and len(page2) == 2
    assert {r["id"] for r in page1}.isdisjoint(r["id"] for r in page2)
    with pytest.raises(ValueError):
        t.flag_stale_reservations(3600, batch_size=0)
    with pytest.raises(ValueError):
        t.list_stale_reservations(float("inf"))


def test_old_bypass_env_does_not_weaken_configured_auth(monkeypatch):
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", "user-key-test")
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_API_KEY", "admin-key-test")
    monkeypatch.delenv("LLM_COST_TRACKER_PRINCIPALS_JSON", raising=False)
    monkeypatch.setenv("LLM_COST_TRACKER_AUTH_DISABLED", "true")
    main.tracker = fresh()
    c = TestClient(main.app)
    assert c.get("/models").status_code == 401
    assert c.get("/models", headers=USER).status_code == 200
    assert c.get("/ready").json() == {"status": "ready",
                                       "auth_mode": "configured"}
