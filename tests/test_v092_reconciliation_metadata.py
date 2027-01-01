"""v0.9.2: persisted, bounded reconciliation metadata.

Operators can see when a hold first required reconciliation, the
latest bounded reason code, and how many mark attempts happened —
without raw exception text, prompts, headers, or secrets ever being
stored. Metadata commits atomically with the status transition and
is preserved as history after settlement / confirmed release.
"""
import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import IntegrityError

import app.main as main
from app.sdk import (ProviderOutcomeUnknownError, TrackedClient,
                     UsageUnknownError, reconciliation_reason_code)
from app.service import CostTracker
from app.store import BudgetReservation, make_session_factory

SECRET = "lct_0123456789abcdef.super-secret-value"


def fresh():
    return CostTracker(
        session_factory=make_session_factory("sqlite:///:memory:"))


def row(tracker, rid):
    with tracker._sessions() as s:
        r = s.get(BudgetReservation, rid)
        return (r.status, r.reconciliation_required_at,
                r.reconciliation_reason_code,
                r.reconciliation_attempt_count)


def test_bounded_codes_repeated_marks_and_settlement_history():
    t = fresh()
    t.set_budget("project", "p", "10", hard_limit=True)
    r = t.reserve_budget("p", "u", "0.01", provider="openai",
                         model="gpt-4o-mini")
    assert r["reconciliation_required_at"] is None
    assert r["reconciliation_reason_code"] is None
    assert r["reconciliation_attempt_count"] == 0

    # Invalid explicit codes are rejected before any state change.
    with pytest.raises(ValueError):
        t.mark_reconciliation_required(r["id"], reason_code="made_up")
    with pytest.raises(ValueError):
        t.mark_reconciliation_required(
            r["id"], reason_code=f"Bearer {SECRET}")
    assert row(t, r["id"]) == ("reserved", None, None, 0)

    first = t.mark_reconciliation_required(
        r["id"], reason_code="provider_timeout")
    assert first["status"] == "reconciliation_required"
    assert first["reason"] == "provider_timeout"
    assert first["reconciliation_reason_code"] == "provider_timeout"
    assert first["reconciliation_attempt_count"] == 1
    assert first["reconciliation_required_at"]
    # Hold still counts; ordinary release still refused.
    assert t.check_budget("p", "u")["checks"][0]["reserved_usd"] != "0"
    with pytest.raises(ValueError):
        t.release_reservation(r["id"])

    # Repeated mark: first-flag time preserved, latest code kept,
    # count increments, state never corrupted/released.
    second = t.mark_reconciliation_required(
        r["id"], reason_code="settlement_failure")
    assert second["reconciliation_required_at"] == \
        first["reconciliation_required_at"]
    assert second["reconciliation_reason_code"] == "settlement_failure"
    assert second["reconciliation_attempt_count"] == 2
    assert row(t, r["id"])[0] == "reconciliation_required"

    # Settlement preserves the metadata as history (documented
    # policy: never cleared), including on idempotent re-settle.
    log = t.settle_reservation(r["id"], "openai", "gpt-4o-mini", 100, 10)
    meta = log["reservation"]
    assert meta["status"] == "settled"
    assert meta["reconciliation_required_at"] == \
        first["reconciliation_required_at"]
    assert meta["reconciliation_reason_code"] == "settlement_failure"
    assert meta["reconciliation_attempt_count"] == 2
    again = t.settle_reservation(r["id"], "openai", "gpt-4o-mini", 100, 10)
    assert again["id"] == log["id"]
    assert again["reservation"]["reconciliation_attempt_count"] == 2
    # Marking a settled hold is refused and changes nothing.
    with pytest.raises(ValueError):
        t.mark_reconciliation_required(r["id"],
                                       reason_code="provider_timeout")
    assert row(t, r["id"])[3] == 2


def test_legacy_free_form_reason_never_persisted_or_returned():
    t = fresh()
    r = t.reserve_budget("p", "u", "0.01")
    out = t.mark_reconciliation_required(
        r["id"], reason=f"Authorization: Bearer {SECRET} prompt=hello")
    assert out["reconciliation_reason_code"] == \
        "unknown_provider_outcome"
    assert SECRET not in json.dumps(out)
    assert row(t, r["id"])[2] == "unknown_provider_outcome"
    stale = t.list_stale_reservations(0)
    assert SECRET not in json.dumps(stale)
    assert stale[0]["reconciliation_reason_code"] == \
        "unknown_provider_outcome"
    # A legacy reason that IS a known code is honoured.
    r2 = t.reserve_budget("p", "u", "0.01")
    out2 = t.mark_reconciliation_required(r2["id"],
                                          reason="connection_error")
    assert out2["reconciliation_reason_code"] == "connection_error"
    # Confirmed-not-billed release preserves history too.
    released = t.reconcile_reservation(
        r2["id"], "release_confirmed_not_billed",
        confirm_not_billed=True, reason="provider confirmed no charge")
    assert released["status"] == "released"
    assert released["reconciliation_reason_code"] == "connection_error"
    assert released["reconciliation_attempt_count"] == 1


def test_sdk_classifies_bounded_codes_without_storing_raw_text():
    class StatusError(RuntimeError):
        def __init__(self, code):
            super().__init__(f"HTTP {code} {SECRET}")
            self.status_code = code

    assert reconciliation_reason_code(TimeoutError()) == "provider_timeout"
    assert reconciliation_reason_code(ConnectionResetError()) == \
        "connection_error"
    assert reconciliation_reason_code(StatusError(503)) == \
        "provider_server_error"
    assert reconciliation_reason_code(StatusError(408)) == "provider_timeout"
    assert reconciliation_reason_code(StatusError(400)) == \
        "unknown_provider_outcome"
    assert reconciliation_reason_code(RuntimeError(SECRET)) == \
        "unknown_provider_outcome"

    t = fresh()
    t.set_budget("project", "p", "10", hard_limit=True)
    client = TrackedClient(t, "openai", "gpt-4o-mini",
                           project_id="p", user_id="u")
    with pytest.raises(ProviderOutcomeUnknownError) as err:
        client.call(
            lambda: (_ for _ in ()).throw(TimeoutError(SECRET)),
            prompt="hi", expected_output_tokens=100)
    status, at, code, count = row(t, err.value.reservation_id)
    assert (status, code, count) == (
        "reconciliation_required", "provider_timeout", 1)
    assert at is not None
    assert SECRET not in json.dumps(t.list_stale_reservations(0))

    # Provider success but unreadable usage -> unknown outcome code.
    with pytest.raises(UsageUnknownError) as err2:
        client.call(lambda: {"no_usage": True}, prompt="hi")
    assert row(t, err2.value.reservation_id)[2] == \
        "unknown_provider_outcome"

    # Settlement-recording failure -> settlement_failure code.
    real_settle = t.settle_reservation
    t.settle_reservation = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError(f"db failed {SECRET}"))
    resp = {"usage": {"prompt_tokens": 100, "completion_tokens": 10}}
    with pytest.raises(UsageUnknownError) as err3:
        client.call(lambda: resp, prompt="hi")
    t.settle_reservation = real_settle
    assert row(t, err3.value.reservation_id)[2] == "settlement_failure"
    assert SECRET not in json.dumps(t.list_stale_reservations(0))


def test_stale_sweep_writes_metadata_atomically():
    t = fresh()
    r = t.reserve_budget("p", "u", "0.01")
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    with t._sessions() as s:
        s.get(BudgetReservation, r["id"]).created_at = old
        s.commit()
    out = t.flag_stale_reservations(3600)
    item = out["stale"][0]
    assert item["status"] == "reconciliation_required"
    assert item["reconciliation_reason_code"] == \
        "unknown_provider_outcome"
    assert item["reconciliation_attempt_count"] == 1
    assert item["reconciliation_required_at"]
    # Sweep is idempotent: already-flagged holds are not re-counted.
    assert t.flag_stale_reservations(3600)["flagged_ids"] == []
    assert row(t, r["id"])[3] == 1


def test_mark_rolls_back_status_and_metadata_together():
    t = fresh()
    r = t.reserve_budget("p", "u", "0.01")
    with t._sessions() as s:
        s.execute(text(
            "CREATE TRIGGER fail_recon_mark "
            "BEFORE UPDATE OF status ON budget_reservations "
            "WHEN NEW.status='reconciliation_required' "
            "BEGIN SELECT RAISE(ABORT, 'injected failure'); END"))
        s.commit()
    with pytest.raises(IntegrityError):
        t.mark_reconciliation_required(r["id"],
                                       reason_code="provider_timeout")
    # Neither the status nor any metadata leaked through.
    assert row(t, r["id"]) == ("reserved", None, None, 0)
    with t._sessions() as s:
        s.execute(text("DROP TRIGGER fail_recon_mark"))
        s.commit()
    out = t.mark_reconciliation_required(r["id"],
                                         reason_code="provider_timeout")
    assert out["reconciliation_attempt_count"] == 1
    assert row(t, r["id"])[0] == "reconciliation_required"


def _predecessor_db(path, with_metadata_columns=False):
    engine = create_engine(f"sqlite:///{path}")
    extra = ""
    if with_metadata_columns:
        extra = (", reconciliation_required_at TIMESTAMP WITH TIME ZONE,"
                 " reconciliation_reason_code VARCHAR(40),"
                 " reconciliation_attempt_count INTEGER")
    with engine.begin() as c:
        c.execute(text(f"""
            CREATE TABLE budget_reservations (
              id INTEGER PRIMARY KEY, tenant_id VARCHAR(100) NOT NULL,
              project_id VARCHAR(100), user_id VARCHAR(100),
              amount_usd NUMERIC(18,8), status VARCHAR(30),
              provider VARCHAR(50), model VARCHAR(100),
              pricing_version INTEGER, usage_log_id INTEGER,
              created_at DATETIME, settled_at DATETIME{extra})"""))
        cols = ("id, tenant_id, project_id, user_id, amount_usd, status,"
                " provider, model, pricing_version, created_at")
        vals = ("{i}, 'default', 'p', 'u', 0.01, '{status}', 'openai',"
                " 'gpt-4o-mini', 1, '2026-01-01 00:00:00'")
        for i, status in ((1, "reserved"),
                          (2, "reconciliation_required"),
                          (3, "settled")):
            c.execute(text(
                f"INSERT INTO budget_reservations ({cols}) "
                f"VALUES ({vals.format(i=i, status=status)})"))
    engine.dispose()
    return f"sqlite:///{path}"


def test_sqlite_migration_from_pre_metadata_schema(tmp_path):
    url = _predecessor_db(tmp_path / "old.db")
    factory = make_session_factory(url)  # migration runs here
    t = CostTracker(session_factory=factory)
    # Existing rows preserved; historical cause never invented.
    assert row(t, 1) == ("reserved", None, None, 0)
    assert row(t, 2) == ("reconciliation_required", None, None, 0)
    assert row(t, 3) == ("settled", None, None, 0)
    # Marking the historical hold fills metadata from now on.
    out = t.mark_reconciliation_required(2, reason_code="connection_error")
    assert out["reconciliation_attempt_count"] == 1
    assert out["reconciliation_required_at"]
    # CHECK constraints exist and reject invalid codes at the DB level.
    engine = create_engine(url)
    with engine.connect() as c:
        sql = c.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='budget_reservations'")).scalar()
    assert "ck_budget_reservations_reconciliation_reason" in sql
    with pytest.raises(IntegrityError):
        with engine.begin() as c:
            c.execute(text(
                "INSERT INTO budget_reservations (tenant_id, project_id,"
                " user_id, amount_usd, status, reconciliation_required_at,"
                " reconciliation_reason_code,"
                " reconciliation_attempt_count) VALUES ('default','p','u',"
                " 0.01,'reconciliation_required','2026-01-01','made_up',1)"))
    engine.dispose()
    # Migration is idempotent on rerun.
    make_session_factory(url)
    assert row(t, 2)[2] == "connection_error"


def test_sqlite_migration_violating_rows_fail_closed_then_retry(tmp_path):
    path = tmp_path / "bad.db"
    url = _predecessor_db(path, with_metadata_columns=True)
    engine = create_engine(url)
    with engine.begin() as c:
        c.execute(text(
            "UPDATE budget_reservations SET"
            " reconciliation_required_at='2026-01-01 00:00:00',"
            " reconciliation_reason_code='made_up',"
            " reconciliation_attempt_count=1 WHERE id=2"))
    engine.dispose()
    with pytest.raises(RuntimeError, match="reconciliation metadata"):
        make_session_factory(url)
    # Rolled back: row untouched, no check constraint added.
    engine = create_engine(url)
    with engine.connect() as c:
        assert c.execute(text(
            "SELECT reconciliation_reason_code FROM budget_reservations "
            "WHERE id=2")).scalar() == "made_up"
        sql = c.execute(text(
            "SELECT sql FROM sqlite_master WHERE type='table' "
            "AND name='budget_reservations'")).scalar()
    assert "ck_budget_reservations_reconciliation_reason" not in sql
    # Fix the row; retry succeeds.
    with engine.begin() as c:
        c.execute(text(
            "UPDATE budget_reservations SET"
            " reconciliation_reason_code='provider_timeout' WHERE id=2"))
    engine.dispose()
    t = CostTracker(session_factory=make_session_factory(url))
    assert row(t, 2)[2] == "provider_timeout"
    assert row(t, 2)[3] == 1


def test_api_reason_code_bounded(monkeypatch):
    monkeypatch.setenv("LLM_COST_TRACKER_API_KEY", "user-key-test")
    monkeypatch.setenv("LLM_COST_TRACKER_ADMIN_API_KEY", "admin-key-test")
    main.tracker = fresh()
    client = TestClient(main.app)
    admin = {"X-API-Key": "admin-key-test"}
    r = main.tracker.reserve_budget("p", "u", "0.01")
    bad = client.post(f"/reservations/{r['id']}/reconcile", headers=admin,
                      json={"action": "mark_reconciliation_required",
                            "reason_code": "made_up"})
    assert bad.status_code == 400
    assert row(main.tracker, r["id"]) == ("reserved", None, None, 0)
    ok = client.post(f"/reservations/{r['id']}/reconcile", headers=admin,
                     json={"action": "mark_reconciliation_required",
                           "reason": f"raw {SECRET}",
                           "reason_code": "provider_server_error"})
    assert ok.status_code == 200
    body = ok.json()
    assert body["reconciliation_reason_code"] == "provider_server_error"
    assert body["reconciliation_attempt_count"] == 1
    assert SECRET not in json.dumps(body)
    stale = client.get("/reservations/stale?older_than_seconds=0",
                       headers=admin).json()
    assert stale[0]["reconciliation_reason_code"] == \
        "provider_server_error"
    assert SECRET not in json.dumps(stale)
