"""v0.2 P0 accounting fixes: reconciliation, validation, period alerts,
release locking semantics, scoped idempotency."""
from datetime import date, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.sdk import (ProviderOutcomeUnknownError, ProviderRejectedError,
                     TrackedClient, UsageUnknownError, extract_usage)
from app.service import BudgetExceededError, CostTracker
from app.store import Alert, make_session_factory


def tracker():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


def client(t):
    return TrackedClient(t, "openai", "gpt-4o-mini", project_id="p", user_id="u")


# --- missing usage: retain, never release as free -------------------------
def test_missing_usage_retains_hold_and_settles_later():
    t = tracker()
    t.set_budget("project", "p", "0.01", hard_limit=True)
    with pytest.raises(UsageUnknownError) as exc:
        client(t).call(lambda: {"choices": []}, prompt="hello", expected_output_tokens=1000)
    rid = exc.value.reservation_id
    assert exc.value.response == {"choices": []}
    check = t.check_budget("p", "u")
    assert Decimal(check["checks"][0]["reserved_usd"]) > 0  # still held
    with pytest.raises(ValueError):  # cannot release a billed-maybe hold
        t.release_reservation(rid)
    log = t.settle_reservation(rid, "openai", "gpt-4o-mini", 100, 10)
    assert log["reservation"]["status"] == "settled"
    assert Decimal(t.check_budget("p", "u")["checks"][0]["reserved_usd"]) == 0


def test_confirmed_rejection_releases_ambiguous_failure_retains():
    t = tracker()
    t.set_budget("project", "p", "10", hard_limit=True)
    def rejected():
        raise ProviderRejectedError("bad request")
    with pytest.raises(ProviderRejectedError):
        client(t).call(rejected, prompt="hello")
    assert Decimal(t.check_budget("p", "u")["checks"][0]["reserved_usd"]) == 0
    def boom():  # generic failure: may have billed -> hold retained (v0.9.1)
        raise RuntimeError("provider down")
    with pytest.raises(ProviderOutcomeUnknownError):
        client(t).call(boom, prompt="hello")
    assert Decimal(t.check_budget("p", "u")["checks"][0]["reserved_usd"]) > 0
    assert t.spending("project", "p")["requests"] == 0


def test_extract_usage_rejects_missing_or_negative_counts():
    with pytest.raises(ValueError):
        extract_usage({"usage": {"prompt_tokens": 5}})  # no completion count
    with pytest.raises(ValueError):
        extract_usage({"usage": {"prompt_tokens": -1, "completion_tokens": 1}})


# --- negative / non-finite money cannot bypass budgets --------------------
def test_negative_values_rejected_everywhere():
    t = tracker()
    with pytest.raises(ValueError):
        t.pricing.add_version("openai", "gpt-4o-mini", "-1", "0.60")
    with pytest.raises(ValueError):
        t.pricing.add_version("openai", "gpt-4o-mini", "NaN", "0.60")
    with pytest.raises(ValueError):
        t.set_budget("project", "p", "-10", hard_limit=True)
    with pytest.raises(ValueError):
        t.set_budget("project", "p", "0", hard_limit=True)
    with pytest.raises(ValueError):
        t.set_budget("project", "p", "10", period="yearly")
    t.set_budget("project", "p", "10", hard_limit=True)
    with pytest.raises(ValueError):
        t.reserve_budget("p", "u", "-5")  # would have freed budget
    with pytest.raises(ValueError):
        t.check_budget("p", "u", "-5")
    with pytest.raises(ValueError):
        t.log_usage("openai", "gpt-4o-mini", -1, 0)
    with pytest.raises(ValueError):
        t.estimate("openai", "gpt-4o-mini", expected_output_tokens=-1)


# --- period-aware alerts ---------------------------------------------------
def test_alerts_reset_next_period():
    t = tracker()
    t.set_budget("project", "p", "0.001")  # soft
    log = t.log_usage("openai", "gpt-4o-mini", 10000, 0, project_id="p")
    assert {a["threshold_pct"] for a in log["alerts_triggered"]} == {50, 80, 100}
    assert t.log_usage("openai", "gpt-4o-mini", 10000, 0,
                       project_id="p")["alerts_triggered"] == []
    # Simulate last month: move alerts to a previous period_start.
    with t._sessions() as s:
        for a in s.scalars(select(Alert)):
            a.period_start = date.today().replace(day=1) - timedelta(days=1)
        s.commit()
    again = t.log_usage("openai", "gpt-4o-mini", 10000, 0, project_id="p")
    assert {a["threshold_pct"] for a in again["alerts_triggered"]} == {50, 80, 100}


# --- release state machine --------------------------------------------------
def test_release_settled_raises_and_double_release_idempotent():
    t = tracker()
    r = t.reserve_budget("p", "u", "0.10")
    assert t.release_reservation(r["id"])["status"] == "released"
    assert t.release_reservation(r["id"])["status"] == "released"
    r2 = t.reserve_budget("p", "u", "0.10")
    t.settle_reservation(r2["id"], "openai", "gpt-4o-mini", 10, 1)
    with pytest.raises(ValueError):
        t.release_reservation(r2["id"])


# --- scoped idempotency ------------------------------------------------------
def test_idempotency_key_scoped_per_project_user():
    t = tracker()
    a = t.log_usage("openai", "gpt-4o-mini", 100, 10,
                    project_id="p1", user_id="u", idempotency_key="req-1")
    b = t.log_usage("openai", "gpt-4o-mini", 100, 10,
                    project_id="p2", user_id="u", idempotency_key="req-1")
    assert a["id"] != b["id"]  # other project not handed p1's record
    retry = t.log_usage("openai", "gpt-4o-mini", 100, 10,
                        project_id="p1", user_id="u", idempotency_key="req-1")
    assert retry["id"] == a["id"]
    with pytest.raises(ValueError):  # same scoped key, different payload
        t.log_usage("openai", "gpt-4o-mini", 999, 10,
                    project_id="p1", user_id="u", idempotency_key="req-1")
