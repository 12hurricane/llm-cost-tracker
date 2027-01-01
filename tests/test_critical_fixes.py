"""Critical review fixes: DB pricing persistence, reservation pricing pin,
atomic + idempotent settlement."""
import sqlite3
import threading
from datetime import date, timedelta
from decimal import Decimal

import pytest

from app.sdk import TrackedClient
from app.service import CostTracker
from app.store import make_session_factory


def mem_tracker():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


# 1. Pricing persistence -------------------------------------------------------
def test_pricing_version_survives_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/tracker.db"
    t1 = CostTracker(session_factory=make_session_factory(url))
    added = t1.pricing.add_version("groq", "llama-3.1-8b-instant", "0.10", "0.16")
    assert added.version == 2
    # Simulated restart: brand-new tracker/pricing store, same database.
    t2 = CostTracker(session_factory=make_session_factory(url))
    current = t2.pricing.current("groq", "llama-3.1-8b-instant")
    assert current.version == 2 and current.input_per_1m == Decimal("0.10")
    assert [v.version for v in t2.pricing.history("groq", "llama-3.1-8b-instant")] == [1, 2]
    # Historical version still retrievable and priced as before.
    assert t2.pricing.get_version("groq", "llama-3.1-8b-instant", 1).input_per_1m == Decimal("0.05")
    log = t2.log_usage("groq", "llama-3.1-8b-instant", 1_000_000, 0)
    assert log["pricing_version"] == 2 and log["actual_cost_usd"] == "0.10000000"


def test_seed_pricing_not_duplicated_on_restart(tmp_path):
    url = f"sqlite:///{tmp_path}/tracker.db"
    CostTracker(session_factory=make_session_factory(url))
    t = CostTracker(session_factory=make_session_factory(url))
    assert len(t.pricing.all_current()) == 4
    assert len(t.pricing.history("openai", "gpt-4o-mini")) == 1


def test_future_dated_pricing_not_current_yet():
    t = mem_tracker()
    t.pricing.add_version("groq", "llama-3.1-8b-instant", "9.99", "9.99",
                          effective_from=date.today() + timedelta(days=30))
    assert t.pricing.current("groq", "llama-3.1-8b-instant").version == 1
    assert len(t.pricing.history("groq", "llama-3.1-8b-instant")) == 2


# 2. Reservation pins pricing version ------------------------------------------
def test_settlement_uses_pinned_pricing_version():
    t = mem_tracker()
    est = t.estimate("groq", "llama-3.1-8b-instant", input_tokens=1_000_000)
    r = t.reserve_budget("p", "u", est["estimated_cost_usd"],
                         provider="groq", model="llama-3.1-8b-instant",
                         pricing_version=est["pricing_version"])
    assert r["pricing_version"] == 1
    # Price doubles while the request is in flight.
    t.pricing.add_version("groq", "llama-3.1-8b-instant", "0.10", "0.16")
    log = t.settle_reservation(r["id"], "groq", "llama-3.1-8b-instant", 1_000_000, 0)
    assert log["pricing_version"] == 1               # pinned, not current v2
    assert log["actual_cost_usd"] == "0.05000000"    # v1 price, not $0.10


def test_sdk_pins_estimate_version_across_price_change():
    t = mem_tracker()
    client = TrackedClient(t, "groq", "llama-3.1-8b-instant", project_id="p")

    def provider_call():
        t.pricing.add_version("groq", "llama-3.1-8b-instant", "0.10", "0.16")
        return {"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0}}

    client.call(provider_call, prompt="hi")
    assert client.last_log["pricing_version"] == 1
    assert client.last_log["actual_cost_usd"] == "0.05000000"


def test_settle_rejects_mismatched_pinned_model():
    t = mem_tracker()
    r = t.reserve_budget("p", "u", "0.01", provider="groq",
                         model="llama-3.1-8b-instant")
    with pytest.raises(ValueError):
        t.settle_reservation(r["id"], "openai", "gpt-4o-mini", 10, 10)
    assert t.spending("project", "p")["requests"] == 0  # nothing logged


# 3. Atomic + idempotent settlement ---------------------------------------------
def test_double_settle_is_idempotent_no_duplicate_spend():
    t = mem_tracker()
    r = t.reserve_budget("p", "u", "0.01", provider="groq",
                         model="llama-3.3-70b-versatile")
    first = t.settle_reservation(r["id"], "groq", "llama-3.3-70b-versatile", 1000, 100)
    # Retry (e.g. after a crash/timeout) with same or different numbers:
    second = t.settle_reservation(r["id"], "groq", "llama-3.3-70b-versatile", 9999, 9999)
    assert second["id"] == first["id"]
    assert second["actual_cost_usd"] == first["actual_cost_usd"]
    spend = t.spending("project", "p")
    assert spend["requests"] == 1
    assert spend["total_cost_usd"] == first["actual_cost_usd"]


def test_concurrent_settlement_creates_one_log():
    t = mem_tracker()
    r = t.reserve_budget("p", "u", "0.01", provider="groq",
                         model="llama-3.3-70b-versatile")
    results, errors = [], []

    def go():
        try:
            results.append(t.settle_reservation(
                r["id"], "groq", "llama-3.3-70b-versatile", 1000, 100))
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(8)]
    [x.start() for x in threads]
    [x.join() for x in threads]
    assert errors == []
    assert len({log["id"] for log in results}) == 1
    assert t.spending("project", "p")["requests"] == 1


def test_failed_settlement_rolls_back_fully():
    """Invalid actual usage must leave no log and a still-reserved hold —
    settlement is one transaction, not claim-then-log-then-mark."""
    t = mem_tracker()
    t.set_budget("project", "p", "10", hard_limit=True)
    r = t.reserve_budget("p", "u", "0.01", provider="groq",
                         model="llama-3.3-70b-versatile")
    with pytest.raises(ValueError):  # cached > input: cost engine rejects
        t.settle_reservation(r["id"], "groq", "llama-3.3-70b-versatile",
                             100, 0, cached_input_tokens=200)
    assert t.spending("project", "p")["requests"] == 0
    # Hold still active (not settled/released), and a corrected settle works.
    assert t.check_budget("p", "u")["checks"][0]["reserved_usd"] == "0.01000000"
    log = t.settle_reservation(r["id"], "groq", "llama-3.3-70b-versatile", 100, 10)
    assert log["reservation"]["status"] == "settled"
    assert t.spending("project", "p")["requests"] == 1


def test_log_usage_idempotency_key():
    t = mem_tracker()
    a = t.log_usage("groq", "llama-3.1-8b-instant", 1000, 100,
                    project_id="p", idempotency_key="req-123")
    b = t.log_usage("groq", "llama-3.1-8b-instant", 1000, 100,
                    project_id="p", idempotency_key="req-123")
    assert a["id"] == b["id"]
    assert t.spending("project", "p")["requests"] == 1


def test_released_reservation_cannot_settle():
    t = mem_tracker()
    r = t.reserve_budget("p", "u", "0.01")
    t.release_reservation(r["id"])
    with pytest.raises(ValueError):
        t.settle_reservation(r["id"], "groq", "llama-3.3-70b-versatile", 1, 1)
    assert t.spending("project", "p")["requests"] == 0


# Migration: MVP-era database gains new columns/tables in place ----------------
def test_migrates_mvp_database(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE usage_logs (id INTEGER PRIMARY KEY, provider VARCHAR(50),
            model VARCHAR(100), project_id VARCHAR(100), user_id VARCHAR(100),
            input_tokens INTEGER, output_tokens INTEGER,
            cached_input_tokens INTEGER, actual_cost NUMERIC(18,8),
            estimated_input_tokens INTEGER, estimated_cost NUMERIC(18,8),
            pricing_version INTEGER, created_at DATETIME);
        CREATE TABLE budget_reservations (id INTEGER PRIMARY KEY,
            project_id VARCHAR(100), user_id VARCHAR(100),
            amount_usd NUMERIC(18,8), status VARCHAR(20),
            usage_log_id INTEGER, created_at DATETIME, settled_at DATETIME);
    """)
    conn.commit(); conn.close()
    t = CostTracker(session_factory=make_session_factory(f"sqlite:///{path}"))
    r = t.reserve_budget("p", "u", "0.01", provider="groq",
                         model="llama-3.1-8b-instant")
    log = t.settle_reservation(r["id"], "groq", "llama-3.1-8b-instant", 1000, 0)
    assert log["pricing_version"] == 1
    assert t.pricing.current("openai", "gpt-4o").version == 1  # seeds inserted
