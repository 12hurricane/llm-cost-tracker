"""Regression tests: legacy global-idempotency migration, concurrent
idempotency payload race, settlement input validation."""
import sqlite3
import threading
import time

import pytest

from app.service import CostTracker
from app.store import make_session_factory


def tracker():
    return CostTracker(session_factory=make_session_factory("sqlite:///:memory:"))


# --- migration: actual predecessor schema (unique=True column) --------------
def test_migration_removes_global_idempotency_unique(tmp_path):
    path = tmp_path / "v01.db"
    conn = sqlite3.connect(path)
    # Predecessor schema as SQLAlchemy emitted it: idempotency_key and
    # reservation_id declared unique=True -> constraint auto-indexes,
    # NOT the named index earlier migrations tried to drop.
    conn.executescript("""
        CREATE TABLE usage_logs (
            id INTEGER NOT NULL PRIMARY KEY,
            provider VARCHAR(50) NOT NULL, model VARCHAR(100) NOT NULL,
            project_id VARCHAR(100) NOT NULL, user_id VARCHAR(100) NOT NULL,
            input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
            cached_input_tokens INTEGER NOT NULL, actual_cost NUMERIC(18,8) NOT NULL,
            estimated_input_tokens INTEGER, estimated_cost NUMERIC(18,8),
            pricing_version INTEGER NOT NULL,
            reservation_id INTEGER UNIQUE, idempotency_key VARCHAR(200) UNIQUE,
            created_at DATETIME NOT NULL);
        CREATE INDEX ix_usage_logs_provider ON usage_logs (provider);
        INSERT INTO usage_logs VALUES (1,'openai','gpt-4o-mini','p1','u',
            100,10,0,0.000021,100,0.00002,1,NULL,'req-1','2026-12-01 00:00:00');
    """)
    conn.commit(); conn.close()

    url = f"sqlite:///{path}"
    t = CostTracker(session_factory=make_session_factory(url))
    # Same key, other project: previously rejected by surviving global
    # constraint; now scoped, so it records its own log.
    other = t.log_usage("openai", "gpt-4o-mini", 100, 10,
                        project_id="p2", user_id="u", idempotency_key="req-1")
    assert other["id"] != 1
    # Original row preserved; same scoped key+payload returns it.
    retry = t.log_usage("openai", "gpt-4o-mini", 100, 10,
                        project_id="p1", user_id="u", idempotency_key="req-1")
    assert retry["id"] == 1
    with pytest.raises(ValueError):  # same scoped key, different payload
        t.log_usage("openai", "gpt-4o-mini", 999, 10,
                    project_id="p1", user_id="u", idempotency_key="req-1")
    # Restart: migration is idempotent, data + scoping survive.
    t2 = CostTracker(session_factory=make_session_factory(url))
    third = t2.log_usage("openai", "gpt-4o-mini", 100, 10,
                         project_id="p3", user_id="u", idempotency_key="req-1")
    assert third["id"] not in (1, other["id"])
    assert t2.spending("project", "p1")["requests"] == 1


# --- race: same scoped key, different payload, concurrently -----------------
def test_concurrent_idempotency_different_payload_conflicts(tmp_path):
    url = f"sqlite:///{tmp_path}/race.db"
    t = CostTracker(session_factory=make_session_factory(url))
    entered, release = threading.Event(), threading.Event()
    orig = t._evaluate_budgets

    def slow_evaluate(s, project_id, user_id, *a):
        # Winner has flushed (uncommitted) and holds the write txn here;
        # the loser passes its existence check, then blocks on flush
        # until the winner commits and hits the unique constraint.
        entered.set()
        release.wait(timeout=5)
        return orig(s, project_id, user_id, *a)

    t._evaluate_budgets = slow_evaluate
    results, errors = {}, {}

    def call(name, tokens):
        try:
            results[name] = t.log_usage(
                "openai", "gpt-4o-mini", tokens, 10, project_id="p",
                user_id="u", idempotency_key="req-race")
        except Exception as e:  # noqa: BLE001 - asserted below
            errors[name] = e

    winner = threading.Thread(target=call, args=("winner", 100))
    winner.start()
    assert entered.wait(timeout=5)
    loser = threading.Thread(target=call, args=("loser", 999))
    loser.start()
    time.sleep(0.5)  # loser checks (misses), blocks writing
    release.set()
    winner.join(timeout=10); loser.join(timeout=10)
    assert not winner.is_alive() and not loser.is_alive()
    assert "winner" in results
    # Not silently handed the winner's record for different usage.
    assert isinstance(errors.get("loser"), ValueError)
    assert t.spending("project", "p")["requests"] == 1


def test_concurrent_idempotency_same_payload_returns_original(tmp_path):
    url = f"sqlite:///{tmp_path}/race2.db"
    t = CostTracker(session_factory=make_session_factory(url))
    entered, release = threading.Event(), threading.Event()
    orig = t._evaluate_budgets

    def slow_evaluate(s, project_id, user_id, *a):
        entered.set(); release.wait(timeout=5)
        return orig(s, project_id, user_id, *a)

    t._evaluate_budgets = slow_evaluate
    results, errors = {}, {}

    def call(name):
        try:
            results[name] = t.log_usage(
                "openai", "gpt-4o-mini", 100, 10, project_id="p",
                user_id="u", idempotency_key="req-same")
        except Exception as e:  # noqa: BLE001
            errors[name] = e

    a = threading.Thread(target=call, args=("a",)); a.start()
    assert entered.wait(timeout=5)
    b = threading.Thread(target=call, args=("b",)); b.start()
    time.sleep(0.5); release.set()
    a.join(timeout=10); b.join(timeout=10)
    assert not errors
    assert results["a"]["id"] == results["b"]["id"]
    assert t.spending("project", "p")["requests"] == 1


# --- settlement validation ----------------------------------------------------
@pytest.mark.parametrize("kwargs", [
    {"input_tokens": True, "output_tokens": 10},
    {"input_tokens": 100, "output_tokens": 1.5},
    {"input_tokens": -1, "output_tokens": 10},
    {"input_tokens": 100, "output_tokens": 10, "cached_input_tokens": -1},
    {"input_tokens": 100, "output_tokens": 10, "estimated_input_tokens": -5},
    {"input_tokens": 100, "output_tokens": 10, "estimated_cost": "-0.01"},
    {"input_tokens": 100, "output_tokens": 10, "estimated_cost": "nan"},
    {"input_tokens": 100, "output_tokens": 10, "estimated_cost": "inf"},
])
def test_settle_reservation_rejects_invalid_inputs(kwargs):
    t = tracker()
    r = t.reserve_budget("p", "u", "0.01", provider="openai",
                         model="gpt-4o-mini")
    with pytest.raises(ValueError):
        t.settle_reservation(r["id"], "openai", "gpt-4o-mini", **kwargs)
    # Nothing recorded; hold untouched and still settleable validly.
    assert t.spending("project", "p")["requests"] == 0
    log = t.settle_reservation(r["id"], "openai", "gpt-4o-mini", 100, 10,
                               estimated_input_tokens=90,
                               estimated_cost="0.00002")
    assert log["reservation"]["status"] == "settled"
